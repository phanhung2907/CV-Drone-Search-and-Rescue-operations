"""Number reader for the A4 tags, torch + OpenCV only (the organisers' environment has no OCR package).

In the 720p stream the digits are 10-15 px tall, at any rotation and skew. Two nets are averaged:
- TagNet: the sheet is found and warped to a square, the net tells which of the 4 rotations is upright and reads tens and units separately.
- TagNet99: classifies the whole crop as 1..99, the 4 rotations are averaged.
Trained on rendered tags degraded like the stream (TagNet also on real tags from the test flights). On a flight neither had seen:
65 % of tag tracks right, and 93 % of the reads with confidence >= 0.5 were right.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

SZ = 64


class _Res(nn.Module):
    def __init__(self, c, o, st=1):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(c, o, 3, st, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                               nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.b = nn.Identity() if c == o and st == 1 else nn.Sequential(nn.Conv2d(c, o, 1, st, bias=False), nn.BatchNorm2d(o))
        self.r = nn.ReLU(True)

    def forward(self, x):
        return self.r(self.a(x) + self.b(x))


class TagNet(nn.Module):
    """Outputs: upright (2: rotated / upright), tens (11: 0-9, 10 = no tens digit), units (10)."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True),
                               _Res(32, 48, 2), _Res(48, 48), _Res(48, 96, 2), _Res(96, 96), _Res(96, 160, 2), _Res(160, 160),
                               nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten(), nn.Dropout(0.2))
        n = 160 * 2 * 4
        self.upright, self.tens, self.units = nn.Linear(n, 2), nn.Linear(n, 11), nn.Linear(n, 10)

    def forward(self, x):
        h = self.f(x)
        return self.upright(h), self.tens(h), self.units(h)


class TagNet99(nn.Module):
    def __init__(self, n=99):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True),
                               _Res(32, 48, 2), _Res(48, 48), _Res(48, 96, 2), _Res(96, 96), _Res(96, 160, 2), _Res(160, 160),
                               _Res(160, 256, 2), _Res(256, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(256, n))

    def forward(self, x):
        return self.f(x)


def _order(pts):
    """Clockwise from the corner nearest the image's top-left."""
    c = pts.mean(0)
    a = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    p = pts[np.argsort(a)]
    s = int(np.argmin(p[:, 0] + p[:, 1]))
    return np.roll(p, -s, axis=0)


def sheet_corners(bgr):
    """Four corners of the white sheet in the crop (float32), or the crop's own corners if it cannot be separated."""
    h, w = bgr.shape[:2]
    full = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))      # the digits must not split the sheet
    cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return full
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 0.2 * h * w or area > 0.97 * h * w:
        return full
    hull = cv2.convexHull(c)
    for eps in (0.02, 0.04, 0.07, 0.1):
        ap = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(ap) == 4 and cv2.contourArea(ap) > 0.7 * area:
            return _order(ap.reshape(4, 2).astype(np.float32))
    return _order(cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32))


def rectify(bgr):
    """Crop -> (grey square SZ x SZ with the sheet filling it, corners in crop coordinates, clockwise from image top-left)."""
    s = 96.0 / max(bgr.shape[:2])
    big = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    pts = sheet_corners(big)
    M = cv2.getPerspectiveTransform(pts, np.float32([[0, 0], [SZ - 1, 0], [SZ - 1, SZ - 1], [0, SZ - 1]]))
    g = cv2.warpPerspective(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY), M, (SZ, SZ), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return g, pts / s


def to_input(g):
    g = g.astype(np.float32)
    lo, hi = np.percentile(g, 2), np.percentile(g, 98)
    return ((np.clip(g, lo, hi) - lo) / max(hi - lo, 8) - 0.5) / 0.5


_ROT = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)


def _crop_input(bgr):
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (SZ, SZ), interpolation=cv2.INTER_CUBIC)
    return to_input(g)


class NumberReader:
    """read(crop_bgr) -> (number 1..99, confidence) or None."""

    def __init__(self, weights="models/ocr/tagnet.pt", weights99="models/ocr/tagnet99.pt", min_conf=0.5, threads=2):
        torch.set_num_threads(threads)
        self.model = TagNet()
        self.model.load_state_dict(torch.load(str(Path(weights)), map_location="cpu", weights_only=True))
        self.model.eval()
        self.model99 = None
        if weights99 and Path(weights99).is_file():
            self.model99 = TagNet99()
            self.model99.load_state_dict(torch.load(str(Path(weights99)), map_location="cpu", weights_only=True))
            self.model99.eval()
        self.min_conf = min_conf

    def _digits(self, crop):
        g, _ = rectify(crop)
        xs = np.stack([to_input(np.rot90(g, k)) for k in range(4)]).copy()
        with torch.inference_mode():
            up, te, un = self.model(torch.from_numpy(xs)[:, None])
            up, te, un = torch.softmax(up, 1)[:, 1], torch.softmax(te, 1), torch.softmax(un, 1)
        joint = (te[:, :, None] * un[:, None, :]).numpy()              # rotation x tens x units
        joint[:, 10, 0] = 0.0                                          # no number 0
        joint[:, 0, 0] = 0.0                                           # no number 00
        score = (joint * up.numpy()[:, None, None]).sum(0)
        out = np.zeros(99)
        for n in range(1, 100):
            t, u = n // 10, n % 10
            out[n - 1] = score[t, u] + (score[10, u] if n < 10 else 0.0)     # "06" and "6" are the same number
        return out / max(out.sum(), 1e-9)

    def probs(self, crop):
        """Probability of each number 1..99 (index n-1)."""
        p = self._digits(crop)
        if self.model99 is not None:
            xs = np.stack([_crop_input(crop if r is None else cv2.rotate(crop, r)) for r in _ROT])
            with torch.inference_mode():
                q = torch.softmax(self.model99(torch.from_numpy(xs)[:, None]), 1).mean(0).numpy()
            p = (p + q) / 2
        return p

    def read(self, crop, rotations=True):  # noqa: ARG002  (the four rotations are always checked)
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 6:
            return None
        p = self.probs(crop)
        k = int(p.argmax())
        return (k + 1, float(p[k])) if p[k] >= self.min_conf else None


class NumberVote:
    """Multi-frame vote for one target: sum of confidences per number."""

    def __init__(self):
        self.score = {}

    def add(self, reading):
        if reading:
            self.score[reading[0]] = self.score.get(reading[0], 0.0) + reading[1]

    def best(self):
        if not self.score:
            return None, 0.0
        n, s = max(self.score.items(), key=lambda kv: kv[1])
        total = sum(self.score.values())
        return n, s / total if total else 0.0

    def n_votes(self):
        return len(self.score)
