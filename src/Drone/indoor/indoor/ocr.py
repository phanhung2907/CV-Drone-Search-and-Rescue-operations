"""Read the 01-99 number sticker on a detected target.

EasyOCR restricted to digits, run on the detection crop at a few upscales / contrast variants; the
best 1-2 digit reading wins. Model files live in weights/easyocr (no download at competition time:
run `python -m hexdet.ocr` once with internet to fetch them).
"""
import re
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1] / "weights" / "easyocr"


class NumberReader:
    """mode="fast": the detector already found the A4 sheet, so only the recogniser runs on the tag
    crop (no CRAFT text detection: ~10x cheaper, needed on the competition laptop's CPU).
    mode="full": CRAFT detection + recognition on two contrast variants (slow, for evaluation)."""

    def __init__(self, gpu=True, min_conf=0.30, mode="fast"):
        import easyocr
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        self.r = easyocr.Reader(["en"], gpu=gpu, model_storage_directory=str(MODEL_DIR),
                                download_enabled=True, verbose=False)
        self.min_conf, self.mode = min_conf, mode

    @staticmethod
    def digit_box(g):
        """Box of the printed digits on the A4 sheet: dark ink blobs (Otsu on the crop) that are
        tall enough to be digits and do not touch the crop border (object / background)."""
        h, w = g.shape
        _, ink = cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        n, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
        boxes = []
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            if bh < 0.25 * h or bh > 0.98 * h or area < 0.002 * h * w:
                continue
            if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
                continue
            boxes.append((x, y, x + bw, y + bh))
        if not boxes:
            return None
        hmax = max(b[3] - b[1] for b in boxes)
        boxes = [b for b in boxes if b[3] - b[1] >= 0.5 * hmax]    # digits share a height; specks don't
        x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        p = int(0.12 * (y2 - y1))
        # glyphs side by side (an underline under a 6 is wide and flat, not a glyph)
        n_glyphs = sum(1 for b in boxes if (b[2] - b[0]) < 1.5 * (b[3] - b[1]))
        return max(0, x1 - p), max(0, y1 - p), min(w, x2 + p), min(h, y2 + p), n_glyphs

    def _fast(self, crop):
        """Recognise the digits of a tag crop: find the ink, crop tight, grey, height 64."""
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        b = self.digit_box(g)
        self._glyphs = b[4] if b is not None else None
        if b is not None:
            g = g[b[1]:b[3], b[0]:b[2]]
        else:
            h, w = g.shape
            g = g[int(h * 0.08):h - int(h * 0.08), int(w * 0.06):w - int(w * 0.06)]
        if g.size == 0:
            return []
        k = 64.0 / g.shape[0]
        g = cv2.resize(g, (max(16, int(g.shape[1] * k)), 64), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
        return self.r.recognize(g, allowlist="0123456789", detail=1, decoder="greedy")

    def _variants(self, crop):
        h, w = crop.shape[:2]
        k = max(1.0, 96.0 / max(1, min(h, w)))           # small crops: upscale so digits are ~30+ px
        big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else crop
        g = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(g)
        return [big, cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)]

    def read(self, crop, rotations=True):
        """(number 1-99, confidence) or None. A lying fire extinguisher carries its A4 tag sideways:
        if the upright read is weak, the 90 / 270 degree rotations are tried too."""
        best = self._read(crop)
        if rotations and best is None:                      # sideways sheet: nothing readable upright
            for rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
                r = self._read(cv2.rotate(crop, rot)) if crop is not None and crop.size else None
                if r and (best is None or r[1] > best[1]):
                    best = r
        return best if best and best[1] >= self.min_conf else None

    def _read(self, crop):
        if crop is None or crop.size == 0:
            return None
        best = None
        if self.mode == "fast":
            results = self._fast(crop)
        else:
            results = [r for img in self._variants(crop)
                       for r in self.r.readtext(img, allowlist="0123456789", detail=1, paragraph=False,
                                                text_threshold=0.5, low_text=0.3, mag_ratio=1.5)]
        for _, txt, conf in results:
            d = re.sub(r"\D", "", txt)
            if not 1 <= len(d) <= 2:
                continue
            n = int(d)
            if not 1 <= n <= 99:
                continue
            if len(d) == 1:
                # tags are printed 01-99: a lone digit is usually a dropped digit ('85' -> '5')
                conf *= 0.5
            if best is None or conf > best[1]:
                best = (n, float(conf))
        return best if best and best[1] >= self.min_conf else None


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
        return n, s / total if total else 0.0                # (number, share of the vote)

    def n_votes(self):
        return len(self.score)


if __name__ == "__main__":
    NumberReader()
    print("EasyOCR models in", MODEL_DIR, [p.name for p in MODEL_DIR.iterdir()])
