"""Green stools ("chair_blue" in the rules = the orange stool in green, user 2026-11-04) from the
orange ones: hue-shift the orange pixels INSIDE orange-chair boxes (orange shirts / cones elsewhere
stay orange as negatives) and relabel those boxes chair_blue. Also makes green SAM cut-outs.

  python tools/make_green.py
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES, DATA  # noqa: E402

ORANGE, GREEN = CLASSES.index("chair_orange"), CLASSES.index("chair_blue")


def to_green(bgr, mask, rng):
    """Orange -> green inside mask; keeps shading. Target hue 48-72 (OpenCV 0-180), slightly darker."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    orange = (h >= 2) & (h <= 28) & (s > 70) & mask
    soft = cv2.GaussianBlur(orange.astype(np.float32), (0, 0), 1.0)
    tgt = rng.uniform(48, 72)
    h2 = np.where(soft > 0.01, tgt + (h - 13) * 0.6, h)
    s2 = np.where(soft > 0.01, np.clip(s * rng.uniform(0.8, 1.0), 0, 255), s)
    v2 = np.where(soft > 0.01, np.clip(v * rng.uniform(0.75, 0.95), 0, 255), v)
    out = cv2.cvtColor(np.stack([h2, s2, v2], -1).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    a = soft[..., None]
    return np.clip(out * a + bgr.astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)


def images(src_dir, dst_dir, rng):
    (dst_dir / "images").mkdir(parents=True, exist_ok=True)
    (dst_dir / "labels").mkdir(parents=True, exist_ok=True)
    n = nb = 0
    lab_dir = src_dir / ("labels_auto" if (src_dir / "labels_auto").exists() else "labels")
    for p in sorted((src_dir / "images").iterdir()):
        lp = lab_dir / f"{p.stem}.txt"
        rows = [r.split() for r in lp.read_text().splitlines()] if lp.exists() else []
        if not any(int(r[0]) == ORANGE for r in rows):
            continue
        img = cv2.imread(str(p))
        H, W = img.shape[:2]
        mask = np.zeros((H, W), bool)
        out_rows = []
        for r in rows:
            c, x, y, w, h = int(r[0]), *map(float, r[1:])
            if c == ORANGE:
                x1, y1, x2, y2 = int((x - w / 2) * W), int((y - h / 2) * H), int((x + w / 2) * W), int((y + h / 2) * H)
                mask[max(0, y1):y2, max(0, x1):x2] = True
                c = GREEN
                nb += 1
            out_rows.append(" ".join([str(c)] + r[1:]))
        cv2.imwrite(str(dst_dir / "images" / f"g_{p.name}"), to_green(img, mask, rng), [cv2.IMWRITE_JPEG_QUALITY, 93])
        (dst_dir / "labels" / f"g_{p.stem}.txt").write_text("\n".join(out_rows) + "\n")
        n += 1
    print(f"{src_dir.name} -> {dst_dir.name}: {n} images, {nb} green chairs")


def cutouts(src, dst, rng):
    dst.mkdir(parents=True, exist_ok=True)
    k = 0
    for p in sorted(src.glob("*.png")):
        rgba = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        g = to_green(rgba[..., :3], rgba[..., 3] > 0, rng)
        cv2.imwrite(str(dst / f"g_{p.name}"), np.dstack([g, rgba[..., 3]]))
        k += 1
    print(f"cut-outs: {k} green from {src.name}")


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    random.seed(7)
    for name in ("closeup", "closeup_small"):
        images(DATA / "reused" / name, DATA / "reused" / f"{name}_green", rng)
    cutouts(DATA / "reused" / "cutouts" / "hex_orange", DATA / "reused" / "cutouts" / "hex_green", rng)
