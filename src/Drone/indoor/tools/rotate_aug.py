"""Lying fire extinguishers (user 2026-11-04: "bình cứu hỏa có thể đứng hoặc nằm"): images that
contain one are rotated by 90 deg (random direction), labels and tags.json rotated with them, so the
detector sees horizontal extinguishers and the OCR sideways tags.

  python tools/rotate_aug.py --src data/build/lvis_tag --dst data/build/lvis_tag_rot
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES  # noqa: E402

FE = CLASSES.index("fire_extinguisher")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    src, dst = Path(args.src), Path(args.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    tags = json.loads((src / "tags.json").read_text()) if (src / "tags.json").exists() else {}
    out_tags, n = {}, 0
    for lp in sorted((src / "labels").glob("*.txt")):
        rows = [r.split() for r in lp.read_text().splitlines() if r.strip()]
        if not any(int(r[0]) == FE for r in rows):
            continue
        ip = src / "images" / f"{lp.stem}.jpg"
        img = cv2.imread(str(ip))
        if img is None:
            continue
        H, W = img.shape[:2]
        cw = rng.random() < 0.5
        img2 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE if cw else cv2.ROTATE_90_COUNTERCLOCKWISE)
        new = []
        for c, x, y, w, h in rows:
            x, y, w, h = map(float, (x, y, w, h))
            nx, ny = (1 - y, x) if cw else (y, 1 - x)
            new.append(f"{c} {nx:.6f} {ny:.6f} {h:.6f} {w:.6f}")
        name = f"r_{lp.stem}"
        cv2.imwrite(str(dst / "images" / f"{name}.jpg"), img2, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (dst / "labels" / f"{name}.txt").write_text("\n".join(new) + "\n")
        if f"{lp.stem}.jpg" in tags:
            rr = []
            for x1, y1, x2, y2, num, cls in tags[f"{lp.stem}.jpg"]:
                b = (H - y2, x1, H - y1, x2) if cw else (y1, W - x2, y2, W - x1)
                rr.append([*map(lambda v: round(v, 1), b), num, cls])
            out_tags[f"{name}.jpg"] = rr
        n += 1
    (dst / "tags.json").write_text(json.dumps(out_tags))
    print(f"{src.name} -> {dst.name}: {n} rotated images, {sum(len(v) for v in out_tags.values())} tags")


if __name__ == "__main__":
    main()
