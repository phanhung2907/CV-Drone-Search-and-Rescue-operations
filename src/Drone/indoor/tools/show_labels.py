"""Draw the YOLO labels on images so a person can check them by eye.

  python tools/show_labels.py                       # 40 random images per source -> work/labeled/<source>/
  python tools/show_labels.py --n 0 --only comp_v2  # every image of one source
"""
import argparse
import random
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES, DATA, WORK  # noqa: E402
from build_dataset import SOURCES  # noqa: E402

COL = {"chair_orange": (0, 140, 255), "chair_gray": (150, 150, 150), "chair_white": (255, 255, 255),
       "backpack": (255, 80, 0), "fire_extinguisher": (0, 0, 255), "number_tag": (0, 220, 0), "chair_blue": (255, 0, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="images per source (0 = all)")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    for folder, labs in SOURCES:
        name = Path(folder).name
        if args.only and name not in args.only:
            continue
        d = DATA / folder
        imgs = sorted((d / "images").glob("*.jpg"))
        if args.n:
            random.Random(0).shuffle(imgs)
            imgs = imgs[:args.n]
        out = WORK / "labeled" / name
        out.mkdir(parents=True, exist_ok=True)
        for p in imgs:
            im = cv2.imread(str(p))
            H, W = im.shape[:2]
            t = max(2, W // 400)
            lp = d / labs / f"{p.stem}.txt"
            for r in (lp.read_text().splitlines() if lp.exists() else []):
                if not r.strip():
                    continue
                c, x, y, w, h = r.split()
                cls = CLASSES[int(c)]
                x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
                p1, p2 = (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2))
                cv2.rectangle(im, p1, p2, (0, 0, 0), t + 2)
                cv2.rectangle(im, p1, p2, COL[cls], t)
                cv2.putText(im, cls, (p1[0], max(12, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (0, 0, 0), t + 2)
                cv2.putText(im, cls, (p1[0], max(12, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, COL[cls], t)
            cv2.imwrite(str(out / p.name), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{name:<18} {len(imgs):5d} images -> {out}")


if __name__ == "__main__":
    main()
