"""Benchmark digit OCR on synthetic number stickers (01-99) vs on-screen digit height.

Until real sticker photos arrive: black bold digits on a white label, random tilt / perspective,
blur, JPEG, lighting. Prints accuracy per digit height so we know what zoom / distance is needed.

  python tools/ocr_bench.py --n 200
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.ocr import NumberReader  # noqa: E402


def sticker(num, digit_h, rng):
    """BGR crop (object-around-label scale) with a 2-digit label whose digits are `digit_h` px tall."""
    s = 4                                                   # draw large, then shrink (anti-aliasing)
    txt = f"{num:02d}"
    font = rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX])
    scale = digit_h * s / 22.0
    th = max(2, int(scale * rng.uniform(2.0, 3.2)))
    (tw, tht), _ = cv2.getTextSize(txt, font, scale, th)
    pad = int(tht * 0.45)
    lab = np.full((tht + 2 * pad, tw + 2 * pad, 3), int(rng.uniform(215, 250)), np.uint8)
    cv2.putText(lab, txt, (pad, pad + tht), font, scale, (20, 20, 20), th, cv2.LINE_AA)
    # background: the object's surface (chair / backpack / extinguisher colours)
    bg_col = rng.choice([(40, 110, 220), (200, 120, 40), (130, 130, 130), (30, 30, 200), (40, 40, 40), (60, 90, 60)])
    H, W = lab.shape[0] * 3, lab.shape[1] * 2
    bg = np.ones((H, W, 3), np.float32) * np.array(bg_col, np.float32)
    bg *= (1 + 0.1 * rng.standard_normal((H, W, 1))).astype(np.float32)
    y0, x0 = (H - lab.shape[0]) // 2, (W - lab.shape[1]) // 2
    bg[y0:y0 + lab.shape[0], x0:x0 + lab.shape[1]] = lab.astype(np.float32)
    # perspective / tilt
    j = 0.15 * min(H, W)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = src + rng.uniform(-j, j, (4, 2)).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    bg = cv2.warpPerspective(bg, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    R = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-20, 20), 1.0)
    bg = cv2.warpAffine(bg, R, (W, H), borderMode=cv2.BORDER_REPLICATE)
    img = cv2.resize(bg, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
    img = img * rng.uniform(0.5, 1.2) + rng.uniform(-20, 20)          # indoor light
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.2))   # focus / motion
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 85))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="samples per digit height")
    ap.add_argument("--heights", type=int, nargs="*", default=[8, 10, 12, 16, 20, 28, 40])
    ap.add_argument("--save", default=None, help="folder to write a few samples")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    reader = NumberReader()
    if args.save:
        Path(args.save).mkdir(parents=True, exist_ok=True)
    for h in args.heights:
        ok = none = wrong = 0
        t0 = time.time()
        for i in range(args.n):
            num = int(rng.integers(1, 100))
            img = sticker(num, h, rng)
            if args.save and i < 6:
                cv2.imwrite(str(Path(args.save) / f"h{h:02d}_{i}_{num:02d}.png"), img)
            r = reader.read(img)
            if r is None:
                none += 1
            elif r[0] == num:
                ok += 1
            else:
                wrong += 1
        dt = (time.time() - t0) / args.n * 1000
        print(f"digit {h:3d} px: correct {ok / args.n:5.1%}  wrong {wrong / args.n:5.1%}  no-read {none / args.n:5.1%}  "
              f"({dt:.0f} ms/crop)", flush=True)


if __name__ == "__main__":
    main()
