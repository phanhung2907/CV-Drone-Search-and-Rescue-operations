"""OCR accuracy on the pasted A4 tags (tags.json from tools/make_tags.py), by tag height on screen.
The live system reads the number from the number_tag box, so this is the number-reading ceiling
given a perfect tag detector.

  python tools/eval_tag_ocr.py data/build/lvis_tag data/build/closeup_tag --n 300
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.ocr import NumberReader  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--scale", type=float, default=1.0, help="downscale crops (simulate farther views)")
    ap.add_argument("--mode", default="fast", choices=["fast", "full"])
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    items = []
    for d in args.dirs:
        t = json.loads((Path(d) / "tags.json").read_text())
        items += [(Path(d) / "images" / k, r) for k, rows in t.items() for r in rows]
    random.Random(0).shuffle(items)
    items = items[:args.n]
    import time
    rd = NumberReader(gpu=not args.cpu, mode=args.mode)
    t0 = time.time()
    bins = {}
    wrong_ex = []
    for p, (x1, y1, x2, y2, num, cls) in items:
        img = cv2.imread(str(p))
        w, h = x2 - x1, y2 - y1
        m = args.margin
        crop = img[int(max(0, y1 - m * h)):int(y2 + m * h), int(max(0, x1 - m * w)):int(x2 + m * w)]
        if args.scale != 1.0:
            crop = cv2.resize(crop, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
            h *= args.scale
        r = rd.read(crop)
        b = "<20" if h < 20 else "20-40" if h < 40 else "40-80" if h < 80 else ">=80"
        s = bins.setdefault(b, [0, 0, 0])
        if r is None:
            s[2] += 1
        elif r[0] == num:
            s[0] += 1
        else:
            s[1] += 1
            wrong_ex.append((num, r[0], round(h)))
    for b in ("<20", "20-40", "40-80", ">=80"):
        if b in bins:
            ok, wr, nr = bins[b]
            n = ok + wr + nr
            print(f"tag height {b:>6} px: n={n:4d}  correct {ok / n:5.1%}  wrong {wr / n:5.1%}  no-read {nr / n:5.1%}")
    print(f"{(time.time() - t0) / len(items) * 1000:.0f} ms per tag ({args.mode}, {'cpu' if args.cpu else 'gpu'})")
    print("wrong examples (true, read, tag_h):", wrong_ex[:15])


if __name__ == "__main__":
    main()
