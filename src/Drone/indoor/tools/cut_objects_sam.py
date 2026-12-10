"""SAM 2 cut-outs of labelled objects (box prompts), for compositing: fire extinguishers (few real
examples) and backpacks (LVIS ones are mostly worn; at the final they lie on the floor).

Keeps a cut-out only if the mask fills a sensible share of its box and touches its border little
(occluded / merged masks are dropped). Writes RGBA PNGs + a review sheet.

  python tools/cut_objects_sam.py --cls fire_extinguisher --min-side 40
  python tools/cut_objects_sam.py --cls backpack --min-side 60 --max 500
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES, DATA, WORK  # noqa: E402

SAM_W = Path(__file__).resolve().parents[2] / "hexdet" / "weights" / "sam2.1_b.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA / "lvis"))
    ap.add_argument("--cls", required=True)
    ap.add_argument("--min-side", type=float, default=40)
    ap.add_argument("--max", type=int, default=10000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from ultralytics import SAM
    sam = SAM(str(SAM_W))
    c_id = CLASSES.index(args.cls)
    d = Path(args.data)
    out = Path(args.out or DATA / "cutouts_obj" / args.cls)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for lp in sorted((d / "labels").glob("*.txt")):
        for i, r in enumerate(lp.read_text().splitlines()):
            p = r.split()
            if p and int(p[0]) == c_id:
                jobs.append((lp.stem, i, list(map(float, p[1:]))))
    random.Random(0).shuffle(jobs)
    kept = rej = 0
    tiles = []
    for stem, i, (x, y, w, h) in jobs:
        if kept >= args.max:
            break
        img = cv2.imread(str(d / "images" / f"{stem}.jpg"))
        H, W = img.shape[:2]
        x1, y1, x2, y2 = (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H
        if min(x2 - x1, y2 - y1) < args.min_side:
            continue
        r = sam.predict(img, bboxes=[[x1, y1, x2, y2]], verbose=False)[0]
        if r.masks is None:
            rej += 1
            continue
        m = r.masks.data[0].cpu().numpy().astype(np.uint8)
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        bx1, by1, bx2, by2 = int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))
        mb = m[by1:by2, bx1:bx2]
        fill = mb.mean()
        border = np.concatenate([mb[0], mb[-1], mb[:, 0], mb[:, -1]]).mean()
        outside = (m.sum() - mb.sum()) / max(1, mb.sum())
        if not (0.30 < fill < 0.97) or outside > 0.15 or (bx1 > 1 and by1 > 1 and bx2 < W - 1 and by2 < H - 1 and border > 0.6):
            rej += 1
            continue
        a = cv2.GaussianBlur((mb * 255).astype(np.uint8), (3, 3), 0)
        rgba = np.dstack([img[by1:by2, bx1:bx2], a])
        name = f"{stem}_{i}.png"
        cv2.imwrite(str(out / name), rgba)
        kept += 1
        bg = np.full(rgba.shape[:2] + (3,), (60, 160, 60), np.float32)
        al = rgba[..., 3:4] / 255.0
        tiles.append(cv2.resize((rgba[..., :3] * al + bg * (1 - al)).astype(np.uint8), (110, 110)))
    print(f"{args.cls}: kept {kept} cut-outs, rejected {rej} -> {out}")
    sd = WORK / "review" / f"cut_{args.cls}"
    sd.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(tiles), 120):
        ch = tiles[s:s + 120]
        ch = [t.copy() for t in ch]
        for k, t in enumerate(ch):
            cv2.putText(t, str(s + k), (2, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        ch += [np.zeros((110, 110, 3), np.uint8)] * (120 - len(ch))
        cv2.imwrite(str(sd / f"sheet_{s // 120}.jpg"), np.vstack([np.hstack(ch[j:j + 15]) for j in range(0, 120, 15)]))
    (sd / "files.txt").write_text("\n".join(sorted(p.name for p in out.glob("*.png"))))


if __name__ == "__main__":
    main()
