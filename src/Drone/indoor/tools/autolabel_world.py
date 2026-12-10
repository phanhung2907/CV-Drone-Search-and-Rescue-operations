"""YOLO-World pass over a labelled folder:
  1) adds backpack / fire_extinguisher boxes that the old (chairs-only) labels never had, so they
     stop being "background" for the new detector (written to labels_auto/, review before use);
  2) measures zero-shot chair recall against the existing chair labels (is YOLO-World a usable
     fallback detector before our own model is trained?).

  python tools/autolabel_world.py --data data/reused/closeup --sheet work/review/closeup_world
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES, WEIGHTS  # noqa: E402
from indoor.core import iou  # noqa: E402

PROMPTS = {"backpack": "backpack", "school bag": "backpack", "rucksack": "backpack",
           "fire extinguisher": "fire_extinguisher", "stool": "chair", "hexagonal stool": "chair"}


def read_labels(p, w, h):
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            c, x, y, bw, bh = line.split()
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            out.append((int(c), x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--conf", type=float, default=0.30, help="0.25 let a duffel bag through (review 04/11)")
    ap.add_argument("--sheet", default=None, help="folder for review sheets of the added boxes")
    args = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(str(WEIGHTS / "yolov8x-worldv2.pt"))
    prompts = list(PROMPTS)
    m.set_classes(prompts)
    d = Path(args.data)
    out_lab = d / "labels_auto"
    out_lab.mkdir(exist_ok=True)
    chair_ids = {CLASSES.index(c) for c in ("chair_orange", "chair_blue", "chair_gray", "chair_white")}
    n_gt = n_hit = 0
    added = {"backpack": 0, "fire_extinguisher": 0}
    review = []
    for img_p in sorted((d / "images").iterdir()):
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = read_labels(d / "labels" / f"{img_p.stem}.txt", w, h)
        r = m.predict(img, conf=args.conf, imgsz=1280, verbose=False)[0]
        dets = [(*map(float, b), float(c), PROMPTS[prompts[int(k)]])
                for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())]
        chairs = [x for x in dets if x[5] == "chair"]
        for g in gt:
            if g[0] in chair_ids:
                n_gt += 1
                n_hit += any(iou(g[1:], c[:4]) > 0.5 for c in chairs)
        new = []
        for x in sorted(dets, key=lambda x: -x[4]):
            if x[5] == "chair":
                continue
            if any(iou(x[:4], g[1:]) > 0.3 for g in gt) or any(iou(x[:4], n[1:5]) > 0.5 for n in new):
                continue        # overlaps a labelled chair (stool misread as bag) or a duplicate
            new.append((CLASSES.index(x[5]), *x[:4], x[4]))
            added[x[5]] += 1
        rows = [f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                for c, x1, y1, x2, y2 in [g for g in gt] + [n[:5] for n in new]]
        (out_lab / f"{img_p.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        if new and args.sheet:
            vis = img.copy()
            for c, x1, y1, x2, y2, cf in new:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
                cv2.putText(vis, f"{CLASSES[c][:4]} {cf:.2f}", (int(x1), int(y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            review.append((img_p.name, cv2.resize(vis, (480, int(480 * h / w)))))
    print(f"zero-shot chair recall (IoU>0.5): {n_hit}/{n_gt} = {n_hit / max(1, n_gt):.1%}")
    print(f"added boxes: {added} in {len(review)} images -> {out_lab}")
    if args.sheet and review:
        sd = Path(args.sheet)
        if sd.exists():
            shutil.rmtree(sd)
        sd.mkdir(parents=True)
        (sd / "files.txt").write_text("\n".join(n for n, _ in review))
        for i in range(0, len(review), 12):
            tiles = [t for _, t in review[i:i + 12]]
            th = max(t.shape[0] for t in tiles)
            tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
            tiles += [np.zeros_like(tiles[0])] * (12 - len(tiles))
            sheet = np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, 12, 4)])
            cv2.imwrite(str(sd / f"sheet_{i // 12:02d}.jpg"), sheet)


if __name__ == "__main__":
    main()
