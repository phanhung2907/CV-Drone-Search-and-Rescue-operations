"""Clean the LVIS backpack labels (federated, crowd-sourced):
  1) tiny boxes (min side < --min-side px): label dropped and the region blurred out, so a
     few-pixel backpack is neither a positive nor a confusing "background" example;
  2) CLIP scores every remaining crop "backpack" vs other bags / people / animals; the lowest
     ones go to a review sheet (decisions applied with --drop).

  python tools/clean_lvis_backpacks.py --score            # tiny-box pass + CLIP + review sheets
  python tools/clean_lvis_backpacks.py --drop 3 17 42     # apply review decisions (sheet indices)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES, DATA, WEIGHTS, WORK  # noqa: E402

BP = CLASSES.index("backpack")
PROMPTS = ["a photo of a backpack", "a photo of a rucksack", "a photo of a school bag worn on the back",
           "a photo of a duffel bag", "a photo of a suitcase", "a photo of a handbag", "a photo of a tote bag",
           "a photo of a person's shirt", "a photo of a jacket", "a photo of a cat", "a photo of a dog",
           "a photo of a chair", "a blurry photo of nothing"]
N_POS = 3
REVIEW = WORK / "review" / "lvis_bp_clip"


def boxes(d):
    for lp in sorted((d / "labels").glob("*.txt")):
        rows = lp.read_text().splitlines()
        for i, r in enumerate(rows):
            if r.strip() and int(r.split()[0]) == BP:
                yield lp, i, r


def tiny_pass(d, min_side):
    n = 0
    for lp in sorted((d / "labels").glob("*.txt")):
        rows = [r for r in lp.read_text().splitlines() if r.strip()]
        ip = d / "images" / f"{lp.stem}.jpg"
        img = None
        keep = []
        for r in rows:
            c, x, y, w, h = r.split()
            if int(c) == BP:
                if img is None:
                    img = cv2.imread(str(ip))
                H, W = img.shape[:2]
                bw, bh = float(w) * W, float(h) * H
                if min(bw, bh) < min_side:
                    x1, y1 = int(max(0, (float(x) - float(w) / 2) * W) - 2), int(max(0, (float(y) - float(h) / 2) * H) - 2)
                    x2, y2 = int((float(x) + float(w) / 2) * W) + 3, int((float(y) + float(h) / 2) * H) + 3
                    x1, y1 = max(0, x1), max(0, y1)
                    roi = img[y1:y2, x1:x2]
                    if roi.size:
                        img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (0, 0), max(3.0, max(bw, bh) / 3))
                    n += 1
                    continue
            keep.append(r)
        if img is not None and len(keep) != len(rows):
            cv2.imwrite(str(ip), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lp.write_text("\n".join(keep) + ("\n" if keep else ""))
    return n


def score(d):
    import clip
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, pre = clip.load("ViT-B/32", device=dev, download_root=str(WEIGHTS / "clip"))
    with torch.no_grad():
        t = model.encode_text(clip.tokenize(PROMPTS).to(dev))
        t = t / t.norm(dim=-1, keepdim=True)
    from PIL import Image
    items = []
    for lp, i, r in boxes(d):
        img = cv2.imread(str(d / "images" / f"{lp.stem}.jpg"))
        H, W = img.shape[:2]
        _, x, y, w, h = map(float, r.split())
        x1, y1, x2, y2 = int(max(0, (x - w / 2) * W)), int(max(0, (y - h / 2) * H)), int((x + w / 2) * W), int((y + h / 2) * H)
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        with torch.no_grad():
            f = model.encode_image(pre(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(dev))
            f = f / f.norm(dim=-1, keepdim=True)
            p = (100 * f @ t.T).softmax(-1)[0].cpu().numpy()
        items.append((lp.stem, i, float(p[:N_POS].sum()), PROMPTS[int(p.argmax())]))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA / "lvis"))
    ap.add_argument("--min-side", type=float, default=28)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--review", type=int, default=180, help="lowest-scoring crops put on the review sheets")
    ap.add_argument("--drop", type=int, nargs="*", help="review indices to remove")
    ap.add_argument("--auto-below", type=float, default=None,
                    help="with --drop: also remove and blur every NOT-reviewed box (rank >= --review) whose "
                         "CLIP p(backpack) is below this")
    args = ap.parse_args()
    d = Path(args.data)
    if args.score:
        print("tiny boxes blurred + dropped:", tiny_pass(d, args.min_side))
        items = sorted(score(d), key=lambda it: it[2])
        REVIEW.mkdir(parents=True, exist_ok=True)
        low = items[:args.review]
        json.dump(low, open(REVIEW / "index.json", "w"))
        json.dump(items, open(REVIEW / "all_scores.json", "w"))          # snapshot for --auto-below
        print(f"{len(items)} backpack boxes scored; p(backpack) < 0.5: {sum(1 for it in items if it[2] < 0.5)}")
        tiles = []
        for k, (stem, i, p, top) in enumerate(low):
            img = cv2.imread(str(d / "images" / f"{stem}.jpg"))
            H, W = img.shape[:2]
            _, x, y, w, h = map(float, (d / "labels" / f"{stem}.txt").read_text().splitlines()[i].split())
            x, y, w, h = x * W, y * H, w * W, h * H
            s = max(w, h) * 0.7
            ox, oy = max(0, x - s), max(0, y - s)
            cr = img[int(oy):int(y + s), int(ox):int(x + s)].copy()
            cv2.rectangle(cr, (int(x - w / 2 - ox), int(y - h / 2 - oy)), (int(x + w / 2 - ox), int(y + h / 2 - oy)), (0, 0, 255), 2)
            t = cv2.resize(cr, (130, 130))
            cv2.putText(t, f"{k} {p:.2f}", (2, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
            cv2.putText(t, f"{k} {p:.2f}", (2, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            tiles.append(t)
        for s in range(0, len(tiles), 90):
            ch = tiles[s:s + 90] + [np.zeros((130, 130, 3), np.uint8)] * (90 - len(tiles[s:s + 90]))
            cv2.imwrite(str(REVIEW / f"sheet_{s // 90}.jpg"), np.vstack([np.hstack(ch[j:j + 15]) for j in range(0, 90, 15)]))
    if args.drop is not None:
        low = json.load(open(REVIEW / "index.json"))
        per, blur = {}, {}
        for k in args.drop:                                   # reviewed: not a backpack -> negative
            per.setdefault(low[k][0], set()).add(low[k][1])
        n_auto = 0
        if args.auto_below is not None:
            allv = json.load(open(REVIEW / "all_scores.json"))
            for stem, i, pb, _ in allv[args.review:]:
                if pb < args.auto_below:                      # unreviewed + doubtful -> blurred out
                    per.setdefault(stem, set()).add(i)
                    blur.setdefault(stem, set()).add(i)
                    n_auto += 1
        for stem, rm in per.items():
            lp = d / "labels" / f"{stem}.txt"
            rows = lp.read_text().splitlines()
            if stem in blur:
                ip = d / "images" / f"{stem}.jpg"
                img = cv2.imread(str(ip))
                H, W = img.shape[:2]
                for j in blur[stem]:
                    _, x, y, w, h = map(float, rows[j].split())
                    x1, y1 = max(0, int((x - w / 2) * W)), max(0, int((y - h / 2) * H))
                    x2, y2 = int((x + w / 2) * W) + 1, int((y + h / 2) * H) + 1
                    img[y1:y2, x1:x2] = cv2.GaussianBlur(img[y1:y2, x1:x2], (0, 0), max(4.0, max(w * W, h * H) / 4))
                cv2.imwrite(str(ip), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            keep = [r for j, r in enumerate(rows) if j not in rm]
            lp.write_text("\n".join(keep) + ("\n" if keep else ""))
        print("removed", sum(len(v) for v in per.values()), f"boxes ({n_auto} unreviewed below {args.auto_below}, blurred)")


if __name__ == "__main__":
    main()
