"""Indoor-final composites: SAM cut-outs of the target types placed into scenes the way the
organisers place them: stools (white / orange / gray), fire extinguishers standing OR lying
(user 2026-11-04), backpacks lying on the floor (the LVIS ones are mostly worn). Optional atrium
railing in front (balusters / glass) since floor-2 objects are seen through it.

  python tools/composite_objects.py --n 1500 --dst data/build/comp_v2
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES, DATA  # noqa: E402

SRC = {"chair_white": DATA / "reused" / "cutouts" / "hex_white",
       "chair_orange": DATA / "reused" / "cutouts" / "hex_orange",
       "chair_gray": DATA / "reused" / "cutouts" / "hex_gray",
       "fire_extinguisher": DATA / "cutouts_obj" / "fire_extinguisher",
       "backpack": DATA / "cutouts_obj" / "backpack"}
# how often each type is placed (extinguishers are the rarest in the real data -> most often here)
WEIGHT = {"chair_white": 1.0, "chair_orange": 1.0, "chair_gray": 1.0, "fire_extinguisher": 2.2, "backpack": 1.3}
# object height as a share of the image height (scene scale varies a lot in the backgrounds)
H_FRAC = {"chair": (0.08, 0.32), "fire_extinguisher": (0.10, 0.38), "backpack": (0.08, 0.30)}


def load(root):
    out = []
    for p in sorted(root.glob("*.png")):
        a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if a is not None and a.ndim == 3 and a.shape[2] == 4:
            ys, xs = np.nonzero(a[..., 3] > 128)
            if len(xs) > 30:
                out.append(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    return out


def rotate_rgba(a, deg):
    h, w = a.shape[:2]
    c = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(c, deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - c[0]
    M[1, 2] += nh / 2 - c[1]
    r = cv2.warpAffine(a, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    ys, xs = np.nonzero(r[..., 3] > 128)
    return r[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else r


def paste(img, rgba, cx, by, h_px, rng):
    """Paste with the object's bottom at (cx, by); returns the tight visible box or None."""
    k = h_px / rgba.shape[0]
    rgba = cv2.resize(rgba, (max(4, int(rgba.shape[1] * k)), max(4, int(h_px))), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        rgba = rgba[:, ::-1]
    h, w = rgba.shape[:2]
    H, W = img.shape[:2]
    x1, y1 = int(cx - w / 2), int(by - h)
    if x1 < 0 or y1 < 0 or x1 + w > W or y1 + h > H:
        return None
    a = np.clip((rgba[..., 3:4].astype(np.float32) / 255.0 - 0.2) / 0.8, 0, 1)
    rgb = rgba[..., :3].astype(np.float32)
    ring = img[max(0, y1 - h // 2):min(H, y1 + h + h // 4), max(0, x1 - w // 2):min(W, x1 + w + w // 2)]
    gain = np.clip(ring.reshape(-1, 3).mean(0) / max(1.0, img.reshape(-1, 3).mean()), 0.6, 1.3)
    rgb = np.clip(rgb * (0.7 + 0.3 * gain) * rng.uniform(0.8, 1.1), 0, 255)
    sh = np.zeros((H, W), np.float32)
    cv2.ellipse(sh, (int(cx), int(by)), (int(w * 0.55), max(2, int(h * 0.07))), 0, 0, 360, 1.0, -1)
    img *= (1 - 0.35 * cv2.GaussianBlur(sh, (0, 0), max(1.0, h * 0.05))[..., None])
    roi = img[y1:y1 + h, x1:x1 + w]
    roi[:] = roi * (1 - a) + rgb * a
    yy, xx = np.nonzero(a[..., 0] > 0.3)
    return (x1 + xx.min(), y1 + yy.min(), x1 + xx.max() + 1, y1 + yy.max() + 1)


def railing(img, rng):
    """Atrium railing across the lower part of the frame: metal balusters + handrail, or a glass
    panel (tint + reflection streaks). Objects behind stay labelled (mostly visible)."""
    H, W = img.shape[:2]
    top = int(H * rng.uniform(0.35, 0.65))
    if rng.random() < 0.6:
        gap = int(W * rng.uniform(0.04, 0.09))
        bw = max(2, int(gap * rng.uniform(0.12, 0.25)))
        col = np.array(rng.choice([(60, 60, 62), (190, 190, 195), (35, 30, 28)]), np.float32) * rng.uniform(0.8, 1.15)
        x = int(rng.uniform(0, gap))
        while x < W:
            img[top:, x:x + bw] = img[top:, x:x + bw] * 0.15 + col * 0.85
            x += gap
        rh = max(3, int(H * rng.uniform(0.012, 0.03)))
        img[top:top + rh] = img[top:top + rh] * 0.2 + col * 0.8
    else:
        tint = np.array(rng.uniform(150, 210, 3), np.float32)
        a = rng.uniform(0.12, 0.28)
        img[top:] = img[top:] * (1 - a) + tint * a
        for _ in range(int(rng.integers(1, 4))):                     # reflection streaks
            x0 = int(rng.uniform(0, W))
            m = np.zeros((H - top, W), np.float32)
            cv2.line(m, (x0, 0), (x0 + int(rng.uniform(-0.3, 0.3) * W), H - top), 1.0, int(W * rng.uniform(0.01, 0.04)))
            m = cv2.GaussianBlur(m, (0, 0), 6)
            img[top:] = img[top:] * (1 - 0.25 * m[..., None]) + 255 * 0.25 * m[..., None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bg", nargs="+", default=[str(DATA / "lvis"), str(DATA / "reused" / "closeup")])
    ap.add_argument("--dst", default=str(DATA / "build" / "comp_v2"))
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--p-railing", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--h-range", type=float, nargs=2, default=None,
                    help="object height as a share of the image height for every type (venue views: 0.04 0.15)")
    ap.add_argument("--repeat", type=int, default=1, help="use every background this many times")
    ap.add_argument("--prefix", default="c2_")
    ap.add_argument("--max-objects", type=int, default=3)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    dst = Path(args.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    cuts = {c: load(p) for c, p in SRC.items()}
    print({c: len(v) for c, v in cuts.items()})
    types = list(cuts)
    probs = np.array([WEIGHT[t] for t in types]) / sum(WEIGHT[t] for t in types)
    bgs = [(Path(b), p, r) for r in range(args.repeat) for b in args.bg
           for p in sorted((Path(b) / "images").glob("*.jpg"))]
    random.shuffle(bgs)
    n_img, cnt = 0, {}
    for root, p, rep_i in bgs:
        if n_img >= args.n:
            break
        img = cv2.imread(str(p))
        if img is None:
            continue
        H, W = img.shape[:2]
        lp = root / "labels" / f"{p.stem}.txt"
        rows = [r for r in lp.read_text().splitlines() if r.strip()] if lp.exists() else []
        boxes = []
        for r in rows:
            c, x, y, w, h = r.split()
            x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
            boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        out = img.astype(np.float32)
        new = list(rows)
        for _ in range(int(rng.integers(1, args.max_objects + 1))):
            cls = types[int(rng.choice(len(types), p=probs))]
            rgba = cuts[cls][int(rng.integers(len(cuts[cls])))]
            lo, hi = args.h_range or H_FRAC["chair" if cls.startswith("chair") else cls]
            h_px = rng.uniform(lo, hi) * H
            if cls == "fire_extinguisher":
                r = rng.random()
                if r < 0.35:                                  # lying on the floor
                    rgba = rotate_rgba(rgba, rng.choice([90, -90]) + rng.normal(0, 6))
                    h_px *= rng.uniform(0.35, 0.55)
                elif r < 0.5:                                 # leaning / tilted
                    rgba = rotate_rgba(rgba, rng.uniform(-25, 25))
            elif cls == "backpack" and rng.random() < 0.3:    # lying flat / on its side
                rgba = rotate_rgba(rgba, rng.choice([90, -90, 180]) + rng.normal(0, 10))
                h_px *= rng.uniform(0.5, 0.8)
            # venue views look down at several galleries: objects can stand anywhere below the top quarter
            cx, by = rng.uniform(0.05, 0.95) * W, rng.uniform(0.25 if args.h_range else 0.55, 0.98) * H
            wguess = h_px * rgba.shape[1] / rgba.shape[0]
            box = (cx - wguess / 2, by - h_px, cx + wguess / 2, by)
            if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in boxes):
                continue
            tb = paste(out, rgba, cx, by, h_px, rng)
            if tb is None:
                continue
            boxes.append(tb)
            new.append(f"{CLASSES.index(cls)} {(tb[0] + tb[2]) / 2 / W:.6f} {(tb[1] + tb[3]) / 2 / H:.6f} "
                       f"{(tb[2] - tb[0]) / W:.6f} {(tb[3] - tb[1]) / H:.6f}")
            cnt[cls] = cnt.get(cls, 0) + 1
        if len(new) == len(rows):
            continue
        if rng.random() < args.p_railing:
            railing(out, rng)
        name = f"{args.prefix}{p.stem}_{rep_i}" if args.repeat > 1 else f"{args.prefix}{p.stem}"
        cv2.imwrite(str(dst / "images" / f"{name}.jpg"), np.clip(out, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
        (dst / "labels" / f"{name}.txt").write_text("\n".join(new) + "\n")
        n_img += 1
    print(f"{n_img} composite images, objects {cnt}")


if __name__ == "__main__":
    main()
