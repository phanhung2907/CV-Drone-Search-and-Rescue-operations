"""More stools in indoor context: paste the SAM cut-outs (white / orange / gray, side views from the
close-ups) into the LVIS images (rooms, corridors, streets with backpacks / extinguishers), away
from the labelled objects, with scene-matched brightness and a soft contact shadow.

  python tools/composite_chairs.py --n 1200
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES, DATA  # noqa: E402

CUT = {"chair_white": "hex_white", "chair_orange": "hex_orange", "chair_gray": "hex_gray"}


def load_cutouts(root):
    out = {}
    for cls, d in CUT.items():
        out[cls] = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in sorted((root / d).glob("*.png"))]
        out[cls] = [c for c in out[cls] if c is not None and c.shape[2] == 4]
    return out


def paste(img, rgba, cx, by, h_px, rng):
    """Paste with the stool's bottom at (cx, by); returns the tight box or None."""
    a0 = rgba[..., 3]
    ys, xs = np.nonzero(a0 > 128)
    if len(xs) < 20:
        return None
    rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    k = h_px / rgba.shape[0]
    rgba = cv2.resize(rgba, (max(4, int(rgba.shape[1] * k)), max(4, int(h_px))), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        rgba = rgba[:, ::-1]
    h, w = rgba.shape[:2]
    H, W = img.shape[:2]
    x1, y1 = int(cx - w / 2), int(by - h)
    if x1 < 0 or y1 < 0 or x1 + w > W or y1 + h > H:
        return None
    a = (rgba[..., 3:4].astype(np.float32) / 255.0)
    a = np.clip((a - 0.2) / 0.8, 0, 1)
    rgb = rgba[..., :3].astype(np.float32)
    # match brightness / colour cast to the surroundings
    ring = img[max(0, y1 - h // 2):min(H, y1 + h + h // 4), max(0, x1 - w // 2):min(W, x1 + w + w // 2)]
    gain = np.clip(ring.reshape(-1, 3).mean(0) / max(1.0, img.reshape(-1, 3).mean()), 0.6, 1.3)
    rgb = np.clip(rgb * (0.7 + 0.3 * gain) * rng.uniform(0.8, 1.1), 0, 255)
    # contact shadow (ellipse under the stool)
    sh = np.zeros((H, W), np.float32)
    cv2.ellipse(sh, (int(cx), int(by)), (int(w * 0.55), max(2, int(h * 0.08))), 0, 0, 360, 1.0, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), max(1.0, h * 0.05))
    img *= (1 - 0.35 * sh[..., None])
    roi = img[y1:y1 + h, x1:x1 + w]
    roi[:] = roi * (1 - a) + rgb * a
    m = a[..., 0] > 0.3
    yy, xx = np.nonzero(m)
    return (x1 + xx.min(), y1 + yy.min(), x1 + xx.max() + 1, y1 + yy.max() + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DATA / "lvis"))
    ap.add_argument("--dst", default=str(DATA / "build" / "lvis_chairs"))
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    src, dst = Path(args.src), Path(args.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    cuts = load_cutouts(DATA / "reused" / "cutouts")
    imgs = sorted((src / "images").glob("*.jpg"))
    random.shuffle(imgs)
    n_img, cnt = 0, {}
    for p in imgs[:args.n]:
        img = cv2.imread(str(p))
        if img is None:
            continue
        H, W = img.shape[:2]
        rows = [r for r in (src / "labels" / f"{p.stem}.txt").read_text().splitlines() if r.strip()]
        boxes = []
        for r in rows:
            c, x, y, w, h = r.split()
            x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
            boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        out = img.astype(np.float32)
        new = list(rows)
        for _ in range(int(rng.integers(1, 4))):
            cls = rng.choice(list(CUT))
            rgba = cuts[cls][int(rng.integers(len(cuts[cls])))]
            h_px = rng.uniform(0.08, 0.35) * H
            cx, by = rng.uniform(0.1, 0.9) * W, rng.uniform(0.55, 0.98) * H        # stools stand on the floor
            box = (cx - h_px * 0.6, by - h_px, cx + h_px * 0.6, by)
            if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in boxes):
                continue
            tb = paste(out, rgba, cx, by, h_px, rng)
            if tb is None:
                continue
            boxes.append(tb)
            c = CLASSES.index(cls)
            new.append(f"{c} {(tb[0] + tb[2]) / 2 / W:.6f} {(tb[1] + tb[3]) / 2 / H:.6f} {(tb[2] - tb[0]) / W:.6f} {(tb[3] - tb[1]) / H:.6f}")
            cnt[cls] = cnt.get(cls, 0) + 1
        if len(new) == len(rows):
            continue
        name = f"c_{p.stem}"
        cv2.imwrite(str(dst / "images" / f"{name}.jpg"), np.clip(out, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
        (dst / "labels" / f"{name}.txt").write_text("\n".join(new) + "\n")
        n_img += 1
    print(f"{n_img} composite images, stools {cnt}")


if __name__ == "__main__":
    main()
