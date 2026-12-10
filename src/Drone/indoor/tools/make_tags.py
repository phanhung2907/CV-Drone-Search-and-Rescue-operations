"""Paste the organisers' number tags onto labelled objects: a number 01-99 printed on an A4 sheet
(21 x 29.7 cm) and taped onto the object (user, 2026-11-04). Only tagged objects score; untagged
ones are decoys, so the detector must see both: each object is tagged with probability --p-tag.

Scale from the object's real size (stool ~50 cm high, backpack ~45 cm, extinguisher ~55 cm with a
~15 cm body, so the sheet wraps around it). Output: same YOLO labels + a number_tag box per tag,
and tags.json {image: [[x1, y1, x2, y2, number, object_class], ...]} for OCR evaluation.

  python tools/make_tags.py --src data/reused/closeup --dst data/build/closeup_tag
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES  # noqa: E402

TAG = CLASSES.index("number_tag")
OBJ_H_M = {"chair_orange": 0.50, "chair_blue": 0.50, "chair_gray": 0.50, "chair_white": 0.50,
           "backpack": 0.45, "fire_extinguisher": 0.55}
FONTS = [f"C:/Windows/Fonts/{f}" for f in ("arialbd.ttf", "ariblk.ttf", "arial.ttf", "calibrib.ttf", "timesbd.ttf",
                                            "verdanab.ttf", "tahomabd.ttf", "impact.ttf", "segoeuib.ttf", "consolab.ttf")]
FONTS = [f for f in FONTS if Path(f).exists()]
UNDERLINED = {"6"}          # user 2026-11-04: "số 6 là gạch ở dưới" (ask: 9 too? whole number or the digit?)


def render_sheet(number, rng, portrait):
    """BGR A4 sheet (px) with the number printed large; 2-digit with leading zero most of the time."""
    W, H = (420, 594) if portrait else (594, 420)
    sheet = Image.new("RGB", (W, H), tuple(int(v) for v in rng.uniform(232, 252, 3)))
    d = ImageDraw.Draw(sheet)
    txt = f"{number:02d}" if rng.random() < 0.75 else str(number)
    font_p = FONTS[int(rng.integers(len(FONTS)))]
    # fill ~70-90 % of the sheet width (portrait: two digits side by side)
    size = 400
    for _ in range(12):
        f = ImageFont.truetype(font_p, size)
        x0, y0, x1, y1 = d.textbbox((0, 0), txt, font=f)
        tw, th = x1 - x0, y1 - y0
        k = min(W * rng.uniform(0.70, 0.90) / tw, H * 0.85 / th)
        if abs(k - 1) < 0.03:
            break
        size = max(20, int(size * k))
    f = ImageFont.truetype(font_p, size)
    x0, y0, x1, y1 = d.textbbox((0, 0), txt, font=f)
    col = (10, 10, 10) if rng.random() < 0.85 else tuple(int(v) for v in ((rng.uniform(150, 220), 20, 20)))
    tx, ty = (W - (x1 - x0)) / 2 - x0, (H - (y1 - y0)) / 2 - y0 + rng.uniform(-0.05, 0.05) * H
    d.text((tx, ty), txt, font=f, fill=col)
    if any(ch in UNDERLINED for ch in txt):
        # the organisers underline a 6 (so it is not read as an upside-down 9)
        bx0, by0, bx1, by1 = d.textbbox((tx, ty), txt, font=f)
        th_ = by1 - by0
        gap, thick = th_ * rng.uniform(0.06, 0.12), max(3, th_ * rng.uniform(0.05, 0.09))
        d.rectangle([bx0, by1 + gap, bx1, by1 + gap + thick], fill=col)
    img = cv2.cvtColor(np.array(sheet), cv2.COLOR_RGB2BGR).astype(np.float32)
    # tape strips (semi-transparent, slightly shiny) on 2-4 edges / corners
    for _ in range(int(rng.integers(2, 5))):
        tw_, th_ = int(rng.uniform(0.25, 0.45) * W), int(rng.uniform(0.05, 0.09) * H)
        cx, cy = rng.choice([0.1, 0.5, 0.9]) * W, rng.choice([0.02, 0.98, 0.5]) * H
        box = cv2.boxPoints(((cx, cy), (tw_, th_), rng.uniform(-35, 35))).astype(np.int32)
        m = np.zeros(img.shape[:2], np.float32)
        cv2.fillPoly(m, [box], 1.0)
        tint = np.array(rng.uniform(200, 255, 3), np.float32)
        img = img * (1 - 0.25 * m[..., None]) + tint * 0.25 * m[..., None]
    return img


def paste(img, sheet, quad):
    """Warp the sheet onto quad (4x2, TL TR BR BL) with soft edges and a contact shadow."""
    h, w = sheet.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, np.float32(quad))
    H, W = img.shape[:2]
    warped = cv2.warpPerspective(sheet, M, (W, H), flags=cv2.INTER_AREA)
    m = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
    sh = cv2.GaussianBlur(np.roll(m, 2, axis=(0, 1)), (0, 0), 2.0)
    out = img.astype(np.float32) * (1 - 0.25 * sh[..., None] * (1 - m[..., None]))
    return out * (1 - m[..., None]) + warped * m[..., None]


def tag_object(img, box, cls_name, rng, number):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if min(bw, bh) < 18:
        return img, None
    lying = cls_name == "fire_extinguisher" and bw > 1.3 * bh
    if lying:
        # a lying extinguisher carries its sheet sideways: work in the object's own (rotated) frame,
        # then turn the sheet and its quad by 90 degrees
        sheet = np.ascontiguousarray(np.rot90(render_sheet(number, rng, True), rng.choice([1, 3])))
        m_per_px = OBJ_H_M[cls_name] / bw
        sw, shh = min(0.297 / m_per_px, 0.8 * bw), min(0.21 / m_per_px, 0.95 * bh)
        cx, cy = x1 + bw * rng.uniform(0.4, 0.6), y1 + bh / 2
        quad = np.float32([[cx - sw / 2, cy - shh / 2], [cx + sw / 2, cy - shh / 2],
                           [cx + sw / 2, cy + shh / 2], [cx - sw / 2, cy + shh / 2]])
        quad += rng.normal(0, 0.03 * min(sw, shh), (4, 2)).astype(np.float32)
        reg = img[int(max(0, y1)):int(y2), int(max(0, x1)):int(x2)]
        gain = np.clip(float(np.percentile(reg, 90)) / 235.0, 0.45, 1.1) if reg.size else 1.0
        out = paste(img, sheet * gain * rng.uniform(0.9, 1.05), quad)
        qx, qy = quad[:, 0], quad[:, 1]
        return out, (float(qx.min()), float(qy.min()), float(qx.max()), float(qy.max()))
    m_per_px = OBJ_H_M[cls_name] / bh
    portrait = rng.random() < 0.6 if cls_name != "fire_extinguisher" else True
    sw_m, sh_m = (0.21, 0.297) if portrait else (0.297, 0.21)
    sw, shh = sw_m / m_per_px, sh_m / m_per_px
    if cls_name == "fire_extinguisher":
        sw = min(sw, 0.95 * bw)            # wrapped round a ~15 cm cylinder: only the front shows
    sw, shh = min(sw, 0.95 * bw), min(shh, 0.8 * bh)
    if cls_name.startswith("chair"):
        sw *= rng.uniform(0.55, 1.0)       # on a side face of the hexagon: foreshortened
    cx = x1 + bw / 2 + rng.uniform(-0.15, 0.15) * (bw - sw)
    cy = y1 + bh * rng.uniform(0.35, 0.6)
    sk = rng.uniform(-0.08, 0.08)
    quad = np.float32([[cx - sw / 2, cy - shh / 2 + sk * sw], [cx + sw / 2, cy - shh / 2 - sk * sw],
                       [cx + sw / 2, cy + shh / 2 - sk * sw], [cx - sw / 2, cy + shh / 2 + sk * sw]])
    quad += rng.normal(0, 0.03 * min(sw, shh), (4, 2)).astype(np.float32)        # bent paper
    sheet = render_sheet(number, rng, portrait)
    # match the scene light at the object
    reg = img[int(max(0, y1)):int(y2), int(max(0, x1)):int(x2)]
    gain = np.clip(float(np.percentile(reg, 90)) / 235.0, 0.45, 1.1) if reg.size else 1.0
    sheet = sheet * gain * rng.uniform(0.9, 1.05)
    out = paste(img, sheet, quad)
    qx, qy = quad[:, 0], quad[:, 1]
    return out, (float(qx.min()), float(qy.min()), float(qx.max()), float(qy.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--labels", default=None, help="label folder name inside src (default labels_auto or labels)")
    ap.add_argument("--p-tag", type=float, default=0.6, help="share of valid-type objects that get a tag")
    ap.add_argument("--p-tag-white", type=float, default=0.6,
                    help="white stools are valid targets (organisers 04/11): tagged as often as the others")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="t_")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    src, dst = Path(args.src), Path(args.dst)
    lab_dir = src / (args.labels or ("labels_auto" if (src / "labels_auto").exists() else "labels"))
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    tags, n_img, n_tag = {}, 0, 0
    for p in sorted((src / "images").iterdir()):
        lp = lab_dir / f"{p.stem}.txt"
        rows = [r.split() for r in lp.read_text().splitlines() if r.strip()] if lp.exists() else []
        if not rows:
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        H, W = img.shape[:2]
        out = img.astype(np.float32)
        new_rows, tag_rows = [], []
        for r in rows:
            c, x, y, w, h = int(r[0]), *map(float, r[1:])
            new_rows.append(" ".join(r))
            name = CLASSES[c]
            if name == "number_tag":
                continue
            pt = args.p_tag_white if name == "chair_white" else args.p_tag
            if rng.random() > pt:
                continue
            box = ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)
            num = int(rng.integers(1, 100))
            out, tb = tag_object(out, box, name, rng, num)
            if tb is None:
                continue
            a1, b1, a2, b2 = max(0, tb[0]), max(0, tb[1]), min(W, tb[2]), min(H, tb[3])
            new_rows.append(f"{TAG} {(a1 + a2) / 2 / W:.6f} {(b1 + b2) / 2 / H:.6f} {(a2 - a1) / W:.6f} {(b2 - b1) / H:.6f}")
            tag_rows.append([round(a1, 1), round(b1, 1), round(a2, 1), round(b2, 1), num, name])
            n_tag += 1
        name = f"{args.prefix}{p.stem}"
        cv2.imwrite(str(dst / "images" / f"{name}.jpg"), np.clip(out, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
        (dst / "labels" / f"{name}.txt").write_text("\n".join(new_rows) + "\n")
        if tag_rows:
            tags[f"{name}.jpg"] = tag_rows
        n_img += 1
    (dst / "tags.json").write_text(json.dumps(tags))
    print(f"{src.name} -> {dst.name}: {n_img} images, {n_tag} tags")


if __name__ == "__main__":
    main()
