import os
import sys
import json
import time
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

# Paths
INDOOR_DIR = r"E:\final-drone\indoor-map\Xe Bay Hackathon [05-11-2026 22_59] (2)"
DRONE_LABEL_DIR = r"E:\final-drone\Drone Label.v2i.yolo26"
BACKPACK_DIR = r"E:\final-drone\Backpacks_Dataset.v2i.yolo26"
EXTINGUISHER_DIR = r"E:\final-drone\FireExtinguisher.v1i.yolo26"
OUT_DIR = r"E:\final-drone\new_data"

# Portrait images requiring exact 90-degree rotation
ROT_CW = {
    "2aoboraya8mjtehacvxpllwoi3irpl6lnabp3fbe116.jpg",
    "2aoboraya9jrprgsaqjitierdh0wmmoyh9f0srse132.jpg",
    "2aoborayaae3k1diycnhhy3wueaaddubbxdrtcd2133.jpg",
    "2aoborayaafstbwx5fqa66wijiom5229maxi9f0c134.jpg",
}
ROT_CCW = {
    "2aoboraya8znwpppf4brrabscnst0vdd9u48xdko117.jpg",
    "2aoborayaaey7xatnef70srfl8wsrknaherdqmvu118.jpg",
    "2aoborayaagd3vuztezekkkacaztqjwwmi8mqtwc121.jpg",
}


def load_chair_sprites():
    """
    Extract clean multi-angle hexagonal chair sprites for:
      0: Cam (Orange)
      1: Trang (White)
      2: Xam (Gray)
    Normalized to strict 1:1:1 pixel dimensions at each viewing angle.
    Returns dict: angle_idx -> {cls_id: [rgba_orig, rgba_flipped]}
    and angle_aspects: angle_idx -> height/width ratio.
    """
    img_dir = os.path.join(DRONE_LABEL_DIR, "train", "images")
    lbl_dir = os.path.join(DRONE_LABEL_DIR, "train", "labels")

    angle_specs = [
        ("image002_png", 160, 115),  # 0: low-mid oblique (upper corridors)
        ("image107_png", 160, 151),  # 1: mid oblique (mid corridors & atrium)
        ("image189_png", 160, 151),  # 2: high oblique (foreground / steeper look-down)
    ]

    chair_bank = {}
    angle_aspects = {}

    for angle_idx, (base, target_w, target_h) in enumerate(angle_specs):
        best = {}
        for fname in sorted(os.listdir(lbl_dir)):
            if fname.split(".rf.")[0] != base:
                continue
            img_path = os.path.join(img_dir, fname[:-4] + ".jpg")
            if not os.path.exists(img_path):
                continue
            im = Image.open(img_path).convert("RGB")
            mean_val = np.array(im).mean()
            w, h = im.size
            with open(os.path.join(lbl_dir, fname)) as f:
                for line_idx, line in enumerate(f):
                    # Skip duplicate mislabeled polygon on image107_png line 2
                    if base == "image107_png" and line_idx == 2:
                        continue
                    parts = line.strip().split()
                    cls = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                    if len(coords) <= 4:
                        continue
                    pts = [(coords[i] * w, coords[i + 1] * h) for i in range(0, len(coords), 2)]
                    mask = Image.new("L", (w, h), 0)
                    ImageDraw.Draw(mask).polygon(pts, fill=255)
                    m_arr = ndimage.binary_erosion(np.array(mask) > 127, iterations=1)
                    m_arr = np.clip(
                        ndimage.gaussian_filter(m_arr.astype(np.float32), sigma=0.65) * 255.0,
                        0,
                        255,
                    ).astype(np.uint8)
                    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                    x0, y0 = max(0, int(min(xs))), max(0, int(min(ys)))
                    x1, y1 = min(w, int(max(xs)) + 1), min(h, int(max(ys)) + 1)
                    crop_rgba = im.crop((x0, y0, x1, y1))
                    crop_rgba.putalpha(Image.fromarray(m_arr[y0:y1, x0:x1]))
                    score = (1.0 if 110 < mean_val < 205 else 0.2) * (x1 - x0)
                    if cls not in best or score > best[cls][0]:
                        norm_rgba = crop_rgba.resize((target_w, target_h), Image.Resampling.LANCZOS)
                        best[cls] = (score, norm_rgba)

        chair_bank[angle_idx] = {}
        for cls in [0, 1, 2]:
            orig = best[cls][1]
            flipped = orig.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            chair_bank[angle_idx][cls] = [orig, flipped]
        angle_aspects[angle_idx] = target_h / float(target_w)

    return chair_bank, angle_aspects


def extract_backpacks(max_items=260):
    """
    Extract clean RGBA cutouts of distinct backpacks from Backpacks_Dataset.v2i.yolo26.
    Deduplicates by source filename prefix so every item is a distinct physical backpack.
    """
    img_dir = os.path.join(BACKPACK_DIR, "train", "images")
    lbl_dir = os.path.join(BACKPACK_DIR, "train", "labels")

    by_base = {}
    for fname in sorted(os.listdir(lbl_dir)):
        if not fname.endswith(".txt"):
            continue
        base = fname.split(".rf.")[0]
        if base not in by_base:
            by_base[base] = fname

    candidates = []
    for base, fname in by_base.items():
        with open(os.path.join(lbl_dir, fname)) as f:
            lines = [l.strip().split() for l in f if l.strip()]
        if len(lines) != 1:
            continue
        coords = [float(x) for x in lines[0][1:]]
        if len(coords) == 4:
            cx, cy, bw, bh = coords
        else:
            xs, ys = coords[0::2], coords[1::2]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            bw, bh = max(xs) - min(xs), max(ys) - min(ys)

        if bw < 0.15 or bh < 0.20 or bw > 0.94 or bh > 0.94:
            continue
        if cx - bw / 2 < 0.02 or cy - bh / 2 < 0.02 or cx + bw / 2 > 0.98 or cy + bh / 2 > 0.98:
            continue
        aspect = bh / (bw + 1e-6)
        if not (0.85 <= aspect <= 1.75):
            continue

        img_path = os.path.join(img_dir, fname[:-4] + ".jpg")
        if not os.path.exists(img_path):
            continue
        arr = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
        h, w = arr.shape[:2]

        pad = 6
        x0, y0 = max(0, int((cx - bw / 2) * w) - pad), max(0, int((cy - bh / 2) * h) - pad)
        x1, y1 = min(w, int((cx + bw / 2) * w) + pad), min(h, int((cy + bh / 2) * h) + pad)
        crop = arr[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        if ch < 55 or cw < 35:
            continue

        border_mask = np.zeros((ch, cw), dtype=bool)
        border_mask[:3, :] = border_mask[-3:, :] = border_mask[:, :3] = border_mask[:, -3:] = True
        border_pixels = crop[border_mask]
        bg_med = np.median(border_pixels, axis=0)
        bg_std = np.std(border_pixels)
        if np.min(bg_med) < 225 or bg_std > 17:
            continue

        diff = np.max(np.abs(crop - bg_med[None, None, :]), axis=2)
        sat = np.max(crop, axis=2) - np.min(crop, axis=2)
        is_bg_color = (diff < 28) & (sat < 22)

        labeled_bg, num_bg = ndimage.label(is_bg_color)
        border_labels = np.unique(labeled_bg[border_mask])
        border_labels = border_labels[border_labels > 0]
        ext_bg = np.isin(labeled_bg, border_labels)

        # Also remove enclosed pure-white handle/strap loops (>= 45px of pure bg white)
        strict_white = (diff < 16) & (sat < 12)
        labeled_sw, num_sw = ndimage.label(strict_white & (~ext_bg))
        if num_sw > 0:
            sw_sizes = ndimage.sum(strict_white & (~ext_bg), labeled_sw, range(1, num_sw + 1))
            large_loop_labels = np.where(np.array(sw_sizes) >= 45)[0] + 1
            if len(large_loop_labels) > 0:
                ext_bg = ext_bg | np.isin(labeled_sw, large_loop_labels)

        fg_mask = ~ext_bg
        labeled_fg, num_fg = ndimage.label(fg_mask)
        if num_fg == 0:
            continue
        sizes = ndimage.sum(fg_mask, labeled_fg, range(1, num_fg + 1))
        fg_mask = labeled_fg == (np.argmax(sizes) + 1)

        fill_ratio = fg_mask.mean()
        if not (0.24 <= fill_ratio <= 0.85):
            continue

        fg_eroded = ndimage.binary_erosion(fg_mask, iterations=1)
        if fg_eroded.mean() < 0.18:
            continue
        alpha = np.clip(
            ndimage.gaussian_filter(fg_eroded.astype(np.float32), sigma=0.65) * 255.0, 0, 255
        ).astype(np.uint8)

        ys_nz, xs_nz = np.where(alpha > 16)
        if len(xs_nz) < 120:
            continue
        tx0, tx1, ty0, ty1 = xs_nz.min(), xs_nz.max() + 1, ys_nz.min(), ys_nz.max() + 1
        rgba = np.dstack([crop[ty0:ty1, tx0:tx1].astype(np.uint8), alpha[ty0:ty1, tx0:tx1]])
        im_rgba = Image.fromarray(rgba)
        im_rgba.thumbnail((160, 160), Image.Resampling.LANCZOS)
        candidates.append((bg_std, base, im_rgba))

    candidates.sort(key=lambda x: x[0])
    return [(base, im) for _, base, im in candidates[:max_items]]


def extract_extinguishers(max_items=140):
    """
    Extract clean RGBA cutouts of distinct fire extinguishers from FireExtinguisher.v1i.yolo26.
    Removes both exterior studio background and interior enclosed hose-loop white regions.
    """
    img_dir = os.path.join(EXTINGUISHER_DIR, "train", "images")
    lbl_dir = os.path.join(EXTINGUISHER_DIR, "train", "labels")

    by_base = {}
    for fname in sorted(os.listdir(lbl_dir)):
        if not fname.endswith(".txt"):
            continue
        base = fname.split(".rf.")[0]
        if base not in by_base:
            by_base[base] = fname

    candidates = []
    for base, fname in by_base.items():
        with open(os.path.join(lbl_dir, fname)) as f:
            lines = [l.strip().split() for l in f if l.strip()]
        if not (1 <= len(lines) <= 2):
            continue

        boxes = [[float(x) for x in l[1:5]] for l in lines if len(l) == 5]
        if len(boxes) != len(lines):
            continue
        if len(boxes) == 2:
            b1, b2 = boxes[0], boxes[1]
            if abs(b1[0] - b2[0]) < (b1[2] + b2[2]) * 0.55:
                continue

        img_path = os.path.join(img_dir, fname[:-4] + ".jpg")
        if not os.path.exists(img_path):
            continue
        arr = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
        h, w = arr.shape[:2]

        for obj_i, (cx, cy, bw, bh) in enumerate(boxes):
            if bw < 0.07 or bh < 0.25:
                continue
            aspect = bh / (bw + 1e-6)
            if not (1.05 <= aspect <= 4.2):
                continue

            pad = 8
            x0, y0 = max(0, int((cx - bw / 2) * w) - pad), max(0, int((cy - bh / 2) * h) - pad)
            x1, y1 = min(w, int((cx + bw / 2) * w) + pad), min(h, int((cy + bh / 2) * h) + pad)
            crop = arr[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            if ch < 70 or cw < 25:
                continue

            lr_mask = np.zeros((ch, cw), dtype=bool)
            lr_mask[:, :3] = lr_mask[:, -3:] = True
            border_mask = lr_mask.copy()
            border_mask[:2, :] = border_mask[-2:, :] = True

            lr_pixels = crop[lr_mask]
            bg_med = np.median(lr_pixels, axis=0)
            bg_std = np.std(lr_pixels)
            if np.min(bg_med) < 225 or bg_std > 18:
                continue

            diff = np.max(np.abs(crop - bg_med[None, None, :]), axis=2)
            sat = np.max(crop, axis=2) - np.min(crop, axis=2)
            is_bg_color = (diff < 30) & (sat < 24)

            labeled_bg, _ = ndimage.label(is_bg_color)
            border_labels = np.unique(labeled_bg[border_mask])
            border_labels = border_labels[border_labels > 0]
            ext_bg = np.isin(labeled_bg, border_labels)

            # Remove interior white hose loops (>= 30px of pure background white)
            strict_white = (diff < 20) & (sat < 16)
            labeled_sw, num_sw = ndimage.label(strict_white & (~ext_bg))
            if num_sw > 0:
                sw_sizes = ndimage.sum(strict_white & (~ext_bg), labeled_sw, range(1, num_sw + 1))
                loop_labels = np.where(np.array(sw_sizes) >= 30)[0] + 1
                if len(loop_labels) > 0:
                    ext_bg = ext_bg | np.isin(labeled_sw, loop_labels)

            fg_mask = ~ext_bg
            labeled_fg, num_fg = ndimage.label(fg_mask)
            if num_fg == 0:
                continue
            sizes = ndimage.sum(fg_mask, labeled_fg, range(1, num_fg + 1))
            fg_mask = labeled_fg == (np.argmax(sizes) + 1)

            fg_pixels = crop[fg_mask]
            redness = np.mean((fg_pixels[:, 0] > 110) & (fg_pixels[:, 0] > fg_pixels[:, 1] * 1.35))
            if redness < 0.28:
                continue

            fg_eroded = ndimage.binary_erosion(fg_mask, iterations=1)
            if fg_eroded.mean() < 0.15:
                continue
            alpha = np.clip(
                ndimage.gaussian_filter(fg_eroded.astype(np.float32), sigma=0.65) * 255.0, 0, 255
            ).astype(np.uint8)
            ys_nz, xs_nz = np.where(alpha > 16)
            if len(xs_nz) < 120:
                continue
            tx0, tx1, ty0, ty1 = xs_nz.min(), xs_nz.max() + 1, ys_nz.min(), ys_nz.max() + 1
            if (ty1 - ty0) / (tx1 - tx0 + 1e-6) < 1.45:
                continue
            # Ensure fire extinguisher is upright (not photographed diagonally)
            cx_m, cy_m = xs_nz.mean(), ys_nz.mean()
            dx, dy = xs_nz - cx_m, ys_nz - cy_m
            cov_xy = np.mean(dx * dy)
            var_y = np.mean(dy * dy) + 1e-6
            tilt_deg = abs(np.degrees(np.arctan2(cov_xy, var_y)))
            if tilt_deg > 5.5:
                continue
            # Also exclude neon pink/magenta cylinders (require realistic red R > G*1.6 and R > B*1.5)
            red_body = (fg_pixels[:, 0] > 120) & (fg_pixels[:, 0] > fg_pixels[:, 1] * 1.6) & (fg_pixels[:, 0] > fg_pixels[:, 2] * 1.55)
            if np.mean(red_body) < 0.25:
                continue
            rgba = np.dstack([crop[ty0:ty1, tx0:tx1].astype(np.uint8), alpha[ty0:ty1, tx0:tx1]])
            im_rgba = Image.fromarray(rgba)
            im_rgba.thumbnail((160, 180), Image.Resampling.LANCZOS)
            candidates.append((bg_std, f"{base}_{obj_i}", im_rgba))

    candidates.sort(key=lambda x: x[0])
    return [(uid, im) for _, uid, im in candidates[:max_items]]


def shift_up_range(mask, min_dy, max_dy):
    out = mask.copy() if min_dy == 0 else np.zeros_like(mask)
    for dy in range(max(1, min_dy), max_dy + 1, 3):
        out[:-dy, :] |= mask[dy:, :]
    return out


def shift_down_range(mask, min_dy, max_dy):
    out = mask.copy() if min_dy == 0 else np.zeros_like(mask)
    for dy in range(max(1, min_dy), max_dy + 1, 3):
        out[dy:, :] |= mask[:-dy, :]
    return out


def load_bg_and_floor_masks(fname):
    """
    Load an indoor-map image, apply exact orientation correction for the 7 portrait images,
    and compute walkable corridor & stone atrium floor masks at 1/4 resolution.
    """
    im = Image.open(os.path.join(INDOOR_DIR, fname)).convert("RGB")
    if fname in ROT_CW:
        im = im.transpose(Image.Transpose.ROTATE_270)
    elif fname in ROT_CCW:
        im = im.transpose(Image.Transpose.ROTATE_90)

    w0, h0 = im.size
    sw, sh = 640, int(round(640 * h0 / w0))
    small = np.array(im.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
    r, g, b = small[:, :, 0], small[:, :, 1], small[:, :, 2]
    val = np.maximum(np.maximum(r, g), b)
    min_rgb = np.minimum(np.minimum(r, g), b)
    sat = (val - min_rgb) / (val + 1e-5)

    mean_v = ndimage.uniform_filter(val, size=7)
    std_v = np.sqrt(np.maximum(0, ndimage.uniform_filter(val * val, size=7) - mean_v * mean_v))

    white_parapet = (val >= 145) & (sat < 0.075) & ((r - b) < 14) & (std_v < 15)
    white_parapet = ndimage.binary_opening(white_parapet, structure=np.ones((6, 6)))

    windows = ndimage.binary_opening((val < 82) & (std_v < 26), structure=np.ones((8, 8)))
    brown_wood = (val < 125) & (sat > 0.24) & (r > g + 10) & (g >= b)
    brown_wood = ndimage.binary_closing(brown_wood, structure=np.ones((2, 15)))
    wall_feature = ndimage.binary_closing(windows | brown_wood, structure=np.ones((3, 45)))
    window_band = ndimage.binary_closing(windows, structure=np.ones((3, 35)))

    cream = (
        (val >= 128)
        & (val <= 226)
        & (r >= g + 2)
        & (g >= b + 4)
        & ((r - b) >= 14)
        & ((r - b) <= 65)
        & (sat >= 0.07)
        & (sat <= 0.35)
        & (std_v <= 18)
    )
    corridor_floor = (
        cream
        & shift_up_range(white_parapet, 18, 100)
        & (~shift_down_range(white_parapet, 0, 44))
        & (~shift_up_range(wall_feature, 0, 68))
        & (~shift_down_range(window_band, 0, 32))
        & (~white_parapet)
    )

    mean_r21 = ndimage.uniform_filter(r, size=21)
    mean_g21 = ndimage.uniform_filter(g, size=21)
    mean_b21 = ndimage.uniform_filter(b, size=21)
    mean_v21 = ndimage.uniform_filter(val, size=21)
    std_v21 = np.sqrt(np.maximum(0, ndimage.uniform_filter(val * val, size=21) - mean_v21 * mean_v21))
    stone_floor = (
        (mean_v21 >= 80)
        & (mean_v21 <= 155)
        & (std_v21 >= 22)
        & (std_v21 <= 52)
        & (mean_r21 >= mean_g21 - 1)
        & (mean_g21 >= mean_b21 + 2)
        & ((mean_r21 - mean_b21) <= 28)
        & (~white_parapet)
    )
    stone_floor = ndimage.binary_opening(stone_floor, structure=np.ones((15, 15)))

    for m in (corridor_floor, stone_floor):
        m[: int(sh * 0.14), :] = False
        m[int(sh * 0.92) :, :] = False
        m[:, : int(sw * 0.05)] = False
        m[:, int(sw * 0.95) :] = False

    corridor_clean = ndimage.binary_erosion(
        ndimage.binary_closing(corridor_floor, structure=np.ones((5, 5))),
        structure=np.ones((4, 4)),
    )
    # Remove any tall skinny vertical wall fragments from corridor_clean
    lbl_c, num_c = ndimage.label(corridor_clean)
    for cid in range(1, num_c + 1):
        ys_c, xs_c = np.where(lbl_c == cid)
        if len(xs_c) < 60 or (ys_c.max() - ys_c.min()) > 1.35 * (xs_c.max() - xs_c.min() + 1):
            corridor_clean[lbl_c == cid] = False

    stone_clean = ndimage.binary_erosion(
        ndimage.binary_closing(stone_floor, structure=np.ones((5, 5))),
        structure=np.ones((5, 5)),
    )

    if (corridor_clean | stone_clean).sum() < 1200:
        # Fallback if strict window filter removed too much on a close-up corridor shot
        corridor_clean = ndimage.binary_erosion(
            cream & shift_up_range(white_parapet, 16, 110) & (~shift_up_range(wall_feature, 0, 50)) & (~white_parapet),
            structure=np.ones((4, 4)),
        )

    railing_zone = corridor_clean & shift_up_range(white_parapet, 16, 30)

    return im, corridor_clean, stone_clean, railing_zone, mean_v


def adjust_sprite_lighting(rgba_im, local_lum, rng):
    """Harmonize sprite brightness slightly with local floor brightness while preserving color."""
    arr = np.array(rgba_im, dtype=np.float32)
    gain = np.clip(0.80 + 0.25 * (local_lum / 185.0) + rng.uniform(-0.04, 0.04), 0.76, 1.06)
    arr[:, :, :3] = np.clip(arr[:, :, :3] * gain, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def paste_with_contact_shadow(canvas, sprite_rgba, x_foot, y_foot):
    """
    Paste sprite_rgba onto RGB canvas so its bottom-center rests at (x_foot, y_foot),
    with a soft realistic contact shadow and ambient floor occlusion beneath it.
    """
    sw, sh = sprite_rgba.size
    x0 = int(round(x_foot - sw / 2.0))
    y0 = int(round(y_foot - sh))
    cw, ch = canvas.size
    if x0 < 0 or y0 < 0 or x0 + sw > cw or y0 + sh > ch:
        return False

    # Create contact shadow patch around base
    pad_x = max(8, int(sw * 0.25))
    pad_y = max(6, int(sh * 0.18))
    sx0 = max(0, x0 - pad_x)
    sy0 = max(0, y0 + int(sh * 0.65))
    sx1 = min(cw, x0 + sw + pad_x)
    sy1 = min(ch, y0 + sh + pad_y)

    if sx1 > sx0 and sy1 > sy0:
        sub_w, sub_h = sx1 - sx0, sy1 - sy0
        shadow = Image.new("L", (sub_w, sub_h), 0)
        draw = ImageDraw.Draw(shadow)
        # Main contact ellipse right under the bottom edge of the object
        ex0 = (x0 - sx0) + int(sw * 0.06)
        ex1 = (x0 - sx0) + int(sw * 0.96)
        ey0 = (y0 + sh - sy0) - int(sh * 0.16)
        ey1 = (y0 + sh - sy0) + int(sh * 0.08)
        draw.ellipse([ex0, ey0, ex1, ey1], fill=115)
        # Slightly wider ambient penumbra
        draw.ellipse(
            [ex0 - int(sw * 0.06), ey0 - 2, ex1 + int(sw * 0.10), ey1 + int(sh * 0.05)],
            fill=65,
        )
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(2.5, sw * 0.065)))
        sub_rgb = np.array(canvas.crop((sx0, sy0, sx1, sy1)), dtype=np.float32)
        sh_alpha = (np.array(shadow, dtype=np.float32) / 255.0)[:, :, None]
        sub_darkened = np.clip(sub_rgb * (1.0 - 0.55 * sh_alpha), 0, 255).astype(np.uint8)
        canvas.paste(Image.fromarray(sub_darkened), (sx0, sy0))

    canvas.paste(sprite_rgba, (x0, y0), sprite_rgba)
    return True


def generate_composite_scene(
    bg_im,
    corridor_mask,
    stone_mask,
    railing_mask,
    mean_v_map,
    chair_bank,
    angle_aspects,
    backpacks,
    extinguishers,
    rng,
    scene_mode="mixed",
):
    """
    Generate a single composite scene with >= 20 objects (21..26), guaranteed all 5 classes,
    distinct backpacks & fire extinguishers within the image, and 1:1:1 chair scale.
    """
    w0, h0 = bg_im.size
    sh, sw = corridor_mask.shape

    # Choose total object count in [21, 26] (always >= 20)
    total_objs = rng.randint(21, 26)
    # Guarantee at least 3-5 of every class (0:Cam, 1:Trang, 2:Xam, 3:backpack, 4:extinguisher)
    counts = {0: 4, 1: 4, 2: 4, 3: 4, 4: 4}
    rem = total_objs - 20
    for _ in range(rem):
        c = rng.choice([0, 1, 2, 3, 4])
        counts[c] += 1

    # Sample DISTINCT backpacks and DISTINCT fire extinguishers without replacement
    chosen_bps = rng.sample(backpacks, counts[3])
    chosen_fes = rng.sample(extinguishers, counts[4])

    obj_specs = []
    for c in [0, 1, 2]:
        for _ in range(counts[c]):
            obj_specs.append(("chair", c, None))
    for bp_uid, bp_im in chosen_bps:
        obj_specs.append(("backpack", 3, (bp_uid, bp_im)))
    for fe_uid, fe_im in chosen_fes:
        obj_specs.append(("extinguisher", 4, (fe_uid, fe_im)))
    rng.shuffle(obj_specs)

    # Candidate floor pixels at 1/4 scale
    corr_ys, corr_xs = np.where(corridor_mask)
    stone_ys, stone_xs = np.where(stone_mask)
    rail_ys, rail_xs = np.where(railing_mask)

    all_Mask = corridor_mask | stone_mask
    all_ys, all_xs = np.where(all_Mask)

    def sample_floor_point(prefer_railing=False):
        if prefer_railing and len(rail_xs) > 80 and rng.random() < 0.55:
            idx = rng.randrange(len(rail_xs))
            sx, sy = rail_xs[idx], rail_ys[idx]
        elif len(corr_xs) > 250 and (len(stone_xs) == 0 or rng.random() < 0.72):
            idx = rng.randrange(len(corr_xs))
            sx, sy = corr_xs[idx], corr_ys[idx]
        else:
            idx = rng.randrange(len(all_xs))
            sx, sy = all_xs[idx], all_ys[idx]
        fx = int((sx + rng.uniform(-0.4, 0.4)) * (w0 / float(sw)))
        fy = int((sy + rng.uniform(-0.4, 0.4)) * (h0 / float(sh)))
        is_stone = bool(stone_mask[sy, sx])
        local_lum = float(mean_v_map[sy, sx])
        return fx, fy, is_stone, local_lum

    def compute_chair_base_w(fx, fy, is_stone):
        y_norm = fy / float(h0)
        if is_stone:
            return w0 * (0.023 + 0.008 * y_norm)
        return w0 * (0.023 + 0.020 * (y_norm ** 1.15))

    # Build cluster anchors so some objects form natural 2-3 item groupings while others are distributed
    num_clusters = rng.randint(4, 7)
    anchors = [sample_floor_point(prefer_railing=(scene_mode == "railing")) for _ in range(num_clusters)]

    placed = []  # list of dicts: x_foot, y_foot, w, h, bbox, cls, sprite, uid
    for idx, (kind, cls_id, payload) in enumerate(obj_specs):
        success = False
        for attempt in range(250):
            if attempt < 110 and rng.random() < 0.58 and anchors:
                ax, ay, _, _ = rng.choice(anchors)
                # Offset around cluster anchor along floor
                ox = int(ax + rng.uniform(-w0 * 0.085, w0 * 0.085))
                oy = int(ay + rng.uniform(-h0 * 0.038, h0 * 0.038))
                sx = np.clip(int(ox * sw / float(w0)), 0, sw - 1)
                sy = np.clip(int(oy * sh / float(h0)), 0, sh - 1)
                if not all_Mask[sy, sx]:
                    fx, fy, is_stone, local_lum = sample_floor_point(prefer_railing=(scene_mode == "railing"))
                else:
                    fx, fy = ox, oy
                    is_stone = bool(stone_mask[sy, sx])
                    local_lum = float(mean_v_map[sy, sx])
            else:
                fx, fy, is_stone, local_lum = sample_floor_point(prefer_railing=(scene_mode == "railing"))

            base_chair_w = compute_chair_base_w(fx, fy, is_stone)
            # Relax scale slightly only if retries are high
            if attempt > 160:
                base_chair_w *= 0.88

            y_norm = fy / float(h0)
            if not is_stone and y_norm < 0.42:
                angle_idx = 0
            elif is_stone or y_norm < 0.68:
                angle_idx = 1
            else:
                angle_idx = 2

            if kind == "chair":
                # Strict 1:1:1 physical dimensions across Cam(0), Trang(1), Xam(2)
                obj_w = max(28, int(round(base_chair_w)))
                obj_h = max(22, int(round(base_chair_w * angle_aspects[angle_idx])))
                raw_sprite = rng.choice(chair_bank[angle_idx][cls_id])
                sprite = raw_sprite.resize((obj_w, obj_h), Image.Resampling.LANCZOS)
                uid = f"chair_{cls_id}_{angle_idx}"
            elif kind == "backpack":
                bp_uid, bp_im = payload
                if rng.random() < 0.5:
                    bp_im = bp_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                nat_aspect = bp_im.size[0] / float(bp_im.size[1])
                nat_aspect = np.clip(nat_aspect, 0.64, 0.96)
                obj_h = max(26, int(round(base_chair_w * rng.uniform(0.84, 0.95))))
                obj_w = max(20, int(round(obj_h * nat_aspect)))
                sprite = bp_im.resize((obj_w, obj_h), Image.Resampling.LANCZOS)
                uid = bp_uid
            else:  # extinguisher
                fe_uid, fe_im = payload
                if rng.random() < 0.5:
                    fe_im = fe_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                nat_aspect = fe_im.size[0] / float(fe_im.size[1])
                nat_aspect = np.clip(nat_aspect, 0.32, 0.54)
                obj_h = max(30, int(round(base_chair_w * rng.uniform(0.96, 1.10))))
                obj_w = max(14, int(round(obj_h * nat_aspect)))
                sprite = fe_im.resize((obj_w, obj_h), Image.Resampling.LANCZOS)
                uid = fe_uid

            x0 = int(round(fx - obj_w / 2.0))
            y0 = int(round(fy - obj_h))
            x1 = x0 + obj_w
            y1 = y0 + obj_h
            if x0 < 12 or y0 < 12 or x1 > w0 - 12 or y1 > h0 - 12:
                continue

            # Check non-overlap against already placed objects
            collision = False
            pad_margin = 4 if attempt < 150 else 1
            for p in placed:
                px0, py0, px1, py1 = p["bbox"]
                if not (
                    x1 + pad_margin <= px0
                    or x0 - pad_margin >= px1
                    or y1 + pad_margin <= py0
                    or y0 - pad_margin >= py1
                ):
                    collision = True
                    break
            if collision:
                continue

            sprite_lit = adjust_sprite_lighting(sprite, local_lum, rng)
            placed.append(
                {
                    "x_foot": fx,
                    "y_foot": fy,
                    "w": obj_w,
                    "h": obj_h,
                    "bbox": (x0, y0, x1, y1),
                    "cls": cls_id,
                    "kind": kind,
                    "uid": uid,
                    "sprite": sprite_lit,
                }
            )
            success = True
            break

        if not success:
            # Fallback scan over floor points to guarantee placement
            for _ in range(300):
                fx, fy, is_stone, local_lum = sample_floor_point(prefer_railing=False)
                base_chair_w = compute_chair_base_w(fx, fy, is_stone) * 0.85
                y_norm = fy / float(h0)
                angle_idx = 0 if (not is_stone and y_norm < 0.42) else (1 if (is_stone or y_norm < 0.68) else 2)
                if kind == "chair":
                    obj_w = max(26, int(round(base_chair_w)))
                    obj_h = max(20, int(round(base_chair_w * angle_aspects[angle_idx])))
                    sprite = rng.choice(chair_bank[angle_idx][cls_id]).resize((obj_w, obj_h), Image.Resampling.LANCZOS)
                    uid = f"chair_{cls_id}_{angle_idx}"
                elif kind == "backpack":
                    bp_uid, bp_im = payload
                    nat_aspect = np.clip(bp_im.size[0] / float(bp_im.size[1]), 0.64, 0.96)
                    obj_h = max(24, int(round(base_chair_w * 0.88)))
                    obj_w = max(18, int(round(obj_h * nat_aspect)))
                    sprite = bp_im.resize((obj_w, obj_h), Image.Resampling.LANCZOS)
                    uid = bp_uid
                else:
                    fe_uid, fe_im = payload
                    nat_aspect = np.clip(fe_im.size[0] / float(fe_im.size[1]), 0.32, 0.54)
                    obj_h = max(28, int(round(base_chair_w * 1.0)))
                    obj_w = max(13, int(round(obj_h * nat_aspect)))
                    sprite = fe_im.resize((obj_w, obj_h), Image.Resampling.LANCZOS)
                    uid = fe_uid
                x0, y0 = int(round(fx - obj_w / 2.0)), int(round(fy - obj_h))
                x1, y1 = x0 + obj_w, y0 + obj_h
                if x0 < 8 or y0 < 8 or x1 > w0 - 8 or y1 > h0 - 8:
                    continue
                if any(not (x1 <= p["bbox"][0] or x0 >= p["bbox"][2] or y1 <= p["bbox"][1] or y0 >= p["bbox"][3]) for p in placed):
                    continue
                placed.append(
                    {
                        "x_foot": fx,
                        "y_foot": fy,
                        "w": obj_w,
                        "h": obj_h,
                        "bbox": (x0, y0, x1, y1),
                        "cls": cls_id,
                        "kind": kind,
                        "uid": uid,
                        "sprite": adjust_sprite_lighting(sprite, local_lum, rng),
                    }
                )
                break

    # Sort back-to-front by y_foot so closer objects naturally render in front
    placed.sort(key=lambda item: item["y_foot"])
    canvas = bg_im.copy()
    for item in placed:
        paste_with_contact_shadow(canvas, item["sprite"], item["x_foot"], item["y_foot"])

    return canvas, placed


def main():
    preview_only = "--preview" in sys.argv
    t0 = time.time()
    print("Step 1/3: Extracting normalized 1:1:1 chair sprites, distinct backpacks, and distinct fire extinguishers...")
    chair_bank, angle_aspects = load_chair_sprites()
    backpacks = extract_backpacks(max_items=260)
    extinguishers = extract_extinguishers(max_items=140)
    print(
        f"  Loaded {len(chair_bank)} chair angle sets (3 classes each), "
        f"{len(backpacks)} distinct backpacks, {len(extinguishers)} distinct fire extinguishers."
    )

    bg_files = sorted([f for f in os.listdir(INDOOR_DIR) if f.lower().endswith(".jpg")])
    assert len(bg_files) == 57, f"Expected 57 indoor-map images, found {len(bg_files)}"

    if preview_only:
        scratch_dir = r"C:\Users\HungPhan\.gemini\antigravity\brain\46548f65-782e-4456-abb2-1c32f8444c1a\scratch"
        os.makedirs(scratch_dir, exist_ok=True)
        rng = random.Random(20261106)
        test_indices = [0, 14, 28, 45]
        for idx in test_indices:
            fname = bg_files[idx]
            bg_im, corr_m, stone_m, rail_m, mean_v = load_bg_and_floor_masks(fname)
            mode = "railing" if idx % 2 == 1 else "mixed"
            comp, placed = generate_composite_scene(
                bg_im, corr_m, stone_m, rail_m, mean_v, chair_bank, angle_aspects, backpacks, extinguishers, rng, mode
            )
            out_path = os.path.join(scratch_dir, f"preview_scene_{idx:02d}.jpg")
            comp.resize((1280, int(1280 * comp.size[1] / comp.size[0])), Image.Resampling.LANCZOS).save(
                out_path, quality=92
            )
            cls_set = sorted(set(p["cls"] for p in placed))
            bp_uids = [p["uid"] for p in placed if p["cls"] == 3]
            fe_uids = [p["uid"] for p in placed if p["cls"] == 4]
            print(
                f"  Saved {out_path}: {len(placed)} objects, classes={cls_set}, "
                f"unique_bp={len(set(bp_uids))}/{len(bp_uids)}, unique_fe={len(set(fe_uids))}/{len(fe_uids)}"
            )
        return

    # Full 500-image generation into E:\final-drone\new_data
    os.makedirs(OUT_DIR, exist_ok=True)
    # Remove any old files in OUT_DIR to ensure clean 500 output
    for existing in os.listdir(OUT_DIR):
        p = os.path.join(OUT_DIR, existing)
        if os.path.isfile(p):
            os.remove(p)

    total_target = 500
    # Group target image indices (1..500) by background index (0..56) so each background is loaded & segmented once
    bg_to_img_ids = {bg_idx: [] for bg_idx in range(len(bg_files))}
    for img_id in range(1, total_target + 1):
        bg_idx = (img_id - 1) % len(bg_files)
        bg_to_img_ids[bg_idx].append(img_id)

    metadata_summary = []
    done_count = 0

    print(f"Step 2/3: Generating {total_target} composite images across all {len(bg_files)} indoor-map camera angles...")
    for bg_idx, fname in enumerate(bg_files):
        bg_im, corr_m, stone_m, rail_m, mean_v = load_bg_and_floor_masks(fname)
        for img_id in bg_to_img_ids[bg_idx]:
            rng = random.Random(20260000 + img_id * 97 + bg_idx * 13)
            scene_mode = "railing" if (img_id % 3 == 0) else "mixed"
            comp, placed = generate_composite_scene(
                bg_im,
                corr_m,
                stone_m,
                rail_m,
                mean_v,
                chair_bank,
                angle_aspects,
                backpacks,
                extinguishers,
                rng,
                scene_mode,
            )
            # Resize to 1600x1200 (high-res crisp 4:3 matching reference scenes & fast disk I/O)
            out_w = 1600
            out_h = int(round(out_w * comp.size[1] / float(comp.size[0])))
            comp_out = comp.resize((out_w, out_h), Image.Resampling.LANCZOS)
            out_name = f"img_{img_id:04d}.jpg"
            out_path = os.path.join(OUT_DIR, out_name)
            comp_out.save(out_path, quality=92)

            cls_counts = {c: sum(1 for p in placed if p["cls"] == c) for c in range(5)}
            bp_uids = [p["uid"] for p in placed if p["cls"] == 3]
            fe_uids = [p["uid"] for p in placed if p["cls"] == 4]
            assert len(placed) >= 20, f"Image {out_name} has < 20 objects ({len(placed)})"
            assert all(cls_counts[c] >= 1 for c in range(5)), f"Image {out_name} missing class: {cls_counts}"
            assert len(bp_uids) == len(set(bp_uids)), f"Duplicate backpack in {out_name}"
            assert len(fe_uids) == len(set(fe_uids)), f"Duplicate extinguisher in {out_name}"

            metadata_summary.append(
                {
                    "image": out_name,
                    "bg_file": fname,
                    "bg_idx": bg_idx,
                    "total_objects": len(placed),
                    "class_counts": cls_counts,
                    "unique_backpacks": len(set(bp_uids)),
                    "unique_extinguishers": len(set(fe_uids)),
                }
            )
            done_count += 1

        if (bg_idx + 1) % 10 == 0 or (bg_idx + 1) == len(bg_files):
            elapsed = time.time() - t0
            print(
                f"  Processed {bg_idx + 1}/{len(bg_files)} backgrounds -> "
                f"{done_count}/{total_target} images generated ({elapsed:.1f}s)"
            )

    meta_path = r"E:\final-drone\new_data_manifest.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata_summary, f, indent=2)
    print(f"Step 3/3: Completed! {done_count} images saved to {OUT_DIR}. Manifest saved to {meta_path}.")


if __name__ == "__main__":
    main()
