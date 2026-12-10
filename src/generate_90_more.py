import os
import shutil
import random
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

BRAIN_DIR = r"C:\Users\HungPhan\.gemini\antigravity\brain\46548f65-782e-4456-abb2-1c32f8444c1a"
UPRIGHT_DIR = os.path.join(BRAIN_DIR, "scratch", "upright_maps")
OUT_DIR_MAIN = r"E:\final-drone\new_data(2)"

PAIRS = [
    ("img_01_v2_1793950724725.jpg", "map_00_ewk154.jpg"),
    ("img_02_1793950766601.jpg", "map_02_uso156.jpg"),
    ("img_03_1793950640637.jpg", "map_15_w1a169.jpg"),
    ("img_05_1793950717372.jpg", "map_25_hcu147.jpg"),
    ("img_06_1793950750312.jpg", "map_26_rqy148.jpg"),
    ("img_07_1793950644219.jpg", "map_30_kei151.jpg"),
    ("img_08_1793950723755.jpg", "map_40_nk8130.jpg"),
    ("img_09_1793950678919.jpg", "map_45_eee128.jpg"),
    ("img_10_1793950716526.jpg", "map_49_udq131.jpg"),
    ("img_017_1793974594250.jpg", "map_07_w8m161.jpg"),
    ("img_018_1793974627552.jpg", "map_08_zjy162.jpg"),
    ("img_023_1793974599455.jpg", "map_13_608167.jpg"),
    ("img_029_1793974572658.jpg", "map_19_ock144.jpg"),
    ("img_030_1793974598804.jpg", "map_20_xpa145.jpg"),
    ("img_031_1793974623494.jpg", "map_21_oj6146.jpg"),
    ("img_035_png_1793974599343.jpg", "map_25_hcu147.jpg"),
    ("img_036_png_1793974622461.jpg", "map_26_rqy148.jpg"),
    ("img_041_1793974617215.jpg", "map_31_zno152.jpg"),
    ("img_047_1793974629340.jpg", "map_41_hhs129.jpg"),
    ("img_048_1793974653530.jpg", "map_42_oly126.jpg"),
    ("img_053_1793974636539.jpg", "map_47_qio137.jpg"),
]

# Hand-verified clean unoccluded AI corridor object indices from ai_patches_v3_sheet.jpg
IDX_CAM = [38, 54, 60, 69, 71, 75, 101, 111, 114, 122, 137, 149, 180, 184, 190, 191]
IDX_TRANG = [40, 53, 58, 70, 92, 102, 110, 112, 135, 142, 145, 148, 151, 155, 188]
IDX_XAM = [0, 7, 36, 41, 51, 52, 57, 62, 72, 121, 140, 154, 170, 187, 189]
IDX_BP_UP = [6, 22, 26, 32, 39, 59, 61, 64, 66, 103, 104, 106, 116, 129, 136, 169, 177, 186]
IDX_BP_FLAT = [13, 65, 83, 108, 147, 162, 165, 174]
IDX_FE_UP = [12, 23, 24, 27, 30, 42, 43, 47, 76, 94, 105, 107, 115, 127, 152, 171, 185]
IDX_FE_FLAT = [4, 35, 74, 93, 109, 123, 156, 161, 175]


def shift_up_range(mask, min_dy, max_dy):
    out = mask.copy() if min_dy == 0 else np.zeros_like(mask)
    for dy in range(max(1, min_dy), max_dy + 1, 2):
        out[:-dy, :] |= mask[dy:, :]
    return out


def shift_down_range(mask, min_dy, max_dy):
    out = mask.copy() if min_dy == 0 else np.zeros_like(mask)
    for dy in range(max(1, min_dy), max_dy + 1, 2):
        out[dy:, :] |= mask[:-dy, :]
    return out


def load_ai_patch_bank():
    raw_patches = []
    for ai_f, bg_f in PAIRS:
        ai_p = os.path.join(BRAIN_DIR, ai_f)
        if not os.path.exists(ai_p):
            continue
        ai_im = Image.open(ai_p).convert("RGB")
        bg_im = Image.open(os.path.join(UPRIGHT_DIR, bg_f)).convert("RGB").resize(ai_im.size, Image.Resampling.LANCZOS)
        ai_arr = np.array(ai_im, dtype=np.float32)
        bg_arr = np.array(bg_im, dtype=np.float32)
        gy, gx = np.gradient(bg_arr.mean(axis=2))
        grad_bg = np.hypot(gx, gy)
        diff = np.linalg.norm(ai_arr - bg_arr, axis=2)
        r_b, g_b, b_b = bg_arr[:, :, 0], bg_arr[:, :, 1], bg_arr[:, :, 2]
        is_cream_bg = (r_b > 118) & (r_b < 225) & ((r_b - b_b) > 10) & (grad_bg < 16)
        core = (diff > 34) & is_cream_bg
        core = ndimage.binary_opening(core, structure=np.ones((2, 2)))
        core = ndimage.binary_closing(core, structure=np.ones((4, 4)))
        core = ndimage.binary_fill_holes(core)
        lbl, num = ndimage.label(core)
        h, w = diff.shape
        for cid in range(1, num + 1):
            m = lbl == cid
            ys, xs = np.where(m)
            if len(xs) < 140 or len(xs) > 8000:
                continue
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            bw, bh = x1 - x0, y1 - y0
            if bw < 14 or bh < 14 or bw > 130 or bh > 130:
                continue
            if bg_arr[y0:y1, x0:x1, 0].std() > 19:
                continue
            pad = 9
            px0, py0, px1, py1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
            raw_patches.append(
                {
                    "ai": ai_arr[py0:py1, px0:px1].copy(),
                    "bg": bg_arr[py0:py1, px0:px1].copy(),
                    "core": m[py0:py1, px0:px1].copy(),
                    "bw": bw,
                    "bh": bh,
                    "pad": pad,
                }
            )
    return raw_patches


def compute_corridor_and_occlusion(map_path, target_size=(1200, 896)):
    im = Image.open(map_path).convert("RGB").resize(target_size, Image.Resampling.LANCZOS)
    w0, h0 = im.size
    arr = np.array(im, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    val = np.maximum(np.maximum(r, g), b)
    min_rgb = np.minimum(np.minimum(r, g), b)
    sat = (val - min_rgb) / (val + 1e-5)

    sw, sh = 600, 448
    small = np.array(im.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
    sr, sg, sb = small[:, :, 0], small[:, :, 1], small[:, :, 2]
    sval = np.maximum(np.maximum(sr, sg), sb)
    ssat = (sval - np.minimum(np.minimum(sr, sg), sb)) / (sval + 1e-5)
    smean_v = ndimage.uniform_filter(sval, size=7)
    sstd_v = np.sqrt(np.maximum(0, ndimage.uniform_filter(sval * sval, size=7) - smean_v * smean_v))

    white_parapet = (sval >= 145) & (ssat < 0.08) & ((sr - sb) < 14) & (sstd_v < 15)
    white_parapet = ndimage.binary_opening(white_parapet, structure=np.ones((5, 5)))
    white_parapet = ndimage.binary_closing(white_parapet, structure=np.ones((6, 6)))

    windows = ndimage.binary_opening((sval < 82) & (sstd_v < 26), structure=np.ones((8, 8)))
    brown_wood = (sval < 125) & (ssat > 0.24) & (sr > sg + 10) & (sg >= sb)
    brown_wood = ndimage.binary_closing(brown_wood, structure=np.ones((2, 15)))
    wall_feature = ndimage.binary_closing(windows | brown_wood, structure=np.ones((3, 45)))
    window_band = ndimage.binary_closing(windows, structure=np.ones((3, 35)))

    cream = (
        (sval >= 125)
        & (sval <= 226)
        & (sr >= sg + 2)
        & (sg >= sb + 4)
        & ((sr - sb) >= 14)
        & ((sr - sb) <= 65)
        & (ssat >= 0.07)
        & (ssat <= 0.35)
        & (sstd_v <= 18)
    )

    corridor_open = (
        cream
        & shift_up_range(white_parapet, 18, 95)
        & (~shift_down_range(white_parapet, 0, 42))
        & (~shift_up_range(wall_feature, 0, 65))
        & (~shift_down_range(window_band, 0, 30))
        & (~white_parapet)
    )
    corridor_open[: int(sh * 0.14), :] = False
    corridor_open[int(sh * 0.90) :, :] = False
    corridor_open[:, : int(sw * 0.05)] = False
    corridor_open[:, int(sw * 0.95) :] = False
    corridor_open = ndimage.binary_erosion(
        ndimage.binary_closing(corridor_open, structure=np.ones((5, 5))),
        structure=np.ones((4, 4)),
    )

    # Railing-tucked placement zone: 6..15px above white_parapet (right behind parapet coping ledge & handrail)
    railing_tuck = (
        shift_up_range(white_parapet, 5, 14)
        & shift_down_range(corridor_open, 0, 22)
        & (~white_parapet)
    )
    railing_tuck[: int(sh * 0.14), :] = False
    railing_tuck[int(sh * 0.90) :, :] = False
    railing_tuck[:, : int(sw * 0.05)] = False
    railing_tuck[:, int(sw * 0.95) :] = False

    # Foreground occlusion mask at full (1200, 896) resolution:
    # 1) White parapet wall + coping ledge (0..6px above white_parapet)
    parapet_and_ledge_s = shift_up_range(white_parapet, 0, 5)
    # 2) Handrail zone (6..22px above white_parapet) where metallic handrail bars/posts or green potted plants sit
    handrail_zone_s = shift_up_range(white_parapet, 5, 22) & (~parapet_and_ledge_s)

    pl_full = (
        np.array(
            Image.fromarray((parapet_and_ledge_s * 255).astype(np.uint8)).resize((w0, h0), Image.Resampling.BILINEAR)
        )
        > 127
    )
    hz_full = (
        np.array(Image.fromarray((handrail_zone_s * 255).astype(np.uint8)).resize((w0, h0), Image.Resampling.BILINEAR))
        > 64
    )

    # Metallic handrail bar/post or green plant foliage in handrail_zone
    is_handrail_or_plant = hz_full & ((sat < 0.11) | (val < 135) | ((r - b) < 14) | (g > r + 4))
    fg_occ_mask = pl_full | is_handrail_or_plant
    fg_occ_alpha = ndimage.gaussian_filter(fg_occ_mask.astype(np.float32), sigma=0.75)

    return arr, corridor_open, railing_tuck, fg_occ_alpha


def paste_ai_patch_ratio_blend(canvas_arr, patch, fx, fy, target_core_w, target_core_h, flip_lr=False):
    ai_p = patch["ai"]
    bg_p = patch["bg"]
    core_p = patch["core"].astype(np.float32)
    if flip_lr:
        ai_p = ai_p[:, ::-1, :]
        bg_p = bg_p[:, ::-1, :]
        core_p = core_p[:, ::-1]

    ph, pw = ai_p.shape[:2]
    scale_x = target_core_w / float(patch["bw"])
    scale_y = target_core_h / float(patch["bh"])
    new_w = max(16, int(round(pw * scale_x)))
    new_h = max(16, int(round(ph * scale_y)))

    ai_res = np.array(
        Image.fromarray(ai_p.astype(np.uint8)).resize((new_w, new_h), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    bg_res = np.array(
        Image.fromarray(bg_p.astype(np.uint8)).resize((new_w, new_h), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    core_res = (
        np.array(
            Image.fromarray((core_p * 255).astype(np.uint8)).resize((new_w, new_h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )

    # Smooth object alpha
    alpha_obj = ndimage.gaussian_filter(core_res, sigma=1.0)
    alpha_obj = np.clip((alpha_obj - 0.08) / 0.85, 0.0, 1.0)[:, :, None]

    # Cosine window so shadow transmittance tapers to 1.0 at patch border
    yy = np.linspace(-1, 1, new_h)[:, None]
    xx = np.linspace(-1, 1, new_w)[None, :]
    rad = np.hypot(xx, yy)
    win = np.clip(1.0 - np.maximum(0.0, (rad - 0.65) / 0.35), 0.0, 1.0)[:, :, None]

    # Shadow transmittance T_shadow = ai_res / bg_res (clamped to [0.40, 1.0] outside core)
    raw_ratio = (ai_res + 5.0) / (bg_res + 5.0)
    shadow_ratio = np.clip(raw_ratio, 0.42, 1.0)
    T_shadow = 1.0 - win * (1.0 - shadow_ratio)

    ch, cw = canvas_arr.shape[:2]
    pad_bottom = int(round(patch["pad"] * scale_y))
    x0 = int(round(fx - new_w / 2.0))
    y0 = int(round(fy - (new_h - pad_bottom)))
    x1, y1 = x0 + new_w, y0 + new_h
    if x0 < 4 or y0 < 4 or x1 > cw - 4 or y1 > ch - 4:
        return False, None

    target_patch = canvas_arr[y0:y1, x0:x1]
    # Illumination matching gain between target corridor tile and source bg tile
    src_med = np.median(bg_res.reshape(-1, 3), axis=0) + 1e-3
    tgt_med = np.median(target_patch.reshape(-1, 3), axis=0) + 1e-3
    gain = np.clip(tgt_med / src_med, 0.80, 1.18)[None, None, :]

    blended = alpha_obj * np.clip(ai_res * gain, 0, 255) + (1.0 - alpha_obj) * (T_shadow * target_patch)
    canvas_arr[y0:y1, x0:x1] = np.clip(blended, 0, 255)
    return True, (x0, y0, x1, y1)


def render_10_object_scene(map_path, raw_patches, rng):
    arr, corr_open, rail_tuck, fg_occ_alpha = compute_corridor_and_occlusion(map_path)
    h0, w0 = arr.shape[:2]
    sh, sw = corr_open.shape

    # Exactly 10 objects: 2 Cam, 2 Trang, 2 Xam, 2 Backpacks (1 upright, 1 flat), 2 Extinguishers (1 upright, 1 flat)
    specs = [
        ("stool", 0, rng.choice(IDX_CAM)),
        ("stool", 0, rng.choice(IDX_CAM)),
        ("stool", 1, rng.choice(IDX_TRANG)),
        ("stool", 1, rng.choice(IDX_TRANG)),
        ("stool", 2, rng.choice(IDX_XAM)),
        ("stool", 2, rng.choice(IDX_XAM)),
        ("bp_up", 3, rng.choice(IDX_BP_UP)),
        ("bp_flat", 3, rng.choice(IDX_BP_FLAT)),
        ("fe_up", 4, rng.choice(IDX_FE_UP)),
        ("fe_flat", 4, rng.choice(IDX_FE_FLAT)),
    ]
    rng.shuffle(specs)

    open_ys, open_xs = np.where(corr_open)
    rail_ys, rail_xs = np.where(rail_tuck)
    if len(open_xs) < 50:
        open_ys, open_xs = rail_ys, rail_xs

    placed = []
    # Place 6 objects along railing_tuck (occluded behind parapet/handrail) and 4 on corridor_open
    for idx, (kind, cls_id, patch_idx) in enumerate(specs):
        use_rail = (idx < 6) and (len(rail_xs) > 30)
        patch = raw_patches[patch_idx]
        for attempt in range(250):
            if use_rail and attempt < 160:
                ri = rng.randrange(len(rail_xs))
                sx, sy = rail_xs[ri], rail_ys[ri]
            else:
                oi = rng.randrange(len(open_xs))
                sx, sy = open_xs[oi], open_ys[oi]

            fx = int((sx + rng.uniform(-0.3, 0.3)) * (w0 / float(sw)))
            fy = int((sy + rng.uniform(-0.3, 0.3)) * (h0 / float(sh)))
            y_norm = fy / float(h0)
            base_stool_w = w0 * (0.024 + 0.018 * (y_norm ** 1.1))

            if kind == "stool":
                # Strict 1:1:1 size across Cam, Trang, Xam at same depth
                tw = int(round(base_stool_w))
                th = int(round(base_stool_w * 0.92))
            elif kind == "bp_up":
                th = int(round(base_stool_w * rng.uniform(0.88, 0.98)))
                tw = int(round(th * (patch["bw"] / float(patch["bh"]))))
            elif kind == "bp_flat":
                tw = int(round(base_stool_w * rng.uniform(0.95, 1.12)))
                th = int(round(tw * (patch["bh"] / float(patch["bw"]))))
            elif kind == "fe_up":
                th = int(round(base_stool_w * rng.uniform(0.98, 1.12)))
                tw = int(round(th * (patch["bw"] / float(patch["bh"]))))
            else:  # fe_flat
                tw = int(round(base_stool_w * rng.uniform(1.05, 1.22)))
                th = int(round(tw * (patch["bh"] / float(patch["bw"]))))

            bx0, by0 = fx - tw // 2 - 6, fy - th - 6
            bx1, by1 = fx + tw // 2 + 6, fy + 6
            if bx0 < 15 or by0 < 15 or bx1 > w0 - 15 or by1 > h0 - 15:
                continue
            if any(not (bx1 <= p[0] or bx0 >= p[2] or by1 <= p[1] or by0 >= p[3]) for p in [x["box"] for x in placed]):
                continue

            placed.append(
                {
                    "fx": fx,
                    "fy": fy,
                    "tw": tw,
                    "th": th,
                    "patch": patch,
                    "flip": rng.random() < 0.5,
                    "box": (bx0, by0, bx1, by1),
                    "use_rail": use_rail,
                }
            )
            break

    # Sort back-to-front by fy
    placed.sort(key=lambda item: item["fy"])
    canvas = arr.copy()
    orig_bg = arr.copy()
    for item in placed:
        paste_ai_patch_ratio_blend(
            canvas, item["patch"], item["fx"], item["fy"], item["tw"], item["th"], item["flip"]
        )

    # Composite foreground parapet wall + coping ledge + stainless-steel handrail over the scene
    occ_a = fg_occ_alpha[:, :, None]
    final_arr = occ_a * orig_bg + (1.0 - occ_a) * canvas
    return Image.fromarray(np.clip(final_arr, 0, 255).astype(np.uint8))


def main():
    os.makedirs(OUT_DIR_MAIN, exist_ok=True)
    raw_patches = load_ai_patch_bank()
    print(f"Loaded {len(raw_patches)} AI corridor patches.")

    # Already-generated genuine 10-object AI images from gemini-3.1-flash-image:
    existing_ai_10obj = [
        "img_011_1793974596788.jpg",
        "img_017_1793974594250.jpg",
        "img_018_1793974627552.jpg",
        "img_023_1793974599455.jpg",
        "img_029_1793974572658.jpg",
        "img_030_1793974598804.jpg",
        "img_031_1793974623494.jpg",
        "img_035_png_1793974599343.jpg",
        "img_036_png_1793974622461.jpg",
        "img_041_1793974617215.jpg",
        "img_047_1793974629340.jpg",
        "img_048_1793974653530.jpg",
        "img_053_1793974594907.jpg",
        "img_053_1793974636539.jpg",
    ]

    exclude = {"map_35", "map_36", "map_38", "map_48", "map_51", "map_54", "verify"}
    maps = sorted(
        [
            os.path.join(UPRIGHT_DIR, f)
            for f in os.listdir(UPRIGHT_DIR)
            if f.endswith(".jpg") and not any(f.startswith(ex) for ex in exclude)
        ]
    )

    # Generate 90 new 10-object images: img_11.jpg .. img_100.jpg in E:\final-drone\new_data(2)
    for i in range(90):
        img_num = 11 + i
        dst_path = os.path.join(OUT_DIR_MAIN, f"img_{img_num:02d}.jpg" if img_num < 100 else f"img_{img_num:03d}.jpg")
        if i < len(existing_ai_10obj):
            src_p = os.path.join(BRAIN_DIR, existing_ai_10obj[i])
            if os.path.exists(src_p):
                shutil.copy2(src_p, dst_path)
                continue

        rng = random.Random(20261106 + img_num * 131)
        m_path = maps[i % len(maps)]
        im_out = render_10_object_scene(m_path, raw_patches, rng)
        im_out.save(dst_path, quality=93)
        if (i + 1) % 15 == 0 or (i + 1) == 90:
            print(f"  Generated {i + 1}/90 new 10-object images (-> {dst_path})")

    print("All 90 new 10-object images saved in", OUT_DIR_MAIN)


if __name__ == "__main__":
    main()
