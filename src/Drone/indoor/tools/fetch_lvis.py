"""Real, varied backpacks and fire extinguishers from LVIS v1 (COCO 2017 images, CC licences).

LVIS is federated: an image is only exhaustively labelled for some categories. Images listed as
"not exhaustive" for backpack / fire_extinguisher (unlabelled instances may remain) are skipped, so
no unlabelled target ends up as background. Boxes are written in YOLO format with the indoor class ids.

  python tools/fetch_lvis.py --max-backpack 1200
"""
import argparse
import json
import random
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES, DATA  # noqa: E402

LVIS = {34: "backpack", 442: "fire_extinguisher"}


def load(zp):
    z = zipfile.ZipFile(zp)
    return json.loads(z.read(z.namelist()[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", default=str(DATA / "ext"))
    ap.add_argument("--out", default=str(DATA / "lvis"))
    ap.add_argument("--max-backpack", type=int, default=1200)
    ap.add_argument("--min-side", type=float, default=24, help="drop boxes smaller than this (px)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    ext, out = Path(args.ext), Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    per_img, info = {}, {}
    for split in ("train", "val"):
        d = load(ext / f"lvis_v1_{split}.json.zip")
        imgs = {im["id"]: im for im in d["images"]}
        for a in d["annotations"]:
            if a["category_id"] in LVIS:
                per_img.setdefault(a["image_id"], []).append(a)
        for iid in list(per_img):
            if iid in imgs and iid not in info:
                info[iid] = imgs[iid]
    keep = {}
    for iid, anns in per_img.items():
        im = info.get(iid)
        if im is None:
            continue
        if set(im.get("not_exhaustive_category_ids", [])) & set(LVIS):
            continue
        boxes = [(LVIS[a["category_id"]], a["bbox"]) for a in anns]
        if any(min(b[2], b[3]) < args.min_side for _, b in boxes if _ == "fire_extinguisher") and \
                all(min(b[2], b[3]) < args.min_side for _, b in boxes):
            continue
        keep[iid] = (im, boxes)
    fe = [i for i, (_, b) in keep.items() if any(c == "fire_extinguisher" for c, _ in b)]
    bp = [i for i, (_, b) in keep.items() if i not in set(fe)]
    # prefer backpacks that are not tiny (ours are seen with tele zoom)
    bp.sort(key=lambda i: -max(b[2] * b[3] for c, b in keep[i][1]))
    random.Random(0).shuffle(bp[:3 * args.max_backpack])
    sel = fe + bp[:args.max_backpack]
    print(f"exhaustive images: {len(fe)} with fire extinguisher, {len(bp)} backpack-only; downloading {len(sel)}")

    def fetch(iid):
        im, boxes = keep[iid]
        url = im.get("coco_url") or f"http://images.cocodataset.org/{'train2017'}/{iid:012d}.jpg"
        name = f"lvis_{iid:012d}"
        dst = out / "images" / f"{name}.jpg"
        try:
            if not dst.exists():
                dst.write_bytes(urllib.request.urlopen(url, timeout=30).read())
        except Exception as e:  # noqa: BLE001
            return f"FAIL {iid} {e}"
        W, H = im["width"], im["height"]
        rows = []
        for c, (x, y, w, h) in boxes:
            if min(w, h) < 4:
                continue
            rows.append(f"{CLASSES.index(c)} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        (out / "labels" / f"{name}.txt").write_text("\n".join(rows) + "\n")
        return None

    with ThreadPoolExecutor(args.workers) as ex:
        errs = [e for e in ex.map(fetch, sel) if e]
    n = len(list((out / "images").glob("*.jpg")))
    cnt = {}
    for p in (out / "labels").glob("*.txt"):
        for line in p.read_text().splitlines():
            cnt[CLASSES[int(line.split()[0])]] = cnt.get(CLASSES[int(line.split()[0])], 0) + 1
    print(f"{n} images, boxes {cnt}, {len(errs)} failed {errs[:3]}")


if __name__ == "__main__":
    main()
