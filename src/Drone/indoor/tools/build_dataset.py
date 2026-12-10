"""Assemble the indoor detector dataset (7 classes, indoor/config.py) from the prepared folders.

Validation is split by SOURCE image (the tagged, untagged and rotated versions of one photo stay on
the same side), so val measures generalisation to unseen photos.

  python tools/build_dataset.py
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES, DATA  # noqa: E402

# (folder, label sub-folder). Not used: green stools (the final keeps white/orange/gray) and
# closeup_small (aerial-scale shrunk crops of the same close-ups: wrong view, leaks val photos).
SOURCES = [
    ("reused/closeup", "labels"), ("build/closeup_tag", "labels"),
    ("lvis", "labels"), ("build/lvis_tag", "labels"),
    ("build/lvis_rot", "labels"), ("build/lvis_tag_rot", "labels"),
    ("build/lvis_chairs", "labels"), ("build/lvis_chairs_tag", "labels"),
    ("build/comp_v2", "labels"), ("build/comp_v2_tag", "labels"),
    # the real venue (BTC indoor recording 05/11 + venue photos): plain frames = hard negatives
    # (star-pattern floor, red signs, plants), composites at drone-view scale with and without tags
    ("venue", "labels"), ("build/venue_comp", "labels"), ("build/venue_comp_tag", "labels"),
]


def source_key(stem):
    """Photo identity across versions: strip t<seed>_ / r_ / c_ / c2_ / v3_ prefixes and the _<k>
    repeat suffix of venue composites, so every version of one photo lands on the same side."""
    k = re.sub(r"^(?:r_|t\d+_|c2?_|v3_)+", "", stem)
    if stem.startswith(("v3_", "t9_v3_")):
        k = re.sub(r"_\d+$", "", k)
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA / "dataset"))
    ap.add_argument("--val-frac", type=float, default=0.12)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, val, counts = [], [], {"train": {}, "val": {}}
    for folder, labs in SOURCES:
        d = DATA / folder
        if not (d / "images").exists():
            raise SystemExit(f"missing source {d}")
        n = 0
        for img in sorted((d / "images").glob("*.jpg")):
            lp = d / labs / f"{img.stem}.txt"
            if not lp.exists():
                continue
            k = source_key(img.stem)
            is_val = int(hashlib.md5(k.encode()).hexdigest(), 16) % 1000 < args.val_frac * 1000
            split = "val" if is_val else "train"
            (val if is_val else train).append(str(img.resolve()))
            for line in lp.read_text().splitlines():
                if line.strip():
                    c = CLASSES[int(line.split()[0])]
                    counts[split][c] = counts[split].get(c, 0) + 1
            n += 1
        print(f"{folder:<28} {n:5d} images")
    (out / "train.txt").write_text("\n".join(train) + "\n")
    (out / "val.txt").write_text("\n".join(val) + "\n")
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: train.txt\nval: val.txt\nnames:\n{names}\n")
    print(f"train {len(train)}  val {len(val)}")
    for s in ("train", "val"):
        print(s, {c: counts[s].get(c, 0) for c in CLASSES})


if __name__ == "__main__":
    main()
