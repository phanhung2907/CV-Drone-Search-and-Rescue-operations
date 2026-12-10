"""Re-label the reusable hexdet data for the indoor classes (white -> chair_white decoy,
orange -> chair_orange, gray -> chair_gray). Source folders stay untouched.

  python tools/import_hexdet_data.py
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES, DATA, OLD_TO_NEW  # noqa: E402


def convert(src, dst):
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    n_img, counts = 0, {}
    for img in sorted((src / "images").iterdir()):
        lab = src / "labels" / f"{img.stem}.txt"
        rows = []
        if lab.exists():
            for line in lab.read_text().splitlines():
                p = line.split()
                if len(p) != 5:
                    continue
                c = OLD_TO_NEW[int(p[0])]
                counts[CLASSES[c]] = counts.get(CLASSES[c], 0) + 1
                rows.append(" ".join([str(c)] + p[1:]))
        shutil.copy2(img, dst / "images" / img.name)
        (dst / "labels" / f"{img.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        n_img += 1
    print(f"{src.name} -> {dst.name}: {n_img} images, {counts}")


if __name__ == "__main__":
    for name in ("closeup", "closeup_small"):
        convert(DATA / "reused" / f"{name}_src", DATA / "reused" / name)
