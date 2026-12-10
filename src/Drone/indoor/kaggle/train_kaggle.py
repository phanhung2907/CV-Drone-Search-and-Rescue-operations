"""Kaggle GPU training of the indoor detector v3 (7 classes, indoor/config.py).

Organisers' machine (briefing 05/11): only YOLOv8 and YOLO26 run usably there, so v3 trains
YOLOv8n at 960 px first (COCO init), then YOLO26n if its weights can be fetched.
Outputs /kaggle/working/<tag>_best.pt.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics"], check=True)

inp = Path("/kaggle/input")
EPOCHS = int(os.environ.get("HEX_EPOCHS", 60))
CLASSES = ["chair_orange", "chair_blue", "chair_gray", "backpack", "fire_extinguisher", "chair_white", "number_tag"]
# fail fast on a wrong / stale dataset version
EXPECT_DIR = "venue_comp_tag"   # only dataset v3 has it
dirs = sorted({p.name for p in inp.rglob("*") if p.is_dir() and p.parent.name != "images"})
assert EXPECT_DIR in dirs, f"{EXPECT_DIR} missing (wrong dataset version mounted?): {dirs[:40]}"
splits = list(inp.rglob("train.txt"))
assert splits, f"train.txt not found under {inp}"
root = splits[0].parent
index = {p.name: p for p in inp.rglob("*.jpg") if p.parent.name == "images"}
work = Path("/kaggle/working")
for split in ("train", "val"):
    names = [Path(ln.strip().replace("\\", "/")).name for ln in (root / f"{split}.txt").read_text().splitlines() if ln.strip()]
    missing = [n for n in names if n not in index]
    assert not missing, f"{split}: {len(missing)} images missing, e.g. {missing[:5]}"
    for n in names[:50]:
        lab = index[n].parent.parent / "labels" / (Path(n).stem + ".txt")
        assert lab.exists(), f"label missing for {n}"
    (work / f"{split}.txt").write_text("\n".join(str(index[n]) for n in names))
    print(split, len(names), "images ok")
names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
(work / "data.yaml").write_text(f"path: {work}\ntrain: train.txt\nval: val.txt\nnames:\n{names}\n")

from ultralytics import YOLO  # noqa: E402

for tag, base, sz, batch in (("v8n960", "yolov8n.pt", 960, 24), ("y26n960", "yolo26n.pt", 960, 24)):
    try:
        model = YOLO(base)
    except Exception as e:  # noqa: BLE001  (YOLO26 weights may not be downloadable)
        print("SKIP", tag, e)
        continue
    model.train(
        data=str(work / "data.yaml"), epochs=EPOCHS, imgsz=sz, batch=batch, device=0, workers=4,
        project=str(work / "runs"), name=tag, exist_ok=True, amp=True, cos_lr=True, patience=20,
        close_mosaic=8, plots=True, hsv_h=0.01, hsv_s=0.5, hsv_v=0.4, degrees=8, translate=0.1,
        scale=0.6, fliplr=0.5, flipud=0.0, mosaic=1.0, mixup=0.05,
    )
    shutil.copy(work / "runs" / tag / "weights" / "best.pt", work / f"{tag}_best.pt")
    print("DONE", tag)
