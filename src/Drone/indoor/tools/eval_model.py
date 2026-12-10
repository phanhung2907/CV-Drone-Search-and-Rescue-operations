"""Per-class validation of detector weights on data/dataset (val split).

  python tools/eval_model.py work/kaggle_v1/n960_best.pt --imgsz 960
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import DATA, WORK  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--data", default=str(DATA / "dataset" / "data.yaml"))
    ap.add_argument("--conf", type=float, default=0.001)
    args = ap.parse_args()
    from ultralytics import YOLO
    r = YOLO(args.weights).val(data=args.data, imgsz=args.imgsz, batch=8, device=0, plots=False, verbose=False,
                               workers=2, conf=args.conf, project=str(WORK / "val"), name=Path(args.weights).stem,
                               exist_ok=True)
    b = r.box
    print(f"\n{Path(args.weights).name} @ {args.imgsz}")
    print(f"{'class':<18} {'P':>6} {'R':>6} {'mAP50':>7} {'mAP50-95':>9}")
    for k, c in enumerate(b.ap_class_index):
        print(f"{r.names[int(c)]:<18} {b.p[k]:6.3f} {b.r[k]:6.3f} {b.ap50[k]:7.3f} {b.ap[k]:9.3f}")
    print(f"{'ALL':<18} {b.mp:6.3f} {b.mr:6.3f} {b.map50:7.3f} {b.map:9.3f}")


if __name__ == "__main__":
    main()
