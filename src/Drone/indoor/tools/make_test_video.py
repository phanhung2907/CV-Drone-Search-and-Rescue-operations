"""End-to-end test clip for tools/mission.py until real footage exists: slow camera pans over
VALIDATION images that carry pasted A4 tags (known numbers) and over untagged images (decoys).
Writes clip.mp4 + truth.json [{"type", "number"}] for tools/score_run.py.

  python tools/make_test_video.py --out work/test_clip --scenes 12
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import CLASSES, DATA, TARGET_TYPES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/test_clip")
    ap.add_argument("--scenes", type=int, default=12)
    ap.add_argument("--decoys", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=4.0, help="pan time per scene")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    val = {Path(l.strip().replace("\\", "/")).name for l in open(DATA / "dataset" / "val.txt") if l.strip()}
    tagged, plain = [], []
    for d in ("build/comp_v2_tag", "build/closeup_tag", "build/lvis_tag"):
        tags = json.loads((DATA / d / "tags.json").read_text())
        for name, rows in tags.items():
            if name in val:
                rows = [r for r in rows if r[5] in TARGET_TYPES]
                if rows:
                    tagged.append((DATA / d / "images" / name, rows))
    for d in ("build/comp_v2", "reused/closeup"):
        for p in (DATA / d / "images").glob("*.jpg"):
            if p.name in val:
                plain.append(p)
    rng.shuffle(tagged)
    rng.shuffle(plain)
    scenes = [(p, rows) for p, rows in tagged[:args.scenes]] + [(p, []) for p in plain[:args.decoys]]
    rng.shuffle(scenes)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    W, H = 1280, 720
    vw = cv2.VideoWriter(str(out / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    truth = []
    for p, rows in scenes:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        k = max(W / w, H / h) * 1.25                         # a bit of zoom so the camera can pan
        big = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        bh, bw = big.shape[:2]
        n = int(args.seconds * args.fps)
        for i in range(n):
            a = i / max(1, n - 1)
            x = int((bw - W) * a)
            y = int((bh - H) * (0.5 + 0.3 * np.sin(a * np.pi)) / 1.0) if bh > H else 0
            y = min(max(0, y), bh - H)
            vw.write(big[y:y + H, x:x + W])
        for x1, y1, x2, y2, num, cls in rows:
            truth.append({"type": cls, "number": int(num), "scene": p.name})
    vw.release()
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    print(f"{len(scenes)} scenes ({args.decoys} without tags), {len(truth)} tagged targets -> {out}")


if __name__ == "__main__":
    main()
