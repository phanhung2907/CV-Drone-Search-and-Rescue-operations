"""Score a mission run against truth.json (test clip): per true target, the BEST packet counts
(type 3 + number 3; floor / direction are not known for the clip and are left out).

  python tools/score_run.py work/runs/<run> work/test_clip/truth.json
"""
import json
import sys
from pathlib import Path


def main():
    run, truth_p = Path(sys.argv[1]), Path(sys.argv[2])
    truth = json.loads(truth_p.read_text())
    subs = [json.loads(l) for l in open(run / "submissions.jsonl", encoding="utf-8") if '"object_type"' in l]
    best, used = {}, set()
    wrong = 0
    for s in subs:
        cands = []
        for i, t in enumerate(truth):
            pts = 3 * (t["type"] == s["object_type"]) + 3 * (t["number"] == s["number"])
            if pts:
                cands.append((pts, i))
        if not cands:
            wrong += 1
            continue
        pts, i = max(cands)
        best[i] = max(best.get(i, 0), pts)
    total = sum(best.values())
    n_type = sum(1 for i, t in enumerate(truth) if i in best and best[i] >= 3)
    n_full = sum(1 for v in best.values() if v == 6)
    print(f"targets {len(truth)} | packets {len(subs)} | matched {len(best)} | type+number both right {n_full} "
          f"| unmatched packets {wrong} | points {total}/{6 * len(truth)} (type+number only)")
    for i, t in enumerate(truth):
        mine = [s for s in subs if s["object_type"] == t["type"] and s["number"] == t["number"]]
        print(f"  {t['type']:<18} #{t['number']:02d}  -> {'OK' if mine else ('type only' if best.get(i) == 3 else 'MISSED')}")


if __name__ == "__main__":
    main()
