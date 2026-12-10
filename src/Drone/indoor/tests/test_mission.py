import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.pipeline import assign_tags, sharpness  # noqa: E402
from indoor.submit import Submitter  # noqa: E402

PK = {"object_type": "backpack", "number": 7, "floor": 1, "direction": "EAST", "bbox": [10, 10, 50, 60],
      "_number_read": True}
FRAME = np.zeros((100, 100, 3), np.uint8)


def test_tag_goes_to_the_object_it_sits_on():
    objs = [(0, 0, 100, 100), (200, 0, 300, 100)]
    tags = [(220, 20, 260, 70), (40, 30, 70, 60)]
    assert assign_tags(objs, tags) == {1: (220, 20, 260, 70), 0: (40, 30, 70, 60)}
    # a tag sticking out of a narrow extinguisher still belongs to it
    assert assign_tags([(100, 0, 130, 200)], [(90, 50, 140, 120)]) == {0: (90, 50, 140, 120)}
    # a tag far from any object belongs to nobody
    assert assign_tags([(0, 0, 50, 50)], [(400, 400, 450, 450)]) == {}


def test_sharpness_prefers_sharp_crops():
    rng = np.random.default_rng(0)
    sharp = (rng.random((60, 60)) * 255).astype(np.uint8)
    import cv2
    blurred = cv2.GaussianBlur(sharp, (0, 0), 3)
    assert sharpness(sharp) > 5 * sharpness(blurred)


def test_submitter_window_budget_finish_and_internal_keys():
    d = Path(tempfile.mkdtemp())
    s = Submitter(d, cycle_max=2, duration=300, lock_s=16)
    assert s.submit(1, PK, FRAME, now=10) is None                 # before T0: nothing goes out
    s.start(t0=100)
    r = s.submit(1, PK, FRAME, now=101)
    assert r is not None and r["status"] == "dry-run" and "_number_read" not in r
    assert s.submit(2, PK, FRAME, now=102) is not None
    assert s.submit(3, PK, FRAME, now=103) is None                # 2 sent -> 16 s pause
    assert s.submit(3, PK, FRAME, now=118.5) is not None          # pause over
    s2 = Submitter(d / "b", duration=300)
    s2.start(t0=0)
    assert s2.submit(1, PK, FRAME, now=299.8) is None             # server window closes at T0 + 300
    s2.finish()
    assert s2.submit(1, PK, FRAME, now=5) is None                 # nothing after finish
    rows = [json.loads(x) for x in open(d / "submissions.jsonl", encoding="utf-8")]
    assert len(rows) == 3 and all(set(PK) - {"_number_read"} <= set(x) for x in rows)
    assert len(list((d / "evidence").glob("*_box.jpg"))) == 3


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as ex:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(ex))
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
