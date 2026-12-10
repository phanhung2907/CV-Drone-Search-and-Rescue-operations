import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.core import (Policy, Sighting, TargetBook, bearing_of_pixel, chair_colour,  # noqa: E402
                           direction_of, floor_of, target_height)


def test_direction_sectors():
    assert direction_of(0) == "NORTH" and direction_of(44) == "NORTH" and direction_of(46) == "EAST"
    assert direction_of(180) == "SOUTH" and direction_of(270) == "WEST" and direction_of(359) == "NORTH"
    assert direction_of(100, north_offset_deg=90) == "NORTH"          # building north = compass east


def test_bearing_of_pixel_edges():
    assert abs(bearing_of_pixel(640, 1280, 60, 90) - 90) < 1e-9
    assert abs(bearing_of_pixel(1280, 1280, 60, 90) - 120) < 1e-6     # right edge = yaw + hfov/2
    assert abs(bearing_of_pixel(0, 1280, 60, 10) - 340) < 1e-6        # wraps


def test_floor_from_height():
    assert floor_of(0.3) == 1 and floor_of(2.5) == 1 and floor_of(3.0) == 2 and floor_of(4.0) == 2
    assert floor_of(9.0) == 2                                           # clamped to the allowed floors
    assert floor_of(9.0, valid=(1, 2, 3, 4, 5)) == 3


def test_target_height_geometry():
    # drone at 5 m, camera level, target on the centre row 8 m away -> 5 m
    assert abs(target_height(360, 5.0, 60, 1280, 720, 0.0, 8.0) - 5.0) < 1e-9
    # pitched down 30 deg, centre row, 8 m away -> 5 - 8 tan 30
    assert abs(target_height(360, 5.0, 60, 1280, 720, -30.0, 8.0) - (5 - 8 * math.tan(math.radians(30)))) < 1e-9


def _patch(bgr):
    return np.full((60, 60, 3), bgr, np.uint8)


def test_chair_colour():
    assert chair_colour(_patch((30, 110, 230)))[0] == "chair_orange"
    assert chair_colour(_patch((128, 128, 130)))[0] == "chair_gray"
    assert chair_colour(_patch((235, 235, 235)))[0] == "chair_white"


def _s(t, box, n=None, coarse="backpack", floor=1, d="EAST"):
    return Sighting(t, box, 0.8, coarse, floor=floor, direction=d, number=(n, 0.9) if n else None)


def test_book_tracks_and_merges_by_number():
    b = TargetBook()
    for i in range(3):
        b.update(i * 0.2, [_s(i * 0.2, (100, 100, 160, 200), 17)])
    # same target seen again much later from elsewhere in the image -> new track, then merged by number
    for i in range(3):
        b.update(10 + i * 0.2, [_s(10 + i * 0.2, (800, 300, 860, 400), 17)])
    assert len(b.targets) == 1 and b.targets[0].number()[0] == 17


def test_policy_needs_a_number_and_resubmits_only_on_change():
    b, p = TargetBook(), Policy()
    for i in range(4):
        b.update(i * 0.2, [_s(i * 0.2, (100, 100, 160, 200), None)])     # decoy: never read a number
    assert p.decide(b.targets[0], 0) is None
    b2 = TargetBook()
    for i in range(3):
        b2.update(i * 0.2, [_s(i * 0.2, (100, 100, 160, 200), 17)])
    tr = b2.targets[0]
    pk, _ = p.decide(tr, 0)
    assert pk["number"] == 17 and pk["object_type"] == "backpack" and pk["floor"] == 1
    tr.submitted.append(pk)
    assert p.decide(tr, 1) is None                                      # nothing new
    for i in range(6):                                                  # later views say floor 2
        b2.update(1 + i * 0.2, [_s(1 + i * 0.2, (100, 100, 160, 200), 17, floor=2)])
    pk2, _ = p.decide(tr, 1)
    assert pk2["floor"] == 2
    assert p.decide(tr, p.budget) is None                               # budget respected



def test_white_chair_is_a_target():
    from indoor.config import TARGET_TYPES
    assert "chair_white" in TARGET_TYPES and "chair_blue" not in TARGET_TYPES
    b, p = TargetBook(), Policy()
    for i in range(3):
        b.update(i * 0.2, [Sighting(i * 0.2, (100, 100, 160, 200), 0.8, "chair", floor=2, direction="WEST",
                                    number=(5, 0.9), colour=("chair_white", 0.6))])
    pk, _ = p.decide(b.targets[0], 0)
    assert pk["object_type"] == "chair_white" and pk["number"] == 5



def test_tagged_but_unread_target_is_submitted_then_corrected():
    b, p = TargetBook(), Policy()
    for i in range(3):          # A4 tag seen on a backpack, OCR cannot read it yet
        b.update(i * 0.2, [Sighting(i * 0.2, (100, 100, 200, 260), 0.8, "backpack", floor=1, direction="EAST",
                                    tag_box=(120, 130, 180, 200))])
    tr = b.targets[0]
    pk, _ = p.decide(tr, 0)
    assert pk["number"] == p.fallback_number and pk["object_type"] == "backpack"
    assert pk["bbox"] == [100, 100, 200, 260]
    tr.submitted.append(pk)
    for i in range(2):          # closer view: the number is read twice -> corrected packet
        b.update(1 + i * 0.2, [Sighting(1 + i * 0.2, (100, 100, 200, 260), 0.8, "backpack", floor=1,
                                        direction="EAST", tag_box=(120, 130, 180, 200), number=(17, 0.9))])
    pk2, _ = p.decide(tr, 1)
    assert pk2["number"] == 17


def test_untagged_object_is_a_decoy():
    b, p = TargetBook(), Policy()
    for i in range(6):
        b.update(i * 0.2, [Sighting(i * 0.2, (100, 100, 200, 260), 0.9, "fire_extinguisher", floor=1,
                                    direction="EAST")])
    assert p.decide(b.targets[0], 0) is None


def test_bbox_includes_a_tag_sticking_out():
    b, p = TargetBook(), Policy()
    for i in range(2):
        b.update(i * 0.2, [Sighting(i * 0.2, (100, 100, 140, 260), 0.8, "fire_extinguisher", floor=2,
                                    direction="WEST", tag_box=(90, 150, 150, 230))])
    pk, _ = p.decide(b.targets[0], 0)
    assert pk["bbox"] == [90, 100, 150, 260]


def test_unread_tag_waits_for_ocr_unless_lost_or_closing():
    b, p = TargetBook(), Policy()
    for i in range(3):          # tag seen at t = 0.0 .. 0.4, number not read
        b.update(i * 0.2, [Sighting(i * 0.2, (100, 100, 200, 260), 0.8, "backpack", floor=1, direction="EAST",
                                    tag_box=(120, 130, 180, 200))])
    tr = b.targets[0]
    assert p.decide(tr, 0, now=0.5) is None                 # still in view, OCR may read it soon
    assert p.decide(tr, 0, now=0.5, closing=True) is not None
    assert p.decide(tr, 0, now=1.6) is None                 # out of view only 1.2 s (< lost_s): wait
    assert p.decide(tr, 0, now=2.6) is not None             # out of view 2.2 s
    assert p.decide(tr, 0, now=3.5) is not None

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
