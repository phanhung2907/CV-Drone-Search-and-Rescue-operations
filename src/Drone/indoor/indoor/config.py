"""Indoor final constants (rules v1.1 + organiser updates relayed by the user, 2026-11-04)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, WORK, WEIGHTS = ROOT / "data", ROOT / "work", ROOT / "weights"

# Detector classes (ids are fixed: built datasets use them). Chairs are the ORIGINAL three stools,
# white / orange / gray, all valid targets when they carry a number (user 2026-11-04: "chỉ có 3 ghế:
# trắng, xám, cam"). chair_blue is kept only as an unused slot so ids do not shift.
CLASSES = ["chair_orange", "chair_blue", "chair_gray", "backpack", "fire_extinguisher", "chair_white", "number_tag"]
TARGET_TYPES = ["chair_orange", "chair_gray", "chair_white", "backpack", "fire_extinguisher"]
DECOYS = set()          # objects WITHOUT a number are the decoys (handled by the policy)

# object_type string sent to the server per class. The v1.1 PDF lists chair_orange / chair_blue /
# chair_gray; the name for the white stool is NOT confirmed yet -> change here when BTC answers.
PACKET_TYPE = {"chair_orange": "chair_orange", "chair_gray": "chair_gray", "chair_white": "chair_white",
               "backpack": "backpack", "fire_extinguisher": "fire_extinguisher"}

# hexdet (outdoor) labels -> these classes
OLD_TO_NEW = {0: CLASSES.index("chair_white"), 1: CLASSES.index("chair_orange"), 2: CLASSES.index("chair_gray")}
