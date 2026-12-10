"""Indoor final (rules v1.1, atrium of a 5-storey block): detect the 5 target types, read their
01-99 number, work out floor + direction, and decide what to submit.

Packet: {"object_type", "number", "floor", "direction", "bbox": [xmin, ymin, xmax, ymax]} + frame.
Scoring per physical target: bbox must hug the object, then type 3 + number 3 + floor 2 + direction 2;
the BEST packet per target counts; <= 30 submissions per cycle.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from team.ocr_torch import NumberVote

from team.config import PACKET_TYPE, TARGET_TYPES as TYPES  # noqa: E402
DIRS = ["NORTH", "EAST", "SOUTH", "WEST"]
CHAIR = "chair"

# YOLO-World prompts -> our coarse class (chairs get their colour from chair_colour())
WORLD_PROMPTS = {
    "stool": CHAIR, "hexagonal stool": CHAIR, "plastic stool": CHAIR, "chair": CHAIR,
    "backpack": "backpack", "rucksack": "backpack", "bag": "backpack",
    "fire extinguisher": "fire_extinguisher", "red fire extinguisher": "fire_extinguisher",
}


# ---------------------------------------------------------------------------------------- detection
class Detector:
    """Either our trained model (class names = TYPES, or 'chair' + colours) or YOLO-World zero-shot."""

    def __init__(self, weights, conf=0.25, imgsz=1280, device=None):
        from ultralytics import YOLO
        self.m = YOLO(weights)
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.world = "world" in str(weights).lower()
        if self.world:
            self.prompts = list(WORLD_PROMPTS)
            self.m.set_classes(self.prompts)
            self.names = [WORLD_PROMPTS[p] for p in self.prompts]
        else:
            self.names = [self.m.names[i] for i in sorted(self.m.names)]

    def __call__(self, frame):
        """[(x1, y1, x2, y2, conf, coarse_or_type)] after cross-prompt NMS."""
        r = self.m.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False, device=self.device)[0]
        out = []
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            out.append((*map(float, b), float(c), self.names[int(k)]))
        return nms_merge(out)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def nms_merge(dets, thr=0.55):
    """Different prompts fire on the same object: keep the most confident box per object."""
    dets = sorted(dets, key=lambda d: -d[4])
    keep = []
    for d in dets:
        if all(iou(d, k) < thr for k in keep):
            keep.append(d)
    return keep


def chair_colour(crop):
    """(type, confidence) of a chair crop from its colour: chair_orange / chair_gray / chair_white
    (the three stools of the final, all valid when numbered). A strongly green crop returns
    chair_blue, which is not a target type (kept in case the green stool comes back)."""
    if crop is None or crop.size == 0:
        return None, 0.0
    h, w = crop.shape[:2]
    c = crop[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)]       # skip background at edges
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    sat = (S > 90) & (V > 50)
    orange = sat & (H >= 3) & (H <= 25)
    green = sat & (H >= 35) & (H <= 88)                 # "chair_blue" is a green stool (see above)
    n = len(H)
    fo, fb = orange.sum() / n, green.sum() / n
    if max(fo, fb) > 0.18:
        return ("chair_orange", min(1.0, fo * 2.5)) if fo >= fb else ("chair_blue", min(1.0, fb * 2.5))
    grayish = (S < 60)
    if grayish.mean() > 0.4:
        v = float(np.median(V[grayish]))
        # white vs gray depends on exposure; indoors (shade) a white stool reads ~170-230, gray ~80-160
        return ("chair_white", 0.6) if v > 175 else ("chair_gray", 0.6)
    return "chair_gray", 0.3


# ---------------------------------------------------------------------------------------- geometry
def bearing_of_pixel(u, width, hfov_deg, cam_yaw_deg):
    """Compass bearing (deg) of image column u given the camera's yaw (0 = north, 90 = east)."""
    f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    return (cam_yaw_deg + math.degrees(math.atan((u - width / 2) / f))) % 360


def direction_of(bearing_deg, north_offset_deg=0.0):
    """NORTH / EAST / SOUTH / WEST sector of a bearing. `north_offset_deg` = compass bearing the
    organisers call NORTH (building axis vs magnetic north, or indoor compass bias)."""
    b = (bearing_deg - north_offset_deg) % 360
    return DIRS[int(((b + 45) % 360) // 90)]


def target_height(v, height, hfov_deg, width, height_px, cam_pitch_deg, horiz_dist_m):
    """Height of the target (m, relative to take-off) from its image row v: elevation angle of the
    ray (gimbal pitch + offset of the row) times the horizontal distance to the target."""
    f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    elev = cam_pitch_deg + math.degrees(math.atan((height_px / 2 - v) / f))
    return height + horiz_dist_m * math.tan(math.radians(elev))


def floor_of(z_m, floor_h=3.3, ground_z=0.0, valid=(1, 2)):
    """Floor number of an object whose centre is z_m above take-off. Objects stand on the slab, so a
    floor spans [slab - 0.5 m, next slab - 0.5 m). Clamped to the floors the rules allow."""
    k = int(math.floor((z_m - ground_z + 0.5) / floor_h)) + 1
    return min(max(k, min(valid)), max(valid))


# ---------------------------------------------------------------------------------------- tracking
@dataclass
class Sighting:
    t: float
    box: tuple
    conf: float
    coarse: str
    frame_key: str = ""
    floor: int = None
    direction: str = None
    number: tuple = None            # (n, conf) from OCR or None
    colour: tuple = None            # (type, conf) for chairs
    tag_box: tuple = None           # detected A4 number tag on this object (x1, y1, x2, y2) or None
    floor_w: float = 1.0            # weight of this sighting's floor vote (close views and laser hits count more)
    dir_w: float = 1.0              # weight of this sighting's direction vote (object centred and large in the view)
    floor_calibrated: bool = False


@dataclass
class Target:
    id: int
    sightings: list = field(default_factory=list)
    votes: NumberVote = field(default_factory=NumberVote)
    type_votes: dict = field(default_factory=dict)
    floor_votes: dict = field(default_factory=dict)
    dir_votes: dict = field(default_factory=dict)
    submitted: list = field(default_factory=list)       # packets sent (dicts)
    last_box: tuple = None
    last_t: float = 0.0
    soft: np.ndarray = None                             # sum of the number probabilities of every crop read so far
    calibrated_floor_votes: dict = field(default_factory=dict)

    def add_soft(self, p):
        self.soft = p.copy() if self.soft is None else self.soft + p

    def guess(self):
        """Best guess of the number from all crops, even if no single read was confident (None before any crop)."""
        return None if self.soft is None else int(self.soft.argmax()) + 1

    def add(self, s):
        self.sightings.append(s)
        self.last_box, self.last_t = s.box, s.t
        typ, tc = (s.colour if s.coarse == CHAIR and s.colour else (s.coarse, s.conf))
        self.type_votes[typ] = self.type_votes.get(typ, 0.0) + s.conf * max(tc, 0.2)
        self.votes.add(s.number)
        if s.floor is not None:
            scores = self.calibrated_floor_votes if s.floor_calibrated else self.floor_votes
            scores[s.floor] = scores.get(s.floor, 0.0) + s.floor_w
        if s.direction is not None:
            self.dir_votes[s.direction] = self.dir_votes.get(s.direction, 0.0) + s.dir_w

    @staticmethod
    def _top(d):
        if not d:
            return None, 0.0
        k, v = max(d.items(), key=lambda kv: kv[1])
        return k, v / sum(d.values())

    def type(self):
        return self._top(self.type_votes)

    def number(self):
        return self.votes.best()

    def floor(self):
        return self._top(self.floor_scores())

    def floor_scores(self):
        return self.calibrated_floor_votes or self.floor_votes

    def direction(self):
        return self._top(self.dir_votes)

    def n_reads(self):
        return sum(1 for s in self.sightings if s.number)

    def tag_hits(self):
        """Sightings where an A4 tag was seen on the object (a tag = valid target, even unread)."""
        return sum(1 for s in self.sightings if s.tag_box is not None or s.number)

    def best_sighting(self):
        """Evidence frame: the judge must see the object AND its tag. Prefer a sighting whose OCR
        agrees with the vote, then any with a visible tag; largest box (closest view)."""
        n, _ = self.number()
        cands = ([s for s in self.sightings if s.number and s.number[0] == n]
                 or [s for s in self.sightings if s.tag_box is not None] or self.sightings)
        return max(cands, key=lambda s: (s.box[2] - s.box[0]) * (s.box[3] - s.box[1]) * s.conf)


class TargetBook:
    """Image-space tracking (IoU over the last ~1.5 s) + identity by number: two tracks that read the
    same type + number are the same physical target, whatever direction they were seen from."""

    def __init__(self, iou_thr=0.25, max_gap_s=1.5):
        self.targets, self.iou_thr, self.max_gap = [], iou_thr, max_gap_s

    def update(self, t, sightings):
        used = set()
        for s in sorted(sightings, key=lambda s: -s.conf):
            best, bi = None, self.iou_thr
            for tr in self.targets:
                if tr.id in used or t - tr.last_t > self.max_gap:
                    continue
                v = iou(s.box, tr.last_box)
                if v > bi:
                    best, bi = tr, v
            if best is None:
                best = Target(id=len(self.targets) + 1)
                self.targets.append(best)
            best.add(s)
            used.add(best.id)
        self._merge_by_number()
        return self.targets

    def _merge_by_number(self):
        seen = {}
        for tr in list(self.targets):
            n, share = tr.number()
            typ, _ = tr.type()
            if n is None or share < 0.6 or tr.n_reads() < 2:
                continue
            key = (typ, n)
            if key in seen and seen[key] is not tr:
                keep = seen[key]
                for s in tr.sightings:
                    keep.add(s)
                keep.submitted += tr.submitted
                self.targets.remove(tr)
            else:
                seen[key] = tr


# ---------------------------------------------------------------------------------------- policy
@dataclass
class Policy:
    """When to (re)submit. The best packet per target counts, so a corrected packet never hurts;
    the cap is the 30 submissions per cycle (keep a reserve)."""
    budget: int = 120              # total packets over the run (the server rate limit is handled by Submitter)
    per_target: int = 3
    min_reads: int = 2
    min_share: float = 0.6
    min_conf_single: float = 1.01   # >1 = never trust a single OCR read (test clip: '42' read once as '7')
    min_tag_hits: int = 2          # frames with the A4 tag seen before an unread target is submitted
    fallback_number: int = 1       # sent while the number is unread (type+floor+direction = 7 pts)
    unread_wait_s: float = 3.0     # give OCR this long after the first tag sighting before a fallback packet
    lost_s: float = 2.0            # ...unless the target has left the view this long (it may not come back)

    def number_ready(self, tr):
        n, share = tr.number()
        if n is None:
            return False
        strong_single = tr.n_reads() == 1 and max(tr.votes.score.values()) >= self.min_conf_single
        return (tr.n_reads() >= self.min_reads and share >= self.min_share) or strong_single

    def ready(self, tr, now=None, closing=False):
        """Valid target = a target-type object carrying an A4 number tag (no tag -> decoy). The
        number itself is worth 3 of the 10 points, so an unread tag is still worth submitting -
        but only once OCR had its chance (wait), the target left the view, or time runs out."""
        typ, _ = tr.type()
        if typ not in TYPES:
            return False
        if self.number_ready(tr):
            return True
        if tr.tag_hits() < self.min_tag_hits:
            return False
        if now is None or closing:
            return True
        first_tag = min(s.t for s in tr.sightings if s.tag_box is not None or s.number)
        return now - first_tag >= self.unread_wait_s or now - tr.last_t >= self.lost_s

    def packet(self, tr):
        s = tr.best_sighting()
        f, _ = tr.floor()
        d, _ = tr.direction()
        # a wrong number scores the same as an unread one: send the best guess until the vote settles
        n = int(tr.number()[0]) if self.number_ready(tr) else (tr.guess() or self.fallback_number)
        box = s.box
        if s.tag_box is not None:                             # the box must also show the tag
            box = (min(box[0], s.tag_box[0]), min(box[1], s.tag_box[1]),
                   max(box[2], s.tag_box[2]), max(box[3], s.tag_box[3]))
        return {"object_type": PACKET_TYPE[tr.type()[0]], "number": n, "floor": int(f or 1),
                "direction": d or "NORTH", "bbox": [int(round(v)) for v in box]}, s

    def decide(self, tr, n_sent_total, now=None, closing=False):
        """Packet to send now, or None. The best packet per target counts, so a packet that adds
        information (number now read, floor / direction changed) is worth its slot."""
        if n_sent_total >= self.budget or not self.ready(tr, now, closing):
            return None
        pk, s = self.packet(tr)
        calibrated = bool(tr.calibrated_floor_votes)
        floor_correction = (calibrated and bool(tr.submitted)
                            and not any(p.get("_floor_calibrated") for p in tr.submitted)
                            and tr.submitted[-1]["floor"] != pk["floor"])
        if len(tr.submitted) >= self.per_target and not floor_correction:
            return None
        last_read = next((p for p in reversed(tr.submitted) if p.get("_number_read")), None)
        if floor_correction and last_read and tr.n_reads() < 3:
            pk["number"] = last_read["number"]
        key = {k: pk[k] for k in ("object_type", "number", "floor", "direction")}
        if any({k: p[k] for k in key} == key for p in tr.submitted):
            return None                                       # nothing new to say about this target
        if last_read and tr.n_reads() < 3 and not floor_correction:
            return None                                       # change a read number only on solid evidence
        pk["_number_read"] = self.number_ready(tr)            # internal flag; stripped before sending
        pk["_floor_calibrated"] = calibrated
        return pk, s
