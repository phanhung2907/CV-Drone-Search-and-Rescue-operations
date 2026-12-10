"""The mission pipeline, one frame at a time (no UI, no I/O, so it can be replayed and tested):

  YOLO (objects + A4 tags, one pass) -> ByteTrack ids -> tag assigned to the object it sits on
  -> sharpness of the tag crop -> OCR (background thread) on the K sharpest tag crops per target
  -> number vote; floor / direction from telemetry -> Policy decides (re)submissions
  -> packet + evidence frame (the sharpest view whose OCR agrees with the vote).
"""
import math
import queue
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

from indoor.config import TARGET_TYPES
from indoor.core import Policy, Sighting, Target, bearing_of_pixel, direction_of, floor_of, target_height
from indoor.live_io import hfov_for_zoom

TAG = "number_tag"


@dataclass
class GeoConfig:
    hfov: float = None            # measured live-view FOV, deg (None: from the zoom in telemetry)
    yaw_offset: float = 0.0       # added to the gimbal yaw (compass bias measured on Friday)
    north_offset: float = -18.0   # bearing the organisers call NORTH (building A axes ~342 deg)
    wall_dist: float = 12.0       # horizontal drone -> corridor distance when the laser is not on target, m
    floor_h: float = 3.6          # floor-to-floor height, m (laser clusters in the BTC indoor sample 05/11)
    ground_z: float = -1.3        # floor-1 slab relative to take-off, m (sample; depends on the take-off spot)
    latency: float = 0.0          # video lag behind telemetry, s (frame captured at t_recv - latency)
    floors: tuple = (1, 2, 3)     # floors with targets: teacher 05/11 "đến tầng seminar (3), không đặt ở tầng 4, 5"


@dataclass
class Evidence:
    score: float
    frame: np.ndarray
    box: tuple                    # object box UNION tag box, in this frame's pixels
    sighting: Sighting = None


@dataclass
class TrackInfo:
    target: Target
    ocr_scores: list = field(default_factory=list)
    evidence: list = field(default_factory=list)


def sharpness(gray):
    """Variance of the Laplacian on a height-normalised crop (comparable between crops)."""
    h = gray.shape[0]
    if h < 8:
        return 0.0
    g = cv2.resize(gray, (max(8, int(gray.shape[1] * 64 / h)), 64), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def assign_tags(objs, tags):
    """Each tag goes to the object it sits on: tag centre inside the object box (grown 15 %), most
    overlap wins; a tag sticking out of a narrow object (extinguisher) still counts."""
    out = {}
    for tb in tags:
        cx, cy = (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2
        best, bscore = None, 0.0
        for i, ob in enumerate(objs):
            w, h = ob[2] - ob[0], ob[3] - ob[1]
            if not (ob[0] - 0.15 * w <= cx <= ob[2] + 0.15 * w and ob[1] - 0.15 * h <= cy <= ob[3] + 0.15 * h):
                continue
            ix = max(0.0, min(tb[2], ob[2]) - max(tb[0], ob[0])) * max(0.0, min(tb[3], ob[3]) - max(tb[1], ob[1]))
            s = ix / max(1.0, (tb[2] - tb[0]) * (tb[3] - tb[1]))
            if s > bscore or best is None:
                best, bscore = i, s
        if best is not None and (best not in out or bscore > out[best][1]):
            out[best] = (tb, bscore)
    return {i: tb for i, (tb, _) in out.items()}


class Engine:
    def __init__(self, weights, imgsz=960, conf=0.25, device=None, reader=None, policy=None, geo=None,
                 ocr_k=5, tracker="bytetrack.yaml", n_targets=10):
        from ultralytics import YOLO
        self.model = YOLO(weights, task="detect")
        self.imgsz, self.conf, self.device, self.tracker = imgsz, conf, device, tracker
        self.reader, self.policy, self.geo = reader, policy or Policy(), geo or GeoConfig()
        self.ocr_k, self.n_targets = ocr_k, n_targets
        self.tracks, self.alias, self.lock = {}, {}, threading.Lock()
        self.floor_override, self.dir_override = None, None
        self.jobs, self.ocr_dropped = queue.Queue(maxsize=16), 0
        if reader is not None:
            threading.Thread(target=self._ocr_loop, daemon=True).start()

    # ------------------------------------------------------------------ geometry
    def floor_dir(self, pose, box, W, H):
        if pose is None:
            return self.floor_override, self.dir_override
        g = self.geo
        hfov = g.hfov or hfov_for_zoom(pose.zoom)
        u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        bearing = bearing_of_pixel(u, W, hfov, pose.g_yaw + g.yaw_offset)
        d = direction_of(bearing, g.north_offset)
        on_laser = box[0] <= W / 2 <= box[2] and box[1] <= H / 2 <= box[3]
        dist = pose.laser_dist * math.cos(math.radians(pose.g_pitch)) if (pose.laser_dist and on_laser) else g.wall_dist
        z = target_height(v, pose.height, hfov, W, H, pose.g_pitch, dist)
        f = floor_of(z, g.floor_h, g.ground_z, valid=g.floors)
        return (self.floor_override or f), (self.dir_override or d)

    # ------------------------------------------------------------------ OCR
    def _ocr_loop(self):
        while True:
            info, s, crop = self.jobs.get()
            try:
                r = self.reader.read(crop)
            except Exception:  # noqa: BLE001
                r = None
            if r:
                with self.lock:
                    s.number = r
                    info.target.votes.add(r)

    def _maybe_ocr(self, info, s, frame, tb):
        tr = info.target
        n, share = tr.number()
        if n is not None and tr.n_reads() >= 3 and share >= 0.8:
            return                                          # number settled: save the CPU
        h, w = tb[3] - tb[1], tb[2] - tb[0]
        if h < 12 or w < 8:
            return
        m = 0.15
        x1, y1 = int(max(0, tb[0] - m * w)), int(max(0, tb[1] - m * h))
        x2, y2 = int(min(frame.shape[1], tb[2] + m * w)), int(min(frame.shape[0], tb[3] + m * h))
        crop = frame[y1:y2, x1:x2]
        sh = sharpness(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        if len(info.ocr_scores) >= self.ocr_k and sh <= 1.1 * min(info.ocr_scores):
            return
        try:
            self.jobs.put_nowait((info, s, crop.copy()))
        except queue.Full:
            self.ocr_dropped += 1
            return
        info.ocr_scores = sorted(info.ocr_scores + [sh])[-self.ocr_k:]
        score = sh * min(1.0, h / 60.0) * s.conf
        if len(info.evidence) < 4 or score > min(e.score for e in info.evidence):
            info.evidence = sorted(info.evidence + [Evidence(score, frame.copy(), union(s.box, tb), s)],
                                   key=lambda e: -e.score)[:4]

    # ------------------------------------------------------------------ per frame
    def process(self, t, frame, pose=None):
        """Detect + track + update targets. Returns drawing info [(box, name, tid, conf)]."""
        H, W = frame.shape[:2]
        r = self.model.track(frame, persist=True, tracker=self.tracker, conf=self.conf, imgsz=self.imgsz,
                             verbose=False, device=self.device)[0]
        names = r.names
        objs, tags, draw = [], [], []
        if r.boxes is not None and len(r.boxes):
            ids = r.boxes.id.cpu().numpy().astype(int).tolist() if r.boxes.id is not None else [None] * len(r.boxes)
            for b, c, k, tid in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy(), ids):
                name = names[int(k)]
                box = tuple(float(v) for v in b)
                draw.append((box, name, tid, float(c)))
                if name == TAG:
                    tags.append(box)
                elif name in TARGET_TYPES and tid is not None:
                    objs.append((box, float(c), name, tid))
        on = assign_tags([o[0] for o in objs], tags)
        with self.lock:
            for i, (box, c, name, tid) in enumerate(objs):
                tid = self.alias.get(tid, tid)
                info = self.tracks.get(tid)
                if info is None:
                    old = self._reidentify(t, box, name)
                    if old is not None:                     # ByteTrack lost and re-created the same object
                        self.alias[tid] = old
                        tid, info = old, self.tracks[old]
                    else:
                        info = self.tracks[tid] = TrackInfo(Target(id=tid))
                floor, d = self.floor_dir(pose, box, W, H)
                s = Sighting(t, box, c, name, floor=floor, direction=d, tag_box=on.get(i))
                info.target.add(s)
                if s.tag_box is not None and self.reader is not None:
                    self._maybe_ocr(info, s, frame, s.tag_box)
                elif s.tag_box is not None and not info.evidence:
                    info.evidence = [Evidence(c, frame.copy(), union(box, s.tag_box), s)]
            self._merge_by_number()
        return draw

    def _reidentify(self, t, box, name, max_gap=2.0):
        """A new track id close (in time and image position) to a recently lost target is the same
        object: the camera pans and ByteTrack re-creates ids. Same type preferred; any type if the
        boxes clearly overlap (the class can flicker, e.g. orange extinguisher / orange stool)."""
        best, bscore = None, 0.0
        diag = math.hypot(box[2] - box[0], box[3] - box[1])
        for tid, info in self.tracks.items():
            tr = info.target
            gap = t - tr.last_t
            if gap <= 0 or gap > max_gap or tr.last_box is None:
                continue
            lb = tr.last_box
            ix = max(0.0, min(box[2], lb[2]) - max(box[0], lb[0])) * max(0.0, min(box[3], lb[3]) - max(box[1], lb[1]))
            u = (box[2] - box[0]) * (box[3] - box[1]) + (lb[2] - lb[0]) * (lb[3] - lb[1]) - ix
            ov = ix / u if u > 0 else 0.0
            d = math.hypot((box[0] + box[2] - lb[0] - lb[2]) / 2, (box[1] + box[3] - lb[1] - lb[3]) / 2)
            same = tr.type()[0] == name
            score = ov + (0.5 if same else 0.0) + max(0.0, 1.0 - d / max(1.0, diag))
            if (same and (ov > 0.2 or d < 0.5 * diag)) or ov > 0.5:
                if score > bscore:
                    best, bscore = tid, score
        return best

    def _merge_by_number(self):
        seen = {}
        for tid in sorted(self.tracks):
            info = self.tracks[tid]
            tr = info.target
            n, share = tr.number()
            typ, _ = tr.type()
            if n is None or share < 0.6 or tr.n_reads() < 2:
                continue
            key = (typ, n)
            if key in seen:                                   # same physical target re-acquired later
                keep = self.tracks[seen[key]]
                for s in tr.sightings:
                    keep.target.add(s)
                keep.target.submitted += tr.submitted
                keep.evidence = sorted(keep.evidence + info.evidence, key=lambda e: -e.score)[:4]
                keep.ocr_scores = sorted(keep.ocr_scores + info.ocr_scores)[-self.ocr_k:]
                del self.tracks[tid]
                self.alias[tid] = seen[key]
                for a, b in list(self.alias.items()):
                    if b == tid:
                        self.alias[a] = seen[key]
            else:
                seen[key] = tid

    # ------------------------------------------------------------------ decisions
    def packets(self, n_sent, now=None, closing=False):
        """[(tid, packet, evidence_frame)] to send now. `closing`: little time left / finishing ->
        unread tagged targets go out with the fallback number instead of waiting for OCR."""
        out = []
        with self.lock:
            for tid, info in sorted(self.tracks.items()):
                d = self.policy.decide(info.target, n_sent + len(out), now, closing)
                if d is None:
                    continue
                pk, s = d
                ev = self._evidence(info)
                if ev is None:
                    continue                                  # no frame showing the tag yet
                x1, y1, x2, y2 = ev.box
                Hh, Ww = ev.frame.shape[:2]
                pk["bbox"] = [int(max(0, x1)), int(max(0, y1)), int(min(Ww - 1, x2)), int(min(Hh - 1, y2))]
                if pk["bbox"][2] <= pk["bbox"][0] or pk["bbox"][3] <= pk["bbox"][1]:
                    continue
                out.append((tid, pk, ev.frame))
        return out

    def _evidence(self, info):
        if not info.evidence:
            return None
        n, _ = info.target.number()
        agree = [e for e in info.evidence if e.sighting is not None and e.sighting.number and e.sighting.number[0] == n]
        return (agree or info.evidence)[0]

    def summary(self):
        """[(tid, type, number, number_ready, floor, direction, has_tag, n_submitted)] for the UI."""
        rows = []
        with self.lock:
            for tid, info in sorted(self.tracks.items()):
                tr = info.target
                typ, _ = tr.type()
                if tr.tag_hits() == 0 and len(tr.sightings) < 3:
                    continue                                  # flicker
                n, _ = tr.number()
                f, _ = tr.floor()
                d, _ = tr.direction()
                rows.append((tid, typ, n, self.policy.number_ready(tr), f, d, tr.tag_hits() > 0, len(tr.submitted)))
        return rows
