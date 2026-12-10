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

from team.config import TARGET_TYPES
from team.core import Policy, Sighting, Target, direction_of
from team.telemetry import hfov_for_zoom

TAG = "number_tag"


@dataclass
class GeoConfig:
    hfov: float = None            # measured live-view FOV, deg (None: from the zoom in telemetry)
    yaw_source: str = "head"      # "head" = attitude_head (matches the BTC compass marks and both test flights 06/11)
    yaw_offset: float = 0.0       # added to the yaw
    north_offset: float = -11.25   # bearing the organisers call NORTH (lift side)
    ground_z: float = 0.0         # floor-1 slab relative to take-off, m; refined live from the laser
    latency: float = 0.0          # video lag behind telemetry, s
    floors: tuple = (1, 2, 3)     # teacher 05/11 + test flights 06/11: targets stand on 3 levels only
    # deck height above the floor-1 slab, m: laser clusters of both test flights (0 / 4.2 / 8), team table above that
    levels: dict = field(default_factory=lambda: {1: 0.0, 2: 4.2, 3: 8.0, 4: 12.0, 5: 15.0})
    # atrium centre: mean of the two test flights' ranges; GPS shifts up to about 5 m between flights, so it is replaced live by the
    # middle of this flight's own range once the drone has covered enough of the atrium
    centre_lat: float = 13.804016
    centre_lon: float = 109.219086
    centre_min_range: float = 8.0   # m, in both axes
    corner_band: float = 20.0       # deg: a heading this close to a sector limit is a diagonal view of a corner


# apparent width (m) of each target box, calibrated on the test flights 06/11 (stool boxes include the sides)
OBJ_SIZE_M = {"chair_orange": 0.78, "chair_gray": 0.78, "chair_white": 0.78, "backpack": 0.55, "fire_extinguisher": 0.5}
TAG_SIZE_M = 0.297                # long side of the A4 sheet
STOOLS = {"chair_orange", "chair_gray", "chair_white"}


def on_terrazzo(gray, box, frame=None):
    """True if the object stands on the star terrazzo of floor 1 (band beside and under the box): many strong edges in
    many directions; balcony tile, rails and walls give few edges in 1-2 directions. The stone has no vivid colour, so plants and
    banners (also many edges) are ruled out when the colour frame is given."""
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    bw, bh = x1 - x0, y1 - y0
    X0, X1, Y0, Y1 = max(0, int(x0 - 0.5 * bw)), min(W, int(x1 + 0.5 * bw)), max(0, int(y0 - 0.2 * bh)), min(H, int(y1 + 0.6 * bh))
    if X1 - X0 < 16 or Y1 - Y0 < 16:
        return False
    g = gray[Y0:Y1, X0:X1]
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    m = np.ones(g.shape, bool)
    m[max(0, y0 - Y0):max(0, y1 - Y0), max(0, x0 - X0):max(0, x1 - X0)] = False
    if m.sum() < 150:
        return False
    strong = (np.hypot(gx, gy) > 40) & m
    if strong.sum() < 0.2 * m.sum():
        return False
    hist, _ = np.histogram(np.mod(np.arctan2(gy, gx)[strong], np.pi), bins=8, range=(0, np.pi))
    q = hist / hist.sum()
    if float(-(q[q > 0] * np.log(q[q > 0])).sum()) <= 1.7:
        return False
    if frame is not None:
        s = cv2.cvtColor(frame[Y0:Y1, X0:X1], cv2.COLOR_BGR2HSV)[..., 1]
        if (s[m] > 90).mean() > 0.2:                      # vivid plant / banner around the object, not stone
            return False
    return True


def ray_of_pixel(u, v, W, H, hfov, pitch):
    """(depression deg, azimuth offset deg from the camera heading) of the ray through pixel (u, v)."""
    f = (W / 2) / math.tan(math.radians(hfov) / 2)
    dp = math.radians(-pitch)
    x, y = (u - W / 2) / f, (v - H / 2) / f
    fwd = math.cos(dp) - y * math.sin(dp)                 # horizontal, along the heading
    down = math.sin(dp) + y * math.cos(dp)
    return math.degrees(math.atan2(down, math.hypot(fwd, x))), math.degrees(math.atan2(x, fwd))


@dataclass
class Evidence:
    score: float
    frame: np.ndarray
    box: tuple                    # object box UNION tag box, in this frame's pixels
    sighting: Sighting = None
    frame_id: str = ""
    captured_ms: int = 0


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
    overlap wins; a tag sticking out of a narrow object (extinguisher) or lying right beside it
    (seen in the test flights) still counts, unless another object actually carries it."""
    out = {}
    for tb in tags:
        cx, cy = (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2
        best, bscore = None, 0.0
        for i, ob in enumerate(objs):
            w, h = ob[2] - ob[0], ob[3] - ob[1]
            mx, my = max(0.15 * w, 0.8 * (tb[2] - tb[0])), max(0.15 * h, 0.8 * (tb[3] - tb[1]))
            if not (ob[0] - mx <= cx <= ob[2] + mx and ob[1] - my <= cy <= ob[3] + my):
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
                 ocr_k=8, tracker="bytetrack.yaml", n_targets=10, scan_strategy=None):
        from ultralytics import YOLO
        self.model = YOLO(weights, task="detect")
        self.imgsz, self.conf, self.device, self.tracker = imgsz, conf, device, tracker
        self.reader, self.policy, self.geo = reader, policy or Policy(), geo or GeoConfig()
        self.scan_strategy = scan_strategy
        self.detection_count = self.tag_pair_count = self.floor_fallback_count = 0
        self.ocr_k, self.n_targets = ocr_k, n_targets
        self.tracks, self.alias, self.lock = {}, {}, threading.Lock()
        self._ground_hits, self._last_laser = [], None
        self._lat, self._lon = [None, None], [None, None]          # min, max of the drone's position this flight
        self.floor_override, self.dir_override = None, None
        self.jobs, self.ocr_dropped = queue.Queue(maxsize=16), 0
        if reader is not None:
            threading.Thread(target=self._ocr_loop, daemon=True).start()

    # ------------------------------------------------------------------ geometry
    def _laser_update(self, pose):
        """Refine the floor-1 slab height from laser hits on the lowest level (the take-off spot may be on the stage)."""
        if not pose.laser_dist or pose.g_pitch > -25 or self._last_laser == (pose.laser_dist, pose.height):
            return
        self._last_laser = (pose.laser_dist, pose.height)
        z = pose.height + pose.laser_dist * math.sin(math.radians(pose.g_pitch))
        if -3.5 < z < 2.5:
            self._ground_hits.append(z)
            if len(self._ground_hits) >= 6:
                self.geo.ground_z = float(np.median(self._ground_hits))

    def _centre(self, pose):
        """Atrium centre (lat, lon, metres per deg of lon) for this flight."""
        g = self.geo
        kx = 111320.0 * math.cos(math.radians(g.centre_lat))
        if pose.lat and pose.lon and pose.height > 3:
            self._lat = [min(pose.lat, self._lat[0] or pose.lat), max(pose.lat, self._lat[1] or pose.lat)]
            self._lon = [min(pose.lon, self._lon[0] or pose.lon), max(pose.lon, self._lon[1] or pose.lon)]
        if self._lat[0] and (self._lat[1] - self._lat[0]) * 110574.0 >= g.centre_min_range and (self._lon[1] - self._lon[0]) * kx >= g.centre_min_range:
            return (self._lat[0] + self._lat[1]) / 2, (self._lon[0] + self._lon[1]) / 2, kx
        return g.centre_lat, g.centre_lon, kx

    def _direction(self, pose, yaw, az, dep, floor, floors):
        """Heading says which wall the camera faces, which is right for the galleries. It is wrong on floor 1 (the drone may look at an
        object from the far side of it) and at corners (diagonal view), so there the object's position around the atrium centre decides."""
        g = self.geo
        head_dir = direction_of(yaw + g.yaw_offset, g.north_offset)
        rel = ((yaw + g.yaw_offset - g.north_offset) % 90.0)            # 45 = sector limit
        corner = abs(rel - 45.0) < g.corner_band
        if not (pose.lat and pose.lon) or not (floor == min(floors) or corner) or dep < 3:
            return head_dir
        clat, clon, kx = self._centre(pose)
        drop = max(pose.height - g.ground_z - g.levels.get(floor, 0.0), 0.5)
        d = drop / max(math.tan(math.radians(dep)), 0.15)
        b = math.radians(yaw + az)
        x = (pose.lon - clon) * kx + d * math.sin(b)
        y = (pose.lat - clat) * 110574.0 + d * math.cos(b)
        if math.hypot(x, y) < 1.5:
            return head_dir                                              # practically at the centre: no side to speak of
        return direction_of(math.degrees(math.atan2(x, y)), g.north_offset)

    def floor_dir(self, pose, box, W, H, name=None, tag=None, gray=None, frame=None):
        """(floor, direction, vote weight). Floor: the ray from the camera meets each deck at a known distance, so each
        deck predicts an apparent size; the best match wins. Terrazzo around the object means floor 1, its absence
        rules floor 1 out. A laser hit on the object beats all of that."""
        g = self.geo
        if pose is None:                                      # no telemetry: only the floor surface is left to go on
            if self.floor_override or gray is None:
                return self.floor_override, self.dir_override, 1.0
            low = min(g.floors)
            return (low if on_terrazzo(gray, box, frame) else low + 1), self.dir_override, 1.0
        hfov = g.hfov or hfov_for_zoom(pose.zoom)
        f = (W / 2) / math.tan(math.radians(hfov) / 2)
        bw, bh = box[2] - box[0], box[3] - box[1]
        u, v = (box[0] + box[2]) / 2, box[3] - 0.2 * bh       # near the ground contact
        dep, az = ray_of_pixel(u, v, W, H, hfov, pose.g_pitch)
        yaw = pose.head if g.yaw_source == "head" else pose.g_yaw
        self._centre(pose)
        d = direction_of(yaw + g.yaw_offset, g.north_offset)
        if self.floor_override:
            return self.floor_override, (self.dir_override or d), 1.0
        floors = [k for k in g.floors if k in g.levels]
        margin = 40
        if pose.laser_dist and box[0] - margin <= W / 2 <= box[2] + margin and box[1] - margin <= H / 2 <= box[3] + margin:
            z = pose.height + pose.laser_dist * math.sin(math.radians(pose.g_pitch)) - g.ground_z
            k = min(floors, key=lambda n: abs(g.levels[n] - z))
            if abs(g.levels[k] - z) < 1.6:                    # else the laser hit something else (rail, head)
                return k, (self.dir_override or self._direction(pose, yaw, az, dep, k, floors)), 12.0
        terr = on_terrazzo(gray, box, frame) if gray is not None else None
        low = min(floors)
        s = max(math.sin(math.radians(dep)), 0.2)
        if terr and name in STOOLS:                           # busy background but far too big for a stool on floor 1 (bags and extinguishers vary too much in size to judge)
            drop = pose.height - g.ground_z - g.levels[low]
            if drop > 1 and bw > 1.5 * f * OBJ_SIZE_M[name] * s / drop:
                terr = False
        cands = floors if terr is None else ([low] if terr else [k for k in floors if k != low])
        best, bs = None, 1e9
        obs = bw if name in STOOLS else max(bw, bh)
        for k in cands or floors:
            drop = pose.height - g.ground_z - g.levels[k] - (0.25 if name in STOOLS else 0.0)
            if drop < 0.5:
                continue
            slant = drop / s
            sc = abs(math.log(max(obs, 1.0) / (f * OBJ_SIZE_M.get(name, 0.6) / slant)))
            if tag is not None:
                sc = 0.5 * sc + 0.5 * abs(math.log(max(tag[2] - tag[0], tag[3] - tag[1], 1.0) / (f * TAG_SIZE_M / slant)))
            if sc < bs:
                best, bs = k, sc
        if best is None:
            best = low
        # the floors differ most in apparent size up close: weight grows with the square of the size
        return best, (self.dir_override or self._direction(pose, yaw, az, dep, best, floors)), min(9.0, max(0.25, (bw / 40.0) ** 2))

    def is_table(self, pose, box, W, H, name, gray):
        """Orange competitor tables on floor 1 (photos 06/11): far bigger than a stool would look down there."""
        if name != "chair_orange" or box[0] <= 2 or box[2] >= W - 2 or box[1] <= 2 or box[3] >= H - 2:
            return False
        bw, bh = box[2] - box[0], box[3] - box[1]
        if max(bw, bh) > 2.3 * min(bw, bh):
            return True
        if pose is None or gray is None or not on_terrazzo(gray, box):
            return False
        hfov = self.geo.hfov or hfov_for_zoom(pose.zoom)
        f = (W / 2) / math.tan(math.radians(hfov) / 2)
        dep, _ = ray_of_pixel((box[0] + box[2]) / 2, box[3] - 0.2 * bh, W, H, hfov, pose.g_pitch)
        drop = pose.height - self.geo.ground_z - 0.25
        return drop > 1 and bw > 2.6 * f * OBJ_SIZE_M[name] / (drop / max(math.sin(math.radians(dep)), 0.2))

    # ------------------------------------------------------------------ OCR
    def _ocr_loop(self):
        while True:
            info, s, crop = self.jobs.get()
            try:
                q = self.reader.probs(crop)
            except Exception:  # noqa: BLE001
                continue
            k = int(q.argmax())
            with self.lock:
                info.target.add_soft(q)
                if q[k] >= self.reader.min_conf:
                    s.number = (k + 1, float(q[k]))
                    info.target.votes.add(s.number)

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
            fid, cms = self._meta
            info.evidence = sorted(info.evidence + [Evidence(score, frame, union(s.box, tb), s, fid, cms)],
                                   key=lambda e: -e.score)[:4]

    # ------------------------------------------------------------------ per frame
    def process(self, t, frame, pose=None, meta=("", 0), scan_sample=None, mission=None):
        """Detect + track + update targets. `meta` = (frame_id, captured_at_ms) of this frame, kept
        with the evidence. Returns drawing info [(box, name, tid, conf)]."""
        H, W = frame.shape[:2]
        self._meta = meta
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
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if pose is not None:
            self._laser_update(pose)
        objs = [o for o in objs if not self.is_table(pose, o[0], W, H, o[2], gray)]
        on = assign_tags([o[0] for o in objs], tags)
        self.detection_count += len(draw)
        self.tag_pair_count += len(on)
        scan = self.scan_strategy
        view = scan.prepare(t, frame, scan_sample, mission or {}) if scan and objs else None
        unknown = set()
        with self.lock:
            for i, (box, c, name, tid) in enumerate(objs):
                floor, d, fw = self.floor_dir(pose, box, W, H, name, on.get(i), gray, frame)
                calibrated = False
                if view is not None:
                    if scan.floor_mode == "new":
                        scan_floor = view.floor(box)
                        if scan_floor is not None:
                            floor, fw = scan_floor, 1.0
                            calibrated = True
                        elif pose is not None and floor is not None:
                            self.floor_fallback_count += 1
                            fw = min(fw, 1.0)
                        else:
                            floor = None
                            unknown.add(tid)
                    if scan.direction_mode == "new":
                        d = view.direction
                        if d is None:
                            unknown.add(tid)
                tid = self.alias.get(tid, tid)
                info = self.tracks.get(tid)
                if info is None:
                    old = self._reidentify(t, box, name)
                    if old is not None:                     # ByteTrack lost and re-created the same object
                        self.alias[tid] = old
                        tid, info = old, self.tracks[old]
                    else:
                        info = self.tracks[tid] = TrackInfo(Target(id=tid))
                # the heading says which wall the camera faces only for what is in front of it: side-of-frame views count little
                centred = max(0.05, 1.0 - abs((box[0] + box[2]) / 2 - W / 2) / (W / 2))
                dw = centred * min(3.0, max(0.5, (box[2] - box[0]) / 40.0))
                s = Sighting(t, box, c, name, floor=floor, direction=d, tag_box=on.get(i),
                             floor_w=fw, dir_w=dw, floor_calibrated=calibrated)
                info.target.add(s)
                if s.tag_box is not None:
                    if self.reader is not None:
                        self._maybe_ocr(info, s, frame, s.tag_box)
                    if not info.evidence:
                        info.evidence = [Evidence(0.0, frame, union(box, s.tag_box), s, *meta)]
            self._merge_by_number()
        if unknown:
            draw = [(box, f"{name} UNKNOWN" if tid in unknown and name != TAG else name, tid, conf)
                    for box, name, tid, conf in draw]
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

    @staticmethod
    def _distinct(a, b):
        """Two tracks reading the same number are different objects only on clear evidence: both firmly on different floors,
        or both firmly different types (the test flights have two gray stools 39 on two floors and stools 12 of two colours)."""
        for va, vb, need in ((a.floor_scores(), b.floor_scores(), 6.0), (a.type_votes, b.type_votes, 4.0)):
            if not va or not vb:
                continue
            ka, kb = max(va, key=va.get), max(vb, key=vb.get)
            sa, sb = va[ka] / sum(va.values()), vb[kb] / sum(vb.values())
            if ka != kb and va[ka] >= need and vb[kb] >= need and sa >= 0.75 and sb >= 0.75:
                return True
        return False

    def _merge_by_number(self):
        """A target is what its tag says: tracks with the same settled number pool their type, floor and direction votes."""
        groups = {}
        for tid in sorted(self.tracks):
            tr = self.tracks[tid].target
            n, share = tr.number()
            if n is None or share < 0.6 or tr.n_reads() < 2:
                continue
            keep_id = next((k for k in groups.get(n, []) if not self._distinct(self.tracks[k].target, tr)), None)
            if keep_id is None:
                groups.setdefault(n, []).append(tid)
                continue
            keep, info = self.tracks[keep_id], self.tracks[tid]
            last_t, last_box = max((keep.target.last_t, keep.target.last_box), (tr.last_t, tr.last_box), key=lambda z: z[0])
            for s in tr.sightings:
                keep.target.add(s)
            if tr.soft is not None:
                keep.target.add_soft(tr.soft)
            keep.target.last_t, keep.target.last_box = last_t, last_box
            keep.target.submitted += tr.submitted
            keep.evidence = sorted(keep.evidence + info.evidence, key=lambda e: -e.score)[:4]
            keep.ocr_scores = sorted(keep.ocr_scores + info.ocr_scores)[-self.ocr_k:]
            del self.tracks[tid]
            self.alias[tid] = keep_id
            for x, y in list(self.alias.items()):
                if y == tid:
                    self.alias[x] = keep_id

    # ------------------------------------------------------------------ decisions
    def packets(self, n_sent, now=None, closing=False):
        """[(tid, packet, Evidence)] to send now (Evidence: frame, frame_id, captured_ms). `closing`: little time left / finishing ->
        unread tagged targets go out with the fallback number instead of waiting for OCR."""
        out = []
        with self.lock:
            for tid, info in sorted(self.tracks.items()):
                if self.scan_strategy and (
                    (self.scan_strategy.floor_mode == "new" and info.target.floor()[0] is None)
                    or info.target.direction()[0] is None
                ):
                    continue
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
                out.append((tid, pk, ev))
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
