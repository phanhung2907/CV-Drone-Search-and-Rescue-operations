"""Reader for the organisers' flight recordings (DJI Cloud API capture):

  <run>/manifest.json      payload index, video parts with clock t0
  <run>/telemetry.jsonl    raw MQTT messages; aircraft OSD carries pose, gimbal, zoom and laser target
  <run>/laser.jsonl        laser rangefinder samples (subset of OSD)
  <run>/video/pN/seg_*.ts  HLS-style segments, segments.csv = name,start_s,end_s relative to clock t0

All timestamps `t` are laptop epoch seconds; video and telemetry share that clock (manifest notes).
"""
import bisect
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class OsdSample:
    t: float
    lat: float
    lon: float
    height: float          # m above take-off
    head: float            # aircraft heading, deg
    g_pitch: float         # gimbal pitch, -90 = nadir
    g_yaw: float           # gimbal yaw, deg clockwise from north
    g_roll: float
    zoom: float
    laser_dist: float | None
    laser_lat: float | None
    laser_lon: float | None
    laser_alt: float | None   # target height in the same frame as `height` (m above take-off)
    speed: float
    rtk_fixed: int | None


def parse_osd(t, msg, payload="88-0-0"):
    """OsdSample from one DJI Cloud API aircraft OSD message (`msg` = the MQTT JSON body), or None
    if it carries no position. Shared by the recording reader and the live MQTT client."""
    d = msg.get("data", {})
    # indoors (atrium) there may be no GNSS fix: keep the sample as long as it carries attitude/height
    if "latitude" not in d and "height" not in d and "attitude_head" not in d:
        return None
    p = d.get(payload, {})
    ok = p.get("measure_target_error_state", 1) == 0 and p.get("measure_target_distance", 0) > 0
    # DJI Cloud API: `elevation` = height above the take-off point, `height` = absolute (ellipsoid)
    # height; the laser target altitude is in the absolute frame (BTC indoor sample 05/11).
    rel = d.get("elevation", d.get("height", 0.0))
    base = d.get("height", rel) - rel if "elevation" in d else 0.0
    lalt = p.get("measure_target_altitude")
    return OsdSample(
        t=t, lat=d.get("latitude", 0.0), lon=d.get("longitude", 0.0), height=rel,
        head=d.get("attitude_head", 0.0), g_pitch=p.get("gimbal_pitch", -90.0),
        g_yaw=p.get("gimbal_yaw", d.get("attitude_head", 0.0)), g_roll=p.get("gimbal_roll", 0.0),
        zoom=p.get("zoom_factor", 1.0),
        laser_dist=p.get("measure_target_distance") if ok else None,
        laser_lat=p.get("measure_target_latitude") if ok else None,
        laser_lon=p.get("measure_target_longitude") if ok else None,
        laser_alt=(lalt - base) if (ok and lalt is not None) else None,
        speed=d.get("horizontal_speed", 0.0),
        rtk_fixed=d.get("position_state", {}).get("is_fixed"))


class TelemetryBuffer:
    """Time-ordered OSD samples with interpolation and hover detection."""

    def __init__(self, samples=()):
        self.osd = sorted(samples, key=lambda s: s.t)
        self._ts = [s.t for s in self.osd]

    def add(self, s):
        if s is None:
            return
        if self.osd and s.t < self._ts[-1]:
            i = bisect.bisect(self._ts, s.t)
            self.osd.insert(i, s)
            self._ts.insert(i, s.t)
        else:
            self.osd.append(s)
            self._ts.append(s.t)

    @property
    def osd_rate_hz(self):
        return (len(self.osd) - 1) / (self.osd[-1].t - self.osd[0].t) if len(self.osd) > 1 else 0.0

    def pose_at(self, t, max_gap=3.0):
        """Linearly interpolated OSD state at time t, or None if t is outside the log or the
        surrounding samples are more than `max_gap` s apart (pose would be a guess)."""
        i = bisect.bisect_left(self._ts, t)
        if i == len(self.osd) and self.osd and t - self._ts[-1] <= max_gap:
            # newest frame after the newest OSD sample (live; indoor OSD is only 0.5 Hz): hold it
            s = self.osd[-1]
            return OsdSample(**{**s.__dict__, "t": t})
        if i == 0 or i == len(self.osd):
            return None
        a, b = self.osd[i - 1], self.osd[i]
        if b.t - a.t > max_gap:
            return None
        w = (t - a.t) / (b.t - a.t) if b.t > a.t else 0.0
        near = a if w < 0.5 else b
        return OsdSample(
            t=t, lat=_lerp(a.lat, b.lat, w), lon=_lerp(a.lon, b.lon, w), height=_lerp(a.height, b.height, w),
            head=_lerp_deg(a.head, b.head, w), g_pitch=_lerp(a.g_pitch, b.g_pitch, w),
            g_yaw=_lerp_deg(a.g_yaw, b.g_yaw, w), g_roll=_lerp(a.g_roll, b.g_roll, w), zoom=near.zoom,
            laser_dist=near.laser_dist, laser_lat=near.laser_lat, laser_lon=near.laser_lon,
            laser_alt=near.laser_alt, speed=_lerp(a.speed, b.speed, w), rtk_fixed=near.rtk_fixed)

    def ground_level(self, min_n=3):
        """Field ground altitude relative to take-off, from the laser: the median hit altitude of
        downward-looking samples (most hits land on open ground; crowns and people are outliers)."""
        z = [s.laser_alt for s in self.osd if s.laser_alt is not None and s.g_pitch < -45]
        return float(np.median(z)) if len(z) >= min_n else None

    def static_pose(self, t, window=1.5, max_speed=0.4, max_spread_m=0.8, max_pitch_spread=1.5):
        """Pose of a hovering aircraft for a frame that the IMAGE says is still, using the slow OSD
        samples within +-window of t. Insensitive to a wrong video lag (the window absorbs it) and
        to sparse telemetry (one slow sample is enough). None if those samples disagree."""
        from .geo import distance_m
        i, j = bisect.bisect_left(self._ts, t - window), bisect.bisect_right(self._ts, t + window)
        win = [s for s in self.osd[i:j] if s.speed <= max_speed]
        if not win:
            return None
        if max(s.g_pitch for s in win) - min(s.g_pitch for s in win) > max_pitch_spread:
            near = min(win, key=lambda s: abs(s.t - t))           # gimbal moved: keep the nearest attitude
            win = [s for s in win if abs(s.g_pitch - near.g_pitch) <= max_pitch_spread]
        lat, lon = float(np.mean([s.lat for s in win])), float(np.mean([s.lon for s in win]))
        if max(distance_m(lat, lon, s.lat, s.lon) for s in win) > max_spread_m:
            return None
        ref = min(win, key=lambda s: abs(s.t - t))
        lasers = [s for s in win if s.laser_lat is not None]
        lz = min(lasers, key=lambda s: abs(s.t - t)) if lasers else None
        return OsdSample(
            t=t, lat=lat, lon=lon, height=float(np.mean([s.height for s in win])), head=ref.head,
            g_pitch=float(np.mean([s.g_pitch for s in win])), g_yaw=ref.g_yaw, g_roll=ref.g_roll, zoom=ref.zoom,
            laser_dist=lz.laser_dist if lz else None, laser_lat=lz.laser_lat if lz else None,
            laser_lon=lz.laser_lon if lz else None, laser_alt=lz.laser_alt if lz else None,
            speed=0.0, rtk_fixed=ref.rtk_fixed)

    def hovering(self, t, delta=0.7, max_speed=0.4, max_drift_m=0.6, max_gap=3.0):
        """True if the aircraft held position over [t - delta, t + delta]: every sample in that window
        plus the two bracketing it is slow, they agree on position and the gimbal did not move.
        `delta` covers the uncertainty of the video lag, so a frame stamped t really shows the hover.
        Works for the ~0.5 Hz OSD of normal mode (brackets only) and for 10 Hz DRC telemetry."""
        from .geo import distance_m
        i = bisect.bisect_left(self._ts, t - delta)
        j = bisect.bisect_right(self._ts, t + delta)
        if i == 0 or j >= len(self.osd):
            return False
        win = self.osd[i - 1:j + 1]
        if any(b.t - a.t > max_gap for a, b in zip(win, win[1:])):
            return False
        if any(s.speed > max_speed for s in win):
            return False
        if max(abs(s.g_pitch - win[0].g_pitch) for s in win) > 1.5:
            return False
        return max(distance_m(win[0].lat, win[0].lon, s.lat, s.lon) for s in win) <= max_drift_m


def _lerp(a, b, w):
    return a + (b - a) * w


def _lerp_deg(a, b, w):
    d = (b - a + 180) % 360 - 180
    return (a + d * w + 180) % 360 - 180


class FlightLog:
    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.aircraft = self.manifest["aircraft_sn"]
        self.payload = self.manifest.get("payload_index", "88-0-0")
        tb = TelemetryBuffer()
        with open(self.dir / "telemetry.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["topic"].endswith(f"{self.aircraft}/osd"):
                    tb.add(parse_osd(r["t"], r["msg"], self.payload))
        self.telemetry = tb
        self.osd = tb.osd

    @property
    def osd_rate_hz(self):
        return self.telemetry.osd_rate_hz

    def pose_at(self, t, max_gap=3.0):
        return self.telemetry.pose_at(t, max_gap)

    def video_segments(self):
        """[(path, t_start_epoch, t_end_epoch)] for every recorded segment."""
        segs = []
        for part in self.manifest.get("video_parts", []):
            t0 = part.get("clock", {}).get("t0", part.get("spawned_at"))
            d = self.dir / part["dir"]
            with open(d / "segments.csv", encoding="utf-8") as f:
                for row in csv.reader(f):
                    if len(row) >= 3:
                        segs.append((d / row[0], t0 + float(row[1]), t0 + float(row[2])))
        return segs

    def frames(self, every_s=0.5, time_offset=0.0):
        """Yield (t, frame_bgr) sampled every `every_s` seconds. `time_offset` is added to video
        time to correct a measured video/telemetry lag."""
        next_t = -math.inf
        for part in self.manifest.get("video_parts", []):
            fcsv = self.dir / part["dir"] / "frames.csv"     # written by live_mission --record
            if not fcsv.exists():
                continue
            times = [float(r[1]) for r in csv.reader(open(fcsv, encoding="utf-8")) if len(r) >= 2]
            cap = cv2.VideoCapture(str(self.dir / part["dir"] / "seg_00000.mp4"))
            for t in times:
                ok, frame = cap.read()
                if not ok:
                    break
                if t + time_offset >= next_t:
                    next_t = t + time_offset + every_s
                    yield t + time_offset, frame
            cap.release()
            return
        for path, ts, te in self.video_segments():
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            k = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = ts + k / fps + time_offset
                k += 1
                if t >= next_t:
                    next_t = t + every_s
                    yield t, frame
            cap.release()


# ---------------------------------------------------------------------------- organisers' kit
def hfov_for_zoom(zoom):
    """Horizontal FOV (deg) of the 16:9 live view at `zoom` x relative to the 24 mm-equivalent wide
    camera (M4E). The kit sample flight reports zoom ~0.57 on the wide lens -> treated as 1x."""
    z = zoom if (zoom and zoom > 0) else 1.0
    return math.degrees(2 * math.atan(18.0 / (24.0 * max(z, 1.0))))


_ALIASES = {
    "height": ("alt_rel", "elevation", "relative_height", "height_rel"),
    "head": ("attitude_head", "heading", "yaw"),
    "g_pitch": ("gimbal_pitch",),
    "g_yaw": ("gimbal_yaw",),
    "zoom": ("zoom_factor", "zoom"),
    "laser_dist": ("measure_target_distance", "laser_distance"),
}


def _find(d, keys, depth=0):
    """First numeric value for any of `keys` anywhere in a nested dict/list (status schemas vary)."""
    if depth > 6:
        return None
    if isinstance(d, dict):
        for k in keys:
            v = d.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                return float(v)
        for v in d.values():
            r = _find(v, keys, depth + 1)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d[-3:]:                       # newest entries of a telemetry list
            r = _find(v, keys, depth + 1)
            if r is not None:
                return r
    return None


def osd_from_mapping(t, d):
    """OsdSample from the kit's offline telemetry dictionaries."""
    v = {k: _find(d, keys) for k, keys in _ALIASES.items()}
    if v["head"] is None or v["g_pitch"] is None:
        return None
    ok = (_find(d, ("measure_target_error_state",)) or 0) == 0
    return OsdSample(
        t=t, lat=_find(d, ("latitude",)) or 0.0, lon=_find(d, ("longitude",)) or 0.0,
        height=v["height"] if v["height"] is not None else 0.0, head=v["head"], g_pitch=v["g_pitch"],
        g_yaw=v["g_yaw"] if v["g_yaw"] is not None else v["head"], g_roll=0.0,
        zoom=v["zoom"] if v["zoom"] is not None else 1.0,
        laser_dist=v["laser_dist"] if (ok and v["laser_dist"]) else None,
        laser_lat=None, laser_lon=None, laser_alt=None, speed=0.0, rtk_fixed=None)


def pa2_telemetry(status):
    """Decode one PA2 /status sample for the geometry and calibrated scan paths."""
    data = status.get("telemetry")
    if not isinstance(data, dict):
        return None, None

    def number(key):
        value = data.get(key)
        if type(value) in (int, float) and math.isfinite(value):
            return value
        return None

    stamp = number("t_server")
    if stamp is None or stamp <= 0:
        return None, None

    t = stamp / 1000
    height, yaw, pitch, zoom = (number(k) for k in ("alt_rel", "yaw", "gimbal_pitch", "zoom_factor"))
    scan = (t, height, yaw, pitch, zoom)
    if height is None or yaw is None or pitch is None:
        return None, scan

    relative_yaw = number("gimbal_yaw") or 0.0
    speed_x, speed_y = number("speed_x") or 0.0, number("speed_y") or 0.0
    laser = number("measure_target_distance") or number("laser_distance")
    rtk = data.get("rtk_fixed")
    pose = OsdSample(
        t=t, lat=number("lat") or 0.0, lon=number("lon") or 0.0,
        height=height, head=yaw, g_pitch=pitch, g_yaw=(yaw + relative_yaw) % 360,
        g_roll=number("gimbal_roll") or 0.0, zoom=zoom or 1.0,
        laser_dist=laser if laser and laser > 0 and not number("measure_target_error_state") else None,
        laser_lat=None, laser_lon=None, laser_alt=None, speed=math.hypot(speed_x, speed_y),
        rtk_fixed=rtk if isinstance(rtk, bool) else None,
    )
    return pose, scan


class SampleTelemetry:
    """Offline: sample_telemetry.json (time_offset_s from the first decoded video frame)."""

    def __init__(self, path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.points = sorted(raw, key=lambda p: p["time_offset_s"])

    def buffer(self, t0):
        """TelemetryBuffer on the clock where the first video frame is at t0."""
        tb = TelemetryBuffer()
        for p in self.points:
            s = osd_from_mapping(t0 + p["time_offset_s"], p)
            if s is not None:
                tb.add(s)
        return tb
