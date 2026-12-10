"""PA2 live telemetry and time alignment."""
import bisect
import math
from dataclasses import dataclass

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


def hfov_for_zoom(zoom):
    """Horizontal FOV (deg) of the 16:9 live view at `zoom` x relative to the 24 mm-equivalent wide
    camera (M4E). The kit sample flight reports zoom ~0.57 on the wide lens -> treated as 1x."""
    z = zoom if (zoom and zoom > 0) else 1.0
    return math.degrees(2 * math.atan(18.0 / (24.0 * max(z, 1.0))))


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
