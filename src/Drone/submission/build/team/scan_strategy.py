"""Calibrated scan strategy, adapted from tempo-code's replay geometry."""
import math
from dataclasses import dataclass

import cv2
import numpy as np


SCANS = {1: (0,), 2: (0, 1), 3: (1, 2), 4: (2, 3)}
DIRECTIONS = ("NORTH", "EAST", "SOUTH", "WEST")


def scan_direction(yaw, offset=348.75, sign=1, deadband=0):
    angle = (sign * yaw - offset) % 360
    if deadband > 0 and abs((angle % 90) - 45) <= deadband:
        return None
    return DIRECTIONS[int((angle + 45) // 90) % 4]


def visible_floors(drone_floor, config):
    return config.get("visible_floors", {}).get(str(drone_floor), SCANS.get(drone_floor, ()))


def drone_floor_at(altitude, minimums):
    if not isinstance(altitude, (int, float)) or not math.isfinite(altitude):
        return None
    return max((int(level) for level, minimum in minimums.items()
                if altitude >= minimum), default=0)


def floor_zones(image, profile, drone_floor, config=None):
    """Accept the surveyed polygons only when the railing is aligned."""
    small = cv2.resize(image, (480, 270))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    rail = np.asarray(profile["railing"], dtype=float) * [479, 269]
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, [rail.astype(np.int32)], 255)
    lines = cv2.HoughLinesP(edges & mask, 1, np.pi / 180, 35,
                            minLineLength=65, maxLineGap=10)
    expected = float(profile["railing_angle_deg"])
    if lines is None or not any(
        abs((np.degrees(np.arctan2(y2-y1, x2-x1))-expected+90) % 180 - 90) <= 8
        for x1, y1, x2, y2 in lines.reshape(-1, 4)
    ):
        return {}
    height, width = image.shape[:2]
    zones = {}
    for floor in visible_floors(drone_floor, config or {}):
        zone = profile["zones"].get(str(floor))
        if zone is None:
            continue
        points = np.asarray(zone["polygon"], dtype=np.float32)
        polygon = (points * [width-1, height-1]).astype(np.float32)
        if "sample_polygon" in zone:
            sample = np.asarray(zone["sample_polygon"]) * [479, 269]
            mask = np.zeros_like(gray)
            cv2.fillPoly(mask, [sample.astype(np.int32)], 255)
            if not mask.any():
                continue
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], mask, [12, 4], [0, 180, 0, 256])
            hist = cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
            reference = np.asarray(zone["hs_histogram"], np.float32).reshape(12, 4)
            if cv2.compareHist(hist, reference, cv2.HISTCMP_BHATTACHARYYA) > zone["max_color_distance"]:
                continue
            if "texture_range" in zone:
                texture = cv2.Laplacian(gray, cv2.CV_32F)[mask > 0].var()
                if not zone["texture_range"][0] <= texture <= zone["texture_range"][1]:
                    continue
        zones[floor] = polygon
    return zones


def locate_floor(box, zones):
    x1, _, x2, y2 = box
    points = [(x1 + (x2-x1)*p, y2-1.) for p in (.3, .5, .7)]
    matches = [floor for floor, polygon in zones.items()
               if all(cv2.pointPolygonTest(polygon, point, False) > 0 for point in points)]
    return matches[0] if len(matches) == 1 else None


@dataclass
class ScanView:
    direction: str | None = None
    zones: dict | None = None
    floor_map: dict | None = None

    def floor(self, box):
        physical = locate_floor(box, self.zones or {})
        code = (self.floor_map or {}).get(str(physical))
        return code if type(code) is int and 1 <= code <= 5 else None


class ScanStrategy:
    def __init__(self, floor_mode, direction_mode, config):
        self.floor_mode = floor_mode
        self.direction_mode = direction_mode
        self.config = config

    def prepare(self, t, frame, sample, mission):
        cfg = self.config
        if sample is None:
            return ScanView()
        stamp, altitude, yaw, pitch, zoom = sample
        if yaw is None or not 0 <= t - stamp <= cfg.get("telemetry_max_age_s", 4):
            return ScanView()
        heading = scan_direction(yaw, cfg.get("north_offset", 348.75),
                                 cfg.get("yaw_sign", 1), cfg.get("yaw_deadband_deg", 0))
        if self.floor_mode == "old":
            return ScanView(heading)

        drone_floor = drone_floor_at(altitude, cfg.get("drone_floor_min_m",
                                                       {"1": 5, "2": 8.5, "3": 12.5, "4": 15}))
        profile = cfg.get("profiles", {}).get(mission.get("profile"))
        if (mission.get("state") != "ACTIVE" or heading is None or drone_floor is None
                or mission.get("drone_floor") != drone_floor or mission.get("direction") != heading
                or not profile or profile.get("drone_floor") != drone_floor
                or profile.get("direction") != heading):
            return ScanView()
        for key, value in (("alt_rel", altitude), ("gimbal_pitch", pitch), ("zoom_factor", zoom)):
            if key in profile:
                low, high = profile[key]
                if value is None or not low <= value <= high:
                    return ScanView()
        return ScanView(heading, floor_zones(frame, profile, drone_floor, cfg), cfg.get("api_floor_map"))
