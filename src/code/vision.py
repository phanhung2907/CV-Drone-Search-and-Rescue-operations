"""Calibrated floor geometry and number-tag vision."""
import re


SCANS = {2: (0, 1), 3: (1, 2), 4: (2, 3)}
DIRECTIONS = ("NORTH", "EAST", "SOUTH", "WEST")
TYPES = {"chair_orange", "chair_white", "chair_gray", "backpack", "fire_extinguisher"}


def direction(yaw, offset, sign, deadband=5):
    angle = (sign * yaw - offset) % 360
    if deadband > 0 and abs((angle % 90) - 45) <= deadband:
        return None
    return DIRECTIONS[int((angle + 45) // 90) % 4]


def visible_floors(drone_floor, config):
    return config.get("visible_floors", {}).get(str(drone_floor), SCANS.get(drone_floor, ()))


def drone_floor_at(altitude, config):
    import math

    if not isinstance(altitude, (int, float)) or not math.isfinite(altitude):
        return None
    return max((int(level) for level, minimum in config["drone_floor_min_m"].items()
                if altitude >= minimum), default=0)


def number_from_text(text):
    if not re.fullmatch(r"[0-9]{1,2}", text):
        return None
    number = int(text)
    return number if 1 <= number <= 99 else None


class Vision:
    def __init__(self, weights, ocr_dir, mapping, imgsz):
        import cv2
        import torch
        from paddleocr import TextRecognition
        from ultralytics import YOLO

        cv2.setNumThreads(1)
        torch.set_num_threads(4)
        self.cv = cv2
        self.model = YOLO(str(weights), task="detect")
        self.ocr = TextRecognition(model_name="en_PP-OCRv5_mobile_rec",
                                   model_dir=str(ocr_dir) if ocr_dir is not None else None, device="cpu")
        self.mapping = mapping
        self.imgsz = imgsz

    def tracks(self, image, *, all_classes=False):
        height, width = image.shape[:2]
        result = self.model.track(image, device="cpu", imgsz=self.imgsz,
                                  persist=True, tracker="bytetrack.yaml",
                                  conf=.25, max_det=30, verbose=False)[0]
        for box in result.boxes:
            if box.id is None:
                continue
            cls = int(box.cls.item())
            name = self.mapping.get(str(cls), result.names[cls])
            if not all_classes and name not in TYPES:
                continue
            x1, y1, x2, y2 = map(round, box.xyxy[0].tolist())
            bounds = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
            if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
                yield int(box.id.item()), name, bounds, float(box.conf.item())

    def tag(self, crop):
        import numpy as np

        cv = self.cv
        hsv = cv.cvtColor(crop, cv.COLOR_BGR2HSV)
        mask = cv.inRange(hsv, (0, 0, 145), (179, 75, 255))
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv.contourArea, reverse=True)[:5]:
            if not .008 <= cv.contourArea(contour) / mask.size <= .65:
                continue
            quad = cv.approxPolyDP(contour, .025 * cv.arcLength(contour, True), True)
            if len(quad) != 4 or not cv.isContourConvex(quad):
                continue
            points = quad[:, 0, :].astype(np.float32)
            points = points[np.argsort(points[:, 1])]
            top, bottom = points[:2], points[2:]
            tl, tr = top[np.argsort(top[:, 0])]
            bl, br = bottom[np.argsort(bottom[:, 0])]
            src = np.array([tl, tr, br, bl], np.float32)
            width = round(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl)))
            height = round(max(np.linalg.norm(bl-tl), np.linalg.norm(br-tr)))
            if min(width, height) < 20 or max(width, height) > 2.2 * min(width, height):
                continue
            dst = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], np.float32)
            tag = cv.warpPerspective(crop, cv.getPerspectiveTransform(src, dst), (width, height))
            gray = cv.cvtColor(tag, cv.COLOR_BGR2GRAY)
            if cv.Laplacian(gray, cv.CV_64F).var() >= 35:
                return tag
        return None

    def read(self, tag):
        for result in self.ocr.predict(tag, batch_size=1):
            number = number_from_text(result["rec_text"].strip())
            confidence = float(result["rec_score"])
            if number is not None and .85 <= confidence <= 1:
                return number, confidence
        return None


def floor_zones(image, profile, drone_floor, config=None):
    """Accept the surveyed polygons only when the railing is aligned."""
    import cv2
    import numpy as np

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
        for x1, y1, x2, y2 in lines[:, 0]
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
    import cv2

    x1, _, x2, y2 = box
    points = [(x1 + (x2-x1)*p, y2-1.) for p in (.3, .5, .7)]
    matches = [floor for floor, polygon in zones.items()
               if all(cv2.pointPolygonTest(polygon, point, False) > 0 for point in points)]
    return matches[0] if len(matches) == 1 else None
