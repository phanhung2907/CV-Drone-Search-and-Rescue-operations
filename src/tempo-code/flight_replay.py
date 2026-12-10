"""Replay a flight locally with video timestamps and detection overlays."""
import argparse
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace

from frame_source import SampleTelemetry
from fusion import Evidence, winner
from recorded_flight import Recording, video_frames
from settings import apply_detector_config, load_config
from vision import Vision, direction, drone_floor_at, floor_zones, locate_floor, visible_floors


def floor_label(floor):
    return "UNKNOWN" if floor is None else "G" if floor == 0 else str(floor)


def context(sample, config):
    yaw = sample.get("yaw", sample.get("attitude_head"))
    altitude = sample.get("alt_rel")
    corridor = None
    if isinstance(yaw, (int, float)) and math.isfinite(yaw):
        corridor = direction(yaw, config["north_offset"], config["yaw_sign"], 0)
    return drone_floor_at(altitude, config), corridor


def replay(cv, frames, timeline, engine, config, args):
    title = "Flight replay | Q / Esc to exit"
    cv.namedWindow(title, cv.WINDOW_NORMAL)
    cv.resizeWindow(title, 1100, 650)
    reads = defaultdict(lambda: deque(maxlen=8))
    attempts = {}
    last_view = None
    next_ocr = args.start
    for timestamp, image in frames:
        sample = {"alt_rel": args.altitude, "yaw": args.yaw}
        if timeline:
            offset = timestamp + args.telemetry_offset
            point = timeline.at(offset)
            sample = point if point and 0 <= offset - point["time_offset_s"] <= config["telemetry_max_age_s"] else {}
        drone_floor, corridor = context(sample, config)
        profile_name = args.profile or f"{drone_floor}_{corridor}"
        profile = config["profiles"].get(profile_name)
        zones = {}
        if (profile and profile["drone_floor"] == drone_floor
                and profile["direction"] == corridor
                and all(key not in profile or (
                    isinstance(sample.get(key), (int, float))
                    and profile[key][0] <= sample[key] <= profile[key][1]
                ) for key in ("alt_rel", "gimbal_pitch", "zoom_factor"))):
            zones = floor_zones(image, profile, drone_floor, config)
        view = (drone_floor, corridor, profile_name, bool(zones))
        if view != last_view:
            reads.clear()
            attempts.clear()
            last_view = view
        for track in list(attempts):
            if timestamp - attempts[track] > 12:
                del attempts[track]
                reads.pop(track, None)
        tracks = list(engine.tracks(image))
        rows = []
        for track, label, box, score in tracks:
            floor = locate_floor(box, zones)
            x1, y1, x2, y2 = box
            tag = engine.tag(image[y1:y2, x1:x2])
            rows.append((track, label, box, score, floor, tag))
        eligible = [row for row in rows if row[-1] is not None
                    and timestamp - attempts.get(row[0], -100) >= .5]
        if eligible and timestamp >= next_ocr:
            track, label, box, score, floor, tag = min(
                eligible, key=lambda row: attempts.get(row[0], -100))
            attempts[track] = timestamp
            next_ocr = timestamp + .5
            result = engine.read(tag)
            if result:
                number, confidence = result
                reads[track].append(Evidence(
                    (label, number, floor, corridor), box,
                    SimpleNamespace(frame_id=timestamp), score * confidence))
        display = image.copy()
        for track, label, box, score, floor, tag in rows:
            observations = reads.get(track, ())
            recent = [read for read in observations if timestamp - read.frame.frame_id <= 12]
            best = winner(recent)
            last = recent[-1] if recent else None
            current = best or last
            number = "--" if current is None else f"{current.key[1]:02d}"
            status = "vote" if best else "raw" if last else "A4" if tag is not None else "no A4"
            if best and best.key[2:] == (floor, corridor) and best.key[0] == label:
                status = "confirmed" if floor is not None and corridor else "vote"
            x1, y1, x2, y2 = box
            color = (0, 220, 0) if status == "confirmed" else (0, 180, 255)
            cv.rectangle(display, (x1, y1), (x2-1, y2-1), color, 2)
            text = f"{label} {score:.0%} | #{number} ({status}) | F:{floor_label(floor)} | {corridor or 'UNKNOWN'}"
            cv.putText(display, text, (x1, max(y1-8, 55)), cv.FONT_HERSHEY_SIMPLEX, .5, color, 2)
        visible = ",".join(map(floor_label, visible_floors(drone_floor, config))) or "--"
        cv.rectangle(display, (0, 0), (display.shape[1], 31), (0, 0, 0), -1)
        cv.putText(display, f"{timestamp:.1f}s | Drone F:{floor_label(drone_floor)} | visible {visible} | {corridor or 'UNKNOWN'}",
                   (10, 23), cv.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 2)
        cv.imshow(title, display)
        if cv.waitKey(1) & 255 in (27, ord("q")) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--config", default="venue.yaml")
    parser.add_argument("--telemetry", help="Synchronized JSON with time_offset_s, alt_rel and yaw/attitude_head")
    parser.add_argument("--telemetry-offset", type=float, default=0)
    parser.add_argument("--altitude", type=float, help="Fixed altitude for a known video segment")
    parser.add_argument("--yaw", type=float, help="Fixed yaw for a known video segment")
    parser.add_argument("--profile", help="Override the default profile key <drone_floor>_<direction>")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--ocr-model", type=Path)
    parser.add_argument("--class-map", type=Path)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--download-ocr", action="store_true")
    args = parser.parse_args()
    if args.telemetry and (args.altitude is not None or args.yaw is not None):
        parser.error("Choose synchronized telemetry or fixed altitude/yaw")
    if not args.video.exists() or not math.isfinite(args.start) or args.start < 0:
        parser.error("Provide an existing video and a non-negative start time")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("Duration must be positive")
    config = load_config(args.config)
    apply_detector_config(args, args.config, config)
    if not args.weights.is_file():
        parser.error(f"Detector weights not found: {args.weights}")
    if not args.ocr_model.is_dir() and not args.download_ocr:
        parser.error(f"OCR model directory not found: {args.ocr_model}. Use --download-ocr.")
    mapping = (json.loads(args.class_map.read_text(encoding="utf-8-sig"))
               if args.class_map.is_file() else {})
    import cv2

    end = args.start + args.duration if args.duration is not None else math.inf
    if args.video.is_dir():
        if args.telemetry or args.altitude is not None or args.yaw is not None:
            parser.error("Recording folders supply their own telemetry")
        recording = Recording(args.video)
        timeline = recording.telemetry
        frames = recording.frames(cv2, args.start, end)
    else:
        timeline = SampleTelemetry(args.telemetry) if args.telemetry else None
        frames = video_frames(cv2, args.video, 0, args.start, end, seek=True)
    try:
        engine = Vision(args.weights, args.ocr_model if args.ocr_model.is_dir() else None,
                        mapping, args.imgsz)
        replay(cv2, frames, timeline, engine, config, args)
    finally:
        frames.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
