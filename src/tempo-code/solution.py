"""Indoor M4E competition entry point."""
import argparse
import asyncio
import json
import math
import sys
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from frame_source import FrameSource, SampleTelemetry
from fusion import Evidence, Ledger, winner
from indoor_client import ApiError, IndoorClient, make_packet, save_outbox
from settings import apply_detector_config, load_config
from vision import DIRECTIONS, Vision, direction, drone_floor_at, floor_zones, locate_floor, visible_floors


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def locked_view(mission, config, sample, now_ms, offline_age=None):
    if mission.get("state") != "ACTIVE":
        return None
    floor, corridor = mission.get("drone_floor"), mission.get("direction")
    profile = config["profiles"].get(mission.get("profile"))
    if (not visible_floors(floor, config) or corridor not in DIRECTIONS or not profile
            or profile["drone_floor"] != floor or profile["direction"] != corridor):
        return None
    if sample is None:
        return (floor, corridor, profile) if config.get("manual_lock_only") else None
    if not isinstance(sample, dict):
        return None
    stamp = sample.get("t_server")
    age = offline_age if offline_age is not None else (
        (now_ms - stamp) / 1000 if isinstance(stamp, (int, float)) else math.inf
    )
    yaw = sample.get("yaw", sample.get("attitude_head"))
    if not 0 <= age <= config.get("telemetry_max_age_s", 4):
        return None
    if not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
        return None
    offset = config.get("north_offset")
    if not isinstance(offset, (int, float)) or not math.isfinite(offset):
        return None
    if direction(yaw, offset, config["yaw_sign"], config.get("yaw_deadband_deg", 5)) != corridor:
        return None
    if "drone_floor_min_m" in config and drone_floor_at(sample.get("alt_rel"), config) != floor:
        return None
    for key in ("alt_rel", "gimbal_pitch", "zoom_factor"):
        if key in profile:
            value = sample.get(key)
            lower, upper = profile[key]
            if not isinstance(value, (int, float)) or not lower <= value <= upper:
                return None
    return floor, corridor, profile


def next_frame(source):
    try:
        return source.next(timeout=.15)
    except StopIteration:
        return False


def candidates(engine, image, view, config):
    floor, corridor, profile = view
    zones = floor_zones(image, profile, floor, config)
    if not zones:
        return []
    found = []
    for track, label, box, score in engine.tracks(image):
        level = locate_floor(box, zones)
        if level is None:
            continue
        x1, y1, x2, y2 = box
        tag = engine.tag(image[y1:y2, x1:x2])
        if tag is not None:
            found.append((track, label, box, score, level, corridor, tag))
    return found


def packet_for(args, evidence):
    label, number, floor, corridor = evidence.key
    frame = evidence.frame
    return make_packet(
        jpeg=frame.jpeg, session_id=args.session, submission_id=uuid.uuid4().hex,
        target_id=f"number-{number:02d}", frame_id=frame.frame_id,
        captured_at_ms=frame.captured_at_ms, object_type=label, number=number,
        floor=args.api_floor_map[str(floor)], direction=corridor, bbox=list(evidence.box),
    )


async def dispatch(args, client, ledger, pending, deadline):
    while time.monotonic() < deadline:
        if not pending:
            await asyncio.sleep(.05)
            continue
        number, evidence = next(iter(pending.items()))
        if client is None:
            print("OFFLINE", evidence.key, evidence.box, flush=True)
            pending.pop(number)
            continue
        try:
            if len(evidence.frame.jpeg) > 6_000_000:
                raise ValueError("JPEG exceeds BTC limit")
            packet = await asyncio.to_thread(packet_for, args, evidence)
            width, height = packet["image_width"], packet["image_height"]
            if max(width, height) > 8192 or width * height > 20_000_000:
                raise ValueError("Image dimensions exceed BTC limit")
        except ValueError as error:
            print(f"Evidence rejected: {error}", flush=True)
            pending.pop(number, None)
            continue
        submission = packet["submission_id"]
        if time.monotonic() >= deadline:
            return
        decision = ledger.reserve(args.session, number, time.time(), submission)
        if decision == "wait":
            await asyncio.sleep(.25)
            continue
        if decision == "duplicate":
            pending.pop(number)
            continue
        path = args.state_dir / "outbox" / f"{submission}.json"
        await asyncio.to_thread(save_outbox, path, packet)
        left = deadline - time.monotonic()
        if left <= 0:
            pending.pop(number, None)
            ledger.mark(submission, "expired")
            return
        try:
            receipt = await asyncio.wait_for(client.submit(packet), left)
        except ApiError as error:
            ledger.mark(submission, f"http_{error.status}")
            print(f"Submission {submission}: HTTP {error.status}", flush=True)
            if error.status == 429:
                try:
                    delay = float(error.retry_after)
                    if not math.isfinite(delay):
                        delay = 15
                except (ValueError, TypeError):
                    delay = 15
                await asyncio.sleep(min(max(delay, 15), max(0, deadline-time.monotonic())))
            elif error.status in (401, 403):
                raise
        except (TimeoutError, OSError):
            ledger.mark(submission, "unknown")
            print(f"Submission {submission}: ACK unknown; packet retained", flush=True)
        else:
            ledger.mark(submission, "acked")
            print(json.dumps(receipt), flush=True)
        finally:
            pending.pop(number, None)


async def run(args, engine, config, client=None):
    sample_file = SampleTelemetry(args.telemetry) if args.telemetry else None
    state = await client.status(args.session) if client else None
    if state and state["state"] != "RUNNING":
        raise ValueError("BTC session is not RUNNING")
    deadline = time.monotonic() + (min(300, state["time_left_s"]) if state else 300)
    ledger = None
    if client:
        args.state_dir.mkdir(parents=True, exist_ok=True)
        ledger = Ledger(args.state_dir / "ledger.sqlite")
    pending = {}
    sender = asyncio.create_task(dispatch(args, client, ledger, pending, deadline))
    reads = defaultdict(lambda: deque(maxlen=8))
    last_read = {}
    last_frame = next_ocr = 0
    anchor = previous_view = None
    done_numbers = set()
    next_status = time.monotonic() + 1
    try:
        with FrameSource(args.source) as source:
            while time.monotonic() < deadline and not sender.done():
                frame = await asyncio.to_thread(next_frame, source)
                now = time.monotonic()
                if frame is False:
                    break
                if frame is None:
                    continue
                if anchor is None:
                    anchor = frame.captured_monotonic
                if now - last_frame < .25 or now-frame.captured_monotonic > 2:
                    continue
                last_frame = now
                if client and now >= next_status:
                    try:
                        state = await asyncio.wait_for(client.status(args.session), 1)
                    except (ApiError, TimeoutError, OSError):
                        state = {"telemetry": None}
                    if state.get("state") not in (None, "RUNNING"):
                        pending.clear()
                        break
                    next_status = now + 1
                sample = state.get("telemetry") if state else None
                age = None
                if sample_file:
                    offset = frame.captured_monotonic - anchor
                    sample = sample_file.at(offset)
                    age = offset - sample["time_offset_s"] if sample else math.inf
                mission = (read_json(args.mission) if args.mission
                           else load_config(args.calibration)["mission"])
                view = locked_view(mission, config, sample, frame.captured_at_ms, age)
                signature = (mission.get("profile"), view is not None)
                if signature != previous_view:
                    reads.clear()
                    last_read.clear()
                    previous_view = signature
                if view is None:
                    continue
                found = await asyncio.to_thread(candidates, engine, frame.image, view, config)
                now = time.monotonic()
                eligible = [item for item in found if now-last_read.get(item[0], 0) >= .5]
                if now < next_ocr or not eligible:
                    continue
                track, label, box, score, floor, corridor, tag = min(
                    eligible, key=lambda item: last_read.get(item[0], 0)
                )
                last_read[track] = now
                next_ocr = now + .5
                recognized = await asyncio.to_thread(engine.read, tag)
                if recognized is None:
                    continue
                number, confidence = recognized
                observations = reads[track]
                while observations and now - observations[0].frame.captured_monotonic > 12:
                    observations.popleft()
                observations.append(Evidence((label, number, floor, corridor), box, frame, confidence*score))
                best = winner(observations)
                if best and best.key[1] not in done_numbers:
                    done_numbers.add(best.key[1])
                    pending[best.key[1]] = best
                for stale in [key for key, ts in last_read.items() if now-ts > 15]:
                    last_read.pop(stale)
                    reads.pop(stale, None)
        while pending and not sender.done() and time.monotonic() < deadline:
            await asyncio.sleep(.05)
    finally:
        sender.cancel()
        try:
            await sender
        except asyncio.CancelledError:
            pass
        finally:
            if ledger:
                ledger.db.close()


async def main(args):
    if args.check_btc:
        if not args.session:
            raise ValueError("--session is required for --check-btc")
        async with IndoorClient(args.server) as client:
            state = await client.status(args.session)
            print(f"BTC state={state.get('state')}, time_left_s={state.get('time_left_s')}, "
                  f"telemetry_present={bool(state.get('telemetry'))}", flush=True)
        with FrameSource(args.source) as source:
            for _ in range(20):
                frame = await asyncio.to_thread(next_frame, source)
                if frame is False:
                    break
                if frame is not None:
                    height, width = frame.image.shape[:2]
                    print(f"Decoded input: {width}x{height}, JPEG {len(frame.jpeg)} bytes")
                    return
        raise ValueError("No frame received from source")
    config = load_config(args.calibration)
    apply_detector_config(args, args.calibration, config)
    args.api_floor_map = config.get("api_floor_map", {})
    if not (args.offline or args.smoke):
        visible = {str(floor) for floors in config["visible_floors"].values() for floor in floors}
        if any(type(args.api_floor_map.get(floor)) is not int
               or not 1 <= args.api_floor_map[floor] <= 5 for floor in visible):
            raise ValueError("Set api_floor_map to the floor IDs confirmed by BTC before live submission")
    if not args.smoke and not config.get("profiles"):
        raise ValueError("Calibrate at least one view in venue.yaml before running")
    if not args.weights.is_file() or not args.ocr_model.is_dir():
        raise ValueError("Install local detector and OCR weights under models/")
    if not (args.offline or args.smoke) and not args.session:
        raise ValueError("--session is required for live scoring")
    mapping = read_json(args.class_map) if args.class_map.is_file() else {}
    engine = Vision(args.weights, args.ocr_model, mapping, args.imgsz)
    if args.smoke:
        import numpy as np
        image = np.full((640, 640, 3), 255, dtype=np.uint8)
        list(engine.tracks(image))
        engine.read(image[:80, :160])
        print("Detector and OCR warmup OK")
    elif args.offline:
        await run(args, engine, config)
    else:
        async with IndoorClient(args.server) as client:
            await run(args, engine, config, client)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:20201")
    parser.add_argument("--session")
    parser.add_argument("--source", default="rtsp://127.0.0.1:8554/m4e")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--ocr-model", type=Path)
    parser.add_argument("--class-map", type=Path)
    parser.add_argument("--calibration", default="venue.yaml")
    parser.add_argument("--mission", help="Optional live mission JSON, replace atomically")
    parser.add_argument("--telemetry", help="Offline sample telemetry timeline")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--check-btc", action="store_true", help="Check status and video input without submitting")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--state-dir", type=Path, default=Path("../drone-runtime"))
    args = parser.parse_args()
    if args.telemetry and not args.offline:
        parser.error("--telemetry is only for offline replay")
    return args


if __name__ == "__main__":
    try:
        asyncio.run(main(parse_args()))
    except (ValueError, OSError, ApiError) as exc:
        print(f"Cannot run: {exc}", file=sys.stderr)
        sys.exit(1)
