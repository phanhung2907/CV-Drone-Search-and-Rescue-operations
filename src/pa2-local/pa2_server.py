"""Local PA2 API simulator for testing the Indoor M4E submission client."""
import argparse
import base64
import binascii
from bisect import bisect_right
import hashlib
import hmac
import io
import json
import math
import os
from pathlib import Path
import time
import uuid

from aiohttp import web
from PIL import Image

TYPES = {"chair_orange", "chair_blue", "chair_gray", "chair_white", "backpack", "fire_extinguisher"}
DIRECTIONS = {"NORTH", "EAST", "SOUTH", "WEST"}
MAX_JPEG = 6_000_000
MAX_BASE64 = 8_000_000


def decode_packet(packet):
    if not isinstance(packet, dict):
        raise ValueError("Expected a JSON object")
    for key in ("session_id", "submission_id", "target_id", "frame_id"):
        if not isinstance(packet.get(key), str) or not packet[key].strip():
            raise ValueError(f"Missing or invalid {key}")
    for key, low, high in (("number", 1, 99), ("floor", 1, 5),
                           ("image_width", 1, 8192), ("image_height", 1, 8192)):
        value = packet.get(key)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Invalid {key}")
    if type(packet.get("captured_at_ms")) is not int or packet["captured_at_ms"] <= 0:
        raise ValueError("Invalid captured_at_ms")
    for key, choices in (("object_type", TYPES), ("direction", DIRECTIONS)):
        if not isinstance(packet.get(key), str) or packet[key] not in choices:
            raise ValueError(f"Invalid {key}")
    w, h = packet["image_width"], packet["image_height"]
    box = packet.get("bbox")
    if (not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box)
            or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)):
        raise ValueError("Invalid bbox in original JPEG coordinates")
    encoded = packet.get("image_b64")
    if not isinstance(encoded, str) or len(encoded) > MAX_BASE64 or w * h > 20_000_000:
        raise ValueError("Missing or oversized JPEG")
    try:
        jpeg = base64.b64decode(encoded, validate=True)
        if len(jpeg) > MAX_JPEG:
            raise ValueError("Oversized JPEG")
        with Image.open(io.BytesIO(jpeg)) as image:
            if image.format != "JPEG" or image.size != (w, h):
                raise ValueError("JPEG does not match declared dimensions")
            image.load()
    except (binascii.Error, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid JPEG data") from exc
    return jpeg


def make_app(session, token, duration, output, timeline=(), quota=30, retry_s=15):
    start = None
    epoch = None
    finished = False
    accepted = {}
    used = 0
    lock_until = None
    errors = {}
    offsets = [row["time_offset_s"] for row in timeline]
    output.mkdir(parents=True, exist_ok=True)

    def error(status, message, headers=None):
        errors[status] = errors.get(status, 0) + 1
        return web.json_response({"error": message}, status=status, headers=headers)

    def authorize(request):
        if not hmac.compare_digest(request.headers.get("Authorization", "").encode(),
                                   f"Bearer {token}".encode()):
            return error(401, "Invalid bearer token")
        sid = request.match_info.get("session_id")
        if sid is not None and sid != session:
            return error(404, "Unknown session")
        return None

    def time_left():
        return 0.0 if start is None or finished else max(0.0, duration - (time.monotonic() - start))

    def current_telemetry():
        elapsed = time.monotonic() - start
        if not timeline:
            stamp = int(time.time() * 1000)
            return {"type": "telemetry", "source": "drc_10hz", "t_device": stamp, "t_server": stamp,
                    "alt_rel": 8.45, "yaw": 88.5, "gimbal_pitch": -15.2, "zoom_factor": 1.0}
        i = bisect_right(offsets, elapsed) - 1
        if i < 0:
            return None
        row = timeline[i]
        stamp = int((epoch + offsets[i]) * 1000)
        return {"type": "telemetry", "source": "osd_0.5hz", "t_device": stamp, "t_server": stamp,
                "alt_rel": row.get("alt_rel"), "yaw": row.get("yaw", row.get("attitude_head")),
                "lat": row.get("lat", row.get("latitude")), "lon": row.get("lon", row.get("longitude")),
                "gimbal_pitch": row.get("gimbal_pitch"), "zoom_factor": row.get("zoom_factor"),
                "laser_distance": row.get("laser_distance")}

    async def status(request):
        nonlocal start, epoch
        denied = authorize(request)
        if denied is not None:
            return denied
        if start is None:
            start, epoch = time.monotonic(), time.time()
        left = time_left()
        return web.json_response({"session_id": session, "state": "RUNNING" if left else "FINISHED",
                                  "time_left_s": left, "submissions_count": len(accepted),
                                  "telemetry": current_telemetry()})

    async def submit(request):
        nonlocal used, lock_until
        denied = authorize(request)
        if denied is not None:
            return denied
        try:
            packet = await request.json()
            jpeg = decode_packet(packet)
        except (ValueError, TypeError) as exc:
            return error(400, str(exc))
        if packet["session_id"] != session:
            return error(404, "Unknown session")
        sid = packet["submission_id"]
        digest = hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).digest()
        previous = accepted.get(sid)
        if previous:
            old_digest, ack = previous
            if digest != old_digest:
                return error(409, "submission_id already used with a different payload")
            return web.json_response(ack)
        if not time_left():
            return error(410, "Session is closed or has not started")
        now = time.monotonic()
        if lock_until is not None and now >= lock_until:
            used, lock_until = 0, None
        if used >= quota and lock_until is None:
            lock_until = now + retry_s
        if lock_until is not None:
            return error(429, "Submission rate limit", {"Retry-After": str(max(1, math.ceil(lock_until - now)))})
        ack = {"submission_id": sid, "status": "pending_review", "received_at_ms": int(time.time() * 1000)}
        filename = f"{len(accepted) + 1:04d}.jpg"
        (output / filename).write_bytes(jpeg)
        with (output / "received.jsonl").open("a", encoding="utf-8") as log:
            record = {key: val for key, val in packet.items() if key not in ("image_b64", "image_crop_b64")}
            log.write(json.dumps({**record, **ack, "jpeg": filename}, ensure_ascii=False) + "\n")
        accepted[sid] = (digest, ack)
        used += 1
        return web.json_response(ack)

    async def finish(request):
        nonlocal finished
        denied = authorize(request)
        if denied is not None:
            return denied
        finished = True
        return web.json_response({"session_id": session, "state": "FINISHED"})

    async def stats(request):
        return web.json_response({"session_id": session, "accepted": len(accepted), "errors": errors,
                                  "time_left_s": time_left()})

    app = web.Application(client_max_size=20 * 1024 * 1024)
    app.add_routes([web.get("/api/indoor/{session_id}/status", status),
                    web.post("/api/indoor/submit_target", submit),
                    web.post("/api/indoor/{session_id}/finish", finish),
                    web.get("/stats", stats)])
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=20201)
    parser.add_argument("--session", default="test-session")
    parser.add_argument("--duration", type=int, default=300)
    parser.add_argument("--telemetry", type=Path, help="Prepared sample_telemetry.json, time aligned to RTSP")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "received")
    args = parser.parse_args()
    if args.duration <= 0 or not 1 <= args.port <= 65535:
        parser.error("Duration and port must be valid")
    rows = []
    if args.telemetry:
        rows = json.loads(args.telemetry.read_text(encoding="utf-8-sig"))
        if not rows:
            parser.error("Telemetry timeline is empty")
        rows.sort(key=lambda row: row["time_offset_s"])
    output = args.out / uuid.uuid4().hex[:12]
    print(f"Session: {args.session} | Received files: {output}", flush=True)
    app = make_app(args.session, os.environ.get("DRONE_TEAM_TOKEN", "test-token"), args.duration, output, rows)
    web.run_app(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
