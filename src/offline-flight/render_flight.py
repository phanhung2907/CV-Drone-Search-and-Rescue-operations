"""Render flight replays with the submission_2 detector, tracker, OCR and floor logic."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import runpy
import sys
import time

import cv2
import torch

BUILD = Path(r"D:\submission_2")
sys.path.insert(0, str(BUILD))
from team.core import Policy
from team.ocr_torch import NumberReader
from team.pipeline import Engine, GeoConfig
from team.scan_strategy import ScanStrategy
from team.telemetry import TelemetryBuffer

FlightLog = runpy.run_path(r"D:\Drone\replay\offline-build\team\telemetry.py")["FlightLog"]


def paint(frame, draw, engine, clock, pose, flight):
    h, w = frame.shape[:2]
    scale = min(1.0, 960 / w)
    canvas = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    with engine.lock:
        for box, name, tid, conf in draw:
            x1, y1, x2, y2 = (round(x * scale) for x in box)
            is_tag = name == "number_tag"
            track = engine.tracks.get(engine.alias.get(tid, tid))
            colour = (80, 240, 80) if is_tag else (55, 180, 255) if track else (180, 180, 180)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)
            labels = [f"{name}  {conf:.2f}"]
            if track and not is_tag:
                target = track.target
                number, _ = target.number()
                floor, _ = target.floor()
                direction, _ = target.direction()
                tag = f"{number:02d}" if engine.policy.number_ready(target) else (
                    f"{number:02d}?" if number is not None else "--")
                labels.append(f"Tag {tag} | Floor {floor or '--'} | {direction or '--'}")
            sizes = [cv2.getTextSize(line, font, .45, 1)[0][0] for line in labels]
            x = max(0, min(x1, canvas.shape[1] - max(sizes) - 10))
            y = max(30, y1 - 19 * len(labels))
            cv2.rectangle(canvas, (x, y), (x + max(sizes) + 9, y + 19 * len(labels)), (25, 25, 25), -1)
            for idx, line in enumerate(labels):
                cv2.putText(canvas, line, (x + 4, y + 14 + 19 * idx), font, .45, colour, 1, cv2.LINE_AA)
    hud = f"{flight.upper()} | {clock:06.1f}s | best.pt | CPU"
    hud += f" | Alt {pose.height:.1f}m | Yaw {pose.head:.0f} deg" if pose else " | No telemetry"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 27), (25, 25, 25), -1)
    cv2.putText(canvas, hud, (8, 19), font, .55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def render(flight, weights, output, rate, limit=None):
    cfg = json.loads((BUILD / "venue.json").read_text(encoding="utf-8"))
    geo = cfg["geo"]
    geo["levels"] = {int(k): v for k, v in geo["levels"].items()}
    scan_cfg = cfg["scan_strategy"]
    scan = ScanStrategy(scan_cfg["floor"], scan_cfg["direction"], scan_cfg)
    reader = NumberReader(str(BUILD / "models/ocr/tagnet.pt"), str(BUILD / "models/ocr/tagnet99.pt"))
    engine = Engine(str(weights), cfg["imgsz"], cfg["conf"], "cpu", reader, Policy(**cfg["policy"]),
                    GeoConfig(**geo), scan_strategy=scan)
    names = set(engine.model.names.values())
    if "number_tag" not in names:
        raise ValueError("Detector checkpoint must include number_tag")
    print(f"{flight}: detector labels {engine.model.names}", flush=True)
    recordings = Path(r"D:\video-bay")
    log = FlightLog(recordings / flight)
    origin = log.manifest["video_parts"][0]["clock"]["t0"]
    tel = TelemetryBuffer(log.osd)
    stamps = [s.t for s in log.osd]
    cap = cv2.VideoCapture(str(recordings / f"{flight}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise RuntimeError(f"Cannot open {flight}.mp4")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = None
    index = count = packets = 0
    next_frame = 0.0
    started = time.monotonic()
    try:
        while cap.grab():
            position = index
            index += 1
            if position < round(next_frame):
                continue
            clock = position / fps
            if limit is not None and clock >= limit:
                break
            next_frame += fps / rate
            ok, frame = cap.retrieve()
            if not ok:
                continue
            stamp = origin + clock
            pose = tel.pose_at(stamp)
            i = bisect_right(stamps, stamp) - 1
            current = log.osd[i] if i >= 0 else None
            sample = (current.t, current.height, current.head, current.g_pitch, current.zoom) if current else None
            draw = engine.process(stamp, frame, pose, (str(index), int(stamp * 1000)),
                                  sample, scan_cfg["mission"])
            for tid, packet, _ in engine.packets(packets, stamp):
                with engine.lock:
                    if tid in engine.tracks:
                        engine.tracks[tid].target.submitted.append(packet)
                packets += 1
            canvas = paint(frame, draw, engine, clock, pose, flight)
            if writer is None:
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), rate,
                                         (canvas.shape[1], canvas.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot open video writer for {output}")
            writer.write(canvas)
            count += 1
            if count % 200 == 0:
                print(f"{flight}: {clock:.0f}/{frame_count/fps:.0f}s video, {count} frames, "
                      f"{time.monotonic()-started:.0f}s elapsed, {packets} candidate packets", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if not count:
        raise RuntimeError(f"{flight}: no frames processed")
    rows = engine.summary()
    print(f"{flight}: done, {count} frames, {len(rows)} tracks, "
          f"{sum(row[4] is not None for row in rows)} with floor, "
          f"{sum(row[3] for row in rows)} with confirmed OCR, {packets} candidate packets", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flight", choices=("dan", "dinh"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=float, default=4)
    parser.add_argument("--limit", type=float)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output video already exists")
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    render(args.flight, args.weights, args.output, args.fps, args.limit)


if __name__ == "__main__":
    main()
