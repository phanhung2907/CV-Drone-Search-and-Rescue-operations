import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Replay a recorded drone flight without a server.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    build = Path(config["build"])
    recording = Path(config["recording"])
    video = Path(config["video"])
    if not video.is_file() or not (build / "solution.py").is_file():
        parser.error("MP4 or solution.py not found; check replay-config.json")
    sys.path.insert(0, str(build))
    from team.telemetry import FlightLog

    flight = FlightLog(recording)
    parts = flight.manifest["video_parts"]
    if len(parts) != 1:
        parser.error("This runner expects an MP4 starting at the recording's single video part")
    origin = parts[0]["clock"]["t0"] + config.get("video_start_offset_s", 0)
    samples = [
        {"time_offset_s": s.t - origin, "alt_rel": s.height, "attitude_head": s.head,
         "latitude": s.lat, "longitude": s.lon, "gimbal_pitch": s.g_pitch,
         "gimbal_yaw": s.g_yaw, "zoom_factor": s.zoom, "laser_distance": s.laser_dist}
        for s in flight.osd
    ]
    if not samples:
        parser.error("No aircraft OSD samples found")
    output = args.config.resolve().parent / "offline-output"
    output.mkdir(exist_ok=True)
    telemetry = output / "sample_telemetry.json"
    telemetry.write_text(json.dumps(samples, allow_nan=False), encoding="utf-8")
    print(f"{len(samples)} OSD samples -> {telemetry}", flush=True)
    if args.prepare_only:
        return 0
    cmd = [sys.executable, "-B", str(build / "solution.py"), "--source", str(video),
           "--telemetry", str(telemetry), "--calibration", config["calibration"],
           "--device", "cpu", "--floor-strategy", config["floor_strategy"], "--outbox", str(output / "outbox")]
    if args.max_frames is not None:
        cmd.extend(["--max-frames", str(args.max_frames)])
    if args.show:
        cmd.append("--show")
    return subprocess.call(cmd, cwd=build)


if __name__ == "__main__":
    raise SystemExit(main())

