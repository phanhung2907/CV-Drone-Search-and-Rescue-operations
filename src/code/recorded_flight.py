"""Read original recording segments on the recorder's telemetry clock."""
import csv
import json
from pathlib import Path

from frame_source import SampleTelemetry


class Recording:
    def __init__(self, directory):
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8-sig"))
        parts = manifest["video_parts"]
        self.origin = min(part["clock"]["t0"] for part in parts)
        self.segments = []
        for part in parts:
            start = part["clock"]["t0"] - self.origin
            folder = directory / part["dir"]
            with (folder / "segments.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.segments.extend((start + float(first), start + float(last), folder / name)
                                     for name, first, last in csv.reader(stream))
        self.segments.sort()
        topic = f'thing/product/{manifest["aircraft_sn"]}/osd'
        points = []
        with (directory / "telemetry.jsonl").open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("topic") != topic:
                    continue
                data = row["msg"]["data"]
                payload = data.get(manifest.get("payload_index")) or {}
                points.append({
                    "time_offset_s": row["t"] - self.origin,
                    "alt_rel": data.get("elevation"),
                    "yaw": data.get("attitude_head"),
                    "gimbal_pitch": payload.get("gimbal_pitch"),
                    "zoom_factor": payload.get("zoom_factor"),
                })
        self.telemetry = SampleTelemetry(points)

    def frames(self, cv, start, end):
        next_time = start
        for first, last, path in self.segments:
            if last <= start:
                continue
            if first >= end:
                break
            for timestamp, image in video_frames(cv, path, first, next_time, min(last, end)):
                yield timestamp, image
                next_time = timestamp + .25


def video_frames(cv, path, origin, start, end, *, seek=False):
    capture = cv.VideoCapture(str(path))
    try:
        fps = capture.get(cv.CAP_PROP_FPS)
        if not capture.isOpened():
            raise OSError(f"Cannot read video: {path}")
        if not 0 < fps < 1000:
            fps = 30  # TS may report the 90 kHz clock; prefer PTS below.
        if seek and start > origin:
            capture.set(cv.CAP_PROP_POS_MSEC, (start-origin)*1000)
        previous = -1
        next_time = start
        first_pts = None
        while capture.grab():
            pts = capture.get(cv.CAP_PROP_POS_MSEC) / 1000
            if first_pts is None:
                first_pts = 0 if seek else pts
            elapsed = pts - first_pts
            if not elapsed > previous:
                elapsed = previous + 1/fps if previous >= 0 else 0
            previous = elapsed
            timestamp = origin + elapsed
            if timestamp >= end:
                break
            if timestamp + .001 < next_time:
                continue
            ok, image = capture.retrieve()
            if not ok:
                raise OSError(f"Could not decode frame: {path}")
            yield timestamp, image
            next_time = timestamp + .25
    finally:
        capture.release()
