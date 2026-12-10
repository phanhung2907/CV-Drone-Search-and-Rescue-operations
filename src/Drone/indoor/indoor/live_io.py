"""Inputs of the mission program: live RTSP video + DJI Cloud API telemetry over MQTT, or a replay
(an organisers' format recording, or a plain video file without telemetry), and a recorder that
saves the live session in the organisers' format so it can be replayed / used for training.
"""
import json
import math
import threading
import time
from pathlib import Path

import cv2

from indoor.telemetry import FlightLog, parse_osd


def hfov_for_zoom(zoom):
    """Horizontal FOV (deg) of the 16:9 live view at `zoom` x relative to the 24 mm-equivalent wide
    camera (M4E; 70 mm tele ~ 2.9x). First guess only: measure on the real stream, pass --hfov."""
    return math.degrees(2 * math.atan(18.0 / (24.0 * max(zoom, 1.0))))


class LiveVideo:
    """Background RTSP reader keeping only the newest frame (detection must never queue up)."""

    def __init__(self, url):
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self.lock, self.item, self.alive, self.on_frame = threading.Lock(), None, True, None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.alive:
            ok, f = self.cap.read()
            if ok:
                t = time.time()
                with self.lock:
                    self.item = (t, f)
                if self.on_frame:
                    self.on_frame(t, f)
            else:
                time.sleep(0.05)

    def __iter__(self):
        last = None
        while self.alive:
            with self.lock:
                it = self.item
            if it is None or it is last:
                time.sleep(0.005)
                continue
            last = it
            yield it


def replay_recording(run_dir, every_s, tel):
    """(t, frame) from an organisers' format recording, feeding the telemetry that had arrived by t."""
    log = FlightLog(run_dir)
    osd, k = log.osd, 0
    for t, frame in log.frames(every_s=every_s):
        while k < len(osd) and osd[k].t <= t:
            tel.add(osd[k])
            k += 1
        yield t, frame


def replay_video(path, every_s):
    """(t, frame) from a plain video file (no telemetry): t = video time from 0."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    k, next_t = 0, -1.0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = k / fps
        k += 1
        if t >= next_t:
            next_t = t + every_s
            yield t, f
    cap.release()


class Recorder:
    """Writes the live session in the organisers' recording format (per-frame arrival times in
    frames.csv), so --replay and the training tools work on it afterwards."""

    def __init__(self, out, sn, payload):
        self.dir = Path(out) / "recording"
        (self.dir / "video" / "p1").mkdir(parents=True, exist_ok=True)
        self.sn, self.payload, self.vw, self.n = sn, payload, None, 0
        self.tel = open(self.dir / "telemetry.jsonl", "a", encoding="utf-8")
        self.fcsv = open(self.dir / "video" / "p1" / "frames.csv", "w", encoding="utf-8")
        self.lock = threading.Lock()

    def telemetry(self, t, topic, msg):
        with self.lock:
            self.tel.write(json.dumps({"t": t, "topic": topic, "dir": "up", "msg": msg}) + "\n")

    def frame(self, t, f):
        with self.lock:
            if self.vw is None:
                self.vw = cv2.VideoWriter(str(self.dir / "video" / "p1" / "seg_00000.mp4"),
                                          cv2.VideoWriter_fourcc(*"mp4v"), 30, (f.shape[1], f.shape[0]))
                (self.dir / "manifest.json").write_text(json.dumps(
                    {"name": "live", "aircraft_sn": self.sn, "payload_index": self.payload,
                     "video_parts": [{"dir": "video/p1", "clock": {"t0": t}}]}, indent=1))
            self.vw.write(f)
            self.fcsv.write(f"{self.n},{t:.4f}\n")
            self.n += 1

    def close(self):
        with self.lock:
            if self.vw:
                self.vw.release()
            self.tel.close()
            self.fcsv.close()


def start_mqtt(host, port, sn, payload, tel, user=None, pwd=None, recorder=None):
    import paho.mqtt.client as mqtt
    topic = f"thing/product/{sn}/#"

    def on_msg(_c, _u, m):
        try:
            t, msg = time.time(), json.loads(m.payload)
            if recorder:
                recorder.telemetry(t, m.topic, msg)
            if m.topic.endswith("/osd"):
                tel.add(parse_osd(t, msg, payload))
        except Exception:  # noqa: BLE001  (a bad message must never stop the mission)
            pass

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if user:
        c.username_pw_set(user, pwd)
    c.on_message = on_msg
    c.on_connect = lambda cl, *a: cl.subscribe(topic)
    c.connect(host, port, 30)
    c.loop_start()
    return c
