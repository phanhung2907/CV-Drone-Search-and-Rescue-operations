"""Team solution, Indoor M4E final (AI Drone Challenge FA26).

Run by the organisers (kit guide 05/11):
  solution.py --server http://127.0.0.1:20201 --session <id> --source rtsp://127.0.0.1:8554/m4e \
              --weights models/best_detector.pt --calibration venue.json
Offline practice (no server, packets only written to outbox/):
  solution.py --source sample_data/sample_flight_atrium.mp4 --telemetry sample_data/sample_telemetry.json

Pipeline: newest RTSP frame -> YOLO26n (5 target types + the A4 number sheet, one pass) -> ByteTrack
(+ re-identification) -> sheet assigned to the object it sits on -> sharpness -> two-digit OCR on the
sharpest sheet crops (own thread) -> vote; floor from the camera geometry (altitude, gimbal pitch,
object size / laser); direction from the heading (lift = NORTH) -> a packet once a target is valid
(type + sheet seen), re-sent when the number is read (the best packet counts).
Packets go through the kit's indoor_client.py unchanged: outbox saved before the first request,
429 Retry-After honoured (server: 30 new packets, the 31st locks 15 s, then the count restarts).
"""
import argparse
import asyncio
from bisect import bisect_right
import json
import math
import queue
import sys
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from indoor_client import ApiError, IndoorClient, make_packet, save_outbox  # noqa: E402
from team.core import Policy  # noqa: E402
from team.ocr_torch import NumberReader  # noqa: E402
from team.pipeline import Engine, GeoConfig  # noqa: E402
from team.scan_strategy import ScanStrategy  # noqa: E402
from team.telemetry import SampleTelemetry, TelemetryBuffer, _find, pa2_telemetry  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------ frames
class LatestFrames:
    """Reader thread, capacity one (newest frame wins). Video files are paced at their FPS."""

    def __init__(self, source):
        self.source, self.item, self.lock = source, None, threading.Lock()
        self.done, self.error, self.stop = threading.Event(), None, threading.Event()
        self.n = 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            p = Path(self.source)
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} and p.is_file():
                self._put(cv2.imread(str(p)))
                return
            stream = self.source.lower().startswith(("rtsp://", "http://", "https://", "rtmp://"))
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
            if not cap.isOpened():
                raise RuntimeError("cannot open the video source")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            start, k = time.monotonic(), 0
            fails = 0
            while not self.stop.is_set():
                ok, img = cap.read()
                if not ok:
                    if not stream:
                        break
                    fails += 1
                    if fails > 50:                       # ~5 s of read failures: reopen the stream
                        cap.release()
                        cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
                        fails = 0
                    time.sleep(0.1)
                    continue
                fails = 0
                if not stream:
                    wait = start + k / fps - time.monotonic()
                    if wait > 0 and self.stop.wait(wait):
                        break
                k += 1
                self._put(img)
            cap.release()
        except Exception as e:  # noqa: BLE001
            self.error = e
        finally:
            self.done.set()

    def _put(self, img):
        if img is None:
            return
        with self.lock:
            self.n += 1
            self.item = (time.time(), uuid.uuid4().hex, int(time.time() * 1000), img)

    def take(self):
        with self.lock:
            it, self.item = self.item, None
        return it


# ------------------------------------------------------------------------------------ sending
class Sender:
    """One sender task: outbox first, then indoor_client. Server rule: 30 NEW packets, the 31st is refused with a
    15 s lock and only then the counter resets; so no voluntary pause, 429 -> wait Retry-After (never past the deadline).
    While waiting, newer packets of a target replace its older unsent ones and targets never sent go first."""

    def __init__(self, client, outbox, deadline):
        self.client, self.outbox, self.deadline = client, Path(outbox), deadline
        self.pending, self.sent, self.closed, self.seen = [], 0, False, set()
        self.wake = asyncio.Event()
        self.log = open(self.outbox / "sent.jsonl", "a", encoding="utf-8")

    def put(self, packet):
        self.pending.append(packet)
        self.wake.set()

    def close(self):
        self.closed = True
        self.wake.set()

    def _next(self):
        newest = {}
        for p in self.pending:
            newest[p["target_id"]] = p
        self.pending = [p for p in self.pending if newest[p["target_id"]] is p]
        first = next((p for p in self.pending if p["target_id"] not in self.seen), self.pending[0])
        self.pending.remove(first)
        self.seen.add(first["target_id"])
        return first

    async def run(self):
        while True:
            while not self.pending and not self.closed:
                self.wake.clear()
                await self.wake.wait()
            if not self.pending:
                return
            packet = self._next()
            save_outbox(self.outbox / f"{packet['submission_id']}.json", packet)
            if self.client is None:                       # offline practice
                self._note(packet, "offline (outbox only)")
                continue
            while True:
                if time.monotonic() >= self.deadline:
                    self._note(packet, "not sent: round over (kept in outbox)")
                    break
                try:
                    ack = await self.client.submit(packet)
                    self.sent += 1
                    self._note(packet, f"ACK {ack.get('status')}")
                    break
                except ApiError as e:
                    if e.status == 429:
                        try:
                            delay = float(e.retry_after)
                        except (TypeError, ValueError):
                            delay = 15.0
                        delay = max(0.25, min(delay if math.isfinite(delay) else 15.0, 30.0))
                        if time.monotonic() + delay >= self.deadline:
                            self._note(packet, "429 and the round ends first (kept in outbox)")
                            break
                        log(f"429: waiting {delay:.1f}s")
                        await asyncio.sleep(delay)
                        continue
                    self._note(packet, f"rejected HTTP {e.status}: {str(e.response)[:200]}")
                    break
                except Exception as e:  # noqa: BLE001  (network: client already retried 3x)
                    self._note(packet, f"network error {type(e).__name__}; kept in outbox for --retry")
                    break

    def _note(self, p, status):
        rec = {k: p[k] for k in ("submission_id", "target_id", "object_type", "number", "floor", "direction", "bbox")}
        rec["status"] = status
        self.log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.log.flush()
        log(f"{status} | {p['object_type']} #{p['number']:02d} floor {p['floor']} {p['direction']} bbox {p['bbox']}")


# ------------------------------------------------------------------------------------ main loop
def load_config(path):
    cfg = {}
    if path and Path(path).is_file():
        try:
            cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        except ValueError:
            cfg = {}
    if not cfg.get("team_solution"):
        cfg = {}                                          # the kit's ROI calibration is not ours: defaults
    return cfg


def pick_weights(weights, device):
    """Prefer the OpenVINO export next to the .pt (organisers: Iris Xe iGPU, 40-52 FPS) when the
    openvino runtime is installed; otherwise the .pt on CPU."""
    w = Path(weights)
    if not w.is_absolute():
        w = HERE / w
    ov = w.with_name(w.stem + "_openvino_model")
    if w.suffix == ".pt" and ov.is_dir():
        try:
            import openvino  # noqa: F401
            return str(ov), (device or "intel:gpu")
        except Exception:  # noqa: BLE001
            pass
    return str(w), (device or "cpu")


def scan_sample(data, timestamp):
    if not isinstance(data, dict):
        return None
    return (timestamp, _find(data, ("alt_rel", "elevation", "relative_height", "height_rel")),
            _find(data, ("attitude_head", "heading", "yaw")), _find(data, ("gimbal_pitch",)),
            _find(data, ("zoom_factor", "zoom")))


def scan_mission(path, config):
    if path is None:
        return config.get("mission", {})
    try:
        mission = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return mission if isinstance(mission, dict) else {}


async def run(args):
    cfg = load_config(args.calibration)
    gc = dict(cfg.get("geo", {}))
    if "floors" in gc:
        gc["floors"] = tuple(gc["floors"])
    if "levels" in gc:
        gc["levels"] = {int(k): float(v) for k, v in gc["levels"].items()}
    geo = GeoConfig(**gc)
    policy = Policy(**cfg.get("policy", {}))
    scan_config = cfg.get("scan_strategy", {})
    floor_mode = args.floor_strategy or scan_config.get("floor", "old")
    direction_mode = args.direction_strategy or scan_config.get("direction", "old")
    if {floor_mode, direction_mode} - {"old", "new"}:
        raise SystemExit("floor and direction strategies must be old or new")
    scan = ScanStrategy(floor_mode, direction_mode, scan_config) if "new" in (floor_mode, direction_mode) else None
    weights, device = pick_weights(args.weights, args.device)
    ocr_path = HERE / "models" / "ocr" / "tagnet.pt"
    reader = NumberReader(str(ocr_path), str(HERE / "models" / "ocr" / "tagnet99.pt")) if ocr_path.is_file() else None
    if reader is None:
        log("WARNING: number reader weights missing, packets carry the fallback number")
    try:
        engine = Engine(weights, cfg.get("imgsz", args.imgsz), cfg.get("conf", args.conf), device, reader, policy, geo,
                        scan_strategy=scan)
        engine.model.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=engine.imgsz, device=device, verbose=False)
    except Exception as e:  # noqa: BLE001  (e.g. the iGPU plugin is missing): fall back to the .pt on CPU
        log(f"model on {device} failed ({type(e).__name__}); using the .pt on CPU")
        weights, device = str(HERE / args.weights) if not Path(args.weights).is_absolute() else args.weights, "cpu"
        engine = Engine(weights, cfg.get("imgsz", args.imgsz), cfg.get("conf", args.conf), device, reader, policy, geo,
                        scan_strategy=scan)
    log(f"detector {Path(weights).name} on {device}, imgsz {engine.imgsz}")
    log(f"floor strategy: {floor_mode}, direction strategy: {direction_mode}")
    outbox = Path(args.outbox)
    outbox.mkdir(parents=True, exist_ok=True)
    tel = TelemetryBuffer()
    frames = LatestFrames(args.source)
    live_scan_sample = None

    def update_live_telemetry(status):
        nonlocal live_scan_sample
        pose, sample = pa2_telemetry(status)
        if pose is not None and (not tel.osd or pose.t > tel.osd[-1].t):
            tel.add(pose)
        if sample is not None and (live_scan_sample is None or sample[0] > live_scan_sample[0]):
            live_scan_sample = sample

    client_cm = IndoorClient(args.server) if args.server else None
    client = await client_cm.__aenter__() if client_cm else None
    try:
        deadline = time.monotonic() + (args.duration if client else 10 ** 6)
        if client:
            try:
                st = await client.status(args.session)
                update_live_telemetry(st)
                (outbox / "status_first.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
                left = st.get("time_left_s")
                log(f"session state {st.get('state')}, time left {left}")
                if isinstance(left, (int, float)) and left > 0:
                    deadline = time.monotonic() + min(args.duration, float(left))
            except Exception as e:  # noqa: BLE001  (a status error must never stop the run: the server clock closes the round)
                log(f"status failed ({type(e).__name__}); using {args.duration:.0f} s")
        sender = Sender(client, outbox, deadline)
        send_task = asyncio.create_task(sender.run())

        offline_tel = SampleTelemetry(args.telemetry) if args.telemetry and client is None else None
        scan_offsets = [p["time_offset_s"] for p in offline_tel.points] if scan and offline_tel else []
        poll_task = None
        if client:
            async def poll():
                while time.monotonic() < deadline:
                    try:
                        update_live_telemetry(await client.status(args.session))
                    except Exception:  # noqa: BLE001  (telemetry is optional; never stop the run)
                        pass
                    await asyncio.sleep(cfg.get("status_poll_s", 1.0))
            poll_task = asyncio.create_task(poll())

        loop = asyncio.get_running_loop()
        n, t_first, latency = 0, None, cfg.get("geo_latency_s", 0.0)
        closing_s = cfg.get("closing_s", 20.0)
        while time.monotonic() < deadline and n < args.max_frames:
            it = frames.take()
            if it is None:
                if frames.done.is_set():
                    if frames.error:
                        log(f"video source stopped ({type(frames.error).__name__})")
                    break
                await asyncio.sleep(0.01)
                continue
            t_cap, fid, cms, img = it
            if t_first is None:
                t_first = t_cap
                if offline_tel:
                    tel = offline_tel.buffer(t_first)
            pose = tel.pose_at(t_cap - latency) if tel.osd else None
            sample, mission = live_scan_sample, None
            if scan:
                if scan_offsets:
                    i = bisect_right(scan_offsets, t_cap - t_first) - 1
                    sample = scan_sample(offline_tel.points[i], t_first + scan_offsets[i]) if i >= 0 else None
                mission = scan_mission(args.scan_mission, scan_config)
            draw = await loop.run_in_executor(None, engine.process, t_cap, img, pose, (fid, cms), sample, mission)
            n += 1
            closing = deadline - time.monotonic() < closing_s
            for tid, pk, ev in engine.packets(sender.sent + len(sender.pending), t_cap, closing):
                ok, buf = cv2.imencode(".jpg", ev.frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    continue
                try:
                    packet = make_packet(
                        jpeg=buf.tobytes(), session_id=args.session or "offline", submission_id=uuid.uuid4().hex,
                        target_id=f"t{tid}", frame_id=ev.frame_id or fid, captured_at_ms=ev.captured_ms or cms,
                        object_type=pk["object_type"], number=int(pk["number"]), floor=int(pk["floor"]),
                        direction=pk["direction"], bbox=[int(v) for v in pk["bbox"]])
                except ValueError as e:
                    log(f"packet skipped: {e}")
                    continue
                with engine.lock:
                    if tid in engine.tracks:
                        engine.tracks[tid].target.submitted.append(pk)
                sender.put(packet)
            if args.show:
                show(img, draw, engine)
            if n % 50 == 0:
                log(f"{n} frames, {len(engine.summary())} targets, {sender.sent} sent, telemetry {'yes' if pose else 'no'}")
        # last chance: tagged targets still unread go out with the fallback number
        for tid, pk, ev in engine.packets(sender.sent + len(sender.pending), time.time(), closing=True):
            ok, buf = cv2.imencode(".jpg", ev.frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok and time.monotonic() < deadline - 1:
                try:
                    sender.put(make_packet(
                        jpeg=buf.tobytes(), session_id=args.session or "offline", submission_id=uuid.uuid4().hex,
                        target_id=f"t{tid}", frame_id=ev.frame_id or uuid.uuid4().hex,
                        captured_at_ms=ev.captured_ms or int(time.time() * 1000), object_type=pk["object_type"],
                        number=int(pk["number"]), floor=int(pk["floor"]), direction=pk["direction"],
                        bbox=[int(v) for v in pk["bbox"]]))
                except ValueError:
                    pass
        sender.close()
        try:
            await asyncio.wait_for(send_task, timeout=max(1.0, deadline - time.monotonic() + 2))
        except asyncio.TimeoutError:
            log("sender stopped at the end of the round")
        if poll_task:
            poll_task.cancel()
        frames.stop.set()
        rows = engine.summary()
        (outbox / "targets.json").write_text(json.dumps(
            [dict(zip(("id", "type", "number", "number_read", "floor", "direction", "tag", "n_packets"), r)) for r in rows],
            indent=1, default=str), encoding="utf-8")
        log(f"done: {n} frames, {len(rows)} targets, {sender.sent} packets acknowledged")
        if client and args.finish:
            log("finish ->", await client.finish(args.session))
    finally:
        if client_cm:
            await client_cm.__aexit__(None, None, None)


COL = {"chair_orange": (0, 140, 255), "chair_gray": (170, 170, 170), "chair_white": (255, 255, 255),
       "backpack": (255, 120, 0), "fire_extinguisher": (0, 0, 255), "number_tag": (0, 220, 0)}


def show(img, draw, engine):
    im = img.copy()
    for box, name, tid, c in draw:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(im, (x1, y1), (x2, y2), COL.get(name, (255, 0, 255)), 2)
        if name != "number_tag":
            cv2.putText(im, f"#{tid} {name} {c:.2f}", (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    y = 20
    for tid, typ, n, ready, f, d, tag, nsub in engine.summary()[:15]:
        cv2.putText(im, f"#{tid} {typ} {n if ready else '??'} F{f} {d} sent {nsub}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if nsub else (0, 200, 255), 1)
        y += 18
    cv2.imshow("team solution", cv2.resize(im, None, fx=0.75, fy=0.75))
    cv2.waitKey(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server")
    ap.add_argument("--session")
    ap.add_argument("--source", required=True, help="RTSP URL, video file or image")
    ap.add_argument("--weights", default="models/best_detector.pt")
    ap.add_argument("--calibration", default="venue.json", help="team config (geometry / policy), optional")
    ap.add_argument("--telemetry", help="offline: sample_telemetry.json synced to the first video frame")
    ap.add_argument("--floor-strategy", choices=("old", "new"), help="old: geometry/laser, new: calibrated floor zones")
    ap.add_argument("--direction-strategy", choices=("old", "new"), help="old: geometry, new: calibrated yaw")
    ap.add_argument("--scan-mission", type=Path, help="mission JSON reloaded for each frame in scan mode")
    ap.add_argument("--outbox", default="outbox")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default=None, help="cpu / intel:gpu (default: OpenVINO iGPU if available, else cpu)")
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--max-frames", type=int, default=10 ** 9)
    ap.add_argument("--show", action="store_true", help="operator window (off on the organisers' machine)")
    ap.add_argument("--finish", action="store_true", help="press finish at the end (irreversible)")
    # flags of the kit baseline, accepted so the organisers' standard command line always works
    for name in ("view", "tesseract", "tessdata", "class-map"):
        ap.add_argument("--" + name)
    ap.add_argument("--allow-example", action="store_true")
    args = ap.parse_args()
    if args.server and not args.session:
        ap.error("--session is required with --server")
    asyncio.run(run(args))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
