"""Competition program (indoor final): live drone feed -> detections, numbers, floor, direction ->
packets to the server; operator window with the target list and the x/10 counter.

Live (competition):
  python tools/mission.py --rtsp rtsp://<ip>/<stream> --mqtt-host <broker> --sn <M4E serial> \
      --weights weights/best_openvino_model --submit-url <URL> --finish-url <URL> --record
Replay (test):
  python tools/mission.py --replay <recording dir>          # organisers' format, with telemetry
  python tools/mission.py --video clip.mp4 --floor 1        # plain video, no telemetry

Keys: s = T0 now (start command; live starts at the first frame otherwise), f = finish (send the
'done' call; nothing can be sent after), 1 / 2 = force floor, n/e/w/x = force NORTH/EAST/WEST/SOUTH,
0 = clear forcing, space = pause (replay), q = quit.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indoor.config import ROOT  # noqa: E402
from indoor.core import Policy  # noqa: E402
from indoor.live_io import LiveVideo, Recorder, replay_recording, replay_video, start_mqtt  # noqa: E402
from indoor.pipeline import Engine, GeoConfig  # noqa: E402
from indoor.submit import Submitter  # noqa: E402
from indoor.telemetry import TelemetryBuffer  # noqa: E402

COL = {"chair_orange": (0, 140, 255), "chair_gray": (170, 170, 170), "chair_white": (255, 255, 255),
       "backpack": (255, 120, 0), "fire_extinguisher": (0, 0, 255), "number_tag": (0, 220, 0)}
SHORT = {"chair_orange": "ghe cam", "chair_gray": "ghe xam", "chair_white": "ghe trang",
         "backpack": "balo", "fire_extinguisher": "binh CH"}


def draw(frame, dets, engine, sub, n_targets, scale, info):
    im = frame.copy()
    for box, name, tid, c in dets:
        x1, y1, x2, y2 = map(int, box)
        col = COL.get(name, (255, 0, 255))
        cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
        if name != "number_tag":
            cv2.putText(im, f"#{tid} {SHORT.get(name, name)} {c:.2f}", (x1, max(14, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    im = cv2.resize(im, None, fx=scale, fy=scale)
    rows = engine.summary()
    panel = np.full((im.shape[0], 380, 3), 28, np.uint8)
    done = sum(1 for r in rows if r[7] > 0)
    with_num = sum(1 for r in rows if r[7] > 0 and r[3])
    rem = sub.remaining()
    head = [f"T-{rem:5.0f}s" if sub.t0 is not None else "T0 chua bat dau (phim s)",
            f"da nop {done}/{n_targets} vat (co so {with_num})",
            f"goi da gui {sub.n_sent}" + ("  DA CHOT" if sub.finished else ""),
            info]
    for k, line in enumerate(head):
        cv2.putText(panel, line, (10, 26 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1)
    y = 26 + 24 * len(head) + 10
    for tid, typ, n, ready, f, d, tag, nsub in rows[:22]:
        state = "NOP" if nsub else ("THE" if tag else "...")
        col = (90, 220, 90) if nsub and ready else (0, 200, 255) if nsub else (0, 140, 255) if tag else (150, 150, 150)
        num = f"{n:02d}" if (n is not None and ready) else ("??" if tag else "--")
        txt = f"#{tid:<3} {SHORT.get(typ, typ):<9} so {num}  T{f or '-'} {(d or '-')[:1]}  {state}"
        cv2.putText(panel, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1)
        y += 22
    if with_num >= n_targets and not sub.finished:
        cv2.putText(panel, "DU 10 VAT -> bam f de CHOT", (10, im.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return np.hstack([im, panel])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("input")
    src.add_argument("--rtsp")
    src.add_argument("--mqtt-host")
    src.add_argument("--mqtt-port", type=int, default=1883)
    src.add_argument("--mqtt-user")
    src.add_argument("--mqtt-pass")
    src.add_argument("--sn", help="aircraft serial number (MQTT topic)")
    src.add_argument("--payload", default="88-0-0", help="camera payload index in the OSD")
    src.add_argument("--replay", help="organisers' format recording directory")
    src.add_argument("--video", help="plain video file (no telemetry)")
    src.add_argument("--every", type=float, default=0.1, help="replay: frame step, s")
    mdl = ap.add_argument_group("model")
    mdl.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"),
                     help=".pt, or an OpenVINO model folder (*_openvino_model) for the competition laptop")
    mdl.add_argument("--imgsz", type=int, default=960)
    mdl.add_argument("--conf", type=float, default=0.25)
    mdl.add_argument("--device", default=None, help="cpu / 0 / intel:gpu ...")
    mdl.add_argument("--no-ocr", action="store_true")
    geo = ap.add_argument_group("geometry (measure on Friday)")
    geo.add_argument("--hfov", type=float, default=None)
    geo.add_argument("--yaw-offset", type=float, default=0.0)
    geo.add_argument("--north-offset", type=float, default=-18.0)
    geo.add_argument("--wall-dist", type=float, default=12.0)
    geo.add_argument("--floor-h", type=float, default=3.6)
    geo.add_argument("--ground-z", type=float, default=-1.3)
    geo.add_argument("--latency", type=float, default=0.0, help="video lag behind telemetry, s")
    geo.add_argument("--floor", type=int, choices=[1, 2, 3], help="force the floor (no telemetry)")
    geo.add_argument("--floors", type=int, nargs="+", default=[1, 2, 3], help="floors that can hold targets")
    geo.add_argument("--direction", choices=["NORTH", "EAST", "SOUTH", "WEST"], help="force the direction")
    api = ap.add_argument_group("server")
    api.add_argument("--submit-url")
    api.add_argument("--finish-url")
    api.add_argument("--fields", help='JSON rename of packet keys, e.g. {"object_type":"type"}')
    api.add_argument("--image-field", default="image", help="JSON key of the base64 JPEG ('' = none)")
    api.add_argument("--extra", help='JSON added to every body, e.g. {"team":"X"}')
    api.add_argument("--header", action="append", default=[], help='"Key: value" HTTP header (repeatable)')
    api.add_argument("--cycle-max", type=int, default=29, help="packets per burst; the server ignores packets for 15 s after 30")
    api.add_argument("--lock-s", type=float, default=16.0, help="pause after a burst, s")
    api.add_argument("--cycle-s", type=float, default=300.0)
    api.add_argument("--duration", type=float, default=300.0)
    api.add_argument("--auto-finish", action="store_true", help="finish as soon as 10 targets are sent with numbers")
    api.add_argument("--closing-s", type=float, default=20.0,
                     help="this many s before the end, tagged targets still unread are sent with the fallback number")
    run = ap.add_argument_group("run")
    run.add_argument("--targets", type=int, default=10)
    run.add_argument("--record", action="store_true", help="live: save video + telemetry (organisers' format)")
    run.add_argument("--out", default=None)
    run.add_argument("--no-ui", action="store_true")
    run.add_argument("--scale", type=float, default=0.75)
    run.add_argument("--realtime", action="store_true", help="replay at real speed (else as fast as possible)")
    run.add_argument("--save-ui", type=int, default=0, help="also write the operator view every N frames to <out>/ui/")
    args = ap.parse_args()

    out = Path(args.out or ROOT / "work" / "runs" / time.strftime("mission_%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    tel, rec = TelemetryBuffer(), None
    if args.replay:
        source, live = replay_recording(args.replay, args.every, tel), False
    elif args.video:
        source, live = replay_video(args.video, args.every), False
    else:
        if not (args.rtsp and args.mqtt_host and args.sn):
            ap.error("live mode needs --rtsp, --mqtt-host and --sn (or use --replay / --video)")
        rec = Recorder(out, args.sn, args.payload) if args.record else None
        start_mqtt(args.mqtt_host, args.mqtt_port, args.sn, args.payload, tel, args.mqtt_user, args.mqtt_pass, rec)
        video = LiveVideo(args.rtsp)
        if rec:
            video.on_frame = rec.frame
        source, live = iter(video), True

    reader = None
    if not args.no_ocr:
        from indoor.ocr import NumberReader
        reader = NumberReader(gpu=False if (args.device or "").startswith(("cpu", "intel")) else True)
    geo = GeoConfig(args.hfov, args.yaw_offset, args.north_offset, args.wall_dist, args.floor_h, args.ground_z,
                    args.latency, tuple(args.floors))
    engine = Engine(args.weights, args.imgsz, args.conf, args.device, reader, Policy(), geo,
                    n_targets=args.targets)
    engine.floor_override, engine.dir_override = args.floor, args.direction
    headers = dict(h.split(":", 1) for h in args.header)
    headers = {k.strip(): v.strip() for k, v in headers.items()}
    sub = Submitter(out, args.submit_url, args.finish_url, json.loads(args.fields) if args.fields else None,
                    args.image_field, json.loads(args.extra) if args.extra else None, headers,
                    args.cycle_max, args.cycle_s, args.duration, lock_s=args.lock_s)

    t_start_wall, t_first, n_frames, info, det_ms = time.time(), None, 0, "", []
    for t_recv, frame in source:
        if t_first is None:
            t_first = t_recv
            if not live:
                sub.start(t_recv)                 # replay: T0 = first frame (replay clock)
        if live and sub.t0 is None and args.no_ui:
            sub.start()
        now = time.time() if live else t_recv
        if args.realtime and not live:
            lag = (t_recv - t_first) - (time.time() - t_start_wall)
            if lag > 0:
                time.sleep(lag)
        pose = tel.pose_at(t_recv - args.latency) if tel.osd else None
        tp = time.time()
        dets = engine.process(t_recv, frame, pose)
        dt = time.time() - tp
        det_ms.append(dt * 1000)
        closing = sub.t0 is not None and sub.remaining(now) < args.closing_s
        for tid, pk, ev_frame in engine.packets(sub.n_sent, t_recv, closing):
            r = sub.submit(tid, pk, ev_frame, now=now)
            if r is not None:
                with engine.lock:
                    if tid in engine.tracks:
                        engine.tracks[tid].target.submitted.append(pk)
                print(f"[{r['t_rel']:6.1f}s] NOP #{tid} {pk['object_type']} so {pk['number']} tang {pk['floor']} "
                      f"{pk['direction']} bbox {pk['bbox']} -> {r['status'][:60]}", flush=True)
        rows = engine.summary()
        if args.auto_finish and not sub.finished and sum(1 for r in rows if r[7] and r[3]) >= args.targets:
            print("AUTO FINISH ->", sub.finish(), flush=True)
        n_frames += 1
        info = f"{1 / max(dt, 1e-3):4.1f} fps det" + ("" if pose else "  KHONG telemetry")
        if args.save_ui and n_frames % args.save_ui == 0:
            (out / "ui").mkdir(exist_ok=True)
            cv2.imwrite(str(out / "ui" / f"{n_frames:05d}.jpg"), draw(frame, dets, engine, sub, args.targets, args.scale, info))
        if not args.no_ui:
            cv2.imshow("indoor mission", draw(frame, dets, engine, sub, args.targets, args.scale, info))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and sub.t0 is None:
                sub.start()
            if key == ord("f"):
                for tid, pk, ev_frame in engine.packets(sub.n_sent, t_recv, closing=True):   # flush unread
                    if sub.submit(tid, pk, ev_frame, now=now) is not None:
                        engine.tracks[tid].target.submitted.append(pk)
                print("FINISH ->", sub.finish(), flush=True)
            if key in (ord("1"), ord("2"), ord("3")):
                engine.floor_override = int(chr(key))
            dirs = {ord("n"): "NORTH", ord("e"): "EAST", ord("w"): "WEST", ord("x"): "SOUTH"}
            if key in dirs:
                engine.dir_override = dirs[key]
            if key == ord("0"):
                engine.floor_override, engine.dir_override = args.floor, args.direction
            if key == ord(" ") and not live:
                cv2.waitKey(0)
        if sub.t0 is not None and sub.remaining(now) < -2 and not live:
            break
    if rec:
        rec.close()
    rows = engine.summary()
    (out / "targets.json").write_text(json.dumps(
        [dict(zip(("id", "type", "number", "number_ready", "floor", "direction", "tag", "n_submitted"), r)) for r in rows],
        indent=1, default=str))
    print(f"{n_frames} frames, {len(rows)} targets, {sub.n_sent} packets, detection {np.mean(det_ms):.0f} ms/frame "
          f"(p90 {np.percentile(det_ms, 90):.0f}), OCR jobs dropped {engine.ocr_dropped} -> {out}")


if __name__ == "__main__":
    main()
