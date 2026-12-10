"""Sends packets to the organisers' server.

Packet (rules v1.1): {"object_type", "number", "floor", "direction", "bbox": [xmin, ymin, xmax, ymax]}
plus the evidence frame. Field names / the image field / extra fields are configurable because the
API details come late. Without a URL everything is only logged (dry run).

Guards: server window T0 <= t < T0 + duration, nothing after finish, after `cycle_max` packets a
`lock_s` pause (the server ignores packets for 15 s after 30), retries on network errors.
"""
import base64
import json
import threading
import time
import urllib.request
from pathlib import Path

import cv2


class Submitter:
    def __init__(self, out_dir, url=None, finish_url=None, fields=None, image_field="image", extra=None,
                 headers=None, cycle_max=29, cycle_s=300.0, duration=300.0, timeout=5.0, lock_s=16.0):
        self.out = Path(out_dir)
        (self.out / "evidence").mkdir(parents=True, exist_ok=True)
        self.url, self.finish_url, self.timeout = url, finish_url, timeout
        self.f = {k: k for k in ("object_type", "number", "floor", "direction", "bbox")}
        self.f.update(fields or {})
        self.image_field, self.extra = image_field, dict(extra or {})
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        self.cycle_max, self.cycle_s, self.duration = cycle_max, cycle_s, duration
        self.t0, self.finished, self.sent_times = None, False, []
        # server rule (briefing 05/11): after 30 packets it ignores packets for 15 s, then accepts 30
        # more. We send at most `cycle_max` (< 30), then pause `lock_s` ourselves.
        self.lock_s, self.burst, self.paused_until = lock_s, 0, -1e18
        self.log = open(self.out / "submissions.jsonl", "a", encoding="utf-8")
        self.pending, self.lock = {}, threading.Lock()
        if url:
            threading.Thread(target=self._retry_loop, daemon=True).start()

    # ------------------------------------------------------------------ guards
    def start(self, t0=None):
        """Mark T0 (the start command). Packets are only sent in [T0, T0 + duration)."""
        self.t0 = t0 if t0 is not None else time.time()

    def remaining(self, now=None):
        if self.t0 is None:
            return self.duration
        return self.t0 + self.duration - (now if now is not None else time.time())

    def can_send(self, now=None):
        now = now if now is not None else time.time()
        if self.finished or self.t0 is None or self.remaining(now) <= 0.5:
            return False
        return now >= self.paused_until

    @property
    def n_sent(self):
        return len(self.sent_times)

    # ------------------------------------------------------------------ send
    def _post(self, url, body):
        req = urllib.request.Request(url, json.dumps(body).encode(), self.headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return f"{r.status} {r.read(300).decode(errors='replace')}"

    def submit(self, target_id, packet, frame, now=None):
        """packet: dict with object_type/number/floor/direction/bbox (internal keys start with '_')."""
        now = now if now is not None else time.time()
        if not self.can_send(now):
            return None
        pk = {k: v for k, v in packet.items() if not k.startswith("_")}
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        k = len(self.sent_times) + 1
        ev = self.out / "evidence" / f"{k:02d}_t{target_id}_{pk['object_type']}_{pk['number']}.jpg"
        ev.write_bytes(buf.tobytes())
        vis = frame.copy()                                       # annotated copy for the team only
        x1, y1, x2, y2 = pk["bbox"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.imwrite(str(ev.with_name(ev.stem + "_box.jpg")), vis)
        body = {self.f[key]: pk[key] for key in ("object_type", "number", "floor", "direction", "bbox")}
        body.update(self.extra)
        if self.image_field:
            body[self.image_field] = base64.b64encode(buf.tobytes()).decode()
        status = "dry-run"
        if self.url:
            try:
                status = self._post(self.url, body)
            except Exception as e:  # noqa: BLE001
                status = f"ERROR {e} (queued for retry)"
                with self.lock:
                    self.pending[target_id] = (body, 0)
        self.sent_times.append(now)
        self.burst += 1
        if self.burst >= self.cycle_max:
            self.burst, self.paused_until = 0, now + self.lock_s
        rec = {"t": now, "t_rel": now - self.t0, "target": target_id, **pk, "evidence": ev.name, "status": status}
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        return rec

    def _retry_loop(self):
        while True:
            time.sleep(2.0)
            with self.lock:
                items = list(self.pending.items())
            for tid, (body, tries) in items:
                if self.remaining() <= 0.5:
                    with self.lock:
                        self.pending.clear()
                    break
                try:
                    status = self._post(self.url, body)
                    with self.lock:
                        if self.pending.get(tid, (None,))[0] is body:
                            del self.pending[tid]
                except Exception as e:  # noqa: BLE001
                    status = f"ERROR {e}"
                    with self.lock:
                        if self.pending.get(tid, (None,))[0] is body:
                            if tries >= 5:
                                del self.pending[tid]
                            else:
                                self.pending[tid] = (body, tries + 1)
                self.log.write(json.dumps({"t": time.time(), "target": tid, "retry": tries, "status": status}) + "\n")
                self.log.flush()

    def finish(self):
        """Press 'done' on the server (tie-break: earlier finish wins). No packets after this."""
        if self.finished:
            return "already finished"
        self.finished = True
        status = "dry-run"
        if self.finish_url:
            try:
                status = self._post(self.finish_url, dict(self.extra))
            except Exception as e:  # noqa: BLE001
                status = f"ERROR {e}"
        self.log.write(json.dumps({"t": time.time(), "finish": True, "status": status}) + "\n")
        self.log.flush()
        return status
