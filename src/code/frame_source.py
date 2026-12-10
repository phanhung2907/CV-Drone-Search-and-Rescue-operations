"""CPU baseline: original frame -> YOLO -> HSV/OCR/venue ROI -> durable outbox.

No flight endpoints. Missing/ambiguous recognition is rejected, never defaulted.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import queue
import threading
import time
import uuid



class Rejected(ValueError):
    """Observation lacks calibrated evidence; do not submit it."""


@dataclass
class Frame:
    image: object  # OpenCV BGR array at original source resolution
    jpeg: bytes
    frame_id: str
    captured_at_ms: int
    captured_monotonic: float


def frame_from_bgr(image, jpeg=None):
    import cv2
    if jpeg is None:
        ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise Rejected('JPEG encode failed')
        jpeg = data.tobytes()
    return Frame(image, jpeg, uuid.uuid4().hex, int(time.time()*1000), time.monotonic())


class FrameSource:
    """One image or bounded video/RTSP reader, capacity one, newest frame wins.

    Video files are paced using FPS so EOF does not discard the whole file before
    inference starts. RTSP reads use OpenCV/FFmpeg open/read timeouts.
    """
    def __init__(self, source):
        self.source = source
        self.queue = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.done = threading.Event()
        self.thread = None
        self.error = None
        self.cap = None

    def __enter__(self):
        self.thread = threading.Thread(target=self._produce, name='latest-frame', daemon=True)
        self.thread.start()
        return self

    def _offer(self, frame):
        try:
            self.queue.get_nowait()
        except queue.Empty:
            pass
        self.queue.put_nowait(frame)

    def _produce(self):
        import cv2
        try:
            path = Path(self.source)
            if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'} and path.is_file():
                image = cv2.imread(str(path))
                if image is None:
                    raise Rejected('Cannot decode image')
                raw = path.read_bytes() if path.suffix.lower() in {'.jpg', '.jpeg'} else None
                self._offer(frame_from_bgr(image, raw))
                return
            stream = self.source.lower().startswith(('rtsp://', 'http://', 'https://'))
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
            if not self.cap.isOpened():
                raise Rejected('Cannot open video/RTSP (check source privately)')
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            if not stream and (not math.isfinite(fps) or fps <= 0):
                raise Rejected('Video has no usable FPS')
            start, index = time.monotonic(), 0
            while not self.stop.is_set():
                ok, image = self.cap.read()
                if not ok:
                    if stream:
                        raise Rejected('RTSP disconnected/read timeout')
                    break
                if not stream and self.stop.wait(max(0, start+index/fps-time.monotonic())):
                    break
                index += 1
                self._offer(frame_from_bgr(image))
        except Exception as error:
            # Do not echo source URLs that may contain credentials.
            self.error = Rejected(f'Frame source failed ({type(error).__name__})')
        finally:
            if self.cap is not None:
                self.cap.release()
            self.done.set()

    def next(self, timeout=.5):
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            if self.error:
                raise self.error
            if self.done.is_set():
                raise StopIteration
            return None

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=7)
        if self.thread.is_alive():
            raise RuntimeError('Frame reader did not stop within read timeout')


class SampleTelemetry:
    """Offline timeline from sample_telemetry.json; t=0 aligns with first decoded video frame."""

    def __init__(self, path):
        raw = path if isinstance(path, list) else json.loads(Path(path).read_text(encoding='utf-8-sig'))
        if not isinstance(raw, list) or not raw:
            raise ValueError('Telemetry file must be a non-empty JSON array')
        self.points = sorted(raw, key=lambda p: p['time_offset_s'])

    def at(self, t_s):
        pts = self.points
        if t_s < pts[0]['time_offset_s']:
            return None
        lo, hi = 0, len(pts) - 1
        if t_s >= pts[hi]['time_offset_s']:
            return pts[hi]
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if pts[mid]['time_offset_s'] <= t_s:
                lo = mid
            else:
                hi = mid - 1
        return pts[lo]



