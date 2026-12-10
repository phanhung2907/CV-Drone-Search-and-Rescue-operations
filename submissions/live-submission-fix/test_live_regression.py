import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from ultralytics.engine.results import Boxes

from team.pipeline import Engine
from team.scan_strategy import ScanStrategy
from team.telemetry import pa2_telemetry


class LiveRegression(unittest.TestCase):
    def test_unconfigured_scan_produces_packet_using_geometry(self):
        image = np.zeros((270, 480, 3), np.uint8)
        boxes = Boxes(torch.tensor([[100, 100, 200, 200, 1, .9, 0],
                                    [145, 145, 151, 155, 2, .9, 1]]), image.shape[:2])
        pose, sample = pa2_telemetry({"telemetry": {"t_server": 10000, "alt_rel": 8.45,
                                                   "yaw": 88.5, "gimbal_pitch": -15.2}})
        with patch("ultralytics.YOLO") as yolo:
            yolo.return_value.track.return_value = [SimpleNamespace(
                boxes=boxes, names={0: "backpack", 1: "number_tag"})]
            engine = Engine("unused", scan_strategy=ScanStrategy("new", "old", {}))
            engine.reader = object()  # OCR is enabled, but the tag is too small to read.
            engine.process(11, image, pose, ("frame1", 11000), sample, {"state": "TRANSITION"})
            engine.process(12, image, pose, ("frame2", 12000), sample, {"state": "TRANSITION"})
        self.assertEqual(len(engine.summary()), 1)
        self.assertEqual(len(engine.packets(0, closing=True)), 1)


    def test_confirmed_floor_beats_fallback_and_can_correct_a_packet(self):
        from team.core import Policy, Sighting, Target

        target = Target(1)
        box = (10, 10, 30, 30)
        for tick in range(20):
            target.add(Sighting(tick, box, .9, "backpack", floor=1, floor_w=12,
                                direction="EAST", tag_box=box))
        policy = Policy(per_target=1)
        initial, _ = policy.decide(target, 0, closing=True)
        target.submitted.append(initial)
        target.add(Sighting(20, box, .9, "backpack", floor=3, direction="EAST",
                            tag_box=box, floor_calibrated=True))
        corrected, _ = policy.decide(target, 1, closing=True)
        self.assertEqual((initial["floor"], corrected["floor"]), (1, 3))
        target.submitted.append(corrected)
        self.assertIsNone(policy.decide(target, 2, closing=True))


class FakePa2Tests(unittest.IsolatedAsyncioTestCase):
    async def test_live_entry_sends_valid_packets_with_and_without_calibration(self):
        import asyncio
        import base64
        import json
        import os
        from pathlib import Path
        import tempfile
        import time

        from aiohttp import web
        import cv2
        import solution

        received = []
        async def status(request):
            self.assertEqual(request.headers["Authorization"], "Bearer test-token")
            return web.json_response({"state": "RUNNING", "time_left_s": 30,
                "telemetry": {"t_server": int(time.time() * 1000), "alt_rel": 9,
                              "yaw": 78, "gimbal_pitch": -30, "laser_distance": 18}})

        async def submit(request):
            self.assertEqual(request.headers["Authorization"], "Bearer test-token")
            packet = await request.json()
            received.append(packet)
            return web.json_response({"submission_id": packet["submission_id"],
                                      "received_at_ms": int(time.time() * 1000), "status": "pending_review"})

        app = web.Application()
        app.router.add_get("/api/indoor/test-session/status", status)
        app.router.add_post("/api/indoor/submit_target", submit)
        server = web.AppRunner(app)
        await server.setup()
        site = web.TCPSite(server, "127.0.0.1", 0)
        await site.start()
        self.addAsyncCleanup(server.cleanup)
        port = server.addresses[0][1]

        image = np.zeros((270, 480, 3), np.uint8)
        cv2.line(image, (30, 80), (440, 80), (255, 255, 255), 3)
        boxes = Boxes(torch.tensor([[100, 100, 200, 200, 1, .9, 0],
                                    [145, 145, 151, 155, 2, .9, 1]]), image.shape[:2])

        class TestFrames:
            def __init__(self, source):
                from threading import Event
                self.stop = Event()
                self.index = 0

            def take(self):
                self.index += 1
                time.sleep(0.005)
                now = time.time()
                return now, str(self.index), int(now * 1000), image

        base = Path(solution.__file__).parent
        rect = [[0, 0], [1, 0], [1, 1], [0, 1]]
        for calibrated in (False, True):
            with self.subTest(calibrated=calibrated), tempfile.TemporaryDirectory(dir=base) as tmp:
                path = Path(tmp)
                cfg = json.loads((base / "venue.json").read_text(encoding="utf-8"))
                scan = cfg["scan_strategy"]
                if calibrated:
                    scan.update({"mission": {"state": "ACTIVE", "drone_floor": 2, "direction": "EAST", "profile": "east"},
                                 "profiles": {"east": {"drone_floor": 2, "direction": "EAST",
                                              "railing": rect, "railing_angle_deg": 0,
                                              "zones": {"0": {"polygon": rect}}}},
                                 "api_floor_map": {"0": 3}})
                config = path / "venue.json"
                config.write_text(json.dumps(cfg), encoding="utf-8")
                argv = ["solution.py", "--server", f"http://127.0.0.1:{port}", "--session", "test-session",
                        "--source", "rtsp://127.0.0.1:8554/m4e", "--calibration", str(config),
                        "--device", "cpu", "--max-frames", "2", "--outbox", str(path / "outbox")]
                before = len(received)
                with patch.dict(os.environ, {"DRONE_TEAM_TOKEN": "test-token"}), patch("sys.argv", argv), \
                     patch.object(solution, "LatestFrames", TestFrames), patch.object(solution, "NumberReader"), \
                     patch("ultralytics.YOLO") as yolo:
                    yolo.return_value.track.return_value = [SimpleNamespace(
                        boxes=boxes, names={0: "backpack", 1: "number_tag"})]
                    await asyncio.to_thread(solution.main)
                self.assertEqual(len(received), before + 1)
                packet = received[-1]
                self.assertEqual(packet["object_type"], "backpack")
                self.assertEqual(packet["direction"], "EAST")
                self.assertEqual(packet["bbox"], [100, 100, 200, 200])
                if calibrated:
                    self.assertEqual(packet["floor"], 3)
                else:
                    self.assertEqual(packet["floor"], 1)
                self.assertTrue(base64.b64decode(packet["image_b64"]).startswith(b"\xff\xd8"))
                outbox = path / "outbox"
                self.assertTrue((outbox / (packet["submission_id"] + ".json")).is_file())
                self.assertIn("ACK pending_review", (outbox / "sent.jsonl").read_text())

