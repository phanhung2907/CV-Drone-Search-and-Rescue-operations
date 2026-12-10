import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from team.scan_strategy import ScanStrategy, drone_floor_at, scan_direction


class ScanStrategyTests(unittest.TestCase):
    def test_venue_defaults_to_new_floor_with_no_direction_option(self):
        venue = json.loads(Path(__file__).with_name("venue.json").read_text(encoding="utf-8"))
        self.assertEqual(venue["scan_strategy"]["floor"], "new")
        self.assertNotIn("direction", venue["scan_strategy"])

    def test_boundaries(self):
        self.assertEqual([drone_floor_at(x, {"1": 5, "2": 8.5, "3": 12.5, "4": 15})
                          for x in (4.99, 5, 8.5, 12.5, 15)], [0, 1, 2, 3, 4])
        self.assertEqual([scan_direction(x) for x in (-10, 33.75, 123.75, 213.75, 303.75)],
                         ["NORTH", "EAST", "SOUTH", "WEST", "NORTH"])

    def test_profile_requires_fresh_matching_telemetry_and_railing(self):
        rectangle = [[0, 0], [1, 0], [1, 1], [0, 1]]
        mission = {"state": "ACTIVE", "drone_floor": 2, "direction": "WEST", "profile": "west"}
        config = {"profiles": {"west": {"drone_floor": 2, "direction": "WEST",
                  "railing": rectangle, "railing_angle_deg": 0,
                  "zones": {"0": {"polygon": rectangle}}}}, "api_floor_map": {"0": 1}}
        strategy = ScanStrategy(config)
        image = np.zeros((270, 480, 3), np.uint8)
        box = (100, 100, 200, 200)
        sample = (10, 8.5, 257, -30, 1)
        self.assertIsNone(strategy.prepare(11, image, sample, mission).floor(box))
        cv2.line(image, (50, 70), (430, 70), (255, 255, 255), 3)
        self.assertEqual(strategy.prepare(11, image, sample, mission).floor(box), 1)
        self.assertIsNone(strategy.prepare(15, image, sample, mission).floor(box))
        self.assertIsNone(strategy.prepare(11, image, sample, dict(mission, state="TRANSITION")).floor(box))
        self.assertIsNone(strategy.prepare(11, image, sample, dict(mission, direction="NORTH")).floor(box))
        config["api_floor_map"].clear()
        self.assertIsNone(strategy.prepare(11, image, sample, mission).floor(box))

    def test_engine_keeps_legacy_and_waits_for_valid_scan_observations(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import torch
        from ultralytics.engine.results import Boxes
        from team.pipeline import Engine
        from team.telemetry import osd_from_mapping

        image = np.zeros((270, 480, 3), np.uint8)
        cv2.line(image, (50, 70), (430, 70), (255, 255, 255), 3)
        rectangle = [[0, 0], [1, 0], [1, 1], [0, 1]]
        config = {"profiles": {"west": {"drone_floor": 2, "direction": "WEST",
                  "railing": rectangle, "railing_angle_deg": 0,
                  "zones": {"0": {"polygon": rectangle}}}}, "api_floor_map": {"0": 3}}
        mission = {"state": "ACTIVE", "drone_floor": 2, "direction": "WEST", "profile": "west"}
        sample = (10, 9, 257, -65, 1)
        pose = osd_from_mapping(10, {"alt_rel": 9, "attitude_head": 257, "gimbal_pitch": -65,
                                     "laser_distance": 9.93, "latitude": 13.804016, "longitude": 109.219216})
        boxes = Boxes(torch.tensor([[100, 100, 200, 200, 1, .9, 0],
                                    [130, 130, 160, 160, 2, .9, 1]]), image.shape[:2])
        with patch("ultralytics.YOLO") as yolo:
            yolo.return_value.track.return_value = [SimpleNamespace(
                boxes=boxes, names={0: "backpack", 1: "number_tag"})]
            for strategy, expected_floor in ((None, 1), (ScanStrategy(config), 3)):
                engine = Engine("unused", scan_strategy=strategy)
                if strategy:
                    draw = engine.process(15, image, pose, scan_sample=sample, mission=mission)
                    self.assertIn("UNKNOWN", draw[0][1])
                    self.assertFalse(engine.packets(0, closing=True))
                engine.process(11, image, pose, scan_sample=sample, mission=mission)
                engine.process(12, image, pose, scan_sample=sample, mission=mission)
                packet = engine.packets(0, closing=True)[0][1]
                self.assertEqual(packet["floor"], expected_floor)
                self.assertEqual(packet["direction"], "EAST")
