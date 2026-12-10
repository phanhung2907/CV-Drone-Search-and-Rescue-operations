import unittest

from team.telemetry import TelemetryBuffer, pa2_telemetry


class Pa2TelemetryTests(unittest.TestCase):
    def setUp(self):
        self.status = {
            "state": "RUNNING",
            "telemetry": {
                "type": "telemetry", "source": "drc_10hz",
                "t_device": 1793985420100, "t_server": 1793985420120,
                "lat": 10.841234, "lon": 106.809876, "alt_rel": 8.45, "yaw": 88.5,
                "speed_x": 0.05, "speed_y": 0.02, "speed_z": 0,
                "gimbal_pitch": -15.2, "gimbal_yaw": 1.4, "gimbal_roll": 0,
                "zoom_factor": 2.0, "rtk_fixed": False,
            },
        }

    def test_official_payload_feeds_both_strategies_on_server_clock(self):
        pose, scan = pa2_telemetry(self.status)
        self.assertEqual((pose.lat, pose.lon), (10.841234, 106.809876))
        self.assertEqual((pose.height, pose.head, pose.g_pitch, pose.zoom), (8.45, 88.5, -15.2, 2.0))
        self.assertAlmostEqual(pose.g_yaw, 89.9)
        self.assertIs(pose.rtk_fixed, False)
        self.assertIsNone(pose.laser_dist)
        self.assertEqual(scan, (1793985420.12, 8.45, 88.5, -15.2, 2.0))
        self.assertEqual(pose.t, scan[0])

    def test_missing_optional_fields_and_no_stale_pose(self):
        self.status["telemetry"]["source"] = "osd_0.5hz"
        del self.status["telemetry"]["lat"]
        del self.status["telemetry"]["lon"]
        pose, _ = pa2_telemetry(self.status)
        buffer = TelemetryBuffer([pose])
        self.assertFalse(pose.lat or pose.lon)
        self.assertIsNotNone(buffer.pose_at(pose.t + 2))
        self.assertIsNone(buffer.pose_at(pose.t + 4))
        del self.status["telemetry"]["alt_rel"]
        pose, scan = pa2_telemetry(self.status)
        self.assertIsNone(pose)
        self.assertIsNone(scan[1])

    def test_missing_payload_or_timestamp_is_unusable(self):
        self.assertEqual(pa2_telemetry({"telemetry": None}), (None, None))
        del self.status["telemetry"]["t_server"]
        self.assertEqual(pa2_telemetry(self.status), (None, None))
