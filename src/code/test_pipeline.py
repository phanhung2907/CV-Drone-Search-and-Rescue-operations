import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from fusion import Evidence, Ledger, winner
from vision import direction, number_from_text


class PipelineTests(unittest.TestCase):
    def test_distinct_frames_and_joint_agreement(self):
        key = ("chair_orange", 17, 3, "EAST")
        reads = [Evidence(key, (i, 0, 20, 20), SimpleNamespace(frame_id=i), .7 + .1*i)
                 for i in range(3)]
        self.assertIsNone(winner([reads[0]] * 3))
        self.assertIsNone(winner(reads[:2]))
        self.assertIs(winner(reads), reads[2])
        alternate = Evidence(("chair_orange", 17, 2, "EAST"), (0, 0, 20, 20),
                             SimpleNamespace(frame_id=3), 1)
        self.assertIsNone(winner([*reads, alternate, Evidence(alternate.key, alternate.box, SimpleNamespace(frame_id=4), 1)]))

    def test_rolling_limit_and_restart(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            path = Path(temp) / "ledger.sqlite"
            ledger = Ledger(path)
            for number in range(1, 31):
                self.assertEqual(ledger.reserve("round", number, 100, str(number)), "reserved")
            ledger.db.close()
            ledger = Ledger(path)
            try:
                self.assertEqual(ledger.reserve("round", 31, 130, "new"), "wait")
                self.assertEqual(ledger.reserve("round", 31, 160, "new"), "wait")
                self.assertEqual(ledger.reserve("round", 31, 161, "new"), "reserved")
                self.assertEqual(ledger.reserve("round", 1, 300, "other"), "duplicate")
                self.assertEqual(ledger.reserve("new-round", 1, 300, "newer"), "reserved")
            finally:
                ledger.db.close()

    def test_number_and_yaw(self):
        self.assertEqual(number_from_text("07"), 7)
        for text in ("00", "100", "O7", "text", "１"):
            self.assertIsNone(number_from_text(text))
        self.assertEqual(direction(-90, 0, 1), "WEST")
        self.assertEqual(direction(100, 10, 1), "EAST")
        self.assertIsNone(direction(45, 0, 1))


if __name__ == "__main__":
    unittest.main()

