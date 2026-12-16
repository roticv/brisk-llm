import os
import subprocess
import sys
import unittest
from datetime import datetime, timedelta, timezone

from report.parse import parse_line
from report.summarize import sessions

UTC = timezone.utc


class Hidden(unittest.TestCase):
    def test_time_without_offset_is_utc(self):
        when, _, _ = parse_line("2026-03-01T08:00:00 user=bob action=login")
        self.assertEqual(when, datetime(2026, 3, 1, 8, 0, tzinfo=UTC))
        self.assertIsNotNone(when.tzinfo)
        self.assertEqual(when.utcoffset(), timedelta(0))

    def test_offsets_are_converted_to_utc(self):
        when, _, _ = parse_line("2026-03-01T13:00:00+01:00 user=carol action=logout")
        self.assertEqual(when.utcoffset(), timedelta(0))
        self.assertEqual(when.hour, 12)
        when, _, _ = parse_line("2026-03-01T09:30:00Z user=alice action=logout")
        self.assertEqual(when, datetime(2026, 3, 1, 9, 30, tzinfo=UTC))

    def test_events_out_of_order(self):
        t = datetime(2026, 1, 1, tzinfo=UTC)
        ev = [(t + timedelta(hours=2), "a", "logout"), (t, "a", "login")]
        self.assertEqual(sessions(ev), {"a": 7200})

    def test_stray_logout_relogin_and_open_session(self):
        t = datetime(2026, 1, 1, tzinfo=UTC)
        ev = [
            (t, "a", "logout"),
            (t + timedelta(minutes=1), "a", "login"),
            (t + timedelta(minutes=5), "a", "login"),
            (t + timedelta(minutes=6), "a", "logout"),
            (t + timedelta(minutes=7), "a", "logout"),
            (t + timedelta(minutes=8), "b", "login"),
        ]
        self.assertEqual(sessions(ev), {"a": 60})

    def test_sample_report(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.run([sys.executable, "-m", "report", "logs/sample.log"], cwd=root,
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout, "alice 2:15:30\nbob 1:15:00\ncarol 1:00:00\n")


if __name__ == "__main__":
    unittest.main()
