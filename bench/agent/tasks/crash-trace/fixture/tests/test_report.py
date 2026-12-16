import unittest
from datetime import datetime, timedelta, timezone

from report.parse import parse_line
from report.summarize import format_report, sessions


class TestReport(unittest.TestCase):
    def test_parse_with_offset(self):
        when, user, action = parse_line("2026-03-01T10:00:00+02:00 user=alice action=login")
        self.assertEqual(when, datetime(2026, 3, 1, 8, 0, tzinfo=timezone.utc))
        self.assertEqual((user, action), ("alice", "login"))

    def test_comments_and_blanks(self):
        self.assertIsNone(parse_line("# note"))
        self.assertIsNone(parse_line("   "))

    def test_one_session(self):
        t = datetime(2026, 1, 1, tzinfo=timezone.utc)
        totals = sessions([(t, "a", "login"), (t + timedelta(minutes=90), "a", "logout")])
        self.assertEqual(totals, {"a": 5400})

    def test_format(self):
        self.assertEqual(format_report({"b": 61, "a": 3600 * 10 + 5}), "a 10:00:05\nb 0:01:01")


if __name__ == "__main__":
    unittest.main()
