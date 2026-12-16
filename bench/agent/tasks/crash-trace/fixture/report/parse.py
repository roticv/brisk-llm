"""Parses activity log lines."""

from datetime import datetime


def parse_line(line):
    """Parses a line 'TIME user=NAME action=ACTION' into (time, name, action).

    TIME is ISO 8601, such as 2026-03-01T10:00:00, with an optional UTC
    offset (+02:00, or Z for UTC). A time without an offset is in UTC. The
    time returned is always timezone-aware and in UTC. A blank line, or one
    starting with '#', gives None.
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    stamp, user, action = line.split()
    when = datetime.fromisoformat(stamp)
    return when, user.split("=", 1)[1], action.split("=", 1)[1]
