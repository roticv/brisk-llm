"""python3 -m report LOGFILE: each user's total session time, longest first."""

import sys

from .parse import parse_line
from .summarize import format_report, sessions


def main(argv):
    if len(argv) != 2:
        print("usage: python3 -m report LOGFILE", file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as f:
        events = [e for e in map(parse_line, f) if e is not None]
    print(format_report(sessions(events)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
