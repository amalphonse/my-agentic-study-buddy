#!/usr/bin/env python3
"""Print recent usage from the SQLite counters (requests and estimated spend per day).

    python scripts/usage_report.py            # last 7 days, using USAGE_DB_PATH or ./usage.db
    python scripts/usage_report.py --days 30 --db /var/data/usage.db

Rows with key '*' are the global totals; other keys are salted user hashes (no email addresses are stored).
Run from the my-study-buddy/ folder.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.usage import GLOBAL_KEY, UsageStore  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--db", default=os.getenv("USAGE_DB_PATH", "./usage.db"))
    args = p.parse_args()
    if not Path(args.db).exists():
        sys.exit(f"No usage database at {args.db}")
    rows = UsageStore(args.db).report(args.days)
    print(f"{'day':<12}{'who':<20}{'requests':>9}{'est. cost':>12}")
    for day, key, requests, cost in rows:
        who = "ALL USERS" if key == GLOBAL_KEY else key
        print(f"{day:<12}{who:<20}{requests:>9}{'$' + format(cost, '.4f'):>12}")


if __name__ == "__main__":
    main()
