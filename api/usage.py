"""Daily usage limits: protect the OpenAI bill.

Three independent ceilings, all per UTC day and all enforced BEFORE any LLM call:
  * per-user message cap          (DAILY_USER_CAP, default 30)
  * global message cap            (DAILY_GLOBAL_CAP, default 300)
  * global estimated-spend budget (DAILY_GLOBAL_BUDGET_USD, default $1.00)

Counters live in SQLite so they survive a process restart. The "check then increment" is one
BEGIN IMMEDIATE transaction, so concurrent requests can't both slip under a cap. Users are keyed by a salted
hash of their email, never the address itself.

A request is "reserved" (counted) up front and refunded if it fails with a server error or is turned away as busy,
so users aren't charged for requests that never produced an answer. After a successful request its estimated
cost is added to the day's spend. Spend is only known afterwards, so the budget can overshoot by the cost of the
requests that were in flight at the time (cents).

Caveat: on hosts with an ephemeral filesystem (Render's default) the database resets on every deploy/restart,
which also resets the counters. Mount a persistent disk and point USAGE_DB_PATH at it to avoid that.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

GLOBAL_KEY = "*"
KEEP_DAYS = 14


@dataclass(frozen=True)
class Reservation:
    day: str
    user_key: str


@dataclass(frozen=True)
class Quota:
    used: int
    limit: int
    resets_in_seconds: int

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)


@dataclass(frozen=True)
class Decision:
    allowed: bool
    quota: Quota
    reason: str | None = None  # None | "user_cap" | "global_cap" | "budget"
    reservation: Reservation | None = None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UsageStore:
    def __init__(self, path: str = ":memory:", clock=_utc_now):
        if path != ":memory:":
            Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._lock = threading.Lock()
        # autocommit mode; transactions are opened explicitly where atomicity matters
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS usage ("
            " day TEXT NOT NULL, key TEXT NOT NULL,"
            " requests INTEGER NOT NULL DEFAULT 0, cost_micro INTEGER NOT NULL DEFAULT 0,"
            " PRIMARY KEY (day, key))"
        )
        cutoff = (self._clock() - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
        self._db.execute("DELETE FROM usage WHERE day < ?", (cutoff,))

    # ------------------------------------------------------------------ helpers

    def _today(self) -> str:
        return self._clock().strftime("%Y-%m-%d")

    def _seconds_until_reset(self) -> int:
        now = self._clock()
        midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return max(1, int((midnight - now).total_seconds()))

    def _row(self, day: str, key: str) -> tuple[int, int]:
        r = self._db.execute("SELECT requests, cost_micro FROM usage WHERE day=? AND key=?", (day, key)).fetchone()
        return (r[0], r[1]) if r else (0, 0)

    # ------------------------------------------------------------------ API

    def consume(self, user_key: str, user_cap: int, global_cap: int, budget_usd: float) -> Decision:
        """Atomically check all ceilings and, if they allow it, count one request."""
        with self._lock:
            day = self._today()
            self._db.execute("BEGIN IMMEDIATE")
            try:
                used, _ = self._row(day, user_key)
                g_used, g_cost = self._row(day, GLOBAL_KEY)
                quota = Quota(used, user_cap, self._seconds_until_reset())
                reason = None
                if used >= user_cap:
                    reason = "user_cap"
                elif g_used >= global_cap:
                    reason = "global_cap"
                elif g_cost >= int(budget_usd * 1_000_000):
                    reason = "budget"
                if reason:
                    self._db.execute("ROLLBACK")
                    return Decision(False, quota, reason)
                for key in (user_key, GLOBAL_KEY):
                    self._db.execute(
                        "INSERT INTO usage (day, key, requests) VALUES (?, ?, 1) "
                        "ON CONFLICT (day, key) DO UPDATE SET requests = requests + 1",
                        (day, key),
                    )
                self._db.execute("COMMIT")
                return Decision(True, Quota(used + 1, user_cap, quota.resets_in_seconds), None, Reservation(day, user_key))
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def consume_counter(self, user_key: str, kind: str, user_cap: int, global_cap: int) -> bool:
        """Atomically count one unit of a secondary allowance (e.g. kind="web" for paid web searches).

        Stored in the same table under "<kind>:<user>" and "<kind>:*", so the usage report shows it too.
        Returns False, counting nothing, if the user's or the global daily cap is already reached.
        """
        with self._lock:
            day = self._today()
            ukey, gkey = f"{kind}:{user_key}", f"{kind}:{GLOBAL_KEY}"
            self._db.execute("BEGIN IMMEDIATE")
            try:
                if self._row(day, ukey)[0] >= user_cap or self._row(day, gkey)[0] >= global_cap:
                    self._db.execute("ROLLBACK")
                    return False
                for key in (ukey, gkey):
                    self._db.execute(
                        "INSERT INTO usage (day, key, requests) VALUES (?, ?, 1) "
                        "ON CONFLICT (day, key) DO UPDATE SET requests = requests + 1",
                        (day, key),
                    )
                self._db.execute("COMMIT")
                return True
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def refund(self, r: Reservation) -> None:
        """Undo one counted request (never below zero), e.g. after a server error."""
        with self._lock:
            for key in (r.user_key, GLOBAL_KEY):
                self._db.execute(
                    "UPDATE usage SET requests = MAX(0, requests - 1) WHERE day=? AND key=?", (r.day, key)
                )

    def add_cost(self, r: Reservation, usd: float | None) -> None:
        if not usd or usd <= 0:
            return
        micro = int(round(usd * 1_000_000))
        with self._lock:
            for key in (r.user_key, GLOBAL_KEY):
                self._db.execute(
                    "INSERT INTO usage (day, key, cost_micro) VALUES (?, ?, ?) "
                    "ON CONFLICT (day, key) DO UPDATE SET cost_micro = cost_micro + ?",
                    (r.day, key, micro, micro),
                )

    def status(self, user_key: str, user_cap: int) -> Quota:
        with self._lock:
            used, _ = self._row(self._today(), user_key)
            return Quota(used, user_cap, self._seconds_until_reset())

    def today_totals(self) -> dict:
        """Global usage for today (for logs and the usage report)."""
        with self._lock:
            requests, cost_micro = self._row(self._today(), GLOBAL_KEY)
            return {"day": self._today(), "requests": requests, "cost_usd": cost_micro / 1_000_000}

    def report(self, days: int = 7) -> list[tuple]:
        """Rows of (day, key, requests, cost_usd), newest first. Keys are user hashes, '*' is the global total."""
        with self._lock:
            cutoff = (self._clock() - timedelta(days=days)).strftime("%Y-%m-%d")
            rows = self._db.execute(
                "SELECT day, key, requests, cost_micro FROM usage WHERE day >= ? ORDER BY day DESC, key", (cutoff,)
            ).fetchall()
        return [(d, k, r, c / 1_000_000) for d, k, r, c in rows]

    def close(self) -> None:
        self._db.close()


def limit_message(decision: Decision) -> str:
    hours, rem = divmod(decision.quota.resets_in_seconds, 3600)
    when = f"{hours}h {rem // 60}m" if hours else f"{max(1, rem // 60)}m"
    if decision.reason == "user_cap":
        return f"You've used all {decision.quota.limit} messages for today. The limit resets in about {when} (00:00 UTC)."
    return "The demo has reached its daily capacity. Please try again tomorrow."
