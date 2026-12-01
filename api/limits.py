"""Small in-memory rate limiter (sliding window per key).

Used for sign-in attempts per client IP. Per-process memory, so with several instances each enforces its own
window; that is fine for a single-instance demo. The per-user daily message cap and the global budget (which
need to survive restarts) are a separate, persistent mechanism.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, max_events: int, window_seconds: float, clock=time.monotonic):
        self.max_events, self.window, self._clock = max_events, window_seconds, clock
        self._events: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        """Record an attempt and return True if it is within the limit."""
        now = self._clock()
        with self._lock:
            q = self._events[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.max_events:
                return False
            q.append(now)
            if len(self._events) > 10_000:  # bound memory against many distinct keys
                for k in [k for k, v in self._events.items() if not v or now - v[-1] > self.window]:
                    del self._events[k]
            return True
