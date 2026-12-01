"""In-memory chat sessions.

Each session belongs to one user: a session id presented by a different user is treated as unknown and a
fresh session is created, so ids can't be used to read someone else's conversation. Sessions expire after a
TTL, the store is capped (least-recently-used evicted first) and each history keeps only the last N turns.

This is per-process memory: fine for one instance, but sessions are lost on restart and are not shared
between instances. Moving to Redis would be the scale-up path.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class Session:
    id: str
    user_id: str
    history: list[tuple[str, str]] = field(default_factory=list)
    last_used: float = 0.0


class SessionStore:
    def __init__(self, ttl_seconds: int = 3600, max_sessions: int = 500, max_turns: int = 20, clock=time.monotonic):
        self.ttl, self.max_sessions, self.max_turns, self._clock = ttl_seconds, max_sessions, max_turns, clock
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._sessions)

    def _purge(self, now: float) -> None:
        for sid in [sid for sid, s in self._sessions.items() if now - s.last_used > self.ttl]:
            del self._sessions[sid]

    def get_or_create(self, user_id: str, session_id: str | None) -> Session:
        with self._lock:
            now = self._clock()
            self._purge(now)
            s = self._sessions.get(session_id) if session_id else None
            if s is not None and s.user_id == user_id:
                s.last_used = now
                self._sessions.move_to_end(s.id)
                return s
            s = Session(id=uuid.uuid4().hex, user_id=user_id, last_used=now)
            self._sessions[s.id] = s
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)  # least recently used
            return s

    def append(self, session: Session, question: str, answer: str) -> None:
        with self._lock:
            session.history.append((question, answer))
            del session.history[: -self.max_turns]
            session.last_used = self._clock()

    def delete(self, user_id: str, session_id: str) -> bool:
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None or s.user_id != user_id:
                return False
            del self._sessions[session_id]
            return True
