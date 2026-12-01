"""Observability: per-request traces with step timings, token usage and estimated cost.

Two layers, so nothing depends on an external account:

1. LOCAL (always on): every request gets a `Trace` (a tree of timed spans plus LLM token counts). It is
   returned on the response (`response.trace`), printed by `--timings`, aggregated by the evaluation, and
   logged as one structured line per request.
2. LANGFUSE (optional, only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set): the same spans and
   LLM generations are exported so they can be browsed as traces. Every Langfuse call is wrapped, so an
   outage or SDK error can never break a request.

Privacy: spans carry structure only (names, durations, counts). Prompt/answer text is exported to
Langfuse only when LANGFUSE_CAPTURE_CONTENT=on. Users are identified by a salted hash, never the raw email.
Logs never contain message text or secrets.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

log = logging.getLogger("buddy.obs")

# USD per 1M tokens as (input, output). ESTIMATES from the provider's published price list at the time of
# writing: check current pricing before quoting these numbers. Unknown models report no cost.
PRICES_PER_M_TOKENS: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
}

_trace_var: ContextVar["Trace | None"] = ContextVar("buddy_trace", default=None)
_tracer: "Tracer | None" = None


def estimate_cost(model: str | None, input_tokens: int, output_tokens: int) -> float | None:
    for name, (p_in, p_out) in PRICES_PER_M_TOKENS.items():
        if model and model.startswith(name):
            return (input_tokens * p_in + output_tokens * p_out) / 1_000_000
    return None


def hash_user(user_id: str | None) -> str | None:
    """Stable, salted, truncated hash so traces can be grouped per user without storing the email."""
    if not user_id:
        return None
    salt = os.getenv("OBS_HASH_SALT") or os.getenv("SECRET_KEY") or "study-buddy"
    return hashlib.sha256(f"{salt}:{user_id.strip().lower()}".encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- trace

@dataclass
class SpanRecord:
    name: str
    depth: int
    start_ms: float
    duration_ms: float = 0.0
    attrs: dict = field(default_factory=dict)
    error: str | None = None


class Trace:
    def __init__(self, name: str, user_hash: str | None = None, session_id: str | None = None):
        self.name = name
        self.request_id = uuid.uuid4().hex[:16]
        self.user_hash = user_hash
        self.session_id = session_id
        self.attrs: dict[str, Any] = {}
        self.spans: list[SpanRecord] = []
        self.langfuse_trace_id: str | None = None
        self._t0 = time.perf_counter()
        self._depth = 0
        self._llm: list[dict] = []

    def set(self, **attrs) -> None:
        self.attrs.update(attrs)

    def _now_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    def _open(self, name: str, attrs: dict) -> SpanRecord:
        rec = SpanRecord(name, self._depth, self._now_ms(), attrs=dict(attrs))
        self.spans.append(rec)
        self._depth += 1
        return rec

    def _close(self, rec: SpanRecord) -> None:
        rec.duration_ms = self._now_ms() - rec.start_ms
        self._depth = max(0, self._depth - 1)

    def add_llm_call(self, model: str | None, input_tokens: int, output_tokens: int, duration_ms: float) -> None:
        self._llm.append({"model": model, "in": input_tokens, "out": output_tokens, "ms": duration_ms})
        end = self._now_ms()
        self.spans.append(
            SpanRecord("llm", self._depth, max(0.0, end - duration_ms), duration_ms, {"model": model, "in": input_tokens, "out": output_tokens})
        )

    def summary(self) -> dict:
        timings: dict[str, float] = {}
        for s in self.spans:
            timings[s.name] = timings.get(s.name, 0.0) + s.duration_ms
        tin = sum(c["in"] for c in self._llm)
        tout = sum(c["out"] for c in self._llm)
        costs = [estimate_cost(c["model"], c["in"], c["out"]) for c in self._llm]
        return {
            "request_id": self.request_id,
            "langfuse_trace_id": self.langfuse_trace_id,
            "total_ms": round(self._now_ms(), 1),
            # Spans nest (e.g. 'llm' happens inside 'route'), so these sums overlap and don't add up to total_ms.
            "timings_ms": {k: round(v, 1) for k, v in timings.items()},
            "llm": {
                "calls": len(self._llm),
                "input_tokens": tin,
                "output_tokens": tout,
                "cost_usd": round(sum(costs), 6) if self._llm and all(c is not None for c in costs) else None,
            },
            "spans": [
                {"name": s.name, "depth": s.depth, "start_ms": round(s.start_ms, 1), "ms": round(s.duration_ms, 1),
                 "attrs": _jsonable(s.attrs), **({"error": s.error} if s.error else {})}
                for s in self.spans
            ],
        }


def current_trace() -> Trace | None:
    return _trace_var.get()


def _jsonable(obj: Any) -> Any:
    try:
        json.dumps(obj)
        return obj
    except TypeError:
        return json.loads(json.dumps(obj, default=str))


def _safe(fn, *args, **kwargs):
    """Call into Langfuse without ever letting its errors reach the request."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        log.debug("langfuse call failed: %s", type(e).__name__)
        return None


# ---------------------------------------------------------------------------- tracer

class Tracer:
    """Thin wrapper over a Langfuse client (or None when Langfuse is not configured)."""

    def __init__(self, client=None, capture_content: bool = False, propagate=None):
        self.client = client
        self.capture_content = capture_content
        self._propagate = propagate  # langfuse.propagate_attributes, injectable for tests

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def observation(self, name: str, kind: str = "span"):
        return self.client.start_as_current_observation(name=name, as_type=kind)

    def start_generation(self, model: str | None, input=None):
        return _safe(
            self.client.start_observation,
            name="llm", as_type="generation", model=model, input=input if self.capture_content else None,
        )


def configure(settings=None) -> Tracer:
    """Create the global tracer. Safe to call repeatedly; Langfuse is used only if both keys are set."""
    global _tracer
    capture = bool(getattr(settings, "langfuse_capture_content", False))
    client = None
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        try:
            from langfuse import Langfuse, propagate_attributes

            client = Langfuse(environment=os.getenv("LANGFUSE_ENVIRONMENT", "development"))
            _tracer = Tracer(client, capture, propagate_attributes)
            log.info("langfuse tracing enabled (capture_content=%s)", capture)
            return _tracer
        except Exception as e:
            log.warning("langfuse disabled: %s", type(e).__name__)
    _tracer = Tracer(None, capture)
    return _tracer


def shutdown() -> None:
    """Flush buffered Langfuse data. Call on app shutdown (and at the end of short-lived scripts)."""
    if _tracer is not None and _tracer.enabled:
        _safe(_tracer.client.flush)


# ---------------------------------------------------------------------------- spans

class SpanHandle:
    def __init__(self, rec: SpanRecord | None):
        self.rec = rec

    def set(self, **attrs) -> None:
        if self.rec is not None:
            self.rec.attrs.update(attrs)


_NULL = SpanHandle(None)


@contextlib.contextmanager
def request_trace(name: str = "request", *, user_id: str | None = None, session_id: str | None = None):
    """Start a trace for one request (or join the one already active). Logs a structured summary on exit."""
    existing = _trace_var.get()
    if existing is not None:
        yield existing
        return

    trace = Trace(name, hash_user(user_id), session_id)
    token = _trace_var.set(trace)
    stack = contextlib.ExitStack()
    tracer = _tracer
    try:
        if tracer is not None and tracer.enabled:
            try:
                if tracer._propagate is not None:
                    stack.enter_context(
                        tracer._propagate(user_id=trace.user_hash, session_id=session_id, trace_name=name)
                    )
                stack.enter_context(tracer.observation(name, "span"))
                trace.langfuse_trace_id = _safe(tracer.client.get_current_trace_id)
            except Exception as e:
                log.debug("langfuse request span failed: %s", type(e).__name__)
        try:
            yield trace
        except BaseException as e:
            trace.set(error=type(e).__name__)
            raise
    finally:
        _safe(stack.close)
        _log_request(trace)  # while the trace is still current, so the log line carries its request_id
        _trace_var.reset(token)


@contextlib.contextmanager
def span(name: str, kind: str = "span", **attrs):
    """Time a step. A no-op unless a request trace is active, so library code can call it freely.

    kind is the Langfuse observation type: span, guardrail, retriever, tool, agent, chain.
    """
    trace = _trace_var.get()
    if trace is None:
        yield _NULL
        return
    rec = trace._open(name, attrs)
    handle = SpanHandle(rec)
    stack = contextlib.ExitStack()
    lf = None
    tracer = _tracer
    if tracer is not None and tracer.enabled:
        lf = _safe(lambda: stack.enter_context(tracer.observation(name, kind)))
    try:
        yield handle
    except BaseException as e:
        rec.error = type(e).__name__
        raise
    finally:
        trace._close(rec)
        if lf is not None:
            extra = {"level": "ERROR", "status_message": rec.error} if rec.error else {}
            _safe(lf.update, metadata=_jsonable(rec.attrs), **extra)
        _safe(stack.close)


# ----------------------------------------------------------------- LLM usage + generations

class ObservabilityCallback(BaseCallbackHandler):
    """Attach to every LLM (via `callbacks=`). Records tokens, latency and cost on the active trace and,
    if Langfuse is on, emits one 'generation' per model call."""

    raise_error = False  # instrumentation must never break an LLM call

    def __init__(self):
        self._runs: dict[Any, tuple[float, Any, str | None]] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        if _trace_var.get() is None:
            return
        params = kwargs.get("invocation_params") or {}
        model = params.get("model_name") or params.get("model")
        gen = None
        tracer = _tracer
        if tracer is not None and tracer.enabled:
            text = None
            if tracer.capture_content:
                text = [[getattr(m, "content", str(m)) for m in batch] for batch in messages]
            gen = tracer.start_generation(model, text)
        self._runs[run_id] = (time.perf_counter(), gen, model)

    def on_llm_end(self, response, *, run_id, **kwargs):
        started = self._runs.pop(run_id, None)
        trace = _trace_var.get()
        if started is None or trace is None:
            return
        t0, gen, model = started
        tin, tout = _token_counts(response)
        model = (getattr(response, "llm_output", None) or {}).get("model_name") or model
        trace.add_llm_call(model, tin, tout, (time.perf_counter() - t0) * 1000)
        if gen is not None:
            out = None
            if _tracer is not None and _tracer.capture_content:
                out = _safe(lambda: response.generations[0][0].text)
            _safe(gen.update, model=model, output=out, usage_details={"input": tin, "output": tout})
            _safe(gen.end)

    def on_llm_error(self, error, *, run_id, **kwargs):
        started = self._runs.pop(run_id, None)
        if started and started[1] is not None:
            _safe(started[1].update, level="ERROR", status_message=type(error).__name__)
            _safe(started[1].end)


def _token_counts(response) -> tuple[int, int]:
    try:
        meta = getattr(response.generations[0][0].message, "usage_metadata", None)
        if meta:
            return int(meta.get("input_tokens", 0)), int(meta.get("output_tokens", 0))
    except Exception:
        pass
    usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
    return int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


# ---------------------------------------------------------------------------- logging

class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        t = _trace_var.get()
        record.request_id = t.request_id if t else None
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", None),
        }
        payload.update(getattr(record, "obs", {}))
        return json.dumps(payload, default=str)


def setup_logging(json_logs: bool = False, level: str = "WARNING") -> None:
    """Configure the 'buddy' loggers (idempotent). JSON lines for servers, plain text for the CLI."""
    logger = logging.getLogger("buddy")
    for h in [h for h in logger.handlers if getattr(h, "_buddy", False)]:
        logger.removeHandler(h)
    handler = logging.StreamHandler()
    handler._buddy = True  # type: ignore[attr-defined]
    handler.addFilter(_RequestIdFilter())
    handler.setFormatter(JsonFormatter() if json_logs else logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.WARNING))
    logger.propagate = False


def _log_request(trace: Trace) -> None:
    s = trace.summary()
    fields = {
        "event": "request",
        "total_ms": s["total_ms"],
        "llm_calls": s["llm"]["calls"],
        "input_tokens": s["llm"]["input_tokens"],
        "output_tokens": s["llm"]["output_tokens"],
        "cost_usd": s["llm"]["cost_usd"],
        "user": trace.user_hash,
        "session": trace.session_id,
        "langfuse_trace_id": trace.langfuse_trace_id,
        **trace.attrs,
    }
    log.info("request done in %.0f ms", s["total_ms"], extra={"obs": _jsonable(fields)})


def format_timings(summary: dict | None) -> str:
    """One-line human summary for the CLI (--timings)."""
    if not summary:
        return ""
    t, llm = summary["timings_ms"], summary["llm"]
    parts = [f"total {summary['total_ms'] / 1000:.1f}s"]
    for key, label in [("guardrail_in", "guard"), ("route", "route"), ("retrieve", "retrieve"), ("rerank", "rerank"), ("agent", "agent")]:
        if key in t:
            parts.append(f"{label} {t[key] / 1000:.1f}s")
    parts.append(f"{llm['calls']} LLM calls, {llm['input_tokens']:,} in / {llm['output_tokens']:,} out tokens")
    if llm["cost_usd"] is not None:
        parts.append(f"~${llm['cost_usd']:.4f}")
    return "  [" + " | ".join(parts) + "]"
