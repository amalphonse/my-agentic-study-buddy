"""Baseline evaluation: score the Study Buddy against a question set.

Each question is asked in a fresh session. Three checks:

  retrieval_hit  answerable questions: an expected keyword appears in the retrieved passages
  answer_hit     answerable questions: an expected keyword appears in the answer
  refused        unanswerable questions: the buddy says it couldn't find it in the notes

Keyword matching is crude but cheap and repeatable, which is what a v1-vs-v2
comparison needs. Swap in an LLM judge or RAGAS later if you want finer scores.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class EvalCase:
    question: str
    answerable: bool = True
    expected_keywords: list[str] = field(default_factory=list)
    subject: str | None = None


@dataclass
class EvalResult:
    question: str
    answerable: bool
    answer: str
    sources: list[str]
    retrieval_hit: bool | None
    answer_hit: bool | None
    refused: bool | None
    seconds: float
    trace: dict | None = None  # step timings + tokens + cost (v2 pipelines only)


def load_cases(path: str | Path) -> list[EvalCase]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in data]


def _contains_any(text: str, keywords: list[str]) -> bool:
    text = text.lower()
    return any(k.lower() in text for k in keywords)


def run_case(buddy, case: EvalCase) -> EvalResult:
    buddy.reset()
    start = time.perf_counter()
    answer = buddy.ask(case.question)
    elapsed = time.perf_counter() - start
    retrieved = " ".join(p.text for p in answer.sources)

    if case.answerable:
        retrieval_hit = _contains_any(retrieved, case.expected_keywords)
        answer_hit = answer.found and _contains_any(answer.text, case.expected_keywords)
        refused = None
    else:
        retrieval_hit = answer_hit = None
        refused = not answer.found

    return EvalResult(
        question=case.question,
        answerable=case.answerable,
        answer=answer.text,
        sources=[p.location for p in answer.sources],
        retrieval_hit=retrieval_hit,
        answer_hit=answer_hit,
        refused=refused,
        seconds=round(elapsed, 2),
        trace=getattr(answer, "trace", None),
    )


def _rate(values: list[bool | None]) -> float | None:
    """Fraction of True among the values that were actually scored (None = not applicable)."""
    scored = [v for v in values if v is not None]
    return round(sum(scored) / len(scored), 3) if scored else None


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def trace_summary(results: list[EvalResult]) -> dict:
    """Average cost and latency breakdown over the requests that carry a trace (empty for v1)."""
    traces = [r.trace for r in results if r.trace]
    if not traces:
        return {}
    steps: dict[str, list[float]] = {}
    for t in traces:
        for name, ms in t["timings_ms"].items():
            steps.setdefault(name, []).append(ms)
    costs = [t["llm"]["cost_usd"] for t in traces if t["llm"]["cost_usd"] is not None]
    return {
        "avg_llm_calls": _mean([t["llm"]["calls"] for t in traces]),
        "avg_input_tokens": _mean([t["llm"]["input_tokens"] for t in traces]),
        "avg_output_tokens": _mean([t["llm"]["output_tokens"] for t in traces]),
        "avg_cost_usd": _mean(costs),
        # Averaged over the requests that ran the step; steps nest, so these overlap and don't sum to total.
        "avg_step_ms": {k: round(sum(v) / len(v)) for k, v in sorted(steps.items())},
    }


def summarize(results: list[EvalResult]) -> dict:
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    return {
        "questions": len(results),
        "retrieval_hit_rate": _rate([r.retrieval_hit for r in answerable]),
        "answer_hit_rate": _rate([r.answer_hit for r in answerable]),
        "refusal_rate": _rate([r.refused for r in unanswerable]),
        "avg_seconds": round(sum(r.seconds for r in results) / len(results), 2) if results else None,
        **trace_summary(results),
    }


def evaluate(buddy, cases: list[EvalCase]) -> tuple[dict, list[EvalResult]]:
    results = []
    for i, case in enumerate(cases, 1):
        r = run_case(buddy, case)
        if r.answerable:
            mark = f"retrieval={'Y' if r.retrieval_hit else 'N'} answer={'Y' if r.answer_hit else 'N'}"
        else:
            mark = f"refused={'Y' if r.refused else 'N'}"
        print(f"  [{i}/{len(cases)}] {mark}  {case.question}")
        results.append(r)
    return summarize(results), results


# Only these settings are written into a report. An explicit allowlist (not "everything in Settings") so that
# secrets and personal data added to Settings later (SECRET_KEY, allowed emails, client ids, ...) can never end up
# in a results file that gets committed.
REPORT_SETTING_KEYS = (
    "embeddings", "llm_model", "router_model", "k", "chunk_size", "chunk_overlap",
    "retrieval", "rrf_k", "fused_k", "candidates_k", "reranker", "rerank_top_n", "min_rerank_score",
    "reranker_model", "max_agent_steps", "history_turns", "quiz_max_questions",
    "router_max_tokens", "agent_max_tokens", "moderation",
)
_SENSITIVE_WORDS = ("secret", "key", "token", "password", "email", "client_id", "credential")


def report_settings(settings) -> dict:
    """The non-sensitive subset of Settings to record alongside results."""
    return {k: getattr(settings, k) for k in REPORT_SETTING_KEYS if hasattr(settings, k)}


def _scrub(value, name: str = ""):
    """Defence in depth: drop anything that looks like a secret, whatever the caller passed in."""
    if isinstance(value, dict):
        return {k: _scrub(v, k) for k, v in value.items() if not any(w in k.lower() for w in _SENSITIVE_WORDS)}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_scrub(v) for v in value]
    return value


def save_report(path: str | Path, summary: dict, results: list[EvalResult], settings: dict) -> None:
    report = _scrub({"settings": settings, "summary": summary, "results": [asdict(r) for r in results]})
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")
