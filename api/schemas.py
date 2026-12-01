"""Request/response models for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from buddy.orchestrator import Response

MAX_MESSAGE_CHARS = 5000  # hard payload cap; the input guardrail enforces the (smaller) product limit


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    session_id: str | None = Field(default=None, max_length=64)
    subject: str | None = Field(default=None, max_length=100)
    use_web: bool = False  # opt in to Tavily web search for this message


class SourceOut(BaseModel):
    location: str  # e.g. "rag_notes.txt, p.3"
    source: str
    page: int | None = None
    preview: str
    kind: str = "notes"  # notes | upload | web
    url: str | None = None  # set for web results


class UsageOut(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None


class QuotaOut(BaseModel):
    used: int
    limit: int
    remaining: int
    resets_in_seconds: int  # until 00:00 UTC


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    intent: str  # qa | quiz | summarize | out_of_scope | blocked
    found: bool  # False when the request was refused (not in the notes, out of scope, or blocked)
    sources: list[SourceOut]
    flags: list[str]  # guardrail reasons, if any
    request_id: str | None = None
    latency_ms: float | None = None
    timings_ms: dict[str, float] = {}
    usage: UsageOut = UsageOut()
    quota: QuotaOut | None = None
    web_enabled: bool = False  # web search was available for this message
    web_searches: int = 0  # searches actually sent to the web provider
    used_uploads: bool = False  # the user's uploaded files were searched


def to_chat_response(session_id: str, r: Response, quota=None) -> ChatResponse:
    t = r.trace or {}
    llm = t.get("llm", {})
    return ChatResponse(
        session_id=session_id,
        answer=r.text,
        intent=r.intent,
        found=r.found,
        sources=[
            SourceOut(
                location=p.location,
                source=p.source,
                page=None if p.page is None else p.page + 1,
                preview=" ".join(p.text.split())[:240],
                kind=p.kind,
                url=p.source if p.kind == "web" else None,
            )
            for p in r.sources
        ],
        flags=r.flags,
        request_id=t.get("request_id"),
        latency_ms=t.get("total_ms"),
        timings_ms=t.get("timings_ms", {}),
        usage=UsageOut(
            llm_calls=llm.get("calls", 0),
            input_tokens=llm.get("input_tokens", 0),
            output_tokens=llm.get("output_tokens", 0),
            cost_usd=llm.get("cost_usd"),
        ),
        quota=quota_out(quota),
        web_searches=r.web_searches,
        used_uploads=r.used_uploads,
    )


class UploadedFileOut(BaseModel):
    id: str
    name: str
    size_bytes: int
    pages: int
    chunks: int
    warnings: list[str] = []


class UploadListOut(BaseModel):
    files: list[UploadedFileOut]
    max_files: int
    max_mb: int
    ttl_minutes: int


def quota_out(q) -> QuotaOut | None:
    if q is None:
        return None
    return QuotaOut(used=q.used, limit=q.limit, remaining=q.remaining, resets_in_seconds=q.resets_in_seconds)
