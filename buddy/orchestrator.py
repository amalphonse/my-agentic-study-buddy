"""Orchestrator: route -> specialist agent -> response.

    user message -> router (intent) -> Q&A | Quiz | Summarizer agent -> Response
                                    -> out_of_scope: canned reply, no retrieval

`Conversation` is a thin stateful wrapper (history + reset) with the same `ask()` / `reset()`
interface as v1's StudyBuddy, so the CLI and the evaluation harness work with either.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from buddy.agents.base import AgentResult
from buddy.agents.specialists import run_qa, run_quiz, run_summarize
from buddy.config import Settings
from buddy.guardrails import Moderator, check_input, check_output
from buddy.observability import request_trace, span
from buddy.qa import NOT_FOUND
from buddy.retrieval import NotesRetriever, Passage
from buddy.router import RouteDecision, route
from buddy.tools import SearchSession
from buddy.websearch import WebSession

OUT_OF_SCOPE_REPLY = (
    "I can only help with your lecture notes. Try asking a question about them, "
    "\"quiz me on <topic>\", or \"summarize <topic>\"."
)
DEFAULT_QUIZ_QUESTIONS = 5


@dataclass
class Response:
    text: str
    intent: str = "qa"
    sources: list[Passage] = field(default_factory=list)
    route: RouteDecision | None = None
    steps: int = 0
    tool_calls: int = 0
    flags: list[str] = field(default_factory=list)  # guardrail reasons, e.g. "injection:reveal_prompt"
    trace: dict | None = None  # step timings, tokens and cost for this request (see observability.Trace.summary)
    web_searches: int = 0  # Tavily searches actually performed for this request
    used_uploads: bool = False  # the user's uploaded files were part of the search

    @property
    def found(self) -> bool:
        """False when the request was refused: out of scope, or the whole reply is the not-found message.

        A real answer that merely mentions a gap ("The notes do not cover: ...") still counts as found.
        """
        if self.intent in ("out_of_scope", "blocked"):
            return False
        return not self.text.strip().lower().startswith(NOT_FOUND.lower()[:40])


class Orchestrator:
    def __init__(
        self,
        retriever: NotesRetriever,
        router_llm,
        agent_llm,
        settings: Settings | None = None,
        moderator: Moderator | None = None,
        web=None,  # WebSearchClient or None (web search unavailable)
        uploads=None,  # UploadStore or None (uploads unavailable)
    ):
        self.web = web
        self.uploads = uploads
        self.moderator = moderator
        self.retriever = retriever
        self.router_llm = router_llm
        self.agent_llm = agent_llm
        self.settings = settings or Settings()

    def handle(
        self,
        message: str,
        history: list[tuple[str, str]] | None = None,
        subject: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        use_web: bool = False,
        web_quota=None,  # callable -> bool; consumes one unit of the user's daily web-search allowance
    ) -> Response:
        """Run one request inside a trace. `response.trace` carries step timings, tokens and cost."""
        with request_trace("chat", user_id=user_id, session_id=session_id) as trace:
            response = self._handle(message, history or [], subject, user_id, use_web, web_quota)
            trace.set(
                intent=response.intent,
                found=response.found,
                flags=response.flags,
                router_confidence=response.route.confidence if response.route else None,
                agent_steps=response.steps,
                tool_calls=response.tool_calls,
                sources=len(response.sources),
                web_searches=response.web_searches,
                used_uploads=response.used_uploads,
            )
            response.trace = trace.summary()
            return response

    def _handle(
        self, message: str, history: list[tuple[str, str]], subject: str | None, user_id=None, use_web=False, web_quota=None
    ) -> Response:
        with span("guardrail_in", "guardrail") as sp:
            guard = check_input(message, self.moderator, self.settings.max_input_chars)
            sp.set(allowed=guard.allowed, reason=guard.reason)
        if not guard.allowed:  # blocked before any routing, retrieval or agent call
            return Response(guard.reply, intent="blocked", flags=[guard.reason])
        message = guard.text

        with span("route", "chain") as sp:
            decision = route(self.router_llm, message, history)
            sp.set(intent=decision.intent, confidence=decision.confidence, fallback=decision.reason or None)

        if decision.intent == "out_of_scope":
            return Response(OUT_OF_SCOPE_REPLY, intent="out_of_scope", route=decision)

        # Only a subject the caller chose explicitly is used as a filter. The router's guess
        # (decision.subject) is informational: a guessed name that doesn't exactly match a stored
        # subject would silently filter out every note.
        # The user's own uploaded files are searched together with the shared notes.
        corpus = self.uploads.corpus_for(user_id) if (self.uploads is not None and user_id) else None
        search = SearchSession(self.retriever, subject=subject, corpus=corpus)
        kw = dict(max_steps=self.settings.max_agent_steps, history_turns=self.settings.history_turns)

        # Web search is opt-in per request, only for answers and summaries (a quiz must stay answerable from the notes).
        web = None
        if use_web and self.web is not None and decision.intent in ("qa", "summarize"):
            web = WebSession(self.web, corpus, web_quota, self.settings.web_calls_per_request)
        extra = (web,) if web else ()

        with span("agent", "agent", agent=decision.intent) as sp:
            if decision.intent == "quiz":
                n = min(max(decision.n or DEFAULT_QUIZ_QUESTIONS, 1), self.settings.quiz_max_questions)
                result = run_quiz(self.agent_llm, search, message, history, n=n, **kw)
            elif decision.intent == "summarize":
                result = run_summarize(self.agent_llm, search, message, history, extra_tools=extra, **kw)
            else:
                result = run_qa(self.agent_llm, search, message, history, extra_tools=extra, **kw)
            sp.set(
                steps=result.steps, tool_calls=result.tool_calls, passages=len(result.passages),
                web_searches=web.performed if web else 0, uploads=corpus is not None,
            )

        with span("guardrail_out", "guardrail") as sp:
            response = self._response(decision, result, self.settings.max_output_chars)
            response.web_searches = web.performed if web else 0
            response.used_uploads = corpus is not None
            sp.set(flags=response.flags)
        return response

    @staticmethod
    def _response(decision: RouteDecision, result: AgentResult, max_output_chars: int) -> Response:
        out = check_output(result.text, decision.intent, result.passages, max_output_chars)
        return Response(
            text=out.text,
            flags=out.flags,
            intent=decision.intent,
            sources=[] if out.replaced else result.passages,  # don't cite sources for a replaced answer
            route=decision,
            steps=result.steps,
            tool_calls=result.tool_calls,
        )


class Conversation:
    """Stateful session around an Orchestrator (same interface as v1's StudyBuddy)."""

    def __init__(self, orchestrator: Orchestrator, subject: str | None = None):
        self.orchestrator = orchestrator
        self.subject = subject
        self.history: list[tuple[str, str]] = []

    def ask(self, message: str) -> Response:
        response = self.orchestrator.handle(message, self.history, self.subject)
        if response.intent != "blocked":  # rejected input must not enter the model's context later
            self.history.append((message, response.text))
        return response

    def reset(self) -> None:
        self.history.clear()
