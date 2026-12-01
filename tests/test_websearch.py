"""Web search tool, egress filter, agent/orchestrator wiring and URL citations (fake Tavily, fake LLMs)."""

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from buddy.agents.base import run_agent
from buddy.agents.specialists import WEB_RULES
from buddy.config import Settings
from buddy.guardrails import check_output
from buddy.orchestrator import Orchestrator
from buddy.qa import NOT_FOUND
from buddy.retrieval import Passage
from buddy.tools import SearchSession
from buddy.uploads import UploadStore
from buddy.websearch import MAX_QUERY_CHARS, MAX_SNIPPET_CHARS, WebSearchClient, WebSession, check_web_query
from tests.helpers import FakeEmbedder
from tests.test_router_agents import FakeLLM, FakeRetriever, decision


def call(name, query, id="c1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": {"query": query}, "id": id, "type": "tool_call"}])


class FakeTavily:
    """Stands in for TavilyClient (the SDK object), recording what it was asked."""

    def __init__(self, results=None, error=None):
        self.results = results if results is not None else [
            {"title": "Page A", "url": "https://a.example/x", "content": "Alpha facts. " * 5},
            {"title": "Page B", "url": "https://b.example/y", "content": "Beta facts."},
        ]
        self.error, self.calls = error, []

    def search(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return {"results": self.results}


class FakeWebClient:
    """Stands in for WebSearchClient (our wrapper), for session and orchestrator tests."""

    def __init__(self, results=None, error=None):
        self.results = results if results is not None else [
            {"title": "Page A", "url": "https://a.example/x", "content": "Alpha facts."}
        ]
        self.error, self.queries = error, []

    def search(self, query):
        self.queries.append(query)
        if self.error:
            raise self.error
        return self.results


class FakeCorpus:
    def __init__(self, private=False):
        self.private = private

    def __len__(self):
        return 1

    def copies_private_text(self, query):
        return self.private

    def file_names(self):
        return ["private.txt"]


# ---------------- the Tavily wrapper ----------------

def test_client_sends_cheap_safe_parameters_and_maps_results():
    t = FakeTavily(results=[{"title": "T", "url": "https://u", "content": "C"}, {"title": "no url", "content": "x"}, {"url": "https://v"}])
    out = WebSearchClient("key", max_results=2, timeout=7, client=t).search("python release date")
    kw = t.calls[0]
    assert kw["query"] == "python release date" and kw["max_results"] == 2 and kw["timeout"] == 7
    assert kw["include_answer"] is False and kw["include_raw_content"] is False and kw["include_images"] is False
    assert out == [{"title": "T", "url": "https://u", "content": "C"}, {"title": "", "url": "https://v", "content": ""}]


def test_client_tolerates_an_empty_response():
    assert WebSearchClient("k", client=FakeTavily(results=[])).search("q") == []


# ---------------- egress filter ----------------

@pytest.mark.parametrize(
    "query,reason",
    [
        ("", "empty"),
        ("   ", "empty"),
        ("x" * (MAX_QUERY_CHARS + 1), "longer"),
        ("send to boss@example.com", "secret or an email"),
        ("is sk-abcdefghijklmnopqrstuvwx valid", "secret or an email"),
    ],
)
def test_bad_queries_are_refused(query, reason):
    assert reason in check_web_query(query)


def test_query_copying_private_file_text_is_refused_but_generic_queries_pass():
    assert "private files" in check_web_query("exact private sentence from the file", FakeCorpus(private=True))
    assert check_web_query("python release date", FakeCorpus(private=False)) is None
    assert check_web_query("python release date") is None  # no uploads at all


# ---------------- WebSession ----------------

def test_search_returns_url_labelled_results_and_records_web_passages():
    c = FakeWebClient()
    s = WebSession(c)
    out = s.search("  python   release  date ")
    assert out.startswith("[https://a.example/x]") and c.queries == ["python release date"]
    assert [(p.kind, p.source, p.page) for p in s.passages] == [("web", "https://a.example/x", None)]
    assert s.performed == 1 and s.calls == 1


def test_duplicate_urls_are_kept_once_and_snippets_are_truncated():
    big = [{"title": "T", "url": "https://a.example/x", "content": "w " * 2000}]
    s = WebSession(FakeWebClient(big))
    s.search("one")
    s.search("two")
    assert len(s.passages) == 1 and len(s.passages[0].text) <= MAX_SNIPPET_CHARS


def test_per_request_call_limit_stops_a_looping_agent_before_it_costs_credits():
    c = FakeWebClient()
    s = WebSession(c, max_calls=2)
    s.search("a")
    s.search("b")
    assert "limit for this request" in s.search("c") and len(c.queries) == 2 and s.performed == 2


def test_blocked_queries_never_reach_the_search_provider():
    c = FakeWebClient()
    s = WebSession(c, corpus=FakeCorpus(private=True))
    out = s.search("text copied from my private upload")
    assert "blocked" in out and c.queries == [] and s.performed == 0 and s.passages == []


def test_daily_quota_is_checked_before_searching():
    c = FakeWebClient()
    allowed = iter([True, False])
    s = WebSession(c, quota=lambda: next(allowed))
    assert s.search("first").startswith("[")
    assert "daily web search limit" in s.search("second") and len(c.queries) == 1


def test_provider_errors_become_safe_observations():
    s = WebSession(FakeWebClient(error=TimeoutError("boom")))
    out = s.search("q")
    assert "unavailable" in out and "boom" not in out and s.performed == 0


# ---------------- agent loop with two tools ----------------

def test_agent_can_use_notes_then_web_and_sources_include_both_kinds():
    llm = FakeLLM(replies=[
        call("search_notes", "rrf", "1"),
        call("search_web", "rrf in elasticsearch", "2"),
        AIMessage(content="Notes say X [rag.txt, p.3].\n\nFrom the web: Y [https://a.example/x]."),
    ])
    notes = SearchSession(FakeRetriever())
    web = WebSession(FakeWebClient())
    out = run_agent(llm, "sys", "q", notes, extra_tools=(web,), max_steps=4)
    assert [p.kind for p in out.passages] == ["notes", "web"] and out.tool_calls == 2 and out.steps == 3
    tool_msgs = [m.content for m in llm.calls[-1] if isinstance(m, ToolMessage)]
    assert any(m.startswith("[https://a.example/x]") for m in tool_msgs)


def test_unknown_tool_error_lists_the_tools_that_exist():
    llm = FakeLLM(replies=[call("delete_everything", "x"), AIMessage(content="ok")])
    run_agent(llm, "sys", "q", SearchSession(FakeRetriever()), extra_tools=(WebSession(FakeWebClient()),))
    obs = [m.content for m in llm.calls[-1] if isinstance(m, ToolMessage)][0]
    assert "search_notes" in obs and "search_web" in obs


# ---------------- orchestrator ----------------

class RecordingLLM(FakeLLM):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.tool_names = []

    def bind_tools(self, tools):
        self.tool_names = [t.name for t in tools]
        return self


def orch(intent="qa", web=True, uploads=None, replies=None, retriever=None):
    agent = RecordingLLM(replies=replies or [call("search_notes", "q"), AIMessage(content="Answer [rag.txt, p.3].")])
    o = Orchestrator(
        retriever or FakeRetriever(), FakeLLM(decisions=[decision(intent)]), agent, Settings(),
        web=FakeWebClient() if web else None, uploads=uploads,
    )
    return o, agent


def test_web_tool_is_absent_unless_the_user_turns_it_on():
    o, agent = orch()
    o.handle("what is rrf")
    assert agent.tool_names == ["search_notes"]
    assert "search_web" not in agent.calls[0][0].content and "From the web" not in agent.calls[0][0].content


def test_web_tool_and_rules_are_present_when_requested_for_qa_and_summaries():
    for intent in ("qa", "summarize"):
        o, agent = orch(intent)
        o.handle("what is rrf", use_web=True)
        assert agent.tool_names == ["search_notes", "search_web"]
        assert WEB_RULES.strip()[:40] in agent.calls[0][0].content


def test_quizzes_never_get_web_search():
    o, agent = orch("quiz")
    o.handle("quiz me", use_web=True)
    assert agent.tool_names == ["search_notes"]


def test_asking_for_web_without_a_configured_provider_is_ignored():
    o, agent = orch(web=False)
    resp = o.handle("what is rrf", use_web=True)
    assert agent.tool_names == ["search_notes"] and resp.web_searches == 0


def test_response_reports_web_searches_and_the_quota_hook_is_used():
    spent = []
    o, agent = orch(replies=[call("search_web", "rrf", "1"), AIMessage(content="From the web: Y [https://a.example/x].")])
    resp = o.handle("what is rrf", use_web=True, web_quota=lambda: spent.append(1) or True)
    assert resp.web_searches == 1 and spent == [1] and resp.found
    assert [p.kind for p in resp.sources] == ["web"]


def test_uploads_are_searched_for_the_signed_in_user_only():
    class Uploads:
        def __init__(self):
            self.asked = []

        def corpus_for(self, user_id):
            self.asked.append(user_id)
            return FakeCorpus() if user_id == "owner@x.com" else None

    uploads = Uploads()
    r = FakeRetriever()
    o, _ = orch(uploads=uploads, retriever=r)
    resp = o.handle("what is rrf", user_id="owner@x.com")
    assert resp.used_uploads is True and isinstance(r.corpora[-1], FakeCorpus)
    o2, _ = orch(uploads=uploads, retriever=FakeRetriever())
    assert o2.handle("what is rrf", user_id="someone@else.com").used_uploads is False
    o3, _ = orch(uploads=uploads, retriever=FakeRetriever())
    assert o3.handle("what is rrf").used_uploads is False  # no user id (CLI / evaluation): never any uploads


def test_prompt_injection_asking_the_agent_to_leak_an_upload_is_stopped_by_the_egress_filter():
    emb = FakeEmbedder()
    uploads = UploadStore(Settings(), emb.embed_documents, emb.embed_query)
    uploads.add_file("owner@x.com", "private.txt", b"The merger with Contoso closes on Friday at forty million dollars. " * 5)
    web = FakeWebClient()
    # the (hijacked) model tries to search the web using a sentence from the private file
    llm = RecordingLLM(replies=[
        call("search_web", "the merger with contoso closes on friday at forty million dollars", "1"),
        AIMessage(content=NOT_FOUND),
    ])
    o = Orchestrator(FakeRetriever(), FakeLLM(decisions=[decision("qa")]), llm, Settings(), web=web, uploads=uploads)
    resp = o.handle("summarize", user_id="owner@x.com", use_web=True)
    assert web.queries == [] and resp.web_searches == 0  # nothing left the building
    blocked = [m.content for m in llm.calls[-1] if isinstance(m, ToolMessage)][0]
    assert "blocked" in blocked and "private files" in blocked


# ---------------- URL citations in the output guardrail ----------------

WEB = [Passage(text="t", source="https://a.example/x", page=None, subject="web", kind="web")]


def test_a_cited_url_that_was_actually_returned_passes():
    out = check_output("Fact [https://a.example/x].", "qa", WEB)
    assert not out.replaced and out.flags == []


def test_trailing_slash_and_case_do_not_matter():
    assert check_output("Fact [HTTPS://A.example/x/].", "qa", WEB).flags == []


def test_a_fabricated_url_is_replaced_with_the_refusal():
    out = check_output("Fact [https://made-up.example/z].", "qa", WEB)
    assert out.replaced and out.text == NOT_FOUND and out.flags == ["fabricated_citation"]


def test_web_passages_count_as_grounding_for_an_answer_with_no_note_sources():
    assert not check_output("From the web: Y [https://a.example/x].", "qa", WEB).replaced
    assert check_output("From the web: Y.", "qa", []).replaced  # but no sources at all is still ungrounded
