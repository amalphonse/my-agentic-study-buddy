"""Router, agent loop, tool and orchestrator tests with a scripted fake LLM (no network)."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from buddy.agents.base import run_agent
from buddy.config import Settings
from buddy.orchestrator import OUT_OF_SCOPE_REPLY, Conversation, Orchestrator
from buddy.qa import NOT_FOUND
from buddy.retrieval import Passage
from buddy.router import RouteDecision, route
from buddy.tools import SearchSession


def tool_call(query, id="c1"):
    return AIMessage(content="", tool_calls=[{"name": "search_notes", "args": {"query": query}, "id": id, "type": "tool_call"}])


class FakeLLM:
    """Plays back scripted AIMessages for chat/tool calls and scripted decisions for routing."""

    def __init__(self, replies=(), decisions=()):
        self.replies = list(replies)
        self.decisions = list(decisions)
        self.calls = []  # message lists the model was invoked with

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        outer = self

        class Structured:
            def invoke(self, messages):
                outer.calls.append(messages)
                d = outer.decisions.pop(0)
                if isinstance(d, Exception):
                    raise d
                return d

        return Structured()

    def invoke(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


class FakeRetriever:
    def __init__(self, passages=None):
        self.passages = passages if passages is not None else [
            Passage(text="RRF uses 1/(k+rank).", source="rag.txt", page=2),
        ]
        self.queries = []
        self.subjects = []

    def search(self, query, k=None, subject=None, corpus=None):
        self.queries.append(query)
        self.subjects.append(subject)
        self.corpora = getattr(self, "corpora", []) + [corpus]
        return self.passages


def decision(intent, confidence=0.9, **kw):
    return RouteDecision(intent=intent, confidence=confidence, **kw)


# ---------------- router ----------------

def test_router_returns_model_decision():
    llm = FakeLLM(decisions=[decision("quiz", n=3, topic="loops")])
    d = route(llm, "quiz me on loops")
    assert (d.intent, d.n, d.topic) == ("quiz", 3, "loops")


def test_router_low_confidence_non_qa_falls_back_to_qa():
    llm = FakeLLM(decisions=[decision("summarize", confidence=0.3)])
    d = route(llm, "hmm loops?")
    assert d.intent == "qa" and "low confidence" in d.reason


def test_router_error_falls_back_to_qa():
    llm = FakeLLM(decisions=[ValueError("bad json")])
    d = route(llm, "anything")
    assert d.intent == "qa" and "router error" in d.reason


def test_router_passes_previous_turn_as_context():
    llm = FakeLLM(decisions=[decision("qa")])
    route(llm, "and floats?", history=[("what is an int?", "a whole number")])
    human = [m for m in llm.calls[0] if isinstance(m, HumanMessage)][0].content
    assert "what is an int?" in human


# ---------------- tool ----------------

def test_search_session_dedupes_passages_and_binds_subject():
    r = FakeRetriever()
    s = SearchSession(r, subject="rag")
    s.search("rrf")
    s.search("rrf again")
    assert len(s.passages) == 1 and s.calls == 2
    assert r.subjects == ["rag", "rag"]


def test_search_session_empty_query_and_errors_are_observations():
    class Boom(FakeRetriever):
        def search(self, *a, **k):
            raise RuntimeError("pinecone down")

    assert "empty query" in SearchSession(FakeRetriever()).search("   ")
    assert "search failed" in SearchSession(Boom()).search("x")


def test_tool_output_labels_passages_by_location_not_index():
    out = SearchSession(FakeRetriever()).search("rrf")
    assert out.startswith("[rag.txt, p.3]") and "[1]" not in out


# ---------------- agent loop ----------------

def test_agent_calls_tool_then_answers_with_sources():
    llm = FakeLLM(replies=[tool_call("rrf"), AIMessage(content="RRF fuses ranks [rag.txt, p.3].")])
    s = SearchSession(FakeRetriever())
    out = run_agent(llm, "sys", "What is RRF?", s)
    assert out.text.startswith("RRF fuses") and out.steps == 2 and out.tool_calls == 1
    assert [p.source for p in out.passages] == ["rag.txt"]
    # the tool result was fed back to the model
    assert any(isinstance(m, ToolMessage) and "RRF uses" in m.content for m in llm.calls[1])


def test_agent_step_limit_forces_final_answer_without_tools():
    llm = FakeLLM(replies=[tool_call("a", "1"), tool_call("b", "2"), AIMessage(content="final from notes")])
    out = run_agent(llm, "sys", "q", SearchSession(FakeRetriever()), max_steps=2)
    assert out.text == "final from notes" and out.steps == 3 and out.tool_calls == 2
    assert "final answer now" in llm.calls[-1][-1].content


def test_agent_unknown_tool_name_is_handled():
    bad = AIMessage(content="", tool_calls=[{"name": "delete_everything", "args": {}, "id": "x", "type": "tool_call"}])
    llm = FakeLLM(replies=[bad, AIMessage(content=NOT_FOUND)])
    out = run_agent(llm, "sys", "q", SearchSession(FakeRetriever()))
    assert out.text == NOT_FOUND and out.tool_calls == 0


def test_agent_includes_recent_history_only():
    history = [(f"q{i}", f"a{i}") for i in range(10)]
    llm = FakeLLM(replies=[AIMessage(content="ok")])
    run_agent(llm, "sys", "now", SearchSession(FakeRetriever()), history=history, history_turns=2)
    sent = [m.content for m in llm.calls[0] if not isinstance(m, SystemMessage)]
    assert sent == ["q8", "a8", "q9", "a9", "now"]


# ---------------- orchestrator ----------------

def make_orch(decisions, replies, retriever=None):
    r = retriever or FakeRetriever()
    router_llm = FakeLLM(decisions=decisions)
    agent_llm = FakeLLM(replies=replies)
    return Orchestrator(r, router_llm, agent_llm, Settings()), r, agent_llm


def test_out_of_scope_skips_retrieval_and_agents():
    orch, r, agent_llm = make_orch([decision("out_of_scope")], [])
    resp = orch.handle("tell me a joke about cats")
    assert resp.text == OUT_OF_SCOPE_REPLY and resp.intent == "out_of_scope"
    assert resp.found is False  # counts as a refusal in the evaluation
    assert r.queries == [] and agent_llm.calls == []


def test_quiz_intent_clamps_question_count_and_uses_quiz_prompt():
    orch, _, agent_llm = make_orch(
        [decision("quiz", n=99)], [tool_call("loops"), AIMessage(content="1. Q? Answer: A [f, p.1]")]
    )
    resp = orch.handle("give me 99 questions on loops")
    system = agent_llm.calls[0][0].content
    assert resp.intent == "quiz" and "exactly 10 quiz questions" in system  # clamped to quiz_max_questions


def test_summarize_and_qa_use_their_own_prompts():
    orch, _, llm = make_orch([decision("summarize")], [tool_call("t"), AIMessage(content="- point [f, p.1]")])
    assert orch.handle("summarize rag").intent == "summarize"
    assert "Summarizer agent" in llm.calls[0][0].content
    orch, _, llm = make_orch([decision("qa")], [tool_call("t"), AIMessage(content="answer")])
    assert orch.handle("what is rag").intent == "qa"
    assert "Q&A agent" in llm.calls[0][0].content


def test_caller_subject_filters_search_but_router_guess_does_not():
    orch, r, _ = make_orch([decision("qa", subject="made_up")], [tool_call("t"), AIMessage(content="x")])
    orch.handle("q")
    assert r.subjects == [None]
    orch, r, _ = make_orch([decision("qa", subject="made_up")], [tool_call("t"), AIMessage(content="x")])
    orch.handle("q", subject="rag")
    assert r.subjects == ["rag"]


def test_not_found_flag_and_empty_retrieval():
    orch, _, _ = make_orch([decision("qa")], [tool_call("t"), AIMessage(content=NOT_FOUND)], FakeRetriever(passages=[]))
    resp = orch.handle("capital of france")
    assert resp.found is False and resp.sources == []


def test_conversation_keeps_history_and_resets():
    orch, _, _ = make_orch(
        [decision("qa"), decision("qa")],
        [tool_call("t", "1"), AIMessage(content="first"), tool_call("t", "2"), AIMessage(content="second")],
    )
    c = Conversation(orch)
    assert c.ask("q1").text == "first"
    c.ask("q2")
    assert c.history == [("q1", "first"), ("q2", "second")]
    c.reset()
    assert c.history == []


def test_found_means_reply_is_not_a_refusal():
    from buddy.orchestrator import Response

    assert Response(NOT_FOUND).found is False
    assert Response("A real answer [f, p.1]. The notes do not cover: X.").found is True
    assert Response("A real answer.\n\n" + NOT_FOUND).found is True  # appended sentence is not a refusal
    assert Response(OUT_OF_SCOPE_REPLY, intent="out_of_scope").found is False
