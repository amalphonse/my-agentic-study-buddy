"""Retrieval + reranking logic with a fake vector store and fake reranker (no models, no network)."""

from dataclasses import replace

from langchain_core.documents import Document

from buddy.config import Settings
from buddy.rerank import CrossEncoderReranker, get_reranker
from buddy.retrieval import NotesRetriever, Passage


class FakeStore:
    """Returns docs in a fixed (embedding-similarity) order and records the k it was asked for."""

    def __init__(self, texts):
        self.docs = [
            (Document(page_content=t, metadata={"source": f"f{i}.txt", "subject": "s"}), 0.9 - i * 0.01)
            for i, t in enumerate(texts)
        ]
        self.last_kwargs = None

    def similarity_search_with_score(self, query, **kwargs):
        self.last_kwargs = kwargs
        return self.docs[: kwargs["k"]]


class KeywordReranker:
    """Scores a passage by how many query words it contains (stands in for a cross-encoder)."""

    def rerank(self, query, passages, top_n):
        words = set(query.lower().split())
        scored = [
            replace(
                p,
                dense_score=p.dense_score if p.dense_score is not None else p.score,
                score=float(len(words & set(p.text.lower().split()))),
            )
            for p in passages
        ]
        return sorted(scored, key=lambda p: p.score, reverse=True)[:top_n]


TEXTS = ["encoder decoder transformer", "bi encoder cross encoder rerank", "cats and dogs", "pinecone index"]


def test_without_reranker_returns_top_k_by_embedding_order():
    store = FakeStore(TEXTS)
    out = NotesRetriever(store, k=2).search("anything")
    assert [p.text for p in out] == TEXTS[:2]
    assert store.last_kwargs["k"] == 2


def test_reranker_overfetches_candidates_then_reorders():
    store = FakeStore(TEXTS)
    r = NotesRetriever(store, k=1, reranker=KeywordReranker(), candidates_k=4, top_n=2)
    out = r.search("bi encoder cross encoder")
    assert store.last_kwargs["k"] == 4  # over-fetched
    assert len(out) == 2
    assert out[0].text == "bi encoder cross encoder rerank"  # rerank promoted it from rank 2
    assert out[0].dense_score is not None  # original similarity kept


def test_min_score_threshold_returns_nothing_when_best_is_weak():
    store = FakeStore(TEXTS)
    r = NotesRetriever(store, reranker=KeywordReranker(), candidates_k=4, top_n=2, min_score=3.0)
    assert r.search("zebra") == []  # no overlap -> "not in your notes"
    assert r.search("bi encoder cross encoder rerank") != []


def test_subject_filter_is_passed_to_pinecone():
    store = FakeStore(TEXTS)
    NotesRetriever(store, k=1).search("q", subject="calculus")
    assert store.last_kwargs["filter"] == {"subject": {"$eq": "calculus"}}


def test_langchain_adapter_uses_reranked_results():
    store = FakeStore(TEXTS)
    r = NotesRetriever(store, reranker=KeywordReranker(), candidates_k=4, top_n=1)
    docs = r.as_langchain_retriever().invoke("bi encoder cross encoder")
    assert [d.page_content for d in docs] == ["bi encoder cross encoder rerank"]


def test_cross_encoder_sorts_by_model_score(monkeypatch):
    class FakeModel:
        def predict(self, pairs):
            return [0.1, 5.0, -2.0]

    rr = CrossEncoderReranker("fake")
    rr._model = FakeModel()
    ps = [Passage(text=t) for t in ["a", "b", "c"]]
    out = rr.rerank("q", ps, top_n=2)
    assert [p.text for p in out] == ["b", "a"]


def test_get_reranker_factory():
    s = Settings()
    s.reranker = "none"
    assert get_reranker(s) is None
    s.reranker = "local"
    assert isinstance(get_reranker(s), CrossEncoderReranker)
