"""BM25, RRF fusion and hybrid retrieval (fake stores, no network, no models)."""

import pytest
from langchain_core.documents import Document

from buddy.retrieval import NotesRetriever, Passage, rrf_fuse
from buddy.sparse import BM25Index, tokenize
from tests.test_retrieval import FakeStore, KeywordReranker


def doc(text, source="f.txt", subject="s", page=None):
    meta = {"source": source, "subject": subject}
    if page is not None:
        meta["page"] = page
    return Document(page_content=text, metadata=meta)


CORPUS = [
    doc("Bi-encoder encodes query and passage separately into vectors", "rag.txt", "rag"),
    doc("Cross-encoder feeds query and passage together into one transformer", "rag.txt", "rag"),
    doc("Python loops repeat code while a condition is true", "py.txt", "py"),
    doc("The decoder performs masked self attention", "nlp.txt", "nlp"),
]


# ---------------- BM25 ----------------

def test_tokenize_splits_hyphens_and_drops_stopwords():
    assert tokenize("What is the Bi-encoder?") == ["bi", "encoder"]


def test_bm25_ranks_exact_term_match_first():
    out = BM25Index(CORPUS).search("bi-encoder", k=3)
    assert out[0].text.startswith("Bi-encoder")
    assert all(p.score > 0 for p in out)


def test_bm25_rare_term_outweighs_common_term():
    idx = BM25Index(CORPUS)
    top = idx.search("masked decoder", k=1)[0]
    assert top.source == "nlp.txt"


def test_bm25_subject_filter_and_no_match():
    idx = BM25Index(CORPUS)
    assert {p.subject for p in idx.search("passage", k=5, subject="rag")} == {"rag"}
    assert idx.search("zebra", k=5) == []
    assert BM25Index([]).search("anything") == []


# ---------------- RRF ----------------

def test_rrf_matches_the_worked_example_in_the_notes():
    # BM25: A,B,C   Dense: C,A,D   (k=60) -> fused order A, C, B, D
    mk = lambda t: Passage(text=t, source=t)
    A, B, C, D = map(mk, "ABCD")
    fused = rrf_fuse([[A, B, C], [C, A, D]], k=60)
    assert [p.text for p in fused] == ["A", "C", "B", "D"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1].score == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_limit_and_dedupe_across_lists():
    p = Passage(text="same", source="x")
    fused = rrf_fuse([[p], [Passage(text="same", source="x")]], k=60)
    assert len(fused) == 1
    assert len(rrf_fuse([[Passage(text=str(i), source="s") for i in range(5)]], limit=2)) == 2


# ---------------- hybrid retriever ----------------

def test_hybrid_surfaces_chunk_the_dense_search_missed():
    # Dense returns only unrelated chunks; BM25 finds the exact-term chunk.
    store = FakeStore(["cats and dogs", "pinecone index"])
    store.docs = [(doc("cats and dogs"), 0.9), (doc("pinecone index"), 0.8)]
    sparse = BM25Index(CORPUS)
    r = NotesRetriever(store, sparse=sparse, candidates_k=2, top_n=3)
    out = r.search("bi-encoder")
    assert any(p.text.startswith("Bi-encoder") for p in out)


def test_hybrid_with_reranker_uses_fused_candidates_and_keeps_dense_score():
    store = FakeStore(["x"])
    store.docs = [(doc("cross encoder rerank text", "a.txt"), 0.42)]
    sparse = BM25Index([doc("bi encoder separately vectors", "b.txt")])
    r = NotesRetriever(store, reranker=KeywordReranker(), sparse=sparse, candidates_k=5, top_n=5)
    out = r.search("bi encoder separately")
    assert {p.source for p in out} == {"a.txt", "b.txt"}  # candidates from both searches reached the reranker
    assert out[0].source == "b.txt"  # reranker put the best match first
    dense_one = [p for p in out if p.source == "a.txt"][0]
    assert dense_one.dense_score == pytest.approx(0.42)


def test_hybrid_passes_subject_to_both_searches():
    store = FakeStore(["a"])
    sparse = BM25Index(CORPUS)
    r = NotesRetriever(store, sparse=sparse, candidates_k=5, top_n=5)
    out = r.search("passage", subject="rag")
    assert store.last_kwargs["filter"] == {"subject": {"$eq": "rag"}}
    assert all(p.subject in ("rag", "s") for p in out if p.source != "f0.txt")


def test_dense_only_path_unchanged_when_no_sparse():
    store = FakeStore(["a", "b", "c"])
    out = NotesRetriever(store, k=2).search("q")
    assert len(out) == 2 and store.last_kwargs["k"] == 2


# ---------------- user uploads in the same ranking ----------------

class FakeCorpus:
    def __init__(self, dense=(), sparse=()):
        self._dense, self._sparse = list(dense), list(sparse)
        self.calls = []

    def __len__(self):
        return len(self._dense) + len(self._sparse)

    def search_dense(self, query, k, subject=None):
        self.calls.append(("dense", k, subject))
        return self._dense

    def search_sparse(self, query, k, subject=None):
        self.calls.append(("sparse", k, subject))
        return self._sparse


def upload_passage(text):
    return Passage(text=text, source="mine.pdf", page=0, subject="uploads", kind="upload")


def test_user_uploads_are_fused_into_the_same_ranking_as_the_shared_notes():
    store = FakeStore(["shared note about cats"])
    store.docs = [(doc("shared note about cats", "shared.txt"), 0.5)]
    mine = upload_passage("my private note about dogs")
    out = NotesRetriever(store, candidates_k=5, top_n=5).search("dogs", corpus=FakeCorpus([mine], [mine]))
    by_kind = {p.kind: p for p in out}
    assert set(by_kind) == {"notes", "upload"}
    assert out[0].kind == "upload"  # found by both of the user's searches, so RRF ranks it first
    assert out[0].source == "mine.pdf"


def test_uploads_are_reranked_together_with_the_notes_and_keep_their_kind():
    store = FakeStore(["x"])
    store.docs = [(doc("generic shared text", "shared.txt"), 0.9)]
    mine = upload_passage("photosynthesis converts light into glucose")
    r = NotesRetriever(store, reranker=KeywordReranker(), candidates_k=5, top_n=2)
    out = r.search("photosynthesis light glucose", corpus=FakeCorpus([mine]))
    assert out[0].kind == "upload" and out[0].score > out[1].score


def test_subject_and_overfetch_are_passed_to_the_user_corpus_too():
    store = FakeStore(["a"])
    corpus = FakeCorpus([upload_passage("t")])
    NotesRetriever(store, k=1, candidates_k=7).search("q", subject="uploads", corpus=corpus)
    assert corpus.calls == [("dense", 7, "uploads"), ("sparse", 7, "uploads")]


def test_no_or_empty_corpus_leaves_the_pipeline_unchanged():
    store = FakeStore(["a", "b", "c"])
    plain = NotesRetriever(store, k=2).search("q")
    assert [p.text for p in NotesRetriever(store, k=2).search("q", corpus=FakeCorpus())] == [p.text for p in plain]
    assert store.last_kwargs["k"] == 2  # no over-fetch when there is nothing to fuse
