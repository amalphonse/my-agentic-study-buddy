"""Retrieval: the single entry point to your notes.

Everything that reads from the vector store goes through NotesRetriever.search().
In v2, wrap that one method as a tool (e.g. `search_notes`) and give it to any
agent: Q&A, quiz generator, summarizer. No agent needs to know about Pinecone.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from buddy.observability import span


@dataclass
class Passage:
    """A retrieved chunk of notes, independent of any LangChain/Pinecone types."""

    text: str
    source: str = "unknown"
    page: int | None = None
    subject: str | None = None
    score: float | None = None
    dense_score: float | None = None  # original embedding similarity, kept after reranking
    kind: str = "notes"  # notes (shared lecture notes) | upload (the user's own file) | web (Tavily result)

    @classmethod
    def from_document(cls, doc: Document, score: float | None = None) -> "Passage":
        m = doc.metadata or {}
        page = m.get("page")
        return cls(
            text=doc.page_content,
            source=m.get("source", "unknown"),
            page=int(page) if isinstance(page, (int, float)) else None,
            subject=m.get("subject"),
            score=score,
            kind=m.get("kind", "notes"),
        )

    @property
    def location(self) -> str:
        return f"{self.source}, p.{self.page + 1}" if self.page is not None else self.source


def passage_key(p: Passage) -> tuple:
    """Identity of a chunk across the dense and sparse searches."""
    return (p.source, p.page, " ".join(p.text.split()))


def rrf_fuse(rankings: list[list[Passage]], k: int = 60, limit: int | None = None) -> list[Passage]:
    """Reciprocal Rank Fusion: score(d) = sum over ranked lists of 1 / (k + rank).

    Uses only rank positions, so BM25 scores (unbounded) and cosine scores (-1..1) never need
    normalizing. A passage ranked well in both lists beats one ranked first in only one.
    Returns passages sorted by fused score, with `score` set to the RRF score.
    """
    scores: dict[tuple, float] = {}
    first: dict[tuple, Passage] = {}
    for ranking in rankings:
        for rank, p in enumerate(ranking, 1):
            key = passage_key(p)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            first.setdefault(key, p)
    fused = [replace(first[key], score=score) for key, score in scores.items()]
    fused.sort(key=lambda p: p.score, reverse=True)
    return fused[:limit] if limit else fused


class NotesRetriever:
    """Single access point to the notes.

    dense only, no reranker: top-k by embedding similarity (v1 behavior).
    hybrid (`sparse` given): dense top `candidates_k` + BM25 top `candidates_k`, fused with RRF,
        capped at `fused_k`.
    reranker given: rerank the candidates with a cross-encoder, keep `top_n`, and drop everything if
        even the best passage scores below `min_score` (a "not in your notes" signal).
    The subject filter applies to both the dense and the sparse search.
    """

    def __init__(
        self,
        vectorstore,
        k: int = 3,
        reranker=None,
        candidates_k: int = 20,
        top_n: int = 4,
        min_score: float | None = None,
        sparse=None,
        rrf_k: int = 60,
        fused_k: int = 30,
    ):
        self.vectorstore = vectorstore
        self.k = k
        self.reranker = reranker
        self.candidates_k = candidates_k
        self.top_n = top_n
        self.min_score = min_score
        self.sparse = sparse  # BM25Index or None
        self.rrf_k = rrf_k
        self.fused_k = fused_k

    @staticmethod
    def _filter(subject: str | None) -> dict | None:
        # Pinecone metadata filter syntax.
        return {"subject": {"$eq": subject}} if subject else None

    def search(
        self, query: str, k: int | None = None, subject: str | None = None, corpus=None
    ) -> list[Passage]:
        """Return the most relevant passages for a query, optionally limited to one subject.

        `corpus` is the signed-in user's own uploaded files (a UserCorpus). When given, its dense and keyword
        results are fused with the shared notes' results, so both compete in one ranking and one rerank.
        """
        use_rerank = self.reranker is not None
        use_sparse = self.sparse is not None
        use_corpus = corpus is not None and len(corpus) > 0
        n_final = k or (self.top_n if use_rerank else self.k)
        # Over-fetch whenever a second stage (fusion or reranking) will narrow the list afterwards.
        n_dense = max(self.candidates_k, n_final) if (use_rerank or use_sparse or use_corpus) else n_final
        kwargs = {"k": n_dense}
        if subject:
            kwargs["filter"] = self._filter(subject)

        with span("retrieve", "retriever", hybrid=use_sparse, rerank=use_rerank, uploads=use_corpus) as sp:
            with span("dense_search", "retriever"):
                results = self.vectorstore.similarity_search_with_score(query, **kwargs)
            passages = [replace(Passage.from_document(doc, score), dense_score=score) for doc, score in results]

            rankings = [passages]
            if use_sparse:
                with span("sparse_search", "retriever"):
                    rankings.append(self.sparse.search(query, k=n_dense, subject=subject))
            if use_corpus:
                with span("upload_search", "retriever"):
                    rankings.append(corpus.search_dense(query, n_dense, subject))
                    rankings.append(corpus.search_sparse(query, n_dense, subject))
            if len(rankings) > 1:
                # a little more room when the user's files are in the mix, so they can't crowd out the notes
                limit = max(self.fused_k, n_final) + (5 if use_corpus else 0)
                with span("fuse"):
                    passages = rrf_fuse(rankings, k=self.rrf_k, limit=limit)
            sp.set(candidates=len(passages))
            if not use_rerank:
                return passages[:n_final]

            with span("rerank", "retriever", candidates=len(passages)):
                ranked = self.reranker.rerank(query, passages, n_final)
            if self.min_score is not None and (not ranked or ranked[0].score < self.min_score):
                sp.set(below_min_score=True)
                return []
            return ranked

    def as_langchain_retriever(self, subject: str | None = None) -> BaseRetriever:
        """Adapter for LangChain chains that expect a BaseRetriever."""
        return _NotesLangChainRetriever(notes=self, subject=subject)


class _NotesLangChainRetriever(BaseRetriever):
    """Routes LangChain retrieval through NotesRetriever.search so reranking applies everywhere."""

    notes: object
    subject: str | None = None

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        passages = self.notes.search(query, subject=self.subject)
        return [
            Document(
                page_content=p.text,
                metadata={
                    "source": p.source,
                    "page": p.page,
                    "subject": p.subject,
                    "score": p.score,
                },
            )
            for p in passages
        ]


def format_passages_for_prompt(passages: list[Passage]) -> str:
    """Render passages as context for an LLM, with citations it can repeat."""
    if not passages:
        return "(no relevant notes found)"
    return "\n\n".join(f"[{i}] ({p.location})\n{p.text}" for i, p in enumerate(passages, 1))


def format_sources(passages: list[Passage], preview_chars: int = 140) -> str:
    """Short human-readable source list for the CLI."""
    if not passages:
        return "  (no sources retrieved)"
    lines = []
    for i, p in enumerate(passages, 1):
        preview = " ".join(p.text.split())[:preview_chars]
        lines.append(f"  {i}. [{p.location}] {preview}...")
    return "\n".join(lines)
