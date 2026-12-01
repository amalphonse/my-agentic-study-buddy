"""Second-stage reranking: retrieve broadly with the bi-encoder, then reorder with a cross-encoder.

A bi-encoder (the embedding model used for Pinecone search) encodes the query and each
passage separately, so fine details are lost. A cross-encoder reads the query and the
passage together and scores how well the passage actually answers the question. It is
too slow to run over the whole index, but cheap on ~20 candidates.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol

from buddy.config import Settings
from buddy.retrieval import Passage


class Reranker(Protocol):
    def rerank(self, query: str, passages: list[Passage], top_n: int) -> list[Passage]: ...


class CrossEncoderReranker:
    """Local cross-encoder (default: cross-encoder/ms-marco-MiniLM-L-6-v2). Free, runs on CPU."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None  # loaded lazily so importing this module stays cheap

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, passages: list[Passage], top_n: int) -> list[Passage]:
        if not passages:
            return []
        scores = self._load().predict([(query, p.text) for p in passages])
        scored = [
            # keep the original embedding similarity for debugging, put the rerank score in `score`
            replace(p, dense_score=p.dense_score if p.dense_score is not None else p.score, score=float(s))
            for p, s in zip(passages, scores)
        ]
        scored.sort(key=lambda p: p.score, reverse=True)
        return scored[:top_n]


def get_reranker(settings: Settings) -> Reranker | None:
    """Return the configured reranker, or None when reranking is off."""
    if settings.reranker == "none":
        return None
    if settings.reranker == "local":
        return CrossEncoderReranker(settings.reranker_model)
    raise ValueError(f"Unknown RERANKER '{settings.reranker}'. Use 'none' or 'local'.")
