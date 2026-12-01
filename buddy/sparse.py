"""Sparse (keyword) search: an in-memory BM25 index over the same chunks that live in Pinecone.

Dense embeddings capture meaning but blur exact tokens (names, acronyms, "bi-encoder", error codes).
BM25 matches the literal words, so the two are complementary; retrieval.py fuses them with RRF.

    score(D, Q) = sum over query terms q of  IDF(q) * f(q,D)*(k1+1) / (f(q,D) + k1*(1 - b + b*|D|/avgdl))

The corpus here is a few hundred chunks, so an in-memory index built at startup is simple and fast.
At larger scale, the upgrade path is Pinecone sparse-dense vectors or a search engine with built-in BM25.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import replace

from langchain_core.documents import Document

from buddy.retrieval import Passage

TOKEN_RE = re.compile(r"[a-z0-9]+")
# Small stop list: BM25's IDF already down-weights common words; this just trims noise and index size.
STOPWORDS = frozenset(
    "a an and are as at be by for from has have how in is it its of on or that the this to was what when "
    "where which who why will with do does did can could should would not no yes".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, so 'bi-encoder' -> ['bi', 'encoder'] on both index and query side."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.passages = [Passage.from_document(d) for d in docs]
        self._tf = [Counter(tokenize(d.page_content)) for d in docs]
        self._len = [sum(c.values()) for c in self._tf]
        self._avgdl = (sum(self._len) / len(self._len)) if self._len else 0.0

        self._postings: dict[str, list[int]] = defaultdict(list)
        for i, counts in enumerate(self._tf):
            for term in counts:
                self._postings[term].append(i)
        n = len(docs)
        self._idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self._postings.items()}

    def __len__(self) -> int:
        return len(self.passages)

    def search(self, query: str, k: int = 20, subject: str | None = None) -> list[Passage]:
        """Top-k passages by BM25 score. The subject filter applies here too, as in the dense search."""
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i in self._postings[term]:
                if subject and self.passages[i].subject != subject:
                    continue
                f = self._tf[i][term]
                norm = 1 - self.b + self.b * self._len[i] / self._avgdl
                scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * norm)
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [replace(self.passages[i], score=s) for i, s in top]
