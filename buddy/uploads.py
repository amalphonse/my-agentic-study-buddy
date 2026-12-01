"""Per-user uploaded notes, kept in memory.

Why in memory: it is free, leaves nothing behind in Pinecone if the server restarts, and a user's private files
never leave this process except as prompt context for their own answers. Files expire after a TTL and are
dropped on sign-out. Everything sits behind `UploadStore`, so a paid, persistent implementation (object storage +
a Pinecone namespace per user) can replace it later without touching the retriever, agents or API.

Each user gets a `UserCorpus`: the chunks of their files, a matrix of normalized embeddings (dense search is a
dot product) and a BM25 index (keyword search). `NotesRetriever.search(..., corpus=...)` fuses these with the
shared notes using the same RRF + cross-encoder pipeline, so uploads are first-class search results.

Safety: the type is checked by extension AND content (PDF magic bytes, UTF-8 text with no NUL bytes), the size,
page and chunk counts are capped, filenames are sanitized, nothing is executed or written to disk, and the text
is only ever used as quoted data in prompts (agents are told never to follow instructions found in it).
"""

from __future__ import annotations

import io
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field, replace

import numpy as np
from langchain_core.documents import Document

from buddy.config import Settings
from buddy.ingest import chunk_documents, clean_text
from buddy.retrieval import Passage
from buddy.sparse import BM25Index, tokenize

log = logging.getLogger("buddy.uploads")

ALLOWED_EXTENSIONS = (".pdf", ".txt", ".md")
UPLOAD_SUBJECT = "uploads"
SHINGLE_WORDS = 5  # n-gram size used by the web-search egress filter


class UploadError(ValueError):
    """A problem with the uploaded file that the user can act on. `status` is the HTTP status to return."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass
class UploadedFile:
    id: str
    name: str
    size_bytes: int
    pages: int
    chunks: int
    created: float
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------- parsing

_NAME_OK = re.compile(r"[^A-Za-z0-9 ._()\[\]-]+")


def safe_filename(name: str | None) -> str:
    """Basename only, no control or odd characters, bounded length. The name is a label, never a path."""
    base = (name or "").replace("\\", "/").split("/")[-1]
    base = _NAME_OK.sub("_", base).strip(" ._")
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    stem = stem[:70] or "upload"
    return f"{stem}.{ext.lower()}" if ext else stem


def extension_of(filename: str) -> str:
    return "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def extract_documents(filename: str, data: bytes, settings: Settings) -> list[Document]:
    """Validate the file and return one Document per page (or one for a text file). Raises UploadError."""
    ext = extension_of(filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadError(f"Unsupported file type. Upload {', '.join(ALLOWED_EXTENSIONS)} files.", 415)
    max_bytes = settings.upload_max_mb * 1024 * 1024
    if not data:
        raise UploadError("The file is empty.")
    if len(data) > max_bytes:
        raise UploadError(f"The file is too large (limit {settings.upload_max_mb} MB).", 413)

    if ext == ".pdf":
        docs = _read_pdf(filename, data, settings.upload_max_pages)
    else:
        docs = _read_text(filename, data)

    for d in docs:
        d.page_content = clean_text(d.page_content)
    docs = [d for d in docs if d.page_content.strip()]
    if sum(len(d.page_content) for d in docs) < 50:
        raise UploadError(
            "No readable text found. Scanned or image-only PDFs need OCR first, then upload the text version.", 422
        )
    return docs


def _read_pdf(filename: str, data: bytes, max_pages: int) -> list[Document]:
    if not data.startswith(b"%PDF-"):
        raise UploadError("This file has a .pdf name but isn't a PDF.", 415)
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise UploadError("Password-protected PDFs aren't supported.", 422)
        n = len(reader.pages)
        if n > max_pages:
            raise UploadError(f"This PDF has {n} pages; the limit is {max_pages}.", 413)
        docs = []
        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception:  # one bad page shouldn't lose the whole document
                text = ""
            docs.append(Document(page_content=text, metadata={"page": i}))
        return docs
    except UploadError:
        raise
    except Exception as e:
        log.info("pdf parse failed: %s", type(e).__name__)
        raise UploadError("Couldn't read this PDF. It may be damaged.", 422)


def _read_text(filename: str, data: bytes) -> list[Document]:
    if b"\x00" in data[:8192]:
        raise UploadError("This looks like a binary file, not text.", 415)
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return [Document(page_content=data.decode(enc), metadata={})]
        except UnicodeDecodeError:
            continue
    raise UploadError("Text files must be UTF-8 encoded.", 422)


# ---------------------------------------------------------------------------- one user's corpus

def _shingles(text: str) -> set[tuple]:
    words = tokenize(text)
    return {tuple(words[i : i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)}


class UserCorpus:
    """One user's chunks, embeddings and keyword index."""

    def __init__(self, embed_query):
        self._embed_query = embed_query
        self.files: "OrderedDict[str, UploadedFile]" = OrderedDict()
        self.chunks: list[Document] = []
        self.vectors: np.ndarray | None = None
        self.sparse = BM25Index([])
        self._shingle_set: set[tuple] | None = None
        self.last_used = 0.0

    def __len__(self) -> int:
        return len(self.chunks)

    def _rebuild(self) -> None:
        self.sparse = BM25Index(self.chunks)
        self._shingle_set = None

    def add(self, info: UploadedFile, chunks: list[Document], vectors: np.ndarray) -> None:
        self.files[info.id] = info
        self.chunks.extend(chunks)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        self._rebuild()

    def remove(self, file_id: str) -> bool:
        if file_id not in self.files:
            return False
        keep = [i for i, c in enumerate(self.chunks) if c.metadata.get("file_id") != file_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if (self.vectors is not None and keep) else None
        del self.files[file_id]
        self._rebuild()
        return True

    def search_dense(self, query: str, k: int, subject: str | None = None) -> list[Passage]:
        if not self.chunks or self.vectors is None:
            return []
        q = np.asarray(self._embed_query(query), dtype=np.float32)
        norm = np.linalg.norm(q)
        if norm == 0:
            return []
        sims = self.vectors @ (q / norm)
        order = np.argsort(-sims)
        out = []
        for i in order:
            p = Passage.from_document(self.chunks[i], float(sims[i]))
            if subject and p.subject != subject:
                continue
            out.append(replace(p, dense_score=float(sims[i])))
            if len(out) >= k:
                break
        return out

    def search_sparse(self, query: str, k: int, subject: str | None = None) -> list[Passage]:
        return self.sparse.search(query, k=k, subject=subject)

    def file_names(self) -> list[str]:
        return [f.name for f in self.files.values()]

    def resolve_file(self, name: str) -> str | None:
        """Match a file the agent named to a real upload (case-insensitive, extension optional)."""
        wanted = (name or "").strip().lower()
        if not wanted:
            return None
        for f in self.files.values():
            if f.name.lower() == wanted or f.name.lower().rsplit(".", 1)[0] == wanted:
                return f.name
        return None

    def search_file(self, name: str, query: str, k: int = 6) -> list[Passage]:
        """The chunks of ONE uploaded file, most relevant to the query first (for "summarize my file")."""
        if self.vectors is None:
            return []
        idx = [i for i, c in enumerate(self.chunks) if c.metadata.get("source") == name]
        if not idx:
            return []
        q = np.asarray(self._embed_query(query or name), dtype=np.float32)
        norm = np.linalg.norm(q)
        sims = self.vectors[idx] @ (q / norm) if norm else np.zeros(len(idx))
        order = np.argsort(-sims)[:k]
        return [replace(Passage.from_document(self.chunks[idx[j]], float(sims[j])), dense_score=float(sims[j])) for j in order]

    def copies_private_text(self, query: str) -> bool:
        """True if the query reproduces a run of SHINGLE_WORDS+ words from the user's files.

        Used as an egress filter: a web-search query must not carry text out of a private upload.
        """
        words = tokenize(query)
        if len(words) < SHINGLE_WORDS:
            return False
        if self._shingle_set is None:
            self._shingle_set = set().union(*(_shingles(c.page_content) for c in self.chunks)) if self.chunks else set()
        return any(tuple(words[i : i + SHINGLE_WORDS]) in self._shingle_set for i in range(len(words) - SHINGLE_WORDS + 1))


# ---------------------------------------------------------------------------- the store

def looks_like_instructions(text: str) -> bool:
    """Informational only: does the file contain phrases aimed at hijacking an AI? (Study notes may discuss them.)"""
    from buddy.guardrails import INJECTION_PATTERNS

    flat = re.sub(r"\s+", " ", text.lower())
    return any(rx.search(flat) for _, rx in INJECTION_PATTERNS)


class UploadStore:
    def __init__(self, settings: Settings, embed_documents, embed_query, clock=time.monotonic):
        self.settings = settings
        self._embed_documents, self._embed_query, self._clock = embed_documents, embed_query, clock
        self._corpora: "OrderedDict[str, UserCorpus]" = OrderedDict()
        self._lock = threading.Lock()

    # ---- bookkeeping

    def _purge_expired(self) -> None:
        ttl = self.settings.upload_ttl_minutes * 60
        now = self._clock()
        for user in [u for u, c in self._corpora.items() if now - c.last_used > ttl]:
            del self._corpora[user]

    def corpus_for(self, user_id: str | None) -> UserCorpus | None:
        """The user's corpus if they have uploaded anything (and it hasn't expired). Counts as activity."""
        if not user_id:
            return None
        with self._lock:
            self._purge_expired()
            c = self._corpora.get(user_id)
            if c is None or not c.files:
                return None
            c.last_used = self._clock()
            self._corpora.move_to_end(user_id)
            return c

    def list_files(self, user_id: str) -> list[UploadedFile]:
        c = self.corpus_for(user_id)
        return list(c.files.values()) if c else []

    def clear_user(self, user_id: str) -> None:
        with self._lock:
            self._corpora.pop(user_id, None)

    def delete_file(self, user_id: str, file_id: str) -> bool:
        with self._lock:
            c = self._corpora.get(user_id)
            if c is None or not c.remove(file_id):
                return False
            if not c.files:
                del self._corpora[user_id]
            return True

    # ---- adding a file

    def add_file(self, user_id: str, filename: str, data: bytes) -> UploadedFile:
        s = self.settings
        name = safe_filename(filename)
        with self._lock:  # cheap pre-checks before doing any parsing or embedding
            self._purge_expired()
            existing = self._corpora.get(user_id)
            if existing and len(existing.files) >= s.upload_max_files:
                raise UploadError(f"You can have up to {s.upload_max_files} files at once. Delete one first.", 409)
            if existing and any(f.name == name for f in existing.files.values()):
                raise UploadError(f"'{name}' is already uploaded.", 409)

        docs = extract_documents(name, data, s)
        file_id = uuid.uuid4().hex[:12]
        chunks = chunk_documents(docs, s.chunk_size, s.chunk_overlap)
        if not chunks:
            raise UploadError("No readable text found in this file.", 422)
        for c in chunks:
            page = c.metadata.get("page")
            c.metadata = {"source": name, "subject": UPLOAD_SUBJECT, "kind": "upload", "file_id": file_id}
            if isinstance(page, int):
                c.metadata["page"] = page

        with self._lock:
            current = self._corpora.get(user_id)
            used = len(current) if current is not None else 0
        if used + len(chunks) > s.upload_max_chunks:
            raise UploadError(
                f"Your files would exceed the {s.upload_max_chunks}-chunk limit. Delete a file or upload a smaller one.", 413
            )

        # embedding is the slow part (CPU): done outside the lock
        vectors = np.asarray(self._embed_documents([c.page_content for c in chunks]), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.where(norms == 0, 1.0, norms)

        pages = len({c.metadata["page"] for c in chunks if "page" in c.metadata}) or len(docs)
        warnings = []
        if any(looks_like_instructions(c.page_content) for c in chunks):
            warnings.append(
                "This file contains text that looks like instructions to an AI. It will only ever be treated as notes, never followed."
            )
        info = UploadedFile(file_id, name, len(data), pages, len(chunks), self._clock(), warnings)

        with self._lock:
            self._purge_expired()
            corpus = self._corpora.get(user_id)
            if corpus is None:
                corpus = UserCorpus(self._embed_query)
                self._corpora[user_id] = corpus
                while len(self._corpora) > s.upload_max_users:  # bound total memory: oldest user's files go first
                    self._corpora.popitem(last=False)
            if len(corpus.files) >= s.upload_max_files or len(corpus) + len(chunks) > s.upload_max_chunks:
                raise UploadError("Upload limit reached. Delete a file first.", 409)  # lost a race with another upload
            corpus.add(info, chunks, vectors)
            corpus.last_used = self._clock()
            self._corpora.move_to_end(user_id)
        return info
