"""Ingestion pipeline: load notes -> clean -> chunk -> upsert.

This is deliberately a plain, deterministic pipeline, not an agent:
there are no decisions to make, only steps to run in order.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_core.documents import Document

SUPPORTED = {".pdf", ".txt", ".md"}

# LaTeX-generated PDFs often leak glyph names into extracted text.
PDF_GLYPH_FIXES = {
    "/quotesingle.Var": "'",
    "/quotedbl.Var": '"',
    "/grave.Var": "`",
    "ﬁ": "fi",
    "ﬂ": "fl",
}


def clean_text(text: str) -> str:
    for bad, good in PDF_GLYPH_FIXES.items():
        text = text.replace(bad, good)
    # Emoji/odd glyphs in slides can extract as lone surrogates, which can't be UTF-8 encoded.
    return text.encode("utf-8", "ignore").decode("utf-8")


def subject_for(path: Path, notes_dir: Path) -> str:
    """Subfolder name if the file is in one (notes/calculus/ch2.pdf -> 'calculus'), else the file stem.

    Stored as metadata so retrieval can be filtered by subject.
    """
    rel = path.relative_to(notes_dir)
    return rel.parts[0] if len(rel.parts) > 1 else path.stem


def load_file(path: Path) -> list[Document]:
    from langchain_community.document_loaders import PyPDFLoader, TextLoader

    if path.suffix.lower() == ".pdf":
        docs = PyPDFLoader(str(path)).load()
    else:
        docs = TextLoader(str(path), encoding="utf-8").load()
    for d in docs:
        d.page_content = clean_text(d.page_content)
    return docs


def load_notes(notes_dir: str | Path, max_pages: int | None = None, verbose: bool = True) -> list[Document]:
    """Load every supported file under notes_dir (recursively) with clean metadata."""
    notes_dir = Path(notes_dir)
    if not notes_dir.exists():
        notes_dir.mkdir(parents=True)
        print(f"[!] Created {notes_dir}. Add .pdf/.txt/.md notes there and re-run.")
        return []

    docs: list[Document] = []
    for path in sorted(p for p in notes_dir.rglob("*") if p.suffix.lower() in SUPPORTED):
        try:
            loaded = load_file(path)
        except Exception as e:  # one broken file shouldn't stop the rest
            print(f"  [warn] Could not load {path.name}: {e}")
            continue
        subject = subject_for(path, notes_dir)
        for d in loaded:
            page = d.metadata.get("page")
            # Keep only metadata we use; PDF producer fields etc. just bloat the index.
            d.metadata = {"source": path.name, "subject": subject}
            if isinstance(page, int):
                d.metadata["page"] = page
        if verbose:
            print(f"  - {path.name} [{subject}]: {len(loaded)} page(s)/doc(s)")
        docs.extend(loaded)

    return docs[:max_pages] if max_pages else docs


def chunk_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len
    )
    return splitter.split_documents(docs)


def chunk_id(doc: Document, position: int) -> str:
    """Deterministic ID so re-ingesting unchanged notes overwrites instead of duplicating."""
    m = doc.metadata
    key = f"{m.get('source')}|{m.get('page', 0)}|{position}|{doc.page_content}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def ingest_notes(
    vectorstore,
    notes_dir: str | Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    max_pages: int | None = None,
    batch_size: int = 64,
) -> int:
    """Load, chunk and upsert notes. Returns the number of chunks written."""
    print(f"[..] Loading notes from {notes_dir}")
    docs = load_notes(notes_dir, max_pages)
    if not docs:
        print("[!] No documents found; nothing to ingest.")
        return 0
    chunks = chunk_documents(docs, chunk_size, chunk_overlap)
    ids = [chunk_id(c, i) for i, c in enumerate(chunks)]
    print(f"[..] Embedding and uploading {len(chunks)} chunks...")
    vectorstore.add_documents(chunks, ids=ids, batch_size=batch_size)
    print(f"[ok] Upserted {len(chunks)} chunks")
    return len(chunks)
