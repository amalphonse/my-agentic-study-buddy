"""Command-line interface.

    python main.py                     chat (ingests first if the index is empty)
    python main.py --ingest            re-upload notes, then chat
    python main.py --ask "QUESTION"    one question, then exit
    python main.py --subject calculus  only search notes for one subject
    python main.py --delete-index      delete the Pinecone index
"""

from __future__ import annotations

import argparse
import sys
import time

from buddy.config import EMBEDDING_OPTIONS, Settings, require_key
from buddy.observability import format_timings, setup_logging, shutdown
from buddy.retrieval import format_sources

HELP = "Commands: /sources (toggle)  /reset (new session)  /help  /quit"


def parse_args(argv=None) -> argparse.Namespace:
    d = Settings.from_env()
    p = argparse.ArgumentParser(description="Smart Study Buddy: RAG over your lecture notes")
    p.add_argument("--notes-dir", default=d.notes_dir)
    p.add_argument("--index", default=d.index_name, help="Pinecone index name")
    p.add_argument("--embeddings", choices=EMBEDDING_OPTIONS, default=d.embeddings)
    p.add_argument("--model", default=d.llm_model, help="OpenAI chat model")
    p.add_argument("--k", type=int, default=d.k, help="Chunks retrieved per question (when not reranking)")
    p.add_argument("--retrieval", choices=["dense", "hybrid"], default=d.retrieval, help="hybrid = dense + BM25 (RRF)")
    p.add_argument("--reranker", choices=["none", "local"], default=d.reranker)
    p.add_argument("--candidates-k", type=int, default=d.candidates_k, help="Candidates fetched before reranking")
    p.add_argument("--top-n", type=int, default=d.rerank_top_n, help="Passages kept after reranking")
    p.add_argument("--chunk-size", type=int, default=d.chunk_size)
    p.add_argument("--chunk-overlap", type=int, default=d.chunk_overlap)
    p.add_argument("--max-pages", type=int, default=None, help="Ingest only the first N pages")
    p.add_argument("--pipeline", choices=["v1", "v2"], default="v2", help="v2 = router + agents (default)")
    p.add_argument("--subject", default=None, help="Restrict search to one subject")
    p.add_argument("--ingest", action="store_true", help="(Re)upload notes before chatting")
    p.add_argument("--ask", metavar="QUESTION", help="Ask one question and exit")
    p.add_argument("--timings", action="store_true", help="Print step timings, tokens and cost after each answer")
    p.add_argument("--no-moderation", action="store_true", help="Skip the OpenAI Moderation API check")
    p.add_argument("--no-sources", action="store_true", help="Hide retrieved sources")
    p.add_argument("--delete-index", action="store_true", help="Delete the index and exit")
    return p.parse_args(argv)


def settings_from_args(args: argparse.Namespace) -> Settings:
    base = Settings.from_env()
    base.notes_dir = args.notes_dir
    base.index_name = args.index
    base.embeddings = args.embeddings
    base.llm_model = args.model
    base.k = args.k
    base.retrieval = args.retrieval
    if args.no_moderation:
        base.moderation = False
    base.reranker = args.reranker
    base.candidates_k = args.candidates_k
    base.rerank_top_n = args.top_n
    base.chunk_size = args.chunk_size
    base.chunk_overlap = args.chunk_overlap
    return base


def build_retriever(settings: Settings, ingest: bool = False, max_pages=None):
    """Wire up storage -> (optional ingest) -> NotesRetriever with the configured reranker."""
    from buddy.ingest import ingest_notes
    from buddy.rerank import get_reranker
    from buddy.retrieval import NotesRetriever
    from buddy.vectorstore import get_vectorstore, vector_count

    require_key("OPENAI_API_KEY")
    store, index = get_vectorstore(settings)

    empty = vector_count(index) == 0
    if ingest or empty:
        if empty and not ingest:
            print("[..] Index is empty, ingesting notes first.")
        written = ingest_notes(
            store, settings.notes_dir, settings.chunk_size, settings.chunk_overlap, max_pages
        )
        if written:
            time.sleep(5)  # Pinecone stats are eventually consistent
    if vector_count(index) == 0:
        sys.exit("[error] No notes in the index. Add files to the notes folder and use --ingest.")

    sparse = None
    if settings.retrieval == "hybrid":
        sparse = build_sparse_index(settings, vector_count(index))
    retriever = NotesRetriever(
        store,
        k=settings.k,
        reranker=get_reranker(settings),
        candidates_k=settings.candidates_k,
        top_n=settings.rerank_top_n,
        min_score=settings.min_rerank_score,
        sparse=sparse,
        rrf_k=settings.rrf_k,
        fused_k=settings.fused_k,
    )
    return retriever


def build_sparse_index(settings: Settings, n_indexed: int):
    """BM25 over the same chunks as the Pinecone index (same loader, same chunking).

    The index must have been ingested from the same notes folder; a count mismatch means the keyword
    and vector searches see different corpora, so warn loudly.
    """
    from buddy.ingest import chunk_documents, load_notes
    from buddy.sparse import BM25Index

    docs = load_notes(settings.notes_dir, verbose=False)
    chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        print(f"[warn] Hybrid search: no notes found in {settings.notes_dir}; keyword search is empty.")
    elif len(chunks) != n_indexed:
        print(
            f"[warn] Hybrid search: {len(chunks)} chunks in {settings.notes_dir} but {n_indexed} vectors in the index. "
            "Re-ingest, or pass --notes-dir pointing at the folder the index was built from."
        )
    index = BM25Index(chunks)
    print(f"[ok] Keyword (BM25) index built over {len(index)} chunks")
    return index


def build_buddy(settings: Settings, ingest: bool = False, max_pages=None, subject=None):
    """v1 pipeline: one conversational RAG chain. Shared by the CLI and evaluation."""
    from buddy.qa import StudyBuddy, build_llm

    retriever = build_retriever(settings, ingest, max_pages)
    return StudyBuddy(retriever, build_llm(settings.llm_model), subject=subject)


def build_orchestrator(settings: Settings, ingest: bool = False, max_pages=None):
    """Wire storage -> retriever -> router + agents + guardrails. Used by the CLI, evaluation and the API."""
    from buddy.guardrails import OpenAIModerator
    from buddy.observability import ObservabilityCallback, configure
    from buddy.orchestrator import Orchestrator
    from buddy.qa import build_llm

    configure(settings)  # enables Langfuse export only if its keys are set; local tracing is always on
    callbacks = [ObservabilityCallback()]  # tokens, latency and cost per LLM call
    retriever = build_retriever(settings, ingest, max_pages)

    web = None  # web search is only available when a Tavily key is configured
    if settings.tavily_api_key:
        from buddy.websearch import WebSearchClient

        web = WebSearchClient(settings.tavily_api_key, settings.web_max_results)

    from buddy.uploads import UploadStore

    embeddings = retriever.vectorstore.embeddings  # the same local model the shared index uses
    uploads = UploadStore(settings, embeddings.embed_documents, embeddings.embed_query)
    return Orchestrator(
        retriever,
        router_llm=build_llm(settings.router_model, callbacks=callbacks, timeout=settings.llm_timeout_seconds, max_tokens=settings.router_max_tokens),
        agent_llm=build_llm(settings.llm_model, callbacks=callbacks, timeout=settings.llm_timeout_seconds, max_tokens=settings.agent_max_tokens),
        settings=settings,
        moderator=OpenAIModerator() if settings.moderation else None,
        web=web,
        uploads=uploads,
    )


def build_v2(settings: Settings, ingest: bool = False, max_pages=None, subject=None):
    """v2 pipeline as a stateful conversation (CLI and evaluation)."""
    from buddy.orchestrator import Conversation

    return Conversation(build_orchestrator(settings, ingest, max_pages), subject=subject)


def chat_loop(buddy, show_sources: bool = True, show_timings: bool = False) -> None:
    print(f"\nSmart Study Buddy ready. Ask about your notes.\n{HELP}\n")
    while True:
        try:
            q = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye! Happy studying.")
            return
        if not q:
            continue
        cmd = q.lower()
        if cmd in ("/quit", "/exit", "quit", "exit"):
            print("Bye! Happy studying.")
            return
        if cmd == "/reset":
            buddy.reset()
            print("[ok] Conversation cleared.\n")
            continue
        if cmd == "/sources":
            show_sources = not show_sources
            print(f"[ok] Sources {'on' if show_sources else 'off'}.\n")
            continue
        if cmd == "/help":
            print(HELP + "\n")
            continue
        try:
            answer = buddy.ask(q)
        except Exception as e:
            print(f"[error] {e}\n")
            continue
        intent = getattr(answer, "intent", None)
        tag = f" [{intent}]" if intent else ""
        print(f"\nBuddy{tag} > {answer.text}\n")
        if show_sources:
            print("Sources:\n" + format_sources(answer.sources) + "\n")
        if show_timings:
            print(format_timings(getattr(answer, "trace", None)) + "\n")


def main(argv=None) -> None:
    args = parse_args(argv)
    settings = settings_from_args(args)
    setup_logging(json_logs=settings.log_json, level=settings.log_level)

    if args.delete_index:
        from buddy.vectorstore import delete_index

        ok = delete_index(settings)
        print(f"[ok] Deleted '{settings.index_name}'" if ok else f"[!] '{settings.index_name}' not found")
        return

    build = build_v2 if args.pipeline == "v2" else build_buddy
    buddy = build(settings, ingest=args.ingest, max_pages=args.max_pages, subject=args.subject)

    if args.ask:
        answer = buddy.ask(args.ask)
        print(f"\n{answer.text}\n")
        if not args.no_sources:
            print("Sources:\n" + format_sources(answer.sources))
        if args.timings:
            print(format_timings(getattr(answer, "trace", None)))
        shutdown()
        return

    try:
        chat_loop(buddy, show_sources=not args.no_sources, show_timings=args.timings)
    finally:
        shutdown()  # flush any buffered Langfuse data
