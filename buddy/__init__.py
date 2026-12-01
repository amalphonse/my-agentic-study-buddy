"""Smart Study Buddy: RAG over your lecture notes.

Module map (each layer only depends on the ones above it):

    config       Settings loaded from .env / environment
    vectorstore  Embedding model + Pinecone index connection
    ingest       Load notes -> clean -> chunk -> upsert
    retrieval    NotesRetriever.search(): the single entry point to your notes
                 (in v2 this is the tool agents call)
    qa           StudyBuddy: conversational Q&A on top of the retriever
    cli          Command-line interface
    evaluation   Baseline scoring against a question set
"""

from buddy.config import Settings
from buddy.retrieval import NotesRetriever, Passage
from buddy.qa import Answer, StudyBuddy

__all__ = ["Settings", "NotesRetriever", "Passage", "StudyBuddy", "Answer"]
