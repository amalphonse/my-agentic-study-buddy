"""Embedding model and Pinecone index: the storage layer."""

from __future__ import annotations

import sys
import time

from buddy.config import Settings, require_key


def build_embeddings(settings: Settings):
    if settings.embeddings == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=settings.embedding_model)
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=settings.embedding_model)


def _client():
    from pinecone import Pinecone

    return Pinecone(api_key=require_key("PINECONE_API_KEY"))


def connect_index(settings: Settings, create: bool = True):
    """Return a Pinecone Index handle, creating the serverless index if needed."""
    from pinecone import ServerlessSpec

    pc = _client()
    name, dim = settings.index_name, settings.embedding_dim
    existing = [i.name for i in pc.list_indexes()]

    if name in existing:
        idx_dim = pc.describe_index(name).dimension
        if idx_dim != dim:
            sys.exit(
                f"[error] Index '{name}' has dimension {idx_dim}, but '{settings.embedding_model}' "
                f"produces {dim}. Use another --index, switch --embeddings, or --delete-index first."
            )
    elif create:
        print(f"[..] Creating serverless index '{name}' (dim {dim}, cosine)...")
        pc.create_index(
            name=name,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.cloud, region=settings.region),
        )
        while not pc.describe_index(name).status["ready"]:
            time.sleep(3)
        print(f"[ok] Index '{name}' is ready")
    else:
        sys.exit(f"[error] Index '{name}' does not exist.")

    return pc.Index(name)


def get_vectorstore(settings: Settings):
    """Return (LangChain vector store, raw Pinecone index)."""
    from langchain_pinecone import PineconeVectorStore

    index = connect_index(settings)
    store = PineconeVectorStore(index=index, embedding=build_embeddings(settings))
    print(f"[ok] Index '{settings.index_name}' with {settings.embedding_model}")
    return store, index


def vector_count(index) -> int:
    return index.describe_index_stats().total_vector_count


def delete_index(settings: Settings) -> bool:
    pc = _client()
    if settings.index_name in [i.name for i in pc.list_indexes()]:
        pc.delete_index(settings.index_name)
        return True
    return False
