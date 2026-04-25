"""
Retrieval logic: vector search + optional reranking.
"""

import os
from typing import List, Tuple

from langchain_community.vectorstores import Chroma  # noqa: F401
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

TOP_K = int(os.getenv("TOP_K_CHUNKS", 5))


def retrieve_chunks(vectorstore: Chroma, query: str, k: int = TOP_K) -> List[Document]:
    """Basic vector similarity search."""
    results = vectorstore.similarity_search(query, k=k)
    return results


def retrieve_with_scores(
    vectorstore: Chroma, query: str, k: int = TOP_K
) -> List[Tuple[Document, float]]:
    """Vector search with similarity scores."""
    results = vectorstore.similarity_search_with_relevance_scores(query, k=k)
    return results


def retrieve_with_metadata_filter(
    vectorstore: Chroma,
    query: str,
    source_filter: str = None,
    k: int = TOP_K,
) -> List[Document]:
    """Retrieve chunks filtered by source document name."""
    where = {"source": source_filter} if source_filter else None
    results = vectorstore.similarity_search(query, k=k, filter=where)
    return results


def format_context(docs: List[Document]) -> str:
    """Format retrieved chunks into a single context string for the LLM."""
    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[Source {i}: {source}, page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)
