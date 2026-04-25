"""
RAG chain: query → retrieve → generate answer with citations.
"""

import os
import time
import logging
from typing import Dict, Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.vectorstores import Chroma

from src.retriever import retrieve_with_scores, format_context
from src.prompts import SYSTEM_PROMPT, build_user_prompt

load_dotenv()
logger = logging.getLogger(__name__)

LLM_MODEL = os.getenv("LLM_MODEL", "mistralai/mistral-7b-instruct:free")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")


def get_llm() -> ChatOpenAI:
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY not set in .env")
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=0,
        max_tokens=1024,
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
        default_headers={
            # OpenRouter recommends these headers
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "RAG Documentation Assistant",
        },
    )


def answer_question(
    vectorstore: Chroma,
    question: str,
    source_filter: str = None,
) -> Dict[str, Any]:
    """
    Full RAG pipeline:
    1. Retrieve top-k chunks
    2. Format context
    3. Call LLM
    4. Return answer + sources + metrics
    """
    start = time.time()

    # 1. Retrieve
    results = retrieve_with_scores(vectorstore, question)
    retrieval_time = time.time() - start

    if not results:
        return {
            "answer": "I don't have enough information to answer this question.",
            "sources": [],
            "retrieval_time_s": retrieval_time,
            "llm_time_s": 0,
            "total_time_s": time.time() - start,
        }

    # 2. Build context
    docs = [doc for doc, _ in results]
    scores = [round(score, 4) for _, score in results]
    context = format_context(docs)

    # 3. Call LLM
    llm_start = time.time()
    llm = get_llm()
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=build_user_prompt(question, context)),
    ]
    response = llm.invoke(messages)
    llm_time = time.time() - llm_start

    # 4. Build sources list
    sources = []
    for doc, score in zip(docs, scores):
        sources.append({
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "?"),
            "score": score,
            "snippet": doc.page_content[:300] + "...",
        })

    total_time = time.time() - start
    logger.info(f"Query answered in {total_time:.2f}s (retrieval: {retrieval_time:.2f}s, llm: {llm_time:.2f}s)")

    return {
        "answer": response.content,
        "sources": sources,
        "retrieval_time_s": round(retrieval_time, 3),
        "llm_time_s": round(llm_time, 3),
        "total_time_s": round(total_time, 3),
        "model": LLM_MODEL,
    }
