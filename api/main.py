"""
FastAPI backend for the RAG assistant.
"""

import os
import shutil
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from src.ingest import ingest, load_vectorstore
from src.chain import answer_question

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Documentation Assistant",
    description="Ask questions about your documents using AI",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global vectorstore (loaded once at startup)
vectorstore = None
DOCS_DIR = "./data/documents"


@app.on_event("startup")
async def startup_event():
    global vectorstore
    chroma_dir = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
    if Path(chroma_dir).exists():
        logger.info("Loading existing vectorstore...")
        vectorstore = load_vectorstore()
    else:
        logger.info("No vectorstore found. Ingest documents first via POST /ingest")


# --- Request/Response Models ---

class QueryRequest(BaseModel):
    question: str
    source_filter: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    sources: list
    retrieval_time_s: float
    llm_time_s: float
    total_time_s: float
    model: str


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: int  # 1 = thumbs up, -1 = thumbs down
    comment: Optional[str] = None


# --- Endpoints ---

@app.get("/health")
def health():
    return {
        "status": "ok",
        "vectorstore_loaded": vectorstore is not None,
    }


@app.post("/ingest")
async def ingest_documents(file: UploadFile = File(None)):
    """Upload a document and ingest it into the vectorstore."""
    global vectorstore

    if file:
        # Save uploaded file
        dest = Path(DOCS_DIR) / file.filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        logger.info(f"Saved uploaded file: {file.filename}")

    try:
        vectorstore = ingest(DOCS_DIR)
        return {"status": "success", "message": "Documents ingested successfully"}
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Ask a question. Returns answer + source citations + latency metrics."""
    if vectorstore is None:
        raise HTTPException(
            status_code=400,
            detail="No documents ingested yet. POST to /ingest first.",
        )
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = answer_question(
        vectorstore=vectorstore,
        question=request.question,
        source_filter=request.source_filter,
    )
    return result


@app.post("/feedback")
def feedback(request: FeedbackRequest):
    """Collect user thumbs up/down feedback (stored to a JSONL log)."""
    import json
    from datetime import datetime

    log_path = Path("./data/feedback.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "question": request.question,
        "answer": request.answer,
        "rating": request.rating,
        "comment": request.comment,
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return {"status": "recorded"}
