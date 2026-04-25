"""
Document ingestion pipeline.
Loads PDFs/text files, chunks them, embeds, and stores in ChromaDB.
"""

import os
import logging
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 64))


def get_embeddings():
    """Load local embedding model (no API key required)."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_documents(docs_dir: str) -> List:
    """Load all PDF and text documents from a directory."""
    docs_path = Path(docs_dir)
    all_docs = []

    # Load PDFs
    pdf_files = list(docs_path.glob("**/*.pdf"))
    for pdf_file in pdf_files:
        logger.info(f"Loading PDF: {pdf_file.name}")
        loader = PyPDFLoader(str(pdf_file))
        docs = loader.load()
        # Add source metadata
        for doc in docs:
            doc.metadata["source"] = pdf_file.name
            doc.metadata["file_type"] = "pdf"
        all_docs.extend(docs)

    # Load text files
    txt_files = list(docs_path.glob("**/*.txt"))
    for txt_file in txt_files:
        logger.info(f"Loading TXT: {txt_file.name}")
        loader = TextLoader(str(txt_file))
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = txt_file.name
            doc.metadata["file_type"] = "txt"
        all_docs.extend(docs)

    logger.info(f"Loaded {len(all_docs)} document pages total")
    return all_docs


def chunk_documents(documents: List) -> List:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info(f"Created {len(chunks)} chunks from {len(documents)} pages")
    return chunks


def ingest(docs_dir: str = "./data/documents") -> Chroma:
    """Full ingestion pipeline: load → chunk → embed → store."""
    # 1. Load
    documents = load_documents(docs_dir)
    if not documents:
        raise ValueError(f"No documents found in {docs_dir}")

    # 2. Chunk
    chunks = chunk_documents(documents)

    # 3. Embed + store
    logger.info(f"Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}...")
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    logger.info(f"Stored {len(chunks)} chunks in ChromaDB at {CHROMA_PERSIST_DIR}")
    return vectorstore


def load_vectorstore() -> Chroma:
    """Load an existing ChromaDB vectorstore from disk."""
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
    )


if __name__ == "__main__":
    ingest()
