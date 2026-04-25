# RAG Documentation Assistant — Technical Documentation

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture Overview](#2-architecture-overview)
3. [Workflow: Document Ingestion](#3-workflow-document-ingestion)
4. [Workflow: Query & Answer](#4-workflow-query--answer)
5. [Component Reference](#5-component-reference)
6. [API Reference](#6-api-reference)
7. [Configuration](#7-configuration)
8. [Running the Project](#8-running-the-project)
9. [Project Structure](#9-project-structure)
10. [Tech Stack](#10-tech-stack)

---

## 1. Project Overview

The RAG Documentation Assistant is a question-answering chatbot that reads your own PDF and text documents and answers questions about them — grounding every response in the actual document content with source citations and page numbers.

It is built on the **RAG (Retrieval-Augmented Generation)** pattern:
- Documents are broken into chunks and stored in a vector database.
- When a question arrives, semantically similar chunks are retrieved.
- Those chunks are passed as context to a Large Language Model (LLM).
- The LLM generates an answer that cites the source documents.

This approach means the LLM never makes up facts from its training data — it is strictly constrained to what is in your documents.

---

## 2. Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│                        INGESTION PIPELINE                    │
│                                                              │
│  PDFs / TXT files                                            │
│       │                                                      │
│       ▼                                                      │
│  [PyPDFLoader / TextLoader]  ──► Load raw text + metadata    │
│       │                                                      │
│       ▼                                                      │
│  [RecursiveCharacterTextSplitter]  ──► Chunk (512 tokens,    │
│                                         64 overlap)          │
│       │                                                      │
│       ▼                                                      │
│  [HuggingFace Embeddings]  ──► Convert chunks to vectors     │
│  (all-MiniLM-L6-v2, runs locally, no API key needed)        │
│       │                                                      │
│       ▼                                                      │
│  [ChromaDB]  ──► Persist vectors + metadata to disk         │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│                        QUERY PIPELINE                        │
│                                                              │
│  User types a question in Streamlit UI                       │
│       │                                                      │
│       ▼                                                      │
│  [Streamlit]  ──► POST /query  ──► [FastAPI]                 │
│                                         │                    │
│                                         ▼                    │
│                               Embed the question             │
│                               (same model as ingestion)      │
│                                         │                    │
│                                         ▼                    │
│                               [ChromaDB similarity search]   │
│                               Top-K most relevant chunks     │
│                                         │                    │
│                                         ▼                    │
│                               Build prompt:                  │
│                               System prompt + context chunks │
│                               + user question                │
│                                         │                    │
│                                         ▼                    │
│                               [OpenRouter LLM]               │
│                               (via OpenAI-compatible API)    │
│                                         │                    │
│                                         ▼                    │
│                               Answer + source citations      │
│                               + latency metrics              │
│                                         │                    │
│                                         ▼                    │
│                               [Streamlit]  ──► Rendered to   │
│                                               user with      │
│                                               sources panel  │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. Workflow: Document Ingestion

Ingestion is a one-time (or on-demand) process that prepares your documents for semantic search.

### Step 1 — Load Documents (`src/ingest.py: load_documents`)

- Scans `data/documents/` for all `.pdf` and `.txt` files.
- PDFs are loaded with `PyPDFLoader` (from `langchain-community`), which extracts text page by page.
- Text files are loaded with `TextLoader`.
- Metadata is attached to each page: `source` (filename) and `file_type`.

### Step 2 — Chunk Documents (`src/ingest.py: chunk_documents`)

Long documents are split into overlapping chunks so that:
- Each chunk fits within the LLM's context window.
- Overlapping boundaries prevent relevant content from being cut off mid-sentence.

| Setting | Default | Env Variable |
|---|---|---|
| Chunk size | 512 characters | `CHUNK_SIZE` |
| Overlap | 64 characters | `CHUNK_OVERLAP` |

The splitter tries to break on `\n\n`, then `\n`, then `.`, then spaces — preserving sentence boundaries wherever possible.

### Step 3 — Embed Chunks (`src/ingest.py: ingest`)

Each chunk is converted to a **dense vector** (a list of 384 numbers) using:

```
Model: sentence-transformers/all-MiniLM-L6-v2
```

This model runs **entirely locally** — no API key or internet connection required after the first download. Embeddings capture semantic meaning, so chunks that are conceptually similar to a question will have vectors close together in space.

### Step 4 — Store in ChromaDB (`src/ingest.py: ingest`)

Chunks (text + vector + metadata) are persisted to disk in `data/chroma_db/`. ChromaDB is an embedded vector database — no separate database server is required.

On the next startup, the stored vectorstore is loaded directly from disk (`load_vectorstore`), so ingestion only needs to run once per document set.

---

## 4. Workflow: Query & Answer

Every question goes through five stages in the RAG chain.

### Stage 1 — Receive Question

The Streamlit frontend sends a `POST /query` request to FastAPI with:
```json
{
  "question": "What are the main responsibilities listed?",
  "source_filter": null
}
```

### Stage 2 — Retrieve Relevant Chunks (`src/retriever.py`)

The question is embedded using the **same model** used during ingestion (critical — the vector spaces must match). ChromaDB performs a cosine similarity search and returns the top-K most semantically similar chunks.

```python
results = vectorstore.similarity_search_with_relevance_scores(query, k=5)
```

Each result is a `(Document, score)` pair. Documents carry metadata: `source`, `page`, and the raw chunk text.

If a `source_filter` is provided, the search is restricted to chunks from that specific file.

### Stage 3 — Format Context (`src/retriever.py: format_context`)

Retrieved chunks are assembled into a single context string, labelled by source:

```
[Source 1: resume.pdf, page 0]
<chunk text>

---

[Source 2: resume.pdf, page 1]
<chunk text>
```

### Stage 4 — Call the LLM (`src/chain.py`)

Two messages are sent to the LLM:

**System prompt** (from `src/prompts.py`):
> You are a helpful assistant that answers questions strictly using the provided context. Only use information from the provided context. Always cite which source your answer comes from. If the context does not contain enough information, say so.

**User prompt**:
```
Context from documents:
[formatted chunks]

Question: <user's question>

Answer (with citations):
```

The LLM is accessed via **OpenRouter** using the OpenAI-compatible API. OpenRouter acts as a proxy to hundreds of models (including free ones). The current model is configured in `.env`.

### Stage 5 — Return Response

The API returns:
```json
{
  "answer": "Based on [Source: resume.pdf, page 0], the main responsibilities include...",
  "sources": [
    {
      "source": "resume.pdf",
      "page": 0,
      "score": 0.82,
      "snippet": "First 300 characters of the chunk..."
    }
  ],
  "retrieval_time_s": 0.18,
  "llm_time_s": 22.4,
  "total_time_s": 22.6,
  "model": "nvidia/nemotron-nano-12b-v2-vl:free"
}
```

The Streamlit UI renders the answer in a chat bubble, shows the sources in a collapsible panel, displays latency metrics, and offers thumbs up/down feedback buttons.

---

## 5. Component Reference

### `src/ingest.py`

| Function | Purpose |
|---|---|
| `get_embeddings()` | Loads the local HuggingFace embedding model |
| `load_documents(docs_dir)` | Reads all PDFs and TXT files from a directory |
| `chunk_documents(documents)` | Splits pages into overlapping chunks |
| `ingest(docs_dir)` | Full pipeline: load → chunk → embed → store |
| `load_vectorstore()` | Loads an existing ChromaDB from disk |

### `src/retriever.py`

| Function | Purpose |
|---|---|
| `retrieve_chunks(vectorstore, query, k)` | Basic similarity search, returns Documents |
| `retrieve_with_scores(vectorstore, query, k)` | Similarity search with relevance scores |
| `retrieve_with_metadata_filter(...)` | Search filtered to a specific source file |
| `format_context(docs)` | Formats retrieved chunks into a labelled context string |

### `src/chain.py`

| Function | Purpose |
|---|---|
| `get_llm()` | Creates a `ChatOpenAI` client pointing to OpenRouter |
| `answer_question(vectorstore, question, source_filter)` | Full RAG pipeline — returns answer + sources + metrics |

### `src/prompts.py`

| Symbol | Purpose |
|---|---|
| `SYSTEM_PROMPT` | Instructs the LLM to answer only from context and cite sources |
| `build_user_prompt(question, context)` | Assembles the final user message sent to the LLM |

### `api/main.py`

FastAPI application. Loads the vectorstore once at startup and keeps it in memory for all requests.

### `app/streamlit_app.py`

Streamlit chat UI. Communicates with the FastAPI backend via HTTP. Maintains chat history in session state.

---

## 6. API Reference

### `GET /health`

Returns the API status and whether a vectorstore is loaded.

**Response:**
```json
{
  "status": "ok",
  "vectorstore_loaded": true
}
```

---

### `POST /ingest`

Uploads a document and triggers ingestion into ChromaDB. Accepts a multipart file upload. If no file is provided, re-ingests all documents already in `data/documents/`.

**Request:** `multipart/form-data` with optional `file` field (PDF or TXT).

**Response:**
```json
{
  "status": "success",
  "message": "Documents ingested successfully"
}
```

---

### `POST /query`

Asks a question against the ingested documents.

**Request:**
```json
{
  "question": "What tools are listed in the resume?",
  "source_filter": "resume.pdf"
}
```

`source_filter` is optional. When provided, only chunks from that file are searched.

**Response:**
```json
{
  "answer": "string",
  "sources": [
    {
      "source": "filename.pdf",
      "page": 0,
      "score": 0.85,
      "snippet": "string"
    }
  ],
  "retrieval_time_s": 0.18,
  "llm_time_s": 22.4,
  "total_time_s": 22.6,
  "model": "nvidia/nemotron-nano-12b-v2-vl:free"
}
```

---

### `POST /feedback`

Records a thumbs up or thumbs down rating. Appended to `data/feedback.jsonl`.

**Request:**
```json
{
  "question": "string",
  "answer": "string",
  "rating": 1,
  "comment": "optional string"
}
```

`rating` is `1` for thumbs up, `-1` for thumbs down.

---

## 7. Configuration

All configuration lives in `.env`. Copy `.env.example` to get started.

| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | — | Your OpenRouter API key (required) |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter endpoint |
| `LLM_MODEL` | `nvidia/nemotron-nano-12b-v2-vl:free` | Model identifier on OpenRouter |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | Where ChromaDB stores vectors |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `TOP_K_CHUNKS` | `5` | Number of chunks retrieved per query |
| `CHUNK_SIZE` | `512` | Max characters per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between adjacent chunks |

### Choosing a model on OpenRouter

OpenRouter supports hundreds of models. Free models require no payment but may be rate-limited. To list currently available free models:

```bash
curl https://openrouter.ai/api/v1/models \
  -H "Authorization: Bearer $OPENROUTER_API_KEY" \
  | python -c "import sys,json; [print(m['id']) for m in json.load(sys.stdin)['data'] if ':free' in m['id']]"
```

---

## 8. Running the Project

### Prerequisites

- Python 3.10+
- An OpenRouter API key (free at openrouter.ai)

### Setup

```bash
# 1. Create virtual environment
python -m venv .venv

# 2. Activate it
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
pip install pypdf langchain-text-splitters langchain-huggingface

# 4. Configure environment
cp .env.example .env
# Edit .env and set your OPENROUTER_API_KEY
```

### Ingest Documents

```bash
# Place your PDFs or TXT files in:
data/documents/

# Then run ingestion:
python src/ingest.py
# Or trigger via API after starting the server (see below)
```

### Start the API Server

```bash
python -m uvicorn api.main:app --port 8000
```

### Start the Streamlit UI (separate terminal)

```bash
streamlit run app/streamlit_app.py
```

Open **http://localhost:8501** in your browser.

### Using Docker

```bash
docker-compose up --build
```

This starts both the API (port 8000) and Streamlit UI (port 8501) in containers.

---

## 9. Project Structure

```
rag-assistant/
│
├── app/
│   └── streamlit_app.py       # Chat UI — talks to FastAPI backend
│
├── src/
│   ├── ingest.py              # Document loading, chunking, embedding, ChromaDB storage
│   ├── retriever.py           # Vector similarity search + context formatting
│   ├── chain.py               # Full RAG pipeline — retrieve → prompt → LLM → response
│   └── prompts.py             # System prompt and user prompt template
│
├── api/
│   └── main.py                # FastAPI app with /health, /ingest, /query, /feedback
│
├── evaluation/
│   ├── evaluate.py            # Runs test Q&A pairs, measures answer overlap + latency
│   └── test_qa_pairs.json     # Sample questions and expected answers
│
├── tests/
│   └── test_api.py            # Pytest tests for all API endpoints
│
├── data/                      # Created at runtime
│   ├── documents/             # Place your PDFs and TXT files here
│   ├── chroma_db/             # ChromaDB vector store (auto-generated after ingestion)
│   └── feedback.jsonl         # Feedback log (auto-generated)
│
├── Dockerfile                 # Container definition for the API
├── docker-compose.yml         # Runs API + Streamlit together
├── .github/workflows/ci.yml   # GitHub Actions: lint + test on push/PR
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
└── .env                       # Your local config (never commit this)
```

---

## 10. Tech Stack

| Layer | Technology | Why |
|---|---|---|
| **Orchestration** | LangChain | Standardized interfaces for loaders, splitters, vectorstores, and LLMs |
| **Embeddings** | sentence-transformers `all-MiniLM-L6-v2` | Free, runs locally, good semantic quality for English text |
| **Vector Database** | ChromaDB | Embedded (no server needed), persists to disk, easy integration with LangChain |
| **LLM** | OpenRouter (configurable model) | Single API key, access to 100+ models including free tiers |
| **API** | FastAPI + Uvicorn | Fast async Python API, automatic OpenAPI docs at `/docs` |
| **Frontend** | Streamlit | Rapid Python-native chat UI with no JavaScript required |
| **Containerization** | Docker + docker-compose | Consistent environment across machines |
| **CI/CD** | GitHub Actions | Lint and test on every push and pull request |
