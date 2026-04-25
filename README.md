# RAG Documentation Assistant

A production-ready chatbot that answers questions from your own documents using Retrieval-Augmented Generation (RAG), with source citations and latency tracking.

## Architecture

```
User Query
    │
    ▼
[Streamlit UI] ──► [FastAPI /query]
                        │
                        ▼
               [Embed Query] ──► [ChromaDB Vector Search]
                        │               │
                        │          Top-K Chunks
                        │               │
                        ▼               ▼
               [Build Prompt + Context]
                        │
                        ▼
               [OpenAI / Local LLM]
                        │
                        ▼
               Answer + Citations
```

## Features
- Upload PDF/TXT documents via UI or API
- Semantic search with ChromaDB
- Source citations with page numbers
- Latency tracking (retrieval + LLM time)
- Thumbs up/down feedback collection
- FastAPI backend + Streamlit frontend
- Docker support
- GitHub Actions CI/CD

## Tech Stack
| Component | Tool |
|---|---|
| Orchestration | LangChain |
| Embeddings | sentence-transformers (free, local) |
| Vector DB | ChromaDB |
| LLM | OpenAI gpt-4o-mini |
| API | FastAPI |
| Frontend | Streamlit |
| Container | Docker |

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up environment
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Add your documents
```bash
# Place PDFs or .txt files in:
data/documents/
```

### 4. Ingest documents
```bash
python src/ingest.py
```

### 5. Start the API
```bash
uvicorn api.main:app --reload
```

### 6. Start the UI (new terminal)
```bash
streamlit run app/streamlit_app.py
```

### Or run everything with Docker
```bash
docker-compose up --build
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Check API status |
| POST | `/ingest` | Upload & ingest a document |
| POST | `/query` | Ask a question |
| POST | `/feedback` | Submit thumbs up/down |

### Example query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main topics covered?"}'
```

## Evaluation

Edit `evaluation/test_qa_pairs.json` with your questions, then:
```bash
python evaluation/evaluate.py
```

## Metrics

| Metric | Baseline | After Improvements |
|--------|----------|--------------------|
| Retrieval Recall@5 | — | — |
| Answer Faithfulness | — | — |
| Avg Latency | — | — |

*(Run evaluation to fill in your actual numbers)*

## Project Structure
```
rag-assistant/
├── app/                  # Streamlit frontend
├── src/
│   ├── ingest.py         # Document loading + chunking + embedding
│   ├── retriever.py      # Vector search + reranking
│   ├── chain.py          # RAG chain logic
│   └── prompts.py        # Prompt templates
├── api/
│   └── main.py           # FastAPI endpoints
├── evaluation/
│   ├── test_qa_pairs.json
│   └── evaluate.py
├── tests/
│   └── test_api.py
├── Dockerfile
├── docker-compose.yml
└── README.md
```
