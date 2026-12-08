# Friday â€” Local RAG-Powered AI Assistant

Friday is a fully local AI assistant built on a traditional RAG pipeline and
the AgentScope 2.0 framework. All inference runs through Ollama; no cloud APIs
are required.

## Project layout

```
Rag_FileA/
â”œâ”€â”€ Rag/                    RAG pipeline package (Stages A-G)
â”‚   â”œâ”€â”€ src/rag/            Python source
â”‚   â”œâ”€â”€ data/               PDF and text source documents
â”‚   â”œâ”€â”€ vector_store/       Persistent ChromaDB storage
â”‚   â””â”€â”€ tests/              All RAG-layer tests
â”‚
â””â”€â”€ Friday/
    â”œâ”€â”€ backend/            FastAPI + AgentScope backend
    â”‚   â”œâ”€â”€ app/            Application code
    â”‚   â””â”€â”€ tests/          Backend tests
    â”œâ”€â”€ frontend/           React + TypeScript + Vite UI  (Phase 6)
    â”œâ”€â”€ .env.example        Environment variable reference
    â””â”€â”€ README.md           This file
```

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- [Ollama](https://ollama.ai/) with `qwen3:1.7b` pulled

```powershell
ollama pull qwen3:1.7b
```

## Setup

```powershell
# 1. Install RAG package dependencies
cd Rag
uv sync

# 2. Install backend dependencies
cd ..\Friday\backend
uv sync

# 3. Copy and edit environment config
cp ..\.env.example ..\.env
# Edit .env with your settings
```

## Running tests

```powershell
# RAG pipeline tests (fast, no model download)
cd Rag
uv run pytest tests/ -m "not slow" -v

# RAG pipeline tests including slow/integration tests
uv run pytest tests/ -v

# Backend tests (Phase 5+)
cd ..\Friday\backend
uv run pytest tests/ -v
```

## Development phases

| Phase | Status | Description |
|-------|--------|-------------|
| 1 | âœ… Done | Existing RAG project inspection |
| 2 | âœ… Done | RAG pipeline Stages B-G |
| 3 | Pending | Ollama verification |
| 4 | Pending | AgentScope Friday agent |
| 5 | Pending | FastAPI backend |
| 6 | Pending | React frontend |
| 7 | Pending | End-to-end tests |

## ChromaDB distance semantics

The vector store uses cosine distance (`hnsw:space=cosine`):

```
distance = 1 âˆ’ cosine_similarity    (range 0 â†’ 2)
```

| distance | cosine_sim | meaning |
|----------|-----------|---------|
| 0.0 | 1.0 | identical |
| 1.0 | 0.0 | orthogonal (unrelated) |
| 2.0 | âˆ’1.0 | opposite |

The `RAG_SIMILARITY_THRESHOLD` env var sets the maximum allowed distance.
Default `0.7` keeps chunks with cosine_sim > 0.3 (moderate relevance).
