# 🤖 Friday — Your Local AI Knowledge Assistant

<p align="center">
  <b>Your personal AI assistant powered by RAG, AgentScope, and local LLMs.</b>
  <br/>
  Ask questions about your documents and get context-aware, source-grounded answers.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-blue?logo=python" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi" />
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?logo=react" />
  <img src="https://img.shields.io/badge/AgentScope-AI%20Agent-purple" />
  <img src="https://img.shields.io/badge/Ollama-Local%20LLM-black?logo=ollama" />
</p>

---

## 🧭 Navigation

<p align="center">
  <a href="#-about-the-project">About</a> •
  <a href="#-features">Features</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-project-structure">Structure</a> •
  <a href="#-installation--setup">Installation</a> •
  <a href="#-usage">Usage</a> •
  <a href="#-future-improvements">Roadmap</a>
</p>

---

## 🌟 About the Project

**Friday** is a local AI-powered knowledge assistant that combines Retrieval-Augmented Generation (RAG) with an AI agent to answer questions using your own documents.

Instead of relying only on an LLM's pre-trained knowledge, Friday retrieves relevant information from an indexed document collection and uses that context to generate grounded responses.

The project consists of two major components:

- **RAG Engine:** Handles document ingestion, processing, chunking, embeddings, vector storage, and retrieval.
- **Friday Agent:** Connects the RAG system with a conversational AI interface through a FastAPI backend and React frontend.

The goal is to build a modular, extensible, and privacy-conscious AI knowledge assistant.

## ✨ Features

### 📚 Document Intelligence
- Document ingestion and parsing.
- Text cleaning and chunking.
- Embedding generation using Sentence Transformers.
- Vector storage and semantic retrieval with ChromaDB.
- Retrieval of relevant document context.

### 🧠 AI Agent
- Agent-based conversational workflow using AgentScope.
- Local LLM integration through Ollama.
- Context-aware question answering.
- Retrieval-grounded responses.

### 💻 User Interface
- React-based chat interface.
- FastAPI backend.
- Chat interaction and response rendering.
- Retrieval details and source presentation.

## 🏗️ Architecture

```text
                 👤 User
                   |
                   v
          🌐 React Frontend
                   |
                   v
             ⚡ FastAPI
                   |
                   v
          🤖 Friday AI Agent
                   |
                   v
          🔎 RAG Retrieval Engine
                   |
          +--------+--------+
          |                 |
          v                 v
     🗄️ ChromaDB       📄 Documents
          |
          v
    📌 Relevant Context
          |
          v
     🧠 Ollama LLM
          |
          v
    💬 Grounded Answer
```

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend | FastAPI |
| Frontend | React, TypeScript, Vite |
| AI Agent | AgentScope |
| Local LLM | Ollama (Qwen3 1.7B) |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Document Processing | PyMuPDF, PyPDF, python-docx |
| Data Processing | LangChain components |
| Package Management | uv, npm |

## 📂 Project Structure

```text
Friday-Your-Local-AI-Knowledge-Assistant/
│
├── Friday/
│   ├── backend/
│   │   ├── app/
│   │   │   ├── agent/
│   │   │   ├── api/
│   │   │   ├── core/
│   │   │   ├── schemas/
│   │   │   └── services/
│   │   ├── scripts/
│   │   ├── tests/
│   │   └── pyproject.toml
│   │
│   └── frontend/
│       ├── src/
│       │   ├── api/
│       │   ├── components/
│       │   ├── hooks/
│       │   └── types/
│       └── package.json
│
├── Rag/
│   ├── src/rag/
│   ├── tests/
│   ├── scripts/
│   ├── notebook/
│   ├── docs/
│   └── pyproject.toml
│
├── TASK_COMPLETION_REPORT.md
└── README.md
```

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/PrarthanaPanikar/Friday-Your-Local-AI-Knowledge-Assistant.git

cd Friday-Your-Local-AI-Knowledge-Assistant
```

### 2. Set up the RAG environment

```bash
cd Rag

uv sync
```

### 3. Set up the backend

Open another terminal:

```bash
cd Friday/backend

uv sync
```

Configure your environment variables using the provided `.env.example` file.

### 4. Start Ollama

Install Ollama and ensure your selected local model is available.

```bash
ollama pull qwen3:1.7b
ollama serve
```

### 5. Run the FastAPI backend

```bash
cd Friday/backend

uv run uvicorn app.main:app --reload
```

Backend: `http://127.0.0.1:8000`

API documentation: `http://127.0.0.1:8000/docs`

### 6. Run the frontend

Open another terminal:

```bash
cd Friday/frontend

npm install
npm run dev
```

Open the local frontend URL printed by Vite in your terminal.

> Note: Configure the environment variables and backend/frontend connection settings according to the respective project configuration files.

## 💡 Usage

1. Start Ollama and ensure the required model is running.
2. Start the FastAPI backend.
3. Start the React frontend.
4. Interact with Friday through the chat interface.
5. Ask questions and receive answers based on the available indexed document context.

## 🗺️ Future Improvements

- [ ] Complete end-to-end RAG integration with the Friday Agent.
- [ ] Improve conversation memory and context management.
- [ ] Add support for more document formats.
- [ ] Improve retrieval quality and evaluation.
- [ ] Add document management through the UI.
- [ ] Expand local model support.

## 🔐 Privacy & Local Execution

Friday is designed around local AI components. Ollama allows supported language models to run locally, while the RAG engine can store document embeddings in a local ChromaDB collection.

Actual privacy and data flow depend on your configuration and any external services you enable.

## 👩‍💻 Author

**Prarthana Panikar**

Computer Science Engineering Student | AI/ML Enthusiast | Developer

- GitHub: [@PrarthanaPanikar](https://github.com/PrarthanaPanikar)

---

<p align="center">
  ⭐ If you find this project interesting, consider giving it a star!
  <br/>
  Built with 💙 and curiosity for AI.
</p>
