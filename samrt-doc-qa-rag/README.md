# 🔍 Smart Document Q&A — RAG with Endee Vector DB

> **Retrieval-Augmented Generation** pipeline that lets you ask natural-language questions about
> your own documents, powered by the [Endee](https://endee.io) high-performance vector database.

[![CI](https://github.com/<YOUR_USERNAME>/smart-doc-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/<YOUR_USERNAME>/smart-doc-qa/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Endee](https://img.shields.io/badge/Vector%20DB-Endee-orange)](https://github.com/endee-io/endee)

---

## 📖 Overview

**Smart Document Q&A** is an end-to-end RAG (Retrieval-Augmented Generation) application that:

1. **Ingests** text documents (`.txt`, `.md`, `.json`) — chunks, embeds, and stores them in Endee.
2. **Retrieves** the most semantically relevant passages for any user query using Endee's ANN search.
3. **Generates** a grounded, cited answer using an LLM (GPT-4o-mini if `OPENAI_API_KEY` is set, otherwise a local extractive heuristic).

It ships both a **CLI** and a polished **Streamlit web UI**.

### Key Features

| Feature | Detail |
|---|---|
| 🗄 Vector Store | Endee (INT8, cosine similarity, ANN) |
| 🤗 Embeddings | `all-MiniLM-L6-v2` (384-dim, local, no API key) |
| 🧠 LLM | OpenAI GPT-4o-mini (optional) or extractive fallback |
| 🖥 UI | Streamlit chat interface with source citations |
| 🐳 Deployment | Docker Compose — one command to start everything |
| ✅ Tests | Pytest unit tests for chunking, loading, embedding |
| 🔁 CI | GitHub Actions — runs tests on every push |

---

## 🏗 Architecture & Design

```
┌──────────────────────────────────────────────────────────────┐
│                     Smart Document Q&A                       │
│                                                              │
│  ┌──────────┐   chunk + embed   ┌────────────────────────┐  │
│  │ Documents│ ────────────────► │   Endee Vector DB      │  │
│  └──────────┘                   │  (cosine, INT8, ANN)   │  │
│                                 └────────────┬───────────┘  │
│                                              │ top-K query  │
│  ┌──────────┐   embed query    ┌─────────────▼───────────┐  │
│  │  User    │ ────────────────►│   Retriever             │  │
│  │  Query   │                  │   (nearest-neighbour)   │  │
│  └──────────┘                  └─────────────┬───────────┘  │
│                                              │ passages     │
│                                 ┌────────────▼───────────┐  │
│                                 │  LLM / Heuristic       │  │
│                                 │  (answer generation)   │  │
│                                 └────────────┬───────────┘  │
│                                              │ answer       │
│                                 ┌────────────▼───────────┐  │
│                                 │  Streamlit UI / CLI    │  │
│                                 └────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

### Component Breakdown

| Component | File | Responsibility |
|---|---|---|
| RAG Pipeline | `src/rag_pipeline.py` | Chunking, embedding, Endee I/O, answer generation |
| CLI | `main.py` | `ingest`, `ask`, `interactive` sub-commands |
| Web UI | `app.py` | Streamlit chat interface |
| Tests | `tests/test_pipeline.py` | Unit tests (no Endee server required) |
| Docker | `docker-compose.yml` | Endee + App as a single stack |
| CI | `.github/workflows/ci.yml` | Automated test runs |

---

## ⚡ Endee Usage

This project uses **Endee** as its sole vector store. Here is how each part of the Endee SDK
is used:

### 1. Connecting

```python
from endee import Endee

client = Endee()                              # no auth (development)
client = Endee("your-secret-token")          # with auth token
client.set_base_url("http://localhost:8080/api/v1")
```

### 2. Creating an Index

```python
from endee import Precision

client.create_index(
    name="smart_doc_qa",
    dimension=384,          # must match embedding model output
    space_type="cosine",    # cosine | dot | euclidean
    precision=Precision.INT8,  # 4× memory saving vs float32
)
```

### 3. Upserting Vectors (Ingestion)

```python
index = client.get_index(name="smart_doc_qa")

index.upsert([
    {
        "id": "chunk_0",
        "vector": [...],          # list[float], length == dimension
        "meta": {
            "filename": "guide.md",
            "chunk_index": 0,
            "text": "Vector databases store embeddings ...",
        },
    },
    # ... more records
])
```

### 4. Querying (Retrieval)

```python
results = index.query(
    vector=query_embedding,   # embed the user's question first
    top_k=5,
)

for r in results:
    print(r["meta"]["text"])    # retrieved passage
    print(r["meta"]["filename"])
```

### 5. Managing Indexes

```python
indexes = client.list_indexes()   # list all indexes
client.delete_index("smart_doc_qa")
```

---

## 🚀 Setup & Quick Start

### Prerequisites

- Python 3.10+
- [Docker](https://docs.docker.com/get-docker/) + [Docker Compose v2](https://docs.docker.com/compose/install/)
- (Optional) OpenAI API key for GPT-4o-mini answers

### Option A — Docker Compose (recommended)

```bash
# 1. Clone your forked repository
git clone https://github.com/<YOUR_USERNAME>/smart-doc-qa.git
cd smart-doc-qa

# 2. (Optional) set OpenAI key
export OPENAI_API_KEY=sk-...

# 3. Start Endee + the web app
docker compose up -d

# 4. Open the UI
open http://localhost:8501
```

Click **"Ingest / Re-index documents"** in the sidebar to index the sample docs, then start asking questions!

### Option B — Local Python

```bash
# 1. Start Endee only
docker compose up -d endee

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Ingest sample documents
python main.py ingest --docs data/sample_docs

# 4a. Ask a question (CLI)
python main.py ask "What is a vector database?" --sources

# 4b. Or start the web UI
streamlit run app.py

# 4c. Or start the interactive REPL
python main.py interactive
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `ENDEE_HOST` | `http://localhost:8080` | Endee server URL |
| `ENDEE_AUTH_TOKEN` | `` (empty) | Auth token if Endee auth is enabled |
| `OPENAI_API_KEY` | `` (empty) | OpenAI key — enables GPT-4o-mini answers |

---

## 🗂 Project Structure

```
smart-doc-qa/
├── src/
│   └── rag_pipeline.py        # Core RAG pipeline (Endee + embeddings + LLM)
├── data/
│   └── sample_docs/           # Drop your .txt / .md / .json files here
│       ├── vector_databases.md
│       ├── rag_explained.md
│       └── ai_agents_memory.md
├── tests/
│   └── test_pipeline.py       # Pytest unit tests
├── .github/
│   └── workflows/
│       └── ci.yml             # GitHub Actions CI
├── main.py                    # CLI entrypoint
├── app.py                     # Streamlit web UI
├── docker-compose.yml         # Endee + App stack
├── Dockerfile                 # App container image
├── requirements.txt
└── README.md
```

---

## 🧪 Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

The unit tests cover chunking, document loading, context building, the extractive heuristic,
and the Sentence-Transformer embedder — **no running Endee server required**.

---

## 📸 Screenshots

> **CLI ingest:**
> ```
> $ python main.py ingest --docs data/sample_docs
> ✅  Ingested 47 chunk(s) into Endee.
> ```

> **CLI ask:**
> ```
> $ python main.py ask "How does RAG reduce hallucinations?" --sources
> 📄 Answer: RAG reduces hallucinations by grounding the LLM prompt in retrieved
>    factual passages, so the model can only reference information present in the
>    retrieved context rather than relying solely on its training weights.
> 📂 Sources: rag_explained.md
> ⏱  Latency: 342.1 ms
> ```

---

## 🤝 Contributing

Pull requests are welcome! Please open an issue first to discuss what you would like to change.

---

## 📄 License

MIT — see [LICENSE](LICENSE).

---

## 🙏 Acknowledgements

- [Endee.io](https://endee.io) — high-performance vector database (this project was built using the forked Endee repository as required)
- [Sentence-Transformers](https://www.sbert.net/) — open-source embedding models
- [OpenAI](https://openai.com/) — optional LLM backend
- [Streamlit](https://streamlit.io/) — frictionless Python web UI#   e n d e e - a i - p r o j e c t  
 #   e n d e e - a i - p r o j e c t  
 