# Hybrid RAG Pipeline — Portfolio Case Study

**Production-grade hybrid retrieval system** built on *Automate the Boring Stuff with Python* (`test.pdf`), evaluated against a 30-question Golden Q&A suite. Fully local embeddings via Ollama (`dengcao/Qwen3-Embedding-0.6B:Q8_0`), synced FAISS `IndexFlatIP` + code-aware BM25, RRF fusion, NVIDIA `nemotron-3.5-rerank-1b` reranking, grounded Groq generation with batched LLM-as-judge citation verification, and a 3-part composite confidence scorer with a structured "I don't know" gate.

---

## Headline Metrics (30-question Golden Q&A suite)

| Metric | Value |
|--------|-------|
| Source document | `test.pdf` — *Automate the Boring Stuff with Python* |
| Golden Q&A pairs | 30 |
| Embedding model | `dengcao/Qwen3-Embedding-0.6B:Q8_0` (local Ollama, 1024-d) |
| Vector store | FAISS `IndexFlatIP` (L2-normalized → exact cosine) + BM25Okapi |
| Reranker | NVIDIA `nemotron-3.5-rerank-1b` |
| Generator | Groq (`qwen/qwen3.8-27b`) |
| **Winning chunking strategy** | **semantic** (composite **0.6876**) |
| Semantic — answer correctness | 0.5833 (58.33%) |
| Semantic — faithfulness | 1.0 (100%) |
| Semantic — retrieval relevance | 0.26 (26%) |
| Semantic — citation accuracy | 0.8028 (80.28%) |

*Metrics read directly from `data/eval/chunking_benchmark_report.json`. No invented numbers.*

---

## Architecture

```mermaid
flowchart TD
    CLI["CLI: scripts/index_pdf.py"] -->|ingest| Loader
    UI["Frontend: frontend/app.py"] -->|query| API["API: src/api/main.py"]
    BenchCLI["Eval: src/eval/benchmark.py"] -->|semantic| RetrievalEntry

    RawPDF[("data/raw/test.pdf")] --> Loader["src/ingestion/loader.py"]
    Loader --> Processed[("data/processed/test.json")]
    Processed --> Chunker["src/ingestion/chunker.py<br/>fixed, structure, semantic"]
    Chunker --> Dedup["src/ingestion/deduplicator.py"]
    Dedup --> Embed["src/ingestion/embeddings.py"]
    Dedup --> Indexer["src/ingestion/indexer.py"]
    Embed --> Indexer
    Indexer --> FAISS[("data/indexes/*/index.faiss")]
    Indexer --> BM25Store[("data/indexes/*/bm25_index.pkl")]
    Indexer --> ChunksStore[("data/indexes/*/chunks.jsonl")]

    API --> SelectStrategy{"Index Strategy?"}
    SelectStrategy -->|fixed / structure / semantic| RetrievalEntry["Hybrid Query Dispatch"]
    RetrievalEntry --> Dense
    RetrievalEntry --> Sparse

    subgraph PipelineNodes["Retrieval, Generation & Verification"]
        Dense["src/retrieval/dense.py"]
        Sparse["src/retrieval/sparse.py"]
        Hybrid["src/retrieval/hybrid.py"]
        Rerank["src/retrieval/reranker.py"]
        Generate["src/generation/generator.py"]
        Verify["src/generation/verifier.py"]
        Confidence["src/generation/confidence.py"]
    end

    Dense --> Hybrid
    Sparse --> Hybrid
    Hybrid --> Rerank
    Rerank --> Generate
    Generate --> Verify
    Verify --> Confidence
    Confidence --> End[("END: verified answer + confidence")]

    Dense -.-> FAISS
    Sparse -.-> BM25Store
    Hybrid -.-> ChunksStore

    GoldenQA[("data/eval/golden_qa.json")] --> BenchCLI
    Confidence -.->|eval outputs| Metrics["src/eval/metrics.py"]
    BenchCLI --> Metrics
    Metrics --> Checkpoints[("data/eval/checkpoints/<br/>semantic")]
    Metrics --> Report[("data/eval/chunking_benchmark_report.json")]

    Config["src/config.py"] -.-> Indexer
    Config -.-> API
    Config -.-> BenchCLI
    Docker["Dockerfile + docker-compose.yml"] -.-> API
    Docker -.-> UI
```

---

## Request Flow (per question)

```mermaid
flowchart LR
    User[User asks question]
    API[POST /v1/ask — FastAPI]
    Ret[HybridRetriever — FAISS + BM25 → RRF]
    Rerank[Reranker — NVIDIA nemotron-3.5-rerank-1b]
    Gen[Generator — Groq grounded answer]
    Verify[CitationVerifier — batched LLM-as-judge]
    Conf[ConfidenceScorer — 3-part composite]
    IDK[I don't know gate — threshold 0.025]
    Out[Answer + citations + confidence]

    User --> API
    API --> Ret
    Ret --> Rerank
    Rerank --> Gen
    Gen --> Verify
    Verify --> Conf
    Conf --> IDK
    IDK --> Out
```

---

## Repository Layout

```
RAG Pipeline with Hybrid Search/
├── .env                          # Secrets (gitignored — never committed)
├── .gitignore                    # Excludes .env, .venv/, __pycache__, data/indexes/, data/raw/, data/processed/
├── requirements.txt              # Python dependencies (pinned versions)
├── hybrid_rag.md                 # Phase specification
├── test.pdf                      # Automate the Boring Stuff with Python
├── Dockerfile                    # python:3.12-slim (faiss-cpu wheel compatible)
├── docker-compose.yml            # Fedora 45 / SELinux-safe :z mounts
├── data/
│   ├── raw/                      # gitignored — uploaded originals
│   ├── processed/                # gitignored — normalized plaintext + metadata
│   ├── indexes/
│   │   ├── fixed/                # FAISS + BM25 + chunks.jsonl
│   │   ├── structure/            # FAISS + BM25 + chunks.jsonl
│   │   └── semantic/             # FAISS + BM25 + chunks.jsonl
│   └── eval/
│       ├── golden_qa.json        # 30 Q&A pairs (tracked)
│       └── chunking_benchmark_report.json  # benchmark results (tracked)
├── src/
│   ├── config.py                 # pydantic-settings .env loader
│   ├── ingestion/
│   │   ├── loader.py             # .pdf/.md/.txt/.html → normalized plaintext + metadata
│   │   ├── chunker.py            # fixed / structure / semantic chunking
│   │   ├── embeddings.py         # Ollama Qwen3-Embedding-0.6B:Q8_0 (batch 32, L2-norm)
│   │   ├── indexer.py            # atomic FAISS + BM25 persistence per strategy
│   │   └── deduplicator.py       # cosine dedup > 0.95 via IndexFlatIP
│   ├── retrieval/
│   │   ├── dense.py              # FAISS IndexFlatIP top-k cosine
│   │   ├── sparse.py             # code-aware BM25Okapi
│   │   ├── hybrid.py             # RRF fusion + dense_only
│   │   └── reranker.py           # NVIDIA nemotron-3.5-rerank-1b (retry + fallback)
│   ├── generation/
│   │   ├── generator.py          # Groq grounded generation + [n] citations
│   │   ├── verifier.py           # single batched LLM-as-judge citation verification
│   │   └── confidence.py         # 3-part composite + IDK gate
│   └── eval/
│       ├── metrics.py            # correctness, faithfulness, retrieval, citation accuracy
│       └── benchmark.py          # benchmark runner with checkpointing
├── scripts/
│   └── index_pdf.py              # CLI ingestion entrypoint
└── frontend/
    └── app.py                    # Streamlit dashboard
```

---

## Setup & Run

### Option A — Fedora 45 local `.venv` (Python 3.15.2 + Ollama)

1. **Start Ollama** and pull the model:
   ```bash
   ollama serve &
   ollama pull dengcao/Qwen3-Embedding-0.6B:Q8_0
   ```

2. **Create venv and install**:
   ```bash
   python3.15 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configure `.env`** (already present — do not commit):
   ```
   GROQ_API_KEY=...
   NVIDIA_API_KEY=...
   HUGGING_FACE_TOKEN=...
   HUGGING_FACE_EMBEDDING_MODEL=...
   GROQ_CHAT_MODEL=...
   NVIDIA_RERANK_MODEL=...
   ```

4. **Ingest `test.pdf`** (semantic strategy):
   ```bash
   python -m scripts.index_pdf --file test.pdf --strategy semantic
   ```

5. **Run the API**:
   ```bash
   python -m src.api.main
   # Open http://localhost:8000/docs
   ```

6. **Run the Streamlit dashboard** (separate terminal):
   ```bash
   streamlit run frontend/app.py
   # Open http://localhost:8501
   ```

7. **Run the benchmark**:
   ```bash
   python -m src.eval.benchmark
   ```

### Option B — Docker / Podman Compose (SELinux-safe, Fedora 45)

```bash
# Build and run both services
docker compose up --build

# API:  http://localhost:8000/docs
# UI:   http://localhost:8501
```

The `docker-compose.yml` passes `env_file: .env`, routes Ollama calls to the host via `host.docker.internal:host-gateway`, and uses SELinux-safe bind mounts (`:z` on `data/`, `:ro,z` on `test.pdf` and `.env`).

---

## Phase Summary

| Phase | Deliverable | Status |
|-------|-------------|--------|
| 1 | Environment, ingestion, chunking, embeddings, FAISS+BM25 indexing | ✅ Complete |
| 2 | Hybrid retrieval (dense + BM25 + RRF), NVIDIA reranker | ✅ Complete |
| 3 | Groq generation, citation verification, confidence scorer, IDK gate | ✅ Complete |
| 4 | Golden Q&A (30), 4 metrics, benchmark report | ✅ Complete |
| 5 | FastAPI service, Streamlit dashboard, Docker Compose | ✅ Complete |
| 6 | Portfolio README, demo walkthrough, repo hygiene | ✅ Complete |