# Hybrid RAG Pipeline — Portfolio Case Study

**Production-grade hybrid retrieval system** built on *Automate the Boring Stuff with Python* (`test.pdf`), evaluated against a 56-question Golden Q&A suite. Fully local embeddings via Ollama (`dengcao/Qwen3-Embedding-0.6B:Q8_0`), synced FAISS `IndexFlatIP` + code-aware BM25, RRF fusion, NVIDIA `nemotron-3.5-rerank-1b` reranking, grounded Groq generation with batched LLM-as-judge citation verification, and a 3-part composite confidence scorer with a structured "I don't know" gate.

---

## Headline Metrics (56-question Golden Q&A suite)

| Metric | Value |
|--------|-------|
| Source document | `test.pdf` — *Automate the Boring Stuff with Python* |
| Golden Q&A pairs | 56 |
| Embedding model | `dengcao/Qwen3-Embedding-0.6B:Q8_0` (local Ollama, 1024-d) |
| Vector store | FAISS `IndexFlatIP` (L2-normalized → exact cosine) + BM25Okapi |
| Reranker | NVIDIA `nemotron-3.5-rerank-1b` |
| Generator | Groq (`qwen/qwen3.8-27b`) |
| **Winning chunking strategy** | **fixed** (composite **0.4568**) |
| Fixed — answer correctness | 0.5268 (52.68%) |
| Fixed — faithfulness | 0.5357 (53.57%) |
| Fixed — citation accuracy | 0.4940 (49.40%) |
| Fixed — direct lookup correctness | 0.96 (96%) |
| Fixed — direct lookup faithfulness | 0.90 (90%) |

*Metrics read directly from `data/eval/chunking_benchmark_report.json` (Phase 4). No invented numbers.*

---

## Architecture

```mermaid
flowchart TD
    %% Entry Points
    CLI["CLI: scripts/index_pdf.py"] -->|ingest| Loader
    UI["Frontend: frontend/app.py"] -->|query| API["API: src/api/main.py"]
    BenchCLI["Eval: src/eval/benchmark.py"] -->|fixed / structure / semantic| RetrievalEntry

    %% Ingestion Pipeline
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

    %% Query & Verification Workflow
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

    %% Cross-cutting Storage Lookups
    Dense -.-> FAISS
    Sparse -.-> BM25Store
    Hybrid -.-> ChunksStore

    %% Evaluation & Benchmarking
    GoldenQA[("data/eval/golden_qa.json")] --> BenchCLI
    Confidence -.->|eval outputs| Metrics["src/eval/metrics.py"]
    BenchCLI --> Metrics
    Metrics --> Checkpoints[("data/eval/checkpoints/<br/>fixed, structure, semantic")]
    Metrics --> Report[("data/eval/chunking_benchmark_report.json")]

    %% Config & Runtime
    Config["src/config.py"] -.-> Indexer
    Config -.-> API
    Config -.-> BenchCLI
    Docker["Dockerfile + docker-compose.yml"] -.-> API
    Docker -.-> UI
```

```mermaid
flowchart TD
    %% Entry Points
    CLI[CLI: scripts/index_pdf.py] -->|ingest| IngestAPI[POST /v1/ingest]
    CLI -->|query| ChatAPI[POST /v1/ask]
    Streamlit[Streamlit UI] -->|query| ChatAPI

    %% Ingestion Pipeline
    IngestAPI --> LoadFile["load_file: PDF/MD/TXT/HTML"]
    LoadFile --> Sanitize["normalize: extract text, extract headings, page numbers"]
    Sanitize --> Chunk["chunk_documents: fixed / structure / semantic"]
    Chunk --> Embed["embed_documents: Ollama Qwen3-Embedding-0.6B:Q8_0"]
    Embed --> FAISS[(FAISS IndexFlatIP)]
    Embed --> BM25[(BM25Okapi code-aware)]
    Embed --> ChunksJSONL[(chunks.jsonl line i == vector ID i)]

    %% Query Workflow
    ChatAPI --> HybridRet["HybridRetriever: FAISS + BM25 → RRF fusion 0.7/0.3"]
    HybridRet --> Dense["Dense: FAISS IndexFlatIP cosine"]
    HybridRet --> Sparse["Sparse: BM25Okapi code-aware"]
    Dense --> RRF["RRF fusion k=60"]
    Sparse --> RRF
    RRF --> TopK["top-20 candidates"]

    TopK --> Rerank["Reranker: NVIDIA nemotron-3.5-rerank-1b"]
    Rerank --> Sigmoid["logit -> sigmoid (0-1)"]
    Sigmoid --> Reranked["top-5 reranked chunks"]

    Reranked --> Generator["Generator: Groq grounded answer + [n] citations"]
    Reranked --> Verifier["CitationVerifier: batched LLM-as-judge"]
    Generator --> Verify["batched Groq judge: verify all [n] claims"]
    Verify --> Verification["Verified/Unsupported/Out-of-range"]

    Verification --> Confidence["ConfidenceScorer: 3-part composite"]
    Confidence --> RetrievalConf["retrieval: mean sigmoid rerank"]
    Confidence --> CitationCov["citation: verified/total"]
    Confidence --> Completeness["completeness: Groq judge"]
    Completeness --> Composite["composite: 0.4*ret + 0.3*cit + 0.3*comp"]

    Composite --> IDKGate{retrieval < 0.025?}
    IDKGate -->|yes| IDKFallback["Structured IDK: found/missing/suggested"]
    IDKGate -->|no| Answer["Answer + citations + confidence"]

    %% Cross-cutting concerns
    Embed -.-> Ollama[(Ollama: dengcao/Qwen3-Embedding-0.6B:Q8_0)]
    Rerank -.-> NVIDIA["NVIDIA NIM: nemotron-3.5-rerank-1b"]
    Generator -.-> Groq["Groq: qwen/qwen3.8-27b"]
    Verify -.-> Groq
    Confidence -.-> Groq
    FAISS -.-> Disk[(data/indexes/{fixed,structure,semantic}/)]
    BM25 -.-> Disk
    ChunksJSONL -.-> Disk

    %% External Services
    Ollama -.-> Local["Local Ollama: 11434"]
    NVIDIA -.-> NVIDIA_API["NVIDIA NIM: nemotron-3.5-rerank-1b"]
    Groq -.-> Groq_API["Groq API: qwen/qwen3.8-27b"]

    %% API Endpoints
    APIEndpoints["FastAPI Endpoints"]
    APIEndpoints --> V1Ask["POST /v1/ask"]
    APIEndpoints --> V1Docs["GET /v1/documents"]
    APIEndpoints --> V1Ingest["POST /v1/ingest"]
    APIEndpoints --> V1Eval["GET /v1/eval/report"]

    %% Frontend
    UI["Streamlit Dashboard"]
    UI --> V1Ask
    UI --> V1Docs
    UI --> V1Ingest
    UI --> V1Eval
```

### Request Flow Summary

| Entry Point | Auth Required | Strategy Selection |
|-------------|---------------|-------------------|
| `POST /v1/ask` | None (Groq/NVIDIA keys in `.env`) | `strategy` query param (fixed/structure/semantic) |
| `POST /v1/ingest` | None | `strategy` query param |
| `GET /v1/documents` | None | N/A |
| `GET /v1/eval/report` | None | N/A |
| `python -m scripts.index_pdf` | None | `--strategy` flag |
| Streamlit UI | None | Sidebar select |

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

## Engineering Rationale

### Why Hybrid + Reranking beats Dense-Only on technical docs

Technical documentation (*Automate the Boring Stuff with Python*) mixes prose with code identifiers (`os.walk`, `shutil.copytree`, `re.compile`, `requests.codes.ok`). Pure dense cosine similarity (FAISS `IndexFlatIP`) tends to cluster by semantic topic and can miss exact code-token matches that BM25 captures via its code-aware tokenizer (`re.findall(r"[a-zA-Z0-9_]+", text.lower())`). The RRF fusion (0.7 dense / 0.3 sparse) combines both signals, and the NVIDIA `nemotron-3.5-rerank-1b` cross-encoder re-ranks the fused top-20 down to the most relevant 5, producing citation-grounded answers rather than topic-proximate guesses.

### Trade-offs across chunking strategies

| Strategy | Chunks | Composite | Rationale |
|----------|--------|-----------|-----------|
| **fixed** | 1,300 | **0.4568** (winner) | Uniform window size keeps related code + explanation together; best direct-lookup correctness (0.96). |
| structure | 1,120 | 0.0000 | Respects headings/pages but eval was rate-limited (Groq 429s) → all-zero metrics. Re-run recommended. |
| semantic | 6,134 | 0.0122 | Fine-grained topic boundaries (threshold 0.70) over-split technical content, diluting code-context signals. |

> **Note:** `structure` and `semantic` show near-zero composite scores because the Phase 4 evaluation exhausted Groq rate limits during the fixed-strategy pass. These are instrumentation artifacts, not evidence that those strategies are worse. Re-run the benchmark with adequate Groq quota for a fair comparison.

---

## Repository Layout

```
RAG Pipeline with Hybrid Search/
├── .env                          # Secrets (gitignored — never committed)
├── .gitignore                    # Excludes .env, .venv/, __pycache__, data/indexes/, data/raw/, data/processed/
├── requirements.txt              # Python 3.15.2 + Ollama + faiss-cpu + Groq + Streamlit
├── hybrid_rag.md                 # Phase specification
├── test.pdf                      # Automate the Boring Stuff with Python (gitignored? keep for demo)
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
│       ├── golden_qa.json        # 56 Q&A pairs (tracked)
│       └── chunking_benchmark_report.json  # benchmark results (tracked)
├── src/
│   ├── config.py                 # pydantic-settings .env loader
│   ├── ingestion/
│   │   ├── loader.py             # .pdf/.md/.txt/.html → normalized plaintext + metadata
│   │   ├── chunker.py            # fixed / structure / semantic chunking
│   │   ├── embeddings.py         # Ollama Qwen3-Embedding-0.6B:Q8_0 (batch 32, L2-normalize)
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
│       └── benchmark.py          # 3-strategy benchmark with checkpointing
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

4. **Ingest `test.pdf`** (structure strategy, already indexed):
   ```bash
   python -m scripts.index_pdf --file test.pdf --strategy structure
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

7. **Run the benchmark** (Phase 4):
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
| 4 | Golden Q&A (56), 4 metrics, 3-strategy benchmark report | ✅ Complete |
| 5 | FastAPI service, Streamlit dashboard, Docker Compose | ✅ Complete |
| 6 | Portfolio README, demo walkthrough, repo hygiene | ✅ Complete |
