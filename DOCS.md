# Hybrid RAG Pipeline — Technical Architecture Reference

This document is a complete technical reference for the Hybrid RAG Pipeline, grounded in the actual source code on disk. Every filename, class, function, and import referenced here matches the current repository state.

---

## 1. System Overview & End-to-End Data Flow

### Offline Ingestion & Indexing Pipeline

The ingestion pipeline runs via `scripts/index_pdf.py` (or `POST /v1/ingest`):

1. **Multi-format parsing** — `src/ingestion/loader.py::load_document()` dispatches by suffix:
   - `.pdf` → `pypdf.PdfReader` extracts text per page, tracks page numbers
   - `.md` → plain text, detects `#` headings
   - `.txt` → plain text, paragraph blocks
   - `.html/.htm` → `BeautifulSoup` strips scripts/styles, extracts first heading

2. **Normalization & metadata** — `LoadedDocument` dataclass (in `loader.py`) captures:
   - `source_file` — original filename
   - `section_heading` — nearest preceding heading
   - `page_number` — page number (PDF only) or `None`
   - `text` — normalized plaintext block

3. **Persistence** — `save_raw()` copies original to `data/raw/`; `save_processed()` writes `LoadedDocument` list as JSON to `data/processed/{stem}.json`

8. **Chunking** — `src/ingestion/chunker.py` provides three strategies via `chunk_documents()`:
   - **fixed** — `RecursiveCharacterTextSplitter` with fixed `chunk_size`/`overlap`
   - **structure** — same splitter with heading-aware separators (`\n# `, `\n## `, etc.)
   - **semantic** — sentence-split + cosine similarity drops between sentence embeddings (requires `embed_fn`)

   Each `Chunk` dataclass carries: `text`, `source_document`, `section_heading`, `page_number`, `chunk_index`, `chunking_strategy`, `char_count`

4. **Embeddings** — `src/ingestion/embeddings.py::OllamaHFEmbeddings` wraps `langchain_ollama.OllamaEmbeddings`:
   - Model: `dengcao/Qwen3-Embedding-0.6B:Q8_0` via local Ollama (`http://localhost:11434`)
   - Resolves model id via `GET /api/tags` using case-insensitive substring `qwen3-embedding-0.6b`
   - Batches `embed_documents()` in chunks of 32 with retry/backoff
   - **Critical**: `_normalize()` converts to `np.float32`, ensures 2D, then L2-normalizes: `vecs / np.maximum(np.linalg.norm(vecs, axis=-1, keepdims=True), 1e-12)`
   - Output: `list[list[float]]` — L2-normalized `float32` vectors, dimension 1024

6. **Deduplication** — `src/ingestion/deduplicator.py::CosineDeduplicator` wraps `faiss.IndexFlatIP`:
   - Vectors are already L2-normalized → inner product = cosine similarity
   - `check_add(vec)` queries index; if max similarity > 0.95, skips; else adds and returns `True`
   - Threshold configurable (default 0.95)

7. **Atomic index persistence** — `src/ingestion/indexer.py::StrategyIndexer`:
   - Isolated per strategy: `data/indexes/{fixed|structure|semantic}/`
   - **Three artifacts** written atomically via `os.replace(tmp, target)`:
     1. `index.faiss` — `faiss.IndexFlatIP` (L2-normalized vectors, cosine via IP)
     2. `chunks.jsonl` — one JSON line per `Chunk` (line index `i` == vector ID `i`)
     3. `bm25_index.pkl` — pickled `BM25Okapi` over code-aware tokens
   - `tokenize()` uses `CODE_TOKEN = re.compile(r"[a-zA-Z0-9_]+")` for code-aware BM25

### Online Query, Reranking & Verification Pipeline

Request flows through `src/api/main.py::POST /v1/ask`:

1. **Retrieval** — `src/retrieval/hybrid.py::HybridRetriever`:
   - `_embed_query()` uses `OllamaHFEmbeddings` (local Ollama)
   - `mode="hybrid"`: `DenseRetriever` (FAISS `IndexFlatIP` cosine) + `SparseRetriever` (BM25Okapi) → RRF fusion (default weights 0.7/0.3, `k=60`) → top-20 fused
   - `mode="dense_only"`: FAISS top-k only
   - Returns `list[(Chunk, score)]`

2. **Reranking** — `src/retrieval/reranker.py::Reranker`:
   - Calls NVIDIA NIM `nemotron-3.5-rerank-1b` at `https://ai.api.nvidia.com/v1/retrieval/{model_id}/reranking`
   - Payload: `{"model": ..., "query": {"text": ...}, "passages": [{"text": ...}], "truncate": "END"}` — **no `"image"` key**
   - Filters empty/duplicate passages, caps at 512
   - Maps `rankings[*]["index"]` back to **filtered** candidate list
   - Sigmoid normalizes raw logits: `1/(1+e^-x)` for `x>=0` else `e^x/(1+e^x)` → `rerank_score` in (0,1)
   - Exponential backoff retry on 429/5xx (max 4 attempts); on exhaustion falls back to RRF top-5 with `used_fallback=True`

3. **Generation** — `src/generation/generator.py::Generator`:
   - Builds context: `[1] Source: file | Section: heading | Page: N\ntext`
   - System prompt enforces: answer ONLY from context, inline `[n]` citations per claim, admit insufficiency
   - Calls Groq `chat.completions.create` with `temperature=0.2`
   - Returns `GeneratedAnswer(answer, model, citations=list[int])` — parses `[n]` from answer

4. **Citation Verification** — `src/generation/verifier.py::CitationVerifier`:
   - Extracts claims: splits answer on sentence boundaries, finds `[n]` in each
   - **Zero-citation guard**: if no claims and no out-of-range → `citation_coverage=0.0`
   - **Out-of-range guard**: citations `<1` or `>num_chunks` flagged unsupported, no `IndexError`
   - Single batched Groq call with `response_format={"type": "json_object"}`
   - Prompt asks for `{"citation_number": int, "supported": bool, "reason": str}` per claim
   - Returns `VerificationReport` with per-citation `supported` flags and `citation_coverage = verified/total`

5. **Confidence Scoring** — `src/generation/confidence.py::ConfidenceScorer`:
   - (a) `retrieval_confidence` = mean `rerank_score` of top-5 reranked chunks
   - (b) `citation_coverage` = from `VerificationReport`
   - (c) `answer_completeness` = Groq judge rating (0.0–1.0) on question coverage
   - `composite = 0.4*ret + 0.3*cit + 0.3*comp`
   - **IDK gate**: if `retrieval_confidence < 0.025` → `use_idk=True`, returns structured fallback with `found_summary`, `missing_info`, `suggested_sections`

---

## 2. File-Level System Architecture Diagram (Mermaid)

```mermaid
flowchart TD
    %% Centralized Configuration
    Config["src/config.py<br/>Settings, paths, thresholds, model IDs"]

    %% External Runtime Services
    Ollama(("Local Ollama Server<br/>dengcao/Qwen3-Embedding-0.6B:Q8_0"))
    NvidiaAPI(("NVIDIA NIM Rerank API<br/>nemotron-3.5-rerank-1b"))
    GroqAPI(("Groq Chat and Judge API<br/>qwen/qwen3.8-27b"))

    %% Persistent Disk Artifacts
    SourcePDF[("data/raw/test.pdf<br/>.pdf / .md / .txt / .html")]
    ProcessedJSON[("data/processed/*.json<br/>Normalized plaintext + metadata")]
    StrategyStore[("data/indexes/strategy/<br/>index.faiss, bm25_index.pkl, chunks.jsonl")]
    GoldenQA[("data/eval/golden_qa.json<br/>56 Golden Q&A pairs")]
    Checkpoints[("data/eval/checkpoints/<br/>strategy_checkpoint.json")]
    BenchReport[("data/eval/chunking_benchmark_report.json<br/>Aggregate strategy metrics")]

    %% Entry Points & UI
    CLI["scripts/index_pdf.py<br/>CLI ingestion entrypoint"]
    Frontend["frontend/app.py<br/>Streamlit UI (Q&A, Diff, Benchmark)"]
    API["src/api/main.py<br/>FastAPI (/v1/ask, /v1/ingest, /v1/documents, /v1/eval/report)"]

    %% Offline Ingestion & Indexing Pipeline
    subgraph IngestionPipeline["1. Offline Ingestion & Indexing Pipeline"]
        Loader["src/ingestion/loader.py<br/>load_document, ingest_file"]
        Chunker["src/ingestion/chunker.py<br/>chunk_fixed, chunk_structure, chunk_semantic"]
        Embeddings["src/ingestion/embeddings.py<br/>OllamaHFEmbeddings (batch 32, L2-norm)"]
        Deduplicator["src/ingestion/deduplicator.py<br/>CosineDeduplicator (cosine > 0.95)"]
        Indexer["src/ingestion/indexer.py<br/>StrategyIndexer (atomic FAISS + BM25Okapi)"]
    end

    %% Online Retrieval & Reranking Pipeline
    subgraph RetrievalPipeline["2. Online Retrieval & Reranking Pipeline"]
        Dense["src/retrieval/dense.py<br/>DenseRetriever (FAISS IndexFlatIP)"]
        Sparse["src/retrieval/sparse.py<br/>SparseRetriever (code-aware BM25Okapi)"]
        Hybrid["src/retrieval/hybrid.py<br/>HybridRetriever (hybrid RRF / dense_only)"]
        Reranker["src/retrieval/reranker.py<br/>Reranker (top 20 to top 5, sigmoid, fallback)"]
    end

    %% Grounded Generation & Verification Pipeline
    subgraph GenerationPipeline["3. Generation, Verification & Confidence Gate"]
        Generator["src/generation/generator.py<br/>Generator (grounded answer + [1]-[5] citations)"]
        Verifier["src/generation/verifier.py<br/>CitationVerifier (batched LLM-as-judge)"]
        Confidence["src/generation/confidence.py<br/>ConfidenceScorer (3-part score + IDK gate)"]
    end

    %% Evaluation & Benchmarking Pipeline
    subgraph EvalPipeline["4. Evaluation & Benchmarking Pipeline"]
        Benchmark["src/eval/benchmark.py<br/>run_benchmark (3-strategy runner)"]
        Metrics["src/eval/metrics.py<br/>GroqJudge, CaseMetrics, StrategyMetrics"]
    end

    %% Config Injection Flows
    Config -.->|"Settings & paths"| Loader
    Config -.->|"Model ID & batch size"| Embeddings
    Config -.->|"CODE_TOKEN regex"| Indexer
    Config -.->|"Model & URL defaults"| Hybrid
    Config -.->|"Groq model & API key"| Generator
    Config -.->|"Groq model & API key"| Verifier
    Config -.->|"Weights & IDK threshold"| Confidence
    Config -.->|"Paths, strategies, modes"| API
    Config -.->|"Eval paths & settings"| Benchmark
    Config -.->|"Judge pacing & model"| Metrics

    %% Ingestion Flows
    CLI -->|"CLI args (file, strategy)"| Loader
    API -->|"POST /v1/ingest upload"| Loader
    SourcePDF -->|"Raw bytes"| Loader
    Loader -->|"LoadedDocument"| ProcessedJSON
    ProcessedJSON -->|"Normalized text + metadata"| Chunker
    Chunker -->|"Chunk list"| Embeddings
    Chunker -->|"Chunk list"| Indexer
    Embeddings <-->|"Batch texts / float32 vectors"| Ollama
    Embeddings -->|"L2-normalized embeddings"| Chunker
    Embeddings -->|"L2-normalized embeddings"| Indexer
    Indexer <-->|"Vectors / non-duplicate mask"| Deduplicator
    Indexer -->|"Atomic index.faiss, bm25_index.pkl, chunks.jsonl"| StrategyStore

    %% Client <-> API Flows
    Frontend <-->|"HTTP JSON (AskRequest / AskResponse / Ingest / Report)"| API
    API -->|"GET /v1/documents"| ProcessedJSON
    API -->|"GET /v1/eval/report"| BenchReport

    %% Query, Retrieval, Reranking & Generation Flows
    API -->|"Query, strategy, mode"| Hybrid
    StrategyStore -->|"index.faiss + chunks.jsonl"| Dense
    StrategyStore -->|"bm25_index.pkl + chunks.jsonl"| Sparse
    Hybrid <-->|"Query text / L2 query vector"| Ollama
    Hybrid -->|"Query vector, top-k"| Dense
    Hybrid -->|"Query tokens, top-k"| Sparse
    Dense -->|"Dense scored Chunks"| Hybrid
    Sparse -->|"BM25 scored Chunks"| Hybrid
    Hybrid -->|"RRF-fused or dense_only Chunks"| Reranker
    Reranker <-->|"Query + top-20 chunks / logits"| NvidiaAPI
    Reranker -->|"Top-5 RerankedChunks"| Generator
    Generator <-->|"Context prompt / cited text"| GroqAPI
    Generator -->|"GeneratedAnswer"| Verifier
    Verifier <-->|"Claims + chunks / verdict JSON"| GroqAPI
    Verifier -->|"VerificationReport"| Confidence
    Confidence <-->|"Completeness check / score JSON"| GroqAPI
    Confidence -->|"ConfidenceResult (answer, citations, IDK gate)"| API

    %% Benchmarking & Evaluation Flows
    GoldenQA -->|"56 Q&A test cases"| Benchmark
    ProcessedJSON -->|"Processed corpus (if index missing)"| Benchmark
    Benchmark -->|"Build missing strategy index"| Indexer
    Benchmark -->|"Question + strategy"| Hybrid
    Confidence -->|"ConfidenceResult"| Benchmark
    Benchmark -->|"Predictions, citations, gold answer"| Metrics
    Metrics <-->|"Correctness & faithfulness prompts / scores"| GroqAPI
    Metrics -->|"CaseMetrics & StrategyMetrics"| Benchmark
    Benchmark -->|"Per-strategy progress"| Checkpoints
    Benchmark -->|"Final comparison JSON"| BenchReport
```

---

## 3. File-by-File Reference (Including Import Usage)

### Root & Container Config

| File | Responsibility | Key Imports & Usage |
|------|----------------|---------------------|
| `requirements.txt` | Declares all third-party dependencies | — |
| `Dockerfile` | Builds API image on `python:3.12-slim` (faiss-cpu wheel compatible); copies `src/`, `frontend/`, `data/`, `.env`, `test.pdf`; sets `OLLAMA_BASE_URL=http://host.docker.internal:11434` | `apt-get` installs `libopenblas0`, `libgomp1`, `curl` |
| `docker-compose.yml` | Runs `api` (port 8000) + `frontend` (port 8501); SELinux `:z` mounts on `./data`, `./test.pdf:ro`, `./.env:ro`; `extra_hosts: host.docker.internal:host-gateway` routes Ollama to host | — |
| `hybrid_rag.md` | Phase specification document (source of truth for phases) | — |
| `README.md` | Project overview, architecture diagrams, setup instructions | — |

### Configuration

| File | Responsibility | Key Imports & Usage |
|------|----------------|---------------------|
| `src/config.py` | Centralized settings via `pydantic_settings.BaseSettings`; loads `.env` from project root; defines all centralized constants | `pathlib.Path`, `re`, `dotenv.load_dotenv`, `pydantic.Field`, `pydantic_settings.BaseSettings`/`SettingsConfigDict`; exports: `settings` (Groq/NVIDIA/HF keys + model names), constants: `EMBED_DIM=1024`, `OLLAMA_BASE_URL_DEFAULT`, `OLLAMA_EMBEDDING_MODEL_DEFAULT`, `MODEL_SUBSTRING`, `BATCH_SIZE=32`, `MAX_RETRIES=4`, `RRF_K=60`, `STRATEGIES=("fixed","structure","semantic")`, `VALID_RETRIEVAL_MODES=("hybrid","dense_only")`, `INDEXES_DIR`, `RAW_DIR`, `PROCESSED_DIR`, `REPORT_PATH`, `GOLDEN_QA_PATH`, `CHECKPOINT_DIR`, `CODE_TOKEN=re.compile(r"[a-zA-Z0-9_]+")`, `IDK_THRESHOLD=0.025` |

### Ingestion & Indexing

| File | Responsibility | Key Imports & Usage |
|------|----------------|---------------------|
| `src/ingestion/loader.py` | Multi-format document parsing (`.pdf`, `.md`, `.txt`, `.html`) → `LoadedDocument` list with `source_file`, `section_heading`, `page_number`, `text`; saves raw copy + processed JSON | `json`, `re`, `shutil`, `dataclasses.asdict/dataclass`, `pathlib.Path`, `typing.Optional`; third-party: `bs4.BeautifulSoup` (HTML), `pypdf.PdfReader` (PDF); internal: `src.config.PROCESSED_DIR`, `RAW_DIR`; key functions: `load_pdf`, `load_md`, `load_txt`, `load_html`, `load_document`, `save_raw`, `save_processed`, `load_processed`, `ingest_file` |
| `src/ingestion/chunker.py` | Three chunking strategies → `Chunk` dataclasses with metadata | `re`, `dataclasses.dataclass`, `typing.Callable/Optional`; third-party: `numpy` (cosine for semantic), `langchain_text_splitters.RecursiveCharacterTextSplitter`; internal: none; functions: `chunk_fixed`, `chunk_structure`, `chunk_semantic`, `chunk_documents`; `Chunk` dataclass: `text`, `source_document`, `section_heading`, `page_number`, `chunk_index`, `chunking_strategy`, `char_count` |
| `src/ingestion/embeddings.py` | Local Ollama embeddings via `langchain_ollama.OllamaEmbeddings`; dynamic model resolution via `/api/tags`; `float32` L2-normalization; batched retry | `time`, `numpy`, `requests`, `langchain_core.embeddings.Embeddings`, `langchain_ollama.OllamaEmbeddings`; internal: `src.config` (BATCH_SIZE, MAX_RETRIES, MODEL_SUBSTRING, OLLAMA_BASE_URL_DEFAULT, OLLAMA_EMBEDDING_MODEL_DEFAULT); class `OllamaHFEmbeddings` extends `Embeddings`; `_normalize()`: `float32` L2-norm; `_embed_with_retry()`: batch retry/backoff; `embed_documents`/`embed_query` |
| `src/ingestion/indexer.py` | Atomic per-strategy index persistence (`index.faiss` + `chunks.jsonl` + `bm25_index.pkl`); cosine dedup integration | `json`, `os`, `pickle`, `dataclasses.asdict`, `pathlib.Path`, `typing.Sequence`; third-party: `faiss`, `numpy`, `rank_bm25.BM25Okapi`; internal: `src.config.CODE_TOKEN`, `.chunker.Chunk`, `.deduplicator.CosineDeduplicator`; `StrategyIndexer`: `add_chunks` (dedup + append), `save()` (atomic tmp→replace), `load()`, `tokenize()` (code-aware) |
| `src/ingestion/deduplicator.py` | Cosine-similarity deduplication via `faiss.IndexFlatIP` (>0.95 threshold) | `pathlib.Path`, `typing.Union`; third-party: `faiss`, `numpy`; `CosineDeduplicator`: `IndexFlatIP` (inner product = cosine on L2-normalized), `check_add(vec)` (query → max sim > 0.95?), `save`/`load` |

### Retrieval & Reranking

| File | Responsibility | Key Imports & Usage |
|------|----------------|---------------------|
| `src/retrieval/dense.py` | FAISS `IndexFlatIP` top-k cosine search; loads `index.faiss` + `chunks.jsonl` | `pathlib.Path`, `typing.Optional`; third-party: `faiss`, `numpy`, `json`; internal: `src.ingestion.chunker.Chunk`; `DenseRetriever.search(query_vector, top_k)` → `list[(Chunk, cosine_sim)]` |
| `src/retrieval/sparse.py` | BM25Okapi lexical search with code-aware tokenizer | `json`, `pickle`, `re`, `pathlib.Path`, `typing.Optional`; third-party: `rank_bm25.BM25Okapi`; internal: `src.config.CODE_TOKEN`, `src.ingestion.chunker.Chunk`; `tokenize()` uses `CODE_TOKEN`; `SparseRetriever.search(query, top_k)` |
| `src/retrieval/hybrid.py` | Combines dense + sparse via RRF (0.7/0.3, k=60) or dense-only; embeds query via `OllamaHFEmbeddings` | `pathlib.Path`; internal: `src.config.OLLAMA_BASE_URL_DEFAULT/OLLAMA_EMBEDDING_MODEL_DEFAULT`, `src.ingestion.embeddings.OllamaHFEmbeddings`, `.dense.DenseRetriever`, `.sparse.SparseRetriever`; `RRF_K=60`; `_fuse()` RRF; `retrieve(query, mode, top_k)` |
| `src/retrieval/reranker.py` | NVIDIA NIM `nemotron-3.5-rerank-1b` reranking; exact contract compliance | `math`, `time`, `dataclasses.dataclass`, `typing.Optional`; third-party: `httpx`; internal: `src.ingestion.chunker.Chunk`; `RerankedChunk(chunk, rerank_logit, rerank_score, used_fallback)`; `_normalize_model_id()` fixes `3_5`→`3.5`; `_sigmoid()` numerically stable; `_post_with_retry` (429/5xx backoff); `rerank(query, candidates, top_n=5)` → `list[RerankedChunk]`; fallback on failure |

### Generation & Verification

| File | Responsibility | Key Imports & Usage |
|------|----------------|---------------------|
| `src/generation/generator.py` | Groq grounded generation with inline `[n]` citations; context blocks `[1]...` | `re`, `dataclasses.dataclass`, `typing.Optional`; third-party: `groq.Groq`; internal: `src.config.settings`; `GeneratedAnswer(answer, model, citations)`; `_build_context()` formats chunks as `[n] Source: ...\ntext`; `generate(question, chunks_with_scores)` |
| `src/generation/verifier.py` | Single-call batched Groq LLM-as-judge citation verification; zero-citation & out-of-range guards | `json`, `re`, `dataclasses.dataclass/field`, `typing.Optional`; third-party: `groq.Groq`; internal: `src.config.settings`, `src.ingestion.chunker.Chunk`; `CitationResult`, `VerificationReport`; `_extract_claims()` splits on sentence boundaries, finds `[n]`, guards out-of-range; `verify()` builds batched JSON payload, single Groq call with `response_format={"type":"json_object"}` |
| `src/generation/confidence.py` | 3-part composite confidence + IDK gate (retrieval < 0.025) | `dataclasses.dataclass/field`, `typing.Optional`; third-party: `json`, `groq.Groq`; internal: `src.config.settings`, `.verifier.VerificationReport`, `.retrieval.reranker.RerankedChunk`; `ConfidenceScore` (retrieval/citation/completeness/composite), `IdkFallback`, `ConfidenceResult`; `retrieval_confidence` = mean `rerank_score`; `answer_completeness` via Groq judge; `compute()` → `ConfidenceResult(use_idk, idk, score)`; `_build_idk()` constructs fallback |

### Evaluation & Benchmarking

| File | Responsibility | Key Imports & Usage |
|------|----------------|---------------------|
| `src/eval/metrics.py` | Four metrics per test case: correctness, faithfulness, retrieval relevance, citation accuracy; Groq judge with pacing | `json`, `re`, `time`, `dataclasses.dataclass/field`, `typing.Optional`; third-party: `groq.Groq`; internal: `src.config.settings`, `src.generation.verifier.VerificationReport`, `src.ingestion.chunker.Chunk`, `src.retrieval.reranker.RerankedChunk`; `GroqJudge` with pacing (`_pace()`, `_call_with_retry`); `judge_correctness`, `judge_faithfulness`; `compute_retrieval_relevance` (expected chapter/page), `compute_citation_accuracy` (from `VerificationReport`) |
| `src/eval/benchmark.py` | 3-strategy benchmark across `data/eval/golden_qa.json`; checkpointing; report generation | `json`, `sys`, `pathlib.Path`; internal: `src.config` (CHECKPOINT_DIR, EMBED_DIM, GOLDEN_QA_PATH, OLLAMA_BASE_URL_DEFAULT, OLLAMA_EMBEDDING_MODEL_DEFAULT, REPORT_PATH, settings); `src.ingestion` (chunker, embeddings, indexer, loader); `src.generation` (confidence, generator, verifier); `src.retrieval` (hybrid, reranker); `src.eval.metrics`; `_build_index`, `_run_case`, `_run_strategy`, `run_benchmark` → writes `chunking_benchmark_report.json` |

### API & Frontend

| File | Responsibility | Key Imports & Usage |
|------|----------------|---------------------|
| `src/api/main.py` | FastAPI service: `/v1/ask`, `/v1/documents`, `/v1/ingest`, `/v1/eval/report`; orchestrates full pipeline | `fastapi`, `pydantic`, `json`, `os`, `shutil`, `pathlib.Path`, `typing.Optional`; internal: `src.config` (constants + settings), `src.ingestion` (embeddings, indexer, loader, chunker), `src.retrieval` (hybrid, reranker), `src.generation` (generator, verifier, confidence); `POST /v1/ask` → `_run_pipeline` (retrieve → rerank → generate → verify → confidence); `POST /v1/ingest` (upload/reindex); `GET /v1/documents`, `GET /v1/eval/report` |
| `frontend/app.py` | Streamlit dashboard: Query tab (citations expandable, confidence metrics, IDK display), Documents tab (re-index), Benchmark tab (report table/charts) | `requests`, `streamlit`; API calls to `http://localhost:8000`; tabs: Query (citations expandable with `st.expander`, confidence metrics, IDK display), Documents (load list, re-index), Benchmark (fetches `/v1/eval/report`, displays table + by-type JSON) |

---

## 4. External Dependency & Library Usage Matrix

| Package | Version Constraint | Files Importing | Runtime Role |
|---------|-------------------|-----------------|--------------|
| `fastapi` | `>=0.115.0` | `src/api/main.py` | REST API framework |
| `uvicorn[standard]` | `>=0.32.1` | (run via `python -m src.api.main`) | ASGI server |
| `pydantic` | `>=2.10.0` | `src/api/main.py`, `src/eval/metrics.py` (dataclasses) | Request/response validation, dataclass-like models |
| `pydantic-settings` | `>=2.4.0` | `src/config.py` | `.env` loading via `BaseSettings` |
| `python-dotenv` | `>=1.0.1` | `src/config.py` | Loads `.env` into `os.environ` before `BaseSettings` |
| `python-multipart` | `>=0.0.9` | `src/api/main.py` (`UploadFile`) | File upload handling |
| `httpx` | `>=0.28.0` | `src/retrieval/reranker.py`, `src/ingestion/embeddings.py` | NVIDIA NIM HTTP client (async), Ollama `/api/tags` |
| `groq` | `>=1.7.0` | `src/api/main.py` (indirect via generators), `src/generation/generator.py`, `src/generation/verifier.py`, `src/generation/confidence.py`, `src/eval/metrics.py` | Groq API client for chat completions (generation, verification, judging) |
| `faiss-cpu` | `>=1.11.0` | `src/ingestion/deduplicator.py`, `src/ingestion/indexer.py`, `src/retrieval/dense.py` | `IndexFlatIP` (inner product = cosine on L2-normalized vectors) |
| `numpy` | `>=2.2.0` | `src/ingestion/embeddings.py`, `src/ingestion/chunker.py`, `src/ingestion/indexer.py`, `src/ingestion/deduplicator.py`, `src/retrieval/dense.py`, `src/generation/confidence.py` | `float32` arrays, L2 normalization, cosine similarity, sigmoid |
| `rank-bm25` | `>=0.2.2` | `src/ingestion/indexer.py`, `src/retrieval/sparse.py` | `BM25Okapi` lexical scoring with code-aware tokenizer |
| `langchain-core` | `>=0.3.0` | `src/ingestion/embeddings.py` (Embeddings base) | Embeddings base class |
| `langchain-text-splitters` | `>=0.3.0` | `src/ingestion/chunker.py` | `RecursiveCharacterTextSplitter` |
| `langchain-huggingface` | `>=0.2.0` | (not used after Ollama migration) | — |
| `langchain-ollama` | `>=0.1.0` | `src/ingestion/embeddings.py` | `OllamaEmbeddings` wrapper |
| `huggingface-hub` | `>=0.29.0` | (not used after Ollama migration) | — |
| `pypdf` | `>=5.0.0` | `src/ingestion/loader.py` | PDF text extraction (`PdfReader`) |
| `beautifulsoup4` | `>=4.12.0` | `src/ingestion/loader.py` | HTML parsing, heading extraction |
| `streamlit` | `>=1.41.0` | `frontend/app.py` | Dashboard UI |
| `tenacity` | (not in requirements; retry logic is manual) | — | — |

---

## 5. How Files Connect & Critical Contracts

### Centralized Config (`src/config.py`)

All environment variables, model identifiers, thresholds, and paths are defined once in `src/config.py` as module-level constants and a `Settings` singleton. Every module imports from `src.config` rather than reading `os.getenv` directly:

- **API keys & models**: `settings.groq_api_key`, `settings.groq_chat_model`, `settings.nvidia_api_key`, `settings.nvidia_rerank_model`
- **Embedding**: `OLLAMA_BASE_URL_DEFAULT`, `OLLAMA_EMBEDDING_MODEL_DEFAULT`, `MODEL_SUBSTRING`, `BATCH_SIZE`, `MAX_RETRIES`
- **Indexing**: `EMBED_DIM=1024`, `RRF_K=60`, `STRATEGIES=("fixed","structure","semantic")`, `VALID_RETRIEVAL_MODES=("hybrid","dense_only")`, `INDEXES_DIR`, `RAW_DIR`, `PROCESSED_DIR`
- **Evaluation**: `REPORT_PATH`, `GOLDEN_QA_PATH`, `CHECKPOINT_DIR`
- **Tokenization**: `CODE_TOKEN = re.compile(r"[a-zA-Z0-9_]+")`
- **IDK gate**: `IDK_THRESHOLD = 0.025`

No module reads `.env` directly; all access goes through `src.config.settings` or module-level constants.

### Atomic Index Sync Contract

`StrategyIndexer.save()` enforces strict alignment between three artifacts in `data/indexes/{strategy}/`:

| Artifact | Purpose | Sync Guarantee |
|----------|---------|----------------|
| `index.faiss` | `faiss.IndexFlatIP` — vector `i` = embedding of chunk `i` | Written via `faiss.write_index` to `.tmp` → `os.replace` |
| `chunks.jsonl` | Line `i` = JSON-serialized `Chunk` for vector `i` | Written atomically via `.tmp` → `os.replace`; line index `i` == vector ID `i` |
| `bm25_index.pkl` | Pickled `BM25Okapi` over `tokenize(chunk.text)` in same order | Rebuilt from `self.chunks` (same order) → pickled to `.tmp` → `os.replace` |

**Invariant**: `index.ntotal == len(chunks) == len(bm25 corpus) == number of lines in chunks.jsonl`. `StrategyIndexer.add_chunks()` maintains this by appending to `self.chunks` and `self.dedup.index` in lockstep, then `save()` rebuilds all three from the single source of truth (`self.chunks`).

### End-to-End Request Call Chain (`POST /v1/ask`)

```
POST /v1/ask (src/api/main.py::ask)
  └─ _run_pipeline(question, strategy, mode, top_k)
       │
       ├─ HybridRetriever.retrieve(question, mode, top_k)
       │    ├─ _embed_query() → OllamaHFEmbeddings.embed_query()
       │    ├─ DenseRetriever.search(query_vector, top_k)  → FAISS IndexFlatIP cosine
       │    ├─ (if hybrid) SparseRetriever.search(query, top_k) → BM25Okapi
       │    └─ _fuse() → RRF (0.7/0.3, k=60) → top-20 fused
       │
       ├─ Reranker.rerank(question, candidates, top_n=5)
       │    ├─ Filter/dedup passages (max 512, strip empty)
       │    ├─ POST /v1/retrieval/nvidia/.../reranking (truncate="END", no "image")
       │    ├─ _post_with_retry (429/5xx backoff, max 4)
       │    ├─ Map rankings[*].index → filtered candidate list
       │    ├─ _sigmoid(logit) → rerank_score ∈ (0,1)
       │    └─ On exhaustion: fallback to RRF order, used_fallback=True
       │
       ├─ Generator.generate(question, reranked)
       │    ├─ _build_context() → numbered blocks "[1] Source: ...\ntext"
       │    └─ Groq chat.completions.create (temp=0.2, system + user prompt)
       │
       ├─ CitationVerifier.verify(answer, reranked_chunks)
       │    ├─ _extract_claims(): split sentences, find [n], guard out-of-range
       │    ├─ Build batched JSON payload: [{"citation_number", "claim", "cited_chunk_text", "chunk_index"}]
       │    ├─ Groq single call: response_format={"type": "json_object"}
       │    ├─ Parse verdicts → VerificationReport(citation_coverage, verified/unsupported)
       │    └─ Out-of-range citations auto-unsupported
       │
       ├─ ConfidenceScorer.compute(question, answer, reranked, verification)
       │    ├─ retrieval_confidence = mean(rerank_score)
       │    ├─ citation_coverage = verification.citation_coverage
       │    ├─ answer_completeness = Groq judge (0-1)
       │    ├─ composite = 0.4*ret + 0.3*cit + 0.3*comp
       │    └─ IDK gate: if retrieval < 0.025 → use_idk=True, build fallback
       │
       └─ Build AskResponse with citations (verified flags), confidence, idk_fallback, used_fallback
```

### Evaluation-to-UI Loop

```
src/eval/benchmark.py::run_benchmark()
  ├─ Load golden_qa.json (56 questions: direct_lookup, multi_hop, unanswerable, ambiguous)
  ├─ Load processed blocks from data/processed/test.json
  ├─ Build OllamaHFEmbeddings (local Ollama)
  ├─ For each strategy in [fixed, structure, semantic]:
  │   ├─ _build_index(): chunk + embed + index (skips if exists unless force_rebuild)
  │   ├─ Load checkpoint (completed_ids) from data/eval/checkpoints/{strategy}_checkpoint.json
  │   ├─ For each pending question:
  │   │   ├─ HybridRetriever + Reranker → top-5
  │   │   ├─ Generator → answer + citations
  │   │   ├─ CitationVerifier → VerificationReport
  │   │   ├─ ConfidenceScorer → ConfidenceResult
  │   │   ├─ GroqJudge.judge_correctness / judge_faithfulness (paced 1s interval)
  │   │   ├─ compute_retrieval_relevance / compute_citation_accuracy
  │   │   └─ StrategyMetrics.add_case()
  │   ├─ Save checkpoint after each question
  │   └─ StrategyMetrics.finalize() → per-type averages
  ├─ _generate_report(): composite = 0.3*correct + 0.3*faith + 0.2*retr + 0.2*cite
  ├─ winning_strategy = max(composite)
  └─ Write data/eval/chunking_benchmark_report.json

GET /v1/eval/report (src/api/main.py) → serves the JSON
Streamlit Benchmark tab → fetches /v1/eval/report → renders tables + by-type JSON
```

---

## 6. Deployment & Runtime Topology (Fedora 45)

### Local `.venv` Execution (Python 3.15.2)

```bash
# Prerequisites
ollama serve &
ollama pull dengcao/Qwen3-Embedding-0.6B:Q8_0

# Setup
python3.15 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# .env must contain:
# GROQ_API_KEY=...
# NVIDIA_API_KEY=...
# HUGGING_FACE_TOKEN=...
# HUGGING_FACE_EMBEDDING_MODEL=...
# GROQ_CHAT_MODEL=...
# NVIDIA_RERANK_MODEL=...

# Ingest
python -m scripts.index_pdf --file test.pdf --strategy structure

# Run API
python -m src.api.main          # → http://localhost:8000/docs

# Run Streamlit (separate terminal)
streamlit run frontend/app.py   # → http://localhost:8501
```

- **Ollama**: runs on host `localhost:11434` (default); `src/config.py` defaults to `http://localhost:11434`
- **Groq/NVIDIA**: API keys from `.env` (never committed)
- **Indexes**: persisted to `data/indexes/{fixed,structure,semantic}/` on host filesystem
- **Checkpoints**: `data/eval/checkpoints/{strategy}_checkpoint.json` for resumable benchmark

### Docker/Podman Compose (Fedora 45 SELinux Enforcing)

```yaml
# docker-compose.yml
services:
  api:
    build: .
    ports: ["8000:8000"]
    env_file: .env
    environment:
      OLLAMA_BASE_URL: http://host.docker.internal:11434
      OLLAMA_EMBEDDING_MODEL: dengcao/Qwen3-Embedding-0.6B:Q8_0
    extra_hosts:
      - "host.docker.internal:host-gateway"
    volumes:
      - ./data:/app/data:z           # SELinux :z relabel for read/write
      - ./test.pdf:/app/test.pdf:ro,z
      - ./.env:/app/.env:ro,z
    depends_on: [frontend]

  frontend:
    image: streamlit/streamlit:latest
    ports: ["8501:8501"]
    env_file: .env
    environment:
      OLLAMA_BASE_URL: http://host.docker.internal:11434
    extra_hosts:
      - "host.docker.internal:host-gateway"
    volumes:
      - ./data:/app/data:z
      - ./frontend:/app/frontend:z
      - ./.env:/app/.env:ro,z
      - ./test.pdf:/app/test.pdf:ro,z
    command: streamlit run /app/frontend/app.py --server.address=0.0.0.0 --server.port=8501
    depends_on: [api]
```

**Key SELinux/Fedora 45 details**:
- `:z` on `./data` relabels for container read/write; `:ro,z` on `test.pdf` and `.env` for read-only
- `extra_hosts: host.docker.internal:host-gateway` routes container Ollama calls to host `localhost:11434`
- Container runs Python 3.12 (faiss-cpu wheel compatible); host runs Python 3.15.2
- `Dockerfile` uses `python:3.12-slim`, installs `libopenblas0`, `libgomp1`, `curl` for faiss-cpu/numpy runtime

---

## Appendix: Quick Reference — Key Classes & Functions

| Module | Class/Function | Signature |
|--------|----------------|-----------|
| `src.config` | `settings` | `Settings` singleton with API keys & model names |
| | `EMBED_DIM` | `1024` |
| | `CODE_TOKEN` | `re.compile(r"[a-zA-Z0-9_]+")` |
| `loader` | `load_document(path)` | `-> list[LoadedDocument]` |
| | `ingest_file(path)` | `-> (documents, raw_path, processed_path)` |
| `chunker` | `chunk_documents(docs, strategy, embed_fn?, **kw)` | `-> list[Chunk]` |
| `embeddings` | `OllamaHFEmbeddings(base_url, model, batch_size, max_retries)` | `.embed_documents(texts)`, `.embed_query(text)` |
| `indexer` | `StrategyIndexer(strategy, dim, base_dir, dedup_threshold)` | `.add_chunks(chunks, vectors)`, `.save()`, `.load()` |
| `deduplicator` | `CosineDeduplicator(dim, threshold=0.95)` | `.check_add(vec) -> bool` |
| `dense` | `DenseRetriever(strategy, base_dir)` | `.search(query_vec, top_k) -> list[(Chunk, score)]` |
| `sparse` | `SparseRetriever(strategy, base_dir)` | `.search(query, top_k) -> list[(Chunk, score)]` |
| `hybrid` | `HybridRetriever(strategy, dense_weight=0.7, sparse_weight=0.3)` | `.retrieve(query, mode, top_k) -> list[(Chunk, score)]` |
| `reranker` | `Reranker(api_key, model_id, max_retries=4)` | `.rerank(query, candidates, top_n=5) -> list[RerankedChunk]` |
| `generator` | `Generator(api_key?, model?)` | `.generate(question, chunks) -> GeneratedAnswer` |
| `verifier` | `CitationVerifier(api_key?, model?)` | `.verify(answer, chunks) -> VerificationReport` |
| `confidence` | `ConfidenceScorer(api_key?, model?, idk_threshold=0.025)` | `.compute(question, answer, reranked, verification) -> ConfidenceResult` |
| `api/main` | `FastAPI app` | `POST /v1/ask`, `GET /v1/documents`, `POST /v1/ingest`, `GET /v1/eval/report` |
| `frontend` | `Streamlit app` | Tabs: Query, Documents, Benchmark |

---

*Generated from source code at `src/`, `frontend/`, `scripts/`, `Dockerfile`, `docker-compose.yml`, `requirements.txt`, `data/eval/chunking_benchmark_report.json`. All paths, class names, function signatures, and import statements reflect the current repository state.*