# Hybrid RAG Pipeline — Technical Reference

This document is a concise technical reference grounded in the actual source code.

---

## 1. System Overview

### Offline Ingestion (`scripts/index_pdf.py` / `POST /v1/ingest`)

1. **Multi-format parsing** — `src/ingestion/loader.py::load_document()` dispatches by suffix:
   - `.pdf` → `pypdf.PdfReader` extracts text per page
   - `.md` → plain text, detects `#` headings
   - `.txt` → plain text, paragraph blocks
   - `.html/.htm` → `BeautifulSoup` strips scripts/styles

2. **Normalization** — `LoadedDocument` dataclass captures: `source_file`, `section_heading`, `page_number`, `text`

3. **Chunking** — `src/ingestion/chunker.py::chunk_documents()` three strategies:
   - **fixed** — `RecursiveCharacterTextSplitter` with fixed `chunk_size`/`overlap`
   - **structure** — same splitter with heading-aware separators
   - **semantic** — sentence-split + cosine similarity drops between sentence embeddings

4. **Embeddings** — `src/ingestion/embeddings.py::OllamaHFEmbeddings`:
   - Model: `dengcao/Qwen3-Embedding-0.6B:Q8_0` via local Ollama (`http://localhost:11434`)
   - Batches `embed_documents()` in chunks of 32 with retry/backoff
   - L2-normalizes to `float32`, dimension 1024

5. **Deduplication** — `src/ingestion/deduplicator.py::CosineDeduplicator` wraps `faiss.IndexFlatIP`, threshold 0.95

6. **Atomic index persistence** — `src/ingestion/indexer.py::StrategyIndexer`:
   - Isolated per strategy: `data/indexes/{fixed|structure|semantic}/`
   - Three artifacts written atomically: `index.faiss`, `chunks.jsonl`, `bm25_index.pkl`
   - Code-aware BM25 tokenizer: `re.compile(r"[a-zA-Z0-9_]+")`

### Online Query (`POST /v1/ask`)

1. **Retrieval** — `src/retrieval/hybrid.py::HybridRetriever`:
   - `mode="hybrid"`: Dense (FAISS `IndexFlatIP` cosine) + Sparse (BM25Okapi) → RRF fusion (0.7/0.3, `k=60`) → top-20
   - `mode="dense_only"`: FAISS top-k only

2. **Reranking** — `src/retrieval/reranker.py::Reranker`:
   - NVIDIA NIM `nemotron-3.5-rerank-1b` at `https://ai.api.nvidia.com/v1/retrieval/{model_id}/reranking`
   - Sigmoid normalizes logits → `rerank_score` in (0,1)
   - Exponential backoff retry on 429/5xx (max 4); fallback to RRF top-5

3. **Generation** — `src/generation/generator.py::Generator`:
   - Builds context: `[1] Source: file | Section: heading | Page: N\ntext`
   - Groq `chat.completions.create` with `temperature=0.2`
   - Returns `GeneratedAnswer(answer, model, citations=list[int])`

4. **Citation Verification** — `src/generation/verifier.py::CitationVerifier`:
   - Extracts claims from answer, finds `[n]` citations
   - Single batched Groq call with `response_format={"type": "json_object"}`
   - Returns `VerificationReport` with `citation_coverage = verified/total`

5. **Confidence Scoring** — `src/generation/confidence.py::ConfidenceScorer`:
   - `retrieval_confidence` = mean `rerank_score` of top-5
   - `citation_coverage` = from `VerificationReport`
   - `answer_completeness` = Groq judge (0.0–1.0)
   - `composite = 0.4*ret + 0.3*cit + 0.3*comp`
   - **IDK gate**: if `retrieval_confidence < 0.025` → structured fallback

---

## 2. Key Classes & Functions

| Module | Class/Function | Signature |
|--------|----------------|-----------|
| `src.config` | `settings` | `Settings` singleton with API keys & model names |
| | `EMBED_DIM` | `1024` |
| | `CODE_TOKEN` | `re.compile(r"[a-zA-Z0-9_]+")` |
| `loader` | `load_document(path)` | `-> list[LoadedDocument]` |
| `chunker` | `chunk_documents(docs, strategy, embed_fn?, **kw)` | `-> list[Chunk]` |
| `embeddings` | `OllamaHFEmbeddings` | `.embed_documents(texts)`, `.embed_query(text)` |
| `indexer` | `StrategyIndexer(strategy, dim, base_dir, dedup_threshold)` | `.add_chunks()`, `.save()`, `.load()` |
| `deduplicator` | `CosineDeduplicator(dim, threshold=0.95)` | `.check_add(vec) -> bool` |
| `dense` | `DenseRetriever(strategy, base_dir)` | `.search(query_vec, top_k) -> list[(Chunk, score)]` |
| `sparse` | `SparseRetriever(strategy, base_dir)` | `.search(query, top_k) -> list[(Chunk, score)]` |
| `hybrid` | `HybridRetriever(strategy, dense_weight=0.7, sparse_weight=0.3)` | `.retrieve(query, mode, top_k)` |
| `reranker` | `Reranker(api_key, model_id, max_retries=4)` | `.rerank(query, candidates, top_n=5)` |
| `generator` | `Generator(api_key?, model?)` | `.generate(question, chunks) -> GeneratedAnswer` |
| `verifier` | `CitationVerifier(api_key?, model?)` | `.verify(answer, chunks) -> VerificationReport` |
| `confidence` | `ConfidenceScorer(api_key?, model?, idk_threshold=0.025)` | `.compute(...) -> ConfidenceResult` |
| `api/main` | `FastAPI app` | `POST /v1/ask`, `GET /v1/documents`, `POST /v1/ingest`, `GET /v1/eval/report` |
| `frontend` | `Streamlit app` | Tabs: Query, Documents, Benchmark |

---

## 3. External Dependencies

| Package | Version | Files Importing | Role |
|---------|---------|-----------------|------|
| `fastapi` | `0.115.0` | `src/api/main.py` | REST API |
| `uvicorn[standard]` | `0.32.1` | (run via `python -m src.api.main`) | ASGI server |
| `pydantic` | `2.10.0` | `src/api/main.py`, `src/eval/metrics.py` | Validation |
| `pydantic-settings` | `2.4.0` | `src/config.py` | `.env` loading |
| `python-dotenv` | `1.0.1` | `src/config.py` | Load `.env` |
| `python-multipart` | `0.0.9` | `src/api/main.py` | File upload |
| `httpx` | `0.28.0` | `src/retrieval/reranker.py`, `src/ingestion/embeddings.py` | HTTP client |
| `groq` | `1.7.0` | `src/generation/*.py`, `src/eval/metrics.py` | Groq API client |
| `faiss-cpu` | `1.11.0` | `src/ingestion/*.py`, `src/retrieval/dense.py` | Vector index |
| `numpy` | `2.2.0` | Multiple | Arrays, math |
| `rank-bm25` | `0.2.2` | `src/ingestion/indexer.py`, `src/retrieval/sparse.py` | BM25Okapi |
| `langchain-core` | `0.3.0` | `src/ingestion/embeddings.py` | Embeddings base |
| `langchain-text-splitters` | `0.3.0` | `src/ingestion/chunker.py` | Text splitting |
| `langchain-ollama` | `0.1.0` | `src/ingestion/embeddings.py` | Ollama wrapper |
| `pypdf` | `5.0.0` | `src/ingestion/loader.py` | PDF extraction |
| `beautifulsoup4` | `4.12.0` | `src/ingestion/loader.py` | HTML parsing |
| `streamlit` | `1.41.0` | `frontend/app.py` | Dashboard UI |

---

## 4. Critical Contracts

### Centralized Config (`src/config.py`)
All environment variables, model identifiers, thresholds, and paths defined once. No module reads `.env` directly.

### Atomic Index Sync
`StrategyIndexer.save()` enforces alignment: `index.ntotal == len(chunks) == len(bm25 corpus) == lines in chunks.jsonl`

### Request Call Chain (`POST /v1/ask`)
```
POST /v1/ask → _run_pipeline → HybridRetriever.retrieve → Reranker.rerank
  → Generator.generate → CitationVerifier.verify → ConfidenceScorer.compute → AskResponse
```

---

## 5. Deployment (Fedora 45)

### Local `.venv`
```bash
ollama serve & ollama pull dengcao/Qwen3-Embedding-0.6B:Q8_0
python3.15 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# .env with GROQ_API_KEY, NVIDIA_API_KEY, etc.
python -m scripts.index_pdf --file test.pdf --strategy semantic
python -m src.api.main          # http://localhost:8000/docs
streamlit run frontend/app.py   # http://localhost:8501
```

### Docker/Podman Compose
```bash
docker compose up --build
```
- `:z` on `./data` for SELinux read/write
- `:ro,z` on `test.pdf` and `.env` for read-only
- `extra_hosts: host.docker.internal:host-gateway` routes Ollama to host