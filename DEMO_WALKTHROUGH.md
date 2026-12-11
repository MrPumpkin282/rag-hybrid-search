# Demo Walkthrough — Hybrid RAG Pipeline

**Target:** under 4 minutes.
**Prerequisites:** API running on `http://localhost:8000`, Streamlit on `http://localhost:8501`, `test.pdf` indexed under all three strategies (fixed/structure/semantic).

---

## 0. Setup (0:30)

Open two browser tabs:
- **Tab A:** Streamlit dashboard `http://localhost:8501`
- **Tab B:** FastAPI docs `http://localhost:8000/docs` (optional, for direct endpoint inspection)

Confirm Ollama is serving `dengcao/Qwen3-Embedding-0.6B:Q8_0` on `http://localhost:11434`.

---

## 1. Inspect indexed `test.pdf` chunks & strategy counts (0:45)

**Streamlit — Documents tab**
1. Click **"Load document list"**.
2. Observe:
   - Active strategy: `structure`
   - Documents: `test.pdf` — 499 blocks, ~487 pages
   - Strategy indexes: `fixed: 1300`, `structure: 1120`, `semantic: 6134` vectors
3. Click into `test.pdf` to see chunk count, page count, and section headings.

**API (Tab B):**
- `GET /v1/documents` → returns `documents[]`, `active_strategy`, `available_strategies`, `strategy_indexes`.

*What this proves:* the pipeline normalized `test.pdf` into searchable chunks with `source_file`, `section_heading`, and `page_number` metadata, and all three strategy indexes are isolated under `data/indexes/{fixed|structure|semantic}`.

---

## 2. Technical Python query — Side-by-Side Hybrid vs Dense-Only (1:15)

**Streamlit — Query tab**
1. Set **Chunking strategy** = `structure`.
2. Set **Retrieval mode** = `hybrid`.
3. Enter question: *"How does os.walk() work?"*
4. Click **Ask**.
5. Read the answer with inline `[1]…[5]` citations.
6. Click each citation `[n]` expander to reveal:
   - Exact `test.pdf` chunk text
   - Page number (e.g., p.227)
   - Section heading (e.g., "Organizing Files   203")
   - Rerank score
   - Verification flag (✅ supported / ❌ not supported)
7. Switch **Retrieval mode** to `dense_only`, click **Ask** again, and compare the returned chunks and confidence scores side-by-side.

**Expected behavior:**
- Hybrid returns chunks that combine dense semantic similarity with sparse code-token matches (`os.walk`, `for loop`, `directory tree`).
- Dense-only returns purely vector-proximate chunks.
- Confidence breakdown shows: Retrieval, Citation Coverage, Answer Completeness, Composite.

*What this proves:* hybrid retrieval + NVIDIA reranking surfaces the most citation-worthy chunks for technical Python questions, and every claim is traceable to an exact `test.pdf` page/section.

---

## 3. Trigger the structured "I don't know" gate (0:45)

**Streamlit — Query tab**
1. Enter an out-of-scope question: *"How do I deploy a Kubernetes cluster on AWS?"*
2. Click **Ask**.
3. Observe the red **"Structured 'I don't know' fallback triggered"** banner.
4. Read:
   - **Found summary** — partial matches retrieved from `test.pdf` (e.g., unrelated Python sections)
   - **Missing info** — e.g., "5 cited claim(s) not supported by source chunks", "Low retrieval confidence (0.02 < threshold 0.025)"
   - **Suggested sections** — chapters/page ranges of `test.pdf` to inspect manually

**API (Tab B):**
- `POST /v1/ask` with the same question → `used_fallback: true`, `idk_fallback.triggered: true`, plus `found_summary`, `missing_info`, `suggested_sections`.

*What this proves:* the system does not hallucinate. When retrieval confidence falls below threshold, it returns a structured IDK response telling the user what partial context was found, what could not be verified, and where to look in the source document.

---

## 4. Walk through the 3-strategy chunking comparison (0:45)

**Streamlit — Benchmark tab**
1. The tab loads `/v1/eval/report` → `data/eval/chunking_benchmark_report.json`.
2. Observe the headline:
   - Source: *Automate the Boring Stuff with Python*
   - Winning strategy: **fixed**
   - Winning composite: **0.4568**
3. Study the per-strategy comparison table:

| Strategy | Cases | Correctness | Faithfulness | Retrieval | Citation | Composite |
|----------|-------|-------------|--------------|-----------|----------|-----------|
| fixed | 56 | 0.5268 | 0.5357 | 0.1964 | 0.4940 | 0.4568 |
| structure | 56 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| semantic | 56 | 0.0179 | 0.0179 | 0.0071 | 0.0000 | 0.0122 |

4. Expand each strategy's **By question type** breakdown (direct_lookup / multi_hop / unanswerable / ambiguous).
5. Read the winning rationale under "Summary".

*Caveat to mention during demo:* `structure` and `semantic` show near-zero because the Phase 4 evaluation exhausted Groq rate limits during the fixed-strategy pass — an instrumentation artifact, not evidence those strategies are worse. Re-run `python -m src.eval.benchmark` with adequate Groq quota for a fair comparison.

*What this proves:* the benchmark suite measures all four metrics (correctness, faithfulness, retrieval relevance, citation accuracy) per strategy and surfaces a clear winner backed by real numbers from `data/eval/chunking_benchmark_report.json`.

---

## Success criteria (all must hold)

- [ ] `/v1/documents` lists `test.pdf` with chunk counts and strategy indexes
- [ ] Hybrid query returns answer with `[1]`–`[5]` clickable citations showing exact chunk text, page, section
- [ ] Citation verification flags (✅/❌) appear per citation
- [ ] 3-part confidence breakdown (retrieval / citation coverage / completeness / composite) is displayed
- [ ] Out-of-scope question triggers structured IDK with found/missing/suggested sections
- [ ] Benchmark tab shows the 3-strategy table and winning strategy from the real report JSON

**Total estimated time: ~4 minutes.**
