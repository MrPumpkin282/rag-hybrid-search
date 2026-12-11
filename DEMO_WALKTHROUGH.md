# Demo Walkthrough — Hybrid RAG Pipeline

**Target:** under 4 minutes.
**Prerequisites:** API on `http://localhost:8000`, Streamlit on `http://localhost:8501`, `test.pdf` indexed (semantic strategy).

---

## 0. Setup (0:30)
Open two tabs:
- **Tab A:** Streamlit `http://localhost:8501`
- **Tab B:** FastAPI docs `http://localhost:8000/docs`

Confirm Ollama serves `dengcao/Qwen3-Embedding-0.6B:Q8_0` on `http://localhost:11434`.

---

## 1. Inspect Indexed Document (0:45)

**Streamlit — Documents tab**
1. Click **"Load document list"**.
2. Observe: Active strategy `semantic`, `test.pdf` — 499 blocks, ~487 pages, strategy indexes: `fixed: 1300`, `structure: 1120`, `semantic: 6134` vectors.
3. Click `test.pdf` to see chunk count, page count, section headings.

**API (Tab B):** `GET /v1/documents` → returns `documents[]`, `active_strategy`, `available_strategies`, `strategy_indexes`.

---

## 2. Technical Query — Hybrid vs Dense-Only (1:15)

**Streamlit — Query tab**
1. Chunking strategy = `semantic`, Retrieval mode = `hybrid`.
2. Question: *"How does os.walk() work?"*
3. Click **Ask**. Read answer with inline `[1]…[5]` citations.
4. Click each citation `[n]` expander: exact chunk text, page number, section heading, rerank score, verification flag (✅/❌).
5. Switch Retrieval mode to `dense_only`, click **Ask** again, compare.

**Expected:** Hybrid combines dense semantic + sparse code-token matches (`os.walk`, `for loop`, `directory tree`). Dense-only returns vector-proximate chunks only. Confidence shows: Retrieval, Citation Coverage, Answer Completeness, Composite.

---

## 3. Trigger "I Don't Know" Gate (0:45)

**Streamlit — Query tab**
1. Question: *"How do I deploy a Kubernetes cluster on AWS?"*
2. Click **Ask**.
3. Observe red **"Structured 'I don't know' fallback triggered"** banner.
4. Read: **Found summary** (partial matches), **Missing info** (e.g., "Low retrieval confidence (0.02 < 0.025)"), **Suggested sections** (chapters/page ranges).

**API (Tab B):** `POST /v1/ask` → `used_fallback: true`, `idk_fallback.triggered: true`, plus `found_summary`, `missing_info`, `suggested_sections`.

---

## 4. Benchmark Comparison (0:45)

**Streamlit — Benchmark tab**
1. Loads `/v1/eval/report` → `data/eval/chunking_benchmark_report.json`.
2. Headline: Source *Automate the Boring Stuff with Python*, Winning strategy **semantic**, Winning composite **0.6876**.
3. Per-strategy table:

| Strategy | Cases | Correctness | Faithfulness | Retrieval | Citation | Composite |
|----------|-------|-------------|--------------|-----------|----------|-----------|
| semantic | 30 | 0.5833 | 1.0 | 0.26 | 0.8028 | **0.6876** |

4. Expand **By question type** breakdown (direct_lookup / multi_hop / unanswerable / ambiguous).
5. Read winning rationale under "Summary".

---

## Success Criteria

- [ ] `/v1/documents` lists `test.pdf` with chunk counts and strategy indexes
- [ ] Hybrid query returns answer with `[1]`–`[5]` clickable citations (text, page, section)
- [ ] Citation verification flags (✅/❌) appear per citation
- [ ] 3-part confidence breakdown (retrieval / citation coverage / completeness / composite) displayed
- [ ] Out-of-scope question triggers structured IDK with found/missing/suggested sections
- [ ] Benchmark tab shows the 3-strategy table and winning strategy from real report JSON

**Total estimated time: ~4 minutes.**