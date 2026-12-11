"""Streamlit dashboard for the Hybrid RAG Pipeline.

Tabs:
  Query         - Ask questions, view citations, confidence, Hybrid vs Dense-Only.
  Documents     - List indexed docs and re-index controls.
  Benchmark     - 3-strategy chunking benchmark report from /v1/eval/report.
"""
from __future__ import annotations

from pathlib import Path

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_BASE = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Hybrid RAG Pipeline",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Hybrid RAG Pipeline — *Automate the Boring Stuff with Python*")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("Settings")
strategy = st.sidebar.selectbox(
    "Chunking strategy",
    ["structure", "fixed", "semantic"],
    index=0,
    help="Which pre-built index to query.",
)
retrieval_mode = st.sidebar.radio(
    "Retrieval mode",
    ["hybrid", "dense_only"],
    index=0,
    help="Hybrid = RRF fusion of dense + BM25; dense_only = FAISS vectors only.",
)
top_k = st.sidebar.slider("Top-k chunks", 1, 10, 5)
st.sidebar.divider()
if st.sidebar.button("Refresh document list"):
    st.session_state.pop("docs", None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def api_get(path: str, params: dict | None = None) -> dict:
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as exc:  # noqa: BLE001
        st.error(f"API error calling {path}: {exc}")
        return {}


def api_post(path: str, json_body: dict) -> dict:
    try:
        r = requests.post(f"{API_BASE}{path}", json=json_body, timeout=120)
        r.raise_for_status()
        return r.json()
    except Exception as exc:  # noqa: BLE001
        st.error(f"API error calling {path}: {exc}")
        return {}


# ---------------------------------------------------------------------------
# Tab: Query
# ---------------------------------------------------------------------------
tab_query, tab_docs, tab_benchmark = st.tabs(
    ["Query", "Documents", "Benchmark"]
)

with tab_query:
    st.subheader("Ask a question")
    question = st.text_input(
        "Question",
        placeholder="e.g. How does os.walk() work?",
    )
    col_ask, col_clear = st.columns([1, 1])
    with col_ask:
        ask_clicked = st.button("Ask", type="primary")
    with col_clear:
        if st.button("Clear"):
            st.session_state.pop("last_answer", None)

    if ask_clicked and question.strip():
        with st.spinner("Retrieving, reranking, generating, verifying..."):
            result = api_post(
                "/v1/ask",
                {
                    "question": question,
                    "strategy": strategy,
                    "retrieval_mode": retrieval_mode,
                    "top_k": top_k,
                },
            )
        if result:
            st.session_state["last_answer"] = result

    answer = st.session_state.get("last_answer")
    if answer:
        st.divider()
        st.subheader("Answer")
        st.write(answer.get("answer", ""))

        # Confidence breakdown
        conf = answer.get("confidence", {})
        st.divider()
        st.subheader("Confidence Score")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Retrieval", f"{conf.get('retrieval_confidence', 0):.3f}")
        with c2:
            st.metric("Citation Coverage", f"{conf.get('citation_coverage', 0):.3f}")
        with c3:
            st.metric("Completeness", f"{conf.get('answer_completeness', 0):.3f}")
        with c4:
            st.metric("Composite", f"{conf.get('composite', 0):.3f}")

        # IDK fallback
        idk = answer.get("idk_fallback", {})
        if idk.get("triggered") or answer.get("used_fallback"):
            st.error("🛑 Structured 'I don't know' fallback triggered")
            st.write("**Found summary:**", idk.get("found_summary", ""))
            st.write("**Missing info:**", idk.get("missing_info", ""))
            if idk.get("suggested_sections"):
                st.write("**Suggested sections:**", ", ".join(idk["suggested_sections"]))

        # Citations
        st.divider()
        st.subheader("Citations")
        citations = answer.get("citations", [])
        if not citations:
            st.info("No citations returned.")
        for cit in citations:
            num = cit.get("citation_number")
            with st.expander(
                f"[{num}] {cit.get('source_file', '?')} — "
                f"p.{cit.get('page_number', '?')} — "
                f"{cit.get('section_heading', 'Unknown section')}",
                expanded=False,
            ):
                st.write("**Chunk text:**")
                st.write(cit.get("chunk_text", ""))
                st.write(f"**Rerank score:** {cit.get('rerank_score', 0):.4f}")
                supported = cit.get("supported")
                if supported is True:
                    st.success("✅ Citation verified")
                elif supported is False:
                    st.error("❌ Citation NOT supported")
                else:
                    st.info("⚪ Verification not available")

# ---------------------------------------------------------------------------
# Tab: Documents
# ---------------------------------------------------------------------------
with tab_docs:
    st.subheader("Indexed Documents")
    if st.button("Load document list", key="load_docs"):
        docs_data = api_get("/v1/documents")
        st.session_state["docs"] = docs_data
    docs_data = st.session_state.get("docs") or api_get("/v1/documents")

    if docs_data:
        st.write(f"**Active strategy:** {docs_data.get('active_strategy', '?')}")
        st.write(f"**Available strategies:** {', '.join(docs_data.get('available_strategies', []))}")
        st.write("**Strategy indexes:**")
        st.json(docs_data.get("strategy_indexes", {}))

        st.divider()
        st.write("**Documents:**")
        for d in docs_data.get("documents", []):
            with st.expander(f"{d.get('source_file', '?')} ({d.get('chunk_count', 0)} chunks)"):
                st.write(f"Chunk count: {d.get('chunk_count', 0)}")
                st.write(f"Page count: {d.get('page_count', '?')}")
                st.write(f"Sections: {', '.join(d.get('section_headings', [])) or 'None'}")

    st.divider()
    st.subheader("Re-index a stored document")
    raw_files = []
    try:
        raw_dir = Path("data/raw")
        if raw_dir.exists():
            raw_files = [p.name for p in raw_dir.iterdir() if p.is_file()]
    except Exception:
        pass
    if raw_files:
        sel_file = st.selectbox("Select stored document", raw_files)
        sel_strategy = st.selectbox(
            "Indexing strategy", ["fixed", "structure", "semantic"], index=1
        )
        if st.button("Re-index document"):
            result = api_post(
                "/v1/ingest",
                {"file": sel_file, "strategy": sel_strategy, "reindex": True},
            )
            if result:
                st.success(
                    f"Indexed {result.get('source_file')}: "
                    f"{result.get('chunks_added')} added, "
                    f"{result.get('chunks_skipped')} skipped, "
                    f"total {result.get('vector_count')} vectors."
                )
                st.session_state.pop("docs", None)
    else:
        st.info("No stored documents found in data/raw/.")

# ---------------------------------------------------------------------------
# Tab: Benchmark
# ---------------------------------------------------------------------------
with tab_benchmark:
    st.subheader("Chunking Benchmark Report")
    report = api_get("/v1/eval/report")
    if report:
        st.write(f"**Source:** {report.get('source_title', '?')}")
        st.write(f"**Winning strategy:** {report.get('summary', {}).get('winning_strategy', '?')}")
        st.write(f"**Winning composite:** {report.get('summary', {}).get('winning_composite', 0):.4f}")
        st.write(report.get("summary", {}).get("rationale", ""))

        st.divider()
        st.write("**Per-strategy comparison:**")
        per = report.get("per_strategy", {})
        rows = []
        for st_name, m in per.items():
            rows.append(
                {
                    "Strategy": st_name,
                    "Cases": m.get("num_cases", 0),
                    "Correctness": m.get("avg_correctness", 0),
                    "Faithfulness": m.get("avg_faithfulness", 0),
                    "Retrieval": m.get("avg_retrieval_relevance", 0),
                    "Citation Accuracy": m.get("avg_citation_accuracy", 0),
                    "Composite": m.get("composite_score", 0),
                }
            )
        st.dataframe(rows, use_container_width=True)

        st.divider()
        st.write("**By question type:**")
        for st_name, m in per.items():
            st.write(f"**{st_name}**")
            st.json(m.get("by_question_type", {}))
    else:
        st.info("No benchmark report available. Run Phase 4 benchmark first.")
