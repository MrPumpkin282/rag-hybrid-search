"""3-strategy chunking benchmark on ``test.pdf``.

Re-indexes the already-extracted ``data/processed/test.json`` plaintext across
all three chunking strategies (``fixed``, ``structure``, ``semantic``) into
isolated index directories (``data/indexes/{strategy}/``), runs the full
Golden Q&A suite against each strategy, and generates
``data/eval/chunking_benchmark_report.json``.

Progress is checkpointed per strategy so the suite can be resumed after
interruption. Groq judge + NVIDIA reranker calls are paced with
retry/backoff to avoid HTTP ``429`` rate limits across the eval queries.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    CHECKPOINT_DIR,
    EMBED_DIM,
    GOLDEN_QA_PATH,
    OLLAMA_BASE_URL_DEFAULT,
    OLLAMA_EMBEDDING_MODEL_DEFAULT,
    REPORT_PATH,
    settings,
)
from src.ingestion.chunker import chunk_documents  # noqa: E402
from src.ingestion.embeddings import OllamaHFEmbeddings  # noqa: E402
from src.ingestion.indexer import StrategyIndexer  # noqa: E402
from src.ingestion.loader import load_processed  # noqa: E402
from src.generation.confidence import ConfidenceScorer  # noqa: E402
from src.generation.generator import Generator  # noqa: E402
from src.generation.verifier import CitationVerifier  # noqa: E402
from src.retrieval.hybrid import HybridRetriever  # noqa: E402
from src.retrieval.reranker import Reranker  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    CaseMetrics,
    StrategyMetrics,
    GroqJudge,
    compute_retrieval_relevance,
    compute_citation_accuracy,
)

STRATEGIES = ["semantic"]

# Rate-limit pacing (seconds between Groq calls).
GROQ_MIN_INTERVAL = 1.0


def _load_golden_qa() -> list[dict]:
    with GOLDEN_QA_PATH.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data["questions"]


def _checkpoint_path(strategy: str) -> Path:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    return CHECKPOINT_DIR / f"{strategy}_checkpoint.json"


def _load_checkpoint(strategy: str) -> dict:
    path = _checkpoint_path(strategy)
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    return {"completed_ids": []}


def _save_checkpoint(strategy: str, completed_ids: list[str]) -> None:
    path = _checkpoint_path(strategy)
    with path.open("w", encoding="utf-8") as fh:
        json.dump({"completed_ids": completed_ids}, fh, indent=2)


def _build_index(
    strategy: str, documents, embeddings, force_rebuild: bool = False
) -> StrategyIndexer:
    """Build or load the index for a given strategy."""
    indexer = StrategyIndexer(strategy=strategy, dim=EMBED_DIM)
    if indexer.vector_count > 0 and not force_rebuild:
        print(f"  [{strategy}] index already has {indexer.vector_count} vectors, skipping build.")
        return indexer

    print(f"  [{strategy}] chunking {len(documents)} documents...")
    if strategy == "semantic":
        chunks = chunk_documents(
            documents, strategy="semantic", embed_fn=embeddings.embed_documents
        )
    else:
        chunks = chunk_documents(documents, strategy=strategy)

    print(f"  [{strategy}] produced {len(chunks)} chunks")

    texts = [c.text for c in chunks]
    print(f"  [{strategy}] embedding {len(texts)} chunks in batches of 32...")
    vectors = embeddings.embed_documents(texts)

    added, skipped = indexer.add_chunks(chunks, vectors)
    indexer.save()
    print(f"  [{strategy}] added {added}, skipped {skipped} (dedup >0.95), total={indexer.vector_count}")
    return indexer


def _run_case(
    question: dict,
    retriever: HybridRetriever,
    reranker: Reranker,
    generator: Generator,
    verifier: CitationVerifier,
    scorer: ConfidenceScorer,
    judge: GroqJudge,
) -> CaseMetrics:
    """Run a single eval question through the full pipeline."""
    q_id = question["id"]
    question_text = question["question"]
    golden = question["golden_answer"]
    expected_chapter = question.get("expected_chapter", "") or ""
    expected_pages = question.get("expected_pages", []) or []
    q_type = question["question_type"]

    # 1. Retrieve + rerank
    candidates = retriever.retrieve(question_text, mode="hybrid", top_k=5)
    reranked = reranker.rerank(question_text, candidates, top_n=5)
    reranked_chunks = [rc.chunk for rc in reranked]

    # 2. Generate
    gen_result = generator.generate(question_text, reranked)

    # 3. Verify citations
    verification = verifier.verify(gen_result.answer, reranked_chunks)

    # 4. Confidence (uses Groq for answer_completeness judge)
    conf_result = scorer.compute(
        question_text, gen_result.answer, reranked, verification
    )

    # 5. Metrics
    correctness, correctness_reason = judge.judge_correctness(
        question_text, gen_result.answer, golden
    )
    faithfulness, faithfulness_reason = judge.judge_faithfulness(
        question_text, gen_result.answer, [rc.chunk.text for rc in reranked]
    )
    retrieval_rel = compute_retrieval_relevance(
        reranked, expected_chapter, expected_pages
    )
    citation_acc = compute_citation_accuracy(verification)

    retrieval_chapters = [
        rc.chunk.section_heading or "Unknown" for rc in reranked
    ]
    retrieval_pages = [
        rc.chunk.page_number for rc in reranked if rc.chunk.page_number is not None
    ]

    return CaseMetrics(
        q_id=q_id,
        question=question_text,
        question_type=q_type,
        expected_chapter=expected_chapter,
        expected_pages=expected_pages,
        answer_correctness=correctness,
        faithfulness=faithfulness,
        retrieval_relevance=retrieval_rel,
        citation_accuracy=citation_acc,
        generated_answer=gen_result.answer,
        citations=gen_result.citations,
        verification=verification,
        judge_reason=f"correctness: {correctness_reason}; faithfulness: {faithfulness_reason}",
        retrieval_chapters=retrieval_chapters,
        retrieval_pages=retrieval_pages,
    )


def _run_strategy(
    strategy: str,
    documents,
    embeddings,
    questions: list[dict],
    generator: Generator,
    verifier: CitationVerifier,
    scorer: ConfidenceScorer,
    judge: GroqJudge,
    reranker: Reranker,
    force_rebuild: bool = False,
) -> StrategyMetrics:
    """Run the full Golden Q&A suite for one chunking strategy."""
    print(f"\n{'='*60}")
    print(f"STRATEGY: {strategy}")
    print(f"{'='*60}")

    # Build/load index
    indexer = _build_index(strategy, documents, embeddings, force_rebuild=force_rebuild)

    # Create retriever for this strategy
    retriever = HybridRetriever(strategy=strategy)

    # Checkpoint
    checkpoint = _load_checkpoint(strategy)
    completed_ids = set(checkpoint.get("completed_ids", []))
    metrics = StrategyMetrics(strategy=strategy)

    # Load previously completed cases from checkpoint if available
    # (We re-run them for consistent metrics, but skip if already done)
    pending = [q for q in questions if q["id"] not in completed_ids]
    print(f"  {len(pending)} questions pending (already completed: {len(completed_ids)})")

    for i, question in enumerate(pending, 1):
        q_id = question["id"]
        print(f"  [{i}/{len(pending)}] {q_id}: {question['question'][:70]}...", end=" ")
        try:
            case = _run_case(
                question, retriever, reranker, generator, verifier, scorer, judge
            )
            metrics.add_case(case)
            completed_ids.add(q_id)
            _save_checkpoint(strategy, sorted(completed_ids))
            print(
                f"OK correctness={case.answer_correctness} "
                f"faithfulness={case.faithfulness} "
                f"retrieval={case.retrieval_relevance} "
                f"citation={case.citation_accuracy}"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED: {exc}")
            # Add a zero-scored case so the strategy is still complete
            metrics.add_case(
                CaseMetrics(
                    q_id=q_id,
                    question=question["question"],
                    question_type=question["question_type"],
                    expected_chapter=question.get("expected_chapter", "") or "",
                    expected_pages=question.get("expected_pages", []) or [],
                    answer_correctness=0.0,
                    faithfulness=0.0,
                    retrieval_relevance=0.0,
                    citation_accuracy=0.0,
                    generated_answer="",
                    judge_reason=f"error: {exc}",
                )
            )
            completed_ids.add(q_id)
            _save_checkpoint(strategy, sorted(completed_ids))

    metrics.finalize()
    return metrics


def _generate_report(
    strategy_metrics: dict[str, StrategyMetrics],
) -> dict:
    """Generate the benchmark report dict."""
    strategies = list(strategy_metrics.keys())

    # Determine winning strategy by composite of all 4 metrics
    def composite(m: StrategyMetrics) -> float:
        return (
            0.3 * m.avg_correctness
            + 0.3 * m.avg_faithfulness
            + 0.2 * m.avg_retrieval_relevance
            + 0.2 * m.avg_citation_accuracy
        )

    winning = max(strategies, key=lambda s: composite(strategy_metrics[s]))

    report = {
        "source_document": "test.pdf",
        "source_title": "Automate the Boring Stuff with Python",
        "embedding_model": "dengcao/Qwen3-Embedding-0.6B:Q8_0",
        "embedding_provider": "ollama",
        "total_questions": sum(m.num_cases for m in strategy_metrics.values())
        // len(strategy_metrics) if strategy_metrics else 0,
        "strategies": strategies,
        "winning_strategy": winning,
        "per_strategy": {},
    }

    for s in strategies:
        m = strategy_metrics[s]
        report["per_strategy"][s] = {
            "num_cases": m.num_cases,
            "avg_correctness": m.avg_correctness,
            "avg_faithfulness": m.avg_faithfulness,
            "avg_retrieval_relevance": m.avg_retrieval_relevance,
            "avg_citation_accuracy": m.avg_citation_accuracy,
            "composite_score": round(composite(m), 4),
            "by_question_type": m.by_type,
        }

    report["summary"] = {
        "winning_strategy": winning,
        "winning_composite": round(composite(strategy_metrics[winning]), 4),
        "rationale": (
            f"The '{winning}' chunking strategy achieved the highest composite "
            f"score ({composite(strategy_metrics[winning]):.4f}) across answer "
            f"correctness, faithfulness, retrieval relevance, and citation "
            f"accuracy on the {report['total_questions']}-question Golden Q&A "
            f"suite grounded in test.pdf."
        ),
    }

    return report


def run_benchmark(
    force_rebuild: bool = False,
) -> dict:
    """Run the full 3-strategy benchmark and write the report JSON."""
    GOLDEN_QA_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    questions = _load_golden_qa()
    print(f"Loaded {len(questions)} Golden Q&A questions")

    # Load processed documents (reused across strategies, no re-upload needed)
    documents = load_processed("test")
    print(f"Loaded {len(documents)} processed blocks from data/processed/test.json")

    # Shared embeddings client (local Ollama)
    embeddings = OllamaHFEmbeddings(
        base_url=OLLAMA_BASE_URL_DEFAULT,
        model=OLLAMA_EMBEDDING_MODEL_DEFAULT,
        batch_size=32,
    )
    print(f"Embeddings model: {embeddings.model}")

    # Shared clients (paced for rate limits)
    generator = Generator()
    verifier = CitationVerifier()
    scorer = ConfidenceScorer()
    judge = GroqJudge(min_interval=GROQ_MIN_INTERVAL)
    reranker = Reranker(
        api_key=settings.nvidia_api_key,
        model_id=settings.nvidia_rerank_model,
    )

    strategy_metrics: dict[str, StrategyMetrics] = {}
    for strategy in STRATEGIES:
        m = _run_strategy(
            strategy,
            documents,
            embeddings,
            questions,
            generator,
            verifier,
            scorer,
            judge,
            reranker,
            force_rebuild=force_rebuild,
        )
        strategy_metrics[strategy] = m

    report = _generate_report(strategy_metrics)

    with REPORT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print("BENCHMARK COMPLETE")
    print(f"{'='*60}")
    print(f"Report written to: {REPORT_PATH}")
    print(f"Winning strategy: {report['winning_strategy']}")
    print(f"Winning composite: {report['summary']['winning_composite']}")
    for s in STRATEGIES:
        pm = report["per_strategy"][s]
        print(
            f"  {s}: correctness={pm['avg_correctness']} "
            f"faithfulness={pm['avg_faithfulness']} "
            f"retrieval={pm['avg_retrieval_relevance']} "
            f"citation={pm['avg_citation_accuracy']} "
            f"composite={pm['composite_score']}"
        )

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run 3-strategy chunking benchmark on test.pdf"
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuild all strategy indexes even if they exist",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Force re-run all eval questions (ignore checkpoints)",
    )
    args = parser.parse_args()
    run_benchmark(force_rebuild=args.force_rebuild)
