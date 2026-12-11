"""Evaluation metrics for the RAG pipeline on ``test.pdf``.

Measures four metrics per test case:

* **Answer correctness** — LLM-as-judge comparing generated answer vs golden answer.
* **Faithfulness** — whether all claims in the answer are grounded in retrieved chunks.
* **Retrieval relevance** — whether top-5 reranked chunks match expected section/page.
* **Citation accuracy** — verified citations / total citations from verifier output.

All Groq judge calls are paced with configurable concurrency and exponential
backoff on HTTP ``429`` to avoid rate-limit errors across 150+ eval queries.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from groq import Groq

from src.config import settings
from src.generation.verifier import VerificationReport
from src.ingestion.chunker import Chunk
from src.retrieval.reranker import RerankedChunk

# ---------------------------------------------------------------------------
# Metric result containers
# ---------------------------------------------------------------------------


@dataclass
class CaseMetrics:
    """Metrics for a single eval test case."""

    q_id: str
    question: str
    question_type: str
    expected_chapter: str
    expected_pages: list[int]

    answer_correctness: float = 0.0
    faithfulness: float = 0.0
    retrieval_relevance: float = 0.0
    citation_accuracy: float = 0.0

    # Supporting detail
    generated_answer: str = ""
    citations: list[int] = field(default_factory=list)
    verification: Optional[VerificationReport] = None
    judge_reason: str = ""
    retrieval_chapters: list[str] = field(default_factory=list)
    retrieval_pages: list[int] = field(default_factory=list)


@dataclass
class StrategyMetrics:
    """Aggregated metrics for one chunking strategy."""

    strategy: str
    num_cases: int = 0

    # Per-category breakdown
    by_type: dict[str, dict[str, float]] = field(default_factory=dict)

    # Aggregate averages
    avg_correctness: float = 0.0
    avg_faithfulness: float = 0.0
    avg_retrieval_relevance: float = 0.0
    avg_citation_accuracy: float = 0.0

    # Per-case results
    case_results: list[CaseMetrics] = field(default_factory=list)

    def add_case(self, case: CaseMetrics) -> None:
        self.num_cases += 1
        self.case_results.append(case)

        qtype = case.question_type
        if qtype not in self.by_type:
            self.by_type[qtype] = {
                "count": 0,
                "correctness": 0.0,
                "faithfulness": 0.0,
                "retrieval_relevance": 0.0,
                "citation_accuracy": 0.0,
            }
        bt = self.by_type[qtype]
        bt["count"] += 1
        bt["correctness"] += case.answer_correctness
        bt["faithfulness"] += case.faithfulness
        bt["retrieval_relevance"] += case.retrieval_relevance
        bt["citation_accuracy"] += case.citation_accuracy

    def finalize(self) -> None:
        """Compute averages after all cases are added."""
        if self.num_cases == 0:
            return
        self.avg_correctness = round(
            sum(c.answer_correctness for c in self.case_results) / self.num_cases, 4
        )
        self.avg_faithfulness = round(
            sum(c.faithfulness for c in self.case_results) / self.num_cases, 4
        )
        self.avg_retrieval_relevance = round(
            sum(c.retrieval_relevance for c in self.case_results) / self.num_cases, 4
        )
        self.avg_citation_accuracy = round(
            sum(c.citation_accuracy for c in self.case_results) / self.num_cases, 4
        )
        for bt in self.by_type.values():
            n = bt["count"]
            if n > 0:
                bt["correctness"] = round(bt["correctness"] / n, 4)
                bt["faithfulness"] = round(bt["faithfulness"] / n, 4)
                bt["retrieval_relevance"] = round(bt["retrieval_relevance"] / n, 4)
                bt["citation_accuracy"] = round(bt["citation_accuracy"] / n, 4)


# ---------------------------------------------------------------------------
# Groq judge client with rate-limit pacing
# ---------------------------------------------------------------------------


class GroqJudge:
    """Groq client for LLM-as-judge calls with retry/backoff pacing."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        min_interval: float = 1.0,
        max_retries: int = 5,
    ) -> None:
        self.api_key = (api_key or settings.groq_api_key).strip()
        self.model = model or settings.groq_chat_model
        self.client = Groq(api_key=self.api_key)
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._last_call = 0.0

    def _pace(self) -> None:
        """Ensure minimum interval between calls to avoid Groq 429s."""
        elapsed = time.time() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.time()

    def _call_with_retry(
        self, messages: list[dict], temperature: float = 0.0
    ) -> str:
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries):
            try:
                self._pace()
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                )
                return completion.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                msg = str(exc).lower()
                if "429" in msg or "rate limit" in msg:
                    delay = min(2 ** attempt, 30)
                    time.sleep(delay)
                    continue
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        assert last_exc is not None
        raise last_exc

    def judge_correctness(
        self, question: str, generated: str, golden: str
    ) -> tuple[float, str]:
        """Judge answer correctness against golden answer (0.0-1.0)."""
        prompt = (
            "You are an evaluation judge. Compare the GENERATED answer against "
            "the GOLDEN answer for the QUESTION below. Score correctness from "
            "0.0 (completely wrong) to 1.0 (fully correct). Respond with ONLY "
            "a JSON object: {\"score\": <float>, \"reason\": \"<string>\"}.\n\n"
            f"QUESTION: {question}\n"
            f"GENERATED: {generated}\n"
            f"GOLDEN: {golden}"
        )
        content = self._call_with_retry(
            [{"role": "user", "content": prompt}], temperature=0.0
        )
        try:
            data = json.loads(content)
            score = float(data.get("score", 0.0))
            reason = str(data.get("reason", ""))
            return round(max(0.0, min(1.0, score)), 4), reason
        except Exception:  # noqa: BLE001
            return 0.0, "judge parse failed"

    def judge_faithfulness(
        self, question: str, answer: str, context_chunks: list[str]
    ) -> tuple[float, str]:
        """Judge whether all claims in the answer are grounded in context chunks."""
        context = "\n\n".join(
            f"[{i+1}] {c}" for i, c in enumerate(context_chunks)
        )
        prompt = (
            "You are an evaluation judge. Determine whether ALL factual claims "
            "in the ANSWER are strictly grounded in the CONTEXT chunks below. "
            "Score faithfulness from 0.0 (claims not supported by context) to "
            "1.0 (all claims fully supported). Respond with ONLY a JSON object: "
            "{\"score\": <float>, \"reason\": \"<string>\"}.\n\n"
            f"QUESTION: {question}\n"
            f"ANSWER: {answer}\n"
            f"CONTEXT:\n{context}"
        )
        content = self._call_with_retry(
            [{"role": "user", "content": prompt}], temperature=0.0
        )
        try:
            data = json.loads(content)
            score = float(data.get("score", 0.0))
            reason = str(data.get("reason", ""))
            return round(max(0.0, min(1.0, score)), 4), reason
        except Exception:  # noqa: BLE001
            return 0.0, "judge parse failed"


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def compute_retrieval_relevance(
    reranked: list[RerankedChunk],
    expected_chapter: str,
    expected_pages: list[int],
) -> float:
    """Retrieval relevance: did top-5 chunks match expected section/page?"""
    if not reranked:
        return 0.0
    if not expected_chapter and not expected_pages:
        return 1.0

    matched = 0
    for rc in reranked[:5]:
        chunk = rc.chunk
        chapter_match = (
            expected_chapter
            and chunk.section_heading
            and expected_chapter.lower() in chunk.section_heading.lower()
        )
        page_match = (
            expected_pages
            and chunk.page_number is not None
            and chunk.page_number in expected_pages
        )
        if chapter_match or page_match:
            matched += 1

    return round(matched / min(len(reranked), 5), 4)


def compute_citation_accuracy(verification: VerificationReport) -> float:
    """Citation accuracy: verified citations / total citations."""
    total = verification.verified_count + verification.unsupported_count
    if total == 0:
        return 0.0
    return round(verification.verified_count / total, 4)


__all__ = [
    "CaseMetrics",
    "StrategyMetrics",
    "GroqJudge",
    "compute_retrieval_relevance",
    "compute_citation_accuracy",
]
