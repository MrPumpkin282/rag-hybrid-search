"""3-part composite confidence scorer and structured ``I don't know`` gate.

Combines:
  (a) retrieval confidence  - mean sigmoid-normalized reranker scores
  (b) citation coverage     - verified citations / total claims (0.0 when none)
  (c) answer completeness   - Groq judge rating (0.0-1.0)

If retrieval confidence falls below a configurable threshold (default 0.025),
the pipeline returns a structured ``I don't know`` fallback listing what
partial context was found, what could not be verified, and which
chapters/page ranges of ``test.pdf`` to inspect manually.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import json
import time

from groq import Groq

from src.config import settings
from src.generation.verifier import VerificationReport
from src.retrieval.reranker import RerankedChunk

IDK_THRESHOLD = 0.025


@dataclass
class ConfidenceScore:
    retrieval_confidence: float
    citation_coverage: float
    answer_completeness: float
    composite: float


@dataclass
class IdkFallback:
    triggered: bool
    found_summary: str
    missing_info: str
    suggested_sections: list[str] = field(default_factory=list)


@dataclass
class ConfidenceResult:
    score: ConfidenceScore
    idk: IdkFallback
    use_idk: bool


class ConfidenceScorer:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        idk_threshold: float = IDK_THRESHOLD,
        max_retries: int = 4,
    ) -> None:
        self.api_key = (api_key or settings.groq_api_key).strip()
        self.model = model or settings.groq_chat_model
        self.idk_threshold = float(idk_threshold)
        self.max_retries = max_retries
        self.client = Groq(api_key=self.api_key)

    def _call_with_retry(
        self, messages: list[dict], temperature: float = 0.0, response_format: Optional[dict] = None
    ) -> str:
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries):
            try:
                kwargs = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                }
                if response_format:
                    kwargs["response_format"] = response_format
                completion = self.client.chat.completions.create(**kwargs)
                return completion.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                msg = str(exc).lower()
                if "429" in msg or "rate limit" in msg:
                    delay = min(2 ** attempt, 60)
                    time.sleep(delay)
                    continue
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        assert last_exc is not None
        raise last_exc

    def retrieval_confidence(
        self, reranked: list[RerankedChunk]
    ) -> float:
        if not reranked:
            return 0.0
        return round(sum(rc.rerank_score for rc in reranked) / len(reranked), 4)

    def answer_completeness(
        self, question: str, answer: str
    ) -> float:
        """Groq judge rating (0.0-1.0) of whether all parts of the question
        were addressed by the answer."""
        prompt = (
            "Rate how completely the answer addresses the user's question, "
            "on a scale from 0.0 (not at all) to 1.0 (fully). Respond with "
            "ONLY a single JSON number between 0 and 1.\n\n"
            f"Question: {question}\nAnswer: {answer}"
        )
        try:
            content = self._call_with_retry(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            data = json.loads(content or "0.0")
            if isinstance(data, dict):
                for key in ("score", "completeness", "rating", "value"):
                    if key in data:
                        data = data[key]
                        break
            return round(max(0.0, min(1.0, float(data))), 4)
        except Exception:  # noqa: BLE001
            return 0.5

    def compute(
        self,
        question: str,
        answer: str,
        reranked: list[RerankedChunk],
        verification: VerificationReport,
    ) -> ConfidenceResult:
        retrieval_conf = self.retrieval_confidence(reranked)
        citation_cov = verification.citation_coverage
        completeness = self.answer_completeness(question, answer)

        composite = round(
            0.4 * retrieval_conf + 0.3 * citation_cov + 0.3 * completeness, 4
        )

        score = ConfidenceScore(
            retrieval_confidence=retrieval_conf,
            citation_coverage=citation_cov,
            answer_completeness=completeness,
            composite=composite,
        )

        if retrieval_conf < self.idk_threshold:
            idk = self._build_idk(question, answer, reranked, verification)
            return ConfidenceResult(score=score, idk=idk, use_idk=True)

        return ConfidenceResult(
            score=score, idk=IdkFallback(triggered=False, found_summary="", missing_info=""), use_idk=False
        )

    def _build_idk(
        self,
        question: str,
        answer: str,
        reranked: list[RerankedChunk],
        verification: VerificationReport,
    ) -> IdkFallback:
        found_parts = []
        for rc in reranked[:3]:
            heading = rc.chunk.section_heading or "Unknown section"
            page = rc.chunk.page_number if rc.chunk.page_number is not None else "?"
            found_parts.append(
                f"[{rc.chunk.source_document} p.{page} '{heading}']: "
                f"{rc.chunk.text[:120]}..."
            )
        found_summary = (
            "Partial matches found in retrieved chunks:\n"
            + "\n".join(found_parts)
            if found_parts
            else "No relevant context found in the index."
        )

        missing = []
        if verification.out_of_range:
            missing.append(
                f"Citations out of range: {verification.out_of_range}"
            )
        if verification.unsupported_count > 0:
            missing.append(
                f"{verification.unsupported_count} cited claim(s) not supported by source chunks"
            )
        if retrieval_conf := self.retrieval_confidence(reranked):
            missing.append(
                f"Low retrieval confidence ({retrieval_conf:.2f} < threshold {self.idk_threshold})"
            )
        missing_info = (
            "\n".join(f"- {m}" for m in missing)
            if missing
            else "The question could not be answered from the available context."
        )

        # Suggested sections/pages from the retrieved chunks for manual inspection.
        suggested = []
        seen: set[str] = set()
        for rc in reranked[:5]:
            key = f"{rc.chunk.section_heading or 'Unknown'} (p. {rc.chunk.page_number})"
            if key not in seen:
                seen.add(key)
                suggested.append(key)

        return IdkFallback(
            triggered=True,
            found_summary=found_summary,
            missing_info=missing_info,
                suggested_sections=suggested,
            )
