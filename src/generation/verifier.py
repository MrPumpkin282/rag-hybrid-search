"""Batched citation verification via a single Groq LLM-as-judge call.

Parses inline ``[n]`` citations from the generated answer, pairs each cited
claim with its source chunk, and verifies all pairs in **one** structured-JSON
LLM-as-judge request to Groq. Guards against zero citations
(``citation_coverage = 0.0``) and out-of-range citation numbers (flagged as
unsupported instead of raising ``IndexError``).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from groq import Groq

from src.config import settings
from src.ingestion.chunker import Chunk

CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class CitationResult:
    citation_number: int
    claim: str
    chunk_index: int  # 0-based index into retrieved chunks
    supported: bool
    reason: str


@dataclass
class VerificationReport:
    citations: list[CitationResult]
    citation_coverage: float  # verified / total claims (0.0 when no claims)
    verified_count: int
    unsupported_count: int
    out_of_range: list[int] = field(default_factory=list)


class CitationVerifier:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = 4,
        max_tokens: int = 1024,
    ) -> None:
        self.api_key = (api_key or settings.groq_api_key).strip()
        self.model = model or settings.groq_chat_model
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.client = Groq(api_key=self.api_key)

    def _call_with_retry(
        self, messages: list[dict], temperature: float = 0.0, response_format: dict | None = None
    ) -> str:
        last_exc: BaseException | None = None
        for attempt in range(self.max_retries):
            try:
                kwargs = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": self.max_tokens,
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

    def _extract_claims(
        self, answer: str, num_chunks: int
    ) -> tuple[list[dict], list[int]]:
        """Extract (claim, citation_number) pairs and out-of-range citations.

        Finds all citations globally in the answer, not just per-sentence.
        Each unique citation number becomes one claim with surrounding context.
        """
        claims: list[dict] = []
        out_of_range: list[int] = []

        # Find all citation numbers in the answer, preserving order
        all_numbers = [int(m) for m in CITATION_RE.findall(answer)]
        if not all_numbers:
            return claims, out_of_range

        # Deduplicate while preserving first occurrence order
        seen: set[int] = set()
        unique_numbers = [n for n in all_numbers if not (n in seen or seen.add(n))]

        for n in unique_numbers:
            if n < 1 or n > num_chunks:
                if n not in out_of_range:
                    out_of_range.append(n)
                continue

            # Extract surrounding context (~200 chars) as the claim text
            pattern = rf".{{0,200}}\[{n}\]\.{{0,200}}"
            match = re.search(pattern, answer)
            claim_text = match.group(0) if match else answer

            claims.append(
                {
                    "claim": claim_text.strip(),
                    "citation_number": n,
                    "chunk_index": n - 1,
                }
            )
        return claims, out_of_range

    def verify(
        self,
        answer: str,
        chunks: list[Chunk],
    ) -> VerificationReport:
        """Verify all cited claims in a single batched Groq judge call."""
        num_chunks = len(chunks)
        claims, out_of_range = self._extract_claims(answer, num_chunks)

        # Zero-citation guard: no claims → coverage 0.0, no division by zero.
        if not claims and not out_of_range:
            return VerificationReport(
                citations=[],
                citation_coverage=0.0,
                verified_count=0,
                unsupported_count=0,
                out_of_range=[],
            )

        # Build the batch verification payload: each claim references a chunk.
        pairs = []
        for claim in claims:
            chunk = chunks[claim["chunk_index"]]
            pairs.append(
                {
                    "citation_number": claim["citation_number"],
                    "claim": claim["claim"],
                    "cited_chunk_text": chunk.text,
                    "chunk_index": claim["chunk_index"],
                }
            )

        # Out-of-range citations are automatically unsupported.
        unsupported_results: list[CitationResult] = []
        for n in out_of_range:
            unsupported_results.append(
                CitationResult(
                    citation_number=n,
                    claim="<no claim text>",
                    chunk_index=-1,
                    supported=False,
                    reason=f"citation [{n}] out of range (only {num_chunks} chunks retrieved)",
                )
            )

        verified_count = 0
        unsupported_count = len(out_of_range)
        results: list[CitationResult] = list(unsupported_results)

        if pairs:
            system_prompt = (
                "You are a citation-verification judge. You will receive a "
                "JSON array of pairs, each with a citation_number, a claim, "
                "and the cited_chunk_text. For each pair, determine whether "
                "the claim is supported by the cited chunk text. Respond with "
                "ONLY a JSON array of objects, each with: "
                "{\"citation_number\": int, \"supported\": bool, \"reason\": "
                "string}. Do not include any other text."
            )
            user_prompt = (
                "Verify these cited claims against their source chunks. "
                "Respond with a JSON array.\n"
                f"{json.dumps(pairs, ensure_ascii=False)}"
            )

            try:
                completion = self._call_with_retry(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                content = completion or "[]"
                verdicts = json.loads(content)
                if isinstance(verdicts, dict):
                    # Some models wrap the array under a key.
                    verdicts = verdicts.get("results", verdicts.get("verdicts", []))
                verdict_map = {
                    int(v.get("citation_number", -1)): v for v in verdicts
                }

                for claim in pairs:
                    n = claim["citation_number"]
                    v = verdict_map.get(n, {})
                    supported = bool(v.get("supported", False))
                    reason = str(v.get("reason", "no verdict returned"))
                    if supported:
                        verified_count += 1
                    else:
                        unsupported_count += 1
                    results.append(
                        CitationResult(
                            citation_number=n,
                            claim=claim["claim"],
                            chunk_index=claim["chunk_index"],
                            supported=supported,
                            reason=reason,
                        )
                    )
            except Exception:  # noqa: BLE001
                # If the judge call fails, mark all batch claims unsupported.
                unsupported_count += len(pairs)
                for claim in pairs:
                    results.append(
                        CitationResult(
                            citation_number=claim["citation_number"],
                            claim=claim["claim"],
                            chunk_index=claim["chunk_index"],
                            supported=False,
                            reason="judge call failed",
                        )
                    )

        total_claims = len(claims)
        citation_coverage = (
            verified_count / total_claims if total_claims > 0 else 0.0
        )

        return VerificationReport(
            citations=results,
            citation_coverage=round(citation_coverage, 4),
            verified_count=verified_count,
            unsupported_count=unsupported_count,
            out_of_range=out_of_range,
        )


CITATION_RE = re.compile(r"\[(\d+)\]")