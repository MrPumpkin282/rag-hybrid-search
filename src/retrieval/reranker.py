"""NVIDIA NIM reranker for ``nvidia/nemotron-3.5-rerank-1b``.

Follows the verified Phase 2 contract exactly:

* Endpoint: ``POST https://ai.api.nvidia.com/v1/retrieval/{model_id}/reranking``
* Payload:
  ``{"model": ..., "query": {"text": ...}, "passages": [{"text": ...}], "truncate": "END"}``
* The ``"image"`` key is omitted entirely for text-only chunks.
* ``rankings[*]["index"]`` is mapped back to the **filtered** candidate list.
* Raw logits are kept as ``rerank_logit`` and converted to a
  numerically stable sigmoid ``rerank_score`` in ``(0, 1)``.
* Exponential-backoff retry on ``429``/``5xx`` with graceful fallback to the
  RRF top-5 order when retries are exhausted.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import httpx

from src.ingestion.chunker import Chunk

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
NVIDIA_BASE = "https://ai.api.nvidia.com/v1/retrieval"


def _normalize_model_id(model_id: str) -> str:
    """Guard against the ``nemotron-3_5-rerank-1b`` underscore typo.

    Accepts ``nemotron-3_5-rerank-1b``, ``nvidia/nemotron-3_5-rerank-1b`` or
    the canonical ``nvidia/nemotron-3.5-rerank-1b`` and always returns the
    canonical dotted form with the ``nvidia/`` namespace.
    """
    model_id = model_id.strip()
    if model_id.startswith("nvidia/"):
        model_id = model_id[len("nvidia/"):]
    model_id = model_id.replace("nemotron-3_5-rerank-1b", "nemotron-3.5-rerank-1b")
    return f"nvidia/{model_id}"


@dataclass
class RerankedChunk:
    chunk: Chunk
    rerank_logit: float
    rerank_score: float
    used_fallback: bool = False


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid mapping an unbounded logit to (0, 1)."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    return math.exp(x) / (1.0 + math.exp(x))


class Reranker:
    def __init__(
        self,
        api_key: str,
        model_id: str,
        *,
        timeout_connect: float = 10.0,
        timeout_read: float = 30.0,
        max_retries: int = 4,
    ) -> None:
        self.api_key = api_key.strip()
        self.model_id = _normalize_model_id(model_id)
        self.timeout = httpx.Timeout(timeout_read, connect=timeout_connect)
        self.max_retries = max_retries

    def _endpoint(self) -> str:
        return f"{NVIDIA_BASE}/{self.model_id}/reranking"

    def _status(self, exc: BaseException) -> Optional[int]:
        response = getattr(exc, "response", None)
        if response is None:
            return None
        return getattr(response, "status_code", None)

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _post_with_retry(
        self, client: httpx.Client, payload: dict
    ) -> httpx.Response:
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries):
            try:
                response = client.post(
                    self._endpoint(),
                    json=payload,
                    headers=self._headers(),
                    timeout=self.timeout,
                )
                status = response.status_code
                if status in RETRYABLE_STATUS:
                    retry_after = response.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after else (2 ** attempt)
                    last_exc = RuntimeError(f"HTTP {status}")
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                status = self._status(exc)
                last_exc = exc
                if status is not None and status in RETRYABLE_STATUS:
                    delay = 2 ** attempt
                    time.sleep(delay)
                    continue
                # 400/401/403/404/422 fail loudly.
                raise
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        assert last_exc is not None
        raise last_exc

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Chunk, float]],
        top_n: int = 5,
    ) -> list[RerankedChunk]:
        """Rerank ``candidates`` and return the top-``top_n`` reranked chunks.

        On exhaustion of retries, falls back to the input order (RRF top-5)
        with ``rerank_logit`` / ``rerank_score`` derived from the input score.
        """
        if not candidates:
            return []

        # Strict payload sanitization: strip whitespace, filter empty/blank
        # passages, cap at 512 passages.
        filtered: list[Chunk] = []
        seen_texts: set[str] = set()
        for chunk, _score in candidates:
            text = chunk.text.strip()
            if not text or text in seen_texts:
                continue
            seen_texts.add(text)
            filtered.append(chunk)
        if len(filtered) > 512:
            filtered = filtered[:512]

        if not query.strip() or not filtered:
            # Fallback: preserve input order as reranked result.
            return self._fallback(candidates[:top_n], used_fallback=True)

        passages = [{"text": chunk.text} for chunk in filtered]
        payload = {
            "model": self.model_id,
            "query": {"text": query.strip()},
            "passages": passages,
            "truncate": "END",
            # "image" omitted entirely for text-only chunks.
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = self._post_with_retry(client, payload)
            data = response.json()
        except Exception:  # noqa: BLE001
            # Graceful fallback to RRF top-5 order.
            return self._fallback(candidates[:top_n], used_fallback=True)

        rankings = data.get("rankings", [])
        reranked: list[RerankedChunk] = []
        for entry in rankings:
            idx = int(entry.get("index", -1))
            if idx < 0 or idx >= len(filtered):
                continue
            chunk = filtered[idx]
            logit = float(entry.get("logit", 0.0))
            reranked.append(
                RerankedChunk(
                    chunk=chunk,
                    rerank_logit=logit,
                    rerank_score=_sigmoid(logit),
                )
            )

        reranked.sort(key=lambda rc: rc.rerank_logit, reverse=True)
        return reranked[:top_n]

    def _fallback(
        self, candidates: list[tuple[Chunk, float]], used_fallback: bool = True
    ) -> list[RerankedChunk]:
        out: list[RerankedChunk] = []
        for chunk, score in candidates:
            out.append(
                RerankedChunk(
                    chunk=chunk,
                    rerank_logit=float(score),
                    rerank_score=_sigmoid(float(score)),
                    used_fallback=used_fallback,
                )
            )
        return out
