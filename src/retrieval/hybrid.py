"""Hybrid retrieval combining dense (FAISS) and sparse (BM25) search.

Supports two modes:

* ``hybrid`` — combine dense and sparse ranked lists via weighted Reciprocal
  Rank Fusion (RRF) and return the top-20 fused candidates.
* ``dense_only`` — return the top-20 dense candidates directly.
"""
from __future__ import annotations

from pathlib import Path

from src.config import OLLAMA_BASE_URL_DEFAULT, OLLAMA_EMBEDDING_MODEL_DEFAULT
from src.ingestion.chunker import Chunk
from src.ingestion.embeddings import OllamaHFEmbeddings
from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import SparseRetriever

# RRF constant.
RRF_K = 60


class HybridRetriever:
    def __init__(
        self,
        strategy: str,
        *,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        base_dir: str | Path = "data/indexes",
    ) -> None:
        self.strategy = strategy
        self.dense_weight = float(dense_weight)
        self.sparse_weight = float(sparse_weight)
        self.base_dir = Path(base_dir)
        self.dense = DenseRetriever(strategy, base_dir=base_dir)
        self.sparse = SparseRetriever(strategy, base_dir=base_dir)
        self._embeddings = None

    def _embed_query(self, query: str) -> list[float]:
        if self._embeddings is None:
            self._embeddings = OllamaHFEmbeddings(
                base_url=OLLAMA_BASE_URL_DEFAULT,
                model=OLLAMA_EMBEDDING_MODEL_DEFAULT,
                batch_size=32,
            )
        return self._embeddings.embed_query(query)

    @staticmethod
    def _rrf_score(rank: int, weight: float, k: int = RRF_K) -> float:
        return weight * (1.0 / (k + rank))

    def _fuse(
        self,
        dense_results: list[tuple[Chunk, float]],
        sparse_results: list[tuple[Chunk, float]],
        top_n: int = 20,
    ) -> list[tuple[Chunk, float]]:
        dense_rank: dict[int, int] = {id(c): r for r, (c, _) in enumerate(dense_results)}
        sparse_rank: dict[int, int] = {id(c): r for r, (c, _) in enumerate(sparse_results)}

        combined: dict[int, tuple[Chunk, float]] = {}
        for rank, (chunk, score) in enumerate(dense_results):
            combined[id(chunk)] = (chunk, self._rrf_score(rank, self.dense_weight))
        for rank, (chunk, score) in enumerate(sparse_results):
            if id(chunk) in combined:
                existing_chunk, existing_score = combined[id(chunk)]
                combined[id(chunk)] = (
                    existing_chunk,
                    existing_score + self._rrf_score(rank, self.sparse_weight),
                )
            else:
                combined[id(chunk)] = (
                    chunk,
                    self._rrf_score(rank, self.sparse_weight),
                )

        fused = sorted(combined.values(), key=lambda pair: pair[1], reverse=True)
        return fused[:top_n]

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        top_k: int = 10,
    ) -> list[tuple[Chunk, float]]:
        """Retrieve top candidates for ``query``.

        ``mode`` is one of ``"hybrid"`` (RRF fusion, default) or
        ``"dense_only"``. Returns up to ``top_k`` ``(chunk, score)`` pairs.
        """
        if mode not in ("hybrid", "dense_only"):
            raise ValueError(f"Unknown retrieval mode: {mode!r}")

        if not self.dense.ready:
            raise RuntimeError("Dense index not ready; run ingestion first")

        query_vector = self._embed_query(query)
        dense_results = self.dense.search(query_vector, top_k=top_k)

        if mode == "dense_only":
            return dense_results[:top_k]

        if not self.sparse.ready:
            # Fall back to dense-only when the sparse index is unavailable.
            return dense_results[:top_k]

        sparse_results = self.sparse.search(query, top_k=top_k)
        fused = self._fuse(dense_results, sparse_results, top_n=20)
        return fused[:top_k]
