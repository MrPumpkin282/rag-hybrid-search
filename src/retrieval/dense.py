"""Dense retrieval over a persisted FAISS ``IndexFlatIP`` index.

Embeddings are L2-normalized at index time, so inner product equals cosine
similarity. The query vector is L2-normalized and the top-$k$ nearest
neighbors are fetched by inner product.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import faiss
import json
import numpy as np

from src.ingestion.chunker import Chunk


class DenseRetriever:
    def __init__(
        self,
        strategy: str,
        base_dir: str | Path = "data/indexes",
    ) -> None:
        self.strategy = strategy
        self.base_dir = Path(base_dir)
        self.index_dir = self.base_dir / strategy
        self.index_path = self.index_dir / "index.faiss"
        self.chunks_path = self.index_dir / "chunks.jsonl"
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: list[Chunk] = []
        self._load()

    def _load(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")
        if not self.chunks_path.exists():
            raise FileNotFoundError(f"chunks.jsonl not found: {self.chunks_path}")
        self.index = faiss.read_index(str(self.index_path))

        self.chunks = []
        with self.chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                self.chunks.append(Chunk(**json.loads(line)))

    @property
    def ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    def search(
        self,
        query_vector: list[float] | np.ndarray,
        top_k: int = 10,
    ) -> list[tuple[Chunk, float]]:
        """Return ``top_k`` ``(chunk, cosine_similarity)`` pairs, best first."""
        if self.index is None:
            raise RuntimeError("DenseRetriever index not loaded")
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(q)
        k = min(top_k, self.index.ntotal)
        if k == 0:
            return []
        scores, ids = self.index.search(q, k)
        results: list[tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append((self.chunks[int(idx)], float(score)))
        return results
