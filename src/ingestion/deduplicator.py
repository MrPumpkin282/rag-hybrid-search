"""Cosine-similarity deduplication (> 0.95) via FAISS ``IndexFlatIP``.

Embeddings are L2-normalized, so inner product equals cosine similarity.
Before inserting a new chunk the existing index is queried for its nearest
neighbor; near-duplicates are skipped.
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import faiss
import numpy as np

PathLike = Union[str, Path]


class CosineDeduplicator:
    def __init__(self, dim: int, threshold: float = 0.95) -> None:
        self.dim = int(dim)
        self.threshold = float(threshold)
        self.index = faiss.IndexFlatIP(self.dim)

    @property
    def ntotal(self) -> int:
        return self.index.ntotal

    def is_duplicate(self, vector: np.ndarray) -> bool:
        if self.index.ntotal == 0:
            return False
        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(v)
        scores, _ = self.index.search(v, 1)
        return bool(scores[0][0] > self.threshold)

    def add(self, vector: np.ndarray) -> None:
        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(v)
        self.index.add(v)

    def check_add(self, vector: np.ndarray) -> bool:
        """Return ``True`` if the vector was added, ``False`` if near-duplicate."""
        if self.is_duplicate(vector):
            return False
        self.add(vector)
        return True

    def save(self, path: PathLike) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        faiss.write_index(self.index, str(tmp))
        tmp.replace(path)

    @classmethod
    def load(cls, path: PathLike, dim: int) -> "CosineDeduplicator":
        instance = cls(dim=dim)
        instance.index = faiss.read_index(str(path))
        return instance
