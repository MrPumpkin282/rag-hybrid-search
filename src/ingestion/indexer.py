"""Atomic, synced FAISS + BM25 persistence under isolated strategy dirs.

Persists a canonical ordered ``chunks.jsonl`` (line index ``i`` == FAISS
vector ID ``i``), an L2-normalized ``faiss.IndexFlatIP`` and a code-aware
``BM25Okapi`` index, all under ``data/indexes/{strategy}/``. Writes use
temporary files + ``os.replace()`` so FAISS and BM25 never fall out of sync.
"""
from __future__ import annotations

import json
import os
import pickle
from dataclasses import asdict
from pathlib import Path
from collections.abc import Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.config import CODE_TOKEN
from .chunker import Chunk
from .deduplicator import CosineDeduplicator


def tokenize(text: str) -> list[str]:
    """Code-aware tokenizer: identifiers, keywords and error codes."""
    return CODE_TOKEN.findall(text.lower())


class StrategyIndexer:
    def __init__(
        self,
        strategy: str,
        dim: int,
        base_dir: str | Path = "data/indexes",
        dedup_threshold: float = 0.95,
    ) -> None:
        self.strategy = strategy
        self.dim = int(dim)
        self.base_dir = Path(base_dir)
        self.index_dir = self.base_dir / strategy
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.dedup = CosineDeduplicator(dim=self.dim, threshold=dedup_threshold)
        self.chunks: list[Chunk] = []
        self._load_existing()

    # ------------------------------------------------------------------ paths
    def _index_path(self) -> Path:
        return self.index_dir / "index.faiss"

    def _chunks_path(self) -> Path:
        return self.index_dir / "chunks.jsonl"

    def _bm25_path(self) -> Path:
        return self.index_dir / "bm25_index.pkl"

    # ------------------------------------------------------------------ load
    def _load_existing(self) -> None:
        index_path = self._index_path()
        chunks_path = self._chunks_path()
        if index_path.exists():
            self.dedup = CosineDeduplicator.load(index_path, self.dim)
        if chunks_path.exists():
            with chunks_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    self.chunks.append(Chunk(**json.loads(line)))

    # ------------------------------------------------------------------ add
    def add_chunks(
        self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
    ) -> tuple[int, int]:
        """Add chunks with cosine deduplication.

        Returns ``(added, skipped)`` counts.
        """
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        added = 0
        skipped = 0
        for chunk, vector in zip(chunks, vectors):
            vec = np.asarray(vector, dtype=np.float32).reshape(-1)
            if vec.shape[0] != self.dim:
                raise ValueError(
                    f"vector dim {vec.shape[0]} != index dim {self.dim}"
                )
            if not self.dedup.check_add(vec):
                skipped += 1
                continue
            chunk.chunk_index = len(self.chunks)
            self.chunks.append(chunk)
            added += 1
        return added, skipped

    # ------------------------------------------------------------------ persist
    def _atomic_write_bytes(self, path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as fh:
            fh.write(data)
        os.replace(tmp, path)

    def _rebuild_bm25(self) -> BM25Okapi:
        corpus = [tokenize(c.text) for c in self.chunks]
        return BM25Okapi(corpus)

    def save(self) -> None:
        """Atomically persist FAISS index, chunks.jsonl and BM25 index."""
        # 1. Canonical ordered chunk store (line index i == FAISS vector ID i).
        lines = []
        for position, chunk in enumerate(self.chunks):
            chunk.chunk_index = position
            lines.append(json.dumps(asdict(chunk), ensure_ascii=False))
        chunks_text = "\n".join(lines) + ("\n" if lines else "")
        self._atomic_write_bytes(self._chunks_path(), chunks_text.encode("utf-8"))

        # 2. FAISS IndexFlatIP with L2-normalized vectors.
        index_path = self._index_path()
        tmp_index = index_path.with_name(index_path.name + ".tmp")
        faiss.write_index(self.dedup.index, str(tmp_index))
        os.replace(tmp_index, index_path)

        # 3. Code-aware BM25 over the same ordered chunk list.
        bm25 = self._rebuild_bm25()
        tmp_bm25 = self._bm25_path().with_name(self._bm25_path().name + ".tmp")
        with tmp_bm25.open("wb") as fh:
            pickle.dump(bm25, fh)
        os.replace(tmp_bm25, self._bm25_path())

    def load(self) -> None:
        """Reload FAISS index, chunks.jsonl and BM25 index from disk."""
        self._load_existing()

    @property
    def vector_count(self) -> int:
        return self.dedup.ntotal

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


__all__ = [
    "StrategyIndexer",
    "tokenize",
]
