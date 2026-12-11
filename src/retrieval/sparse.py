"""Sparse retrieval over a code-aware ``BM25Okapi`` index.

Both corpus and queries are tokenized with
``re.findall(r"[a-zA-Z0-9_]+", text.lower())`` so Python identifiers such as
``pyperclip.copy`` or ``os.makedirs`` match cleanly.
"""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi

from src.config import CODE_TOKEN
from src.ingestion.chunker import Chunk


def tokenize(text: str) -> list[str]:
    return CODE_TOKEN.findall(text.lower())


class SparseRetriever:
    def __init__(
        self,
        strategy: str,
        base_dir: str | Path = "data/indexes",
    ) -> None:
        self.strategy = strategy
        self.base_dir = Path(base_dir)
        self.index_dir = self.base_dir / strategy
        self.bm25_path = self.index_dir / "bm25_index.pkl"
        self.chunks_path = self.index_dir / "chunks.jsonl"
        self.bm25: Optional[BM25Okapi] = None
        self.chunks: list[Chunk] = []
        self._load()

    def _load(self) -> None:
        if not self.bm25_path.exists():
            raise FileNotFoundError(f"BM25 index not found: {self.bm25_path}")
        if not self.chunks_path.exists():
            raise FileNotFoundError(f"chunks.jsonl not found: {self.chunks_path}")
        with self.bm25_path.open("rb") as fh:
            self.bm25 = pickle.load(fh)

        self.chunks = []
        with self.chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                self.chunks.append(Chunk(**json.loads(line)))

    @property
    def ready(self) -> bool:
        return self.bm25 is not None and len(self.chunks) > 0

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[tuple[Chunk, float]]:
        """Return ``top_k`` ``(chunk, bm25_score)`` pairs, best first."""
        if self.bm25 is None:
            raise RuntimeError("SparseRetriever index not loaded")
        if not self.chunks:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        ranked = sorted(
            enumerate(scores), key=lambda pair: pair[1], reverse=True
        )
        results: list[tuple[Chunk, float]] = []
        for idx, score in ranked[:top_k]:
            idx = int(idx)
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append((self.chunks[idx], float(score)))
        return results
