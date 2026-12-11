"""Switchable chunking strategies: ``fixed``, ``structure`` (default), ``semantic``.

Every chunk is tagged with ``chunking_strategy``, ``chunk_index``,
``section_heading``, ``page_number``, ``source_document`` and ``char_count``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    """A single text chunk with provenance and strategy metadata."""

    text: str
    source_document: str
    section_heading: Optional[str]
    page_number: Optional[int]
    chunk_index: int
    chunking_strategy: str
    char_count: int


def _make_chunk(
    text: str,
    source: str,
    heading: Optional[str],
    page: Optional[int],
    index: int,
    strategy: str,
) -> Chunk:
    return Chunk(
        text=text,
        source_document=source,
        section_heading=heading,
        page_number=page,
        chunk_index=index,
        chunking_strategy=strategy,
        char_count=len(text),
    )


def chunk_fixed(
    documents, *, chunk_size: int = 1000, overlap: int = 200, strategy: str = "fixed"
) -> list[Chunk]:
    """Fixed-size character chunking with overlap (baseline)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap
    )
    chunks: list[Chunk] = []
    index = 0
    for doc in documents:
        for piece in splitter.split_text(doc.text):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                _make_chunk(
                    piece, doc.source_file, doc.section_heading,
                    doc.page_number, index, strategy,
                )
            )
            index += 1
    return chunks


def chunk_structure(
    documents, *, chunk_size: int = 1200, overlap: int = 200, strategy: str = "structure"
) -> list[Chunk]:
    """Structure-aware recursive splitting respecting headings/pages."""
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n# ", "\n## ", "\n\n", "\n", ". ", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    chunks: list[Chunk] = []
    index = 0
    for doc in documents:
        for piece in splitter.split_text(doc.text):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                _make_chunk(
                    piece, doc.source_file, doc.section_heading,
                    doc.page_number, index, strategy,
                )
            )
            index += 1
    return chunks


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def chunk_semantic(
    documents,
    embed_fn: Callable[[list[str]], list[list[float]]],
    *,
    threshold: float = 0.70,
    strategy: str = "semantic",
) -> list[Chunk]:
    """Split on topic boundaries using cosine drops between sentence embeddings."""
    if embed_fn is None:
        raise ValueError("embed_fn is required for semantic chunking")
    chunks: list[Chunk] = []
    index = 0
    for doc in documents:
        sentences = [s.strip() for s in SENTENCE_SPLIT.split(doc.text) if s.strip()]
        if not sentences:
            continue
        vectors = embed_fn(sentences)
        current: list[str] = [sentences[0]]
        for i in range(1, len(sentences)):
            sim = _cosine(vectors[i - 1], vectors[i])
            if sim < threshold:
                text = " ".join(current).strip()
                if text:
                    chunks.append(
                        _make_chunk(
                            text, doc.source_file, doc.section_heading,
                            doc.page_number, index, strategy,
                        )
                    )
                    index += 1
                current = [sentences[i]]
            else:
                current.append(sentences[i])
        text = " ".join(current).strip()
        if text:
            chunks.append(
                _make_chunk(
                    text, doc.source_file, doc.section_heading,
                    doc.page_number, index, strategy,
                )
            )
            index += 1
    return chunks


def chunk_documents(
    documents,
    strategy: str = "structure",
    embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
    **kwargs,
) -> list[Chunk]:
    """Dispatch to the requested chunking strategy."""
    if strategy == "fixed":
        return chunk_fixed(documents, strategy="fixed", **kwargs)
    if strategy == "structure":
        return chunk_structure(documents, strategy="structure", **kwargs)
    if strategy == "semantic":
        return chunk_semantic(documents, embed_fn, strategy="semantic", **kwargs)
    raise ValueError(
        f"Unknown chunking strategy: {strategy!r} (use 'fixed', 'structure' or 'semantic')"
    )


__all__ = [
    "Chunk",
    "chunk_fixed",
    "chunk_structure",
    "chunk_semantic",
    "chunk_documents",
]
