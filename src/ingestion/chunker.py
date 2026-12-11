"""Switchable chunking strategies: ``fixed``, ``structure`` (default), ``semantic``.

Every chunk is tagged with ``chunking_strategy``, ``chunk_index``,
``section_heading``, ``page_number``, ``source_document`` and ``char_count``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from collections.abc import Callable

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Minimum character length for a semantic chunk before merging with neighbor.
MIN_SEMANTIC_CHUNK_CHARS = 200


@dataclass
class Chunk:
    """A single text chunk with provenance and strategy metadata."""

    text: str
    source_document: str
    section_heading: str | None
    page_number: int | None
    chunk_index: int
    chunking_strategy: str
    char_count: int


def _make_chunk(
    text: str,
    source: str,
    heading: str | None,
    page: int | None,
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
    min_chunk_chars: int = MIN_SEMANTIC_CHUNK_CHARS,
    strategy: str = "semantic",
) -> list[Chunk]:
    """Split on topic boundaries using cosine drops between sentence embeddings.

    Adjacent chunks smaller than ``min_chunk_chars`` are merged with their
    neighbor to avoid over-splitting single sentences.
    """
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

    # Merge tiny chunks with their right neighbor (or left if last).
    if min_chunk_chars > 0:
        merged: list[Chunk] = []
        i = 0
        while i < len(chunks):
            c = chunks[i]
            if c.char_count < min_chunk_chars and i + 1 < len(chunks):
                # Merge with next chunk.
                nxt = chunks[i + 1]
                merged_text = (c.text + " " + nxt.text).strip()
                merged.append(
                    Chunk(
                        text=merged_text,
                        source_document=c.source_document,
                        section_heading=c.section_heading or nxt.section_heading,
                        page_number=c.page_number or nxt.page_number,
                        chunk_index=len(merged),
                        chunking_strategy=c.chunking_strategy,
                        char_count=len(merged_text),
                    )
                )
                i += 2
            elif c.char_count < min_chunk_chars and merged:
                # Merge with previous chunk (last one).
                prev = merged.pop()
                merged_text = (prev.text + " " + c.text).strip()
                merged.append(
                    Chunk(
                        text=merged_text,
                        source_document=prev.source_document,
                        section_heading=prev.section_heading or c.section_heading,
                        page_number=prev.page_number or c.page_number,
                        chunk_index=len(merged),
                        chunking_strategy=prev.chunking_strategy,
                        char_count=len(merged_text),
                    )
                )
                i += 1
            else:
                # Re-assign chunk_index to be sequential.
                c.chunk_index = len(merged)
                merged.append(c)
                i += 1
        return merged

    return chunks


def chunk_documents(
    documents,
    strategy: str = "structure",
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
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
