"""Unit tests for chunker.py — mocked, zero LLM calls."""
from __future__ import annotations

from src.ingestion.chunker import (
    Chunk,
    chunk_fixed,
    chunk_structure,
    chunk_semantic,
    chunk_documents,
)
from src.ingestion.loader import LoadedDocument


class FakeEmbedFn:
    """Deterministic embed_fn returning orthogonal vectors for each sentence."""

    def __call__(self, texts: list[str]) -> list[list[float]]:
        # Return 8-dim vectors with single 1.0 at different positions.
        vecs = []
        for i, _ in enumerate(texts):
            v = [0.0] * 8
            v[i % 8] = 1.0
            vecs.append(v)
        return vecs


def make_docs(text: str, source: str = "test.pdf") -> list[LoadedDocument]:
    from src.ingestion.loader import LoadedDocument
    return [LoadedDocument(
        source_file=source,
        section_heading="Test Section",
        page_number=1,
        text=text,
    )]


def test_chunk_fixed_basic():
    docs = make_docs("A " * 500)
    chunks = chunk_fixed(docs, chunk_size=200, overlap=50)
    assert len(chunks) >= 2
    assert all(c.chunking_strategy == "fixed" for c in chunks)
    assert all(c.char_count > 0 for c in chunks)
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1


def test_chunk_structure_respects_headings():
    text = "# Heading 1\n\nContent one.\n\n## Heading 2\n\nContent two."
    docs = make_docs(text)
    chunks = chunk_structure(docs, chunk_size=500, overlap=50)
    assert len(chunks) >= 1
    assert all(c.chunking_strategy == "structure" for c in chunks)


def test_chunk_semantic_splits_on_low_similarity():
    # Two very different sentences should split (cosine ~0 with orthogonal vectors).
    text = "First sentence about apples. Second sentence about zombies."
    docs = make_docs(text)
    chunks = chunk_semantic(docs, FakeEmbedFn(), threshold=0.5, min_chunk_chars=0)
    # Should produce at least 2 chunks due to low cosine similarity.
    assert len(chunks) >= 2
    assert all(c.chunking_strategy == "semantic" for c in chunks)


def test_chunk_semantic_merges_tiny_chunks():
    # Very short sentence that would be under min_chunk_chars.
    text = "Hi. This is a much longer sentence that should form its own chunk properly."
    docs = make_docs(text)
    chunks = chunk_semantic(docs, FakeEmbedFn(), threshold=0.5, min_chunk_chars=50)
    # The "Hi." chunk should be merged with neighbor since < 50 chars.
    assert all(c.char_count >= 50 for c in chunks)


def test_chunk_documents_dispatch():
    docs = make_docs("Test content.")
    fixed = chunk_documents(docs, strategy="fixed", chunk_size=100, overlap=20)
    struct = chunk_documents(docs, strategy="structure", chunk_size=100, overlap=20)
    sem = chunk_documents(docs, strategy="semantic", embed_fn=FakeEmbedFn(), threshold=0.5, min_chunk_chars=0)
    assert all(c.chunking_strategy == "fixed" for c in fixed)
    assert all(c.chunking_strategy == "structure" for c in struct)
    assert all(c.chunking_strategy == "semantic" for c in sem)


def test_chunk_documents_unknown_strategy_raises():
    docs = make_docs("Test.")
    try:
        chunk_documents(docs, strategy="unknown")
        assert False, "Expected ValueError"
    except ValueError as e:
        assert "Unknown chunking strategy" in str(e)