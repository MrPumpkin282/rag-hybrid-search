"""Unit tests for hybrid.py — mocked, zero LLM calls."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np

from src.retrieval.hybrid import HybridRetriever, RRF_K
from src.ingestion.chunker import Chunk


def make_mock_chunk(text: str, idx: int) -> Chunk:
    return Chunk(
        text=text,
        source_document="test.pdf",
        section_heading=f"Section {idx}",
        page_number=idx,
        chunk_index=idx,
        chunking_strategy="fixed",
        char_count=len(text),
    )


def test_rrf_score_calculation():
    # weight=0.7, k=60, rank=0 -> 0.7 * (1/60) = 0.01166...
    score = HybridRetriever._rrf_score(rank=0, weight=0.7)
    assert abs(score - 0.7 / 60) < 1e-6

    # rank=10 -> 0.7 * (1/70)
    score = HybridRetriever._rrf_score(rank=10, weight=0.7)
    assert abs(score - 0.7 / 70) < 1e-6


def test_fuse_combines_dense_and_sparse():
    dense_chunks = [make_mock_chunk(f"dense {i}", i) for i in range(3)]
    sparse_chunks = [make_mock_chunk(f"sparse {i}", i + 10) for i in range(3)]

    dense_results = [(c, 1.0 - i * 0.1) for i, c in enumerate(dense_chunks)]
    sparse_results = [(c, 1.0 - i * 0.1) for i, c in enumerate(sparse_chunks)]

    retriever = HybridRetriever(strategy="fixed", dense_weight=0.7, sparse_weight=0.3)
    fused = retriever._fuse(dense_results, sparse_results, top_n=5)

    assert len(fused) <= 5
    # Scores should be positive
    assert all(score > 0 for _, score in fused)


def test_fuse_deduplicates_same_chunk():
    chunk = make_mock_chunk("same content", 0)
    dense_results = [(chunk, 0.9)]
    sparse_results = [(chunk, 0.8)]

    retriever = HybridRetriever(strategy="fixed", dense_weight=0.7, sparse_weight=0.3)
    fused = retriever._fuse(dense_results, sparse_results, top_n=5)

    # Should only have one entry for the deduplicated chunk
    assert len(fused) == 1
    # Score should be sum of both RRF contributions
    expected = retriever._rrf_score(0, 0.7) + retriever._rrf_score(0, 0.3)
    assert abs(fused[0][1] - expected) < 1e-6


@patch("src.retrieval.hybrid.OllamaHFEmbeddings")
@patch("src.retrieval.hybrid.DenseRetriever")
@patch("src.retrieval.hybrid.SparseRetriever")
def test_retrieve_dense_only_mode(MockSparse, MockDense, MockEmbed):
    mock_embed = MagicMock()
    mock_embed.embed_query.return_value = [0.1] * 1024
    MockEmbed.return_value = mock_embed

    mock_dense = MagicMock()
    mock_dense.ready = True
    mock_dense.search.return_value = [(make_mock_chunk("result 1", 0), 0.9)]
    MockDense.return_value = mock_dense

    mock_sparse = MagicMock()
    mock_sparse.ready = True
    MockSparse.return_value = mock_sparse

    retriever = HybridRetriever(strategy="fixed")
    results = retriever.retrieve("test query", mode="dense_only", top_k=5)

    mock_embed.embed_query.assert_called_once_with("test query")
    mock_dense.search.assert_called_once()
    mock_sparse.search.assert_not_called()
    assert len(results) == 1


@patch("src.retrieval.hybrid.OllamaHFEmbeddings")
@patch("src.retrieval.hybrid.DenseRetriever")
@patch("src.retrieval.hybrid.SparseRetriever")
def test_retrieve_hybrid_mode_fuses(MockSparse, MockDense, MockEmbed):
    mock_embed = MagicMock()
    mock_embed.embed_query.return_value = [0.1] * 1024
    MockEmbed.return_value = mock_embed

    mock_dense = MagicMock()
    mock_dense.ready = True
    mock_dense.search.return_value = [(make_mock_chunk("dense result", 0), 0.9)]
    MockDense.return_value = mock_dense

    mock_sparse = MagicMock()
    mock_sparse.ready = True
    mock_sparse.search.return_value = [(make_mock_chunk("sparse result", 1), 0.8)]
    MockSparse.return_value = mock_sparse

    retriever = HybridRetriever(strategy="fixed")
    results = retriever.retrieve("test query", mode="hybrid", top_k=5)

    mock_embed.embed_query.assert_called_once_with("test query")
    mock_dense.search.assert_called_once()
    mock_sparse.search.assert_called_once_with("test query", top_k=5)
    assert len(results) >= 1


@patch("src.retrieval.hybrid.OllamaHFEmbeddings")
@patch("src.retrieval.hybrid.DenseRetriever")
@patch("src.retrieval.hybrid.SparseRetriever")
def test_retrieve_fallback_to_dense_when_sparse_not_ready(MockSparse, MockDense, MockEmbed):
    mock_embed = MagicMock()
    mock_embed.embed_query.return_value = [0.1] * 1024
    MockEmbed.return_value = mock_embed

    mock_dense = MagicMock()
    mock_dense.ready = True
    mock_dense.search.return_value = [(make_mock_chunk("dense only", 0), 0.9)]
    MockDense.return_value = mock_dense

    mock_sparse = MagicMock()
    mock_sparse.ready = False
    MockSparse.return_value = mock_sparse

    retriever = HybridRetriever(strategy="fixed")
    results = retriever.retrieve("test query", mode="hybrid", top_k=5)

    mock_sparse.search.assert_not_called()
    assert len(results) == 1
    assert results[0][0].text == "dense only"


def test_retrieve_invalid_mode_raises():
    retriever = HybridRetriever(strategy="fixed")
    try:
        retriever.retrieve("query", mode="invalid")
        assert False, "Expected ValueError"
    except ValueError as e:
        assert "Unknown retrieval mode" in str(e)