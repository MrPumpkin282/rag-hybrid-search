"""Unit tests for FastAPI routes — mocked, zero LLM calls."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "hybrid-rag"}


@patch("src.api.main.HybridRetriever")
@patch("src.api.main.Reranker")
@patch("src.api.main.Generator")
@patch("src.api.main.CitationVerifier")
@patch("src.api.main.ConfidenceScorer")
@patch("src.api.main._get_indexer")
def test_ask_endpoint_returns_response(
    mock_get_indexer,
    mock_confidence,
    mock_verifier,
    mock_generator,
    mock_reranker,
    mock_retriever,
):
    # Mock indexer
    mock_indexer = MagicMock()
    mock_indexer.vector_count = 100
    mock_get_indexer.return_value = mock_indexer

    # Mock retriever
    mock_retriever_instance = MagicMock()
    mock_chunk = MagicMock()
    mock_chunk.source_document = "test.pdf"
    mock_chunk.section_heading = "Test Section"
    mock_chunk.page_number = 1
    mock_chunk.text = "Relevant chunk text."
    mock_retriever_instance.retrieve.return_value = [(mock_chunk, 0.9)]
    mock_retriever.return_value = mock_retriever_instance

    # Mock reranker
    mock_reranker_instance = MagicMock()
    mock_reranked = MagicMock()
    mock_reranked.chunk = mock_chunk
    mock_reranked.rerank_score = 0.95
    mock_reranked.used_fallback = False
    mock_reranker_instance.rerank.return_value = [mock_reranked]
    mock_reranker.return_value = mock_reranker_instance

    # Mock generator
    mock_generator_instance = MagicMock()
    mock_gen_result = MagicMock()
    mock_gen_result.answer = "Answer [1]."
    mock_gen_result.model = "test-model"
    mock_gen_result.citations = [1]
    mock_generator_instance.generate.return_value = mock_gen_result
    mock_generator.return_value = mock_generator_instance

    # Mock verifier
    mock_verifier_instance = MagicMock()
    mock_verification = MagicMock()
    mock_verification.citation_coverage = 1.0
    mock_verification.citations = [MagicMock(citation_number=1, supported=True)]
    mock_verifier_instance.verify.return_value = mock_verification
    mock_verifier.return_value = mock_verifier_instance

    # Mock confidence scorer
    mock_confidence_instance = MagicMock()
    mock_conf_result = MagicMock()
    mock_conf_result.score.retrieval_confidence = 0.9
    mock_conf_result.score.citation_coverage = 1.0
    mock_conf_result.score.answer_completeness = 0.9
    mock_conf_result.score.composite = 0.9
    mock_conf_result.idk.triggered = False
    mock_conf_result.idk.found_summary = ""
    mock_conf_result.idk.missing_info = ""
    mock_conf_result.idk.suggested_sections = []
    mock_conf_result.use_idk = False
    mock_confidence_instance.compute.return_value = mock_conf_result
    mock_confidence.return_value = mock_confidence_instance

    response = client.post("/v1/ask", json={
        "question": "Test question?",
        "strategy": "fixed",
        "retrieval_mode": "hybrid",
        "top_k": 5,
    })

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Answer [1]."
    assert data["strategy"] == "fixed"
    assert data["retrieval_mode"] == "hybrid"
    assert len(data["citations"]) == 1
    assert data["citations"][0]["citation_number"] == 1
    assert "confidence" in data
    assert "idk_fallback" in data


def test_ask_endpoint_invalid_strategy():
    response = client.post("/v1/ask", json={
        "question": "Test?",
        "strategy": "invalid_strategy",
        "retrieval_mode": "hybrid",
        "top_k": 5,
    })
    assert response.status_code == 400
    assert "Invalid strategy" in response.json()["detail"]


def test_ask_endpoint_invalid_mode():
    response = client.post("/v1/ask", json={
        "question": "Test?",
        "strategy": "fixed",
        "retrieval_mode": "invalid_mode",
        "top_k": 5,
    })
    assert response.status_code == 400
    assert "Invalid retrieval_mode" in response.json()["detail"]


@patch("src.api.main.StrategyIndexer")
def test_documents_endpoint(mock_indexer_class):
    mock_indexer = MagicMock()
    mock_indexer.vector_count = 50
    mock_indexer_class.return_value = mock_indexer

    with patch("src.api.main.PROCESSED_DIR") as mock_processed:
        mock_processed.exists.return_value = False

        response = client.get("/v1/documents")

    assert response.status_code == 200
    data = response.json()
    assert "documents" in data
    assert "active_strategy" in data
    assert "available_strategies" in data
    assert "strategy_indexes" in data
    assert data["strategy_indexes"]["fixed"] == 50


@patch("src.api.main.REPORT_PATH")
def test_eval_report_endpoint_not_found(mock_report_path):
    mock_report_path.exists.return_value = False
    response = client.get("/v1/eval/report")
    assert response.status_code == 404
    assert "Benchmark report not found" in response.json()["detail"]


@patch("src.api.main.REPORT_PATH")
def test_eval_report_endpoint_found(mock_report_path):
    mock_report_path.exists.return_value = True
    mock_report_path.read_text.return_value = '{"winning_strategy": "semantic", "winning_composite": 0.6876}'
    response = client.get("/v1/eval/report")
    assert response.status_code == 200
    data = response.json()
    assert data["winning_strategy"] == "semantic"