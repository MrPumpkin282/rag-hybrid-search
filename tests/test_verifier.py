"""Unit tests for verifier.py — mocked, zero LLM calls."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from src.generation.verifier import CitationVerifier, VerificationReport, CitationResult
from src.ingestion.chunker import Chunk


def make_chunk(text: str, idx: int) -> Chunk:
    return Chunk(
        text=text,
        source_document="test.pdf",
        section_heading=f"Section {idx}",
        page_number=idx,
        chunk_index=idx,
        chunking_strategy="fixed",
        char_count=len(text),
    )


def test_extract_claims_empty_answer():
    verifier = CitationVerifier(api_key="test", model="test")
    claims, out_of_range = verifier._extract_claims("No citations here.", num_chunks=5)
    assert claims == []
    assert out_of_range == []


def test_extract_claims_single_citation():
    verifier = CitationVerifier(api_key="test", model="test")
    answer = "The answer is [1]."
    claims, out_of_range = verifier._extract_claims(answer, num_chunks=5)
    assert len(claims) == 1
    assert claims[0]["citation_number"] == 1
    assert claims[0]["chunk_index"] == 0
    assert out_of_range == []


def test_extract_claims_out_of_range():
    verifier = CitationVerifier(api_key="test", model="test")
    answer = "Answer [1] and [10]."
    claims, out_of_range = verifier._extract_claims(answer, num_chunks=5)
    assert len(claims) == 1
    assert claims[0]["citation_number"] == 1
    assert out_of_range == [10]


def test_extract_claims_deduplicates():
    verifier = CitationVerifier(api_key="test", model="test")
    answer = "First [1], second [1], third [2]."
    claims, out_of_range = verifier._extract_claims(answer, num_chunks=5)
    # Should deduplicate citation 1
    assert len(claims) == 2
    numbers = [c["citation_number"] for c in claims]
    assert numbers == [1, 2]


@patch("src.generation.verifier.Groq")
def test_verify_zero_claims_returns_coverage_zero(MockGroq):
    verifier = CitationVerifier(api_key="test", model="test", max_tokens=100)
    chunks = [make_chunk("Chunk text", 0)]
    report = verifier.verify("Answer with no citations.", chunks)

    assert isinstance(report, VerificationReport)
    assert report.citation_coverage == 0.0
    assert report.verified_count == 0
    assert report.unsupported_count == 0
    assert report.out_of_range == []
    # Should not call Groq when no claims
    MockGroq.return_value.chat.completions.create.assert_not_called()


@patch("src.generation.verifier.Groq")
def test_verify_with_claims_calls_groq_once(MockGroq):
    mock_client = MagicMock()
    mock_completion = MagicMock()
    mock_completion.choices[0].message.content = json.dumps([
        {"citation_number": 1, "supported": True, "reason": "Supported by text"}
    ])
    mock_client.chat.completions.create.return_value = mock_completion
    MockGroq.return_value = mock_client

    verifier = CitationVerifier(api_key="test", model="test", max_tokens=100)
    chunks = [make_chunk("Relevant chunk text about the topic.", 0)]
    answer = "The claim is [1]."
    report = verifier.verify(answer, chunks)

    # Single batched call
    assert mock_client.chat.completions.create.call_count == 1
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["max_tokens"] == 100
    assert call_kwargs["response_format"] == {"type": "json_object"}

    assert report.citation_coverage == 1.0
    assert report.verified_count == 1
    assert report.unsupported_count == 0
    assert len(report.citations) == 1
    assert report.citations[0].supported is True


@patch("src.generation.verifier.Groq")
def test_verify_out_of_range_flagged_unsupported(MockGroq):
    mock_client = MagicMock()
    mock_completion = MagicMock()
    mock_completion.choices[0].message.content = json.dumps([
        {"citation_number": 1, "supported": True, "reason": "OK"}
    ])
    mock_client.chat.completions.create.return_value = mock_completion
    MockGroq.return_value = mock_client

    verifier = CitationVerifier(api_key="test", model="test", max_tokens=100)
    chunks = [make_chunk("Chunk 1", 0), make_chunk("Chunk 2", 1)]
    answer = "Valid [1] and invalid [5]."
    report = verifier.verify(answer, chunks)

    # Out-of-range citation 5 should be in report
    assert 5 in report.out_of_range
    # Should have 2 results: one verified, one unsupported (out of range)
    assert len(report.citations) == 2
    supported = [c for c in report.citations if c.supported]
    unsupported = [c for c in report.citations if not c.supported]
    assert len(supported) == 1
    assert len(unsupported) == 1
    assert unsupported[0].citation_number == 5


@patch("src.generation.verifier.Groq")
def test_verify_judge_failure_marks_all_unsupported(MockGroq):
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = Exception("API error")
    MockGroq.return_value = mock_client

    verifier = CitationVerifier(api_key="test", model="test", max_retries=1, max_tokens=100)
    chunks = [make_chunk("Chunk 1", 0), make_chunk("Chunk 2", 1)]
    answer = "Claim [1] and [2]."
    report = verifier.verify(answer, chunks)

    # All claims should be unsupported due to judge failure
    assert report.citation_coverage == 0.0
    assert report.verified_count == 0
    assert report.unsupported_count == 2
    for c in report.citations:
        assert c.supported is False
        assert "judge call failed" in c.reason.lower()