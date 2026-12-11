"""FastAPI service for the Hybrid RAG Pipeline.

Endpoints:
  POST   /v1/ask          - Ask a question, get grounded answer with citations.
  GET    /v1/documents    - List indexed documents and available strategies.
  POST   /v1/ingest       - Upload a document or re-index stored documents.
  GET    /v1/eval/report  - Serve the chunking benchmark report.

All embedding, retrieval, reranking, generation, verification, and confidence
logic reuses the Phase 1-4 modules backed by the local Ollama embedder
(dengcao/Qwen3-Embedding-0.6B:Q8_0) and isolated strategy indexes under
``data/indexes/{fixed|structure|semantic}``.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pathlib import Path

# --- Project imports -------------------------------------------------------
from src.config import (
    EMBED_DIM,
    INDEXES_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    REPORT_PATH,
    STRATEGIES,
    VALID_RETRIEVAL_MODES,
    settings,
)
from src.ingestion.embeddings import OllamaHFEmbeddings
from src.ingestion.indexer import StrategyIndexer
from src.ingestion.loader import ingest_file, load_processed
from src.ingestion.chunker import Chunk, chunk_documents
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import Reranker
from src.generation.generator import Generator
from src.generation.verifier import CitationVerifier
from src.generation.confidence import ConfidenceScorer

# ---------------------------------------------------------------------------
VALID_STRATEGIES = STRATEGIES

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Hybrid RAG Pipeline",
    description="Dense + Sparse retrieval with NVIDIA reranking and Groq generation.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str = Field(..., description="The user's question.")
    strategy: str = Field(
        default="structure",
        description="Chunking strategy index to use (fixed, structure, semantic).",
    )
    retrieval_mode: str = Field(
        default="hybrid",
        description="Retrieval mode: 'hybrid' (RRF fusion) or 'dense_only'.",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve.")


class CitationMeta(BaseModel):
    citation_number: int
    source_file: str
    section_heading: Optional[str]
    page_number: Optional[int]
    chunk_text: str
    rerank_score: float
    supported: Optional[bool] = None


class AskResponse(BaseModel):
    answer: str
    model: str
    strategy: str
    retrieval_mode: str
    citations: list[CitationMeta]
    confidence: dict
    idk_fallback: dict
    used_fallback: bool


class DocumentInfo(BaseModel):
    source_file: str
    chunk_count: int
    page_count: Optional[int] = None
    section_headings: list[str]


class DocumentsResponse(BaseModel):
    documents: list[DocumentInfo]
    active_strategy: str
    available_strategies: list[str]
    strategy_indexes: dict[str, int]


class IngestResponse(BaseModel):
    status: str
    strategy: str
    source_file: str
    chunks_added: int
    chunks_skipped: int
    vector_count: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _valid_strategy(strategy: str) -> str:
    if strategy not in VALID_STRATEGIES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid strategy '{strategy}'. Use one of {VALID_STRATEGIES}.",
        )
    return strategy


def _valid_mode(mode: str) -> str:
    if mode not in VALID_RETRIEVAL_MODES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid retrieval_mode '{mode}'. Use one of {VALID_RETRIEVAL_MODES}.",
        )
    return mode


def _get_indexer(strategy: str) -> StrategyIndexer:
    """Load (or create) the indexer for a strategy."""
    index_path = INDEXES_DIR / strategy / "index.faiss"
    chunks_path = INDEXES_DIR / strategy / "chunks.jsonl"
    if not index_path.exists() or not chunks_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No index found for strategy '{strategy}'. "
                f"Run ingestion first or select an available strategy."
            ),
        )
    return StrategyIndexer(strategy=strategy, dim=EMBED_DIM)


def _run_pipeline(
    question: str,
    strategy: str,
    retrieval_mode: str,
    top_k: int,
) -> AskResponse:
    """Execute the full ask pipeline for a single question."""
    indexer = _get_indexer(strategy)

    # Retrieval
    retriever = HybridRetriever(strategy=strategy)
    candidates = retriever.retrieve(question, mode=retrieval_mode, top_k=top_k)

    # Reranking (NVIDIA)
    reranker = Reranker(
        api_key=settings.nvidia_api_key,
        model_id=settings.nvidia_rerank_model,
    )
    reranked = reranker.rerank(question, candidates, top_n=top_k)
    reranked_chunks = [rc.chunk for rc in reranked]

    # Generation (Groq)
    generator = Generator()
    gen_result = generator.generate(question, reranked)

    # Citation verification (Groq, single batched call)
    verifier = CitationVerifier()
    verification = verifier.verify(gen_result.answer, reranked_chunks)

    # Confidence scoring (Groq)
    scorer = ConfidenceScorer()
    conf_result = scorer.compute(
        question, gen_result.answer, reranked, verification
    )

    # Build citation metadata with verification flags
    verification_map = {
        v.citation_number: v for v in verification.citations
    }
    citations: list[CitationMeta] = []
    for i, rc in enumerate(reranked, start=1):
        chunk = rc.chunk
        v = verification_map.get(i)
        citations.append(
            CitationMeta(
                citation_number=i,
                source_file=chunk.source_document,
                section_heading=chunk.section_heading,
                page_number=chunk.page_number,
                chunk_text=chunk.text,
                rerank_score=round(rc.rerank_score, 4),
                supported=v.supported if v else None,
            )
        )

    return AskResponse(
        answer=gen_result.answer,
        model=gen_result.model,
        strategy=strategy,
        retrieval_mode=retrieval_mode,
        citations=citations,
        confidence={
            "retrieval_confidence": conf_result.score.retrieval_confidence,
            "citation_coverage": conf_result.score.citation_coverage,
            "answer_completeness": conf_result.score.answer_completeness,
            "composite": conf_result.score.composite,
        },
        idk_fallback={
            "triggered": conf_result.idk.triggered,
            "found_summary": conf_result.idk.found_summary,
            "missing_info": conf_result.idk.missing_info,
            "suggested_sections": conf_result.idk.suggested_sections,
        },
        used_fallback=conf_result.use_idk,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/", tags=["health"])
def health() -> dict:
    return {"status": "ok", "service": "hybrid-rag"}


@app.post("/v1/ask", response_model=AskResponse, tags=["query"])
def ask(req: AskRequest) -> AskResponse:
    """Ask a question and get a grounded answer with citations.

    Runs retrieval (hybrid RRF or dense-only), NVIDIA reranking, Groq
    generation, single-batch citation verification, and 3-part confidence
    scoring. Returns a structured "I don't know" fallback when confidence is
    below threshold.
    """
    strategy = _valid_strategy(req.strategy)
    mode = _valid_mode(req.retrieval_mode)
    return _run_pipeline(req.question, strategy, mode, req.top_k)


@app.get("/v1/documents", response_model=DocumentsResponse, tags=["documents"])
def documents() -> DocumentsResponse:
    """List indexed documents, chunk counts, and available strategy indexes."""
    strategy_indexes: dict[str, int] = {}
    for st in VALID_STRATEGIES:
        idx_path = INDEXES_DIR / st / "index.faiss"
        chunks_path = INDEXES_DIR / st / "chunks.jsonl"
        if idx_path.exists() and chunks_path.exists():
            indexer = StrategyIndexer(strategy=st, dim=EMBED_DIM)
            strategy_indexes[st] = indexer.vector_count
        else:
            strategy_indexes[st] = 0

    # Determine active strategy (first non-zero index, else structure).
    active = "structure"
    for st in VALID_STRATEGIES:
        if strategy_indexes.get(st, 0) > 0:
            active = st
            break

    # Document info from processed JSON files.
    docs: list[DocumentInfo] = []
    if PROCESSED_DIR.exists():
        seen_stems: set[str] = set()
        for p in sorted(PROCESSED_DIR.glob("*.json")):
            stem = p.stem
            if stem in seen_stems:
                continue
            seen_stems.add(stem)
            try:
                docs_list = load_processed(stem)
            except Exception:
                continue
            pages = sorted({d.page_number for d in docs_list if d.page_number is not None})
            headings = sorted({d.section_heading for d in docs_list if d.section_heading})
            docs.append(
                DocumentInfo(
                    source_file=f"{stem}.pdf",
                    chunk_count=len(docs_list),
                    page_count=len(pages) if pages else None,
                    section_headings=headings,
                )
            )

    return DocumentsResponse(
        documents=docs,
        active_strategy=active,
        available_strategies=list(VALID_STRATEGIES),
        strategy_indexes=strategy_indexes,
    )


@app.post("/v1/ingest", response_model=IngestResponse, tags=["documents"])
def ingest(
    file: Optional[UploadFile] = File(default=None),
    strategy: str = "structure",
    reindex: bool = False,
) -> IngestResponse:
    """Upload a document or re-index an already stored document.

    If ``file`` is provided, it is saved to ``data/raw/``, normalized, and
    indexed under the given strategy. If ``reindex`` is true and no file is
    given, re-indexes the matching stored document in ``data/raw/`` without
    re-uploading.
    """
    strategy = _valid_strategy(strategy)
    embeddings = OllamaHFEmbeddings(batch_size=32)

    if file is not None:
        # Save uploaded file to data/raw/
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        dest = RAW_DIR / file.filename
        with dest.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        documents, _raw, _proc = ingest_file(dest)
    elif reindex:
        # Re-index an already stored document by stem.
        stem = Path(file.filename or "").stem if file else ""
        if not stem:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="reindex requires the source filename in the 'file' field.",
            )
        raw_path = RAW_DIR / f"{stem}.pdf"
        if not raw_path.exists():
            # Try any extension match.
            matches = list(RAW_DIR.glob(f"{stem}.*"))
            if not matches:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"No raw file found for stem '{stem}'.",
                )
            raw_path = matches[0]
        documents, _raw, _proc = ingest_file(raw_path)
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide 'file' or set reindex=true with a source filename.",
        )

    # Chunk + embed + index.
    chunks = chunk_documents(documents, strategy=strategy)
    texts = [c.text for c in chunks]
    vectors = embeddings.embed_documents(texts)

    indexer = StrategyIndexer(strategy=strategy, dim=EMBED_DIM)
    added, skipped = indexer.add_chunks(chunks, vectors)
    indexer.save()

    return IngestResponse(
        status="ok",
        strategy=strategy,
        source_file=documents[0].source_file,
        chunks_added=added,
        chunks_skipped=skipped,
        vector_count=indexer.vector_count,
    )


@app.get("/v1/eval/report", tags=["evaluation"])
def eval_report() -> dict:
    """Serve the chunking benchmark report JSON."""
    if not REPORT_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark report not found. Run Phase 4 benchmark first.",
        )
    return JSONResponse(
        content=json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
