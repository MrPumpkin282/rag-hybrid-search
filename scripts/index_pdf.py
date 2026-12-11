"""CLI to ingest and index a document with a switchable chunking strategy.

Default: ingest the existing ``test.pdf`` using the ``structure`` strategy.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure the project root is importable when run as ``python scripts/index_pdf.py``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.chunker import chunk_documents
from src.ingestion.embeddings import OllamaHFEmbeddings
from src.config import OLLAMA_BASE_URL_DEFAULT, OLLAMA_EMBEDDING_MODEL_DEFAULT, BATCH_SIZE
from src.ingestion.indexer import StrategyIndexer
from src.ingestion.loader import ingest_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest and index a document with hybrid (FAISS + BM25) indexing."
    )
    parser.add_argument(
        "--file",
        default="test.pdf",
        help="Path to the document to ingest (default: test.pdf).",
    )
    parser.add_argument(
        "--strategy",
        default="structure",
        choices=["fixed", "structure", "semantic"],
        help="Chunking strategy (default: structure).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1200,
        help="Target chunk size for fixed/structure strategies.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=200,
        help="Chunk overlap for fixed/structure strategies.",
    )
    args = parser.parse_args()

    source_path = Path(args.file)
    if not source_path.exists():
        raise SystemExit(f"Source file not found: {source_path}")

    # 1. Multi-format load -> normalized plaintext + metadata persisted.
    documents, raw_dest, processed_dest = ingest_file(source_path)
    print(f"Loaded {len(documents)} blocks from {source_path}")
    print(f"Raw copy:    {raw_dest}")
    print(f"Processed:   {processed_dest}")

    # 2. Chunk with the selected strategy (default: structure).
    chunks = chunk_documents(
        documents,
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    print(f"Produced {len(chunks)} chunks (strategy={args.strategy})")

    # 3. Batched Ollama embeddings (provider=local ollama, batch=32).
    embeddings = OllamaHFEmbeddings(
        base_url=OLLAMA_BASE_URL_DEFAULT,
        model=OLLAMA_EMBEDDING_MODEL_DEFAULT,
        batch_size=BATCH_SIZE,
    )
    texts = [c.text for c in chunks]
    vectors = embeddings.embed_documents(texts)
    dim = len(vectors[0])
    print(f"Embedded {len(vectors)} vectors (dim={dim})")

    # 4. Atomic synced FAISS IndexFlatIP + chunks.jsonl + BM25Okapi.
    indexer = StrategyIndexer(strategy=args.strategy, dim=dim)
    added, skipped = indexer.add_chunks(chunks, vectors)
    indexer.save()

    # 5. Verify index.faiss vector count == chunks.jsonl line count.
    chunks_path = indexer._chunks_path()
    line_count = sum(1 for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip())
    vector_count = indexer.vector_count

    print(f"Index dir:   {indexer.index_dir}")
    print(f"Added:       {added}")
    print(f"Skipped (dedup >0.95): {skipped}")
    print(f"FAISS vectors: {vector_count}")
    print(f"chunks.jsonl lines: {line_count}")
    assert vector_count == line_count, (
        f"MISMATCH: FAISS vectors={vector_count} != chunks.jsonl lines={line_count}"
    )
    print("VERIFIED: index.faiss vector count == chunks.jsonl line count")


if __name__ == "__main__":
    main()
