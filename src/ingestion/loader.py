"""Multi-format document loader (``.pdf``, ``.md``, ``.txt``, ``.html``).

Each document is normalized into clean plaintext blocks while preserving the
metadata fields ``source_file``, ``section_heading`` and ``page_number``.
Raw files are copied to ``data/raw/`` and normalized plaintext + metadata is
persisted to ``data/processed/`` as JSON so the document can be re-indexed
with a different chunking strategy without re-uploading.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup
from pypdf import PdfReader

from src.config import PROCESSED_DIR, RAW_DIR

# Heuristic used to recognize section/heading lines.
HEADING_RE = re.compile(
    r"^(?:Chapter\s+\d+[:\.]?\s*.*|#{1,6}\s+.+|[A-Z][A-Za-z0-9 ,:''\u2018\u2019\u2013\u2014\-()]{3,60})$"
)


@dataclass
class LoadedDocument:
    """A single normalized text block with its provenance metadata."""

    source_file: str
    section_heading: Optional[str]
    page_number: Optional[int]
    text: str


def _split_heading(block: str) -> tuple[Optional[str], str]:
    """Pull a heading off the first line of a block, if it looks like one."""
    lines = block.split("\n")
    first = lines[0].strip()
    heading: Optional[str] = None
    md = re.match(r"^(#{1,6})\s+(.+)$", first)
    if md:
        heading = md.group(2).strip()
    elif HEADING_RE.match(first):
        heading = first
    if heading:
        body = "\n".join(lines[1:]).strip()
    else:
        body = block.strip()
    return heading, body


def _blocks(text: str) -> list[str]:
    return [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]


def load_pdf(path: Path) -> list[LoadedDocument]:
    reader = PdfReader(str(path))
    documents: list[LoadedDocument] = []
    source = path.name
    current_heading: Optional[str] = None
    for page_no, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if not text.strip():
            continue
        for block in _blocks(text):
            heading, body = _split_heading(block)
            if heading:
                current_heading = heading
            if not body:
                continue
            documents.append(
                LoadedDocument(
                    source_file=source,
                    section_heading=current_heading,
                    page_number=page_no,
                    text=body,
                )
            )
    return documents


def load_md(path: Path) -> list[LoadedDocument]:
    text = path.read_text(encoding="utf-8")
    source = path.name
    documents: list[LoadedDocument] = []
    current_heading: Optional[str] = None
    for block in _blocks(text):
        heading, body = _split_heading(block)
        if heading:
            current_heading = heading
        if not body:
            continue
        documents.append(
            LoadedDocument(
                source_file=source,
                section_heading=current_heading,
                page_number=None,
                text=body,
            )
        )
    return documents


def load_txt(path: Path) -> list[LoadedDocument]:
    text = path.read_text(encoding="utf-8")
    source = path.name
    documents: list[LoadedDocument] = []
    for block in _blocks(text):
        documents.append(
            LoadedDocument(
                source_file=source,
                section_heading=None,
                page_number=None,
                text=block,
            )
        )
    if not documents and text.strip():
        documents.append(
            LoadedDocument(
                source_file=source,
                section_heading=None,
                page_number=None,
                text=text.strip(),
            )
        )
    return documents


def load_html(path: Path) -> list[LoadedDocument]:
    text = path.read_text(encoding="utf-8")
    source = path.name
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    heading: Optional[str] = None
    for level in ("h1", "h2", "h3", "h4", "h5", "h6"):
        node = soup.find(level)
        if node and node.get_text(strip=True):
            heading = node.get_text(strip=True)
            break
    plain = soup.get_text("\n")
    plain = re.sub(r"[ \t]+", " ", plain)
    plain = re.sub(r"\n\s*\n+", "\n\n", plain).strip()
    if not plain:
        return []
    return [
        LoadedDocument(
            source_file=source,
            section_heading=heading,
            page_number=None,
            text=plain,
        )
    ]


def load_document(path: str | Path) -> list[LoadedDocument]:
    """Dispatch to the correct loader based on file suffix."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".md":
        return load_md(path)
    if suffix == ".txt":
        return load_txt(path)
    if suffix in (".html", ".htm"):
        return load_html(path)
    raise ValueError(f"Unsupported file format: {suffix}")


def save_raw(source_path: str | Path) -> Path:
    """Copy the original file into ``data/raw/`` and return its new location."""
    source_path = Path(source_path)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / source_path.name
    if not dest.exists():
        shutil.copy2(source_path, dest)
    return dest


def save_processed(stem: str, documents: list[LoadedDocument]) -> Path:
    """Persist normalized plaintext + metadata JSON to ``data/processed/``."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dest = PROCESSED_DIR / f"{stem}.json"
    payload = [asdict(d) for d in documents]
    tmp = dest.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    tmp.replace(dest)
    return dest


def load_processed(stem: str) -> list[LoadedDocument]:
    """Load previously persisted normalized documents for re-indexing."""
    path = PROCESSED_DIR / f"{stem}.json"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return [LoadedDocument(**item) for item in payload]


def ingest_file(path: str | Path) -> tuple[list[LoadedDocument], Path, Path]:
    """Load a document and persist both its raw copy and normalized JSON."""
    path = Path(path)
    documents = load_document(path)
    if not documents:
        raise ValueError(f"No extractable text found in {path}")
    raw_dest = save_raw(path)
    stem = path.stem
    processed_dest = save_processed(stem, documents)
    return documents, raw_dest, processed_dest
