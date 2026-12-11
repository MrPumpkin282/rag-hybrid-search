"""Local Ollama embeddings (no remote HF inference, no mock vectors).

Wraps ``langchain_ollama.OllamaEmbeddings`` backed by the locally-served
``dengcao/Qwen3-Embedding-0.6B:Q8_0`` model. The model id is resolved
dynamically against ``GET {base_url}/api/tags`` using a case-insensitive
substring match (``qwen3-embedding-0.6b``) so the org-qualified tag
``dengcao/Qwen3-Embedding-0.6B:Q8_0`` resolves cleanly without stripping
org prefixes.

Every vector is converted to ``np.float32`` and L2-normalized so
``faiss.IndexFlatIP`` computes exact cosine similarity and deduplication
(> 0.95) works accurately.
"""
from __future__ import annotations

import time

import numpy as np
import requests
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from src.config import (
    BATCH_SIZE,
    MAX_RETRIES,
    MODEL_SUBSTRING,
    OLLAMA_BASE_URL_DEFAULT,
    OLLAMA_EMBEDDING_MODEL_DEFAULT,
)


def _resolve_model_id(base_url: str, model: str) -> str:
    """Resolve the embedding model id against the Ollama API.

    Matches by case-insensitive substring (``qwen3-embedding-0.6b``) so that
    ``dengcao/Qwen3-Embedding-0.6B:Q8_0`` resolves cleanly. Falls back to
    the requested ``model`` string when the API is unreachable or no match
    is found.
    """
    tags_url = base_url.rstrip("/") + "/api/tags"
    try:
        response = requests.get(tags_url, timeout=10)
        response.raise_for_status()
        data = response.json()
    except Exception:  # noqa: BLE001
        return model

    wanted = MODEL_SUBSTRING.lower()
    available = [
        m.get("name", "") for m in data.get("models", []) if m.get("name")
    ]
    for name in available:
        if wanted in name.lower():
            return name
    # Fall back to substring match on the requested model itself.
    wanted_req = model.lower()
    for name in available:
        if wanted_req in name.lower():
            return name
    return model


class OllamaHFEmbeddings(Embeddings):
    """LangChain-compatible local Ollama embeddings client."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL_DEFAULT,
        model: str = OLLAMA_EMBEDDING_MODEL_DEFAULT,
        batch_size: int = BATCH_SIZE,
        max_retries: int = MAX_RETRIES,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        resolved = _resolve_model_id(self.base_url, model)
        self.model = resolved
        self.batch_size = max(1, min(32, batch_size))
        self.max_retries = max_retries
        self._ollama = OllamaEmbeddings(base_url=self.base_url, model=self.model)

    @staticmethod
    def _normalize(vecs: np.ndarray) -> np.ndarray:
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return arr / norms

    def _embed_with_retry(self, texts: list[str]) -> np.ndarray:
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries):
            try:
                raw = self._ollama.embed_documents(texts)
                return self._normalize(np.asarray(raw, dtype=np.float32))
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        assert last_exc is not None
        raise last_exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t.strip() or " " for t in texts[i : i + self.batch_size]]
            arr = self._embed_with_retry(batch)
            vectors.extend(arr.tolist())
        return vectors

    def embed_query(self, text: str) -> list[float]:
        arr = self._embed_with_retry([text.strip() or " "])
        return arr[0].tolist()
