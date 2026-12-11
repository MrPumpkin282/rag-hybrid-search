"""Grounded Groq generation with inline ``[n]`` citations.

Uses ``GROQ_API_KEY`` and ``GROQ_CHAT_MODEL`` from ``.env``. The system
prompt instructs the model to answer strictly from the provided numbered
context blocks (``[1]``..``[5]``), attach inline bracketed citations to every
factual claim, and explicitly state when the context is insufficient.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Optional

from groq import Groq

from src.config import settings


@dataclass
class GeneratedAnswer:
    answer: str
    model: str
    citations: list[int]  # 1-based citation numbers referenced in the answer


class Generator:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 4,
    ) -> None:
        self.api_key = (api_key or settings.groq_api_key).strip()
        self.model = model or settings.groq_chat_model
        self.max_retries = max_retries
        self.client = Groq(api_key=self.api_key)

    def _call_with_retry(self, messages: list[dict], temperature: float = 0.2) -> str:
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                )
                return completion.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                msg = str(exc).lower()
                if "429" in msg or "rate limit" in msg:
                    delay = min(2 ** attempt, 60)
                    time.sleep(delay)
                    continue
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        assert last_exc is not None
        raise last_exc

    def _build_context(self, chunks_with_scores) -> str:
        """Format retrieved chunks as numbered context blocks."""
        blocks = []
        for i, item in enumerate(chunks_with_scores, start=1):
            # item may be a RerankedChunk (has .chunk) or a plain (chunk, score) tuple.
            chunk = item.chunk if hasattr(item, "chunk") else item[0]
            heading = chunk.section_heading or "Unknown section"
            page = chunk.page_number if chunk.page_number is not None else "?"
            blocks.append(
                f"[{i}] Source: {chunk.source_document} | "
                f"Section: {heading} | Page: {page}\n{chunk.text}"
            )
        return "\n\n".join(blocks)

    def generate(
        self,
        question: str,
        chunks_with_scores,
    ) -> GeneratedAnswer:
        """Produce a grounded answer with inline ``[n]`` citations."""
        context = self._build_context(chunks_with_scores)
        system_prompt = (
            "You are a precise, grounded question-answering assistant. "
            "Answer the user's question STRICTLY using only the provided "
            "numbered context blocks ([1], [2], ...). "
            "Attach an inline bracketed citation ([n]) to every factual claim, "
            "referencing the context block number that supports it. "
            "Do not cite any block number that was not provided. "
            "If the provided context does not contain enough information to "
            "answer the question, explicitly state that the context is "
            "insufficient and say what is missing. Do not hallucinate or "
            "invent facts not present in the context."
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Context:\n{context}\n\n"
            "Answer with inline [n] citations:"
        )

        answer = self._call_with_retry(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )

        # Parse inline [n] citation numbers from the answer.
        citations = sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer)})

        return GeneratedAnswer(
            answer=answer,
            model=self.model,
            citations=citations,
        )
