"""Application configuration loaded from the existing ``.env`` file.

All credentials and model identifiers are read strictly from ``.env`` via
:class:`pydantic_settings.BaseSettings`. The file is never overwritten or
recreated here. Fields use snake_case names with aliases matching the
``.env`` keys.
"""
from __future__ import annotations

from pathlib import Path
import re

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_PROJECT_ROOT / ".env", override=False)

# Centralized constants
EMBED_DIM = 1024
OLLAMA_BASE_URL_DEFAULT = "http://localhost:11434"
OLLAMA_EMBEDDING_MODEL_DEFAULT = "dengcao/Qwen3-Embedding-0.6B:Q8_0"
MODEL_SUBSTRING = "qwen3-embedding-0.6b"
BATCH_SIZE = 32
MAX_RETRIES = 4
RRF_K = 60
STRATEGIES = ("fixed", "structure", "semantic")
VALID_RETRIEVAL_MODES = ("hybrid", "dense_only")
INDEXES_DIR = Path("data/indexes")
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
REPORT_PATH = Path("data/eval/chunking_benchmark_report.json")
GOLDEN_QA_PATH = Path("data/eval/golden_qa.json")
CHECKPOINT_DIR = Path("data/eval/checkpoints")
CODE_TOKEN = re.compile(r"[a-zA-Z0-9_]+")
IDK_THRESHOLD = 0.01


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    groq_api_key: str = Field(validation_alias="GROQ_API_KEY")
    nvidia_api_key: str = Field(validation_alias="NVIDIA_API_KEY")
    hugging_face_token: str = Field(validation_alias="HUGGING_FACE_TOKEN")
    hugging_face_embedding_model: str = Field(
        validation_alias="HUGGING_FACE_EMBEDDING_MODEL"
    )
    groq_chat_model: str = Field(validation_alias="GROQ_CHAT_MODEL")
    nvidia_rerank_model: str = Field(validation_alias="NVIDIA_RERANK_MODEL")


settings = Settings()
