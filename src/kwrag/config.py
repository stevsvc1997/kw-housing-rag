"""Settings loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

# An empty `ANTHROPIC_API_KEY=` line in .env would still take precedence over an
# `ant auth login` profile and authenticate with an empty key, so drop empty values.
for _name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
    if not os.environ.get(_name, "").strip():
        os.environ.pop(_name, None)


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    return value or default


@dataclass(frozen=True)
class Settings:
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "anthropic"))
    anthropic_model: str = field(default_factory=lambda: _env("ANTHROPIC_MODEL", "claude-opus-5-5"))
    anthropic_effort: str = field(default_factory=lambda: _env("ANTHROPIC_EFFORT", "medium"))
    lmstudio_base_url: str = field(
        default_factory=lambda: _env("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
    )
    lmstudio_model: str = field(default_factory=lambda: _env("LMSTUDIO_MODEL"))
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    rerank_model: str = field(
        default_factory=lambda: _env("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )

    # Chunking
    chunk_words: int = 220
    chunk_overlap_words: int = 40

    # Retrieval
    dense_k: int = 20
    sparse_k: int = 20
    rerank_k: int = 6

    data_dir: Path = PROJECT_ROOT / "data"

    @property
    def sources_file(self) -> Path:
        return self.data_dir / "sources.yaml"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def chunks_file(self) -> Path:
        return self.data_dir / "processed" / "chunks.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"


def get_settings() -> Settings:
    return Settings()
