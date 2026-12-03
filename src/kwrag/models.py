"""Plain data types shared across the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    publisher: str
    url: str
    type: str  # "pdf" | "html"
    topic: str


@dataclass
class Section:
    """A span of parsed text with its location in the original document."""

    text: str
    page: int | None = None  # 1-based page number for PDFs
    heading: str | None = None


@dataclass
class Chunk:
    id: str
    source_id: str
    title: str
    publisher: str
    url: str
    text: str
    page: int | None = None
    heading: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Chunk:
        return cls(**data)

    def location(self) -> str:
        parts = [self.publisher, self.title]
        if self.page:
            parts.append(f"p. {self.page}")
        if self.heading:
            parts.append(self.heading)
        return " · ".join(parts)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # stage name -> 1-based rank


def load_sources(path: Path) -> list[Source]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    sources = [Source(**item) for item in data["sources"]]
    ids = [s.id for s in sources]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source ids in sources.yaml")
    return sources
