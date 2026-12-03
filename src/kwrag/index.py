"""Build and load the search indexes: a Chroma vector store and a BM25 keyword index."""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

from kwrag.config import Settings
from kwrag.models import Chunk

COLLECTION = "chunks"

# BGE models embed queries with an instruction prefix; documents are embedded as-is.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `kwrag ingest` first.")
    with open(path, encoding="utf-8") as f:
        return [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]


@cache
def embedder(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_documents(texts: list[str], model_name: str) -> list[list[float]]:
    vectors = embedder(model_name).encode(
        texts, normalize_embeddings=True, batch_size=32, show_progress_bar=len(texts) > 64
    )
    return vectors.tolist()


def embed_query(text: str, model_name: str) -> list[float]:
    prefix = _BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""
    return embedder(model_name).encode(prefix + text, normalize_embeddings=True).tolist()


def _client(index_dir: Path):
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    return chromadb.PersistentClient(
        path=str(index_dir / "chroma"), settings=ChromaSettings(anonymized_telemetry=False)
    )


def build_vector_index(chunks: list[Chunk], settings: Settings) -> None:
    client = _client(settings.index_dir)
    try:
        client.delete_collection(COLLECTION)
    except Exception:  # collection does not exist yet
        pass
    collection = client.create_collection(
        COLLECTION,
        metadata={"hnsw:space": "cosine", "embed_model": settings.embed_model},
    )
    embeddings = embed_documents([c.text for c in chunks], settings.embed_model)
    batch = 1000
    for start in range(0, len(chunks), batch):
        part = chunks[start : start + batch]
        collection.add(
            ids=[c.id for c in part],
            embeddings=embeddings[start : start + batch],
            documents=[c.text for c in part],
            metadatas=[{"source_id": c.source_id} for c in part],
        )


def vector_collection(settings: Settings):
    collection = _client(settings.index_dir).get_collection(COLLECTION)
    built_with = (collection.metadata or {}).get("embed_model")
    if built_with and built_with != settings.embed_model:
        raise RuntimeError(
            f"Index was built with {built_with} but EMBED_MODEL is {settings.embed_model}. "
            "Run `kwrag ingest` again."
        )
    return collection


_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was "
    "were will with what which who how why when where does do".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in ranked if scores[i] > 0]
