"""Hybrid retrieval: dense + BM25, fused with Reciprocal Rank Fusion, then reranked."""

from __future__ import annotations

from functools import cache

from kwrag.config import Settings
from kwrag.index import BM25Index, embed_query, load_chunks, vector_collection
from kwrag.models import Chunk, RetrievedChunk


def reciprocal_rank_fusion(
    rankings: dict[str, list[str]], k: int = 60
) -> list[tuple[str, float, dict[str, int]]]:
    """Fuse several ranked id lists. Returns (id, score, {ranking name: rank}) best first.

    RRF only uses ranks, so it can combine cosine similarities and BM25 scores, which are
    on unrelated scales. k=60 is the constant from the original paper (Cormack et al., 2009).
    """
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, ids in rankings.items():
        for rank, item_id in enumerate(ids, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(item_id, {})[name] = rank
    ordered = sorted(scores, key=lambda i: scores[i], reverse=True)
    return [(i, scores[i], ranks[i]) for i in ordered]


@cache
def _reranker(model_name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


class Retriever:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.chunks = load_chunks(settings.chunks_file)
        self.by_id: dict[str, Chunk] = {c.id: c for c in self.chunks}
        self.bm25 = BM25Index(self.chunks)
        self.collection = vector_collection(settings)

    def dense(self, query: str, k: int) -> list[str]:
        result = self.collection.query(
            query_embeddings=[embed_query(query, self.settings.embed_model)], n_results=k
        )
        return result["ids"][0]

    def sparse(self, query: str, k: int) -> list[str]:
        return [chunk.id for chunk, _ in self.bm25.search(query, k)]

    def retrieve(
        self, query: str, k: int | None = None, mode: str = "hybrid", rerank: bool = True
    ) -> list[RetrievedChunk]:
        """mode is "hybrid", "dense" or "sparse"; the eval compares all three."""
        s = self.settings
        k = k or s.rerank_k
        rankings: dict[str, list[str]] = {}
        if mode in ("hybrid", "dense"):
            rankings["dense"] = self.dense(query, s.dense_k)
        if mode in ("hybrid", "sparse"):
            rankings["sparse"] = self.sparse(query, s.sparse_k)

        fused = reciprocal_rank_fusion(rankings)
        candidates = [
            RetrievedChunk(chunk=self.by_id[i], score=score, ranks={**r, "fused": n})
            for n, (i, score, r) in enumerate(fused, start=1)
        ]
        if not rerank or not candidates:
            return candidates[:k]

        scores = _reranker(s.rerank_model).predict(
            [(query, c.chunk.text) for c in candidates], batch_size=32
        )
        for candidate, score in zip(candidates, scores, strict=True):
            candidate.score = float(score)
        candidates.sort(key=lambda c: c.score, reverse=True)
        for n, candidate in enumerate(candidates, start=1):
            candidate.ranks["rerank"] = n
        return candidates[:k]
