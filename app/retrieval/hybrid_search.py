"""
Hybrid retrieval: fuses lexical (keyword) and semantic (vector) search over
the same knowledge corpus, matching the pattern used in AgentDesk's sibling
production system (structured-spec keyword scoring + pgvector cosine search).

The score-fusion step is a pure function (`fuse_scores`) so it can be unit
tested without a live database.
"""
from typing import Dict, List

from app.config import get_settings
from app.retrieval.embeddings import embed_query
from app.retrieval.vector_store import Chunk, keyword_search, vector_search


def _normalize(scores: List[float]) -> List[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return [1.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


def fuse_scores(
    vector_hits: List[Chunk], keyword_hits: List[Chunk], alpha: float
) -> List[Chunk]:
    """
    Pure fusion logic, kept separate from I/O for testability.

    alpha: weight on the (normalized) vector score; (1 - alpha) on keyword score.
    Chunks present in only one list still get a chance to surface, scored
    purely on the signal they do have.
    """
    v_norm = _normalize([c["score"] for c in vector_hits])
    k_norm = _normalize([c["score"] for c in keyword_hits])

    by_id: Dict[int, Chunk] = {}
    for chunk, v_score in zip(vector_hits, v_norm):
        by_id[chunk["id"]] = {**chunk, "score": alpha * v_score}
    for chunk, k_score in zip(keyword_hits, k_norm):
        if chunk["id"] in by_id:
            by_id[chunk["id"]]["score"] += (1 - alpha) * k_score
        else:
            by_id[chunk["id"]] = {**chunk, "score": (1 - alpha) * k_score}

    return sorted(by_id.values(), key=lambda c: c["score"], reverse=True)


def hybrid_search(query: str, top_k: int | None = None) -> List[Chunk]:
    settings = get_settings()
    k = top_k or settings.top_k

    query_embedding = embed_query(query)
    vector_hits = vector_search(query_embedding, k)
    keyword_hits = keyword_search(query, k)

    return fuse_scores(vector_hits, keyword_hits, settings.hybrid_alpha)
