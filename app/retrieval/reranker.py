"""
Cross-encoder reranking over the hybrid-search candidate set.

A bi-encoder (used for the initial vector search) trades accuracy for speed
by embedding query and documents independently. A cross-encoder scores the
(query, document) pair jointly, which is slower but meaningfully more
accurate — so we only run it over the small candidate set hybrid_search
already narrowed down, not the whole corpus.

Falls back to the hybrid-fused order (with a logged warning) if the
cross-encoder model can't be loaded, e.g. no internet access on first run
to download model weights — this keeps the agent usable in constrained
environments instead of hard-crashing.
"""
import logging
from functools import lru_cache
from typing import List

from app.config import get_settings
from app.retrieval.vector_store import Chunk

logger = logging.getLogger(__name__)


@lru_cache
def _cross_encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(get_settings().rerank_model)


def rerank(query: str, candidates: List[Chunk], top_n: int | None = None) -> List[Chunk]:
    settings = get_settings()
    n = top_n or settings.rerank_top_n

    if not candidates:
        return []

    try:
        model = _cross_encoder()
        pairs = [(query, c["content"]) for c in candidates]
        scores = model.predict(pairs)
        reranked = sorted(
            (
                {**c, "score": float(s)}
                for c, s in zip(candidates, scores)
            ),
            key=lambda c: c["score"],
            reverse=True,
        )
        return reranked[:n]
    except Exception as exc:  # noqa: BLE001 - defensive fallback by design
        logger.warning(
            "Cross-encoder reranking unavailable (%s); falling back to "
            "hybrid-fused order.", exc,
        )
        return candidates[:n]
