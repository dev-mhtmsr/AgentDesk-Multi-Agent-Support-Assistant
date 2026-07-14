"""
Local embeddings via sentence-transformers.

Deliberately kept separate from the BYOK LLM: embeddings run entirely on
your own machine (CPU-friendly, no GPU needed) so indexing and retrieval
never require any API key. Only the agent's reasoning/generation calls use
your BYOK LLM key.
"""
from functools import lru_cache
from typing import List

import numpy as np

from app.config import get_settings


@lru_cache
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(get_settings().embedding_model)


def embed_texts(texts: List[str]) -> np.ndarray:
    """Embed a batch of texts. Returns an (N, dim) float32 array."""
    if not texts:
        return np.zeros((0, 384), dtype="float32")
    vectors = _model().encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return vectors.astype("float32")


def embed_query(text: str) -> np.ndarray:
    """Embed a single query string. Returns a (dim,) float32 array."""
    return embed_texts([text])[0]
