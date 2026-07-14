"""
Tests the pure fusion logic in hybrid_search.py without touching a live
database — vector_search() and keyword_search() results are simulated
directly as the Chunk lists fuse_scores() expects.
"""
from app.retrieval.hybrid_search import fuse_scores


def test_fuse_scores_prefers_chunk_strong_in_both_signals():
    vector_hits = [
        {"id": 1, "source": "a.md", "content": "x", "score": 0.9},
        {"id": 2, "source": "b.md", "content": "y", "score": 0.5},
    ]
    keyword_hits = [
        {"id": 1, "source": "a.md", "content": "x", "score": 5.0},
        {"id": 3, "source": "c.md", "content": "z", "score": 4.0},
    ]

    fused = fuse_scores(vector_hits, keyword_hits, alpha=0.6)

    assert fused[0]["id"] == 1  # strong in both vector and keyword signals
    assert {c["id"] for c in fused} == {1, 2, 3}  # union of both result sets


def test_fuse_scores_handles_empty_inputs():
    assert fuse_scores([], [], alpha=0.6) == []

    only_vector = [{"id": 1, "source": "a.md", "content": "x", "score": 0.8}]
    fused = fuse_scores(only_vector, [], alpha=0.6)
    assert len(fused) == 1
    assert fused[0]["id"] == 1


def test_alpha_weighting_shifts_ranking():
    vector_hits = [{"id": 1, "source": "a.md", "content": "x", "score": 1.0}]
    keyword_hits = [{"id": 2, "source": "b.md", "content": "y", "score": 1.0}]

    vector_heavy = fuse_scores(vector_hits, keyword_hits, alpha=0.9)
    keyword_heavy = fuse_scores(vector_hits, keyword_hits, alpha=0.1)

    assert vector_heavy[0]["id"] == 1
    assert keyword_heavy[0]["id"] == 2
