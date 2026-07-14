"""
Postgres + pgvector access layer.

Provides the two raw retrieval primitives that hybrid_search.py fuses:
  - vector_search(): approximate cosine-similarity search (HNSW index)
  - keyword_search(): Postgres full-text search (ts_rank)
"""
from contextlib import contextmanager
from typing import Iterator, List, TypedDict

import numpy as np
import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector

from app.config import get_settings


class Chunk(TypedDict):
    id: int
    source: str
    content: str
    score: float


@contextmanager
def get_connection() -> Iterator[psycopg2.extensions.connection]:
    conn = psycopg2.connect(get_settings().database_url)
    try:
        register_vector(conn)
        yield conn
    finally:
        conn.close()


def insert_chunks(rows: List[dict]) -> int:
    """rows: [{"source": str, "content": str, "embedding": np.ndarray}, ...]"""
    if not rows:
        return 0
    with get_connection() as conn, conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            "INSERT INTO knowledge_chunks (source, content, embedding) VALUES %s",
            [(r["source"], r["content"], r["embedding"]) for r in rows],
            template="(%s, %s, %s)",
        )
        conn.commit()
    return len(rows)


def vector_search(query_embedding: np.ndarray, top_k: int) -> List[Chunk]:
    """Cosine-similarity search using the HNSW index. Higher score = more similar."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, source, content, 1 - (embedding <=> %s) AS score
            FROM knowledge_chunks
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (query_embedding, query_embedding, top_k),
        )
        return [
            {"id": r[0], "source": r[1], "content": r[2], "score": float(r[3])}
            for r in cur.fetchall()
        ]


def keyword_search(query: str, top_k: int) -> List[Chunk]:
    """Postgres full-text search ranked by ts_rank. Higher score = more relevant."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, source, content,
                   ts_rank(to_tsvector('english', content),
                           plainto_tsquery('english', %s)) AS score
            FROM knowledge_chunks
            WHERE to_tsvector('english', content) @@ plainto_tsquery('english', %s)
            ORDER BY score DESC
            LIMIT %s
            """,
            (query, query, top_k),
        )
        return [
            {"id": r[0], "source": r[1], "content": r[2], "score": float(r[3])}
            for r in cur.fetchall()
        ]
