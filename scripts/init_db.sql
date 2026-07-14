-- AgentDesk knowledge base schema
-- Enables pgvector and sets up hybrid (keyword + vector) retrieval indexes.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id          SERIAL PRIMARY KEY,
    source      TEXT NOT NULL,          -- originating document (e.g. warranty_policy.md)
    content     TEXT NOT NULL,          -- the chunk text
    embedding   vector(384),            -- all-MiniLM-L6-v2 output dimension
    created_at  TIMESTAMPTZ DEFAULT now()
);

-- Vector index (HNSW) for fast approximate cosine-similarity search.
CREATE INDEX IF NOT EXISTS knowledge_chunks_embedding_hnsw_idx
    ON knowledge_chunks
    USING hnsw (embedding vector_cosine_ops);

-- Full-text (keyword) index for the lexical half of hybrid search.
CREATE INDEX IF NOT EXISTS knowledge_chunks_content_tsv_idx
    ON knowledge_chunks
    USING gin (to_tsvector('english', content));

-- Minimal ticketing store, used by the MCP tool server.
CREATE TABLE IF NOT EXISTS tickets (
    id          SERIAL PRIMARY KEY,
    customer    TEXT NOT NULL,
    issue       TEXT NOT NULL,
    priority    TEXT NOT NULL DEFAULT 'normal',   -- normal | high | urgent
    status      TEXT NOT NULL DEFAULT 'open',     -- open | escalated | closed
    created_at  TIMESTAMPTZ DEFAULT now()
);
