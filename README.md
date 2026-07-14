# AgentDesk — Multi-Agent Support Assistant

A multi-agent customer-support system built to demonstrate production
agentic-AI patterns end to end: **LangGraph** orchestration across
specialized agents, **LangChain** tool-calling, a real **MCP (Model
Context Protocol) server** exposing operational tools, and **hybrid
pgvector + keyword retrieval with cross-encoder reranking**.

Runs on a **BYOK (Bring Your Own Key)** model — you supply your own
Anthropic or OpenAI API key via a local `.env` file. AgentDesk never ships,
stores, or transmits your key anywhere except directly to your chosen
LLM provider.

## Architecture

```
                          ┌──────────────┐
                          │  supervisor  │  ← classifies intent (LLM call)
                          └──────┬───────┘
                   ┌─────────────┼──────────────┐
                   ▼             ▼              ▼
             ┌──────────┐ ┌────────────┐ ┌─────────────┐
             │retrieval │ │ ticketing  │ │ escalation  │
             │  agent   │ │   agent    │ │   agent     │
             └────┬─────┘ └─────┬──────┘ └──────┬──────┘
                  │              │               │
        hybrid search      MCP tool calls   MCP tool calls
     (pgvector + keyword)  lookup_order      escalate_ticket
       + cross-encoder     create_ticket
          reranking
```

- **Supervisor** (LangGraph node) classifies each user turn into
  `retrieval`, `ticketing`, or `escalation` and routes accordingly.
- **Retrieval agent** runs hybrid search (pgvector cosine similarity +
  Postgres full-text keyword search) over a local knowledge base, reranks
  candidates with a cross-encoder, and answers with inline citations.
- **Ticketing agent** and **escalation agent** use LangChain's
  `bind_tools` against tools discovered dynamically from a standalone
  **MCP server** (`app/mcp_server/server.py`) — the agent code never
  hardcodes tool signatures; it asks the MCP server what's available.
- **Memory** across turns is handled by LangGraph's `MemorySaver`
  checkpointer, keyed by a conversation thread ID.

## Why hybrid retrieval + reranking

Keyword search alone misses paraphrased questions; vector search alone can
miss exact-match terms like order IDs or SKU codes. AgentDesk fuses both
signals (`app/retrieval/hybrid_search.py`), then re-scores the top
candidates with a cross-encoder (`app/retrieval/reranker.py`) — a slower
but more accurate model that looks at the query and each document
together, rather than comparing independent embeddings.

## BYOK — Bring Your Own Key

AgentDesk is a framework, not a hosted service. It never embeds a key or
calls any billing account on your behalf:

- Set `LLM_PROVIDER=anthropic` or `openai` in `.env`.
- Set the matching `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`.
- `app/config.py` raises an explicit, readable error if the selected
  provider's key is missing — it never fails silently mid-conversation.
- Local embeddings (`sentence-transformers`) and reranking
  (`cross-encoder`) run entirely on your machine and need **no API key at
  all** — only the reasoning/generation calls use your BYOK key.

## Project structure

```
AgentDesk/
├── app/
│   ├── config.py            # BYOK settings, loaded from .env
│   ├── llm.py                # LLM factory (Anthropic / OpenAI)
│   ├── main.py                # CLI entry point
│   ├── api.py                  # optional FastAPI /chat endpoint
│   ├── graph/
│   │   ├── state.py             # shared LangGraph state
│   │   ├── nodes.py              # supervisor + 3 specialist agents
│   │   └── build_graph.py         # wires the state machine
│   ├── retrieval/
│   │   ├── embeddings.py          # local sentence-transformers embeddings
│   │   ├── vector_store.py        # pgvector + keyword search (Postgres)
│   │   ├── hybrid_search.py       # score fusion (unit-testable, pure fn)
│   │   └── reranker.py            # cross-encoder reranking, w/ fallback
│   ├── mcp_server/
│   │   ├── server.py               # FastMCP server: the 3 tools
│   │   ├── orders_store.py          # mock order data
│   │   └── tickets_store.py         # ticket persistence (Postgres)
│   └── mcp_client/
│       └── tools.py                 # discovers + wraps MCP tools for LangChain
├── data/sample_docs/                # sample knowledge base (warranty, shipping, FAQ)
├── scripts/
│   ├── init_db.sql                  # pgvector schema + indexes
│   └── seed_knowledge_base.py       # paragraph-aware chunking + embedding + insert
├── tests/                           # pure-logic unit tests (no live DB needed)
├── examples/example_conversation.md
├── docker-compose.yml                # local Postgres + pgvector
├── requirements.txt
└── .env.example
```

## Setup

**1. Clone and install dependencies**

```bash
git clone <your-fork-url>
cd AgentDesk
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Configure your BYOK key**

```bash
cp .env.example .env
# edit .env — set LLM_PROVIDER and the matching API key
```

**3. Start Postgres + pgvector**

```bash
docker-compose up -d
```

**4. Seed the knowledge base**

```bash
python -m scripts.seed_knowledge_base
```

**5. Run AgentDesk**

```bash
python -m app.main
```

Or as an API:

```bash
uvicorn app.api:app --reload
# POST http://localhost:8000/chat  {"message": "What's your warranty policy?"}
```

**Inspecting the MCP server directly** (useful for demoing dynamic tool
discovery):

```bash
mcp dev app/mcp_server/server.py
```

See [`examples/example_conversation.md`](examples/example_conversation.md)
for a full sample session covering all three routing paths.

## Running tests

```bash
pytest
```

Tests cover the pure-logic pieces (score fusion, chunking) that don't
require a live database or API key, so they run in any environment,
including CI.

## Tech stack

| Layer | Technology |
|---|---|
| Agent orchestration | LangGraph (state machine, conditional routing, checkpointer) |
| Tool-calling | LangChain (`bind_tools`) |
| Tool exposure | MCP (Model Context Protocol) — `mcp` Python SDK |
| Vector store | PostgreSQL + pgvector (HNSW index) |
| Embeddings | sentence-transformers, local, CPU-only |
| Reranking | cross-encoder (`ms-marco-MiniLM-L-6-v2`) |
| LLM | Anthropic Claude or OpenAI (BYOK, user-selected) |
| API | FastAPI (optional) |

## Known limitations

- The MCP client opens a fresh stdio session per tool call rather than
  keeping a persistent connection — simple and reliable for a support-desk
  workload, but not optimized for high-frequency tool use.
- `orders_store.py` uses in-memory mock data; swap in a real order-service
  client for production use — the MCP tool interface stays unchanged.
- The cross-encoder reranker downloads model weights on first run; if
  that's not possible in your environment, `reranker.py` logs a warning and
  falls back to hybrid-fused order rather than crashing.

## License

MIT — see [LICENSE](LICENSE).
