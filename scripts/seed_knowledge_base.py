"""
Seeds the knowledge base: paragraph-aware chunking + local embeddings +
insert into pgvector. Run once after `docker-compose up -d`:

    python -m scripts.seed_knowledge_base
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from app.retrieval.embeddings import embed_texts  # noqa: E402
from app.retrieval.vector_store import insert_chunks  # noqa: E402

DOCS_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "sample_docs"

MAX_CHUNK_CHARS = 600


def paragraph_aware_chunks(text: str) -> list[str]:
    """
    Splits on blank lines (paragraph boundaries) first, then merges short
    consecutive paragraphs up to MAX_CHUNK_CHARS so each chunk stays
    coherent and roughly consistent in size for embedding.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buffer = ""

    for para in paragraphs:
        if para.startswith("#"):  # skip markdown headings as standalone chunks
            continue
        candidate = f"{buffer}\n\n{para}".strip() if buffer else para
        if len(candidate) > MAX_CHUNK_CHARS and buffer:
            chunks.append(buffer)
            buffer = para
        else:
            buffer = candidate

    if buffer:
        chunks.append(buffer)
    return chunks


def main() -> None:
    all_chunks: list[dict] = []

    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for chunk in paragraph_aware_chunks(text):
            all_chunks.append({"source": path.name, "content": chunk})

    print(f"Prepared {len(all_chunks)} chunks from {len(list(DOCS_DIR.glob('*.md')))} documents.")

    embeddings = embed_texts([c["content"] for c in all_chunks])
    for chunk, vector in zip(all_chunks, embeddings):
        chunk["embedding"] = vector

    inserted = insert_chunks(all_chunks)
    print(f"Inserted {inserted} chunks into knowledge_chunks.")


if __name__ == "__main__":
    main()
