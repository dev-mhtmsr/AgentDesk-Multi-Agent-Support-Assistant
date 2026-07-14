import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from scripts.seed_knowledge_base import paragraph_aware_chunks  # noqa: E402


def test_chunks_skip_markdown_headings():
    text = "# Title\n\nFirst real paragraph.\n\nSecond real paragraph."
    chunks = paragraph_aware_chunks(text)
    assert all(not c.startswith("#") for c in chunks)


def test_chunks_merge_short_paragraphs():
    text = "# Title\n\nShort one.\n\nAnother short one.\n\nAnd a third."
    chunks = paragraph_aware_chunks(text)
    # short paragraphs should be merged into fewer, more substantial chunks
    assert len(chunks) < 3


def test_long_paragraph_starts_new_chunk():
    long_para = "word " * 200  # well over MAX_CHUNK_CHARS
    text = f"# Title\n\n{long_para}\n\nShort tail."
    chunks = paragraph_aware_chunks(text)
    assert len(chunks) == 2
