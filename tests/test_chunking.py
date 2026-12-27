import pytest

from src.document_loader import load_documents
from src.chunking import create_chunks, CHUNK_SIZE


@pytest.fixture(scope="module")
def chunks():
    documents = load_documents("data/raw")
    return create_chunks(documents)


def test_chunk_count(chunks):
    assert len(chunks) == 36

    clause_ids = {
        chunk.metadata["clause_id"]
        for chunk in chunks
    }

    assert len(clause_ids) == 36


def test_chunk_token_limit(chunks):
    for chunk in chunks:
        assert 0 < chunk.metadata["token_count"] <= CHUNK_SIZE


def test_chunk_metadata(chunks):
    required_fields = {
        "document_name",
        "page_number",
        "clause_id",
        "chunk_id",
        "token_count",
        "corpus_version"
    }

    for chunk in chunks:
        assert required_fields.issubset(chunk.metadata)
        assert chunk.metadata["page_number"] >= 1


def test_unique_chunk_ids(chunks):
    chunk_ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_text_cleaning(chunks):
    for chunk in chunks:
        assert chunk.page_content.strip()
        assert "DEMO MOTOR" not in chunk.page_content
        assert "Training only." not in chunk.page_content