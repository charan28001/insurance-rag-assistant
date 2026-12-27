from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.document_loader import load_documents


DATA_DIR = Path("data/raw")


def test_document_loading():
    documents = load_documents(str(DATA_DIR))

    assert len(documents) == 12
    assert all(isinstance(doc, Document) for doc in documents)
    assert all(doc.page_content.strip() for doc in documents)


def test_document_metadata():
    documents = load_documents(str(DATA_DIR))

    for doc in documents:
        assert "document_name" in doc.metadata
        assert "page_number" in doc.metadata
        assert doc.metadata["page_number"] >= 1


def test_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(str(tmp_path / "missing"))


def test_empty_directory(tmp_path):
    with pytest.raises(ValueError):
        load_documents(str(tmp_path))