import numpy as np
import faiss
import pytest

from src.embeddings import (
    load_embedding_model,
    generate_embeddings
)
from src.vector_index import load_vector_index


@pytest.fixture(scope="module")
def model():
    return load_embedding_model()


def test_embedding_dimensions(model):
    embeddings = generate_embeddings(
        ["Motor insurance", "Claim settlement"],
        model
    )

    assert embeddings.shape == (2, 384)
    assert embeddings.dtype == np.float32


def test_vector_normalization(model):
    embeddings = generate_embeddings(
        ["Motor insurance coverage"],
        model
    )

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-6)


def test_empty_input(model):
    with pytest.raises(ValueError):
        generate_embeddings([], model)


def test_vector_index_loading():
    index, documents = load_vector_index()

    assert index.ntotal == 36
    assert len(documents) == 36
    assert index.d == 384

    assert index.metric_type == faiss.METRIC_INNER_PRODUCT


def test_index_document_mapping():
    index, documents = load_vector_index()

    # Search using an already indexed vector.
    vector = index.reconstruct(0).reshape(1, -1)

    scores, indices = index.search(vector, 1)

    assert indices[0][0] == 0
    assert np.isclose(scores[0][0], 1.0, atol=1e-6)

    assert documents[0]["metadata"]["clause_id"] == "A1.1"