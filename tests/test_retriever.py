
import pytest

from src.retriever import HybridRetriever, tokenize
from evaluations.evaluate_retrieval import calculate_metrics


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever()


def test_tokenization():
    assert tokenize("Zero Depreciation!") == [
        "zero", "depreciation"
    ]


@pytest.mark.parametrize(
    "strategy",
    ["dense", "sparse", "hybrid"]
)
def test_retrieval_results(retriever, strategy):

    results = retriever.retrieve(
        "What is Zero Depreciation?",
        k=3,
        strategy=strategy
    )

    assert len(results) == 3

    assert [doc["rank"] for doc in results] == [1, 2, 3]

    for doc in results:
        assert doc["page_content"].strip()
        assert "clause_id" in doc["metadata"]
        assert "document_name" in doc["metadata"]
        assert "page_number" in doc["metadata"]


def test_unique_retrieved_chunks(retriever):

    results = retriever.retrieve(
        "What is Engine Protect?",
        k=3
    )

    chunk_ids = [
        doc["metadata"]["chunk_id"]
        for doc in results
    ]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_rrf(retriever):

    dense = [(0, 0.9), (1, 0.8)]
    sparse = [(1, 5.0), (2, 4.0)]

    results = retriever.reciprocal_rank_fusion(
        dense,
        sparse,
        k=3
    )

    # Chunk 1 appears in both rankings.
    assert results[0][0] == 1

    expected_score = (
        1 / (retriever.rrf_constant + 2)
        + 1 / (retriever.rrf_constant + 1)
    )

    assert results[0][1] == pytest.approx(
        expected_score
    )


def test_empty_query(retriever):

    with pytest.raises(ValueError):
        retriever.retrieve("   ")


def test_invalid_strategy(retriever):

    with pytest.raises(ValueError):
        retriever.retrieve(
            "Motor insurance",
            strategy="invalid"
        )


def test_invalid_k(retriever):

    with pytest.raises(ValueError):
        retriever.retrieve(
            "Motor insurance",
            k=0
        )


def test_evaluation_metrics():

    evidence = {
        "document_name": "policy.pdf",
        "page_number": 1,
        "clause_id": "P1.1"
    }

    irrelevant = {
        "document_name": "policy.pdf",
        "page_number": 2,
        "clause_id": "P2.1"
    }

    results = [
        {"metadata": irrelevant},
        {"metadata": evidence}
    ]

    metrics = calculate_metrics(
        results,
        [evidence],
        k=2
    )

    assert metrics["hit"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0
    assert metrics["mrr"] == 0.5
    assert metrics["complete"] == 1
