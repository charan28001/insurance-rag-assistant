
import re

from collections import defaultdict

from rank_bm25 import BM25Okapi

from src.vector_index import load_vector_index
from src.embeddings import (
    load_embedding_model,
    generate_embeddings
)


def tokenize(text: str) -> list[str]:
    """Tokenization for keyword-based retrieval."""

    return re.findall(r"\w+", text.casefold())


class HybridRetriever:

    def __init__(
        self,
        candidate_k: int = 20,
        rrf_constant: int = 60
    ):

        self.index, self.documents = load_vector_index()

        self.model = load_embedding_model()

        self.candidate_k = candidate_k
        self.rrf_constant = rrf_constant

        self.tokenized_corpus = [
            tokenize(doc["page_content"])
            for doc in self.documents
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_corpus
        )

    def dense_search(self, query: str, k: int):

        query_embedding = generate_embeddings(
            [query],
            self.model
        )

        scores, indices = self.index.search(
            query_embedding,
            min(k, self.index.ntotal)
        )

        return [
            (int(idx), float(score))
            for idx, score in zip(
                indices[0], scores[0]
            )
            if idx >= 0
        ]

    def sparse_search(self, query: str, k: int):

        tokens = tokenize(query)

        scores = self.bm25.get_scores(tokens)

        query_terms = set(tokens)

        # Exclude documents having no matching terms.
        candidates = [
            i
            for i, doc_tokens
            in enumerate(self.tokenized_corpus)
            if query_terms.intersection(doc_tokens)
        ]

        ranked_indices = sorted(
            candidates,
            key=lambda i: (-float(scores[i]), i)
        )

        return [
            (idx, float(scores[idx]))
            for idx in ranked_indices[:k]
        ]

    def reciprocal_rank_fusion(
        self,
        dense_results,
        sparse_results,
        k: int
    ):

        fused_scores = defaultdict(float)

        for results in (
            dense_results,
            sparse_results
        ):

            for rank, (idx, _) in enumerate(
                results,
                start=1
            ):

                fused_scores[idx] += (
                    1 / (self.rrf_constant + rank)
                )

        return sorted(
            fused_scores.items(),
            key=lambda item: (-item[1], item[0])
        )[:k]

    def format_results(self, results):

        return [
            {
                "rank": rank,
                "score": float(score),
                "page_content":
                    self.documents[idx]["page_content"],
                "metadata":
                    self.documents[idx]["metadata"].copy()
            }
            for rank, (idx, score) in enumerate(
                results,
                start=1
            )
        ]

    def retrieve_all(self, query: str, k: int = 3):

        if not tokenize(query):
            raise ValueError("Query cannot be empty.")

        if k <= 0:
            raise ValueError("k must be positive.")

        candidate_k = max(k, self.candidate_k)

        dense_results = self.dense_search(
            query, candidate_k
        )

        sparse_results = self.sparse_search(
            query, candidate_k
        )

        hybrid_results = self.reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            k
        )

        return {
            "dense": self.format_results(
                dense_results[:k]
            ),
            "sparse": self.format_results(
                sparse_results[:k]
            ),
            "hybrid": self.format_results(
                hybrid_results
            )
        }

    def retrieve(
        self,
        query: str,
        k: int = 3,
        strategy: str = "hybrid"
    ):

        if strategy not in {
            "dense", "sparse", "hybrid"
        }:
            raise ValueError("Invalid retrieval strategy.")

        return self.retrieve_all(
            query, k
        )[strategy]


if __name__ == "__main__":

    retriever = HybridRetriever()

    question = (
        "Does Zero Depreciation remove "
        "the compulsory deductible?"
    )

    results = retriever.retrieve_all(
        question,
        k=3
    )

    print(f"\nQuestion: {question}")

    for strategy, documents in results.items():

        print(f"\n--- {strategy.upper()} ---")

        for doc in documents:

            print(
                f"\nRank: {doc['rank']} | "
                f"Score: {doc['score']:.4f}"
            )

            print(
                "Clause:",
                doc["metadata"]["clause_id"]
            )

            print(doc["page_content"])
