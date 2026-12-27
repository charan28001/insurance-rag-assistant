
import json

from pathlib import Path

from src.retriever import HybridRetriever
from evaluations.evaluate_retrieval import (
    evidence_key,
    calculate_metrics
)


DATASET_PATH = Path(
    "data/evaluation/motor_rag_eval.jsonl"
)

OUTPUT_PATH = Path(
    "data/evaluation/retrieval_failures.json"
)

TOP_K = 3

STRATEGIES = ["dense", "sparse", "hybrid"]


def analyze_failures():

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    dataset = [
        row for row in dataset
        if row["split"] == "test"
        and row["expected_behavior"] == "answer"
        and row["gold_evidence"]
    ]

    retriever = HybridRetriever()

    failures = {
        strategy: []
        for strategy in STRATEGIES
    }

    for row in dataset:

        results = retriever.retrieve_all(
            row["question"],
            k=TOP_K
        )

        gold = {
            evidence_key(item)
            for item in row["gold_evidence"]
        }

        for strategy in STRATEGIES:

            retrieved = [
                evidence_key(doc["metadata"])
                for doc in results[strategy]
            ]

            missing = gold.difference(retrieved)

            if not missing:
                continue

            metrics = calculate_metrics(
                results[strategy],
                row["gold_evidence"],
                TOP_K
            )

            failure = {
                "question_id": row["id"],
                "question": row["question"],
                "expected_evidence": sorted(gold),
                "retrieved_evidence": retrieved,
                "missing_evidence": sorted(missing),
                "non_gold_evidence": [
                    item for item in retrieved
                    if item not in gold
                ],
                "metrics": metrics
            }

            failures[strategy].append(failure)

    for strategy, records in failures.items():

        print(f"\n{'=' * 60}")
        print(f"STRATEGY: {strategy.upper()}")
        print(f"Failed questions: {len(records)}")
        print(f"Total questions: {len(dataset)}")
        print("=" * 60)

        for record in records:

            print(f"\nID: {record['question_id']}")
            print(f"Question: {record['question']}")

            print(
                "Expected clauses:",
                [x[2] for x in record["expected_evidence"]]
            )

            print(
                "Retrieved clauses:",
                [x[2] for x in record["retrieved_evidence"]]
            )

            print(
                "Missing clauses:",
                [x[2] for x in record["missing_evidence"]]
            )

            print(
                "Non-gold clauses:",
                [x[2] for x in record["non_gold_evidence"]]
            )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(failures, file, indent=2)

    print(f"\nFailure report saved to: {OUTPUT_PATH}")

    return failures


if __name__ == "__main__":
    analyze_failures()
