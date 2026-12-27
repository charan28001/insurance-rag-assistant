
import argparse
import json

from pathlib import Path
from statistics import mean

from src.retriever import HybridRetriever


DATASET_PATH = Path(
    "data/evaluation/motor_rag_eval.jsonl"
)

K_VALUES = [1, 3, 5]


def evidence_key(metadata):

    return (
        metadata["document_name"],
        metadata["page_number"],
        metadata["clause_id"]
    )


def calculate_metrics(results, gold_evidence, k):

    gold = {
        evidence_key(item)
        for item in gold_evidence
    }

    ranked = [
        evidence_key(doc["metadata"])
        for doc in results[:k]
    ]

    relevant = set(ranked).intersection(gold)

    hit = int(bool(relevant))

    precision = len(relevant) / len(ranked) if ranked else 0

    recall = len(relevant) / len(gold)

    reciprocal_rank = next(
        (
            1 / rank
            for rank, item in enumerate(ranked, 1)
            if item in gold
        ),
        0
    )

    complete_coverage = int(gold.issubset(ranked))

    return {
        "hit": hit,
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "complete": complete_coverage
    }


def evaluate(split: str):

    with DATASET_PATH.open(
        encoding="utf-8"
    ) as file:

        dataset = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    dataset = [
        row for row in dataset
        if row["split"] == split
        and row["expected_behavior"] == "answer"
        and row["gold_evidence"]
    ]

    if not dataset:
        raise ValueError("No evaluation cases found.")

    retriever = HybridRetriever()

    strategies = ["dense", "sparse", "hybrid"]

    report = {
        strategy: {
            k: [] for k in K_VALUES
        }
        for strategy in strategies
    }

    for row in dataset:

        results = retriever.retrieve_all(
            row["question"],
            k=max(K_VALUES)
        )

        for strategy in strategies:

            for k in K_VALUES:

                metrics = calculate_metrics(
                    results[strategy],
                    row["gold_evidence"],
                    k
                )

                report[strategy][k].append(metrics)

    print(f"\nDataset split: {split}")
    print(f"Evaluated questions: {len(dataset)}")

    print(
        f"\n{'Strategy':<10} {'K':<3}"
        f"{'Hit':>10} {'Precision':>12}"
        f"{'Recall':>10} {'MRR':>10}"
        f"{'Complete':>12}"
    )

    for strategy in strategies:

        for k in K_VALUES:

            records = report[strategy][k]

            averages = {
                metric: mean(
                    r[metric] for r in records
                )
                for metric in records[0]
            }

            print(
                f"{strategy:<10} {k:<3}"
                f"{averages['hit']:>10.4f}"
                f"{averages['precision']:>12.4f}"
                f"{averages['recall']:>10.4f}"
                f"{averages['mrr']:>10.4f}"
                f"{averages['complete']:>12.4f}"
            )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default="dev"
    )

    args = parser.parse_args()

    evaluate(args.split)
