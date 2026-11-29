
"""Controlled semantic retrieval benchmark for ATLAS AI."""

import hashlib
import json
import statistics

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

from retrieval.embeddings import EmbeddingEngine


RESULTS_DIR = Path(__file__).resolve().parent / "results"

CUTOFFS = (1, 3, 5)

PASSAGES = {
    "D01": "Solar photovoltaic panels convert sunlight into electrical energy using semiconductor cells.",
    "D02": "High operating temperatures generally reduce the electrical conversion efficiency of photovoltaic modules.",
    "D03": "Lithium-ion batteries store electrical energy through reversible electrochemical reactions.",
    "D04": "Wind turbines generate electricity by converting the kinetic energy of moving air.",
    "D05": "Supervised machine learning uses labelled training examples to learn predictive relationships.",
    "D06": "Unsupervised learning discovers patterns and clusters in data without predefined labels.",
    "D07": "Precision measures the proportion of positive predictions that are correct.",
    "D08": "Recall measures the proportion of actual positive instances successfully identified.",
    "D09": "The F1 score is the harmonic mean of precision and recall.",
    "D10": "Encryption protects information confidentiality by transforming readable data into ciphertext.",
    "D11": "Multi-factor authentication requires users to verify their identity using multiple authentication factors.",
    "D12": "Phishing attacks use deceptive communications to trick individuals into revealing sensitive information.",
    "D13": "Relational databases organise structured information into tables containing rows and columns.",
    "D14": "Database indexes accelerate queries by reducing the amount of data that must be searched.",
    "D15": "Randomised controlled trials assign participants to intervention and control groups to evaluate treatment effects.",
    "D16": "Observational studies examine associations without randomly assigning experimental treatments.",
    "D17": "Peer review involves independent experts evaluating the quality and methodology of research manuscripts.",
    "D18": "Statistical significance does not necessarily imply practical or clinical importance.",
    "D19": "Vector databases retrieve semantically similar content by comparing numerical embedding representations.",
    "D20": "Retrieval-augmented generation supplies relevant external documents to a language model before generating an answer.",
}


QUERIES = [
    ("Q01", "How do photovoltaic cells produce electricity?", ["D01"]),
    ("Q02", "What happens to solar panel performance when temperature increases?", ["D02"]),
    ("Q03", "Technologies that convert renewable natural resources into electricity", ["D01", "D04"]),
    ("Q04", "How can electrical energy be stored chemically?", ["D03"]),
    ("Q05", "Learning from examples with known target labels", ["D05"]),
    ("Q06", "Discovering groups in unlabelled datasets", ["D06"]),
    ("Q07", "Evaluation metrics involving positive prediction correctness and detection completeness", ["D07", "D08", "D09"]),
    ("Q08", "How is the harmonic mean of classification precision and recall calculated?", ["D09"]),
    ("Q09", "Protecting confidential information through ciphertext", ["D10"]),
    ("Q10", "Preventing unauthorised account access using multiple identity checks", ["D11"]),
    ("Q11", "Fraudulent messages designed to steal confidential credentials", ["D12"]),
    ("Q12", "Improving the speed of database searches", ["D14"]),
    ("Q13", "Experimental and observational approaches to medical research", ["D15", "D16"]),
    ("Q14", "Does a statistically significant finding necessarily have clinical value?", ["D18"]),
    ("Q15", "Finding relevant external information using embeddings for language model generation", ["D19", "D20"]),
]


def validate_dataset():

    if len(PASSAGES) != 20 or len(QUERIES) != 15:
        raise ValueError("Unexpected benchmark size.")

    if len({query[0] for query in QUERIES}) != len(QUERIES):
        raise ValueError("Duplicate query identifiers.")

    for query_id, text, relevant in QUERIES:

        if not text.strip() or not relevant:
            raise ValueError(f"Invalid query: {query_id}")

        if len(relevant) != len(set(relevant)):
            raise ValueError(f"Duplicate relevance labels: {query_id}")

        if not set(relevant).issubset(PASSAGES):
            raise ValueError(f"Unknown relevant passage: {query_id}")


def calculate_metrics(ranked_ids, relevant_ids, k):

    selected = ranked_ids[:k]

    relevant = set(relevant_ids)

    if not relevant or k <= 0:
        raise ValueError("Invalid metric inputs.")

    if len(selected) != len(set(selected)):
        raise ValueError("Duplicate retrieved identifiers.")

    hits = len(set(selected) & relevant)

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, identifier in enumerate(selected, start=1)
            if identifier in relevant
        ),
        0.0,
    )

    return {
        "precision": hits / k,
        "recall": hits / len(relevant),
        "reciprocal_rank": reciprocal_rank,
        "hit_rate": float(hits > 0),
    }


def main():

    validate_dataset()

    print("=" * 75)
    print("ATLAS AI - SEMANTIC RETRIEVAL BENCHMARK")
    print("=" * 75)

    engine = EmbeddingEngine()

    identifiers = list(PASSAGES)

    dataset_hash = hashlib.sha256(
        json.dumps(
            {"passages": PASSAGES, "queries": QUERIES},
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    print("Embedding model:", engine.model_name)
    print("Dimensions:", engine.dimensions)
    print("Passages:", len(PASSAGES))
    print("Queries:", len(QUERIES))
    print("Dataset SHA256:", dataset_hash)

    started = perf_counter()

    engine.load_model()

    model_load_seconds = perf_counter() - started

    started = perf_counter()

    vectors, _ = engine.embed_texts(
        list(PASSAGES.values())
    )

    index = faiss.IndexFlatIP(engine.dimensions)

    index.add(
        np.ascontiguousarray(vectors, dtype=np.float32)
    )

    build_seconds = perf_counter() - started

    print(f"Model loading: {model_load_seconds:.4f}s")
    print(f"Index construction: {build_seconds:.4f}s")
    print("Indexed passages:", index.ntotal)

    engine.embed_query("Retrieval benchmark warmup.")

    results = []

    for query_id, query, relevant in QUERIES:

        started = perf_counter()

        query_vector = engine.embed_query(query)

        scores, positions = index.search(
            query_vector,
            max(CUTOFFS),
        )

        duration = perf_counter() - started

        ranked = [
            identifiers[int(position)]
            for position in positions[0]
            if 0 <= position < len(identifiers)
        ]

        if len(ranked) != max(CUTOFFS):
            raise RuntimeError("Incomplete search results.")

        metrics = {
            str(k): calculate_metrics(ranked, relevant, k)
            for k in CUTOFFS
        }

        results.append({
            "query_id": query_id,
            "query": query,
            "relevant_ids": relevant,
            "retrieved_ids": ranked,
            "similarity_scores": [
                float(score) for score in scores[0]
            ],
            "duration_seconds": duration,
            "metrics": metrics,
        })

        print(
            query_id,
            "| Relevant:", relevant,
            "| Retrieved:", ranked,
            "| Recall@5:",
            f'{metrics["5"]["recall"]:.2f}',
        )

    summary = {}

    for k in CUTOFFS:

        summary[str(k)] = {
            metric: statistics.mean(
                result["metrics"][str(k)][metric]
                for result in results
            )
            for metric in (
                "precision",
                "recall",
                "reciprocal_rank",
                "hit_rate",
            )
        }

    latency = [
        result["duration_seconds"]
        for result in results
    ]

    report = {
        "experiment": "controlled_semantic_retrieval",
        "dataset_sha256": dataset_hash,
        "embedding_model": engine.model_name,
        "embedding_dimensions": engine.dimensions,
        "index_type": "FAISS IndexFlatIP",
        "minimum_similarity_filter": None,
        "passage_count": len(PASSAGES),
        "query_count": len(QUERIES),
        "summary": summary,
        "execution": {
            "model_load_seconds": model_load_seconds,
            "index_build_seconds": build_seconds,
            "mean_query_seconds": statistics.mean(latency),
            "median_query_seconds": statistics.median(latency),
            "maximum_query_seconds": max(latency),
        },
        "predictions": results,
        "limitations": [
            "Small synthetic corpus with manually assigned relevance labels.",
            "Relevance annotations are not independently reviewed.",
            "Benchmark uses the existing embedding engine and an isolated FAISS index.",
            "Document ingestion, persistent storage and API overhead are not measured.",
            "Embedding model revision and weight hashes are not recorded.",
            "No minimum similarity threshold is applied.",
            "Every query has at least one labelled relevant passage.",
        ],
        "production_index_modified": False,
        "production_document_library_modified": False,
    }

    print()
    print("=" * 75)
    print("RETRIEVAL BENCHMARK RESULTS")
    print("=" * 75)

    for k, metrics in summary.items():

        print(f"\nTOP-{k}")

        print(f'Precision@{k}: {metrics["precision"]:.4f}')
        print(f'Recall@{k}: {metrics["recall"]:.4f}')
        print(f'MRR@{k}: {metrics["reciprocal_rank"]:.4f}')
        print(f'Hit Rate@{k}: {metrics["hit_rate"]:.4f}')

    print(
        "\nMean query latency:",
        f"{statistics.mean(latency) * 1000:.2f} ms",
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    path = RESULTS_DIR / f"retrieval_evaluation_{timestamp}.json"

    with path.open("x", encoding="utf-8") as destination:

        json.dump(
            report,
            destination,
            indent=2,
            allow_nan=False,
        )

    print("Production index modified: False")
    print("Document library modified: False")
    print("Report saved:", path)
    print("=" * 75)


if __name__ == "__main__":
    main()
