
"""Evaluate CiteCheck on the frozen synthetic NLI dataset."""

import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

from sentence_transformers import CrossEncoder

from benchmarks.nli_benchmark import load_dataset

from benchmarks.citecheck_candidate import (
    MODEL_NAME,
    MODEL_REVISION,
    MAX_SEQUENCE_LENGTH,
    MINIMUM_CONFIDENCE,
    MINIMUM_MARGIN,
    collect_provenance,
    validate_model,
    count_tokens,
    predict,
)

from benchmarks.schemas import BenchmarkCaseResult

from benchmarks.metrics import (
    calculate_summary,
    calculate_category_metrics,
    calculate_difficulty_metrics,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parent

RESULTS_DIR = ROOT / "results"

DATASET_PATH = (
    ROOT / "datasets" / "nli_benchmark.json"
)

EXPECTED_DATASET_SHA256 = (
    "d57e9c0627f319952530097c9af3584cf1d98e70d4fbb144a35f73ae80f061da"
)

EXPECTED_CASES = 98


def main():

    torch.set_num_threads(2)

    print("=" * 75)
    print("ATLAS AI - CITECHECK GENERALISATION")
    print("=" * 75)

    fingerprint = hashlib.sha256(
        DATASET_PATH.read_bytes()
    ).hexdigest()

    if fingerprint != EXPECTED_DATASET_SHA256:

        raise RuntimeError(
            "Synthetic dataset fingerprint mismatch."
        )

    loaded = load_dataset()

    dataset = (
        loaded[0]
        if isinstance(loaded, tuple)
        else loaded
    )

    cases = [
        case
        for case in dataset.cases
        if case.split == "evaluation"
    ]

    if len(cases) != EXPECTED_CASES:

        raise RuntimeError(
            "Unexpected evaluation case count."
        )

    provenance = collect_provenance()

    print("Model:", MODEL_NAME)
    print("Revision:", MODEL_REVISION)
    print("Dataset SHA256:", fingerprint)
    print("Evaluation cases:", len(cases))
    print("Confidence:", MINIMUM_CONFIDENCE)
    print("Margin:", MINIMUM_MARGIN)

    print("\nLoading model...", flush=True)

    start = perf_counter()

    model = CrossEncoder(
        MODEL_NAME,
        revision="cf2566668b5d6535252a6663f0ac0324700c074e",
        device="cpu",
        max_length=MAX_SEQUENCE_LENGTH,
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={
            "use_safetensors": True,
            "low_cpu_mem_usage": True,
        },
    )

    load_seconds = perf_counter() - start

    results = []
    predictions = []

    try:

        labels = validate_model(model)

        print("Labels:", labels)

        lengths = {}

        for case in cases:

            length = count_tokens(
                model,
                case.premise,
                case.hypothesis,
            )

            if length > MAX_SEQUENCE_LENGTH:

                raise RuntimeError(
                    f"Oversized input: {case.case_id}"
                )

            lengths[case.case_id] = length

        print("Token validation: PASSED")

        print(
            "Maximum tokens:",
            max(lengths.values()),
        )

        predict(
            model,
            "The device measures temperature.",
            "The device measures temperature.",
        )

        loop_start = perf_counter()

        for index, case in enumerate(cases, start=1):

            start = perf_counter()

            output = predict(
                model,
                case.premise,
                case.hypothesis,
            )

            duration = perf_counter() - start

            correct = (
                output["predicted_label"]
                == case.expected_label
            )

            result = BenchmarkCaseResult(
                case_id=case.case_id,
                category=case.category,
                difficulty=case.difficulty,
                split=case.split,
                expected_label=case.expected_label,
                predicted_label=output["predicted_label"],
                classification=output["classification"],
                confidence=output["confidence"],
                margin=output["margin"],
                accepted=output["accepted"],
                raw_correct=correct,
                accepted_correct=(
                    correct and output["accepted"]
                ),
                duration_seconds=duration,
            )

            results.append(result)

            record = result.model_dump(mode="json")

            record["probabilities"] = (
                output["probabilities"]
            )

            record["tokens"] = lengths[case.case_id]

            predictions.append(record)

            if index % 10 == 0 or index == len(cases):

                print(
                    f"Processed {index}/{len(cases)}",
                    flush=True,
                )

        inference_seconds = (
            perf_counter() - loop_start
        )

    finally:

        del model

    summary = calculate_summary(results)

    categories = calculate_category_metrics(
        results
    )

    difficulties = calculate_difficulty_metrics(
        results
    )

    def serialise(value):

        if hasattr(value, "model_dump"):

            return value.model_dump(mode="json")

        if isinstance(value, dict):

            return {
                key: serialise(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):

            return [
                serialise(item)
                for item in value
            ]

        return value

    report = {
        "experiment": "citecheck_generalisation",
        "dataset_sha256": fingerprint,
        "model_provenance": provenance,
        "confidence_threshold": MINIMUM_CONFIDENCE,
        "margin_threshold": MINIMUM_MARGIN,
        "summary": summary.model_dump(mode="json"),
        "category_metrics": serialise(categories),
        "difficulty_metrics": serialise(difficulties),
        "raw_confusion_matrix": confusion_matrix(
            results
        ),
        "selective_confusion_matrix": confusion_matrix(
            results,
            selective=True,
        ),
        "execution": {
            "device": "cpu",
            "batch_size": 1,
            "torch_num_threads": 2,
            "model_load_seconds": load_seconds,
            "inference_seconds": inference_seconds,
        },
        "predictions": predictions,
        "limitations": [
            "Synthetic dataset is not independently reviewed.",
            "Evaluation cases were examined previously.",
            "Model training-data overlap is unknown.",
            "Results do not establish factual verification.",
        ],
        "threshold_tuning_performed": False,
        "production_model_modified": False,
    }

    print()
    print("=" * 75)
    print("CITECHECK GENERALISATION RESULTS")
    print("=" * 75)

    print(
        json.dumps(
            report["summary"],
            indent=2,
            allow_nan=False,
        )
    )

    print("\nCATEGORY METRICS")

    print(
        json.dumps(
            report["category_metrics"],
            indent=2,
            allow_nan=False,
        )
    )

    print("\nRAW CONFUSION MATRIX")

    print(
        report["raw_confusion_matrix"]
    )

    print("\nSELECTIVE CONFUSION MATRIX")

    print(
        report["selective_confusion_matrix"]
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    path = (
        RESULTS_DIR
        / f"citecheck_generalisation_{timestamp}.json"
    )

    with path.open(
        "x",
        encoding="utf-8",
    ) as destination:

        json.dump(
            report,
            destination,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print()
    print("Report saved:", path)
    print("Production model modified: False")
    print("Threshold tuning performed: False")
    print("=" * 75)


if __name__ == "__main__":

    main()
