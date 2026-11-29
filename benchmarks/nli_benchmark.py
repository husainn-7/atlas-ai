
"""Reproducible local NLI benchmarking for ATLAS AI."""

import argparse
import hashlib
import json
import math
import platform
import time

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from benchmarks.schemas import (
    BenchmarkDataset,
    BenchmarkCaseResult,
)

from benchmarks.metrics import (
    calculate_summary,
    calculate_category_metrics,
    calculate_difficulty_metrics,
    confusion_matrix,
    analyse_errors,
)

from evidence.nli import NLIEngine

from evidence.nli_config import (
    NLI_MODEL_NAME,
    NLI_MINIMUM_CONFIDENCE,
    NLI_MINIMUM_MARGIN,
)


BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR
    / "datasets"
    / "nli_benchmark.json"
)

RESULTS_DIR = BASE_DIR / "results"

EXPECTED_DATASET_SHA256 = (
    "d57e9c0627f319952530097c9af3584cf"
    "1d98e70d4fbb144a35f73ae80f061da"
)

MAX_DATASET_BYTES = 10 * 1024 * 1024


class BenchmarkExecutionError(RuntimeError):
    """Raised when benchmark execution cannot continue."""


# =========================================
# DATASET LOADING
# =========================================

def load_dataset(path=DATASET_PATH):

    path = Path(path)

    with path.open("rb") as source:

        content = source.read(
            MAX_DATASET_BYTES + 1
        )

    if len(content) > MAX_DATASET_BYTES:

        raise BenchmarkExecutionError(
            "Benchmark dataset exceeds the size limit."
        )

    fingerprint = hashlib.sha256(
        content
    ).hexdigest()

    if fingerprint != EXPECTED_DATASET_SHA256:

        raise BenchmarkExecutionError(
            "Dataset fingerprint mismatch. "
            "The benchmark dataset has changed."
        )

    dataset = BenchmarkDataset.model_validate_json(
        content,
        strict=True,
    )

    return dataset, fingerprint


# =========================================
# THRESHOLD VALIDATION
# =========================================

def validate_threshold(value):

    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):

        raise BenchmarkExecutionError(
            "Thresholds must be between zero and one."
        )

    return float(value)


# =========================================
# ENVIRONMENT METADATA
# =========================================

def environment_metadata():

    dependencies = {}

    for package in [
        "torch",
        "transformers",
        "sentence-transformers",
        "huggingface-hub",
        "safetensors",
        "numpy",
        "pydantic",
    ]:

        dependencies[package] = version(package)

    return {
        "python_version": platform.python_version(),
        "operating_system": platform.system(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "device": "cpu",
        "dependencies": dependencies,
    }


# =========================================
# BENCHMARK EXECUTION
# =========================================

def run_benchmark(
    dataset,
    split,
    minimum_confidence=NLI_MINIMUM_CONFIDENCE,
    minimum_margin=NLI_MINIMUM_MARGIN,
    engine=None,
    show_progress=True,
):

    if not isinstance(dataset, BenchmarkDataset):

        raise BenchmarkExecutionError(
            "Expected a validated benchmark dataset."
        )

    if split not in {
        "calibration",
        "evaluation",
    }:

        raise BenchmarkExecutionError(
            "Invalid benchmark split."
        )

    minimum_confidence = validate_threshold(
        minimum_confidence
    )

    minimum_margin = validate_threshold(
        minimum_margin
    )

    cases = [
        case
        for case in dataset.cases
        if case.split == split
    ]

    if not cases:

        raise BenchmarkExecutionError(
            "The selected split contains no cases."
        )

    engine = (
        engine
        if engine is not None
        else NLIEngine(
            minimum_confidence=minimum_confidence,
            minimum_margin=minimum_margin,
        )
    )

    if (
        engine.minimum_confidence != minimum_confidence
        or engine.minimum_margin != minimum_margin
    ):

        raise BenchmarkExecutionError(
            "Engine thresholds do not match "
            "the benchmark configuration."
        )

    results = []

    load_duration = 0.0

    warmup_duration = 0.0

    inference_duration = 0.0

    started_at = time.perf_counter()

    try:

        # Load the model once.

        load_started = time.perf_counter()

        engine.load_model()

        load_duration = (
            time.perf_counter()
            - load_started
        )

        if show_progress:

            print(
                f"Model loading: "
                f"{load_duration:.4f}s"
            )

            print("Labels:", engine.labels)

        # Warm up using an unrelated example.
        # This example is excluded from all metrics.

        warmup_started = time.perf_counter()

        engine.classify(
            premise=(
                "The demonstration device contains "
                "a blue indicator light."
            ),

            hypothesis=(
                "The demonstration device has "
                "a blue indicator light."
            ),
        )

        warmup_duration = (
            time.perf_counter()
            - warmup_started
        )

        if show_progress:

            print(
                f"Warm-up: "
                f"{warmup_duration:.4f}s"
            )

        inference_started = time.perf_counter()

        for index, case in enumerate(
            cases,
            start=1,
        ):

            case_started = time.perf_counter()

            prediction = engine.classify(
                premise=case.premise,

                hypothesis=case.hypothesis,
            )

            duration = (
                time.perf_counter()
                - case_started
            )

            if (
                prediction.pair.premise
                != case.premise

                or prediction.pair.hypothesis
                != case.hypothesis
            ):

                raise BenchmarkExecutionError(
                    "Prediction text does not match "
                    "the benchmark case."
                )

            expected_acceptance = (
                prediction.confidence
                >= minimum_confidence

                and prediction.margin
                >= minimum_margin

                and prediction.margin > 0.0
            )

            if prediction.accepted != expected_acceptance:

                raise BenchmarkExecutionError(
                    "Prediction acceptance does not "
                    "match the configured thresholds."
                )

            raw_correct = (
                prediction.predicted_label
                == case.expected_label
            )

            result = BenchmarkCaseResult(
                case_id=case.case_id,

                category=case.category,

                difficulty=case.difficulty,

                split=case.split,

                expected_label=case.expected_label,

                predicted_label=prediction.predicted_label,

                classification=prediction.classification,

                confidence=prediction.confidence,

                margin=prediction.margin,

                accepted=prediction.accepted,

                raw_correct=raw_correct,

                accepted_correct=(
                    prediction.accepted
                    and raw_correct
                ),

                duration_seconds=duration,
            )

            results.append(result)

            if show_progress:

                if (
                    index % 10 == 0
                    or index == len(cases)
                ):

                    print(
                        f"Processed "
                        f"{index}/{len(cases)} cases"
                    )

        inference_duration = (
            time.perf_counter()
            - inference_started
        )

    finally:

        engine.unload_model()

    if len(results) != len(cases):

        raise BenchmarkExecutionError(
            "Incomplete benchmark execution."
        )

    return {
        "results": results,

        "model_name": engine.model_name,

        "minimum_confidence": minimum_confidence,

        "minimum_margin": minimum_margin,

        "model_load_seconds": load_duration,

        "warmup_seconds": warmup_duration,

        "inference_loop_seconds": inference_duration,

        "total_execution_seconds": (
            time.perf_counter()
            - started_at
        ),
    }


# =========================================
# REPORT CONSTRUCTION
# =========================================

def build_report(
    dataset,
    fingerprint,
    split,
    execution,
):

    results = execution["results"]

    if not results:

        raise BenchmarkExecutionError(
            "No benchmark results are available."
        )

    expected_ids = [
        case.case_id
        for case in dataset.cases
        if case.split == split
    ]

    actual_ids = [
        result.case_id
        for result in results
    ]

    if actual_ids != expected_ids:

        raise BenchmarkExecutionError(
            "Benchmark results do not match "
            "the selected dataset split."
        )

    selected_cases = [
        case
        for case in dataset.cases
        if case.split == split
    ]

    for case, result in zip(
        selected_cases,
        results,
        strict=True,
    ):

        if (
            result.split != split
            or result.expected_label != case.expected_label
            or result.category != case.category
            or result.difficulty != case.difficulty
        ):

            raise BenchmarkExecutionError(
                "Benchmark result metadata mismatch."
            )

    summary = calculate_summary(results)

    categories = calculate_category_metrics(
        results
    )

    difficulties = calculate_difficulty_metrics(
        results
    )

    return {
        "report_schema_version": "1.0.0",

        "benchmark_name": dataset.name,

        "dataset_version": dataset.version,

        "dataset_sha256": fingerprint,

        "dataset_source": dataset.source,

        "independently_reviewed": (
            dataset.independently_reviewed
        ),

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "split": split,

        "model": {
            "name": execution["model_name"],
            "device": "cpu",
            "minimum_confidence": (
                execution["minimum_confidence"]
            ),
            "minimum_margin": (
                execution["minimum_margin"]
            ),
        },

        "environment": environment_metadata(),

        "execution": {
            "batch_size": 1,

            "warmup_cases": 1,

            "model_load_seconds": (
                execution["model_load_seconds"]
            ),

            "warmup_seconds": (
                execution["warmup_seconds"]
            ),

            "inference_loop_seconds": (
                execution["inference_loop_seconds"]
            ),

            "total_execution_seconds": (
                execution["total_execution_seconds"]
            ),
        },

        "summary": summary.model_dump(
            mode="json"
        ),

        "raw_confusion_matrix": confusion_matrix(
            results,
            selective=False,
        ),

        "selective_confusion_matrix": confusion_matrix(
            results,
            selective=True,
        ),

        "category_metrics": {
            category: metrics.model_dump(
                mode="json"
            )

            for category, metrics
            in categories.items()
        },

        "difficulty_metrics": {
            difficulty: metrics.model_dump(
                mode="json"
            )

            for difficulty, metrics
            in difficulties.items()
        },

        "error_analysis": analyse_errors(
            results
        ),

        "predictions": [
            result.model_dump(
                mode="json"
            )

            for result in results
        ],

        "limitations": [
            "Synthetic English-language dataset.",

            "Dataset labels have not been "
            "independently reviewed.",

            "Confidence scores are not calibrated "
            "probabilities of factual correctness.",

            "Raw macro metrics include all predictions "
            "before abstention.",

            "Absent classes use zero-valued undefined "
            "precision and recall metrics.",

            "Latency measurements include single-pair "
            "engine processing overhead.",

            "This benchmark evaluates textual inference, "
            "not independent factual verification.",

            "Model revision and weight fingerprints "
            "are not recorded in this report.",
        ],
    }


# =========================================
# PERSISTENT REPORT STORAGE
# =========================================

def save_report(report):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    path = (
        RESULTS_DIR
        / f"nli_{report['split']}_{timestamp}.json"
    )

    content = json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"

    with path.open(
        "x",
        encoding="utf-8",
    ) as output:

        output.write(content)

    return path


# =========================================
# TERMINAL REPORTING
# =========================================

def print_matrix(matrix):

    labels = list(
        next(iter(matrix.values()))
    )

    print(
        f"{'Expected':<16}"
        + "".join(
            f"{label:>15}"
            for label in labels
        )
    )

    for expected, row in matrix.items():

        print(
            f"{expected:<16}"
            + "".join(
                f"{row[label]:>15}"
                for label in labels
            )
        )


def print_report(report):

    summary = report["summary"]

    print()
    print("=" * 75)
    print("ATLAS AI - SCIENTIFIC NLI BENCHMARK RESULTS")
    print("=" * 75)

    print("Dataset:", report["benchmark_name"])
    print("Split:", report["split"])
    print("Model:", report["model"]["name"])

    print(
        "Confidence threshold:",
        report["model"]["minimum_confidence"],
    )

    print(
        "Margin threshold:",
        report["model"]["minimum_margin"],
    )

    print("Total cases:", summary["total_cases"])

    print(
        "Raw correct:",
        summary["raw_correct_predictions"],
    )

    print(
        f"Raw accuracy: "
        f"{summary['raw_accuracy']:.2%}"
    )

    selective = summary["selective_accuracy"]

    print(
        "Selective accuracy:",
        f"{selective:.2%}"
        if selective is not None
        else "Undefined",
    )

    print(
        f"Coverage: "
        f"{summary['coverage']:.2%}"
    )

    print(
        f"Abstention rate: "
        f"{summary['abstention_rate']:.2%}"
    )

    print(
        f"Macro precision: "
        f"{summary['macro_precision']:.4f}"
    )

    print(
        f"Macro recall: "
        f"{summary['macro_recall']:.4f}"
    )

    print(
        f"Macro F1: "
        f"{summary['macro_f1']:.4f}"
    )

    print("\nPER-CLASS METRICS")

    for label, metrics in summary["per_class"].items():

        print(
            f"{label:<16}"
            f"Precision={metrics['precision']:.4f} "
            f"Recall={metrics['recall']:.4f} "
            f"F1={metrics['f1_score']:.4f} "
            f"Support={metrics['support']}"
        )

    print("\nRAW CONFUSION MATRIX")

    print_matrix(
        report["raw_confusion_matrix"]
    )

    print("\nSELECTIVE CONFUSION MATRIX")

    print_matrix(
        report["selective_confusion_matrix"]
    )

    print("\nCATEGORY PERFORMANCE")

    for category, metrics in (
        report["category_metrics"].items()
    ):

        print(
            f"{category:<26}"
            f"Accuracy={metrics['raw_accuracy']:.2%} "
            f"Coverage={metrics['coverage']:.2%} "
            f"Cases={metrics['total_cases']}"
        )

    print("\nLATENCY")

    latency = summary["latency"]

    for name, value in latency.items():

        print(
            f"{name:<24}"
            f"{value * 1000:.3f} ms"
        )

    print("\nERROR ANALYSIS")

    errors = report["error_analysis"]

    print(
        "Raw errors:",
        errors["total_raw_errors"],
    )

    print(
        "Accepted errors:",
        errors["accepted_errors"],
    )

    print(
        "Correct but rejected:",
        errors["correct_but_rejected"],
    )

    print(
        "Incorrect case IDs:",
        errors["incorrect_case_ids"],
    )

    print("\nIndependent factual verification: False")

    print("=" * 75)


# =========================================
# COMMAND-LINE INTERFACE
# =========================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run the local ATLAS AI NLI benchmark."
        )
    )

    parser.add_argument(
        "--split",
        choices=[
            "calibration",
            "evaluation",
        ],
        required=True,
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=NLI_MINIMUM_CONFIDENCE,
    )

    parser.add_argument(
        "--margin",
        type=float,
        default=NLI_MINIMUM_MARGIN,
    )

    parser.add_argument(
        "--confirm-evaluation",
        action="store_true",
        help=(
            "Confirm that calibration thresholds "
            "have been frozen."
        ),
    )

    args = parser.parse_args()

    if (
        args.split == "evaluation"
        and not args.confirm_evaluation
    ):

        parser.error(
            "Final evaluation requires "
            "--confirm-evaluation."
        )

    confidence = validate_threshold(
        args.confidence
    )

    margin = validate_threshold(
        args.margin
    )

    dataset, fingerprint = load_dataset()

    print("=" * 65)
    print("ATLAS AI - NLI BENCHMARK RUNNER")
    print("=" * 65)

    print("Model:", NLI_MODEL_NAME)
    print("Split:", args.split)
    print("Dataset SHA256:", fingerprint)
    print("Confidence threshold:", confidence)
    print("Margin threshold:", margin)

    execution = run_benchmark(
        dataset=dataset,
        split=args.split,
        minimum_confidence=confidence,
        minimum_margin=margin,
    )

    report = build_report(
        dataset=dataset,
        fingerprint=fingerprint,
        split=args.split,
        execution=execution,
    )

    path = save_report(report)

    print_report(report)

    print("\nReport saved:", path)


if __name__ == "__main__":

    main()
