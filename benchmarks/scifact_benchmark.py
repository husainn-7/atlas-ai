
"""External scientific evidence benchmarking for ATLAS AI."""

import argparse
import json
import time

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.validate_scifact_tokens import (
    load_dataset,
    validate_cases,
)

from benchmarks.schemas import BenchmarkCaseResult
from benchmarks.model_provenance import collect_model_provenance

from benchmarks.metrics import (
    calculate_summary,
    confusion_matrix,
    analyse_errors,
)

from benchmarks.nli_benchmark import (
    environment_metadata,
    print_matrix,
)

from evidence.nli import NLIEngine

from evidence.nli_config import (
    NLI_MODEL_NAME,
    NLI_MAX_SEQUENCE_LENGTH,
)


RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "results"
)

MINIMUM_CONFIDENCE = 0.80

MINIMUM_MARGIN = 0.15

EXPECTED_CASE_COUNT = 338

EXPECTED_LABELS = {
    "entailment": 216,
    "contradiction": 122,
}


class SciFactBenchmarkError(RuntimeError):
    """Raised when external benchmarking cannot continue."""


# =========================================
# SUPPORTED CLASS METRICS
# =========================================

def calculate_supported_metrics(summary):

    labels = (
        "entailment",
        "contradiction",
    )

    return {
        "labels": list(labels),

        "macro_precision": sum(
            summary.per_class[label].precision
            for label in labels
        ) / len(labels),

        "macro_recall": sum(
            summary.per_class[label].recall
            for label in labels
        ) / len(labels),

        "macro_f1": sum(
            summary.per_class[label].f1_score
            for label in labels
        ) / len(labels),
    }


# =========================================
# GROUP-WEIGHTED PERFORMANCE
# =========================================

def calculate_group_metrics(
    results,
    cases,
    grouping,
):

    if grouping not in {
        "claim",
        "document_pair",
    }:

        raise SciFactBenchmarkError(
            "Unsupported grouping method."
        )

    if not results or len(results) != len(cases):

        raise SciFactBenchmarkError(
            "Incomplete grouped evaluation data."
        )

    groups = defaultdict(list)

    for result, case in zip(
        results,
        cases,
        strict=True,
    ):

        if result.case_id != case.case_id:

            raise SciFactBenchmarkError(
                "Case identifier mismatch."
            )

        if grouping == "claim":

            key = case.claim_id

        else:

            key = (
                case.claim_id,
                case.document_id,
            )

        groups[key].append(result)

    group_accuracies = []

    group_coverages = []

    fully_correct_groups = 0

    for group in groups.values():

        correct = sum(
            result.raw_correct
            for result in group
        )

        accepted = sum(
            result.accepted
            for result in group
        )

        group_accuracies.append(
            correct / len(group)
        )

        group_coverages.append(
            accepted / len(group)
        )

        if correct == len(group):

            fully_correct_groups += 1

    total_groups = len(groups)

    return {
        "total_groups": total_groups,

        "group_weighted_raw_accuracy": (
            sum(group_accuracies)
            / total_groups
        ),

        "group_weighted_coverage": (
            sum(group_coverages)
            / total_groups
        ),

        "fully_correct_groups": (
            fully_correct_groups
        ),

        "fully_correct_group_rate": (
            fully_correct_groups
            / total_groups
        ),
    }


# =========================================
# DATASET VALIDATION
# =========================================

def validate_dataset(dataset):

    if len(dataset.cases) != EXPECTED_CASE_COUNT:

        raise SciFactBenchmarkError(
            "Unexpected external benchmark size."
        )

    if dataset.excluded_rationales != 0:

        raise SciFactBenchmarkError(
            "Unexpected dataset exclusions."
        )

    counts = Counter(
        case.expected_label
        for case in dataset.cases
    )

    if counts != EXPECTED_LABELS:

        raise SciFactBenchmarkError(
            "Unexpected class distribution."
        )

    text_pairs = {
        (case.premise, case.hypothesis)
        for case in dataset.cases
    }

    if len(text_pairs) != len(dataset.cases):

        raise SciFactBenchmarkError(
            "Repeated evidence text pairs."
        )


# =========================================
# BENCHMARK EXECUTION
# =========================================

def run_benchmark(
    dataset,
    engine=None,
    show_progress=True,
):

    validate_dataset(dataset)

    engine = (
        engine
        if engine is not None
        else NLIEngine(
            model_name=NLI_MODEL_NAME,
            minimum_confidence=MINIMUM_CONFIDENCE,
            minimum_margin=MINIMUM_MARGIN,
        )
    )

    if (
        engine.model_name != NLI_MODEL_NAME

        or engine.minimum_confidence
        != MINIMUM_CONFIDENCE

        or engine.minimum_margin
        != MINIMUM_MARGIN
    ):

        raise SciFactBenchmarkError(
            "Unexpected model configuration."
        )

    results = []

    started_at = time.perf_counter()

    try:

        load_started = time.perf_counter()

        engine.load_model()

        load_duration = (
            time.perf_counter() - load_started
        )

        if show_progress:

            print(
                f"Model loading: "
                f"{load_duration:.4f}s"
            )

            print("Labels:", engine.labels)

        # The separate tokenizer validation has
        # already passed for the complete dataset.
        # NLIEngine also validates sequence lengths
        # before each actual prediction.

        warmup_started = time.perf_counter()

        engine.classify(
            premise=(
                "The demonstration device has "
                "a green indicator light."
            ),
            hypothesis=(
                "The demonstration device contains "
                "a green indicator light."
            ),
        )

        warmup_duration = (
            time.perf_counter()
            - warmup_started
        )

        inference_started = time.perf_counter()

        for index, case in enumerate(
            dataset.cases,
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

                raise SciFactBenchmarkError(
                    "Prediction text mismatch."
                )

            accepted = (
                prediction.confidence
                >= MINIMUM_CONFIDENCE

                and prediction.margin
                >= MINIMUM_MARGIN

                and prediction.margin > 0.0
            )

            if prediction.accepted != accepted:

                raise SciFactBenchmarkError(
                    "Unexpected acceptance decision."
                )

            correct = (
                prediction.predicted_label
                == case.expected_label
            )

            results.append(
                BenchmarkCaseResult(
                    case_id=case.case_id,

                    # Compatibility fields required
                    # by the existing metrics schema.
                    # Not SciFact category annotations.
                    category="scientific_terminology",
                    difficulty="hard",
                    split="evaluation",

                    expected_label=case.expected_label,

                    predicted_label=(
                        prediction.predicted_label
                    ),

                    classification=(
                        prediction.classification
                    ),

                    confidence=prediction.confidence,

                    margin=prediction.margin,

                    accepted=prediction.accepted,

                    raw_correct=correct,

                    accepted_correct=(
                        prediction.accepted and correct
                    ),

                    duration_seconds=duration,
                )
            )

            if show_progress:

                if (
                    index % 25 == 0
                    or index == len(dataset.cases)
                ):

                    print(
                        f"Processed "
                        f"{index}/{len(dataset.cases)} "
                        f"cases"
                    )

        inference_duration = (
            time.perf_counter()
            - inference_started
        )

    finally:

        engine.unload_model()

    if len(results) != len(dataset.cases):

        raise SciFactBenchmarkError(
            "Incomplete external benchmark."
        )

    return {
        "results": results,

        "model_load_seconds": load_duration,

        "warmup_seconds": warmup_duration,

        "inference_loop_seconds": (
            inference_duration
        ),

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
    execution,
):

    results = execution["results"]

    if len(results) != len(dataset.cases):

        raise SciFactBenchmarkError(
            "Incomplete report predictions."
        )

    predictions = []

    for case, result in zip(
        dataset.cases,
        results,
        strict=True,
    ):

        if (
            result.case_id != case.case_id

            or result.expected_label
            != case.expected_label

            or result.split != "evaluation"
        ):

            raise SciFactBenchmarkError(
                "Prediction provenance mismatch."
            )

        record = result.model_dump(
            mode="json"
        )

        # Remove synthetic compatibility categories.
        record.pop("category")
        record.pop("difficulty")

        record.update({
            "claim_id": case.claim_id,

            "document_id": case.document_id,

            "rationale_index": (
                case.rationale_index
            ),

            "sentence_indices": (
                case.sentence_indices
            ),

            "original_label": (
                case.original_label
            ),
        })

        predictions.append(record)

    summary = calculate_summary(results)

    supported_metrics = (
        calculate_supported_metrics(summary)
    )

    errors = analyse_errors(results)

    # Synthetic categories are not meaningful
    # for the external dataset.
    errors.pop("errors_by_category", None)

    return {
        "report_schema_version": "1.0.0",

        "benchmark_name": "ATLAS AI SciFact NLI",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset": {
            "name": dataset.name,

            "source_split": dataset.source_split,

            "evaluation_unit": (
                dataset.evaluation_unit
            ),

            "adapter_version": (
                dataset.adapter_version
            ),

            "dataset_sha256": fingerprint,

            "archive_sha256": (
                dataset.archive_sha256
            ),

            "corpus_sha256": (
                dataset.corpus_sha256
            ),

            "claims_sha256": (
                dataset.claims_sha256
            ),

            "source_claims": (
                dataset.total_source_claims
            ),

            "annotated_claims": (
                dataset.claims_with_evidence
            ),

            "unannotated_claims": (
                dataset.claims_without_evidence
            ),

            "annotated_document_pairs": (
                dataset.annotated_document_pairs
            ),

            "evaluated_rationales": len(results),

            "excluded_rationales": (
                dataset.excluded_rationales
            ),
        },

        "model": {
            "name": NLI_MODEL_NAME,

            "device": "cpu",

            "maximum_sequence_length": (
                NLI_MAX_SEQUENCE_LENGTH
            ),

            "minimum_confidence": (
                MINIMUM_CONFIDENCE
            ),

            "minimum_margin": MINIMUM_MARGIN,

            "threshold_tuning_performed": False,
        },

        "environment": environment_metadata(),

        "model_provenance": collect_model_provenance(),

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

        "supported_class_metrics": (
            supported_metrics
        ),

        "claim_group_metrics": (
            calculate_group_metrics(
                results,
                dataset.cases,
                "claim",
            )
        ),

        "document_pair_group_metrics": (
            calculate_group_metrics(
                results,
                dataset.cases,
                "document_pair",
            )
        ),

        "majority_class_baseline": (
            max(EXPECTED_LABELS.values())
            / len(dataset.cases)
        ),

        "raw_confusion_matrix": (
            confusion_matrix(results)
        ),

        "selective_confusion_matrix": (
            confusion_matrix(
                results,
                selective=True,
            )
        ),

        "error_analysis": errors,

        "predictions": predictions,

        "independent_factual_verification": False,

        "limitations": [
            "Official SciFact development annotations.",

            "Gold evidence rationales are supplied.",

            "Retrieval performance is not evaluated.",

            "No neutral ground-truth cases are included.",

            "Neutral predictions remain permitted.",

            "Supported-class macro metrics average "
            "entailment and contradiction only.",

            "Three-class macro metrics assign zero "
            "to the unsupported neutral class.",

            "Multiple rationales share claim and "
            "document provenance.",

            "Group-weighted metrics are not official "
            "SciFact claim-verification scores.",

            "Model training-data overlap is unknown.",

            "Model provenance fingerprints selected local assets.",

            "Confidence is not a calibrated "
            "probability of scientific truth.",
        ],
    }


# =========================================
# REPORT STORAGE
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
        / f"scifact_evaluation_{timestamp}.json"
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
# TERMINAL REPORT
# =========================================

def print_report(report):

    summary = report["summary"]

    supported = report[
        "supported_class_metrics"
    ]

    print()
    print("=" * 75)
    print("ATLAS AI - SCIFACT EXTERNAL BENCHMARK")
    print("=" * 75)

    print("Model:", report["model"]["name"])

    print("Total rationale cases:", summary["total_cases"])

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
        f"Majority-class baseline: "
        f"{report['majority_class_baseline']:.2%}"
    )

    print("\nSUPPORTED-CLASS MACRO METRICS")

    print(
        f"Macro precision: "
        f"{supported['macro_precision']:.4f}"
    )

    print(
        f"Macro recall: "
        f"{supported['macro_recall']:.4f}"
    )

    print(
        f"Macro F1: "
        f"{supported['macro_f1']:.4f}"
    )

    print(
        f"Three-class macro F1: "
        f"{summary['macro_f1']:.4f}"
    )

    print("\nPER-CLASS METRICS")

    for label, metrics in (
        summary["per_class"].items()
    ):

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

    print("\nGROUP-WEIGHTED METRICS")

    for name in [
        "claim_group_metrics",
        "document_pair_group_metrics",
    ]:

        metrics = report[name]

        print("\n", name)

        print(
            "Groups:",
            metrics["total_groups"],
        )

        print(
            f"Group-weighted accuracy: "
            f"{metrics['group_weighted_raw_accuracy']:.2%}"
        )

        print(
            f"Group-weighted coverage: "
            f"{metrics['group_weighted_coverage']:.2%}"
        )

        print(
            f"Fully correct groups: "
            f"{metrics['fully_correct_groups']}"
        )

        print(
            f"Fully correct group rate: "
            f"{metrics['fully_correct_group_rate']:.2%}"
        )

    print("\nLATENCY")

    for name, value in (
        summary["latency"].items()
    ):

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

    print("\nEXECUTION")

    for name, value in (
        report["execution"].items()
    ):

        print(f"{name}: {value}")

    print("\nThreshold tuning performed: False")

    print("Independent factual verification: False")

    print("=" * 75)


# =========================================
# COMMAND-LINE INTERFACE
# =========================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate ATLAS NLI against official "
            "SciFact gold evidence rationales."
        )
    )

    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Confirm external benchmark execution.",
    )

    args = parser.parse_args()

    if not args.confirm:

        parser.error(
            "Execution requires --confirm."
        )

    dataset, fingerprint = load_dataset()

    validate_dataset(dataset)

    # Recheck token compatibility before inference.

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        NLI_MODEL_NAME,
        local_files_only=True,
        trust_remote_code=False,
        revision="b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",
    )

    compatibility = validate_cases(
        dataset,
        tokenizer,
    )

    if (
        len(compatibility["compatible"])
        != EXPECTED_CASE_COUNT

        or compatibility["oversized"]

        or compatibility["invalid_text"]
    ):

        raise SciFactBenchmarkError(
            "Token compatibility validation failed."
        )

    del tokenizer

    print("=" * 75)
    print("ATLAS AI - SCIFACT BENCHMARK RUNNER")
    print("=" * 75)

    print("Dataset SHA256:", fingerprint)

    print("Cases:", len(dataset.cases))

    print("Model:", NLI_MODEL_NAME)

    print("Confidence threshold:", MINIMUM_CONFIDENCE)

    print("Margin threshold:", MINIMUM_MARGIN)

    print("Token validation: PASSED")

    execution = run_benchmark(dataset)

    report = build_report(
        dataset,
        fingerprint,
        execution,
    )

    path = save_report(report)

    print_report(report)

    print("\nReport saved:", path)


if __name__ == "__main__":

    main()
