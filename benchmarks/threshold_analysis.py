
"""Calibration-only NLI threshold analysis for ATLAS AI."""

import argparse
import hashlib
import json
import math

from datetime import datetime, timezone
from pathlib import Path

from benchmarks.schemas import BenchmarkCaseResult

from benchmarks.metrics import calculate_summary

from benchmarks.nli_benchmark import (
    EXPECTED_DATASET_SHA256,
    RESULTS_DIR,
    load_dataset,
)

from evidence.nli_config import NLI_MODEL_NAME


CONFIDENCE_THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
]

MARGIN_THRESHOLDS = [
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
]

MAX_REPORT_BYTES = 10 * 1024 * 1024


class ThresholdAnalysisError(ValueError):
    """Raised when threshold analysis cannot continue."""


def validate_threshold(value):

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):

        raise ThresholdAnalysisError(
            "Invalid threshold."
        )

    return float(value)


def load_calibration_report(path):

    path = Path(path)

    with path.open("rb") as source:

        content = source.read(
            MAX_REPORT_BYTES + 1
        )

    if len(content) > MAX_REPORT_BYTES:

        raise ThresholdAnalysisError(
            "Calibration report exceeds size limit."
        )

    report = json.loads(content)

    if not isinstance(report, dict):

        raise ThresholdAnalysisError(
            "Invalid calibration report."
        )

    if report.get("split") != "calibration":

        raise ThresholdAnalysisError(
            "Only calibration reports may be "
            "used for threshold optimisation."
        )

    if (
        report.get("dataset_sha256")
        != EXPECTED_DATASET_SHA256
    ):

        raise ThresholdAnalysisError(
            "Dataset fingerprint mismatch."
        )

    model = report.get("model", {})

    if model.get("name") != NLI_MODEL_NAME:

        raise ThresholdAnalysisError(
            "Unexpected calibration model."
        )

    confidence = validate_threshold(
        model["minimum_confidence"]
    )

    margin = validate_threshold(
        model["minimum_margin"]
    )

    predictions = report.get("predictions")

    if not isinstance(predictions, list):

        raise ThresholdAnalysisError(
            "Missing calibration predictions."
        )

    results = [
        BenchmarkCaseResult.model_validate(
            prediction,
            strict=True,
        )

        for prediction in predictions
    ]

    dataset, fingerprint = load_dataset()

    cases = [
        case
        for case in dataset.cases
        if case.split == "calibration"
    ]

    if len(results) != len(cases):

        raise ThresholdAnalysisError(
            "Incomplete calibration predictions."
        )

    for case, result in zip(
        cases,
        results,
        strict=True,
    ):

        if (
            result.case_id != case.case_id
            or result.expected_label != case.expected_label
            or result.category != case.category
            or result.difficulty != case.difficulty
            or result.split != "calibration"
        ):

            raise ThresholdAnalysisError(
                "Calibration case metadata mismatch."
            )

        expected_acceptance = (
            result.confidence >= confidence
            and result.margin >= margin
            and result.margin > 0.0
        )

        if result.accepted != expected_acceptance:

            raise ThresholdAnalysisError(
                "Original acceptance decision mismatch."
            )

    summary = calculate_summary(results)

    if report.get("summary") != summary.model_dump(
        mode="json"
    ):

        raise ThresholdAnalysisError(
            "Original calibration summary mismatch."
        )

    return {
        "results": results,
        "dataset_sha256": fingerprint,
        "report_sha256": hashlib.sha256(
            content
        ).hexdigest(),
        "model_name": model["name"],
        "original_confidence": confidence,
        "original_margin": margin,
    }


def apply_thresholds(
    results,
    minimum_confidence,
    minimum_margin,
):

    minimum_confidence = validate_threshold(
        minimum_confidence
    )

    minimum_margin = validate_threshold(
        minimum_margin
    )

    updated = []

    for result in results:

        if result.split != "calibration":

            raise ThresholdAnalysisError(
                "Evaluation cases cannot be used "
                "for threshold optimisation."
            )

        accepted = (
            result.confidence >= minimum_confidence
            and result.margin >= minimum_margin
            and result.margin > 0.0
        )

        data = result.model_dump()

        data.update({
            "accepted": accepted,

            "classification": (
                result.predicted_label
                if accepted
                else "uncertain"
            ),

            "accepted_correct": (
                accepted and result.raw_correct
            ),
        })

        updated.append(
            BenchmarkCaseResult.model_validate(
                data,
                strict=True,
            )
        )

    return updated


def evaluate_thresholds(
    results,
    minimum_confidence,
    minimum_margin,
):

    updated = apply_thresholds(
        results,
        minimum_confidence,
        minimum_margin,
    )

    summary = calculate_summary(updated)

    accepted_errors = (
        summary.accepted_predictions
        - summary.accepted_correct_predictions
    )

    false_contradictions = sum(
        result.accepted
        and result.predicted_label == "contradiction"
        and result.expected_label != "contradiction"

        for result in updated
    )

    false_entailments = sum(
        result.accepted
        and result.predicted_label == "entailment"
        and result.expected_label != "entailment"

        for result in updated
    )

    return {
        "minimum_confidence": minimum_confidence,

        "minimum_margin": minimum_margin,

        "raw_accuracy": summary.raw_accuracy,

        "selective_accuracy": summary.selective_accuracy,

        "coverage": summary.coverage,

        "abstention_rate": summary.abstention_rate,

        "accepted_predictions": (
            summary.accepted_predictions
        ),

        "accepted_correct": (
            summary.accepted_correct_predictions
        ),

        "accepted_errors": accepted_errors,

        "false_contradictions": false_contradictions,

        "false_entailments": false_entailments,

        "correct_but_rejected": (
            summary.raw_correct_predictions
            - summary.accepted_correct_predictions
        ),
    }


def search_thresholds(results):

    candidates = []

    for confidence in CONFIDENCE_THRESHOLDS:

        for margin in MARGIN_THRESHOLDS:

            candidates.append(
                evaluate_thresholds(
                    results,
                    confidence,
                    margin,
                )
            )

    return candidates


def rank_candidates(
    candidates,
    minimum_coverage=0.70,
    minimum_accuracy=0.90,
):

    minimum_coverage = validate_threshold(
        minimum_coverage
    )

    minimum_accuracy = validate_threshold(
        minimum_accuracy
    )

    eligible = [
        candidate

        for candidate in candidates

        if (
            candidate["selective_accuracy"] is not None

            and candidate["coverage"]
            >= minimum_coverage

            and candidate["selective_accuracy"]
            >= minimum_accuracy
        )
    ]

    # Prioritise fewer false support and contradiction
    # judgments, then higher coverage and accuracy.

    return sorted(
        eligible,

        key=lambda item: (
            item["false_contradictions"]
            + item["false_entailments"],

            item["accepted_errors"],

            -item["coverage"],

            -item["selective_accuracy"],

            item["minimum_confidence"],

            item["minimum_margin"],
        ),
    )


def print_candidates(candidates):

    print(
        f"{'Conf.':>6}"
        f"{'Margin':>8}"
        f"{'Accuracy':>12}"
        f"{'Coverage':>12}"
        f"{'Errors':>9}"
        f"{'False C':>9}"
        f"{'False E':>9}"
    )

    for candidate in candidates:

        accuracy = candidate["selective_accuracy"]

        accuracy_text = (
            f"{accuracy:.2%}"
            if accuracy is not None
            else "N/A"
        )

        print(
            f"{candidate['minimum_confidence']:>6.2f}"
            f"{candidate['minimum_margin']:>8.2f}"
            f"{accuracy_text:>12}"
            f"{candidate['coverage']:>12.2%}"
            f"{candidate['accepted_errors']:>9}"
            f"{candidate['false_contradictions']:>9}"
            f"{candidate['false_entailments']:>9}"
        )


def print_calibration_errors(results, baseline):

    print("\nORIGINAL CALIBRATION ERRORS")

    for result in results:

        if not result.raw_correct:

            print(
                result.case_id,

                f"Expected={result.expected_label}",

                f"Predicted={result.predicted_label}",

                f"Confidence={result.confidence:.4f}",

                f"Margin={result.margin:.4f}",

                f"Accepted={result.accepted}",
            )


def save_analysis(report):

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
        / f"nli_threshold_analysis_{timestamp}.json"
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


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Analyse ATLAS NLI calibration thresholds "
            "without additional model inference."
        )
    )

    parser.add_argument(
        "--report",
        required=True,
    )

    parser.add_argument(
        "--minimum-coverage",
        type=float,
        default=0.70,
    )

    parser.add_argument(
        "--minimum-accuracy",
        type=float,
        default=0.90,
    )

    args = parser.parse_args()

    calibration = load_calibration_report(
        args.report
    )

    results = calibration["results"]

    baseline = evaluate_thresholds(
        results,
        calibration["original_confidence"],
        calibration["original_margin"],
    )

    candidates = search_thresholds(results)

    ranked = rank_candidates(
        candidates,
        minimum_coverage=args.minimum_coverage,
        minimum_accuracy=args.minimum_accuracy,
    )

    print("=" * 75)
    print("ATLAS AI - CALIBRATION THRESHOLD ANALYSIS")
    print("=" * 75)

    print("Calibration cases:", len(results))
    print("Threshold combinations:", len(candidates))

    print(
        "Minimum coverage:",
        f"{args.minimum_coverage:.2%}",
    )

    print(
        "Minimum selective accuracy:",
        f"{args.minimum_accuracy:.2%}",
    )

    print("\nCURRENT BASELINE")

    print_candidates([baseline])

    print("\nTOP ELIGIBLE CONFIGURATIONS")

    print_candidates(ranked[:15])

    recommendation = (
        ranked[0]
        if ranked
        else None
    )

    if recommendation is None:

        print(
            "\nNo candidate satisfies "
            "the specified requirements."
        )

    else:

        print("\nPROPOSED THRESHOLDS")

        print(
            "Minimum confidence:",
            recommendation["minimum_confidence"],
        )

        print(
            "Minimum margin:",
            recommendation["minimum_margin"],
        )

        print(
            "Selective accuracy:",
            f"{recommendation['selective_accuracy']:.2%}",
        )

        print(
            "Coverage:",
            f"{recommendation['coverage']:.2%}",
        )

        print(
            "Accepted errors:",
            recommendation["accepted_errors"],
        )

    print_calibration_errors(
        results,
        baseline,
    )

    report = {
        "schema_version": "1.0.0",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "split": "calibration",

        "dataset_sha256": (
            calibration["dataset_sha256"]
        ),

        "calibration_report_sha256": (
            calibration["report_sha256"]
        ),

        "model_name": (
            calibration["model_name"]
        ),

        "selection_requirements": {
            "minimum_coverage": args.minimum_coverage,
            "minimum_accuracy": args.minimum_accuracy,
        },

        "baseline": baseline,

        "total_candidates": len(candidates),

        "eligible_candidates": len(ranked),

        "recommendation": recommendation,

        "all_candidates": candidates,

        "limitations": [
            "Thresholds selected on 42 synthetic "
            "calibration cases only.",

            "Recommendation requires held-out "
            "evaluation before deployment.",

            "Threshold analysis does not change "
            "raw model predictions.",

            "No model weights were modified.",

            "No evaluation cases were used.",
        ],
    }

    path = save_analysis(report)

    print("\nReport saved:", path)

    print("Production thresholds modified: False")
    print("Model inference performed: False")

    print("=" * 75)


if __name__ == "__main__":

    main()
