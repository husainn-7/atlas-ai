
"""Inspect ATLAS NLI benchmark classification failures."""

import json
import hashlib

from pathlib import Path

from benchmarks.nli_benchmark import load_dataset
from benchmarks.schemas import BenchmarkCaseResult


REPORT_PATH = (
    Path(__file__).resolve().parent
    / "results"
    / "nli_evaluation_20261127T073154_687217Z.json"
)


def main():

    dataset, fingerprint = load_dataset()

    content = REPORT_PATH.read_bytes()

    report = json.loads(content)

    if report.get("split") != "evaluation":

        raise ValueError(
            "Expected a held-out evaluation report."
        )

    if report.get("dataset_sha256") != fingerprint:

        raise ValueError(
            "Dataset fingerprint mismatch."
        )

    cases = {
        case.case_id: case
        for case in dataset.cases
        if case.split == "evaluation"
    }

    predictions = [
        BenchmarkCaseResult.model_validate(
            prediction,
            strict=True,
        )
        for prediction in report["predictions"]
    ]

    identifiers = [
        result.case_id
        for result in predictions
    ]

    if (
        len(identifiers) != len(cases)
        or set(identifiers) != set(cases)
    ):

        raise ValueError(
            "Incomplete evaluation predictions."
        )

    for result in predictions:

        case = cases[result.case_id]

        if (
            result.expected_label != case.expected_label
            or result.split != case.split
            or result.category != case.category
            or result.difficulty != case.difficulty
        ):

            raise ValueError(
                "Prediction metadata mismatch."
            )

    errors = [
        result
        for result in predictions
        if not result.raw_correct
    ]

    errors.sort(
        key=lambda result: (
            not result.accepted,
            -result.confidence,
            result.case_id,
        )
    )

    print("=" * 75)
    print("ATLAS AI - HELD-OUT ERROR ANALYSIS")
    print("=" * 75)

    print("Total evaluation cases:", len(predictions))
    print("Raw classification errors:", len(errors))

    print(
        "Evaluation report SHA256:",
        hashlib.sha256(content).hexdigest(),
    )

    for index, result in enumerate(errors, start=1):

        case = cases[result.case_id]

        print()
        print("-" * 75)
        print(f"ERROR {index}: {case.case_id}")
        print("-" * 75)

        print("Category:", case.category)
        print("Difficulty:", case.difficulty)

        print("\nPremise:", case.premise)
        print("Hypothesis:", case.hypothesis)

        print("\nExpected:", case.expected_label)
        print("Predicted:", result.predicted_label)
        print("Classification:", result.classification)

        print(f"Confidence: {result.confidence:.4f}")
        print(f"Margin: {result.margin:.4f}")

        print("Accepted:", result.accepted)

        print("\nExpected label rationale:")
        print(case.rationale)

    print()
    print("=" * 75)
    print("Original dataset modified: False")
    print("Evaluation report modified: False")
    print("Production thresholds modified: False")
    print("Additional model inference: False")
    print("=" * 75)


if __name__ == "__main__":

    main()
