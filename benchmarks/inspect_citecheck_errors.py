
"""Inspect CiteCheck generalisation errors without inference."""

import hashlib
import json

from collections import Counter
from pathlib import Path

from benchmarks.nli_benchmark import load_dataset


ROOT = Path(__file__).resolve().parent

REPORT_PATH = (
    ROOT / "results"
    / "citecheck_generalisation_20261129T020652_385111Z.json"
)

DATASET_PATH = (
    ROOT / "datasets" / "nli_benchmark.json"
)

EXPECTED_REVISION = (
    "cf2566668b5d6535252a6663f0ac0324700c074e"
)


def main():

    content = REPORT_PATH.read_bytes()

    report = json.loads(content)

    fingerprint = hashlib.sha256(
        DATASET_PATH.read_bytes()
    ).hexdigest()

    if report["dataset_sha256"] != fingerprint:
        raise RuntimeError("Dataset fingerprint mismatch.")

    if (
        report["model_provenance"]["revision"]
        != EXPECTED_REVISION
    ):
        raise RuntimeError("Model revision mismatch.")

    loaded = load_dataset()

    dataset = (
        loaded[0]
        if isinstance(loaded, tuple)
        else loaded
    )

    cases = {
        case.case_id: case
        for case in dataset.cases
        if case.split == "evaluation"
    }

    predictions = report["predictions"]

    identifiers = [
        row["case_id"] for row in predictions
    ]

    if (
        len(identifiers) != len(cases)
        or set(identifiers) != set(cases)
    ):
        raise RuntimeError("Incomplete predictions.")

    for row in predictions:

        case = cases[row["case_id"]]

        if row["expected_label"] != case.expected_label:
            raise RuntimeError("Label mismatch.")

    errors = [
        row for row in predictions
        if row["expected_label"] != row["predicted_label"]
    ]

    accepted_errors = [
        row for row in errors
        if row["accepted"]
    ]

    errors.sort(
        key=lambda row: (
            not row["accepted"],
            -row["confidence"],
        )
    )

    print("=" * 75)
    print("ATLAS AI - CITECHECK ERROR ANALYSIS")
    print("=" * 75)

    print("Report SHA256:", hashlib.sha256(content).hexdigest())
    print("Total predictions:", len(predictions))
    print("Raw errors:", len(errors))
    print("Accepted errors:", len(accepted_errors))

    print("\nERRORS BY CATEGORY")

    print(dict(Counter(
        cases[row["case_id"]].category
        for row in errors
    )))

    print("\nACCEPTED ERROR DISTRIBUTION")

    print(dict(Counter(
        (
            row["expected_label"],
            row["predicted_label"],
        )
        for row in accepted_errors
    )))

    for index, row in enumerate(errors, start=1):

        case = cases[row["case_id"]]

        print()
        print("-" * 75)

        print("Error:", index)
        print("Case:", case.case_id)
        print("Category:", case.category)
        print("Difficulty:", case.difficulty)
        print("\nPremise:", case.premise)
        print("\nHypothesis:", case.hypothesis)
        print("\nAnnotation rationale:", case.rationale)

        print("Expected:", row["expected_label"])
        print("Predicted:", row["predicted_label"])
        print("Confidence:", row["confidence"])
        print("Margin:", row["margin"])
        print("Accepted:", row["accepted"])
        print("Probabilities:", row["probabilities"])

    print()
    print("=" * 75)
    print("Model inference performed: False")
    print("Report modified: False")
    print("Dataset modified: False")
    print("Production model modified: False")
    print("=" * 75)


if __name__ == "__main__":
    main()
