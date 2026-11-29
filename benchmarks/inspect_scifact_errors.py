
"""Inspect representative SciFact classification failures."""

import hashlib
import json

from collections import Counter
from pathlib import Path

from benchmarks.validate_scifact_tokens import (
    load_dataset,
)

from evidence.nli_config import (
    NLI_MODEL_NAME,
    NLI_MODEL_REVISION,
)


REPORT_PATH = (
    Path(__file__).resolve().parent
    / "results"
    / "scifact_evaluation_20261127T080958_712620Z.json"
)

MAX_REPORT_BYTES = 10 * 1024 * 1024

SAMPLES_PER_GROUP = 3


def main():

    dataset, fingerprint = load_dataset()

    with REPORT_PATH.open("rb") as source:

        content = source.read(
            MAX_REPORT_BYTES + 1
        )

    if len(content) > MAX_REPORT_BYTES:

        raise ValueError(
            "Report exceeds size limit."
        )

    report = json.loads(content)

    if (
        report["dataset"]["dataset_sha256"]
        != fingerprint
    ):

        raise ValueError(
            "Dataset fingerprint mismatch."
        )

    if report["model"]["name"] != NLI_MODEL_NAME:

        raise ValueError(
            "Unexpected model."
        )

    if (
        report["model_provenance"]["revision"]
        != NLI_MODEL_REVISION
    ):

        raise ValueError(
            "Model revision mismatch."
        )

    cases = {
        case.case_id: case
        for case in dataset.cases
    }

    predictions = report["predictions"]

    identifiers = [
        result["case_id"]
        for result in predictions
    ]

    if (
        len(identifiers) != len(cases)
        or set(identifiers) != set(cases)
    ):

        raise ValueError(
            "Incomplete benchmark predictions."
        )

    groups = {}

    for result in predictions:

        case = cases[result["case_id"]]

        if (
            result["expected_label"]
            != case.expected_label

            or result["claim_id"]
            != case.claim_id

            or result["document_id"]
            != case.document_id
        ):

            raise ValueError(
                "Prediction provenance mismatch."
            )

        key = (
            result["expected_label"],
            result["predicted_label"],
        )

        groups.setdefault(
            key,
            [],
        ).append(result)

    print("=" * 75)
    print("ATLAS AI - SCIFACT DIAGNOSTIC ANALYSIS")
    print("=" * 75)

    print("Model:", NLI_MODEL_NAME)

    print("Revision:", NLI_MODEL_REVISION)

    print("Total predictions:", len(predictions))

    print(
        "Report SHA256:",
        hashlib.sha256(content).hexdigest(),
    )

    print("\nMODEL ASSET FINGERPRINTS")

    for name, metadata in (
        report["model_provenance"]["files"].items()
    ):

        print(name)

        print("SHA256:", metadata["sha256"])

        print("Bytes:", metadata["size_bytes"])

    print("\nPREDICTION DISTRIBUTION")

    counts = Counter(
        result["predicted_label"]
        for result in predictions
    )

    for label, count in sorted(counts.items()):

        print(f"{label}: {count}")

    print("\nREPRESENTATIVE EXAMPLES")

    for key, results in sorted(groups.items()):

        expected, predicted = key

        print()
        print("=" * 75)

        print(
            f"Expected: {expected} | "
            f"Predicted: {predicted}"
        )

        print("Total cases:", len(results))

        accepted = sum(
            result["accepted"]
            for result in results
        )

        print("Accepted:", accepted)

        ordered = sorted(
            results,
            key=lambda result: (
                -result["confidence"],
                result["case_id"],
            ),
        )

        seen_claims = set()

        displayed = 0

        for result in ordered:

            case = cases[result["case_id"]]

            if case.claim_id in seen_claims:

                continue

            seen_claims.add(case.claim_id)

            print()
            print("-" * 75)

            print("Case:", case.case_id)

            print(
                "Document:",
                case.document_title,
            )

            print("\nEvidence:", case.premise)

            print("\nClaim:", case.hypothesis)

            print(
                "\nSentence indices:",
                case.sentence_indices,
            )

            print(
                "Confidence:",
                result["confidence"],
            )

            print(
                "Margin:",
                result["margin"],
            )

            print(
                "Accepted:",
                result["accepted"],
            )

            displayed += 1

            if displayed >= SAMPLES_PER_GROUP:

                break

    print()
    print("=" * 75)
    print("Original report modified: False")
    print("Dataset modified: False")
    print("Additional inference performed: False")
    print("=" * 75)


if __name__ == "__main__":

    main()
