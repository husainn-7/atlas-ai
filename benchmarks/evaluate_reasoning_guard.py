
"""Evaluate reasoning safeguards using frozen NLI predictions."""

import hashlib
import json

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.nli_benchmark import (
    load_dataset as load_synthetic_dataset,
)

from benchmarks.validate_scifact_tokens import (
    load_dataset as load_scifact_dataset,
)

from evidence.reasoning_guard import inspect_reasoning

from evidence.nli_registry import (
    CITECHECK_MODEL_NAME,
    CITECHECK_MODEL_REVISION,
)


ROOT = Path(__file__).resolve().parent

RESULTS_DIR = ROOT / "results"

SYNTHETIC_REPORT = (
    RESULTS_DIR
    / "citecheck_generalisation_20261129T020652_385111Z.json"
)

SCIFACT_REPORT = (
    RESULTS_DIR
    / "citecheck_candidate_20261129T020220_717765Z.json"
)

SYNTHETIC_SHA256 = (
    "d57e9c0627f319952530097c9af3584cf1d98e70d4fbb144a35f73ae80f061da"
)

SYNTHETIC_REPORT_SHA256 = (
    "2c7f7032f1a8e3a06929bad55f06dfe4bb3ec1600592f97567f252dfba57bcec"
)

MAX_REPORT_BYTES = 10 * 1024 * 1024

LABELS = {
    "entailment",
    "contradiction",
    "neutral",
}


def load_report(path, dataset_hash, cases):

    with path.open("rb") as source:

        content = source.read(
            MAX_REPORT_BYTES + 1
        )

    if len(content) > MAX_REPORT_BYTES:

        raise RuntimeError(
            "Report exceeds size limit."
        )

    report_hash = hashlib.sha256(
        content
    ).hexdigest()

    if (
        path == SYNTHETIC_REPORT
        and report_hash != SYNTHETIC_REPORT_SHA256
    ):

        raise RuntimeError(
            "Synthetic report fingerprint mismatch."
        )

    report = json.loads(content)

    if report["dataset_sha256"] != dataset_hash:

        raise RuntimeError(
            "Dataset fingerprint mismatch."
        )

    provenance = report["model_provenance"]

    if provenance["model_name"] != CITECHECK_MODEL_NAME:

        raise RuntimeError(
            "Unexpected benchmark model."
        )

    if provenance["revision"] != CITECHECK_MODEL_REVISION:

        raise RuntimeError(
            "Model revision mismatch."
        )

    if (
        report["confidence_threshold"] != 0.80
        or report["margin_threshold"] != 0.15
    ):

        raise RuntimeError(
            "Unexpected benchmark thresholds."
        )

    predictions = report["predictions"]

    expected_ids = {
        case.case_id
        for case in cases
    }

    actual_ids = [
        row["case_id"]
        for row in predictions
    ]

    if (
        len(actual_ids) != len(expected_ids)
        or set(actual_ids) != expected_ids
    ):

        raise RuntimeError(
            "Incomplete or duplicate predictions."
        )

    indexed = {
        case.case_id: case
        for case in cases
    }

    for row in predictions:

        case = indexed[row["case_id"]]

        if row["expected_label"] != case.expected_label:

            raise RuntimeError(
                "Expected label mismatch."
            )

        if row["predicted_label"] not in LABELS:

            raise RuntimeError(
                "Unexpected prediction label."
            )

        accepted = (
            row["confidence"] >= 0.80
            and row["margin"] >= 0.15
            and row["margin"] > 0
        )

        if row["accepted"] != accepted:

            raise RuntimeError(
                "Acceptance policy mismatch."
            )

        classification = (
            row["predicted_label"]
            if accepted
            else "uncertain"
        )

        if row["classification"] != classification:

            raise RuntimeError(
                "Classification mismatch."
            )

    return predictions, report_hash


def summarise(predictions):

    total = len(predictions)

    accepted = [
        row for row in predictions
        if row["accepted"]
    ]

    accepted_correct = sum(
        row["expected_label"]
        == row["predicted_label"]
        for row in accepted
    )

    raw_correct = sum(
        row["expected_label"]
        == row["predicted_label"]
        for row in predictions
    )

    return {
        "total_cases": total,
        "raw_accuracy": raw_correct / total,
        "accepted_predictions": len(accepted),
        "accepted_correct": accepted_correct,
        "accepted_errors": len(accepted) - accepted_correct,
        "selective_accuracy": (
            accepted_correct / len(accepted)
            if accepted else None
        ),
        "coverage": len(accepted) / total,
        "abstention_rate": 1 - len(accepted) / total,
    }


def evaluate(cases, predictions):

    indexed = {
        case.case_id: case
        for case in cases
    }

    guarded = []

    flagged = []

    risk_counts = Counter()

    prevented_errors = 0

    unnecessary_abstentions = 0

    for row in predictions:

        updated = dict(row)

        if (
            row["accepted"]
            and row["classification"] in {
                "entailment",
                "contradiction",
            }
        ):

            case = indexed[row["case_id"]]

            risks = inspect_reasoning(
                case.premise,
                case.hypothesis,
            )

            if risks:

                correct = (
                    row["expected_label"]
                    == row["predicted_label"]
                )

                if correct:

                    unnecessary_abstentions += 1

                else:

                    prevented_errors += 1

                updated["accepted"] = False

                updated["classification"] = "uncertain"

                codes = [
                    risk.code for risk in risks
                ]

                risk_counts.update(codes)

                flagged.append({
                    "case_id": case.case_id,
                    "expected_label": row["expected_label"],
                    "predicted_label": row["predicted_label"],
                    "confidence": row["confidence"],
                    "originally_correct": correct,
                    "risk_codes": codes,
                })

        guarded.append(updated)

    before = summarise(predictions)

    after = summarise(guarded)

    if before["raw_accuracy"] != after["raw_accuracy"]:

        raise RuntimeError(
            "Raw predictions must remain unchanged."
        )

    return {
        "before": before,
        "after": after,
        "flagged_cases": len(flagged),
        "prevented_errors": prevented_errors,
        "unnecessary_abstentions": unnecessary_abstentions,
        "risk_counts": dict(risk_counts),
        "error_prevention_rate": (
            prevented_errors / before["accepted_errors"]
            if before["accepted_errors"] else None
        ),
        "flagged_predictions": flagged,
    }


def percent(value):

    return (
        "N/A"
        if value is None
        else f"{value * 100:.2f}%"
    )


def print_results(name, result):

    print()
    print(name.upper())
    print("-" * 75)

    before = result["before"]

    after = result["after"]

    print(
        "Raw accuracy:",
        percent(before["raw_accuracy"]),
        "->",
        percent(after["raw_accuracy"]),
    )

    print(
        "Selective accuracy:",
        percent(before["selective_accuracy"]),
        "->",
        percent(after["selective_accuracy"]),
    )

    print(
        "Coverage:",
        percent(before["coverage"]),
        "->",
        percent(after["coverage"]),
    )

    print(
        "Accepted errors:",
        before["accepted_errors"],
        "->",
        after["accepted_errors"],
    )

    print(
        "Flagged cases:",
        result["flagged_cases"],
    )

    print(
        "Prevented errors:",
        result["prevented_errors"],
    )

    print(
        "Unnecessary abstentions:",
        result["unnecessary_abstentions"],
    )

    print(
        "Error prevention rate:",
        percent(result["error_prevention_rate"]),
    )

    print(
        "Risk distribution:",
        result["risk_counts"],
    )

    print("\nFLAGGED PREDICTIONS")

    for row in result["flagged_predictions"]:

        print(
            row["case_id"],
            "|",
            (
                "Correct prediction rejected"
                if row["originally_correct"]
                else "Incorrect prediction rejected"
            ),
            "|",
            ", ".join(row["risk_codes"]),
        )


def main():

    print("=" * 75)
    print("ATLAS AI - REASONING GUARD EVALUATION")
    print("=" * 75)

    loaded = load_synthetic_dataset()

    synthetic = (
        loaded[0]
        if isinstance(loaded, tuple)
        else loaded
    )

    synthetic_cases = [
        case for case in synthetic.cases
        if case.split == "evaluation"
    ]

    scifact, scifact_hash = load_scifact_dataset()

    if (
        len(synthetic_cases) != 98
        or len(scifact.cases) != 338
    ):

        raise RuntimeError(
            "Unexpected evaluation dataset size."
        )

    synthetic_predictions, synthetic_report_hash = load_report(
        SYNTHETIC_REPORT,
        SYNTHETIC_SHA256,
        synthetic_cases,
    )

    scifact_predictions, scifact_report_hash = load_report(
        SCIFACT_REPORT,
        scifact_hash,
        scifact.cases,
    )

    synthetic_result = evaluate(
        synthetic_cases,
        synthetic_predictions,
    )

    scifact_result = evaluate(
        scifact.cases,
        scifact_predictions,
    )

    print_results(
        "Synthetic evaluation",
        synthetic_result,
    )

    print_results(
        "SciFact evaluation",
        scifact_result,
    )

    report = {
        "experiment": "reasoning_guard_evaluation",
        "exploratory": True,
        "model_name": CITECHECK_MODEL_NAME,
        "model_revision": CITECHECK_MODEL_REVISION,
        "synthetic_report_sha256": synthetic_report_hash,
        "scifact_report_sha256": scifact_report_hash,
        "synthetic": synthetic_result,
        "scifact": scifact_result,
        "limitations": [
            "Safeguards were informed by previous benchmark errors.",
            "Evaluation is not independent.",
            "Pattern-based safeguards may miss reasoning failures.",
            "Correct predictions may be unnecessarily rejected.",
            "No raw predictions were changed.",
            "No independent factual verification was performed.",
        ],
        "model_inference_performed": False,
        "production_modified": False,
    }

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    path = (
        RESULTS_DIR
        / f"reasoning_guard_evaluation_{timestamp}.json"
    )

    with path.open(
        "x",
        encoding="utf-8",
    ) as destination:

        json.dump(
            report,
            destination,
            indent=2,
            allow_nan=False,
        )

    print()
    print("=" * 75)
    print("Model inference performed: False")
    print("Original reports modified: False")
    print("Production modified: False")
    print("Report saved:", path)
    print("=" * 75)


if __name__ == "__main__":

    main()
