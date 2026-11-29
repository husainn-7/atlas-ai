
"""Isolated CiteCheck scientific NLI candidate evaluation."""

import argparse
import hashlib
import json
import math

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from huggingface_hub import try_to_load_from_cache
from sentence_transformers import CrossEncoder

from benchmarks.validate_scifact_tokens import load_dataset
from benchmarks.model_provenance import fingerprint_file
from benchmarks.metrics import calculate_summary
from benchmarks.schemas import BenchmarkCaseResult
from benchmarks.scifact_benchmark import (
    calculate_supported_metrics,
    calculate_group_metrics,
)


MODEL_NAME = "hassanedwan/citecheck-nli-ft-base"

MODEL_REVISION = (
    "cf2566668b5d6535252a6663f0ac0324700c074e"
)

MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)

LABELS = (
    "entailment",
    "neutral",
    "contradiction",
)

MINIMUM_CONFIDENCE = 0.80
MINIMUM_MARGIN = 0.15

MAX_SEQUENCE_LENGTH = 512

ROOT = Path(__file__).resolve().parent

RESULTS_DIR = ROOT / "results"

BASELINE_PATH = (
    RESULTS_DIR
    / "scifact_evaluation_20261127T080958_712620Z.json"
)

BASELINE_SHA256 = (
    "5a3afc237d66ea8256ef165603fb8a331bb701287e6ced3a46e4e4d7d91db528"
)

TARGETS = {
    "raw_accuracy": 0.75,
    "selective_accuracy": 0.85,
    "coverage": 0.70,
    "supported_macro_f1": 0.75,
    "mean_latency_seconds": 0.50,
}


def collect_provenance():

    files = {}

    for filename in MODEL_FILES:

        cached = try_to_load_from_cache(
            repo_id=MODEL_NAME,
            filename=filename,
            revision=MODEL_REVISION,
        )

        if not isinstance(cached, (str, Path)):

            raise RuntimeError(
                f"Missing cached asset: {filename}"
            )

        path = Path(cached)

        if (
            path.parent.name != MODEL_REVISION
            or path.parent.parent.name != "snapshots"
        ):

            raise RuntimeError(
                "Candidate snapshot mismatch."
            )

        files[filename] = fingerprint_file(path)

    return {
        "model_name": MODEL_NAME,
        "revision": MODEL_REVISION,
        "files": files,
        "weight_format": "safetensors",
        "local_cache_only": True,
        "remote_code_trusted": False,
        "total_bytes": sum(
            asset["size_bytes"]
            for asset in files.values()
        ),
    }


def load_baseline(dataset, dataset_hash):

    if (
        fingerprint_file(BASELINE_PATH)["sha256"]
        != BASELINE_SHA256
    ):

        raise RuntimeError(
            "Original baseline fingerprint mismatch."
        )

    report = json.loads(
        BASELINE_PATH.read_text(encoding="utf-8")
    )

    if (
        report["dataset"]["dataset_sha256"]
        != dataset_hash
    ):

        raise RuntimeError(
            "Baseline dataset mismatch."
        )

    predictions = report["predictions"]

    indexed = {
        row["case_id"]: row
        for row in predictions
    }

    expected_ids = {
        case.case_id for case in dataset.cases
    }

    if (
        len(predictions) != len(expected_ids)
        or set(indexed) != expected_ids
    ):

        raise RuntimeError(
            "Incomplete baseline predictions."
        )

    for case in dataset.cases:

        row = indexed[case.case_id]

        if (
            row["expected_label"] != case.expected_label
            or row["claim_id"] != case.claim_id
            or row["document_id"] != case.document_id
        ):

            raise RuntimeError(
                "Baseline case metadata mismatch."
            )

        accepted = (
            row["confidence"] >= MINIMUM_CONFIDENCE
            and row["margin"] >= MINIMUM_MARGIN
            and row["margin"] > 0
        )

        if row["accepted"] != accepted:

            raise RuntimeError(
                "Baseline acceptance mismatch."
            )

    return indexed


def validate_model(model):

    mapping = model.model.config.id2label

    labels = tuple(
        str(mapping[index]).strip().lower()
        for index in range(3)
    )

    if (
        model.model.config.num_labels != 3
        or labels != LABELS
    ):

        raise RuntimeError(
            f"Unexpected candidate labels: {labels}"
        )

    if (
        model.model.config.max_position_embeddings
        < MAX_SEQUENCE_LENGTH
    ):

        raise RuntimeError(
            "Candidate sequence limit is insufficient."
        )

    return labels


def count_tokens(model, premise, hypothesis):

    encoded = model.tokenizer(
        premise,
        hypothesis,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=False,
        return_token_type_ids=False,
        verbose=False,
    )

    return len(encoded["input_ids"])


def validate_tokens(model, dataset):

    lengths = {}

    for case in dataset.cases:

        count = count_tokens(
            model,
            case.premise,
            case.hypothesis,
        )

        if count > MAX_SEQUENCE_LENGTH:

            raise RuntimeError(
                f"Oversized candidate input: "
                f"{case.case_id} ({count} tokens)"
            )

        lengths[case.case_id] = count

    return lengths


def predict(model, premise, hypothesis):

    probabilities = model.predict(
        [(premise, hypothesis)],
        batch_size=1,
        show_progress_bar=False,
        activation_fn=torch.nn.Identity(),
        apply_softmax=True,
        convert_to_numpy=True,
        convert_to_tensor=False,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if probabilities.shape != (1, 3):

        raise RuntimeError(
            "Unexpected probability dimensions."
        )

    scores = probabilities[0]

    if not np.isfinite(scores).all():

        raise RuntimeError(
            "Non-finite probabilities."
        )

    if np.any(scores < 0) or np.any(scores > 1):

        raise RuntimeError(
            "Invalid probability range."
        )

    if not math.isclose(
        float(scores.sum()),
        1.0,
        abs_tol=0.0001,
    ):

        raise RuntimeError(
            "Invalid probability sum."
        )

    ordered = np.argsort(scores)[::-1]

    best = int(ordered[0])
    second = int(ordered[1])

    confidence = float(scores[best])

    margin = float(
        scores[best] - scores[second]
    )

    predicted = LABELS[best]

    accepted = (
        confidence >= MINIMUM_CONFIDENCE
        and margin >= MINIMUM_MARGIN
        and margin > 0
    )

    return {
        "predicted_label": predicted,
        "classification": (
            predicted if accepted else "uncertain"
        ),
        "confidence": confidence,
        "margin": margin,
        "accepted": accepted,
        "probabilities": {
            label: float(scores[index])
            for index, label in enumerate(LABELS)
        },
    }


def run_controls(model):

    controls = (
        (
            "The device measures temperature.",
            "Temperature is measured by the device.",
            "entailment",
        ),
        (
            "The device does not measure temperature.",
            "The device measures temperature.",
            "contradiction",
        ),
        (
            "The device measures temperature.",
            "The device was manufactured in Japan.",
            "neutral",
        ),
    )

    correct = 0

    for premise, hypothesis, expected in controls:

        result = predict(
            model,
            premise,
            hypothesis,
        )

        passed = (
            result["predicted_label"] == expected
        )

        correct += int(passed)

        print(
            f"Control {expected}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    if correct != len(controls):

        raise RuntimeError(
            "Candidate failed basic NLI controls."
        )

    return correct


def compare_predictions(results, baseline):

    improved = 0
    regressed = 0

    for result in results:

        previous = baseline[result.case_id]

        previous_correct = (
            previous["expected_label"]
            == previous["predicted_label"]
        )

        if result.raw_correct and not previous_correct:

            improved += 1

        elif previous_correct and not result.raw_correct:

            regressed += 1

    return {
        "improved": improved,
        "regressed": regressed,
        "net_correct_gain": improved - regressed,
    }


def evaluate(model, dataset, lengths):

    results = []
    predictions = []

    loop_start = perf_counter()

    for index, case in enumerate(dataset.cases, start=1):

        start = perf_counter()

        prediction = predict(
            model,
            case.premise,
            case.hypothesis,
        )

        duration = perf_counter() - start

        correct = (
            prediction["predicted_label"]
            == case.expected_label
        )

        result = BenchmarkCaseResult(
            case_id=case.case_id,
            category="scientific_terminology",
            difficulty="hard",
            split="evaluation",
            expected_label=case.expected_label,
            predicted_label=prediction["predicted_label"],
            classification=prediction["classification"],
            confidence=prediction["confidence"],
            margin=prediction["margin"],
            accepted=prediction["accepted"],
            raw_correct=correct,
            accepted_correct=(
                correct and prediction["accepted"]
            ),
            duration_seconds=duration,
        )

        results.append(result)

        record = result.model_dump(mode="json")

        record.pop("category")
        record.pop("difficulty")

        record.update({
            "claim_id": case.claim_id,
            "document_id": case.document_id,
            "rationale_index": case.rationale_index,
            "sentence_indices": case.sentence_indices,
            "original_label": case.original_label,
            "tokens": lengths[case.case_id],
            "probabilities": prediction["probabilities"],
        })

        predictions.append(record)

        if index % 25 == 0 or index == len(dataset.cases):

            print(
                f"Processed {index}/{len(dataset.cases)}"
            )

    return (
        results,
        predictions,
        perf_counter() - loop_start,
    )


def main():

    torch.set_num_threads(2)


    parser = argparse.ArgumentParser(
        description="Evaluate the isolated CiteCheck candidate."
    )

    parser.add_argument(
        "--confirm",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.confirm:

        parser.error(
            "--confirm is required to run inference."
        )

    print("=" * 75)
    print("ATLAS AI - CITECHECK CANDIDATE BENCHMARK")
    print("=" * 75)

    dataset, dataset_hash = load_dataset()

    if len(dataset.cases) != 338:

        raise RuntimeError(
            "Unexpected dataset size."
        )

    provenance = collect_provenance()

    baseline = load_baseline(
        dataset,
        dataset_hash,
    )

    print("Model:", MODEL_NAME)
    print("Revision:", MODEL_REVISION)
    print("Cases:", len(dataset.cases))
    print("Dataset SHA256:", dataset_hash)
    print("Confidence:", MINIMUM_CONFIDENCE)
    print("Margin:", MINIMUM_MARGIN)

    print("\nLoading candidate model...")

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

    try:

        labels = validate_model(model)

        print("Labels:", labels)

        print(
            f"Model loading: {load_seconds:.4f}s"
        )

        lengths = validate_tokens(
            model,
            dataset,
        )

        print("Token validation: PASSED")
        print("Maximum tokens:", max(lengths.values()))

        print("\nRunning control cases...")

        controls_correct = run_controls(model)

        print("\nRunning scientific evaluation...")

        results, predictions, inference_seconds = evaluate(
            model,
            dataset,
            lengths,
        )

    finally:

        del model

    summary = calculate_summary(results)

    supported = calculate_supported_metrics(summary)

    claim_metrics = calculate_group_metrics(
        results,
        dataset.cases,
        "claim",
    )

    document_metrics = calculate_group_metrics(
        results,
        dataset.cases,
        "document_pair",
    )

    comparison = compare_predictions(
        results,
        baseline,
    )

    distribution = Counter(
        result.predicted_label
        for result in results
    )

    observed = {
        "raw_accuracy": summary.raw_accuracy,
        "selective_accuracy": summary.selective_accuracy,
        "coverage": summary.coverage,
        "supported_macro_f1": supported["macro_f1"],
        "mean_latency_seconds": summary.latency.mean_seconds,
    }

    target_results = {}

    for key, target in TARGETS.items():

        value = observed[key]

        if value is None:

            passed = False

        elif key == "mean_latency_seconds":

            passed = value <= target

        else:

            passed = value >= target

        target_results[key] = {
            "target": target,
            "observed": value,
            "passed": passed,
        }

    report = {
        "experiment": "citecheck_candidate_screening",
        "exploratory": True,
        "dataset_sha256": dataset_hash,
        "baseline_report_sha256": BASELINE_SHA256,
        "model_provenance": provenance,
        "confidence_threshold": MINIMUM_CONFIDENCE,
        "margin_threshold": MINIMUM_MARGIN,
        "device": "cpu",
        "batch_size": 1,
        "torch_num_threads": 2,
        "controls_correct": controls_correct,
        "summary": summary.model_dump(mode="json"),
        "supported_class_metrics": supported,
        "claim_group_metrics": claim_metrics,
        "document_pair_group_metrics": document_metrics,
        "prediction_distribution": dict(distribution),
        "baseline_comparison": comparison,
        "screening_targets": target_results,
        "execution": {
            "model_load_seconds": load_seconds,
            "inference_seconds": inference_seconds,
        },
        "predictions": predictions,
        "limitations": [
            "Candidate fine-tuned on SciFact training data.",
            "Training split claims are not independently audited.",
            "Training sequence length was 320 tokens.",
            "CPU thread count differs from previous benchmarks.",
            "Development benchmark previously examined.",
            "Gold rationale locations are supplied.",
            "No neutral ground-truth cases.",
            "Training-data overlap is unknown.",
            "No independent factual verification.",
            "Candidate selection requires fresh evaluation.",
        ],
        "production_model_modified": False,
        "threshold_tuning_performed": False,
    }

    print()
    print("=" * 75)
    print("CITECHECK CANDIDATE RESULTS")
    print("=" * 75)

    print(
        json.dumps(
            report["summary"],
            indent=2,
            allow_nan=False,
        )
    )

    print("\nSupported-class metrics:", supported)

    print("\nClaim-group metrics:", claim_metrics)

    print("\nDocument-group metrics:", document_metrics)

    print("\nPrediction distribution:", dict(distribution))

    print("\nBaseline comparison:", comparison)

    print("\nSCREENING TARGETS")

    for key, result in target_results.items():

        print(
            key,
            result["observed"],
            "PASS" if result["passed"] else "FAIL",
        )

    print(
        "\nTargets met:",
        sum(
            result["passed"]
            for result in target_results.values()
        ),
        "/",
        len(TARGETS),
    )

    print(
        f"Model loading: {load_seconds:.4f}s"
    )

    print(
        f"Inference duration: {inference_seconds:.4f}s"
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
        / f"citecheck_candidate_{timestamp}.json"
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

    print("\nProduction model modified: False")
    print("Threshold tuning performed: False")
    print("Report saved:", path)
    print("=" * 75)


if __name__ == "__main__":

    main()
