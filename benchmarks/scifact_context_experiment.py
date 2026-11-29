
"""Exploratory SciFact context enrichment benchmark."""

import hashlib
import json

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from transformers import AutoTokenizer

from benchmarks.validate_scifact_tokens import load_dataset
from benchmarks.model_provenance import collect_model_provenance

from evidence.nli import NLIEngine

from evidence.nli_config import (
    NLI_MODEL_NAME,
    NLI_MODEL_REVISION,
)


ROOT = Path(__file__).resolve().parent

CORPUS_PATH = (
    ROOT / "datasets" / "scifact" / "data" / "corpus.jsonl"
)

BASELINE_PATH = (
    ROOT / "results"
    / "scifact_evaluation_20261127T080958_712620Z.json"
)

RESULTS_DIR = ROOT / "results"

CORPUS_SHA256 = (
    "b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62"
)

BASELINE_SHA256 = (
    "5a3afc237d66ea8256ef165603fb8a331bb701287e6ced3a46e4e4d7d91db528"
)

CONFIDENCE = 0.80
MARGIN = 0.15

MAX_CHARACTERS = 2000
MAX_TOKENS = 512
CONTEXT_WINDOW = 1

LABELS = (
    "entailment",
    "contradiction",
    "neutral",
)

VARIANTS = (
    "title_enriched",
    "context_enriched",
)


def fingerprint(path):

    digest = hashlib.sha256()

    with path.open("rb") as source:

        for chunk in iter(
            lambda: source.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def load_corpus():

    if fingerprint(CORPUS_PATH) != CORPUS_SHA256:

        raise RuntimeError(
            "Corpus fingerprint mismatch."
        )

    documents = {}

    with CORPUS_PATH.open(
        encoding="utf-8"
    ) as source:

        for line in source:

            if not line.strip():

                continue

            document = json.loads(line)

            identifier = document["doc_id"]

            if identifier in documents:

                raise RuntimeError(
                    "Duplicate document identifier."
                )

            documents[identifier] = document

    return documents


def load_baseline(dataset, dataset_hash, provenance):

    if fingerprint(BASELINE_PATH) != BASELINE_SHA256:

        raise RuntimeError(
            "Baseline fingerprint mismatch."
        )

    report = json.loads(
        BASELINE_PATH.read_text(
            encoding="utf-8"
        )
    )

    if (
        report["dataset"]["dataset_sha256"]
        != dataset_hash
    ):

        raise RuntimeError(
            "Dataset mismatch."
        )

    if (
        report["model_provenance"]["revision"]
        != NLI_MODEL_REVISION
    ):

        raise RuntimeError(
            "Model revision mismatch."
        )

    if (
        report["model_provenance"]["files"]
        != provenance["files"]
    ):

        raise RuntimeError(
            "Model fingerprints mismatch."
        )

    predictions = report["predictions"]

    indexed = {
        result["case_id"]: result
        for result in predictions
    }

    expected_ids = {
        case.case_id
        for case in dataset.cases
    }

    if (
        len(predictions) != len(expected_ids)
        or set(indexed) != expected_ids
    ):

        raise RuntimeError(
            "Incomplete baseline predictions."
        )

    for case in dataset.cases:

        result = indexed[case.case_id]

        if (
            result["expected_label"]
            != case.expected_label
            or result["claim_id"] != case.claim_id
            or result["document_id"] != case.document_id
        ):

            raise RuntimeError(
                "Baseline metadata mismatch."
            )

        accepted = (
            result["confidence"] >= CONFIDENCE
            and result["margin"] >= MARGIN
            and result["margin"] > 0
        )

        if result["accepted"] != accepted:

            raise RuntimeError(
                "Baseline threshold mismatch."
            )

    return indexed


def count_tokens(tokenizer, premise, hypothesis):

    encoded = tokenizer(
        premise,
        hypothesis,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=False,
        return_token_type_ids=False,
        verbose=False,
    )

    return len(encoded["input_ids"])


def fits(tokenizer, premise, hypothesis):

    return (
        len(premise) <= MAX_CHARACTERS

        and count_tokens(
            tokenizer,
            premise,
            hypothesis,
        ) <= MAX_TOKENS
    )


def prepare_case(case, document, tokenizer):

    sentences = document["abstract"]

    gold = set(case.sentence_indices)

    if not gold or any(
        index < 0 or index >= len(sentences)
        for index in gold
    ):

        raise RuntimeError(
            "Invalid rationale indices."
        )

    if document["title"].strip() != case.document_title:

        raise RuntimeError(
            "Document title mismatch."
        )

    original = " ".join(
        sentences[index].strip()
        for index in sorted(gold)
    )

    if original != case.premise:

        raise RuntimeError(
            f"Rationale mismatch: {case.case_id}"
        )

    prefix = (
        f"Document title: {case.document_title}\n"
        "Evidence: "
    )

    def compose(indices):

        return prefix + " ".join(
            sentences[index].strip()
            for index in sorted(indices)
        )

    title = compose(gold)

    fallback = not fits(
        tokenizer,
        title,
        case.hypothesis,
    )

    if fallback:

        title = case.premise

    selected = set(gold)

    if not fallback:

        neighbours = set()

        for index in gold:

            for offset in range(
                -CONTEXT_WINDOW,
                CONTEXT_WINDOW + 1,
            ):

                candidate = index + offset

                if 0 <= candidate < len(sentences):

                    neighbours.add(candidate)

        neighbours -= gold

        ordered = sorted(
            neighbours,
            key=lambda index: (
                min(
                    abs(index - anchor)
                    for anchor in gold
                ),
                index,
            ),
        )

        for index in ordered:

            candidate = selected | {index}

            if fits(
                tokenizer,
                compose(candidate),
                case.hypothesis,
            ):

                selected = candidate

    context = (
        case.premise
        if fallback
        else compose(selected)
    )

    return {
        "title_enriched": (
            title,
            fallback,
            sorted(gold),
        ),

        "context_enriched": (
            context,
            fallback,
            sorted(selected),
        ),
    }


def prepare_inputs(dataset, documents, tokenizer):

    prepared = {
        name: []
        for name in VARIANTS
    }

    for case in dataset.cases:

        variants = prepare_case(
            case,
            documents[case.document_id],
            tokenizer,
        )

        for name, variant in variants.items():

            premise, fallback, indices = variant

            if not fits(
                tokenizer,
                premise,
                case.hypothesis,
            ):

                raise RuntimeError(
                    "Prepared evidence exceeds limits."
                )

            prepared[name].append({
                "case": case,
                "premise": premise,
                "fallback": fallback,
                "sentence_indices": indices,
                "added_sentences": (
                    len(indices)
                    - len(case.sentence_indices)
                ),
                "tokens": count_tokens(
                    tokenizer,
                    premise,
                    case.hypothesis,
                ),
            })

    return prepared


def summarise(results):

    total = len(results)

    if total == 0:

        raise RuntimeError(
            "Empty evaluation results."
        )

    correct = sum(
        row["expected_label"] == row["predicted_label"]
        for row in results
    )

    accepted = [
        row for row in results
        if row["accepted"]
    ]

    accepted_correct = sum(
        row["expected_label"] == row["predicted_label"]
        for row in accepted
    )

    counts = Counter(
        row["predicted_label"]
        for row in results
    )

    matrix = {
        label: {
            predicted: 0
            for predicted in LABELS
        }
        for label in LABELS
    }

    groups = {}

    for row in results:

        matrix[row["expected_label"]][
            row["predicted_label"]
        ] += 1

        groups.setdefault(
            row["claim_id"],
            [],
        ).append(row)

    per_class = {}

    for label in (
        "entailment",
        "contradiction",
    ):

        tp = matrix[label][label]

        predicted = sum(
            row[label]
            for row in matrix.values()
        )

        support = sum(
            matrix[label].values()
        )

        precision = (
            tp / predicted
            if predicted else 0.0
        )

        recall = (
            tp / support
            if support else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall else 0.0
        )

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    claim_accuracy = sum(
        sum(
            row["expected_label"]
            == row["predicted_label"]
            for row in rows
        ) / len(rows)
        for rows in groups.values()
    ) / len(groups)

    return {
        "total_cases": total,
        "raw_correct": correct,
        "raw_accuracy": correct / total,
        "accepted_predictions": len(accepted),
        "accepted_correct": accepted_correct,
        "accepted_errors": len(accepted) - accepted_correct,
        "selective_accuracy": (
            accepted_correct / len(accepted)
            if accepted else None
        ),
        "coverage": len(accepted) / total,
        "abstention_rate": 1 - len(accepted) / total,
        "neutral_predictions": counts["neutral"],
        "prediction_counts": dict(counts),
        "supported_macro_f1": sum(
            item["f1"]
            for item in per_class.values()
        ) / 2,
        "claim_weighted_accuracy": claim_accuracy,
        "per_class": per_class,
        "raw_confusion_matrix": matrix,
    }


def compare(results, baseline):

    improved = 0
    regressed = 0

    for result in results:

        original = baseline[
            result["case_id"]
        ]

        previous_correct = (
            original["expected_label"]
            == original["predicted_label"]
        )

        current_correct = (
            result["expected_label"]
            == result["predicted_label"]
        )

        if current_correct and not previous_correct:

            improved += 1

        if previous_correct and not current_correct:

            regressed += 1

    return {
        "improved": improved,
        "regressed": regressed,
        "net_correct_gain": improved - regressed,
    }


def evaluate(engine, inputs, name):

    results = []

    start = perf_counter()

    for index, item in enumerate(inputs, start=1):

        case = item["case"]

        prediction = engine.classify(
            premise=item["premise"],
            hypothesis=case.hypothesis,
        )

        if (
            prediction.pair.premise != item["premise"]
            or prediction.pair.hypothesis != case.hypothesis
        ):

            raise RuntimeError(
                "Prediction input mismatch."
            )

        results.append({
            "case_id": case.case_id,
            "claim_id": case.claim_id,
            "document_id": case.document_id,
            "expected_label": case.expected_label,
            "predicted_label": prediction.predicted_label,
            "classification": prediction.classification,
            "confidence": prediction.confidence,
            "margin": prediction.margin,
            "accepted": prediction.accepted,
            "tokens": item["tokens"],
            "fallback": item["fallback"],
            "sentence_indices": item["sentence_indices"],
            "added_sentences": item["added_sentences"],
            "premise_sha256": hashlib.sha256(
                item["premise"].encode("utf-8")
            ).hexdigest(),
        })

        if index % 50 == 0 or index == len(inputs):

            print(
                f"{name}: {index}/{len(inputs)}"
            )

    return results, perf_counter() - start


def percentage(value):

    return (
        "N/A"
        if value is None
        else f"{value * 100:.2f}%"
    )


def print_summary(name, summary):

    print()
    print(name.upper())
    print("-" * 75)

    print("Cases:", summary["total_cases"])

    for key in (
        "raw_accuracy",
        "selective_accuracy",
        "coverage",
        "claim_weighted_accuracy",
    ):

        print(
            key,
            percentage(summary[key]),
        )

    print(
        "Supported macro F1:",
        f'{summary["supported_macro_f1"]:.4f}',
    )

    print(
        "Neutral predictions:",
        summary["neutral_predictions"],
    )

    print(
        "Accepted errors:",
        summary["accepted_errors"],
    )

    print(
        "Confusion matrix:",
        summary["raw_confusion_matrix"],
    )


def main():

    print("=" * 75)
    print("ATLAS AI - SCIFACT CONTEXT EXPERIMENT")
    print("=" * 75)

    dataset, dataset_hash = load_dataset()

    provenance = collect_model_provenance()

    baseline = load_baseline(
        dataset,
        dataset_hash,
        provenance,
    )

    documents = load_corpus()

    print("Model:", NLI_MODEL_NAME)
    print("Revision:", NLI_MODEL_REVISION)
    print("Cases:", len(dataset.cases))
    print("Corpus documents:", len(documents))
    print("Dataset SHA256:", dataset_hash)
    print("Exploratory experiment: True")

    print("\nPreparing evidence variants...")

    tokenizer = AutoTokenizer.from_pretrained(
        NLI_MODEL_NAME,
        revision="b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",
        local_files_only=True,
        trust_remote_code=False,
    )

    prepared = prepare_inputs(
        dataset,
        documents,
        tokenizer,
    )

    del tokenizer
    del documents

    for name, inputs in prepared.items():

        print()
        print(name)

        print(
            "Fallback cases:",
            sum(item["fallback"] for item in inputs),
        )

        print(
            "Maximum tokens:",
            max(item["tokens"] for item in inputs),
        )

        print(
            "Added context sentences:",
            sum(
                item["added_sentences"]
                for item in inputs
            ),
        )

    baseline_summary = summarise(
        list(baseline.values())
    )

    report = {
        "experiment": "scifact_context_enrichment",
        "exploratory": True,
        "dataset_sha256": dataset_hash,
        "corpus_sha256": CORPUS_SHA256,
        "baseline_report_sha256": BASELINE_SHA256,
        "model_provenance": provenance,
        "confidence_threshold": CONFIDENCE,
        "margin_threshold": MARGIN,
        "context_window": CONTEXT_WINDOW,
        "baseline": baseline_summary,
        "variants": {},
        "limitations": [
            "Development results were previously examined.",
            "Gold evidence locations are provided.",
            "No neutral ground-truth cases are included.",
            "Additional context may change evidence semantics.",
            "Model training-data overlap is unknown.",
            "Not an end-to-end verification benchmark.",
        ],
    }

    engine = NLIEngine(
        minimum_confidence=CONFIDENCE,
        minimum_margin=MARGIN,
    )

    try:

        print("\nLoading NLI model...")

        engine.load_model()

        engine.classify(
            "The device measures temperature.",
            "The device measures temperature.",
        )

        for name in VARIANTS:

            results, duration = evaluate(
                engine,
                prepared[name],
                name,
            )

            report["variants"][name] = {
                "summary": summarise(results),
                "baseline_comparison": compare(
                    results,
                    baseline,
                ),
                "duration_seconds": duration,
                "predictions": results,
            }

    finally:

        engine.unload_model()

    print()
    print("=" * 75)
    print("EXPERIMENT RESULTS")
    print("=" * 75)

    print_summary(
        "gold_rationale_baseline",
        baseline_summary,
    )

    for name, variant in report["variants"].items():

        print_summary(
            name,
            variant["summary"],
        )

        print(
            "Baseline comparison:",
            variant["baseline_comparison"],
        )

        print(
            "Inference duration:",
            f'{variant["duration_seconds"]:.4f}s',
        )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        RESULTS_DIR
        / f"scifact_context_experiment_{timestamp}.json"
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
    print("Original benchmark modified: False")
    print("Production thresholds modified: False")
    print("Text truncation performed: False")
    print("Independent evaluation: False")
    print("Report saved:", path)
    print("=" * 75)


if __name__ == "__main__":

    main()
