
"""Compare ATLAS NLI inference with direct model inference."""

import gc
import math

import numpy as np
import torch

from sentence_transformers import CrossEncoder

from benchmarks.validate_scifact_tokens import load_dataset

from evidence.nli import NLIEngine

from evidence.nli_config import (
    NLI_MODEL_NAME,
    NLI_MODEL_REVISION,
    NLI_MAX_SEQUENCE_LENGTH,
)


TOLERANCE = 0.0001


SCIFACT_CASE_IDS = (
    "scifact_674_2095573_0",
    "scifact_219_21366394_1",
    "scifact_218_21366394_1",
    "scifact_1290_4687948_0",
    "scifact_1266_37480103_1",
    "scifact_805_22180793_0",
)


CONTROL_CASES = [
    (
        "control_entailment",
        "The device measures temperature.",
        "Temperature is measured by the device.",
        "entailment",
    ),
    (
        "control_contradiction",
        "The device does not measure temperature.",
        "The device measures temperature.",
        "contradiction",
    ),
    (
        "control_neutral",
        "The device measures temperature.",
        "The device was manufactured in Japan.",
        "neutral",
    ),
]


def build_samples():

    dataset, fingerprint = load_dataset()

    cases = {
        case.case_id: case
        for case in dataset.cases
    }

    samples = list(CONTROL_CASES)

    for identifier in SCIFACT_CASE_IDS:

        case = cases[identifier]

        samples.append((
            case.case_id,
            case.premise,
            case.hypothesis,
            case.expected_label,
        ))

    return samples, fingerprint


def validate_probabilities(probabilities):

    if probabilities.shape != (3,):

        raise RuntimeError(
            "Unexpected prediction shape."
        )

    if not np.isfinite(probabilities).all():

        raise RuntimeError(
            "Non-finite prediction values."
        )

    if (
        np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):

        raise RuntimeError(
            "Invalid probability values."
        )

    if not math.isclose(
        float(probabilities.sum()),
        1.0,
        abs_tol=TOLERANCE,
    ):

        raise RuntimeError(
            "Probabilities do not sum to one."
        )


def get_model_labels(model):

    mapping = model.model.config.id2label

    labels = tuple(
        str(mapping[index]).lower().strip()
        for index in range(3)
    )

    if set(labels) != {
        "entailment",
        "contradiction",
        "neutral",
    }:

        raise RuntimeError(
            "Unexpected model label mapping."
        )

    return labels


def run_atlas(samples):

    engine = NLIEngine(
        minimum_confidence=0.80,
        minimum_margin=0.15,
    )

    results = {}

    try:

        engine.load_model()

        for identifier, premise, hypothesis, _ in samples:

            prediction = engine.classify(
                premise=premise,
                hypothesis=hypothesis,
            )

            results[identifier] = {
                "predicted_label": (
                    prediction.predicted_label
                ),
                "probabilities": (
                    prediction.probabilities.model_dump()
                ),
            }

    finally:

        engine.unload_model()

    return results


def run_direct(samples):

    model = CrossEncoder(
        NLI_MODEL_NAME,
        revision="b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",
        device="cpu",
        max_length=NLI_MAX_SEQUENCE_LENGTH,
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={
            "use_safetensors": True,
        },
    )

    labels = get_model_labels(model)

    model.model.eval()

    results = {}

    try:

        for identifier, premise, hypothesis, _ in samples:

            cross_encoder = model.predict(
                [(premise, hypothesis)],
                batch_size=1,
                show_progress_bar=False,
                activation_fn=torch.nn.Identity(),
                apply_softmax=True,
                convert_to_numpy=True,
                convert_to_tensor=False,
            )

            cross_encoder = np.asarray(
                cross_encoder,
                dtype=np.float64,
            )[0]

            encoded = model.tokenizer(
                premise,
                hypothesis,
                add_special_tokens=True,
                truncation=False,
                return_tensors="pt",
            )

            token_count = int(
                encoded["input_ids"].shape[-1]
            )

            if token_count > NLI_MAX_SEQUENCE_LENGTH:

                raise RuntimeError(
                    "Sequence exceeds model limit."
                )

            with torch.inference_mode():

                logits = model.model(
                    **encoded
                ).logits

                direct = torch.softmax(
                    logits,
                    dim=-1,
                )[0].cpu().numpy()

            direct = np.asarray(
                direct,
                dtype=np.float64,
            )

            validate_probabilities(cross_encoder)
            validate_probabilities(direct)

            results[identifier] = {
                "cross_encoder": dict(
                    zip(
                        labels,
                        cross_encoder.tolist(),
                        strict=True,
                    )
                ),
                "direct": dict(
                    zip(
                        labels,
                        direct.tolist(),
                        strict=True,
                    )
                ),
                "tokens": token_count,
            }

    finally:

        del model
        gc.collect()

    return results, labels


def maximum_difference(first, second):

    if set(first) != set(second):

        raise RuntimeError(
            "Probability labels do not match."
        )

    return max(
        abs(first[label] - second[label])
        for label in first
    )


def print_probabilities(name, probabilities):

    print(
        f"{name:<16}"
        + " ".join(
            f"{label}={probabilities[label]:.6f}"
            for label in (
                "entailment",
                "contradiction",
                "neutral",
            )
        )
    )


def main():

    samples, fingerprint = build_samples()

    print("=" * 75)
    print("ATLAS AI - NLI INFERENCE PARITY")
    print("=" * 75)

    print("Model:", NLI_MODEL_NAME)
    print("Revision:", NLI_MODEL_REVISION)
    print("Dataset SHA256:", fingerprint)
    print("Diagnostic cases:", len(samples))
    print("Probability tolerance:", TOLERANCE)

    print("\nRunning ATLAS inference...")

    atlas = run_atlas(samples)

    # Release the first model before loading the second.
    gc.collect()

    print("Running direct inference...")

    direct, labels = run_direct(samples)

    print("Model labels:", labels)

    mismatches = 0

    control_correct = 0

    largest_difference = 0.0

    for identifier, premise, hypothesis, expected in samples:

        atlas_probabilities = (
            atlas[identifier]["probabilities"]
        )

        cross_probabilities = (
            direct[identifier]["cross_encoder"]
        )

        direct_probabilities = (
            direct[identifier]["direct"]
        )

        difference_atlas = maximum_difference(
            atlas_probabilities,
            direct_probabilities,
        )

        difference_cross = maximum_difference(
            cross_probabilities,
            direct_probabilities,
        )

        difference = max(
            difference_atlas,
            difference_cross,
        )

        largest_difference = max(
            largest_difference,
            difference,
        )

        atlas_label = atlas[identifier][
            "predicted_label"
        ]

        cross_label = max(
            cross_probabilities,
            key=cross_probabilities.get,
        )

        direct_label = max(
            direct_probabilities,
            key=direct_probabilities.get,
        )

        agreement = (
            atlas_label == cross_label == direct_label
            and difference <= TOLERANCE
        )

        if not agreement:

            mismatches += 1

        if (
            identifier.startswith("control_")
            and direct_label == expected
        ):

            control_correct += 1

        print()
        print("-" * 75)

        print("Case:", identifier)

        print("Premise:", premise)

        print("Hypothesis:", hypothesis)

        print("Expected:", expected)

        print("ATLAS label:", atlas_label)

        print("CrossEncoder label:", cross_label)

        print("Direct model label:", direct_label)

        print(
            "Tokens:",
            direct[identifier]["tokens"],
        )

        print()

        print_probabilities(
            "ATLAS",
            atlas_probabilities,
        )

        print_probabilities(
            "CrossEncoder",
            cross_probabilities,
        )

        print_probabilities(
            "Direct model",
            direct_probabilities,
        )

        print(
            f"Maximum difference: {difference:.8f}"
        )

        print(
            "Inference parity:",
            "PASS" if agreement else "FAIL",
        )

    print()
    print("=" * 75)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 75)

    print("Total cases:", len(samples))

    print(
        "Matching inference paths:",
        len(samples) - mismatches,
    )

    print("Mismatches:", mismatches)

    print(
        "Correct control cases:",
        f"{control_correct}/{len(CONTROL_CASES)}",
    )

    print(
        f"Largest probability difference: "
        f"{largest_difference:.8f}"
    )

    print(
        "Inference parity:",
        "PASSED" if mismatches == 0 else "FAILED",
    )

    print("Model weights modified: False")
    print("Production thresholds modified: False")
    print("Original benchmark report modified: False")

    print("=" * 75)

    if mismatches:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
