
"""Validate SciFact token compatibility without model inference."""

import hashlib

from pathlib import Path
from collections import Counter
from statistics import mean, median

from transformers import AutoTokenizer

from benchmarks.scifact_schemas import SciFactDataset

from evidence.nli_config import (
    NLI_MODEL_NAME,
    NLI_MAX_SEQUENCE_LENGTH,
)

from core.prompt_security import validate_prompt


DATASET_PATH = (
    Path(__file__).resolve().parent
    / "datasets"
    / "scifact"
    / "scifact_rationales_v1.json"
)

EXPECTED_SHA256 = (
    "409770a5e5d83a847e0d62d33add0fa02"
    "68f9e5625167c343e650084e6056b65"
)

MAX_DATASET_BYTES = 10 * 1024 * 1024


def load_dataset():

    with DATASET_PATH.open("rb") as source:

        content = source.read(
            MAX_DATASET_BYTES + 1
        )

    if len(content) > MAX_DATASET_BYTES:

        raise ValueError(
            "Dataset exceeds size limit."
        )

    fingerprint = hashlib.sha256(
        content
    ).hexdigest()

    if fingerprint != EXPECTED_SHA256:

        raise ValueError(
            "SciFact dataset fingerprint mismatch."
        )

    dataset = SciFactDataset.model_validate_json(
        content,
        strict=True,
    )

    return dataset, fingerprint


def count_tokens(
    tokenizer,
    premise,
    hypothesis,
):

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


def validate_cases(dataset, tokenizer):

    lengths = []

    compatible = []

    oversized = []

    invalid_text = []

    label_counts = Counter()

    for case in dataset.cases:

        try:

            premise = validate_prompt(
                case.premise,
                maximum_characters=2000,
            )

            hypothesis = validate_prompt(
                case.hypothesis,
                maximum_characters=1000,
            )

        except ValueError as error:

            invalid_text.append({
                "case_id": case.case_id,
                "reason": str(error),
            })

            continue

        token_count = count_tokens(
            tokenizer,
            premise,
            hypothesis,
        )

        lengths.append(token_count)

        if token_count > NLI_MAX_SEQUENCE_LENGTH:

            oversized.append({
                "case_id": case.case_id,
                "tokens": token_count,
                "expected_label": (
                    case.expected_label
                ),
            })

            continue

        compatible.append(case.case_id)

        label_counts[
            case.expected_label
        ] += 1

    return {
        "lengths": lengths,
        "compatible": compatible,
        "oversized": oversized,
        "invalid_text": invalid_text,
        "label_counts": label_counts,
    }


def main():

    dataset, fingerprint = load_dataset()

    print("=" * 75)
    print("ATLAS AI - SCIFACT TOKEN VALIDATION")
    print("=" * 75)

    print("Model:", NLI_MODEL_NAME)

    print("Dataset SHA256:", fingerprint)

    print(
        "Maximum sequence length:",
        NLI_MAX_SEQUENCE_LENGTH,
    )

    print("\nLoading local tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        NLI_MODEL_NAME,
        local_files_only=True,
        trust_remote_code=False,
        revision="b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",
    )

    results = validate_cases(
        dataset,
        tokenizer,
    )

    lengths = results["lengths"]

    compatible = results["compatible"]

    oversized = results["oversized"]

    invalid_text = results["invalid_text"]

    print("\nCOMPATIBILITY RESULTS")

    print(
        "Total cases:",
        len(dataset.cases),
    )

    print(
        "Compatible cases:",
        len(compatible),
    )

    print(
        "Oversized cases:",
        len(oversized),
    )

    print(
        "Invalid text cases:",
        len(invalid_text),
    )

    if lengths:

        print("\nTOKEN LENGTH STATISTICS")

        print(
            "Minimum tokens:",
            min(lengths),
        )

        print(
            "Maximum tokens:",
            max(lengths),
        )

        print(
            f"Mean tokens: "
            f"{mean(lengths):.2f}"
        )

        print(
            "Median tokens:",
            median(lengths),
        )

        print("\nTOKEN LENGTH DISTRIBUTION")

        ranges = [
            (1, 64),
            (65, 128),
            (129, 256),
            (257, 512),
        ]

        for lower, upper in ranges:

            count = sum(
                lower <= length <= upper
                for length in lengths
            )

            print(
                f"{lower:>3}-{upper:<3} tokens: "
                f"{count}"
            )

        print(
            "Above 512 tokens:",
            sum(
                length > 512
                for length in lengths
            ),
        )

    print("\nCOMPATIBLE LABEL DISTRIBUTION")

    for label, count in sorted(
        results["label_counts"].items()
    ):

        print(f"{label}: {count}")

    print("\nOVERSIZED CASES")

    if oversized:

        for case in oversized:

            print(
                case["case_id"],
                case["tokens"],
                "tokens",
            )

    else:

        print("None")

    print("\nINVALID TEXT CASES")

    if invalid_text:

        for case in invalid_text:

            print(
                case["case_id"],
                case["reason"],
            )

    else:

        print("None")

    accounted_for = (
        len(compatible)
        + len(oversized)
        + len(invalid_text)
    )

    if accounted_for != len(dataset.cases):

        raise RuntimeError(
            "Inconsistent compatibility counts."
        )

    print(
        "\nToken compatibility:",
        (
            "PASSED"
            if not oversized and not invalid_text
            else "REVIEW REQUIRED"
        ),
    )

    print("Text truncation performed: False")
    print("Model inference performed: False")
    print("Automatic downloads enabled: False")
    print("Dataset modified: False")

    print("=" * 75)


if __name__ == "__main__":

    main()
