
"""Initial live NLI smoke test for ATLAS AI."""

import time

from evidence.nli import NLIEngine
from evidence.nli_schemas import NLIPair


TEST_CASES = [
    (
        "Original ATLAS evidence classification issue",
        "Artificial intelligence can support cybersecurity "
        "through anomaly detection and pattern recognition.",
        "Artificial intelligence can support cybersecurity "
        "through anomaly detection.",
        "entailment",
    ),
    (
        "Explicit contradiction",
        "The system does not use machine learning.",
        "The system uses machine learning.",
        "contradiction",
    ),
    (
        "Unrelated information",
        "Machine learning is used in financial forecasting.",
        "Machine learning improves network intrusion detection.",
        "neutral",
    ),
    (
        "Additional information",
        "Exercise improves cardiovascular health and endurance.",
        "Exercise improves cardiovascular health.",
        "entailment",
    ),
    (
        "Absolute claim contradiction",
        "Exercise does not always lower blood pressure.",
        "Exercise always lowers blood pressure.",
        "contradiction",
    ),
    (
        "Missing information",
        "The cybersecurity system processes network traffic.",
        "The cybersecurity system achieves 99 percent accuracy.",
        "neutral",
    ),
]


def main():

    engine = NLIEngine()

    print("=" * 65)
    print("ATLAS AI - LIVE NLI EVALUATION")
    print("=" * 65)

    print("Model:", engine.model_name)
    print("Device:", engine.device)

    started = time.perf_counter()

    engine.load_model()

    load_duration = time.perf_counter() - started

    print("Labels:", engine.labels)
    print(f"Model load time: {load_duration:.3f}s")

    pairs = [
        NLIPair(
            premise=premise,
            hypothesis=hypothesis,
        )
        for _, premise, hypothesis, _ in TEST_CASES
    ]

    response = engine.predict(pairs)

    correct = 0
    raw_correct = 0
    accepted = 0

    for case, prediction in zip(
        TEST_CASES,
        response.predictions,
        strict=True,
    ):

        name, premise, hypothesis, expected = case

        matched = (
            prediction.classification == expected
        )

        correct += int(matched)

        raw_correct += int(
            prediction.predicted_label == expected
        )

        accepted += int(prediction.accepted)

        print()
        print("-" * 65)
        print("CASE:", name)
        print("-" * 65)

        print("Premise:", premise)
        print("Hypothesis:", hypothesis)
        print("Expected:", expected)
        print("Raw prediction:", prediction.predicted_label)
        print("Classification:", prediction.classification)

        probabilities = (
            prediction.probabilities.model_dump()
        )

        for label, score in probabilities.items():

            print(f"{label.title()}: {score:.4f}")

        print(f"Confidence: {prediction.confidence:.4f}")
        print(f"Margin: {prediction.margin:.4f}")
        print("Accepted:", prediction.accepted)
        print("Result:", "PASS" if matched else "MISMATCH")

    total = len(TEST_CASES)

    print()
    print("=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print(f"Total cases: {total}")
    print(f"Raw correct predictions: {raw_correct}/{total}")
    print(f"Accepted correct predictions: {correct}/{total}")
    print(f"Accepted predictions: {accepted}/{total}")

    print(
        f"Uncertain predictions: "
        f"{response.uncertain_predictions}"
    )

    print(f"Raw accuracy: {raw_correct / total:.2%}")
    print(f"Coverage: {accepted / total:.2%}")

    if accepted:

        print(
            f"Accepted prediction accuracy: "
            f"{correct / accepted:.2%}"
        )

    print(
        f"Inference duration: "
        f"{response.duration_seconds:.4f}s"
    )

    print(
        f"Average duration per pair: "
        f"{response.duration_seconds / total:.4f}s"
    )

    print("Independently verified: False")

    engine.unload_model()

    print("Model reference released:", not engine.is_loaded)

    print("=" * 65)


if __name__ == "__main__":

    main()
