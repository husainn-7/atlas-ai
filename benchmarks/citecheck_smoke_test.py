
"""Offline CiteCheck compatibility and memory smoke test."""

import ctypes
import gc
import time

import torch

from sentence_transformers import CrossEncoder


MODEL_NAME = "hassanedwan/citecheck-nli-ft-base"

MODEL_REVISION = (
    "cf2566668b5d6535252a6663f0ac0324700c074e"
)

EXPECTED_LABELS = (
    "entailment",
    "neutral",
    "contradiction",
)


def available_memory():

    status = (ctypes.c_ulonglong * 8)()

    status[0] = ctypes.sizeof(status)

    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
        ctypes.byref(status)
    ):

        raise RuntimeError(
            "Unable to read system memory."
        )

    return status[2] / 1024**3


def print_memory(stage):

    print(
        f"{stage}: "
        f"{available_memory():.2f} GiB available",
        flush=True,
    )


def main():

    print("=" * 75)
    print("ATLAS AI - CITECHECK SMOKE TEST")
    print("=" * 75)

    torch.set_num_threads(2)

    print_memory("Before model loading")

    print("Loading model...", flush=True)

    start = time.perf_counter()

    model = CrossEncoder(
        MODEL_NAME,
        revision="cf2566668b5d6535252a6663f0ac0324700c074e",
        device="cpu",
        max_length=512,
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={
            "use_safetensors": True,
            "low_cpu_mem_usage": True,
        },
    )

    try:

        print(
            f"Model loaded in "
            f"{time.perf_counter() - start:.4f}s"
        )

        print_memory("After model loading")

        labels = tuple(
            model.model.config.id2label[index]
            .strip().lower()
            for index in range(3)
        )

        print("Labels:", labels)

        if labels != EXPECTED_LABELS:

            raise RuntimeError(
                "Unexpected label mapping."
            )

        controls = [
            (
                "LDL cholesterol contributes to cardiovascular disease.",
                "LDL cholesterol plays a role in cardiovascular disease.",
                "entailment",
            ),
            (
                "The treatment significantly reduced blood pressure.",
                "The treatment significantly increased blood pressure.",
                "contradiction",
            ),
            (
                "The study investigated blood pressure.",
                "The participants had diabetes.",
                "neutral",
            ),
        ]

        correct = 0

        for premise, hypothesis, expected in controls:

            start = time.perf_counter()

            scores = model.predict(
                [(premise, hypothesis)],
                batch_size=1,
                activation_fn=torch.nn.Identity(),
                apply_softmax=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )[0]

            duration = time.perf_counter() - start

            predicted = labels[int(scores.argmax())]

            passed = predicted == expected

            correct += int(passed)

            print()
            print("-" * 75)
            print("Premise:", premise)
            print("Hypothesis:", hypothesis)
            print("Expected:", expected)
            print("Predicted:", predicted)

            for label, score in zip(labels, scores):

                print(
                    f"{label}: {float(score):.6f}"
                )

            print(
                f"Latency: {duration * 1000:.2f} ms"
            )

            print(
                "Result:",
                "PASS" if passed else "FAIL",
            )

            print_memory("After prediction")

        print()
        print("=" * 75)
        print(f"Correct controls: {correct}/3")

        print(
            "Classification smoke test:",
            "PASSED" if correct == 3 else "FAILED",
        )

    finally:

        del model

        gc.collect()

        print_memory("After model cleanup")

    print("Production model modified: False")
    print("Automatic downloads enabled: False")
    print("=" * 75)


if __name__ == "__main__":

    main()
