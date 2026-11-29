
"""Convert official SciFact annotations into ATLAS NLI pairs."""

import json

from collections import Counter
from pathlib import Path

from benchmarks.inspect_scifact import (
    load_jsonl,
    fingerprint,
    CORPUS_PATH,
    CLAIMS_PATH,
)

from benchmarks.scifact_schemas import (
    SciFactCase,
    SciFactDataset,
)

from evidence.nli_config import (
    NLI_MAX_PREMISE_CHARACTERS,
    NLI_MAX_HYPOTHESIS_CHARACTERS,
)


SCIFACT_DIR = (
    Path(__file__).resolve().parent
    / "datasets"
    / "scifact"
)

ARCHIVE_PATH = SCIFACT_DIR / "data.tar.gz"

OUTPUT_PATH = (
    SCIFACT_DIR
    / "scifact_rationales_v1.json"
)


EXPECTED_ARCHIVE_SHA256 = (
    "11c621288d41ac144d29b13b0f8503b382"
    "0b7d6e8b1f6ff24dff335c196d76be"
)

EXPECTED_CORPUS_SHA256 = (
    "b8d6c89624cb2ed74dee8938effc4f5d"
    "8bd2086887880af8110d64be4ceade62"
)

EXPECTED_CLAIMS_SHA256 = (
    "86f0435d08fdb65d1aa41d1472684f57"
    "e6e71930626497bdf4d7a9ec1a632217"
)


LABEL_MAPPING = {
    "SUPPORT": "entailment",
    "CONTRADICT": "contradiction",
}


class SciFactAdapterError(ValueError):
    """Raised when external annotations cannot be processed."""


def verify_source_files():

    expected = {
        ARCHIVE_PATH: EXPECTED_ARCHIVE_SHA256,
        CORPUS_PATH: EXPECTED_CORPUS_SHA256,
        CLAIMS_PATH: EXPECTED_CLAIMS_SHA256,
    }

    fingerprints = {}

    for path, expected_hash in expected.items():

        actual_hash = fingerprint(path)

        if actual_hash != expected_hash:

            raise SciFactAdapterError(
                f"Source fingerprint mismatch: {path.name}"
            )

        fingerprints[path] = actual_hash

    return fingerprints


def validate_identifier(value):

    if type(value) is not int or value < 0:

        raise SciFactAdapterError(
            "Invalid source identifier."
        )

    return value


def validate_text(value):

    if not isinstance(value, str):

        raise SciFactAdapterError(
            "Expected source text."
        )

    if not value.strip():

        raise SciFactAdapterError(
            "Empty source text."
        )

    return value


def build_corpus(documents):

    corpus = {}

    for document in documents:

        document_id = validate_identifier(
            document["doc_id"]
        )

        if document_id in corpus:

            raise SciFactAdapterError(
                "Duplicate corpus document identifier."
            )

        validate_text(document["title"])

        sentences = document["abstract"]

        if not isinstance(sentences, list):

            raise SciFactAdapterError(
                "Invalid abstract sentence list."
            )

        for sentence in sentences:

            validate_text(sentence)

        corpus[document_id] = document

    return corpus


def extract_premise(document, indices):

    if not isinstance(indices, list) or not indices:

        raise SciFactAdapterError(
            "Missing rationale sentence indices."
        )

    sentences = document["abstract"]

    for index in indices:

        if (
            type(index) is not int
            or index < 0
            or index >= len(sentences)
        ):

            raise SciFactAdapterError(
                "Invalid rationale sentence index."
            )

    ordered_indices = sorted(set(indices))

    if len(ordered_indices) != len(indices):

        raise SciFactAdapterError(
            "Duplicate rationale sentence indices."
        )

    premise = " ".join(
        sentences[index]
        for index in ordered_indices
    )

    return premise, ordered_indices


def adapt_records(
    documents,
    claims,
    archive_sha256,
    corpus_sha256,
    claims_sha256,
):

    corpus = build_corpus(documents)

    claim_ids = set()

    cases = []

    exclusions = []

    claims_with_evidence = 0

    claims_without_evidence = 0

    annotated_document_pairs = 0

    total_rationales = 0

    for claim in claims:

        claim_id = validate_identifier(
            claim["id"]
        )

        if claim_id in claim_ids:

            raise SciFactAdapterError(
                "Duplicate claim identifier."
            )

        claim_ids.add(claim_id)

        hypothesis = validate_text(
            claim["claim"]
        )

        evidence = claim["evidence"]

        if not isinstance(evidence, dict):

            raise SciFactAdapterError(
                "Invalid claim evidence mapping."
            )

        if not evidence:

            claims_without_evidence += 1

            continue

        claims_with_evidence += 1

        document_ids = set()

        for raw_document_id, rationales in sorted(
            evidence.items(),
            key=lambda item: int(item[0]),
        ):

            document_id = validate_identifier(
                int(raw_document_id)
            )

            if document_id in document_ids:

                raise SciFactAdapterError(
                    "Duplicate evidence document."
                )

            document_ids.add(document_id)

            if document_id not in corpus:

                raise SciFactAdapterError(
                    "Missing evidence document."
                )

            if (
                not isinstance(rationales, list)
                or not rationales
            ):

                raise SciFactAdapterError(
                    "Missing evidence rationales."
                )

            annotated_document_pairs += 1

            document = corpus[document_id]

            labels = set()

            for index, rationale in enumerate(
                rationales
            ):

                total_rationales += 1

                original_label = rationale["label"]

                if original_label not in LABEL_MAPPING:

                    raise SciFactAdapterError(
                        "Unsupported evidence label."
                    )

                labels.add(original_label)

                premise, sentence_indices = (
                    extract_premise(
                        document,
                        rationale["sentences"],
                    )
                )

                case_id = (
                    f"scifact_{claim_id}_"
                    f"{document_id}_{index}"
                )

                if (
                    len(premise)
                    > NLI_MAX_PREMISE_CHARACTERS

                    or len(hypothesis)
                    > NLI_MAX_HYPOTHESIS_CHARACTERS
                ):

                    exclusions.append({
                        "case_id": case_id,
                        "reason": (
                            "Character limit exceeded"
                        ),
                    })

                    continue

                cases.append(
                    SciFactCase(
                        case_id=case_id,

                        claim_id=claim_id,

                        document_id=document_id,

                        rationale_index=index,

                        document_title=(
                            document["title"]
                        ),

                        sentence_indices=(
                            sentence_indices
                        ),

                        premise=premise,

                        hypothesis=hypothesis,

                        original_label=original_label,

                        expected_label=(
                            LABEL_MAPPING[
                                original_label
                            ]
                        ),
                    )
                )

            if len(labels) > 1:

                raise SciFactAdapterError(
                    "Conflicting document labels."
                )

    dataset = SciFactDataset(
        name="SciFact",

        adapter_version="1.0.0",

        source_split="development",

        evaluation_unit="gold_rationale",

        archive_sha256=archive_sha256,

        corpus_sha256=corpus_sha256,

        claims_sha256=claims_sha256,

        total_source_claims=len(claims),

        claims_with_evidence=claims_with_evidence,

        claims_without_evidence=(
            claims_without_evidence
        ),

        annotated_document_pairs=(
            annotated_document_pairs
        ),

        total_source_rationales=total_rationales,

        excluded_rationales=len(exclusions),

        cases=cases,
    )

    return dataset, exclusions


def build_dataset():

    fingerprints = verify_source_files()

    documents = load_jsonl(CORPUS_PATH)

    claims = load_jsonl(CLAIMS_PATH)

    if len(documents) != 5183:

        raise SciFactAdapterError(
            "Unexpected corpus document count."
        )

    if len(claims) != 300:

        raise SciFactAdapterError(
            "Unexpected development claim count."
        )

    dataset, exclusions = adapt_records(
        documents=documents,

        claims=claims,

        archive_sha256=(
            fingerprints[ARCHIVE_PATH]
        ),

        corpus_sha256=(
            fingerprints[CORPUS_PATH]
        ),

        claims_sha256=(
            fingerprints[CLAIMS_PATH]
        ),
    )

    if dataset.total_source_rationales != 338:

        raise SciFactAdapterError(
            "Unexpected rationale count."
        )

    if dataset.claims_with_evidence != 188:

        raise SciFactAdapterError(
            "Unexpected annotated claim count."
        )

    if dataset.claims_without_evidence != 112:

        raise SciFactAdapterError(
            "Unexpected unannotated claim count."
        )

    if dataset.annotated_document_pairs != 209:

        raise SciFactAdapterError(
            "Unexpected annotated document count."
        )

    return dataset, exclusions


def save_dataset(dataset):

    content = json.dumps(
        dataset.model_dump(mode="json"),
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
    ) + "\n"

    with OUTPUT_PATH.open(
        "x",
        encoding="utf-8",
    ) as output:

        output.write(content)

    return OUTPUT_PATH


def main():

    dataset, exclusions = build_dataset()

    output_path = save_dataset(dataset)

    labels = Counter(
        case.expected_label
        for case in dataset.cases
    )

    unique_pairs = {
        (
            case.premise,
            case.hypothesis,
        )

        for case in dataset.cases
    }

    print("=" * 75)
    print("ATLAS AI - SCIFACT DATASET ADAPTER")
    print("=" * 75)

    print("Dataset:", dataset.name)

    print("Source split:", dataset.source_split)

    print("Evaluation unit:", dataset.evaluation_unit)

    print(
        "Source claims:",
        dataset.total_source_claims,
    )

    print(
        "Claims with evidence:",
        dataset.claims_with_evidence,
    )

    print(
        "Claims without evidence:",
        dataset.claims_without_evidence,
    )

    print(
        "Annotated document pairs:",
        dataset.annotated_document_pairs,
    )

    print(
        "Source rationales:",
        dataset.total_source_rationales,
    )

    print(
        "Adapted rationale cases:",
        len(dataset.cases),
    )

    print(
        "Excluded rationales:",
        dataset.excluded_rationales,
    )

    print(
        "Unique text pairs:",
        len(unique_pairs),
    )

    print(
        "Repeated text pairs:",
        len(dataset.cases) - len(unique_pairs),
    )

    print("\nLABEL DISTRIBUTION")

    for label, count in sorted(labels.items()):

        print(f"{label}: {count}")

    print("\nEXCLUSIONS")

    if exclusions:

        for exclusion in exclusions:

            print(
                exclusion["case_id"],
                exclusion["reason"],
            )

    else:

        print("None")

    print("\nDATASET INTEGRITY")

    print("Source fingerprints: VERIFIED")

    print("Schema validation: PASSED")

    print(
        "Generated dataset SHA256:",
        fingerprint(output_path),
    )

    print("\nOutput:", output_path)

    print("Model inference performed: False")

    print("Token-limit validation performed: False")

    print("Synthetic dataset modified: False")

    print("=" * 75)


if __name__ == "__main__":

    main()
