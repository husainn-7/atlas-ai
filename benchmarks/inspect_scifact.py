
"""Inspect the external SciFact scientific dataset."""

import hashlib
import json

from collections import Counter
from pathlib import Path


DATA_DIR = (
    Path(__file__).resolve().parent
    / "datasets"
    / "scifact"
    / "data"
)

CORPUS_PATH = DATA_DIR / "corpus.jsonl"

CLAIMS_PATH = DATA_DIR / "claims_dev.jsonl"

VALID_LABELS = {
    "SUPPORT",
    "CONTRADICT",
}


def load_jsonl(path):

    records = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as source:

        for line_number, line in enumerate(
            source,
            start=1,
        ):

            if not line.strip():

                continue

            record = json.loads(line)

            if not isinstance(record, dict):

                raise ValueError(
                    f"Invalid record at line {line_number}"
                )

            records.append(record)

    return records


def fingerprint(path):

    digest = hashlib.sha256()

    with path.open("rb") as source:

        for chunk in iter(
            lambda: source.read(65536),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def main():

    documents = load_jsonl(CORPUS_PATH)

    claims = load_jsonl(CLAIMS_PATH)

    corpus = {
        document["doc_id"]: document
        for document in documents
    }

    if len(corpus) != len(documents):

        raise ValueError(
            "Duplicate corpus identifiers."
        )

    claim_ids = {
        claim["id"]
        for claim in claims
    }

    if len(claim_ids) != len(claims):

        raise ValueError(
            "Duplicate claim identifiers."
        )

    evidence_labels = Counter()

    document_labels = Counter()

    claim_labels = Counter()

    evidence_claims = 0

    no_evidence_claims = 0

    evidence_documents = 0

    rationale_count = 0

    missing_documents = 0

    invalid_sentence_indices = 0

    conflicting_document_labels = 0

    cited_without_evidence = 0

    oversized_premises = 0

    oversized_hypotheses = 0

    rationale_lengths = []

    for claim in claims:

        evidence = claim["evidence"]

        hypothesis = claim["claim"]

        if len(hypothesis) > 1000:

            oversized_hypotheses += 1

        current_claim_labels = set()

        if evidence:

            evidence_claims += 1

        else:

            no_evidence_claims += 1

        evidence_ids = {
            int(doc_id)
            for doc_id in evidence
        }

        cited_ids = set(
            claim["cited_doc_ids"]
        )

        cited_without_evidence += len(
            cited_ids - evidence_ids
        )

        for doc_id, rationales in evidence.items():

            doc_id = int(doc_id)

            evidence_documents += 1

            current_document_labels = set()

            if doc_id not in corpus:

                missing_documents += 1

                continue

            document = corpus[doc_id]

            sentences = document["abstract"]

            for rationale in rationales:

                rationale_count += 1

                label = rationale["label"]

                if label not in VALID_LABELS:

                    raise ValueError(
                        f"Unexpected label: {label}"
                    )

                evidence_labels[label] += 1

                current_document_labels.add(label)

                current_claim_labels.add(label)

                indices = rationale["sentences"]

                if (
                    not indices
                    or any(
                        type(index) is not int
                        or index < 0
                        or index >= len(sentences)

                        for index in indices
                    )
                ):

                    invalid_sentence_indices += 1

                    continue

                premise = " ".join(
                    sentences[index]
                    for index in sorted(
                        set(indices)
                    )
                )

                rationale_lengths.append(
                    len(premise)
                )

                if len(premise) > 2000:

                    oversized_premises += 1

            if len(current_document_labels) > 1:

                conflicting_document_labels += 1

            for label in current_document_labels:

                document_labels[label] += 1

        if not current_claim_labels:

            claim_labels["NO_EVIDENCE"] += 1

        elif len(current_claim_labels) == 1:

            claim_labels[
                next(iter(current_claim_labels))
            ] += 1

        else:

            claim_labels["MIXED"] += 1

    print("=" * 75)
    print("ATLAS AI - SCIFACT DATASET INSPECTION")
    print("=" * 75)

    print("\nDATASET INFORMATION")

    print("Corpus documents:", len(documents))

    print("Development claims:", len(claims))

    print("Claims with evidence:", evidence_claims)

    print(
        "Claims without evidence:",
        no_evidence_claims,
    )

    print(
        "Annotated claim-document pairs:",
        evidence_documents,
    )

    print("Evidence rationales:", rationale_count)

    print("\nCLAIM-LEVEL LABEL DISTRIBUTION")

    for label, count in sorted(
        claim_labels.items()
    ):

        print(f"{label}: {count}")

    print("\nDOCUMENT-LEVEL LABEL DISTRIBUTION")

    for label, count in sorted(
        document_labels.items()
    ):

        print(f"{label}: {count}")

    print("\nRATIONALE-LEVEL LABEL DISTRIBUTION")

    for label, count in sorted(
        evidence_labels.items()
    ):

        print(f"{label}: {count}")

    print("\nDATASET VALIDATION")

    print(
        "Missing evidence documents:",
        missing_documents,
    )

    print(
        "Invalid sentence index sets:",
        invalid_sentence_indices,
    )

    print(
        "Conflicting document labels:",
        conflicting_document_labels,
    )

    print(
        "Cited pairs without annotated evidence:",
        cited_without_evidence,
    )

    print("\nATLAS INPUT COMPATIBILITY")

    print(
        "Rationales exceeding 2000 characters:",
        oversized_premises,
    )

    print(
        "Claims exceeding 1000 characters:",
        oversized_hypotheses,
    )

    if rationale_lengths:

        print(
            "Shortest rationale:",
            min(rationale_lengths),
            "characters",
        )

        print(
            "Longest rationale:",
            max(rationale_lengths),
            "characters",
        )

    print("\nFILE FINGERPRINTS")

    print(
        "Corpus SHA256:",
        fingerprint(CORPUS_PATH),
    )

    print(
        "Development SHA256:",
        fingerprint(CLAIMS_PATH),
    )

    print("\nDATA SCHEMA")

    print(
        "Corpus fields:",
        list(documents[0].keys()),
    )

    print(
        "Claim fields:",
        list(claims[0].keys()),
    )

    valid = (
        missing_documents == 0
        and invalid_sentence_indices == 0
        and conflicting_document_labels == 0
    )

    print(
        "\nDataset validation:",
        "PASSED" if valid else "REVIEW REQUIRED",
    )

    print("Model inference performed: False")

    print("Dataset modified: False")

    print("=" * 75)


if __name__ == "__main__":

    main()
