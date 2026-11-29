
"""Regression tests for the ATLAS SciFact dataset adapter."""

from copy import deepcopy

import pytest

from pydantic import ValidationError

from benchmarks.scifact_adapter import (
    SciFactAdapterError,
    adapt_records,
    build_corpus,
    extract_premise,
    validate_identifier,
    validate_text,
)

from benchmarks.scifact_schemas import (
    SciFactCase,
    SciFactDataset,
)


TEST_HASH = "a" * 64


# =========================================
# FIXTURES
# =========================================

@pytest.fixture
def documents():

    return [
        {
            "doc_id": 100,
            "title": "Experimental treatment outcomes",
            "abstract": [
                "The treatment reduced inflammation.",
                "The experiment included 100 patients.",
                "No improvement in mobility was observed.",
            ],
            "structured": False,
        },
        {
            "doc_id": 200,
            "title": "Secondary experimental findings",
            "abstract": [
                "The treatment did not reduce inflammation.",
                "The experiment lasted six months.",
            ],
            "structured": False,
        },
    ]


@pytest.fixture
def claims():

    return [
        {
            "id": 1,
            "claim": "The treatment reduced inflammation.",
            "evidence": {
                "100": [
                    {
                        "sentences": [0],
                        "label": "SUPPORT",
                    },
                    {
                        "sentences": [0, 1],
                        "label": "SUPPORT",
                    },
                ],
                "200": [
                    {
                        "sentences": [0],
                        "label": "CONTRADICT",
                    }
                ],
            },
            "cited_doc_ids": [100, 200],
        },
        {
            "id": 2,
            "claim": "The treatment improved survival.",
            "evidence": {},
            "cited_doc_ids": [100],
        },
    ]


def adapt(documents, claims):

    return adapt_records(
        documents=documents,
        claims=claims,
        archive_sha256=TEST_HASH,
        corpus_sha256=TEST_HASH,
        claims_sha256=TEST_HASH,
    )


@pytest.fixture
def dataset(documents, claims):

    result, exclusions = adapt(
        documents,
        claims,
    )

    assert exclusions == []

    return result


# =========================================
# IDENTIFIER VALIDATION
# =========================================

class TestIdentifiers:

    @pytest.mark.parametrize(
        "value",
        [0, 1, 100, 999999],
    )
    def test_valid_identifier(self, value):

        assert validate_identifier(value) == value

    @pytest.mark.parametrize(
        "value",
        [
            -1,
            True,
            False,
            None,
            "100",
            1.5,
            [],
            {},
        ],
    )
    def test_invalid_identifier(self, value):

        with pytest.raises(SciFactAdapterError):

            validate_identifier(value)


# =========================================
# SOURCE TEXT VALIDATION
# =========================================

class TestSourceText:

    def test_valid_text(self):

        assert validate_text(
            "Scientific evidence."
        ) == "Scientific evidence."

    def test_original_whitespace_preserved(self):

        assert validate_text(
            " Evidence "
        ) == " Evidence "

    @pytest.mark.parametrize(
        "value",
        [
            "",
            "   ",
            None,
            123,
            [],
            {},
        ],
    )
    def test_invalid_text(self, value):

        with pytest.raises(SciFactAdapterError):

            validate_text(value)


# =========================================
# CORPUS VALIDATION
# =========================================

class TestCorpus:

    def test_corpus_index(self, documents):

        corpus = build_corpus(documents)

        assert set(corpus) == {100, 200}

    def test_duplicate_documents(self, documents):

        documents.append(
            deepcopy(documents[0])
        )

        with pytest.raises(SciFactAdapterError):

            build_corpus(documents)

    def test_invalid_document_identifier(
        self,
        documents,
    ):

        documents[0]["doc_id"] = -1

        with pytest.raises(SciFactAdapterError):

            build_corpus(documents)

    def test_empty_document_title(self, documents):

        documents[0]["title"] = ""

        with pytest.raises(SciFactAdapterError):

            build_corpus(documents)

    def test_invalid_abstract_type(self, documents):

        documents[0]["abstract"] = "Invalid"

        with pytest.raises(SciFactAdapterError):

            build_corpus(documents)

    def test_invalid_abstract_sentence(
        self,
        documents,
    ):

        documents[0]["abstract"].append(None)

        with pytest.raises(SciFactAdapterError):

            build_corpus(documents)


# =========================================
# EVIDENCE EXTRACTION
# =========================================

class TestEvidenceExtraction:

    def test_single_sentence(self, documents):

        premise, indices = extract_premise(
            documents[0],
            [0],
        )

        assert premise == (
            "The treatment reduced inflammation."
        )

        assert indices == [0]

    def test_multiple_sentences(self, documents):

        premise, indices = extract_premise(
            documents[0],
            [0, 1],
        )

        assert premise == (
            "The treatment reduced inflammation. "
            "The experiment included 100 patients."
        )

        assert indices == [0, 1]

    def test_sentence_order_restored(
        self,
        documents,
    ):

        premise, indices = extract_premise(
            documents[0],
            [2, 0],
        )

        assert indices == [0, 2]

        assert premise == (
            "The treatment reduced inflammation. "
            "No improvement in mobility was observed."
        )

    @pytest.mark.parametrize(
        "indices",
        [
            [],
            None,
            [True],
            [-1],
            [3],
            [100],
            ["0"],
            [0.5],
            [0, 0],
            "0",
        ],
    )
    def test_invalid_sentence_indices(
        self,
        documents,
        indices,
    ):

        with pytest.raises(SciFactAdapterError):

            extract_premise(
                documents[0],
                indices,
            )


# =========================================
# DATASET ADAPTATION
# =========================================

class TestAdaptation:

    def test_dataset_type(self, dataset):

        assert isinstance(
            dataset,
            SciFactDataset,
        )

    def test_dataset_metadata(self, dataset):

        assert dataset.name == "SciFact"

        assert dataset.source_split == "development"

        assert (
            dataset.evaluation_unit
            == "gold_rationale"
        )

    def test_claim_counts(self, dataset):

        assert dataset.total_source_claims == 2

        assert dataset.claims_with_evidence == 1

        assert dataset.claims_without_evidence == 1

    def test_document_pair_count(self, dataset):

        assert dataset.annotated_document_pairs == 2

    def test_rationale_count(self, dataset):

        assert dataset.total_source_rationales == 3

        assert len(dataset.cases) == 3

    def test_no_excluded_rationales(self, dataset):

        assert dataset.excluded_rationales == 0

    def test_support_mapping(self, dataset):

        cases = [
            case
            for case in dataset.cases
            if case.original_label == "SUPPORT"
        ]

        assert len(cases) == 2

        assert all(
            case.expected_label == "entailment"
            for case in cases
        )

    def test_contradiction_mapping(self, dataset):

        cases = [
            case
            for case in dataset.cases
            if case.original_label == "CONTRADICT"
        ]

        assert len(cases) == 1

        assert (
            cases[0].expected_label
            == "contradiction"
        )

    def test_no_fabricated_neutral_cases(
        self,
        dataset,
    ):

        assert all(
            case.expected_label != "neutral"
            for case in dataset.cases
        )

    def test_unannotated_claim_excluded(
        self,
        dataset,
    ):

        assert all(
            case.claim_id != 2
            for case in dataset.cases
        )

    def test_provenance_identifier(self, dataset):

        assert (
            dataset.cases[0].case_id
            == "scifact_1_100_0"
        )

    def test_document_provenance(self, dataset):

        case = dataset.cases[0]

        assert case.claim_id == 1

        assert case.document_id == 100

        assert case.rationale_index == 0

        assert case.sentence_indices == [0]

    def test_source_fingerprints(self, dataset):

        assert dataset.archive_sha256 == TEST_HASH

        assert dataset.corpus_sha256 == TEST_HASH

        assert dataset.claims_sha256 == TEST_HASH

    def test_source_records_unchanged(
        self,
        documents,
        claims,
    ):

        original_documents = deepcopy(documents)

        original_claims = deepcopy(claims)

        adapt(documents, claims)

        assert documents == original_documents

        assert claims == original_claims

    def test_duplicate_claims(
        self,
        documents,
        claims,
    ):

        claims.append(deepcopy(claims[0]))

        with pytest.raises(SciFactAdapterError):

            adapt(documents, claims)

    def test_missing_document(
        self,
        documents,
        claims,
    ):

        documents.pop()

        with pytest.raises(SciFactAdapterError):

            adapt(documents, claims)

    def test_unsupported_label(
        self,
        documents,
        claims,
    ):

        claims[0]["evidence"]["100"][0][
            "label"
        ] = "NEUTRAL"

        with pytest.raises(SciFactAdapterError):

            adapt(documents, claims)

    def test_conflicting_document_labels(
        self,
        documents,
        claims,
    ):

        claims[0]["evidence"]["100"][1][
            "label"
        ] = "CONTRADICT"

        with pytest.raises(SciFactAdapterError):

            adapt(documents, claims)

    def test_missing_rationales(
        self,
        documents,
        claims,
    ):

        claims[0]["evidence"]["100"] = []

        with pytest.raises(SciFactAdapterError):

            adapt(documents, claims)

    def test_invalid_evidence_mapping(
        self,
        documents,
        claims,
    ):

        claims[0]["evidence"] = []

        with pytest.raises(SciFactAdapterError):

            adapt(documents, claims)

    def test_oversized_premise_excluded(
        self,
        documents,
        claims,
    ):

        documents[0]["abstract"][1] = "A" * 2001

        result, exclusions = adapt(
            documents,
            claims,
        )

        assert result.total_source_rationales == 3

        assert result.excluded_rationales == 1

        assert len(result.cases) == 2

        assert len(exclusions) == 1

        assert (
            exclusions[0]["case_id"]
            == "scifact_1_100_1"
        )

    def test_deterministic_adaptation(
        self,
        documents,
        claims,
    ):

        first, _ = adapt(documents, claims)

        second, _ = adapt(documents, claims)

        assert first == second


# =========================================
# CASE SCHEMA VALIDATION
# =========================================

class TestCaseSchema:

    @pytest.mark.parametrize(
        "field,value",
        [
            ("claim_id", -1),
            ("document_id", -1),
            ("rationale_index", -1),
            ("case_id", "incorrect"),
            ("premise", ""),
            ("hypothesis", ""),
            ("original_label", "UNKNOWN"),
            ("expected_label", "neutral"),
            ("expected_label", "contradiction"),
            ("sentence_indices", []),
            ("sentence_indices", [-1]),
            ("sentence_indices", [1, 0]),
            ("sentence_indices", [0, 0]),
        ],
    )
    def test_invalid_case(
        self,
        dataset,
        field,
        value,
    ):

        data = dataset.cases[0].model_dump()

        data[field] = value

        with pytest.raises(ValidationError):

            SciFactCase.model_validate(data)

    def test_unknown_field_rejected(
        self,
        dataset,
    ):

        data = dataset.cases[0].model_dump()

        data["unknown_field"] = True

        with pytest.raises(ValidationError):

            SciFactCase.model_validate(data)

    def test_case_roundtrip(self, dataset):

        original = dataset.cases[0]

        restored = SciFactCase.model_validate_json(
            original.model_dump_json()
        )

        assert restored == original


# =========================================
# DATASET SCHEMA VALIDATION
# =========================================

class TestDatasetSchema:

    @pytest.mark.parametrize(
        "field,value",
        [
            ("archive_sha256", "invalid"),
            ("corpus_sha256", "invalid"),
            ("claims_sha256", "invalid"),
            ("source_split", "test"),
            ("evaluation_unit", "claim"),
            ("total_source_claims", 100),
            ("claims_with_evidence", 10),
            ("claims_without_evidence", 10),
            ("annotated_document_pairs", 1),
            ("annotated_document_pairs", 10),
            ("total_source_rationales", 20),
            ("excluded_rationales", 10),
        ],
    )
    def test_invalid_dataset(
        self,
        dataset,
        field,
        value,
    ):

        data = dataset.model_dump()

        data[field] = value

        with pytest.raises(ValidationError):

            SciFactDataset.model_validate(data)

    def test_duplicate_case_identifier(
        self,
        dataset,
    ):

        data = dataset.model_dump()

        data["cases"].append(
            deepcopy(data["cases"][0])
        )

        data["total_source_rationales"] += 1

        with pytest.raises(ValidationError):

            SciFactDataset.model_validate(data)

    def test_missing_rationale(self, dataset):

        data = dataset.model_dump()

        data["cases"].pop()

        with pytest.raises(ValidationError):

            SciFactDataset.model_validate(data)

    def test_dataset_roundtrip(self, dataset):

        restored = SciFactDataset.model_validate_json(
            dataset.model_dump_json()
        )

        assert restored == dataset
