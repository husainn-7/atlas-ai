
"""Validated schemas for the ATLAS SciFact benchmark."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from evidence.nli_config import (
    NLI_MAX_PREMISE_CHARACTERS,
    NLI_MAX_HYPOTHESIS_CHARACTERS,
)


class SciFactSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )


class SciFactCase(SciFactSchema):
    """One externally annotated evidence rationale."""

    case_id: str = Field(
        min_length=1,
        max_length=50,
        pattern=r"^[a-zA-Z0-9_-]+$",
    )

    claim_id: int = Field(ge=0)

    document_id: int = Field(ge=0)

    rationale_index: int = Field(ge=0)

    document_title: str = Field(
        min_length=1,
        max_length=5000,
    )

    sentence_indices: list[int] = Field(
        min_length=1,
        max_length=200,
    )

    premise: str = Field(
        min_length=1,
        max_length=NLI_MAX_PREMISE_CHARACTERS,
    )

    hypothesis: str = Field(
        min_length=1,
        max_length=NLI_MAX_HYPOTHESIS_CHARACTERS,
    )

    original_label: Literal[
        "SUPPORT",
        "CONTRADICT",
    ]

    expected_label: Literal[
        "entailment",
        "contradiction",
    ]

    @model_validator(mode="after")
    def validate_annotation(self):

        if any(
            index < 0
            for index in self.sentence_indices
        ):

            raise ValueError(
                "Negative sentence index."
            )

        if self.sentence_indices != sorted(
            set(self.sentence_indices)
        ):

            raise ValueError(
                "Sentence indices must be unique "
                "and ordered."
            )

        label_mapping = {
            "SUPPORT": "entailment",
            "CONTRADICT": "contradiction",
        }

        if (
            self.expected_label
            != label_mapping[self.original_label]
        ):

            raise ValueError(
                "Inconsistent SciFact label mapping."
            )

        expected_id = (
            f"scifact_{self.claim_id}_"
            f"{self.document_id}_"
            f"{self.rationale_index}"
        )

        if self.case_id != expected_id:

            raise ValueError(
                "Invalid case provenance identifier."
            )

        return self


class SciFactDataset(SciFactSchema):
    """External benchmark dataset with provenance."""

    name: Literal["SciFact"]

    adapter_version: Literal["1.0.0"]

    source_split: Literal["development"]

    evaluation_unit: Literal["gold_rationale"]

    archive_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )

    corpus_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )

    claims_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )

    total_source_claims: int = Field(ge=1)

    claims_with_evidence: int = Field(ge=1)

    claims_without_evidence: int = Field(ge=0)

    annotated_document_pairs: int = Field(ge=1)

    total_source_rationales: int = Field(ge=1)

    excluded_rationales: int = Field(ge=0)

    cases: list[SciFactCase] = Field(
        min_length=1,
        max_length=10000,
    )

    @model_validator(mode="after")
    def validate_dataset(self):

        if (
            self.claims_with_evidence
            + self.claims_without_evidence
            != self.total_source_claims
        ):

            raise ValueError(
                "Inconsistent claim counts."
            )

        if (
            len(self.cases)
            + self.excluded_rationales
            != self.total_source_rationales
        ):

            raise ValueError(
                "Inconsistent rationale counts."
            )

        identifiers = [
            case.case_id
            for case in self.cases
        ]

        if len(identifiers) != len(
            set(identifiers)
        ):

            raise ValueError(
                "Duplicate SciFact case identifiers."
            )

        claim_ids = {
            case.claim_id
            for case in self.cases
        }

        document_pairs = {
            (case.claim_id, case.document_id)
            for case in self.cases
        }

        if len(claim_ids) > self.claims_with_evidence:

            raise ValueError(
                "Inconsistent annotated claim count."
            )

        if (
            len(document_pairs)
            > self.annotated_document_pairs
        ):

            raise ValueError(
                "Inconsistent document-pair count."
            )

        if self.excluded_rationales == 0:

            if (
                len(claim_ids)
                != self.claims_with_evidence
            ):

                raise ValueError(
                    "Missing annotated claims."
                )

            if (
                len(document_pairs)
                != self.annotated_document_pairs
            ):

                raise ValueError(
                    "Missing annotated document pairs."
                )

        pair_labels = {}

        for case in self.cases:

            pair = (
                case.claim_id,
                case.document_id,
            )

            previous = pair_labels.setdefault(
                pair,
                case.expected_label,
            )

            if previous != case.expected_label:

                raise ValueError(
                    "Conflicting document annotations."
                )

        return self
