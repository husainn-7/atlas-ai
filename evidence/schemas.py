
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class EvidenceSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )


EvidenceOrigin = Literal[
    "local_document",
    "arxiv",
    "crossref",
]


EvidenceContentType = Literal[
    "document_passage",
    "abstract",
    "bibliographic_metadata",
]


ClaimSupportStatus = Literal[
    "supported",
    "partially_supported",
    "contradicted",
    "insufficient_evidence",
    "unassessed",
]


# =========================================
# EVIDENCE SOURCE PROVENANCE
# =========================================

class EvidenceSource(EvidenceSchema):

    source_id: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )

    origin: EvidenceOrigin

    title: str = Field(
        min_length=1,
        max_length=2000,
    )

    authors: list[str] = Field(
        default_factory=list,
        max_length=100,
    )

    publication_year: int | None = Field(
        default=None,
        ge=1000,
        le=2100,
        strict=True,
    )

    url: str | None = Field(
        default=None,
        max_length=2000,
    )

    doi: str | None = None

    arxiv_id: str | None = None

    document_id: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )

    filename: str | None = None

    independently_verified: Literal[False] = False

    @model_validator(mode="after")
    def validate_origin(self):

        if self.origin == "local_document":

            if not self.document_id or not self.filename:

                raise ValueError(
                    "Local evidence requires document provenance."
                )

        elif not self.url:

            raise ValueError(
                "Academic evidence requires a source URL."
            )

        return self


# =========================================
# EVIDENCE CONTENT
# =========================================

class EvidenceItem(EvidenceSchema):

    evidence_id: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )

    source: EvidenceSource

    content_type: EvidenceContentType

    text: str = Field(
        min_length=1,
        max_length=20000,
    )

    page_number: int | None = Field(
        default=None,
        ge=1,
    )

    chunk_id: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )

    start_character: int | None = Field(
        default=None,
        ge=0,
    )

    end_character: int | None = Field(
        default=None,
        gt=0,
    )

    relevance_score: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
    )

    retrieved_at: str = Field(
        min_length=1,
        max_length=50,
    )

    @model_validator(mode="after")
    def validate_provenance(self):

        if self.source.origin == "local_document":

            if self.content_type != "document_passage":

                raise ValueError(
                    "Local evidence must be a document passage."
                )

            if any(
                value is None
                for value in (
                    self.page_number,
                    self.chunk_id,
                    self.start_character,
                    self.end_character,
                )
            ):

                raise ValueError(
                    "Incomplete document passage provenance."
                )

            if self.end_character <= self.start_character:

                raise ValueError(
                    "Invalid evidence character offsets."
                )

            if (
                self.end_character
                - self.start_character
                != len(self.text)
            ):

                raise ValueError(
                    "Evidence text length does not match offsets."
                )

        else:

            if self.content_type == "document_passage":

                raise ValueError(
                    "Academic metadata is not full-text evidence."
                )

            if any(
                value is not None
                for value in (
                    self.page_number,
                    self.chunk_id,
                    self.start_character,
                    self.end_character,
                )
            ):

                raise ValueError(
                    "Academic metadata cannot contain "
                    "local document offsets."
                )

        return self


# =========================================
# EVIDENCE COLLECTION
# =========================================

class EvidenceCollection(EvidenceSchema):

    query: str = Field(
        min_length=1,
        max_length=4000,
    )

    items: list[EvidenceItem] = Field(
        default_factory=list,
        max_length=100,
    )

    total_evidence: int = Field(ge=0)

    duration_seconds: float = Field(ge=0)

    warnings: list[str] = Field(
        default_factory=list,
        max_length=50,
    )

    independently_verified: Literal[False] = False

    @model_validator(mode="after")
    def validate_collection(self):

        if self.total_evidence != len(self.items):

            raise ValueError(
                "Evidence count mismatch."
            )

        identifiers = [
            item.evidence_id
            for item in self.items
        ]

        if len(identifiers) != len(set(identifiers)):

            raise ValueError(
                "Duplicate evidence identifiers."
            )

        return self


# =========================================
# CLAIM ASSESSMENT
# =========================================

class EvidenceQuotation(EvidenceSchema):

    evidence_id: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )

    relation: Literal["supports", "contradicts"]

    quote: str = Field(
        min_length=10,
        max_length=700,
    )


class ClaimAssessment(EvidenceSchema):

    claim: str = Field(
        min_length=1,
        max_length=1000,
    )

    status: ClaimSupportStatus

    supporting_evidence_ids: list[str] = Field(
        default_factory=list,
        max_length=10,
    )

    contradicting_evidence_ids: list[str] = Field(
        default_factory=list,
        max_length=10,
    )

    explanation: str = Field(
        min_length=1,
        max_length=1500,
    )

    limitations: list[str] = Field(
        default_factory=list,
        max_length=5,
    )

    independently_verified: Literal[False] = False

    quotations: list[EvidenceQuotation] = Field(
        default_factory=list,
        max_length=10,
    )

    @model_validator(mode="after")
    def validate_assessment(self):

        supporting = self.supporting_evidence_ids

        contradicting = self.contradicting_evidence_ids

        if len(supporting) != len(set(supporting)):

            raise ValueError(
                "Duplicate supporting evidence identifiers."
            )

        if len(contradicting) != len(set(contradicting)):

            raise ValueError(
                "Duplicate contradicting evidence identifiers."
            )

        if set(supporting).intersection(contradicting):

            raise ValueError(
                "Evidence reference categories overlap."
            )

        if self.status in {
            "supported",
            "partially_supported",
        } and not supporting:

            raise ValueError(
                "Supported assessments require evidence."
            )

        if self.status == "supported" and contradicting:

            raise ValueError(
                "Fully supported assessments cannot "
                "contain unresolved contradictory evidence."
            )

        if self.status == "contradicted" and not contradicting:

            raise ValueError(
                "Contradicted claims require evidence."
            )

        quoted_ids = [
            quotation.evidence_id
            for quotation in self.quotations
        ]

        if len(quoted_ids) != len(set(quoted_ids)):

            raise ValueError(
                "Duplicate evidence quotations."
            )

        for quotation in self.quotations:

            expected = (
                supporting
                if quotation.relation == "supports"
                else contradicting
            )

            if quotation.evidence_id not in expected:

                raise ValueError(
                    "Quotation classification mismatch."
                )

        if self.quotations and set(quoted_ids) != (
            set(supporting) | set(contradicting)
        ):

            raise ValueError(
                "Incomplete evidence quotation coverage."
            )

        if self.status == "unassessed" and (
            supporting or contradicting
        ):

            raise ValueError(
                "Unassessed claims cannot contain "
                "classified evidence."
            )

        return self


# =========================================
# VERIFIED REFERENCE CONSISTENCY
# =========================================

class EvidenceAssessmentReport(EvidenceSchema):

    query: str = Field(
        min_length=1,
        max_length=4000,
    )

    evidence: EvidenceCollection

    assessments: list[ClaimAssessment] = Field(
        min_length=1,
        max_length=10,
    )

    duration_seconds: float = Field(ge=0)

    independently_verified: Literal[False] = False

    @model_validator(mode="after")
    def validate_references(self):

        if self.query != self.evidence.query:

            raise ValueError(
                "Evidence collection query mismatch."
            )

        available = {
            item.evidence_id: item
            for item in self.evidence.items
        }

        for assessment in self.assessments:

            references = (
                assessment.supporting_evidence_ids
                + assessment.contradicting_evidence_ids
            )

            for reference in references:

                if reference not in available:

                    raise ValueError(
                        f"Unknown evidence identifier: {reference}"
                    )

                if available[reference].content_type == (
                    "bibliographic_metadata"
                ):

                    raise ValueError(
                        "Bibliographic metadata alone cannot "
                        "be classified as claim-support evidence."
                    )

            for quotation in assessment.quotations:

                item = available[quotation.evidence_id]

                if quotation.quote not in item.text:

                    raise ValueError(
                        "Quotation does not match original evidence."
                    )

        return self
