
from typing import Literal

from pydantic import Field

from retrieval.schemas import (
    RetrievalSchema,
    SourceReference,
)


class EvidencePassage(RetrievalSchema):

    source_id: str = Field(
        pattern=r"^S[1-9][0-9]*$",
    )

    source: SourceReference

    text: str = Field(min_length=1)

    similarity_score: float = Field(
        ge=-1.0,
        le=1.0,
    )


class ResearchContext(RetrievalSchema):

    query: str = Field(
        min_length=1,
        max_length=4000,
    )

    passages: list[EvidencePassage]

    context_text: str

    context_characters: int = Field(ge=0)

    omitted_passages: int = Field(ge=0)


class GroundedClaim(RetrievalSchema):

    statement: str = Field(
        min_length=1,
        max_length=600,
    )

    source_ids: list[str] = Field(
        min_length=1,
        max_length=5,
    )


class GroundedDraft(RetrievalSchema):

    claims: list[GroundedClaim] = Field(
        max_length=3,
    )

    limitations: list[str] = Field(
        max_length=3,
    )

    @property
    def answerable(self) -> bool:

        return bool(self.claims)


class GroundedAnswer(RetrievalSchema):

    query: str

    answer: str

    claims: list[GroundedClaim]

    citations: list[EvidencePassage]

    limitations: list[str]

    status: Literal[
        "document_grounded",
        "insufficient_evidence",
    ]

    retrieved_count: int = Field(ge=0)

    context_characters: int = Field(ge=0)

    generation_performed: bool

    independently_verified: bool = False

    model_name: str

    duration_seconds: float = Field(ge=0)

    prompt_tokens: int = Field(
        default=0,
        ge=0,
    )

    completion_tokens: int = Field(
        default=0,
        ge=0,
    )
