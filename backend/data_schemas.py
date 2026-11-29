
from typing import Literal

from pydantic import Field, model_validator

from backend.schemas import APISchema, ModelChoice

from memory.schemas import RecordType


class IndexRequest(APISchema):

    confirmed: bool = Field(
        default=False,
        strict=True,
    )


class SemanticSearchRequest(APISchema):

    query: str = Field(
        min_length=1,
        max_length=4000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        strict=True,
    )

    minimum_score: float = Field(
        default=0.25,
        ge=-1,
        le=1,
    )


class RAGRequest(APISchema):

    query: str = Field(
        min_length=1,
        max_length=1000,
    )

    model: ModelChoice = "light"

    confirmed: bool = Field(
        default=False,
        strict=True,
    )


class EvidenceAPIRequest(APISchema):

    claim: str = Field(
        min_length=1,
        max_length=1000,
    )

    source: Literal[
        "local",
        "academic",
        "combined",
    ] = "local"

    academic_query: str | None = Field(
        default=None,
        min_length=3,
        max_length=500,
    )

    model: ModelChoice = "light"

    assessment_method: Literal[
        "llm",
        "nli",
    ] = "llm"

    nli_profile: Literal[
        "lightweight",
        "scientific",
    ] = "lightweight"

    confirmed: bool = Field(
        default=False,
        strict=True,
    )

    external_confirmed: bool = Field(
        default=False,
        strict=True,
    )

    @model_validator(mode="after")
    def validate_external_query(self):

        if self.source != "local":

            query = self.academic_query or self.claim

            if not 3 <= len(query) <= 500:

                raise ValueError(
                    "Academic queries require "
                    "3 to 500 characters."
                )

        return self


class SaveResearchRequest(APISchema):

    record_type: RecordType

    query: str = Field(
        min_length=1,
        max_length=4000,
    )

    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=250,
    )

    payload: dict

    tags: list[str] = Field(
        default_factory=list,
        max_length=10,
    )

    model_name: str | None = Field(
        default=None,
        max_length=200,
    )

    confirmed: bool = Field(
        default=False,
        strict=True,
    )


class DeleteResearchRequest(APISchema):

    confirmed: bool = Field(
        default=False,
        strict=True,
    )


class ExportResearchRequest(APISchema):

    record_id: str = Field(
        pattern=r"^[a-f0-9]{32}$",
    )

    file_format: Literal[
        "json",
        "markdown",
    ] = "json"

    confirmed: bool = Field(
        default=False,
        strict=True,
    )
