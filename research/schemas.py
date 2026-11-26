
import re

from typing import Literal

from urllib.parse import urlparse

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from research.config import (
    DEFAULT_SEARCH_RESULTS,
    MAX_SEARCH_RESULTS,
    MAX_RESEARCH_QUERY_LENGTH,
    MIN_RESEARCH_QUERY_LENGTH,
    MAX_SOURCE_TITLE_LENGTH,
    MAX_SOURCE_ABSTRACT_LENGTH,
    MAX_SOURCE_AUTHORS,
    MAX_AUTHOR_NAME_LENGTH,
)


# =========================================
# BASE SCHEMA
# =========================================

class ResearchSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )


# =========================================
# RESEARCH PROVIDER TYPES
# =========================================

ProviderName = Literal[
    "arxiv",
    "crossref",
]

SourceType = Literal[
    "preprint",
    "journal_article",
    "conference_paper",
    "book",
    "book_chapter",
    "other",
]


# =========================================
# RESEARCH SEARCH REQUEST
# =========================================

class ResearchSearchRequest(ResearchSchema):

    query: str = Field(
        min_length=MIN_RESEARCH_QUERY_LENGTH,
        max_length=MAX_RESEARCH_QUERY_LENGTH,
    )

    max_results: int = Field(
        default=DEFAULT_SEARCH_RESULTS,
        ge=1,
        le=MAX_SEARCH_RESULTS,
        strict=True,
    )

    providers: list[ProviderName] = Field(
        default_factory=lambda: [
            "arxiv",
            "crossref",
        ],
        min_length=1,
        max_length=2,
    )

    @field_validator("providers")
    @classmethod
    def validate_providers(cls, value):

        if len(value) != len(set(value)):

            raise ValueError(
                "Duplicate research providers."
            )

        return value


# =========================================
# RESEARCH AUTHOR
# =========================================

class ResearchAuthor(ResearchSchema):

    name: str = Field(
        min_length=1,
        max_length=MAX_AUTHOR_NAME_LENGTH,
    )

    affiliation: str | None = Field(
        default=None,
        max_length=1000,
    )

    orcid: str | None = Field(
        default=None,
        max_length=100,
    )


# =========================================
# ACADEMIC RESEARCH SOURCE
# =========================================

class ResearchSource(ResearchSchema):

    source_id: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )

    provider: ProviderName

    provider_id: str = Field(
        min_length=1,
        max_length=1000,
    )

    title: str = Field(
        min_length=1,
        max_length=MAX_SOURCE_TITLE_LENGTH,
    )

    authors: list[ResearchAuthor] = Field(
        default_factory=list,
        max_length=MAX_SOURCE_AUTHORS,
    )

    abstract: str | None = Field(
        default=None,
        max_length=MAX_SOURCE_ABSTRACT_LENGTH,
    )

    publication_year: int | None = Field(
        default=None,
        ge=1000,
        le=2100,
        strict=True,
    )

    publication_date: str | None = Field(
        default=None,
        max_length=50,
    )

    source_type: SourceType = "other"

    doi: str | None = Field(
        default=None,
        max_length=1000,
    )

    arxiv_id: str | None = Field(
        default=None,
        max_length=100,
    )

    url: str = Field(
        min_length=1,
        max_length=2000,
    )

    pdf_url: str | None = Field(
        default=None,
        max_length=2000,
    )

    venue: str | None = Field(
        default=None,
        max_length=1000,
    )

    citation_count: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )

    categories: list[str] = Field(
        default_factory=list,
        max_length=50,
    )

    retrieved_at: str = Field(
        min_length=1,
        max_length=50,
    )

    peer_reviewed: bool | None = None

    independently_verified: Literal[False] = False

    @field_validator("url", "pdf_url")
    @classmethod
    def validate_url(cls, value):

        if value is None:

            return value

        parsed = urlparse(value)

        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):

            raise ValueError(
                "A valid HTTPS source URL is required."
            )

        return value

    @field_validator("doi")
    @classmethod
    def normalise_doi(cls, value):

        if value is None:

            return None

        value = value.strip().lower()

        for prefix in (
            "https://doi.org/",
            "http://doi.org/",
            "https://dx.doi.org/",
            "doi:",
        ):

            if value.startswith(prefix):

                value = value[len(prefix):].strip()

                break

        if not re.fullmatch(
            r"10\.\d{4,9}/\S+",
            value,
        ):

            raise ValueError(
                "Invalid DOI identifier."
            )

        return value


# =========================================
# PROVIDER EXECUTION RESULT
# =========================================

class ProviderSearchResult(ResearchSchema):

    provider: ProviderName

    query: str

    status: Literal[
        "success",
        "failed",
    ]

    sources: list[ResearchSource] = Field(
        default_factory=list,
        max_length=MAX_SEARCH_RESULTS,
    )

    retrieved_count: int = Field(
        ge=0,
        le=MAX_SEARCH_RESULTS,
    )

    duration_seconds: float = Field(ge=0)

    warnings: list[str] = Field(
        default_factory=list,
        max_length=50,
    )

    error: str | None = Field(
        default=None,
        max_length=2000,
    )

    @model_validator(mode="after")
    def validate_result(self):

        if self.retrieved_count != len(self.sources):

            raise ValueError(
                "Retrieved source count mismatch."
            )

        if any(
            source.provider != self.provider
            for source in self.sources
        ):

            raise ValueError(
                "Source provider mismatch."
            )

        if self.status == "failed":

            if self.sources:

                raise ValueError(
                    "Failed searches cannot contain sources."
                )

            if not self.error:

                raise ValueError(
                    "Failed searches require error details."
                )

        elif self.error is not None:

            raise ValueError(
                "Successful searches cannot contain errors."
            )

        return self


# =========================================
# UNIFIED RESEARCH SEARCH RESPONSE
# =========================================

class ResearchSearchResponse(ResearchSchema):

    query: str

    sources: list[ResearchSource] = Field(
        default_factory=list,
        max_length=MAX_SEARCH_RESULTS * 2,
    )

    provider_results: list[ProviderSearchResult] = Field(
        min_length=1,
        max_length=2,
    )

    total_sources: int = Field(ge=0)

    duplicates_removed: int = Field(ge=0)

    duration_seconds: float = Field(ge=0)

    status: Literal[
        "success",
        "partial_success",
        "failed",
    ]

    independently_verified: Literal[False] = False

    @model_validator(mode="after")
    def validate_response(self):

        if self.total_sources != len(self.sources):

            raise ValueError(
                "Total source count mismatch."
            )

        source_ids = [
            source.source_id
            for source in self.sources
        ]

        if len(source_ids) != len(set(source_ids)):

            raise ValueError(
                "Duplicate source identifiers."
            )

        providers = [
            result.provider
            for result in self.provider_results
        ]

        if len(providers) != len(set(providers)):

            raise ValueError(
                "Duplicate provider results."
            )

        successful = sum(
            result.status == "success"
            for result in self.provider_results
        )

        if successful == len(self.provider_results):

            expected_status = "success"

        elif successful == 0:

            expected_status = "failed"

        else:

            expected_status = "partial_success"

        if self.status != expected_status:

            raise ValueError(
                "Search status is inconsistent "
                "with provider results."
            )

        if self.status == "failed" and self.sources:

            raise ValueError(
                "Failed searches cannot contain sources."
            )

        return self
