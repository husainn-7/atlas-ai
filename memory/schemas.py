
import json

from typing import Literal, Any

from datetime import datetime, timezone

from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from memory.config import (
    MAX_RECORD_BYTES,
    MAX_RECORD_TITLE_LENGTH,
    MAX_RECORD_QUERY_LENGTH,
    MAX_RECORD_TAGS,
    MAX_TAG_LENGTH,
    MAX_HISTORY_RESULTS,
    DEFAULT_HISTORY_RESULTS,
    MAX_HISTORY_SEARCH_LENGTH,
)


# =========================================
# SHARED MEMORY SCHEMA
# =========================================

class MemorySchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )


RecordType = Literal[
    "structured_answer",
    "research_report",
    "academic_search",
    "grounded_answer",
    "evidence_assessment",
]


def utc_timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


def create_record_id():

    return uuid4().hex


def validate_timestamp(value):

    try:

        parsed = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    except ValueError as exc:

        raise ValueError(
            "Invalid record timestamp."
        ) from exc

    if parsed.tzinfo is None:

        raise ValueError(
            "Record timestamps require timezone information."
        )

    return parsed.astimezone(
        timezone.utc
    ).isoformat()


# =========================================
# RESEARCH RECORD
# =========================================

class ResearchRecord(MemorySchema):

    record_id: str = Field(
        default_factory=create_record_id,
        pattern=r"^[a-f0-9]{32}$",
    )

    record_type: RecordType

    title: str = Field(
        min_length=1,
        max_length=MAX_RECORD_TITLE_LENGTH,
    )

    query: str = Field(
        min_length=1,
        max_length=MAX_RECORD_QUERY_LENGTH,
    )

    payload: dict[str, Any]

    tags: list[str] = Field(
        default_factory=list,
        max_length=MAX_RECORD_TAGS,
    )

    model_name: str | None = Field(
        default=None,
        max_length=200,
    )

    application_version: str = Field(
        min_length=1,
        max_length=50,
    )

    created_at: str = Field(
        default_factory=utc_timestamp,
    )

    updated_at: str = Field(
        default_factory=utc_timestamp,
    )

    independently_verified: Literal[False] = False

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, values):

        normalised = []

        for value in values:

            value = value.strip().lower()

            if not 1 <= len(value) <= MAX_TAG_LENGTH:

                raise ValueError(
                    "Invalid research record tag."
                )

            if value not in normalised:

                normalised.append(value)

        return normalised

    @field_validator("payload")
    @classmethod
    def validate_payload(cls, payload):

        if not payload:

            raise ValueError(
                "Research payload cannot be empty."
            )

        try:

            encoded = json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")

        except (
            TypeError,
            ValueError,
            OverflowError,
            RecursionError,
        ) as exc:

            raise ValueError(
                "Research payload must be JSON serialisable."
            ) from exc

        if len(encoded) > MAX_RECORD_BYTES:

            raise ValueError(
                "Research payload exceeds storage limit."
            )

        return payload

    @field_validator(
        "created_at",
        "updated_at",
    )
    @classmethod
    def validate_dates(cls, value):

        return validate_timestamp(value)

    @model_validator(mode="after")
    def validate_record(self):

        created = datetime.fromisoformat(
            self.created_at
        )

        updated = datetime.fromisoformat(
            self.updated_at
        )

        if updated < created:

            raise ValueError(
                "Updated timestamp precedes creation."
            )

        return self


# =========================================
# RESEARCH RECORD SUMMARY
# =========================================

class ResearchRecordSummary(MemorySchema):

    record_id: str = Field(
        pattern=r"^[a-f0-9]{32}$",
    )

    record_type: RecordType

    title: str = Field(
        min_length=1,
        max_length=MAX_RECORD_TITLE_LENGTH,
    )

    query: str = Field(
        min_length=1,
        max_length=MAX_RECORD_QUERY_LENGTH,
    )

    tags: list[str] = Field(
        default_factory=list,
        max_length=MAX_RECORD_TAGS,
    )

    model_name: str | None = None

    application_version: str

    created_at: str

    updated_at: str

    payload_bytes: int = Field(
        ge=0,
        le=MAX_RECORD_BYTES,
    )


# =========================================
# HISTORY SEARCH REQUEST
# =========================================

class HistorySearchRequest(MemorySchema):

    search_text: str | None = Field(
        default=None,
        max_length=MAX_HISTORY_SEARCH_LENGTH,
    )

    record_type: RecordType | None = None

    tag: str | None = Field(
        default=None,
        max_length=MAX_TAG_LENGTH,
    )

    limit: int = Field(
        default=DEFAULT_HISTORY_RESULTS,
        ge=1,
        le=MAX_HISTORY_RESULTS,
        strict=True,
    )

    offset: int = Field(
        default=0,
        ge=0,
        strict=True,
    )

    sort_order: Literal[
        "newest",
        "oldest",
    ] = "newest"

    @field_validator("tag")
    @classmethod
    def normalise_tag(cls, value):

        if value is None:

            return None

        return value.strip().lower() or None


# =========================================
# HISTORY SEARCH RESPONSE
# =========================================

class HistorySearchResponse(MemorySchema):

    records: list[ResearchRecordSummary] = Field(
        default_factory=list,
        max_length=MAX_HISTORY_RESULTS,
    )

    total_matches: int = Field(ge=0)

    returned_count: int = Field(ge=0)

    offset: int = Field(ge=0)

    limit: int = Field(
        ge=1,
        le=MAX_HISTORY_RESULTS,
    )

    duration_seconds: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_counts(self):

        if self.returned_count != len(self.records):

            raise ValueError(
                "Returned record count mismatch."
            )

        if self.returned_count > self.limit:

            raise ValueError(
                "History result limit exceeded."
            )

        if self.returned_count > self.total_matches:

            raise ValueError(
                "Invalid total history count."
            )

        identifiers = [
            record.record_id
            for record in self.records
        ]

        if len(identifiers) != len(set(identifiers)):

            raise ValueError(
                "Duplicate research record identifiers."
            )

        return self

    @property
    def has_more(self):

        return (
            self.offset + self.returned_count
            < self.total_matches
        )


# =========================================
# DATABASE STATISTICS
# =========================================

class MemoryStatistics(MemorySchema):

    total_records: int = Field(ge=0)

    records_by_type: dict[RecordType, int]

    database_size_bytes: int = Field(ge=0)

    schema_version: int = Field(ge=1)

    oldest_record_at: str | None = None

    newest_record_at: str | None = None

    @model_validator(mode="after")
    def validate_statistics(self):

        if any(
            count < 0
            for count in self.records_by_type.values()
        ):

            raise ValueError(
                "Negative research record count."
            )

        if sum(
            self.records_by_type.values()
        ) != self.total_records:

            raise ValueError(
                "Database statistics count mismatch."
            )

        return self
