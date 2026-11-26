
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


DocumentFormat = Literal["pdf", "txt", "md"]


class DocumentSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


class DocumentMetadata(DocumentSchema):

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )

    filename: str = Field(min_length=1)

    file_format: DocumentFormat

    file_size_bytes: int = Field(gt=0)

    page_count: int = Field(ge=1)

    title: str | None = None

    author: str | None = None

    imported_at: str

    extraction_method: str


class DocumentPage(DocumentSchema):

    page_number: int = Field(ge=1)

    text: str

    character_count: int = Field(ge=0)

    word_count: int = Field(ge=0)


class ExtractedDocument(DocumentSchema):

    metadata: DocumentMetadata

    pages: list[DocumentPage] = Field(
        min_length=1,
    )

    total_characters: int = Field(ge=0)

    total_words: int = Field(ge=0)

    extraction_duration_seconds: float = Field(
        ge=0,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )


class DocumentChunk(DocumentSchema):

    chunk_id: str

    document_id: str

    filename: str

    page_number: int = Field(ge=1)

    chunk_index: int = Field(ge=0)

    text: str = Field(min_length=1)

    start_character: int = Field(ge=0)

    end_character: int = Field(gt=0)

    character_count: int = Field(gt=0)

    word_count: int = Field(gt=0)
