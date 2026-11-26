
from pydantic import BaseModel, ConfigDict, Field


class RetrievalSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )


class EmbeddingMetadata(RetrievalSchema):

    model_name: str = Field(min_length=1)

    device: str = Field(min_length=1)

    dimensions: int = Field(gt=0)

    total_embeddings: int = Field(ge=1)

    normalised: bool

    duration_seconds: float = Field(ge=0)


class SourceReference(RetrievalSchema):

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )

    chunk_id: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )

    filename: str = Field(min_length=1)

    page_number: int = Field(ge=1)

    chunk_index: int = Field(ge=0)

    start_character: int = Field(ge=0)

    end_character: int = Field(gt=0)


class RetrievalResult(RetrievalSchema):

    rank: int = Field(ge=1)

    source: SourceReference

    text: str = Field(min_length=1)

    similarity_score: float = Field(
        ge=-1.0,
        le=1.0,
    )


class RetrievalResponse(RetrievalSchema):

    query: str = Field(
        min_length=1,
        max_length=4000,
    )

    results: list[RetrievalResult]

    total_indexed_chunks: int = Field(ge=0)

    retrieved_count: int = Field(ge=0)

    duration_seconds: float = Field(ge=0)

    embedding_model: str = Field(min_length=1)
