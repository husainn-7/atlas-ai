
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class APISchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )


ModelChoice = Literal["primary", "light"]


class StructuredResearchRequest(APISchema):

    objective: str = Field(
        min_length=5,
        max_length=4000,
    )

    model: ModelChoice = "light"


class WorkflowResearchRequest(APISchema):

    objective: str = Field(
        min_length=5,
        max_length=4000,
    )

    model: ModelChoice = "light"

    depth: Literal[
        "quick",
        "standard",
        "deep",
    ] = "quick"

    max_revisions: int = Field(
        default=0,
        ge=0,
        le=2,
        strict=True,
    )

    confirmed: bool = Field(
        default=False,
        strict=True,
    )
