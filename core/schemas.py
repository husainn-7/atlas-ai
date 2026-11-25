
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from core.config import (
    MAX_RESEARCH_TASKS,
    MAX_RESEARCH_OBJECTIVE_LENGTH,
)


# =========================================
# BASE SCHEMA
# =========================================

class AtlasSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


# =========================================
# RESEARCH OBJECTIVE
# =========================================

class ResearchObjective(AtlasSchema):

    objective: str = Field(
        min_length=5,
        max_length=MAX_RESEARCH_OBJECTIVE_LENGTH,
    )

    depth: Literal[
        "quick",
        "standard",
        "deep",
    ] = "standard"


# =========================================
# RESEARCH TASK
# =========================================

class ResearchTask(AtlasSchema):

    task_id: int = Field(
        ge=1,
        le=MAX_RESEARCH_TASKS,
    )

    title: str = Field(
        min_length=3,
        max_length=150,
    )

    description: str = Field(
        min_length=5,
        max_length=500,
    )

    priority: Literal[
        "low",
        "medium",
        "high",
    ]

    expected_output: str = Field(
        min_length=5,
        max_length=300,
    )


# =========================================
# RESEARCH PLAN
# =========================================

class ResearchPlan(AtlasSchema):

    objective: str = Field(
        min_length=5,
        max_length=MAX_RESEARCH_OBJECTIVE_LENGTH,
    )

    summary: str = Field(
        min_length=5,
        max_length=500,
    )

    tasks: list[ResearchTask] = Field(
        min_length=1,
        max_length=MAX_RESEARCH_TASKS,
    )


# =========================================
# STRUCTURED RESEARCH FINDING
# =========================================

class ResearchFinding(AtlasSchema):

    claim: str = Field(
        min_length=5,
        max_length=1000,
    )

    explanation: str = Field(
        min_length=5,
        max_length=1500,
    )

    confidence: Literal[
        "low",
        "medium",
        "high",
    ]

    source_ids: list[str] = Field(
        default_factory=list,
        max_length=10,
    )

    limitations: list[str] = Field(
        default_factory=list,
        max_length=5,
    )


# =========================================
# AGENT EXECUTION METADATA
# =========================================

class AgentExecutionMetadata(AtlasSchema):

    agent_name: str

    model: str

    status: Literal[
        "success",
        "failed",
    ]

    duration_seconds: float = Field(ge=0)

    prompt_tokens: int = Field(
        default=0,
        ge=0,
    )

    completion_tokens: int = Field(
        default=0,
        ge=0,
    )

    attempts: int = Field(
        default=1,
        ge=1,
    )


# =========================================
# INITIAL STRUCTURED RESPONSE
# =========================================

class StructuredAnswer(AtlasSchema):

    topic: str = Field(
        min_length=3,
        max_length=150,
    )

    summary: str = Field(
        min_length=5,
        max_length=1000,
    )

    key_points: list[str] = Field(
        min_length=1,
        max_length=5,
    )

    limitations: list[str] = Field(
        default_factory=list,
        max_length=5,
    )
