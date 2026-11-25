
from typing import TypedDict, Literal

from core.schemas import (
    ResearchObjective,
    ResearchPlan,
    ResearchResult,
    AnalysisResult,
    CritiqueResult,
    VerificationResult,
    ResearchReport,
    AgentExecutionMetadata,
)


# =========================================
# WORKFLOW STATUS
# =========================================

WorkflowStatus = Literal[
    "pending",
    "running",
    "completed",
    "failed",
]


# =========================================
# WORKFLOW EXECUTION ERROR
# =========================================

class WorkflowFailure(TypedDict):

    agent: str
    error_type: str
    message: str


# =========================================
# SHARED RESEARCH WORKFLOW STATE
# =========================================

class ResearchWorkflowState(TypedDict):

    # Original research request
    objective: ResearchObjective

    # Agent outputs
    plan: ResearchPlan | None
    research_results: list[ResearchResult]
    analysis: AnalysisResult | None
    critique: CritiqueResult | None
    verification: VerificationResult | None
    report: ResearchReport | None

    # Workflow lifecycle
    status: WorkflowStatus
    current_agent: str | None
    completed_agents: list[str]

    # Execution tracking
    execution_count: int
    revision_count: int

    # Revision management
    revision_feedback: list[str]
    revision_history: list[CritiqueResult]
    revision_stop_reason: str | None

    # Agent execution metadata
    execution_history: list[AgentExecutionMetadata]

    # Error tracking
    errors: list[WorkflowFailure]

    # Workflow performance
    started_at: float | None
    finished_at: float | None


# =========================================
# INITIAL STATE FACTORY
# =========================================

def create_initial_state(
    objective: ResearchObjective | str | dict,
) -> ResearchWorkflowState:

    if isinstance(objective, str):

        validated_objective = ResearchObjective(
            objective=objective
        )

    elif isinstance(objective, ResearchObjective):

        validated_objective = (
            ResearchObjective.model_validate(
                objective.model_dump(),
                strict=True,
            )
        )

    else:

        validated_objective = (
            ResearchObjective.model_validate(
                objective,
                strict=True,
            )
        )

    return {
        "objective": validated_objective,

        "plan": None,
        "research_results": [],
        "analysis": None,
        "critique": None,
        "verification": None,
        "report": None,

        "status": "pending",
        "current_agent": None,
        "completed_agents": [],

        "execution_count": 0,
        "revision_count": 0,

        "revision_feedback": [],
        "revision_history": [],
        "revision_stop_reason": None,

        "execution_history": [],

        "errors": [],

        "started_at": None,
        "finished_at": None,
    }


# =========================================
# WORKFLOW PERFORMANCE METRICS
# =========================================

def calculate_workflow_metrics(
    state: ResearchWorkflowState,
) -> dict:

    history = state["execution_history"]

    started_at = state["started_at"]
    finished_at = state["finished_at"]

    if (
        started_at is not None
        and finished_at is not None
    ):

        duration = round(
            max(0.0, finished_at - started_at),
            3,
        )

    else:

        duration = None

    return {
        "workflow_status": state["status"],

        "duration_seconds": duration,

        "agent_executions": (
            state["execution_count"]
        ),

        "successful_executions": sum(
            item.status == "success"
            for item in history
        ),

        "failed_executions": sum(
            item.status == "failed"
            for item in history
        ),

        "workflow_revisions": (
            state["revision_count"]
        ),

        "total_prompt_tokens": sum(
            item.prompt_tokens
            for item in history
        ),

        "total_completion_tokens": sum(
            item.completion_tokens
            for item in history
        ),

        "total_inference_attempts": sum(
            item.attempts
            for item in history
        ),

        "total_agent_duration_seconds": round(
            sum(
                item.duration_seconds
                for item in history
            ),
            3,
        ),

        "completed_agent_types": len(
            set(state["completed_agents"])
        ),

        "research_tasks_completed": len(
            state["research_results"]
        ),

        "error_count": len(
            state["errors"]
        ),

        "revision_stop_reason": (
            state["revision_stop_reason"]
        ),
    }
