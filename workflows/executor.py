
import time

from pydantic import BaseModel, ValidationError

from agents.base import (
    BaseAgent,
    AgentExecutionError,
)

from core.config import MAX_AGENT_EXECUTIONS

from core.schemas import AgentExecutionMetadata

from workflows.state import ResearchWorkflowState


# =========================================
# WORKFLOW EXCEPTIONS
# =========================================

class WorkflowError(Exception):
    pass


class WorkflowExecutionLimitError(WorkflowError):
    pass


class WorkflowExecutionError(WorkflowError):
    pass


# =========================================
# EXCEPTION DIAGNOSTICS
# =========================================

def describe_exception(
    exception: Exception,
) -> str:

    messages = []

    visited = set()

    current = exception

    while current is not None:

        if id(current) in visited:

            break

        visited.add(id(current))

        if isinstance(current, ValidationError):

            details = current.errors(
                include_input=False,
                include_context=False,
                include_url=False,
            )

            message = str(details)[:1500]

        else:

            message = str(current)[:1500]

        messages.append(
            f"{type(current).__name__}: {message}"
        )

        if len(messages) >= 5:

            break

        if current.__cause__ is not None:

            current = current.__cause__

        elif not current.__suppress_context__:

            current = current.__context__

        else:

            current = None

    return "\nCaused by: ".join(
        messages
    )[:3000]


# =========================================
# CENTRAL AGENT EXECUTION CONTROLLER
# =========================================

class AgentExecutor:

    def __init__(
        self,
        max_executions: int = MAX_AGENT_EXECUTIONS,
    ):

        if (
            isinstance(max_executions, bool)
            or not isinstance(max_executions, int)
            or not 1 <= max_executions
            <= MAX_AGENT_EXECUTIONS
        ):

            raise ValueError(
                "Invalid workflow execution limit."
            )

        self.max_executions = max_executions

    # =====================================
    # EXECUTION BUDGET
    # =====================================

    def remaining_executions(
        self,
        state: ResearchWorkflowState,
    ) -> int:

        return max(
            0,
            self.max_executions
            - state["execution_count"],
        )

    def check_execution_budget(
        self,
        state: ResearchWorkflowState,
    ) -> None:

        if self.remaining_executions(state) == 0:

            raise WorkflowExecutionLimitError(
                "Maximum agent execution limit reached."
            )

    # =====================================
    # FAILURE RECORDING
    # =====================================

    def record_failure(
        self,
        state: ResearchWorkflowState,
        agent_name: str,
        exception: Exception,
    ) -> None:

        state["status"] = "failed"

        state["current_agent"] = agent_name

        diagnostic_message = describe_exception(
            exception
        )

        state["errors"] = state["errors"] + [
            {
                "agent": agent_name,

                "error_type": type(
                    exception
                ).__name__,

                "message": diagnostic_message,
            }
        ]

        state["finished_at"] = time.perf_counter()

    # =====================================
    # AGENT PROGRESS DISPLAY
    # =====================================

    def display_agent_start(
        self,
        state: ResearchWorkflowState,
        agent: BaseAgent,
        operation=None,
    ) -> None:

        mode = (
            "Revision"
            if operation is not None
            else "Execution"
        )

        print(
            "\n"
            f"[ATLAS] Invocation "
            f"{state['execution_count']}"
            f"/{self.max_executions}"
            f" | {agent.name.upper()}"
            f" | {mode}",
            flush=True,
        )

        print(
            f"[ATLAS] Model: {agent.engine.model}",
            flush=True,
        )

        print(
            "[ATLAS] Processing...",
            flush=True,
        )

    def display_agent_success(
        self,
        metadata: AgentExecutionMetadata,
    ) -> None:

        print(
            f"[ATLAS] {metadata.agent_name.upper()} "
            f"COMPLETED "
            f"({metadata.duration_seconds:.2f}s)",
            flush=True,
        )

        print(
            f"[ATLAS] Tokens: "
            f"{metadata.prompt_tokens} prompt / "
            f"{metadata.completion_tokens} completion"
            f" | Attempts: {metadata.attempts}",
            flush=True,
        )

    def display_agent_failure(
        self,
        agent_name: str,
        exception: Exception,
        duration: float,
    ) -> None:

        print(
            f"\n[ATLAS] {agent_name.upper()} "
            f"FAILED ({duration:.2f}s)",
            flush=True,
        )

        print(
            describe_exception(exception),
            flush=True,
        )

    # =====================================
    # AGENT EXECUTION
    # =====================================

    def execute(
        self,
        state: ResearchWorkflowState,
        agent: BaseAgent,
        input_data,
        output_schema: type[BaseModel],
        operation=None,
    ) -> BaseModel:

        if state["status"] != "running":

            raise WorkflowExecutionError(
                "Agents can execute only while "
                "the workflow is running."
            )

        self.check_execution_budget(state)

        state["current_agent"] = agent.name

        state["execution_count"] += 1

        started_at = time.perf_counter()

        self.display_agent_start(
            state,
            agent,
            operation,
        )

        try:

            if operation is None:

                result = agent.execute(input_data)

            else:

                result = operation(input_data)

            if not isinstance(result, dict):

                raise AgentExecutionError(
                    "Agent returned an invalid result."
                )

            if result.get("status") != "success":

                raise AgentExecutionError(
                    "Agent execution was unsuccessful."
                )

            if result.get("agent") != agent.name:

                raise AgentExecutionError(
                    "Agent identity mismatch."
                )

            metadata = (
                AgentExecutionMetadata.model_validate(
                    result["metadata"],
                    strict=True,
                )
            )

            if metadata.agent_name != agent.name:

                raise AgentExecutionError(
                    "Execution metadata agent mismatch."
                )

            if metadata.status != "success":

                raise AgentExecutionError(
                    "Invalid execution metadata status."
                )

            validated_output = (
                output_schema.model_validate(
                    result["data"],
                    strict=True,
                )
            )

            state["execution_history"] = (
                state["execution_history"]
                + [metadata]
            )

            if agent.name not in state["completed_agents"]:

                state["completed_agents"] = (
                    state["completed_agents"]
                    + [agent.name]
                )

            self.display_agent_success(
                metadata
            )

            return validated_output

        except Exception as exception:

            duration = round(
                time.perf_counter() - started_at,
                3,
            )

            failure_metadata = AgentExecutionMetadata(
                agent_name=agent.name,

                model=agent.engine.model,

                status="failed",

                duration_seconds=duration,

                prompt_tokens=0,

                completion_tokens=0,

                attempts=1,
            )

            state["execution_history"] = (
                state["execution_history"]
                + [failure_metadata]
            )

            self.record_failure(
                state,
                agent.name,
                exception,
            )

            self.display_agent_failure(
                agent.name,
                exception,
                duration,
            )

            raise WorkflowExecutionError(
                f"{agent.name} execution failed."
            ) from exception
