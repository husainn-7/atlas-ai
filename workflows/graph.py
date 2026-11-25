
import time

from copy import deepcopy

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from core.config import (
    MAX_AGENT_EXECUTIONS,
    MAX_WORKFLOW_REVISIONS,
)

from core.llm import LLMEngine

from core.schemas import ResearchObjective

from workflows.state import (
    ResearchWorkflowState,
    create_initial_state,
    calculate_workflow_metrics,
)

from workflows.nodes import ResearchWorkflowNodes

from workflows.revision import RevisionController

from workflows.executor import WorkflowExecutionError

from workflows.checkpoint import CheckpointManager


# =========================================
# ATLAS RESEARCH WORKFLOW
# =========================================

class ResearchWorkflow:

    def __init__(
        self,
        engine: LLMEngine,
        max_executions: int = MAX_AGENT_EXECUTIONS,
        max_revisions: int = MAX_WORKFLOW_REVISIONS,
        enable_checkpoints: bool = False,
        checkpoint_manager=None,
    ):

        self.engine = engine

        self.nodes = ResearchWorkflowNodes(
            engine=engine,
            max_executions=max_executions,
        )

        self.revision_controller = RevisionController(
            max_revisions=max_revisions,
        )

        self.enable_checkpoints = enable_checkpoints

        self.checkpoint_manager = (
            checkpoint_manager
            if checkpoint_manager is not None
            else (
                CheckpointManager()
                if enable_checkpoints
                else None
            )
        )

        self.run_id = None

        self.graph = self.build_graph()

    # =====================================
    # CHECKPOINT MANAGEMENT
    # =====================================

    def save_checkpoint(
        self,
        state: ResearchWorkflowState,
        next_node: str,
    ) -> None:

        if not self.enable_checkpoints:

            return

        if (
            self.checkpoint_manager is None
            or self.run_id is None
        ):

            raise WorkflowExecutionError(
                "Checkpoint storage is not initialized."
            )

        self.checkpoint_manager.save(
            run_id=self.run_id,
            state=state,
            model=self.engine.model,
            next_node=next_node,
            max_executions=(
                self.nodes.executor.max_executions
            ),
            max_revisions=(
                self.revision_controller.max_revisions
            ),
        )

        print(
            f"[ATLAS] Checkpoint saved"
            f" | Next: {next_node}",
            flush=True,
        )

    # =====================================
    # CHECKPOINT-AWARE NODE WRAPPER
    # =====================================

    def wrap_node(
        self,
        node_name,
        node_function,
        next_node,
    ):

        def execute_node(
            state: ResearchWorkflowState,
        ) -> dict:

            result = node_function(state)

            merged_state = {
                **state,
                **result,
            }

            if merged_state["status"] == "failed":

                checkpoint_target = (
                    merged_state["current_agent"]
                    or node_name
                )

                if node_name == "finalize":

                    return result

            elif callable(next_node):

                checkpoint_target = next_node(
                    merged_state
                )

            else:

                checkpoint_target = next_node

            try:

                self.save_checkpoint(
                    merged_state,
                    checkpoint_target,
                )

            except Exception as exception:

                updated = deepcopy(merged_state)

                self.nodes.executor.record_failure(
                    updated,
                    node_name,
                    exception,
                )

                print(
                    "[ATLAS] Checkpoint saving failed.",
                    flush=True,
                )

                return updated

            return result

        return execute_node

    # =====================================
    # CONDITIONAL FAILURE ROUTING
    # =====================================

    @staticmethod
    def route_after_execution(
        state: ResearchWorkflowState,
    ) -> str:

        if state["status"] == "failed":

            return "failed"

        if state["status"] == "running":

            return "continue"

        raise WorkflowExecutionError(
            "Unexpected workflow status during routing."
        )

    # =====================================
    # REVISION DECISION NODE
    # =====================================

    def revision_node(
        self,
        state: ResearchWorkflowState,
    ) -> dict:

        if state["status"] == "failed":

            return {}

        if state["status"] != "running":

            raise WorkflowExecutionError(
                "Revision requires a running workflow."
            )

        if (
            state["critique"] is None
            or state["analysis"] is None
        ):

            updated = deepcopy(state)

            self.nodes.executor.record_failure(
                updated,
                "revision",
                WorkflowExecutionError(
                    "Analysis or critique is unavailable."
                ),
            )

            return updated

        remaining_executions = (
            self.nodes.executor.remaining_executions(
                state
            )
        )

        decision = self.revision_controller.evaluate(
            state=state,
            remaining_executions=remaining_executions,
        )

        if decision["revise"]:

            return {
                "revision_count": (
                    state["revision_count"] + 1
                ),
                "revision_feedback": (
                    decision["feedback"]
                ),
                "revision_stop_reason": None,
                "verification": None,
                "report": None,
            }

        if remaining_executions < 2:

            updated = deepcopy(state)

            updated["revision_feedback"] = []

            updated["revision_stop_reason"] = (
                "insufficient_execution_budget"
            )

            self.nodes.executor.record_failure(
                updated,
                "revision",
                WorkflowExecutionError(
                    "Insufficient execution budget "
                    "for verification and synthesis."
                ),
            )

            return updated

        return {
            "revision_feedback": [],
            "revision_stop_reason": (
                decision["reason"]
            ),
        }

    # =====================================
    # CONDITIONAL REVISION ROUTING
    # =====================================

    @staticmethod
    def route_after_revision(
        state: ResearchWorkflowState,
    ) -> str:

        if state["status"] == "failed":

            return "failed"

        if state["status"] != "running":

            raise WorkflowExecutionError(
                "Unexpected status during revision routing."
            )

        if state["revision_feedback"]:

            return "revise"

        return "continue"

    # =====================================
    # REVISION CHECKPOINT TARGET
    # =====================================

    @staticmethod
    def revision_checkpoint_target(
        state: ResearchWorkflowState,
    ) -> str:

        if state["revision_feedback"]:

            return "analyst"

        return "verifier"

    # =====================================
    # GRAPH CONSTRUCTION
    # =====================================

    def build_graph(self):

        builder = StateGraph(
            ResearchWorkflowState
        )

        node_definitions = [
            (
                "initialize",
                self.nodes.initialize_node,
                "planner",
            ),
            (
                "planner",
                self.nodes.planner_node,
                "researcher",
            ),
            (
                "researcher",
                self.nodes.researcher_node,
                "analyst",
            ),
            (
                "analyst",
                self.nodes.analyst_node,
                "critic",
            ),
            (
                "critic",
                self.nodes.critic_node,
                "revision",
            ),
            (
                "revision",
                self.revision_node,
                self.revision_checkpoint_target,
            ),
            (
                "verifier",
                self.nodes.verifier_node,
                "synthesizer",
            ),
            (
                "synthesizer",
                self.nodes.synthesizer_node,
                "finalize",
            ),
            (
                "finalize",
                self.nodes.finalize_node,
                "__end__",
            ),
        ]

        for name, function, next_node in node_definitions:

            builder.add_node(
                name,
                self.wrap_node(
                    name,
                    function,
                    next_node,
                ),
            )

        builder.add_edge(
            START,
            "initialize",
        )

        builder.add_conditional_edges(
            "initialize",
            self.route_after_execution,
            {
                "continue": "planner",
                "failed": "finalize",
            },
        )

        execution_sequence = [
            ("planner", "researcher"),
            ("researcher", "analyst"),
            ("analyst", "critic"),
            ("critic", "revision"),
            ("verifier", "synthesizer"),
        ]

        for current_node, next_node in execution_sequence:

            builder.add_conditional_edges(
                current_node,
                self.route_after_execution,
                {
                    "continue": next_node,
                    "failed": "finalize",
                },
            )

        builder.add_conditional_edges(
            "revision",
            self.route_after_revision,
            {
                "revise": "analyst",
                "continue": "verifier",
                "failed": "finalize",
            },
        )

        builder.add_edge(
            "synthesizer",
            "finalize",
        )

        builder.add_edge(
            "finalize",
            END,
        )

        return builder.compile()

    # =====================================
    # WORKFLOW EXECUTION
    # =====================================

    def run(
        self,
        objective: ResearchObjective | str | dict,
    ) -> ResearchWorkflowState:

        initial_state = create_initial_state(
            objective
        )

        if self.enable_checkpoints:

            self.run_id = (
                self.checkpoint_manager.generate_run_id()
            )

            print(
                f"\n[ATLAS] Workflow ID: {self.run_id}",
                flush=True,
            )

            self.save_checkpoint(
                initial_state,
                "initialize",
            )

        else:

            self.run_id = None

        result = self.graph.invoke(
            initial_state,
            config={
                "recursion_limit": 50,
            },
        )

        if result["status"] not in {
            "completed",
            "failed",
        }:

            raise WorkflowExecutionError(
                "Workflow terminated without "
                "a valid terminal status."
            )

        if self.run_id is not None:

            print(
                f"\n[ATLAS] Workflow ID: {self.run_id}",
                flush=True,
            )

        return result

    # =====================================
    # WORKFLOW METRICS
    # =====================================

    @staticmethod
    def get_metrics(
        state: ResearchWorkflowState,
    ) -> dict:

        return calculate_workflow_metrics(
            state
        )

    # =====================================
    # GRAPH VISUALIZATION
    # =====================================

    def get_graph_definition(self) -> str:

        return self.graph.get_graph().draw_mermaid()
