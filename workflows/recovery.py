
import time

from copy import deepcopy

from core.llm import LLMEngine

from workflows.graph import ResearchWorkflow

from workflows.checkpoint import (
    CheckpointManager,
    CheckpointValidationError,
)

from workflows.executor import WorkflowExecutionError


# =========================================
# WORKFLOW RECOVERY EXCEPTIONS
# =========================================

class RecoveryError(WorkflowExecutionError):
    pass


# =========================================
# WORKFLOW RECOVERY CONTROLLER
# =========================================

class WorkflowRecovery:

    SUPPORTED_NODES = {
        "initialize",
        "planner",
        "researcher",
        "analyst",
        "critic",
        "revision",
        "verifier",
        "synthesizer",
        "finalize",
        "__end__",
    }

    def __init__(
        self,
        engine: LLMEngine,
        checkpoint_manager=None,
    ):

        self.engine = engine

        self.manager = (
            checkpoint_manager
            if checkpoint_manager is not None
            else CheckpointManager()
        )

    # =====================================
    # CHECKPOINT VALIDATION
    # =====================================

    def validate_checkpoint(self, checkpoint):

        state = checkpoint["state"]

        next_node = checkpoint.get("next_node")

        if next_node not in self.SUPPORTED_NODES:

            raise CheckpointValidationError(
                "Unsupported recovery node."
            )

        if checkpoint.get("model") != self.engine.model:

            raise RecoveryError(
                "The active model does not match "
                "the checkpoint model."
            )

        if state["status"] == "completed":

            if (
                next_node != "__end__"
                or state["report"] is None
            ):

                raise CheckpointValidationError(
                    "Invalid completed checkpoint."
                )

            return

        if next_node == "__end__":

            raise CheckpointValidationError(
                "Incomplete workflow cannot resume "
                "from its end node."
            )

        if next_node == "initialize":

            if state["status"] != "pending":

                raise CheckpointValidationError(
                    "Invalid initialization checkpoint."
                )

            return

        if state["status"] not in {
            "running",
            "failed",
        }:

            raise CheckpointValidationError(
                "Invalid recoverable workflow status."
            )

        required_fields = {
            "planner": [],
            "researcher": ["plan"],
            "analyst": ["plan"],
            "critic": ["plan", "analysis"],
            "revision": [
                "plan",
                "analysis",
                "critique",
            ],
            "verifier": [
                "plan",
                "analysis",
                "critique",
            ],
            "synthesizer": [
                "plan",
                "analysis",
                "critique",
                "verification",
            ],
            "finalize": [
                "plan",
                "analysis",
                "critique",
                "verification",
                "report",
            ],
        }

        for field in required_fields[next_node]:

            if state[field] is None:

                raise CheckpointValidationError(
                    f"Recovery requires field: {field}"
                )

        if next_node in {
            "analyst",
            "critic",
            "revision",
            "verifier",
            "synthesizer",
            "finalize",
        }:

            expected_ids = [
                task.task_id
                for task in state["plan"].tasks
            ]

            actual_ids = [
                result.task_id
                for result in state["research_results"]
            ]

            if actual_ids != expected_ids:

                raise CheckpointValidationError(
                    "Research results do not match "
                    "the saved research plan."
                )

        if (
            next_node == "analyst"
            and state["revision_feedback"]
            and state["analysis"] is None
        ):

            raise CheckpointValidationError(
                "Revision requires previous analysis."
            )

    # =====================================
    # RECOVERY STATE PREPARATION
    # =====================================

    @staticmethod
    def prepare_state(state, next_node):

        restored = deepcopy(state)

        previous_duration = 0.0

        if (
            restored["started_at"] is not None
            and restored["finished_at"] is not None
        ):

            previous_duration = max(
                0.0,
                restored["finished_at"]
                - restored["started_at"],
            )

        else:

            previous_duration = sum(
                item.duration_seconds
                for item in restored["execution_history"]
            )

        restored["started_at"] = (
            time.perf_counter() - previous_duration
        )

        restored["finished_at"] = None

        restored["current_agent"] = None

        restored["status"] = (
            "pending"
            if next_node == "initialize"
            else "running"
        )

        # Preserve execution history and errors
        # for auditing previous failures.

        return restored

    # =====================================
    # RESUME WORKFLOW
    # =====================================

    def resume(self, run_id: str):

        checkpoint = self.manager.load(run_id)

        self.validate_checkpoint(checkpoint)

        if checkpoint["state"]["status"] == "completed":

            print(
                "[ATLAS] Workflow already completed.",
                flush=True,
            )

            return checkpoint["state"]

        workflow = ResearchWorkflow(
            engine=self.engine,
            max_executions=checkpoint["max_executions"],
            max_revisions=checkpoint["max_revisions"],
            enable_checkpoints=True,
            checkpoint_manager=self.manager,
        )

        workflow.run_id = run_id

        next_node = checkpoint["next_node"]

        state = self.prepare_state(
            checkpoint["state"],
            next_node,
        )

        if state["execution_count"] > (
            workflow.nodes.executor.max_executions
        ):

            raise RecoveryError(
                "Saved execution count exceeds "
                "the workflow budget."
            )

        if state["revision_count"] > (
            workflow.revision_controller.max_revisions
        ):

            raise RecoveryError(
                "Saved revision count exceeds "
                "the workflow revision limit."
            )

        print("\n" + "=" * 60)

        print("ATLAS AI - WORKFLOW RECOVERY")

        print("=" * 60)

        print(f"Workflow ID: {run_id}")

        print(f"Resume node: {next_node}")

        print(f"Model: {self.engine.model}")

        print(
            "Previous agent invocations:",
            state["execution_count"],
        )

        print(
            "Research tasks preserved:",
            len(state["research_results"]),
        )

        print(
            "Previous failures:",
            len(state["errors"]),
        )

        print(
            "=" * 60,
            flush=True,
        )

        node_functions = {
            "initialize": (
                workflow.nodes.initialize_node
            ),
            "planner": workflow.nodes.planner_node,
            "researcher": workflow.nodes.researcher_node,
            "analyst": workflow.nodes.analyst_node,
            "critic": workflow.nodes.critic_node,
            "revision": workflow.revision_node,
            "verifier": workflow.nodes.verifier_node,
            "synthesizer": workflow.nodes.synthesizer_node,
            "finalize": workflow.nodes.finalize_node,
        }

        transitions = {
            "initialize": "planner",
            "planner": "researcher",
            "researcher": "analyst",
            "analyst": "critic",
            "critic": "revision",
            "verifier": "synthesizer",
            "synthesizer": "finalize",
            "finalize": "__end__",
        }

        # Bound the number of recovery transitions
        # independently of the inference budget.

        for _ in range(50):

            if next_node == "__end__":

                if state["status"] != "completed":

                    raise RecoveryError(
                        "Recovery ended without "
                        "a completed report."
                    )

                return state

            current_node = next_node

            self.manager.save(
                run_id=run_id,
                state=state,
                model=self.engine.model,
                next_node=current_node,
                max_executions=checkpoint[
                    "max_executions"
                ],
                max_revisions=checkpoint[
                    "max_revisions"
                ],
            )

            result = node_functions[current_node](
                state
            )

            state = {
                **state,
                **result,
            }

            if state["status"] == "failed":

                workflow.save_checkpoint(
                    state,
                    current_node,
                )

                print(
                    "\n[ATLAS] Recovery failed. "
                    "Checkpoint preserved.",
                    flush=True,
                )

                return state

            if current_node == "revision":

                next_node = (
                    workflow.revision_checkpoint_target(
                        state
                    )
                )

            else:

                next_node = transitions[current_node]

            workflow.save_checkpoint(
                state,
                next_node,
            )

        raise RecoveryError(
            "Maximum recovery transitions exceeded."
        )
