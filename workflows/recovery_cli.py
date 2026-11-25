
from core.llm import LLMEngine

from workflows.checkpoint import (
    CheckpointManager,
    CheckpointError,
)

from workflows.recovery import (
    WorkflowRecovery,
    RecoveryError,
)

from workflows.cli import (
    display_research_report,
    display_workflow_metrics,
    display_workflow_errors,
)

from workflows.state import (
    calculate_workflow_metrics,
)


# =========================================
# CHECKPOINT LISTING
# =========================================

def display_checkpoints() -> None:

    print("\n" + "=" * 70)
    print("ATLAS AI - SAVED WORKFLOWS")
    print("=" * 70)

    try:

        manager = CheckpointManager()

        checkpoints = manager.list_checkpoints()

        if not checkpoints:

            print("\nNo saved workflows found.")

            return

        for index, checkpoint in enumerate(
            checkpoints,
            start=1,
        ):

            print("\n" + "-" * 70)

            print(f"Workflow {index}")

            print(
                f"ID: {checkpoint['run_id']}"
            )

            print(
                f"Objective: {checkpoint['objective']}"
            )

            print(
                f"Status: {checkpoint['status'].upper()}"
            )

            print(
                f"Model: {checkpoint['model']}"
            )

            print(
                f"Next node: {checkpoint['next_node']}"
            )

            print(
                "Agent invocations: "
                f"{checkpoint['execution_count']}"
            )

            print(
                f"Last saved: {checkpoint['saved_at']}"
            )

        print("\n" + "=" * 70)

        print(
            f"Total saved workflows: {len(checkpoints)}"
        )

        print(
            "Use /resume to restore a saved workflow."
        )

    except (CheckpointError, OSError) as exception:

        print(
            f"\nCheckpoint error: {exception}"
        )


# =========================================
# INTERACTIVE WORKFLOW RECOVERY
# =========================================

def handle_resume_workflow(
    engine: LLMEngine,
) -> None:

    print("\n" + "=" * 70)
    print("ATLAS AI - RESUME WORKFLOW")
    print("=" * 70)

    try:

        manager = CheckpointManager()

        checkpoints = manager.list_checkpoints()

        if not checkpoints:

            print("\nNo saved workflows found.")

            return

        for index, checkpoint in enumerate(
            checkpoints,
            start=1,
        ):

            print(
                f"\n{index}. "
                f"[{checkpoint['status'].upper()}] "
                f"{checkpoint['objective']}"
            )

            print(
                f"   ID: {checkpoint['run_id']}"
            )

            print(
                f"   Next node: "
                f"{checkpoint['next_node']}"
            )

            print(
                f"   Model: {checkpoint['model']}"
            )

        selection = input(
            "\nEnter workflow number or ID "
            "(Enter to cancel): "
        ).strip()

        if not selection:

            print("\nRecovery cancelled.")

            return

        available_ids = {
            item["run_id"]
            for item in checkpoints
        }

        if selection in available_ids:

            run_id = selection

        elif selection.isdecimal():

            selected_index = int(selection) - 1

            if not (
                0 <= selected_index < len(checkpoints)
            ):

                print("\nInvalid workflow selection.")

                return

            run_id = checkpoints[
                selected_index
            ]["run_id"]

        else:

            print("\nInvalid workflow ID.")

            return

        checkpoint = manager.load(run_id)

        saved_model = checkpoint["model"]

        state = checkpoint["state"]

        print("\nSelected workflow:")

        print(
            f"Objective: {state['objective'].objective}"
        )

        print(
            f"Status: {state['status']}"
        )

        print(
            f"Saved model: {saved_model}"
        )

        print(
            f"Next node: {checkpoint['next_node']}"
        )

        print(
            "Previous agent invocations: "
            f"{state['execution_count']}"
        )

        print(
            "Research tasks preserved: "
            f"{len(state['research_results'])}"
        )

        if state["status"] == "completed":

            print(
                "\nThis workflow is already completed."
            )

            if state["report"] is None:

                print(
                    "Saved report is unavailable."
                )

                return

            display_research_report(
                state["report"]
            )

            display_workflow_metrics(
                calculate_workflow_metrics(state)
            )

            return

        if saved_model != engine.model:

            print(
                "\nThe active model does not match "
                "the saved workflow model."
            )

            print(
                f"Active model: {engine.model}"
            )

            print(
                f"Required model: {saved_model}"
            )

            print(
                "Switch models before resuming."
            )

            return

        remaining = (
            checkpoint["max_executions"]
            - state["execution_count"]
        )

        print(
            f"Remaining execution budget: "
            f"{max(0, remaining)}"
        )

        confirmation = input(
            "\nResume workflow? [y/N]: "
        ).strip().lower()

        if confirmation not in {"y", "yes"}:

            print("\nRecovery cancelled.")

            return

        health = engine.health_check()

        if not health["service_available"]:

            print(
                "\nOllama service is unavailable."
            )

            return

        if not health["model_available"]:

            print(
                "\nThe configured model is unavailable."
            )

            return

        recovery = WorkflowRecovery(
            engine=engine,
            checkpoint_manager=manager,
        )

        recovered = recovery.resume(run_id)

        metrics = calculate_workflow_metrics(
            recovered
        )

        if recovered["status"] == "failed":

            display_workflow_errors(recovered)

            display_workflow_metrics(metrics)

            print(
                "\nWorkflow checkpoint remains available."
            )

            return

        if recovered["report"] is None:

            print(
                "\nRecovery completed without a report."
            )

            return

        display_research_report(
            recovered["report"]
        )

        display_workflow_metrics(metrics)

        print(
            "\nWorkflow recovered successfully."
        )

    except (
        CheckpointError,
        RecoveryError,
        OSError,
    ) as exception:

        print(f"\nRecovery error: {exception}")

    except (KeyboardInterrupt, EOFError):

        print("\nRecovery interrupted.")

        print(
            "Previously saved checkpoints remain available."
        )

    except Exception as exception:

        print(
            "\nUnexpected recovery error: "
            f"{type(exception).__name__}: "
            f"{exception}"
        )
