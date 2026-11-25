
import json

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from core.config import PRIMARY_MODEL

from core.schemas import (
    CritiqueResult,
    VerificationResult,
    ResearchReport,
)

from workflows.graph import ResearchWorkflow
from workflows.checkpoint import CheckpointManager
from workflows.recovery import WorkflowRecovery

from tests.live_workflow_mock import make_response

from tests.live_workflow_revision import (
    initial_responses,
    make_resolved_critique,
    make_updated_verification,
    make_updated_report,
)

from tests.live_synthesizer import (
    objective,
    analysis,
)


def main():

    print("=" * 60)
    print("ATLAS AI - WORKFLOW RECOVERY VALIDATION")
    print("=" * 60)

    with TemporaryDirectory() as directory:

        manager = CheckpointManager(
            Path(directory)
        )

        resolved = make_resolved_critique()

        responses = initial_responses() + [
            (CritiqueResult, resolved),
            (
                VerificationResult,
                make_updated_verification(analysis),
            ),
        ]

        failing_engine = Mock()

        failing_engine.model = PRIMARY_MODEL

        failing_engine.generate_structured.side_effect = [
            make_response(schema, data)
            for schema, data in responses
        ] + [
            RuntimeError(
                "Simulated synthesizer failure."
            )
        ]

        workflow = ResearchWorkflow(
            engine=failing_engine,
            enable_checkpoints=True,
            checkpoint_manager=manager,
            max_revisions=0,
        )

        failed = workflow.run(objective)

        assert failed["status"] == "failed"

        assert failed["execution_count"] == 7

        assert failed["current_agent"] == "synthesizer"

        run_id = workflow.run_id

        print("\nINITIAL WORKFLOW FAILED AS EXPECTED")

        print(f"Workflow ID: {run_id}")

        print(
            "Initial inference calls:",
            failing_engine.generate_structured.call_count,
        )

        checkpoint = manager.load(run_id)

        assert checkpoint["next_node"] == "synthesizer"

        assert checkpoint["state"]["verification"] is not None

        # =================================
        # SIMULATE RESTARTING ATLAS
        # =================================

        recovery_engine = Mock()

        recovery_engine.model = PRIMARY_MODEL

        recovery_engine.generate_structured.return_value = (
            make_response(
                ResearchReport,
                make_updated_report(
                    analysis,
                    resolved,
                ),
            )
        )

        recovery = WorkflowRecovery(
            engine=recovery_engine,
            checkpoint_manager=CheckpointManager(
                Path(directory)
            ),
        )

        completed = recovery.resume(run_id)

        # =================================
        # RECOVERY ASSERTIONS
        # =================================

        assert completed["status"] == "completed"

        assert completed["report"] is not None

        assert completed["execution_count"] == 8

        assert len(completed["execution_history"]) == 8

        assert len(completed["research_results"]) == 2

        assert len(completed["errors"]) == 1

        assert len(set(completed["completed_agents"])) == 6

        assert completed["current_agent"] is None

        assert completed["report"].evidence_status == (
            "unverified"
        )

        assert completed["report"].report_status == (
            "preliminary"
        )

        assert (
            recovery_engine.generate_structured.call_count
            == 1
        )

        assert (
            recovery_engine.generate_structured
            .call_args.kwargs["schema"]
            is ResearchReport
        )

        assert completed["plan"] == failed["plan"]

        assert (
            completed["research_results"]
            == failed["research_results"]
        )

        assert completed["analysis"] == failed["analysis"]

        assert completed["critique"] == failed["critique"]

        assert (
            completed["verification"]
            == failed["verification"]
        )

        final_checkpoint = manager.load(run_id)

        assert final_checkpoint["next_node"] == "__end__"

        assert (
            final_checkpoint["state"]["status"]
            == "completed"
        )

        metrics = workflow.get_metrics(completed)

        assert metrics["successful_executions"] == 7

        assert metrics["failed_executions"] == 1

        print("\nRECOVERED WORKFLOW METRICS")

        print(
            json.dumps(
                metrics,
                indent=4,
            )
        )

        print(
            "\nInference calls during recovery:",
            recovery_engine.generate_structured.call_count,
        )

        # Completed workflows must not rerun.

        restored = recovery.resume(run_id)

        assert restored["status"] == "completed"

        assert (
            recovery_engine.generate_structured.call_count
            == 1
        )

        print("\nAll recovery assertions passed.")

        print("=" * 60)
        print("WORKFLOW RECOVERY VALIDATION PASSED")
        print("=" * 60)


if __name__ == "__main__":

    main()
