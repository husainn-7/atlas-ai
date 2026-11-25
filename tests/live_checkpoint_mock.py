
from copy import deepcopy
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
    print("ATLAS AI - CHECKPOINT INTEGRATION VALIDATION")
    print("=" * 60)

    with TemporaryDirectory() as directory:

        manager = CheckpointManager(
            Path(directory)
        )

        engine = Mock()

        engine.model = PRIMARY_MODEL

        resolved = make_resolved_critique()

        responses = initial_responses() + [
            (CritiqueResult, resolved),
            (
                VerificationResult,
                make_updated_verification(analysis),
            ),
        ]

        engine.generate_structured.side_effect = [
            make_response(schema, data)
            for schema, data in responses
        ] + [
            RuntimeError(
                "Simulated synthesizer failure."
            )
        ]

        workflow = ResearchWorkflow(
            engine=engine,
            enable_checkpoints=True,
            checkpoint_manager=manager,
            max_revisions=0,
        )

        result = workflow.run(
            deepcopy(objective)
        )

        assert result["status"] == "failed"

        assert result["execution_count"] == 7

        assert result["current_agent"] == "synthesizer"

        assert result["report"] is None

        run_id = workflow.run_id

        assert run_id is not None

        checkpoint = manager.load(run_id)

        restored = checkpoint["state"]

        assert checkpoint["next_node"] == "synthesizer"

        assert restored["status"] == "failed"

        assert restored["plan"] is not None

        assert len(restored["research_results"]) == 2

        assert restored["analysis"] is not None

        assert restored["critique"] is not None

        assert restored["verification"] is not None

        assert restored["report"] is None

        assert restored["execution_count"] == 7

        assert len(restored["execution_history"]) == 7

        assert (
            manager.get_checkpoint_path(run_id).is_file()
        )

        print("\nFAILED WORKFLOW CHECKPOINT RESTORED")

        print(f"Workflow ID: {run_id}")

        print(
            "Next agent:",
            checkpoint["next_node"],
        )

        print(
            "Research tasks preserved:",
            len(restored["research_results"]),
        )

        print(
            "Analysis preserved:",
            restored["analysis"] is not None,
        )

        print(
            "Critique preserved:",
            restored["critique"] is not None,
        )

        print(
            "Verification preserved:",
            restored["verification"] is not None,
        )

        print("\nTesting successful workflow checkpoint...")

        successful_engine = Mock()

        successful_engine.model = PRIMARY_MODEL

        successful_engine.generate_structured.side_effect = [
            make_response(schema, data)
            for schema, data in responses + [
                (
                    ResearchReport,
                    make_updated_report(
                        analysis,
                        resolved,
                    ),
                )
            ]
        ]

        successful_workflow = ResearchWorkflow(
            engine=successful_engine,
            enable_checkpoints=True,
            checkpoint_manager=manager,
            max_revisions=0,
        )

        completed = successful_workflow.run(
            deepcopy(objective)
        )

        assert completed["status"] == "completed"

        completed_checkpoint = manager.load(
            successful_workflow.run_id
        )

        assert (
            completed_checkpoint["next_node"]
            == "__end__"
        )

        assert (
            completed_checkpoint["state"]["status"]
            == "completed"
        )

        assert (
            completed_checkpoint["state"]["report"]
            is not None
        )

        assert len(
            manager.list_checkpoints()
        ) == 2

        print("\nSuccessful workflow checkpoint preserved.")

        print("\nAll checkpoint assertions passed.")

        print("=" * 60)
        print("CHECKPOINT INTEGRATION VALIDATION PASSED")
        print("=" * 60)


if __name__ == "__main__":

    main()
