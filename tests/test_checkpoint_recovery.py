
import json

from pathlib import Path
from unittest.mock import Mock

import pytest

from core.config import PRIMARY_MODEL

from core.schemas import (
    ResearchObjective,
    CritiqueResult,
    VerificationResult,
    ResearchReport,
)

from workflows.state import create_initial_state

from workflows.checkpoint import (
    CheckpointManager,
    CheckpointNotFoundError,
    CheckpointValidationError,
)

from workflows.graph import ResearchWorkflow

from workflows.recovery import (
    WorkflowRecovery,
    RecoveryError,
)

from workflows.cli import select_checkpoint_mode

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


# =========================================
# SHARED FIXTURES
# =========================================

@pytest.fixture
def manager(tmp_path):

    return CheckpointManager(
        tmp_path / "checkpoints"
    )


@pytest.fixture
def initial_state():

    return create_initial_state(objective)


@pytest.fixture
def saved_checkpoint(manager, initial_state):

    run_id = manager.generate_run_id()

    manager.save(
        run_id=run_id,
        state=initial_state,
        model=PRIMARY_MODEL,
        next_node="initialize",
        max_executions=20,
        max_revisions=0,
    )

    return run_id


@pytest.fixture
def resolved_critique():

    return make_resolved_critique()


@pytest.fixture
def failed_workflow(manager, resolved_critique):

    responses = initial_responses() + [
        (CritiqueResult, resolved_critique),
        (
            VerificationResult,
            make_updated_verification(analysis),
        ),
    ]

    engine = Mock()

    engine.model = PRIMARY_MODEL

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
        max_revisions=0,
        enable_checkpoints=True,
        checkpoint_manager=manager,
    )

    state = workflow.run(objective)

    assert state["status"] == "failed"

    assert state["execution_count"] == 7

    return workflow.run_id, state


@pytest.fixture
def recovery_engine(resolved_critique):

    engine = Mock()

    engine.model = PRIMARY_MODEL

    engine.generate_structured.return_value = (
        make_response(
            ResearchReport,
            make_updated_report(
                analysis,
                resolved_critique,
            ),
        )
    )

    return engine


def modify_checkpoint(manager, run_id, operation):

    path = manager.get_checkpoint_path(run_id)

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    operation(payload)

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


# =========================================
# CHECKPOINT STORAGE TESTS
# =========================================

class TestCheckpointStorage:

    def test_directory_creation(self, manager):

        assert manager.directory.is_dir()

    def test_unique_run_ids(self, manager):

        run_ids = {
            manager.generate_run_id()
            for _ in range(100)
        }

        assert len(run_ids) == 100

    @pytest.mark.parametrize(
        "run_id",
        [
            "",
            "../checkpoint",
            "../../secret",
            "invalid",
            "A" * 32,
            "g" * 32,
            "a" * 31,
            "a" * 33,
            None,
        ],
    )
    def test_invalid_run_ids(
        self,
        manager,
        run_id,
    ):

        with pytest.raises(
            CheckpointValidationError
        ):

            manager.get_checkpoint_path(run_id)

    def test_checkpoint_round_trip(
        self,
        manager,
        saved_checkpoint,
        initial_state,
    ):

        restored = manager.load(
            saved_checkpoint
        )

        assert restored["state"] == initial_state

        assert restored["model"] == PRIMARY_MODEL

        assert restored["next_node"] == "initialize"

        assert restored["max_executions"] == 20

    def test_objective_type_restored(
        self,
        manager,
        saved_checkpoint,
    ):

        restored = manager.load(
            saved_checkpoint
        )

        assert isinstance(
            restored["state"]["objective"],
            ResearchObjective,
        )

    def test_missing_checkpoint(self, manager):

        with pytest.raises(
            CheckpointNotFoundError
        ):

            manager.load(
                manager.generate_run_id()
            )

    def test_empty_checkpoint_listing(
        self,
        manager,
    ):

        assert manager.list_checkpoints() == []

    def test_saved_checkpoint_listing(
        self,
        manager,
        saved_checkpoint,
    ):

        checkpoints = manager.list_checkpoints()

        assert len(checkpoints) == 1

        assert (
            checkpoints[0]["run_id"]
            == saved_checkpoint
        )

        assert checkpoints[0]["status"] == "pending"

    def test_delete_checkpoint(
        self,
        manager,
        saved_checkpoint,
    ):

        assert manager.delete(
            saved_checkpoint
        ) is True

        assert manager.delete(
            saved_checkpoint
        ) is False

    def test_no_temporary_files_remaining(
        self,
        manager,
        saved_checkpoint,
    ):

        assert list(
            manager.directory.glob("*.tmp")
        ) == []

    def test_corrupted_json(
        self,
        manager,
        saved_checkpoint,
    ):

        path = manager.get_checkpoint_path(
            saved_checkpoint
        )

        path.write_text(
            "{broken json",
            encoding="utf-8",
        )

        with pytest.raises(
            CheckpointValidationError
        ):

            manager.load(saved_checkpoint)

    def test_unsupported_checkpoint_version(
        self,
        manager,
        saved_checkpoint,
    ):

        modify_checkpoint(
            manager,
            saved_checkpoint,
            lambda data: data.update(
                checkpoint_version=999
            ),
        )

        with pytest.raises(
            CheckpointValidationError
        ):

            manager.load(saved_checkpoint)

    def test_checkpoint_id_mismatch(
        self,
        manager,
        saved_checkpoint,
    ):

        modify_checkpoint(
            manager,
            saved_checkpoint,
            lambda data: data.update(
                run_id="a" * 32
            ),
        )

        with pytest.raises(
            CheckpointValidationError
        ):

            manager.load(saved_checkpoint)

    def test_invalid_workflow_status(
        self,
        manager,
        saved_checkpoint,
    ):

        modify_checkpoint(
            manager,
            saved_checkpoint,
            lambda data: data["state"].update(
                status="unknown"
            ),
        )

        with pytest.raises(
            CheckpointValidationError
        ):

            manager.load(saved_checkpoint)

    def test_execution_history_mismatch(
        self,
        manager,
        saved_checkpoint,
    ):

        modify_checkpoint(
            manager,
            saved_checkpoint,
            lambda data: data["state"].update(
                execution_count=10
            ),
        )

        with pytest.raises(
            CheckpointValidationError
        ):

            manager.load(saved_checkpoint)

    def test_missing_state_field(
        self,
        manager,
        saved_checkpoint,
    ):

        modify_checkpoint(
            manager,
            saved_checkpoint,
            lambda data: data["state"].pop(
                "objective"
            ),
        )

        with pytest.raises(
            CheckpointValidationError
        ):

            manager.load(saved_checkpoint)


# =========================================
# WORKFLOW RECOVERY TESTS
# =========================================

class TestWorkflowRecovery:

    def test_failed_checkpoint_preserved(
        self,
        manager,
        failed_workflow,
    ):

        run_id, failed = failed_workflow

        restored = manager.load(run_id)

        assert restored["next_node"] == "synthesizer"

        assert restored["state"]["status"] == "failed"

        assert restored["state"]["verification"] is not None

        assert len(
            restored["state"]["research_results"]
        ) == 2

    def test_synthesizer_only_recovery(
        self,
        manager,
        failed_workflow,
        recovery_engine,
    ):

        run_id, failed = failed_workflow

        recovery = WorkflowRecovery(
            engine=recovery_engine,
            checkpoint_manager=manager,
        )

        result = recovery.resume(run_id)

        assert result["status"] == "completed"

        assert result["report"] is not None

        assert (
            recovery_engine.generate_structured.call_count
            == 1
        )

        assert (
            recovery_engine.generate_structured
            .call_args.kwargs["schema"]
            is ResearchReport
        )

    def test_upstream_results_unchanged(
        self,
        manager,
        failed_workflow,
        recovery_engine,
    ):

        run_id, failed = failed_workflow

        recovery = WorkflowRecovery(
            recovery_engine,
            manager,
        )

        result = recovery.resume(run_id)

        for field in (
            "plan",
            "research_results",
            "analysis",
            "critique",
            "verification",
        ):

            assert result[field] == failed[field]

    def test_failure_history_preserved(
        self,
        manager,
        failed_workflow,
        recovery_engine,
    ):

        run_id, failed = failed_workflow

        result = WorkflowRecovery(
            recovery_engine,
            manager,
        ).resume(run_id)

        assert result["execution_count"] == 8

        assert len(result["execution_history"]) == 8

        assert result["errors"] == failed["errors"]

    def test_completed_workflow_not_repeated(
        self,
        manager,
        failed_workflow,
        recovery_engine,
    ):

        run_id, _ = failed_workflow

        recovery = WorkflowRecovery(
            recovery_engine,
            manager,
        )

        first = recovery.resume(run_id)

        second = recovery.resume(run_id)

        assert first["report"] == second["report"]

        assert (
            recovery_engine.generate_structured.call_count
            == 1
        )

    def test_model_mismatch_rejected(
        self,
        manager,
        failed_workflow,
        recovery_engine,
    ):

        run_id, _ = failed_workflow

        recovery_engine.model = "different-model"

        recovery = WorkflowRecovery(
            recovery_engine,
            manager,
        )

        with pytest.raises(RecoveryError):

            recovery.resume(run_id)

        recovery_engine.generate_structured.assert_not_called()

    def test_invalid_recovery_node(
        self,
        manager,
        failed_workflow,
        recovery_engine,
    ):

        run_id, _ = failed_workflow

        modify_checkpoint(
            manager,
            run_id,
            lambda data: data.update(
                next_node="invalid"
            ),
        )

        with pytest.raises(
            CheckpointValidationError
        ):

            WorkflowRecovery(
                recovery_engine,
                manager,
            ).resume(run_id)

        recovery_engine.generate_structured.assert_not_called()

    def test_missing_verification_rejected(
        self,
        manager,
        failed_workflow,
        recovery_engine,
    ):

        run_id, _ = failed_workflow

        modify_checkpoint(
            manager,
            run_id,
            lambda data: data["state"].update(
                verification=None
            ),
        )

        with pytest.raises(
            CheckpointValidationError
        ):

            WorkflowRecovery(
                recovery_engine,
                manager,
            ).resume(run_id)

        recovery_engine.generate_structured.assert_not_called()

    def test_execution_budget_preserved(
        self,
        manager,
        failed_workflow,
        recovery_engine,
    ):

        run_id, _ = failed_workflow

        modify_checkpoint(
            manager,
            run_id,
            lambda data: data.update(
                max_executions=6
            ),
        )

        with pytest.raises(RecoveryError):

            WorkflowRecovery(
                recovery_engine,
                manager,
            ).resume(run_id)

        recovery_engine.generate_structured.assert_not_called()

    def test_repeated_synthesis_failure(
        self,
        manager,
        failed_workflow,
        recovery_engine,
    ):

        run_id, _ = failed_workflow

        recovery_engine.generate_structured.side_effect = (
            RuntimeError(
                "Second simulated synthesis failure."
            )
        )

        result = WorkflowRecovery(
            recovery_engine,
            manager,
        ).resume(run_id)

        assert result["status"] == "failed"

        assert result["execution_count"] == 8

        assert len(result["errors"]) == 2

        restored = manager.load(run_id)

        assert restored["next_node"] == "synthesizer"

        assert restored["state"]["verification"] is not None

    def test_final_checkpoint_completed(
        self,
        manager,
        failed_workflow,
        recovery_engine,
    ):

        run_id, _ = failed_workflow

        WorkflowRecovery(
            recovery_engine,
            manager,
        ).resume(run_id)

        restored = manager.load(run_id)

        assert restored["next_node"] == "__end__"

        assert restored["state"]["status"] == "completed"

        assert restored["state"]["report"] is not None


# =========================================
# CHECKPOINT CLI SELECTION TESTS
# =========================================

class TestCheckpointSelection:

    @pytest.mark.parametrize(
        "choice,expected",
        [
            ("y", True),
            ("yes", True),
            ("Y", True),
            ("n", False),
            ("no", False),
            ("", False),
        ],
    )
    def test_checkpoint_selection(
        self,
        monkeypatch,
        choice,
        expected,
    ):

        monkeypatch.setattr(
            "builtins.input",
            lambda prompt: choice,
        )

        assert (
            select_checkpoint_mode()
            is expected
        )

    def test_invalid_choice_retried(
        self,
        monkeypatch,
    ):

        choices = iter(["invalid", "y"])

        monkeypatch.setattr(
            "builtins.input",
            lambda prompt: next(choices),
        )

        assert select_checkpoint_mode() is True
