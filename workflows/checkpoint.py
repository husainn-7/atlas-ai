
import json
import os
import re
import tempfile

from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel

from core.config import DATA_DIR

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

from workflows.state import (
    ResearchWorkflowState,
    create_initial_state,
)


# =========================================
# CHECKPOINT CONFIGURATION
# =========================================

CHECKPOINT_VERSION = 1

CHECKPOINT_DIR = DATA_DIR / "checkpoints"

MAX_CHECKPOINT_SIZE = 5 * 1024 * 1024


# =========================================
# CHECKPOINT EXCEPTIONS
# =========================================

class CheckpointError(Exception):
    pass


class CheckpointNotFoundError(CheckpointError):
    pass


class CheckpointValidationError(CheckpointError):
    pass


# =========================================
# WORKFLOW CHECKPOINT MANAGER
# =========================================

class CheckpointManager:

    def __init__(
        self,
        directory: Path = CHECKPOINT_DIR,
    ):

        self.directory = Path(directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    # =====================================
    # CHECKPOINT IDENTIFICATION
    # =====================================

    @staticmethod
    def generate_run_id() -> str:

        return uuid4().hex

    @staticmethod
    def validate_run_id(run_id: str) -> None:

        if (
            not isinstance(run_id, str)
            or re.fullmatch(
                r"[a-f0-9]{32}",
                run_id,
            ) is None
        ):

            raise CheckpointValidationError(
                "Invalid checkpoint run ID."
            )

    def get_checkpoint_path(
        self,
        run_id: str,
    ) -> Path:

        self.validate_run_id(run_id)

        return self.directory / f"{run_id}.json"

    # =====================================
    # STATE SERIALIZATION
    # =====================================

    @classmethod
    def serialize_value(cls, value):

        if isinstance(value, BaseModel):

            return value.model_dump(mode="json")

        if isinstance(value, dict):

            return {
                key: cls.serialize_value(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):

            return [
                cls.serialize_value(item)
                for item in value
            ]

        return value

    # =====================================
    # STATE DESERIALIZATION
    # =====================================

    @staticmethod
    def deserialize_state(
        payload: dict,
    ) -> ResearchWorkflowState:

        if not isinstance(payload, dict):

            raise CheckpointValidationError(
                "Checkpoint state must be a dictionary."
            )

        try:

            objective = ResearchObjective.model_validate(
                payload["objective"],
                strict=True,
            )

            state = create_initial_state(objective)

            if set(payload) != set(state):

                raise CheckpointValidationError(
                    "Checkpoint state fields do not match "
                    "the current workflow schema."
                )

            single_models = {
                "plan": ResearchPlan,
                "analysis": AnalysisResult,
                "critique": CritiqueResult,
                "verification": VerificationResult,
                "report": ResearchReport,
            }

            list_models = {
                "research_results": ResearchResult,
                "revision_history": CritiqueResult,
                "execution_history": AgentExecutionMetadata,
            }

            for key, value in payload.items():

                if key == "objective":

                    continue

                if key in single_models:

                    state[key] = (
                        single_models[key].model_validate(
                            value,
                            strict=True,
                        )
                        if value is not None
                        else None
                    )

                elif key in list_models:

                    if not isinstance(value, list):

                        raise CheckpointValidationError(
                            f"Invalid checkpoint field: {key}"
                        )

                    state[key] = [
                        list_models[key].model_validate(
                            item,
                            strict=True,
                        )
                        for item in value
                    ]

                else:

                    state[key] = value

            if state["status"] not in {
                "pending",
                "running",
                "completed",
                "failed",
            }:

                raise CheckpointValidationError(
                    "Invalid checkpoint workflow status."
                )

            for key in (
                "execution_count",
                "revision_count",
            ):

                value = state[key]

                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):

                    raise CheckpointValidationError(
                        f"Invalid checkpoint counter: {key}"
                    )

            if state["execution_count"] != len(
                state["execution_history"]
            ):

                raise CheckpointValidationError(
                    "Execution history count mismatch."
                )

            return state

        except CheckpointError:

            raise

        except Exception as exception:

            raise CheckpointValidationError(
                "Unable to restore checkpoint state."
            ) from exception

    # =====================================
    # ATOMIC CHECKPOINT SAVING
    # =====================================

    def save(
        self,
        run_id: str,
        state: ResearchWorkflowState,
        model: str,
        next_node: str,
        max_executions: int,
        max_revisions: int,
    ) -> Path:

        destination = self.get_checkpoint_path(
            run_id
        )

        payload = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "run_id": run_id,

            "saved_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "model": model,
            "next_node": next_node,
            "max_executions": max_executions,
            "max_revisions": max_revisions,

            "state": self.serialize_value(
                state
            ),
        }

        encoded = json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

        if len(encoded) > MAX_CHECKPOINT_SIZE:

            raise CheckpointError(
                "Checkpoint exceeds maximum file size."
            )

        temporary_path = None

        try:

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.directory,
                suffix=".tmp",
                delete=False,
            ) as temporary_file:

                temporary_path = Path(
                    temporary_file.name
                )

                temporary_file.write(encoded)

                temporary_file.flush()

                os.fsync(
                    temporary_file.fileno()
                )

            os.replace(
                temporary_path,
                destination,
            )

            return destination

        except OSError as exception:

            raise CheckpointError(
                "Unable to save workflow checkpoint."
            ) from exception

        finally:

            if (
                temporary_path is not None
                and temporary_path.exists()
            ):

                temporary_path.unlink(
                    missing_ok=True
                )

    # =====================================
    # CHECKPOINT LOADING
    # =====================================

    def load(
        self,
        run_id: str,
    ) -> dict:

        path = self.get_checkpoint_path(run_id)

        if not path.is_file():

            raise CheckpointNotFoundError(
                f"Checkpoint not found: {run_id}"
            )

        try:

            with path.open("rb") as checkpoint_file:

                raw = checkpoint_file.read(
                    MAX_CHECKPOINT_SIZE + 1
                )

            if len(raw) > MAX_CHECKPOINT_SIZE:

                raise CheckpointValidationError(
                    "Checkpoint exceeds maximum file size."
                )

            payload = json.loads(
                raw.decode("utf-8")
            )

            if not isinstance(payload, dict):

                raise CheckpointValidationError(
                    "Invalid checkpoint document."
                )

            if (
                payload.get("checkpoint_version")
                != CHECKPOINT_VERSION
            ):

                raise CheckpointValidationError(
                    "Unsupported checkpoint version."
                )

            if payload.get("run_id") != run_id:

                raise CheckpointValidationError(
                    "Checkpoint run ID mismatch."
                )

            payload["state"] = self.deserialize_state(
                payload["state"]
            )

            return payload

        except CheckpointError:

            raise

        except Exception as exception:

            raise CheckpointValidationError(
                "Unable to load workflow checkpoint."
            ) from exception

    # =====================================
    # CHECKPOINT DISCOVERY
    # =====================================

    def list_checkpoints(self) -> list[dict]:

        checkpoints = []

        for path in self.directory.glob("*.json"):

            try:

                payload = self.load(path.stem)

                state = payload["state"]

                checkpoints.append({
                    "run_id": payload["run_id"],
                    "saved_at": payload["saved_at"],
                    "model": payload["model"],
                    "objective": (
                        state["objective"].objective
                    ),
                    "status": state["status"],
                    "next_node": payload["next_node"],
                    "execution_count": (
                        state["execution_count"]
                    ),
                })

            except (CheckpointError, KeyError):

                continue

        checkpoints.sort(
            key=lambda item: item["saved_at"],
            reverse=True,
        )

        return checkpoints

    # =====================================
    # CHECKPOINT DELETION
    # =====================================

    def delete(
        self,
        run_id: str,
    ) -> bool:

        path = self.get_checkpoint_path(run_id)

        if not path.exists():

            return False

        path.unlink()

        return True
