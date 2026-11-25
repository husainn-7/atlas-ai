
import json

import pytest

from pydantic import ValidationError

from core.config import (
    MAX_RESEARCH_TASKS,
    MAX_RESEARCH_OBJECTIVE_LENGTH,
)

from core.schemas import (
    ResearchObjective,
    ResearchTask,
    ResearchPlan,
    ResearchFinding,
    AgentExecutionMetadata,
    StructuredAnswer,
)


# =========================================
# TEST DATA
# =========================================

@pytest.fixture
def valid_task():

    return {
        "task_id": 1,
        "title": "Analyse AI adoption",
        "description": "Investigate current AI adoption trends.",
        "priority": "high",
        "expected_output": "Summary of adoption trends.",
    }


@pytest.fixture
def valid_finding():

    return {
        "claim": "AI can improve productivity.",
        "explanation": "Automation can reduce repetitive work.",
        "confidence": "medium",
        "source_ids": ["source-001"],
        "limitations": ["Industry differences"],
    }


@pytest.fixture
def valid_metadata():

    return {
        "agent_name": "planner",
        "model": "llama3.2:latest",
        "status": "success",
        "duration_seconds": 12.5,
        "prompt_tokens": 50,
        "completion_tokens": 100,
        "attempts": 1,
    }


@pytest.fixture
def valid_answer():

    return {
        "topic": "Artificial Intelligence",
        "summary": "AI systems perform computational tasks.",
        "key_points": [
            "Supports automation.",
            "Requires suitable training data.",
        ],
        "limitations": [
            "Potential model bias.",
        ],
    }


# =========================================
# RESEARCH OBJECTIVE TESTS
# =========================================

class TestResearchObjective:

    def test_valid_objective(self):

        result = ResearchObjective(
            objective="Evaluate artificial intelligence."
        )

        assert result.objective == (
            "Evaluate artificial intelligence."
        )

    def test_default_depth(self):

        result = ResearchObjective(
            objective="Research renewable energy."
        )

        assert result.depth == "standard"

    def test_quick_depth(self):

        result = ResearchObjective(
            objective="Research renewable energy.",
            depth="quick",
        )

        assert result.depth == "quick"

    def test_deep_depth(self):

        result = ResearchObjective(
            objective="Research renewable energy.",
            depth="deep",
        )

        assert result.depth == "deep"

    def test_invalid_depth(self):

        with pytest.raises(ValidationError):

            ResearchObjective(
                objective="Research renewable energy.",
                depth="unknown",
            )

    def test_empty_objective(self):

        with pytest.raises(ValidationError):

            ResearchObjective(objective="")

    def test_short_objective(self):

        with pytest.raises(ValidationError):

            ResearchObjective(objective="AI")

    def test_oversized_objective(self):

        with pytest.raises(ValidationError):

            ResearchObjective(
                objective="A" * (
                    MAX_RESEARCH_OBJECTIVE_LENGTH + 1
                )
            )

    def test_whitespace_normalization(self):

        result = ResearchObjective(
            objective="   Research AI adoption.   "
        )

        assert result.objective == "Research AI adoption."

    def test_unexpected_field(self):

        with pytest.raises(ValidationError):

            ResearchObjective(
                objective="Research renewable energy.",
                unknown_field=True,
            )


# =========================================
# RESEARCH TASK TESTS
# =========================================

class TestResearchTask:

    def test_valid_task(self, valid_task):

        task = ResearchTask(**valid_task)

        assert task.task_id == 1
        assert task.priority == "high"

    def test_zero_task_id(self, valid_task):

        valid_task["task_id"] = 0

        with pytest.raises(ValidationError):
            ResearchTask(**valid_task)

    def test_excessive_task_id(self, valid_task):

        valid_task["task_id"] = MAX_RESEARCH_TASKS + 1

        with pytest.raises(ValidationError):
            ResearchTask(**valid_task)

    def test_invalid_priority(self, valid_task):

        valid_task["priority"] = "urgent"

        with pytest.raises(ValidationError):
            ResearchTask(**valid_task)

    def test_empty_title(self, valid_task):

        valid_task["title"] = ""

        with pytest.raises(ValidationError):
            ResearchTask(**valid_task)

    def test_oversized_title(self, valid_task):

        valid_task["title"] = "A" * 151

        with pytest.raises(ValidationError):
            ResearchTask(**valid_task)

    def test_empty_description(self, valid_task):

        valid_task["description"] = ""

        with pytest.raises(ValidationError):
            ResearchTask(**valid_task)

    def test_oversized_description(self, valid_task):

        valid_task["description"] = "A" * 501

        with pytest.raises(ValidationError):
            ResearchTask(**valid_task)

    def test_missing_expected_output(self, valid_task):

        del valid_task["expected_output"]

        with pytest.raises(ValidationError):
            ResearchTask(**valid_task)


# =========================================
# RESEARCH PLAN TESTS
# =========================================

class TestResearchPlan:

    def test_valid_plan(self, valid_task):

        result = ResearchPlan(
            objective="Research AI adoption.",
            summary="Evaluate current adoption trends.",
            tasks=[valid_task],
        )

        assert len(result.tasks) == 1

    def test_empty_task_list(self):

        with pytest.raises(ValidationError):

            ResearchPlan(
                objective="Research AI adoption.",
                summary="Evaluate adoption trends.",
                tasks=[],
            )

    def test_excessive_tasks(self, valid_task):

        with pytest.raises(ValidationError):

            ResearchPlan(
                objective="Research AI adoption.",
                summary="Evaluate adoption trends.",
                tasks=[valid_task] * (
                    MAX_RESEARCH_TASKS + 1
                ),
            )

    def test_invalid_nested_task(self, valid_task):

        valid_task["priority"] = "invalid"

        with pytest.raises(ValidationError):

            ResearchPlan(
                objective="Research AI adoption.",
                summary="Evaluate adoption trends.",
                tasks=[valid_task],
            )

    def test_plan_serialization(self, valid_task):

        plan = ResearchPlan(
            objective="Research AI adoption.",
            summary="Evaluate adoption trends.",
            tasks=[valid_task],
        )

        data = plan.model_dump(mode="json")

        assert isinstance(data, dict)
        assert isinstance(data["tasks"], list)
        assert data["tasks"][0]["task_id"] == 1


# =========================================
# RESEARCH FINDING TESTS
# =========================================

class TestResearchFinding:

    def test_valid_finding(self, valid_finding):

        finding = ResearchFinding(**valid_finding)

        assert finding.confidence == "medium"

    def test_invalid_confidence(self, valid_finding):

        valid_finding["confidence"] = "certain"

        with pytest.raises(ValidationError):
            ResearchFinding(**valid_finding)

    def test_empty_claim(self, valid_finding):

        valid_finding["claim"] = ""

        with pytest.raises(ValidationError):
            ResearchFinding(**valid_finding)

    def test_oversized_claim(self, valid_finding):

        valid_finding["claim"] = "A" * 1001

        with pytest.raises(ValidationError):
            ResearchFinding(**valid_finding)

    def test_excessive_sources(self, valid_finding):

        valid_finding["source_ids"] = [
            f"source-{index}"
            for index in range(11)
        ]

        with pytest.raises(ValidationError):
            ResearchFinding(**valid_finding)

    def test_excessive_limitations(self, valid_finding):

        valid_finding["limitations"] = [
            "Limitation"
        ] * 6

        with pytest.raises(ValidationError):
            ResearchFinding(**valid_finding)

    def test_default_source_ids(self, valid_finding):

        del valid_finding["source_ids"]

        result = ResearchFinding(**valid_finding)

        assert result.source_ids == []

    def test_default_limitations(self, valid_finding):

        del valid_finding["limitations"]

        result = ResearchFinding(**valid_finding)

        assert result.limitations == []


# =========================================
# AGENT METADATA TESTS
# =========================================

class TestAgentExecutionMetadata:

    def test_valid_metadata(self, valid_metadata):

        result = AgentExecutionMetadata(
            **valid_metadata
        )

        assert result.status == "success"
        assert result.duration_seconds == 12.5

    def test_negative_duration(self, valid_metadata):

        valid_metadata["duration_seconds"] = -1

        with pytest.raises(ValidationError):
            AgentExecutionMetadata(**valid_metadata)

    def test_negative_prompt_tokens(self, valid_metadata):

        valid_metadata["prompt_tokens"] = -1

        with pytest.raises(ValidationError):
            AgentExecutionMetadata(**valid_metadata)

    def test_negative_completion_tokens(
        self,
        valid_metadata,
    ):

        valid_metadata["completion_tokens"] = -1

        with pytest.raises(ValidationError):
            AgentExecutionMetadata(**valid_metadata)

    def test_invalid_attempt_count(self, valid_metadata):

        valid_metadata["attempts"] = 0

        with pytest.raises(ValidationError):
            AgentExecutionMetadata(**valid_metadata)

    def test_invalid_status(self, valid_metadata):

        valid_metadata["status"] = "unknown"

        with pytest.raises(ValidationError):
            AgentExecutionMetadata(**valid_metadata)


# =========================================
# STRUCTURED ANSWER TESTS
# =========================================

class TestStructuredAnswer:

    def test_valid_answer(self, valid_answer):

        result = StructuredAnswer(**valid_answer)

        assert result.topic == "Artificial Intelligence"

    def test_empty_topic(self, valid_answer):

        valid_answer["topic"] = ""

        with pytest.raises(ValidationError):
            StructuredAnswer(**valid_answer)

    def test_empty_summary(self, valid_answer):

        valid_answer["summary"] = ""

        with pytest.raises(ValidationError):
            StructuredAnswer(**valid_answer)

    def test_oversized_summary(self, valid_answer):

        valid_answer["summary"] = "A" * 1001

        with pytest.raises(ValidationError):
            StructuredAnswer(**valid_answer)

    def test_empty_key_points(self, valid_answer):

        valid_answer["key_points"] = []

        with pytest.raises(ValidationError):
            StructuredAnswer(**valid_answer)

    def test_excessive_key_points(self, valid_answer):

        valid_answer["key_points"] = ["Point"] * 6

        with pytest.raises(ValidationError):
            StructuredAnswer(**valid_answer)

    def test_excessive_limitations(self, valid_answer):

        valid_answer["limitations"] = [
            "Limitation"
        ] * 6

        with pytest.raises(ValidationError):
            StructuredAnswer(**valid_answer)

    def test_unexpected_field(self, valid_answer):

        valid_answer["unexpected"] = "Invalid"

        with pytest.raises(ValidationError):
            StructuredAnswer(**valid_answer)

    def test_json_validation(self, valid_answer):

        result = StructuredAnswer.model_validate_json(
            json.dumps(valid_answer),
            strict=True,
        )

        assert result.topic == "Artificial Intelligence"

    def test_malformed_json(self):

        with pytest.raises(ValidationError):

            StructuredAnswer.model_validate_json(
                "This is not JSON.",
                strict=True,
            )

    def test_invalid_json_field_type(self, valid_answer):

        valid_answer["topic"] = 123

        with pytest.raises(ValidationError):

            StructuredAnswer.model_validate_json(
                json.dumps(valid_answer),
                strict=True,
            )

    def test_json_round_trip(self, valid_answer):

        original = StructuredAnswer(**valid_answer)

        serialized = original.model_dump_json()

        restored = StructuredAnswer.model_validate_json(
            serialized,
            strict=True,
        )

        assert original == restored

    def test_json_schema_generation(self):

        schema = StructuredAnswer.model_json_schema()

        assert schema["type"] == "object"

        assert schema["additionalProperties"] is False

        assert "topic" in schema["required"]

        assert "summary" in schema["required"]

        assert "key_points" in schema["required"]
