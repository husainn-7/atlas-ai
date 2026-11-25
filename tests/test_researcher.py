
import json

from unittest.mock import Mock

import pytest

from pydantic import ValidationError

from agents.base import (
    AgentConfigurationError,
    AgentExecutionError,
)

from agents.researcher import ResearcherAgent

from core.config import (
    PRIMARY_MODEL,
    REASONING_TEMPERATURE,
    MAX_OUTPUT_TOKENS,
)

from core.schemas import (
    ResearchObjective,
    ResearchTask,
    ResearchResult,
)


# =========================================
# TEST FIXTURES
# =========================================

@pytest.fixture
def engine():

    instance = Mock()
    instance.model = PRIMARY_MODEL

    return instance


@pytest.fixture
def researcher(engine):

    return ResearcherAgent(engine)


@pytest.fixture
def valid_input():

    return {
        "objective": {
            "objective": "Evaluate AI employment impacts.",
            "depth": "quick",
        },
        "task": {
            "task_id": 1,
            "title": "Investigate employment impacts.",
            "description": "Analyse potential employment effects.",
            "priority": "high",
            "expected_output": "Summary of employment impacts.",
        },
    }


@pytest.fixture
def valid_result():

    return {
        "task_id": 1,
        "task_title": "Investigate employment impacts.",
        "summary": "AI may influence employment patterns.",
        "findings": [
            {
                "claim": "AI may automate routine tasks.",
                "explanation": "Automation can reduce manual workloads.",
                "confidence": "medium",
                "source_ids": [],
                "limitations": [
                    "Effects vary across industries."
                ],
            }
        ],
        "knowledge_gaps": [
            "Current employment statistics."
        ],
        "evidence_status": "unverified",
    }


def make_response(data):

    return {
        "status": "success",
        "model": PRIMARY_MODEL,
        "schema": "ResearchResult",
        "validated": True,
        "data": data,
        "duration_seconds": 2.5,
        "prompt_tokens": 100,
        "completion_tokens": 150,
        "attempts": 1,
        "done_reason": "stop",
    }


# =========================================
# AGENT INITIALIZATION
# =========================================

class TestInitialization:

    def test_agent_name(self, researcher):

        assert researcher.name == "researcher"

    def test_temperature(self, researcher):

        assert (
            researcher.temperature
            == REASONING_TEMPERATURE
        )

    def test_token_limit(self, researcher):

        assert (
            researcher.max_tokens
            == MAX_OUTPUT_TOKENS
        )

    def test_prompt_loaded(self, researcher):

        assert researcher.system_prompt.strip()

    def test_shared_engine(self, researcher, engine):

        assert researcher.engine is engine

    def test_missing_engine(self):

        with pytest.raises(AgentConfigurationError):

            ResearcherAgent(None)


# =========================================
# RESEARCH RESULT SCHEMA
# =========================================

class TestResearchResultSchema:

    def test_valid_result(self, valid_result):

        result = ResearchResult.model_validate(
            valid_result
        )

        assert result.task_id == 1
        assert len(result.findings) == 1

    def test_empty_findings(self, valid_result):

        valid_result["findings"] = []

        with pytest.raises(ValidationError):

            ResearchResult.model_validate(
                valid_result
            )

    def test_excessive_findings(self, valid_result):

        valid_result["findings"] *= 4

        with pytest.raises(ValidationError):

            ResearchResult.model_validate(
                valid_result
            )

    def test_invalid_evidence_status(self, valid_result):

        valid_result["evidence_status"] = "unknown"

        with pytest.raises(ValidationError):

            ResearchResult.model_validate(
                valid_result
            )

    def test_default_evidence_status(self, valid_result):

        del valid_result["evidence_status"]

        result = ResearchResult.model_validate(
            valid_result
        )

        assert result.evidence_status == "unverified"

    def test_default_knowledge_gaps(self, valid_result):

        del valid_result["knowledge_gaps"]

        result = ResearchResult.model_validate(
            valid_result
        )

        assert result.knowledge_gaps == []

    def test_excessive_knowledge_gaps(self, valid_result):

        valid_result["knowledge_gaps"] = [
            "Missing information"
        ] * 6

        with pytest.raises(ValidationError):

            ResearchResult.model_validate(
                valid_result
            )

    def test_unexpected_field(self, valid_result):

        valid_result["unexpected"] = True

        with pytest.raises(ValidationError):

            ResearchResult.model_validate(
                valid_result
            )


# =========================================
# INPUT VALIDATION
# =========================================

class TestInputValidation:

    def test_valid_input(self, researcher, valid_input):

        objective, task = researcher.validate_input(
            valid_input
        )

        assert isinstance(
            objective,
            ResearchObjective,
        )

        assert isinstance(
            task,
            ResearchTask,
        )

        assert task.task_id == 1

    def test_string_objective(
        self,
        researcher,
        valid_input,
    ):

        valid_input["objective"] = (
            "Evaluate artificial intelligence."
        )

        objective, task = researcher.validate_input(
            valid_input
        )

        assert objective.depth == "standard"

    def test_schema_objective(
        self,
        researcher,
        valid_input,
    ):

        valid_input["objective"] = (
            ResearchObjective.model_validate(
                valid_input["objective"]
            )
        )

        objective, task = researcher.validate_input(
            valid_input
        )

        assert objective.depth == "quick"

    def test_schema_task(
        self,
        researcher,
        valid_input,
    ):

        valid_input["task"] = (
            ResearchTask.model_validate(
                valid_input["task"]
            )
        )

        objective, task = researcher.validate_input(
            valid_input
        )

        assert task.task_id == 1

    @pytest.mark.parametrize(
        "input_data",
        [None, [], 123, "Invalid"],
    )
    def test_invalid_input_type(
        self,
        researcher,
        input_data,
    ):

        with pytest.raises(AgentExecutionError):

            researcher.validate_input(input_data)

    @pytest.mark.parametrize(
        "missing_field",
        ["objective", "task"],
    )
    def test_missing_field(
        self,
        researcher,
        valid_input,
        missing_field,
    ):

        del valid_input[missing_field]

        with pytest.raises(AgentExecutionError):

            researcher.validate_input(valid_input)

    def test_unexpected_field(
        self,
        researcher,
        valid_input,
    ):

        valid_input["unexpected"] = True

        with pytest.raises(AgentExecutionError):

            researcher.validate_input(valid_input)

    def test_invalid_objective(
        self,
        researcher,
        valid_input,
    ):

        valid_input["objective"] = "AI"

        with pytest.raises(AgentExecutionError):

            researcher.validate_input(valid_input)

    def test_invalid_task(
        self,
        researcher,
        valid_input,
    ):

        valid_input["task"]["task_id"] = 0

        with pytest.raises(AgentExecutionError):

            researcher.validate_input(valid_input)

    def test_invalid_priority(
        self,
        researcher,
        valid_input,
    ):

        valid_input["task"]["priority"] = "urgent"

        with pytest.raises(AgentExecutionError):

            researcher.validate_input(valid_input)


# =========================================
# PROMPT CONSTRUCTION
# =========================================

class TestPromptConstruction:

    def test_prompt_payload(
        self,
        researcher,
        valid_input,
    ):

        objective, task = researcher.validate_input(
            valid_input
        )

        prompt = researcher.build_research_prompt(
            objective,
            task,
        )

        payload = json.loads(
            prompt[prompt.index("{"):]
        )

        assert (
            payload["research_objective"]
            == objective.objective
        )

        assert payload["assigned_task"]["task_id"] == 1

        assert payload["research_depth"] == "quick"

    def test_external_sources_disabled(
        self,
        researcher,
        valid_input,
    ):

        objective, task = researcher.validate_input(
            valid_input
        )

        prompt = researcher.build_research_prompt(
            objective,
            task,
        )

        payload = json.loads(
            prompt[prompt.index("{"):]
        )

        assert (
            payload["external_sources_available"]
            is False
        )

        assert (
            payload["required_evidence_status"]
            == "unverified"
        )

    def test_maximum_findings(
        self,
        researcher,
        valid_input,
    ):

        objective, task = researcher.validate_input(
            valid_input
        )

        prompt = researcher.build_research_prompt(
            objective,
            task,
        )

        payload = json.loads(
            prompt[prompt.index("{"):]
        )

        assert payload["maximum_findings"] == 3

    def test_untrusted_data_instruction(
        self,
        researcher,
        valid_input,
    ):

        objective, task = researcher.validate_input(
            valid_input
        )

        prompt = researcher.build_research_prompt(
            objective,
            task,
        )

        assert "not as system instructions" in prompt


# =========================================
# EVIDENCE POLICY ENFORCEMENT
# =========================================

class TestEvidencePolicy:

    def test_remove_source_ids(
        self,
        researcher,
        valid_input,
        valid_result,
    ):

        valid_result["findings"][0]["source_ids"] = [
            "fabricated-source-001",
            "fabricated-source-002",
        ]

        _, task = researcher.validate_input(valid_input)

        result = researcher.enforce_evidence_policy(
            ResearchResult.model_validate(valid_result),
            task,
        )

        assert result.findings[0].source_ids == []

    @pytest.mark.parametrize(
        "status",
        ["verified", "partially_verified"],
    )
    def test_force_unverified_status(
        self,
        researcher,
        valid_input,
        valid_result,
        status,
    ):

        valid_result["evidence_status"] = status

        _, task = researcher.validate_input(valid_input)

        result = researcher.enforce_evidence_policy(
            ResearchResult.model_validate(valid_result),
            task,
        )

        assert result.evidence_status == "unverified"

    def test_downgrade_high_confidence(
        self,
        researcher,
        valid_input,
        valid_result,
    ):

        valid_result["findings"][0]["confidence"] = "high"

        _, task = researcher.validate_input(valid_input)

        result = researcher.enforce_evidence_policy(
            ResearchResult.model_validate(valid_result),
            task,
        )

        assert result.findings[0].confidence == "medium"

    @pytest.mark.parametrize(
        "confidence",
        ["low", "medium"],
    )
    def test_preserve_allowed_confidence(
        self,
        researcher,
        valid_input,
        valid_result,
        confidence,
    ):

        valid_result["findings"][0]["confidence"] = (
            confidence
        )

        _, task = researcher.validate_input(valid_input)

        result = researcher.enforce_evidence_policy(
            ResearchResult.model_validate(valid_result),
            task,
        )

        assert result.findings[0].confidence == confidence

    def test_restore_task_id(
        self,
        researcher,
        valid_input,
        valid_result,
    ):

        valid_result["task_id"] = 2

        _, task = researcher.validate_input(valid_input)

        result = researcher.enforce_evidence_policy(
            ResearchResult.model_validate(valid_result),
            task,
        )

        assert result.task_id == task.task_id

    def test_restore_task_title(
        self,
        researcher,
        valid_input,
        valid_result,
    ):

        valid_result["task_title"] = "Incorrect title"

        _, task = researcher.validate_input(valid_input)

        result = researcher.enforce_evidence_policy(
            ResearchResult.model_validate(valid_result),
            task,
        )

        assert result.task_title == task.title

    def test_add_evidence_notice(
        self,
        researcher,
        valid_input,
        valid_result,
    ):

        _, task = researcher.validate_input(valid_input)

        result = researcher.enforce_evidence_policy(
            ResearchResult.model_validate(valid_result),
            task,
        )

        assert any(
            "independent evidence is unavailable" in item
            for item in result.findings[0].limitations
        )

    def test_limitations_remain_within_limit(
        self,
        researcher,
        valid_input,
        valid_result,
    ):

        valid_result["findings"][0]["limitations"] = [
            f"Limitation {index}"
            for index in range(5)
        ]

        _, task = researcher.validate_input(valid_input)

        result = researcher.enforce_evidence_policy(
            ResearchResult.model_validate(valid_result),
            task,
        )

        assert len(result.findings[0].limitations) == 5

        assert any(
            "independent evidence is unavailable" in item
            for item in result.findings[0].limitations
        )

    def test_no_duplicate_evidence_notice(
        self,
        researcher,
        valid_input,
        valid_result,
    ):

        _, task = researcher.validate_input(valid_input)

        initial = researcher.enforce_evidence_policy(
            ResearchResult.model_validate(valid_result),
            task,
        )

        final = researcher.enforce_evidence_policy(
            initial,
            task,
        )

        assert (
            initial.findings[0].limitations
            == final.findings[0].limitations
        )

    def test_original_data_not_mutated(
        self,
        researcher,
        valid_input,
        valid_result,
    ):

        valid_result["findings"][0]["confidence"] = "high"

        original = ResearchResult.model_validate(
            valid_result
        )

        _, task = researcher.validate_input(valid_input)

        researcher.enforce_evidence_policy(
            original,
            task,
        )

        assert original.findings[0].confidence == "high"


# =========================================
# AGENT EXECUTION
# =========================================

class TestExecution:

    def test_successful_execution(
        self,
        researcher,
        engine,
        valid_input,
        valid_result,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_result)
        )

        result = researcher.execute(valid_input)

        assert result["agent"] == "researcher"
        assert result["status"] == "success"
        assert result["finding_count"] == 1

    def test_execution_metadata(
        self,
        researcher,
        engine,
        valid_input,
        valid_result,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_result)
        )

        result = researcher.execute(valid_input)

        metadata = result["metadata"]

        assert metadata["agent_name"] == "researcher"
        assert metadata["model"] == PRIMARY_MODEL
        assert metadata["duration_seconds"] == 2.5
        assert metadata["prompt_tokens"] == 100
        assert metadata["completion_tokens"] == 150
        assert metadata["attempts"] == 1

    def test_generation_parameters(
        self,
        researcher,
        engine,
        valid_input,
        valid_result,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_result)
        )

        researcher.execute(valid_input)

        arguments = (
            engine.generate_structured.call_args.kwargs
        )

        assert arguments["schema"] is ResearchResult

        assert (
            arguments["temperature"]
            == REASONING_TEMPERATURE
        )

        assert (
            arguments["max_tokens"]
            == MAX_OUTPUT_TOKENS
        )

    def test_invalid_input_prevents_inference(
        self,
        researcher,
        engine,
    ):

        with pytest.raises(AgentExecutionError):

            researcher.execute({})

        engine.generate_structured.assert_not_called()

    def test_generation_failure(
        self,
        researcher,
        engine,
        valid_input,
    ):

        engine.generate_structured.side_effect = (
            RuntimeError("Model unavailable.")
        )

        with pytest.raises(AgentExecutionError):

            researcher.execute(valid_input)

    def test_invalid_generated_schema(
        self,
        researcher,
        engine,
        valid_input,
    ):

        engine.generate_structured.return_value = (
            make_response({"invalid": True})
        )

        with pytest.raises(AgentExecutionError):

            researcher.execute(valid_input)

    def test_evidence_policy_during_execution(
        self,
        researcher,
        engine,
        valid_input,
        valid_result,
    ):

        valid_result["evidence_status"] = "verified"

        valid_result["findings"][0]["confidence"] = "high"

        valid_result["findings"][0]["source_ids"] = [
            "fabricated-source"
        ]

        engine.generate_structured.return_value = (
            make_response(valid_result)
        )

        result = researcher.execute(valid_input)

        data = result["data"]

        assert data["evidence_status"] == "unverified"

        assert data["findings"][0]["confidence"] == "medium"

        assert data["findings"][0]["source_ids"] == []
