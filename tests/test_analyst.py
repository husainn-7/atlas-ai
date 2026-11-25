
import json

from unittest.mock import Mock

import pytest

from pydantic import ValidationError

from agents.base import (
    AgentConfigurationError,
    AgentExecutionError,
)

from agents.analyst import AnalystAgent

from core.config import (
    PRIMARY_MODEL,
    REASONING_TEMPERATURE,
    MAX_OUTPUT_TOKENS,
    MAX_RESEARCH_TASKS,
)

from core.schemas import (
    ResearchObjective,
    ResearchResult,
    AnalyticalInsight,
    ResearchInconsistency,
    AnalysisResult,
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
def analyst(engine):

    return AnalystAgent(engine)


def make_research_result(task_id=1):

    return {
        "task_id": task_id,
        "task_title": f"Research task {task_id}",
        "summary": "AI may influence employment patterns.",
        "findings": [
            {
                "claim": "AI may automate routine tasks.",
                "explanation": (
                    "Automation can reduce manual workloads."
                ),
                "confidence": "medium",
                "source_ids": [],
                "limitations": [
                    "Impact varies across industries."
                ],
            }
        ],
        "knowledge_gaps": [
            "Current employment statistics."
        ],
        "evidence_status": "unverified",
    }


@pytest.fixture
def valid_input():

    return {
        "objective": {
            "objective": "Evaluate AI employment impacts.",
            "depth": "quick",
        },
        "research_results": [
            make_research_result(1),
            make_research_result(2),
        ],
    }


@pytest.fixture
def valid_analysis():

    return {
        "objective": "Evaluate AI employment impacts.",
        "summary": (
            "AI may influence employment through automation."
        ),
        "insights": [
            {
                "insight": "AI may change employment patterns.",
                "reasoning": (
                    "Automation may reduce routine workloads."
                ),
                "supporting_task_ids": [1, 2],
                "confidence": "medium",
                "limitations": [
                    "Current statistics are unavailable."
                ],
            }
        ],
        "patterns": [
            "Automation may affect routine tasks."
        ],
        "inconsistencies": [],
        "assumptions": [
            "AI adoption continues across industries."
        ],
        "knowledge_gaps": [
            "Industry-specific employment data."
        ],
        "overall_confidence": "medium",
        "evidence_status": "unverified",
    }


def make_response(data):

    return {
        "status": "success",
        "model": PRIMARY_MODEL,
        "schema": "AnalysisResult",
        "validated": True,
        "data": data,
        "duration_seconds": 3.5,
        "prompt_tokens": 200,
        "completion_tokens": 150,
        "attempts": 1,
        "done_reason": "stop",
    }


# =========================================
# AGENT INITIALIZATION
# =========================================

class TestInitialization:

    def test_agent_name(self, analyst):

        assert analyst.name == "analyst"

    def test_temperature(self, analyst):

        assert (
            analyst.temperature
            == REASONING_TEMPERATURE
        )

    def test_token_limit(self, analyst):

        assert (
            analyst.max_tokens
            == MAX_OUTPUT_TOKENS
        )

    def test_prompt_loaded(self, analyst):

        assert analyst.system_prompt.strip()

    def test_shared_engine(self, analyst, engine):

        assert analyst.engine is engine

    def test_missing_engine(self):

        with pytest.raises(AgentConfigurationError):

            AnalystAgent(None)


# =========================================
# ANALYSIS SCHEMA VALIDATION
# =========================================

class TestAnalysisSchema:

    def test_valid_analysis(self, valid_analysis):

        result = AnalysisResult.model_validate(
            valid_analysis
        )

        assert len(result.insights) == 1

    @pytest.mark.parametrize(
        "count",
        [0, 4],
    )
    def test_invalid_insight_count(
        self,
        valid_analysis,
        count,
    ):

        valid_analysis["insights"] *= count

        with pytest.raises(ValidationError):

            AnalysisResult.model_validate(
                valid_analysis
            )

    def test_empty_supporting_ids(
        self,
        valid_analysis,
    ):

        valid_analysis["insights"][0][
            "supporting_task_ids"
        ] = []

        with pytest.raises(ValidationError):

            AnalysisResult.model_validate(
                valid_analysis
            )

    def test_invalid_insight_confidence(
        self,
        valid_analysis,
    ):

        valid_analysis["insights"][0][
            "confidence"
        ] = "certain"

        with pytest.raises(ValidationError):

            AnalysisResult.model_validate(
                valid_analysis
            )

    def test_invalid_overall_confidence(
        self,
        valid_analysis,
    ):

        valid_analysis["overall_confidence"] = "unknown"

        with pytest.raises(ValidationError):

            AnalysisResult.model_validate(
                valid_analysis
            )

    def test_invalid_evidence_status(
        self,
        valid_analysis,
    ):

        valid_analysis["evidence_status"] = "unknown"

        with pytest.raises(ValidationError):

            AnalysisResult.model_validate(
                valid_analysis
            )

    def test_unexpected_field(self, valid_analysis):

        valid_analysis["unexpected"] = True

        with pytest.raises(ValidationError):

            AnalysisResult.model_validate(
                valid_analysis
            )

    def test_valid_inconsistency(self):

        result = ResearchInconsistency(
            description="Potentially conflicting findings.",
            related_task_ids=[1, 2],
            severity="medium",
            suggested_resolution=(
                "Collect independent supporting evidence."
            ),
        )

        assert result.severity == "medium"

    def test_invalid_inconsistency_severity(self):

        with pytest.raises(ValidationError):

            ResearchInconsistency(
                description="Potentially conflicting findings.",
                related_task_ids=[1, 2],
                severity="critical",
                suggested_resolution=(
                    "Collect independent supporting evidence."
                ),
            )


# =========================================
# INPUT VALIDATION
# =========================================

class TestInputValidation:

    def test_valid_input(self, analyst, valid_input):

        objective, results = analyst.validate_input(
            valid_input
        )

        assert isinstance(
            objective,
            ResearchObjective,
        )

        assert len(results) == 2

        assert isinstance(
            results[0],
            ResearchResult,
        )

    def test_string_objective(
        self,
        analyst,
        valid_input,
    ):

        valid_input["objective"] = (
            "Evaluate employment trends."
        )

        objective, results = analyst.validate_input(
            valid_input
        )

        assert objective.depth == "standard"

    def test_schema_objective(
        self,
        analyst,
        valid_input,
    ):

        valid_input["objective"] = (
            ResearchObjective.model_validate(
                valid_input["objective"]
            )
        )

        objective, results = analyst.validate_input(
            valid_input
        )

        assert objective.depth == "quick"

    def test_schema_research_results(
        self,
        analyst,
        valid_input,
    ):

        valid_input["research_results"] = [
            ResearchResult.model_validate(item)
            for item in valid_input["research_results"]
        ]

        objective, results = analyst.validate_input(
            valid_input
        )

        assert len(results) == 2

    @pytest.mark.parametrize(
        "input_data",
        [None, [], 123, "Invalid"],
    )
    def test_invalid_input_type(
        self,
        analyst,
        input_data,
    ):

        with pytest.raises(AgentExecutionError):

            analyst.validate_input(input_data)

    @pytest.mark.parametrize(
        "field",
        ["objective", "research_results"],
    )
    def test_missing_field(
        self,
        analyst,
        valid_input,
        field,
    ):

        del valid_input[field]

        with pytest.raises(AgentExecutionError):

            analyst.validate_input(valid_input)

    def test_unexpected_field(
        self,
        analyst,
        valid_input,
    ):

        valid_input["unexpected"] = True

        with pytest.raises(AgentExecutionError):

            analyst.validate_input(valid_input)

    def test_empty_results(
        self,
        analyst,
        valid_input,
    ):

        valid_input["research_results"] = []

        with pytest.raises(AgentExecutionError):

            analyst.validate_input(valid_input)

    def test_excessive_results(
        self,
        analyst,
        valid_input,
    ):

        valid_input["research_results"] = [
            make_research_result(1)
            for _ in range(MAX_RESEARCH_TASKS + 1)
        ]

        with pytest.raises(AgentExecutionError):

            analyst.validate_input(valid_input)

    def test_invalid_results_type(
        self,
        analyst,
        valid_input,
    ):

        valid_input["research_results"] = {}

        with pytest.raises(AgentExecutionError):

            analyst.validate_input(valid_input)

    def test_duplicate_task_ids(
        self,
        analyst,
        valid_input,
    ):

        valid_input["research_results"][1][
            "task_id"
        ] = 1

        with pytest.raises(
            AgentExecutionError,
            match="Duplicate research task IDs",
        ):

            analyst.validate_input(valid_input)

    def test_invalid_nested_result(
        self,
        analyst,
        valid_input,
    ):

        valid_input["research_results"][0][
            "findings"
        ] = []

        with pytest.raises(AgentExecutionError):

            analyst.validate_input(valid_input)

    def test_invalid_objective(
        self,
        analyst,
        valid_input,
    ):

        valid_input["objective"] = "AI"

        with pytest.raises(AgentExecutionError):

            analyst.validate_input(valid_input)


# =========================================
# CONTEXT COMPRESSION
# =========================================

class TestContextCompression:

    def test_preserve_task_ids(
        self,
        analyst,
        valid_input,
    ):

        _, results = analyst.validate_input(
            valid_input
        )

        context = analyst.prepare_research_context(
            results
        )

        assert [
            item["task_id"]
            for item in context
        ] == [1, 2]

    def test_claim_compression(
        self,
        analyst,
        valid_input,
    ):

        valid_input["research_results"][0][
            "findings"
        ][0]["claim"] = "A" * 500

        _, results = analyst.validate_input(
            valid_input
        )

        context = analyst.prepare_research_context(
            results
        )

        assert len(
            context[0]["findings"][0]["claim"]
        ) == 300

    def test_explanation_compression(
        self,
        analyst,
        valid_input,
    ):

        valid_input["research_results"][0][
            "findings"
        ][0]["explanation"] = "A" * 600

        _, results = analyst.validate_input(
            valid_input
        )

        context = analyst.prepare_research_context(
            results
        )

        assert len(
            context[0]["findings"][0]["explanation"]
        ) == 400

    def test_context_confidence_restriction(
        self,
        analyst,
        valid_input,
    ):

        valid_input["research_results"][0][
            "findings"
        ][0]["confidence"] = "high"

        _, results = analyst.validate_input(
            valid_input
        )

        context = analyst.prepare_research_context(
            results
        )

        assert (
            context[0]["findings"][0]["confidence"]
            == "medium"
        )

    def test_context_evidence_restriction(
        self,
        analyst,
        valid_input,
    ):

        valid_input["research_results"][0][
            "evidence_status"
        ] = "verified"

        _, results = analyst.validate_input(
            valid_input
        )

        context = analyst.prepare_research_context(
            results
        )

        assert (
            context[0]["evidence_status"]
            == "unverified"
        )

    def test_original_context_not_mutated(
        self,
        analyst,
        valid_input,
    ):

        valid_input["research_results"][0][
            "findings"
        ][0]["claim"] = "A" * 500

        _, results = analyst.validate_input(
            valid_input
        )

        analyst.prepare_research_context(results)

        assert len(
            results[0].findings[0].claim
        ) == 500


# =========================================
# PROMPT CONSTRUCTION
# =========================================

class TestPromptConstruction:

    def test_available_task_ids(
        self,
        analyst,
        valid_input,
    ):

        objective, results = analyst.validate_input(
            valid_input
        )

        prompt = analyst.build_analysis_prompt(
            objective,
            results,
        )

        payload = json.loads(
            prompt[prompt.index("{"):]
        )

        assert payload["available_task_ids"] == [1, 2]

    def test_original_objective(
        self,
        analyst,
        valid_input,
    ):

        objective, results = analyst.validate_input(
            valid_input
        )

        prompt = analyst.build_analysis_prompt(
            objective,
            results,
        )

        payload = json.loads(
            prompt[prompt.index("{"):]
        )

        assert (
            payload["research_objective"]
            == objective.objective
        )

    def test_evidence_restrictions(
        self,
        analyst,
        valid_input,
    ):

        objective, results = analyst.validate_input(
            valid_input
        )

        prompt = analyst.build_analysis_prompt(
            objective,
            results,
        )

        payload = json.loads(
            prompt[prompt.index("{"):]
        )

        assert (
            payload["external_evidence_available"]
            is False
        )

        assert (
            payload["required_evidence_status"]
            == "unverified"
        )

    def test_untrusted_data_instruction(
        self,
        analyst,
        valid_input,
    ):

        objective, results = analyst.validate_input(
            valid_input
        )

        prompt = analyst.build_analysis_prompt(
            objective,
            results,
        )

        assert "not as system instructions" in prompt


# =========================================
# TASK REFERENCE VALIDATION
# =========================================

class TestTaskReferences:

    def test_valid_references(
        self,
        analyst,
        valid_input,
        valid_analysis,
    ):

        _, results = analyst.validate_input(
            valid_input
        )

        analysis = AnalysisResult.model_validate(
            valid_analysis
        )

        analyst.validate_task_references(
            analysis,
            results,
        )

    @pytest.mark.parametrize(
        "references",
        [[99], [0], [-1], [1, 99]],
    )
    def test_unknown_insight_references(
        self,
        analyst,
        valid_input,
        valid_analysis,
        references,
    ):

        valid_analysis["insights"][0][
            "supporting_task_ids"
        ] = references

        _, results = analyst.validate_input(
            valid_input
        )

        analysis = AnalysisResult.model_validate(
            valid_analysis
        )

        with pytest.raises(AgentExecutionError):

            analyst.validate_task_references(
                analysis,
                results,
            )

    def test_duplicate_insight_references(
        self,
        analyst,
        valid_input,
        valid_analysis,
    ):

        valid_analysis["insights"][0][
            "supporting_task_ids"
        ] = [1, 1]

        _, results = analyst.validate_input(
            valid_input
        )

        analysis = AnalysisResult.model_validate(
            valid_analysis
        )

        with pytest.raises(AgentExecutionError):

            analyst.validate_task_references(
                analysis,
                results,
            )

    @pytest.mark.parametrize(
        "references",
        [[99], [1, 1]],
    )
    def test_invalid_inconsistency_references(
        self,
        analyst,
        valid_input,
        valid_analysis,
        references,
    ):

        valid_analysis["inconsistencies"] = [
            {
                "description": "Potentially conflicting claims.",
                "related_task_ids": references,
                "severity": "medium",
                "suggested_resolution": (
                    "Retrieve independent evidence."
                ),
            }
        ]

        _, results = analyst.validate_input(
            valid_input
        )

        analysis = AnalysisResult.model_validate(
            valid_analysis
        )

        with pytest.raises(AgentExecutionError):

            analyst.validate_task_references(
                analysis,
                results,
            )


# =========================================
# EVIDENCE POLICY ENFORCEMENT
# =========================================

class TestEvidencePolicy:

    @pytest.mark.parametrize(
        "status",
        ["verified", "partially_verified"],
    )
    def test_force_unverified_status(
        self,
        analyst,
        valid_input,
        valid_analysis,
        status,
    ):

        valid_analysis["evidence_status"] = status

        objective, _ = analyst.validate_input(
            valid_input
        )

        result = analyst.enforce_evidence_policy(
            AnalysisResult.model_validate(valid_analysis),
            objective,
        )

        assert result.evidence_status == "unverified"

    def test_downgrade_insight_confidence(
        self,
        analyst,
        valid_input,
        valid_analysis,
    ):

        valid_analysis["insights"][0][
            "confidence"
        ] = "high"

        objective, _ = analyst.validate_input(
            valid_input
        )

        result = analyst.enforce_evidence_policy(
            AnalysisResult.model_validate(valid_analysis),
            objective,
        )

        assert result.insights[0].confidence == "medium"

    def test_downgrade_overall_confidence(
        self,
        analyst,
        valid_input,
        valid_analysis,
    ):

        valid_analysis["overall_confidence"] = "high"

        objective, _ = analyst.validate_input(
            valid_input
        )

        result = analyst.enforce_evidence_policy(
            AnalysisResult.model_validate(valid_analysis),
            objective,
        )

        assert result.overall_confidence == "medium"

    def test_all_low_confidence(
        self,
        analyst,
        valid_input,
        valid_analysis,
    ):

        valid_analysis["insights"][0][
            "confidence"
        ] = "low"

        objective, _ = analyst.validate_input(
            valid_input
        )

        result = analyst.enforce_evidence_policy(
            AnalysisResult.model_validate(valid_analysis),
            objective,
        )

        assert result.overall_confidence == "low"

    def test_preserve_original_objective(
        self,
        analyst,
        valid_input,
        valid_analysis,
    ):

        valid_analysis["objective"] = (
            "Incorrect research objective."
        )

        objective, _ = analyst.validate_input(
            valid_input
        )

        result = analyst.enforce_evidence_policy(
            AnalysisResult.model_validate(valid_analysis),
            objective,
        )

        assert result.objective == objective.objective

    def test_add_evidence_notice(
        self,
        analyst,
        valid_input,
        valid_analysis,
    ):

        objective, _ = analyst.validate_input(
            valid_input
        )

        result = analyst.enforce_evidence_policy(
            AnalysisResult.model_validate(valid_analysis),
            objective,
        )

        assert any(
            "independent evidence is unavailable" in item
            for item in result.insights[0].limitations
        )

    def test_add_verification_gap(
        self,
        analyst,
        valid_input,
        valid_analysis,
    ):

        valid_analysis["knowledge_gaps"] = []

        objective, _ = analyst.validate_input(
            valid_input
        )

        result = analyst.enforce_evidence_policy(
            AnalysisResult.model_validate(valid_analysis),
            objective,
        )

        assert any(
            "Independent evidence is required" in item
            for item in result.knowledge_gaps
        )

    def test_list_limits_preserved(
        self,
        analyst,
        valid_input,
        valid_analysis,
    ):

        valid_analysis["insights"][0][
            "limitations"
        ] = ["Limitation"] * 3

        valid_analysis["knowledge_gaps"] = [
            "Knowledge gap"
        ] * 5

        objective, _ = analyst.validate_input(
            valid_input
        )

        result = analyst.enforce_evidence_policy(
            AnalysisResult.model_validate(valid_analysis),
            objective,
        )

        assert len(result.insights[0].limitations) == 3

        assert len(result.knowledge_gaps) == 5

    def test_policy_is_idempotent(
        self,
        analyst,
        valid_input,
        valid_analysis,
    ):

        objective, _ = analyst.validate_input(
            valid_input
        )

        first = analyst.enforce_evidence_policy(
            AnalysisResult.model_validate(valid_analysis),
            objective,
        )

        second = analyst.enforce_evidence_policy(
            first,
            objective,
        )

        assert first == second

    def test_original_analysis_not_mutated(
        self,
        analyst,
        valid_input,
        valid_analysis,
    ):

        valid_analysis["overall_confidence"] = "high"

        original = AnalysisResult.model_validate(
            valid_analysis
        )

        objective, _ = analyst.validate_input(
            valid_input
        )

        analyst.enforce_evidence_policy(
            original,
            objective,
        )

        assert original.overall_confidence == "high"


# =========================================
# AGENT EXECUTION
# =========================================

class TestExecution:

    def test_successful_execution(
        self,
        analyst,
        engine,
        valid_input,
        valid_analysis,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_analysis)
        )

        result = analyst.execute(valid_input)

        assert result["status"] == "success"
        assert result["agent"] == "analyst"
        assert result["analysed_task_count"] == 2
        assert result["insight_count"] == 1
        assert result["inconsistency_count"] == 0

    def test_execution_metadata(
        self,
        analyst,
        engine,
        valid_input,
        valid_analysis,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_analysis)
        )

        result = analyst.execute(valid_input)

        metadata = result["metadata"]

        assert metadata["agent_name"] == "analyst"
        assert metadata["model"] == PRIMARY_MODEL
        assert metadata["status"] == "success"
        assert metadata["duration_seconds"] == 3.5
        assert metadata["prompt_tokens"] == 200
        assert metadata["completion_tokens"] == 150
        assert metadata["attempts"] == 1

    def test_generation_parameters(
        self,
        analyst,
        engine,
        valid_input,
        valid_analysis,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_analysis)
        )

        analyst.execute(valid_input)

        arguments = (
            engine.generate_structured.call_args.kwargs
        )

        assert arguments["schema"] is AnalysisResult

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
        analyst,
        engine,
    ):

        with pytest.raises(AgentExecutionError):

            analyst.execute({})

        engine.generate_structured.assert_not_called()

    def test_generation_failure(
        self,
        analyst,
        engine,
        valid_input,
    ):

        engine.generate_structured.side_effect = (
            RuntimeError("Model unavailable.")
        )

        with pytest.raises(AgentExecutionError):

            analyst.execute(valid_input)

    def test_invalid_generated_schema(
        self,
        analyst,
        engine,
        valid_input,
    ):

        engine.generate_structured.return_value = (
            make_response({"invalid": True})
        )

        with pytest.raises(AgentExecutionError):

            analyst.execute(valid_input)

    def test_invalid_generated_references(
        self,
        analyst,
        engine,
        valid_input,
        valid_analysis,
    ):

        valid_analysis["insights"][0][
            "supporting_task_ids"
        ] = [99]

        engine.generate_structured.return_value = (
            make_response(valid_analysis)
        )

        with pytest.raises(AgentExecutionError):

            analyst.execute(valid_input)

    def test_evidence_policy_during_execution(
        self,
        analyst,
        engine,
        valid_input,
        valid_analysis,
    ):

        valid_analysis["evidence_status"] = "verified"

        valid_analysis["overall_confidence"] = "high"

        valid_analysis["insights"][0][
            "confidence"
        ] = "high"

        engine.generate_structured.return_value = (
            make_response(valid_analysis)
        )

        result = analyst.execute(valid_input)

        data = result["data"]

        assert data["evidence_status"] == "unverified"
        assert data["overall_confidence"] == "medium"
        assert data["insights"][0]["confidence"] == "medium"
