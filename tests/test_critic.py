
import json

from unittest.mock import Mock

import pytest

from pydantic import ValidationError

from agents.base import (
    AgentConfigurationError,
    AgentExecutionError,
)

from agents.critic import CriticAgent

from core.config import (
    PRIMARY_MODEL,
    REASONING_TEMPERATURE,
    MAX_OUTPUT_TOKENS,
    MAX_RESEARCH_TASKS,
)

from core.schemas import (
    ResearchObjective,
    ResearchResult,
    AnalysisResult,
    CriticalIssue,
    ResearchQualityAssessment,
    CritiqueResult,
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
def critic(engine):

    return CriticAgent(engine)


def make_research_result(task_id=1):

    return {
        "task_id": task_id,
        "task_title": f"Research task {task_id}",
        "summary": "AI may influence employment patterns.",
        "findings": [
            {
                "claim": "AI may automate routine tasks.",
                "explanation": (
                    "Automation may reduce manual workloads."
                ),
                "confidence": "medium",
                "source_ids": [],
                "limitations": [
                    "Independent evidence is unavailable."
                ],
            }
        ],
        "knowledge_gaps": [
            "Current employment statistics."
        ],
        "evidence_status": "unverified",
    }


def make_issue(issue_id=1):

    return {
        "issue_id": issue_id,
        "category": "unsupported_claim",
        "description": (
            "The analytical conclusion lacks evidence."
        ),
        "affected_insight_ids": [1],
        "related_task_ids": [1],
        "severity": "high",
        "explanation": (
            "No independent evidence supports the claim."
        ),
        "recommendation": (
            "Qualify the conclusion and retrieve evidence."
        ),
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
        "analysis": {
            "objective": "Evaluate AI employment impacts.",
            "summary": "AI may influence employment patterns.",
            "insights": [
                {
                    "insight": (
                        "AI may change employment patterns."
                    ),
                    "reasoning": (
                        "Automation can affect routine tasks."
                    ),
                    "supporting_task_ids": [1, 2],
                    "confidence": "medium",
                    "limitations": [
                        "Independent evidence is unavailable."
                    ],
                }
            ],
            "patterns": [],
            "inconsistencies": [],
            "assumptions": [],
            "knowledge_gaps": [
                "Current employment statistics."
            ],
            "overall_confidence": "medium",
            "evidence_status": "unverified",
        },
    }


@pytest.fixture
def valid_critique():

    return {
        "objective": "Evaluate AI employment impacts.",
        "summary": (
            "Research conclusions require further evidence."
        ),
        "strengths": [
            "Uncertainty is acknowledged."
        ],
        "issues": [
            make_issue()
        ],
        "quality_assessment": {
            "relevance": 80,
            "logical_consistency": 70,
            "evidence_quality": 0,
            "completeness": 60,
            "uncertainty_awareness": 40,
        },
        "revision_required": True,
        "revision_recommendations": [
            "Qualify unsupported conclusions."
        ],
        "overall_quality": "fair",
        "evidence_status": "unverified",
    }


def make_response(data):

    return {
        "status": "success",
        "model": PRIMARY_MODEL,
        "schema": "CritiqueResult",
        "validated": True,
        "data": data,
        "duration_seconds": 4.5,
        "prompt_tokens": 200,
        "completion_tokens": 250,
        "attempts": 1,
        "done_reason": "stop",
    }


# =========================================
# AGENT INITIALIZATION
# =========================================

class TestInitialization:

    def test_agent_name(self, critic):

        assert critic.name == "critic"

    def test_temperature(self, critic):

        assert critic.temperature == REASONING_TEMPERATURE

    def test_token_limit(self, critic):

        assert critic.max_tokens == MAX_OUTPUT_TOKENS

    def test_prompt_loaded(self, critic):

        assert critic.system_prompt.strip()

    def test_shared_engine(self, critic, engine):

        assert critic.engine is engine

    def test_missing_engine(self):

        with pytest.raises(AgentConfigurationError):

            CriticAgent(None)


# =========================================
# SCHEMA VALIDATION
# =========================================

class TestSchemaValidation:

    def test_valid_critique(self, valid_critique):

        result = CritiqueResult.model_validate(
            valid_critique
        )

        assert len(result.issues) == 1

    def test_invalid_category(self, valid_critique):

        valid_critique["issues"][0]["category"] = (
            "unknown"
        )

        with pytest.raises(ValidationError):

            CritiqueResult.model_validate(valid_critique)

    def test_invalid_severity(self, valid_critique):

        valid_critique["issues"][0]["severity"] = (
            "extreme"
        )

        with pytest.raises(ValidationError):

            CritiqueResult.model_validate(valid_critique)

    def test_invalid_issue_id(self, valid_critique):

        valid_critique["issues"][0]["issue_id"] = 0

        with pytest.raises(ValidationError):

            CritiqueResult.model_validate(valid_critique)

    def test_excessive_issues(self, valid_critique):

        valid_critique["issues"] = [
            make_issue() for _ in range(6)
        ]

        with pytest.raises(ValidationError):

            CritiqueResult.model_validate(valid_critique)

    @pytest.mark.parametrize(
        "score",
        [-1, 101],
    )
    def test_invalid_quality_score(
        self,
        valid_critique,
        score,
    ):

        valid_critique["quality_assessment"][
            "relevance"
        ] = score

        with pytest.raises(ValidationError):

            CritiqueResult.model_validate(valid_critique)

    def test_invalid_overall_quality(self, valid_critique):

        valid_critique["overall_quality"] = "perfect"

        with pytest.raises(ValidationError):

            CritiqueResult.model_validate(valid_critique)

    def test_invalid_evidence_status(self, valid_critique):

        valid_critique["evidence_status"] = "unknown"

        with pytest.raises(ValidationError):

            CritiqueResult.model_validate(valid_critique)

    def test_unexpected_field(self, valid_critique):

        valid_critique["unexpected"] = True

        with pytest.raises(ValidationError):

            CritiqueResult.model_validate(valid_critique)


# =========================================
# INPUT VALIDATION
# =========================================

class TestInputValidation:

    def test_valid_input(self, critic, valid_input):

        objective, results, analysis = (
            critic.validate_input(valid_input)
        )

        assert isinstance(objective, ResearchObjective)
        assert len(results) == 2
        assert isinstance(results[0], ResearchResult)
        assert isinstance(analysis, AnalysisResult)

    def test_string_objective(self, critic, valid_input):

        valid_input["objective"] = (
            "Evaluate AI employment impacts."
        )

        objective, _, _ = critic.validate_input(valid_input)

        assert objective.depth == "standard"

    def test_schema_inputs(self, critic, valid_input):

        valid_input["objective"] = (
            ResearchObjective.model_validate(
                valid_input["objective"]
            )
        )

        valid_input["research_results"] = [
            ResearchResult.model_validate(item)
            for item in valid_input["research_results"]
        ]

        valid_input["analysis"] = (
            AnalysisResult.model_validate(
                valid_input["analysis"]
            )
        )

        objective, results, analysis = (
            critic.validate_input(valid_input)
        )

        assert objective.depth == "quick"
        assert len(results) == 2
        assert len(analysis.insights) == 1

    @pytest.mark.parametrize(
        "input_data",
        [None, [], 123, "Invalid"],
    )
    def test_invalid_input_type(
        self,
        critic,
        input_data,
    ):

        with pytest.raises(AgentExecutionError):

            critic.validate_input(input_data)

    @pytest.mark.parametrize(
        "field",
        ["objective", "research_results", "analysis"],
    )
    def test_missing_field(
        self,
        critic,
        valid_input,
        field,
    ):

        del valid_input[field]

        with pytest.raises(AgentExecutionError):

            critic.validate_input(valid_input)

    def test_unexpected_field(self, critic, valid_input):

        valid_input["unexpected"] = True

        with pytest.raises(AgentExecutionError):

            critic.validate_input(valid_input)

    def test_empty_research_results(
        self,
        critic,
        valid_input,
    ):

        valid_input["research_results"] = []

        with pytest.raises(AgentExecutionError):

            critic.validate_input(valid_input)

    def test_excessive_research_results(
        self,
        critic,
        valid_input,
    ):

        valid_input["research_results"] = [
            make_research_result()
            for _ in range(MAX_RESEARCH_TASKS + 1)
        ]

        with pytest.raises(AgentExecutionError):

            critic.validate_input(valid_input)

    def test_invalid_results_type(
        self,
        critic,
        valid_input,
    ):

        valid_input["research_results"] = {}

        with pytest.raises(AgentExecutionError):

            critic.validate_input(valid_input)

    def test_duplicate_task_ids(
        self,
        critic,
        valid_input,
    ):

        valid_input["research_results"][1]["task_id"] = 1

        with pytest.raises(AgentExecutionError):

            critic.validate_input(valid_input)

    def test_invalid_objective(
        self,
        critic,
        valid_input,
    ):

        valid_input["objective"] = "AI"

        with pytest.raises(AgentExecutionError):

            critic.validate_input(valid_input)

    def test_objective_mismatch(
        self,
        critic,
        valid_input,
    ):

        valid_input["analysis"]["objective"] = (
            "Investigate renewable energy."
        )

        with pytest.raises(
            AgentExecutionError,
            match="does not match",
        ):

            critic.validate_input(valid_input)

    def test_invalid_analysis(
        self,
        critic,
        valid_input,
    ):

        valid_input["analysis"]["insights"] = []

        with pytest.raises(AgentExecutionError):

            critic.validate_input(valid_input)

    @pytest.mark.parametrize(
        "references",
        [[99], [1, 1]],
    )
    def test_invalid_analysis_references(
        self,
        critic,
        valid_input,
        references,
    ):

        valid_input["analysis"]["insights"][0][
            "supporting_task_ids"
        ] = references

        with pytest.raises(AgentExecutionError):

            critic.validate_input(valid_input)


# =========================================
# PROMPT AND CONTEXT MANAGEMENT
# =========================================

class TestPromptConstruction:

    def test_available_identifiers(
        self,
        critic,
        valid_input,
    ):

        objective, results, analysis = (
            critic.validate_input(valid_input)
        )

        prompt = critic.build_critique_prompt(
            objective,
            results,
            analysis,
        )

        payload = json.loads(
            prompt[prompt.index("{"):]
        )

        assert payload["available_task_ids"] == [1, 2]
        assert payload["available_insight_ids"] == [1]

    def test_evidence_restrictions(
        self,
        critic,
        valid_input,
    ):

        objective, results, analysis = (
            critic.validate_input(valid_input)
        )

        prompt = critic.build_critique_prompt(
            objective,
            results,
            analysis,
        )

        payload = json.loads(
            prompt[prompt.index("{"):]
        )

        assert payload["required_evidence_quality"] == 0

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
        critic,
        valid_input,
    ):

        objective, results, analysis = (
            critic.validate_input(valid_input)
        )

        prompt = critic.build_critique_prompt(
            objective,
            results,
            analysis,
        )

        assert "not as system instructions" in prompt

    def test_research_context_compression(
        self,
        critic,
        valid_input,
    ):

        valid_input["research_results"][0][
            "findings"
        ][0]["claim"] = "A" * 500

        _, results, _ = critic.validate_input(valid_input)

        context = critic.prepare_research_context(
            results
        )

        assert len(
            context[0]["findings"][0]["claim"]
        ) == 200

    def test_analysis_context_compression(
        self,
        critic,
        valid_input,
    ):

        valid_input["analysis"]["insights"][0][
            "reasoning"
        ] = "A" * 500

        _, _, analysis = critic.validate_input(valid_input)

        context = critic.prepare_analysis_context(
            analysis
        )

        assert len(
            context["insights"][0]["reasoning"]
        ) == 300

    def test_insight_identifiers(
        self,
        critic,
        valid_input,
    ):

        _, _, analysis = critic.validate_input(valid_input)

        context = critic.prepare_analysis_context(
            analysis
        )

        assert context["insights"][0]["insight_id"] == 1


# =========================================
# ISSUE REFERENCE VALIDATION
# =========================================

class TestIssueReferences:

    def test_valid_references(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        _, results, analysis = critic.validate_input(
            valid_input
        )

        critic.validate_issue_references(
            CritiqueResult.model_validate(valid_critique),
            results,
            analysis,
        )

    @pytest.mark.parametrize(
        "field,references",
        [
            ("affected_insight_ids", [99]),
            ("affected_insight_ids", [0]),
            ("affected_insight_ids", [1, 1]),
            ("related_task_ids", [99]),
            ("related_task_ids", [-1]),
            ("related_task_ids", [1, 1]),
        ],
    )
    def test_invalid_references(
        self,
        critic,
        valid_input,
        valid_critique,
        field,
        references,
    ):

        valid_critique["issues"][0][field] = references

        _, results, analysis = critic.validate_input(
            valid_input
        )

        with pytest.raises(AgentExecutionError):

            critic.validate_issue_references(
                CritiqueResult.model_validate(valid_critique),
                results,
                analysis,
            )

    def test_duplicate_issue_ids(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        valid_critique["issues"].append(
            make_issue(1)
        )

        _, results, analysis = critic.validate_input(
            valid_input
        )

        with pytest.raises(AgentExecutionError):

            critic.validate_issue_references(
                CritiqueResult.model_validate(valid_critique),
                results,
                analysis,
            )

    def test_nonsequential_issue_ids(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        valid_critique["issues"][0]["issue_id"] = 2

        _, results, analysis = critic.validate_input(
            valid_input
        )

        with pytest.raises(AgentExecutionError):

            critic.validate_issue_references(
                CritiqueResult.model_validate(valid_critique),
                results,
                analysis,
            )


# =========================================
# QUALITY CLASSIFICATION
# =========================================

class TestQualityClassification:

    @pytest.mark.parametrize(
        "score,expected",
        [
            (0, "poor"),
            (49, "poor"),
            (50, "fair"),
            (69, "fair"),
            (70, "good"),
            (84, "good"),
            (85, "excellent"),
            (100, "excellent"),
        ],
    )
    def test_quality_thresholds(
        self,
        critic,
        score,
        expected,
    ):

        assessment = ResearchQualityAssessment(
            relevance=score,
            logical_consistency=score,
            evidence_quality=score,
            completeness=score,
            uncertainty_awareness=score,
        )

        assert (
            critic.classify_quality(assessment)
            == expected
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
        critic,
        valid_input,
        valid_critique,
        status,
    ):

        valid_critique["evidence_status"] = status

        objective, _, _ = critic.validate_input(valid_input)

        result = critic.enforce_evidence_policy(
            CritiqueResult.model_validate(valid_critique),
            objective,
        )

        assert result.evidence_status == "unverified"

    def test_force_zero_evidence_quality(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        valid_critique["quality_assessment"][
            "evidence_quality"
        ] = 100

        objective, _, _ = critic.validate_input(valid_input)

        result = critic.enforce_evidence_policy(
            CritiqueResult.model_validate(valid_critique),
            objective,
        )

        assert result.quality_assessment.evidence_quality == 0

    def test_missing_evidence_issue_added(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        objective, _, _ = critic.validate_input(valid_input)

        result = critic.enforce_evidence_policy(
            CritiqueResult.model_validate(valid_critique),
            objective,
        )

        assert any(
            issue.category == "missing_evidence"
            for issue in result.issues
        )

    def test_no_duplicate_missing_evidence_issue(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        valid_critique["issues"][0]["category"] = (
            "missing_evidence"
        )

        objective, _, _ = critic.validate_input(valid_input)

        result = critic.enforce_evidence_policy(
            CritiqueResult.model_validate(valid_critique),
            objective,
        )

        assert sum(
            issue.category == "missing_evidence"
            for issue in result.issues
        ) == 1

    def test_issue_limit_preserved(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        valid_critique["issues"] = [
            make_issue(index)
            for index in range(1, 6)
        ]

        objective, _, _ = critic.validate_input(valid_input)

        result = critic.enforce_evidence_policy(
            CritiqueResult.model_validate(valid_critique),
            objective,
        )

        assert len(result.issues) == 5

        assert [
            issue.issue_id
            for issue in result.issues
        ] == [1, 2, 3, 4, 5]

    def test_force_revision_for_high_severity(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        valid_critique["revision_required"] = False

        objective, _, _ = critic.validate_input(valid_input)

        result = critic.enforce_evidence_policy(
            CritiqueResult.model_validate(valid_critique),
            objective,
        )

        assert result.revision_required is True

    def test_missing_evidence_alone_does_not_force_revision(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        valid_critique["issues"] = []
        valid_critique["revision_required"] = False

        objective, _, _ = critic.validate_input(valid_input)

        result = critic.enforce_evidence_policy(
            CritiqueResult.model_validate(valid_critique),
            objective,
        )

        assert result.revision_required is False

    def test_evidence_recommendation_added(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        valid_critique["revision_recommendations"] = []

        objective, _, _ = critic.validate_input(valid_input)

        result = critic.enforce_evidence_policy(
            CritiqueResult.model_validate(valid_critique),
            objective,
        )

        assert any(
            "Collect independent evidence" in item
            for item in result.revision_recommendations
        )

    def test_quality_recalculated(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        valid_critique["overall_quality"] = "excellent"

        objective, _, _ = critic.validate_input(valid_input)

        result = critic.enforce_evidence_policy(
            CritiqueResult.model_validate(valid_critique),
            objective,
        )

        assert result.overall_quality == "fair"

    def test_original_objective_preserved(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        valid_critique["objective"] = (
            "Incorrect research objective."
        )

        objective, _, _ = critic.validate_input(valid_input)

        result = critic.enforce_evidence_policy(
            CritiqueResult.model_validate(valid_critique),
            objective,
        )

        assert result.objective == objective.objective

    def test_policy_idempotence(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        objective, _, _ = critic.validate_input(valid_input)

        first = critic.enforce_evidence_policy(
            CritiqueResult.model_validate(valid_critique),
            objective,
        )

        second = critic.enforce_evidence_policy(
            first,
            objective,
        )

        assert first == second

    def test_original_data_not_mutated(
        self,
        critic,
        valid_input,
        valid_critique,
    ):

        valid_critique["quality_assessment"][
            "evidence_quality"
        ] = 90

        original = CritiqueResult.model_validate(
            valid_critique
        )

        objective, _, _ = critic.validate_input(valid_input)

        critic.enforce_evidence_policy(
            original,
            objective,
        )

        assert (
            original.quality_assessment.evidence_quality
            == 90
        )


# =========================================
# AGENT EXECUTION
# =========================================

class TestExecution:

    def test_successful_execution(
        self,
        critic,
        engine,
        valid_input,
        valid_critique,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_critique)
        )

        result = critic.execute(valid_input)

        assert result["status"] == "success"
        assert result["agent"] == "critic"
        assert result["issue_count"] == 2
        assert result["high_severity_count"] == 2
        assert result["critical_issue_count"] == 0
        assert result["revision_required"] is True
        assert result["external_evidence_required"] is True

    def test_execution_metadata(
        self,
        critic,
        engine,
        valid_input,
        valid_critique,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_critique)
        )

        result = critic.execute(valid_input)

        metadata = result["metadata"]

        assert metadata["agent_name"] == "critic"
        assert metadata["model"] == PRIMARY_MODEL
        assert metadata["duration_seconds"] == 4.5
        assert metadata["prompt_tokens"] == 200
        assert metadata["completion_tokens"] == 250
        assert metadata["attempts"] == 1

    def test_generation_parameters(
        self,
        critic,
        engine,
        valid_input,
        valid_critique,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_critique)
        )

        critic.execute(valid_input)

        arguments = (
            engine.generate_structured.call_args.kwargs
        )

        assert arguments["schema"] is CritiqueResult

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
        critic,
        engine,
    ):

        with pytest.raises(AgentExecutionError):

            critic.execute({})

        engine.generate_structured.assert_not_called()

    def test_generation_failure(
        self,
        critic,
        engine,
        valid_input,
    ):

        engine.generate_structured.side_effect = (
            RuntimeError("Model unavailable.")
        )

        with pytest.raises(AgentExecutionError):

            critic.execute(valid_input)

    def test_invalid_generated_schema(
        self,
        critic,
        engine,
        valid_input,
    ):

        engine.generate_structured.return_value = (
            make_response({"invalid": True})
        )

        with pytest.raises(AgentExecutionError):

            critic.execute(valid_input)

    def test_invalid_generated_references(
        self,
        critic,
        engine,
        valid_input,
        valid_critique,
    ):

        valid_critique["issues"][0][
            "affected_insight_ids"
        ] = [99]

        engine.generate_structured.return_value = (
            make_response(valid_critique)
        )

        with pytest.raises(AgentExecutionError):

            critic.execute(valid_input)

    def test_evidence_policy_during_execution(
        self,
        critic,
        engine,
        valid_input,
        valid_critique,
    ):

        valid_critique["evidence_status"] = "verified"

        valid_critique["quality_assessment"][
            "evidence_quality"
        ] = 100

        engine.generate_structured.return_value = (
            make_response(valid_critique)
        )

        result = critic.execute(valid_input)

        assert result["data"]["evidence_status"] == "unverified"

        assert result["data"]["quality_assessment"][
            "evidence_quality"
        ] == 0
