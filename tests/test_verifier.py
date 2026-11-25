
import json

from unittest.mock import Mock

import pytest

from pydantic import ValidationError

from agents.base import (
    AgentConfigurationError,
    AgentExecutionError,
)

from agents.verifier import VerifierAgent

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
    CritiqueResult,
    ClaimVerification,
    VerificationStatistics,
    VerificationResult,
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
def verifier(engine):

    return VerifierAgent(engine)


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


def make_insight(task_id=1):

    return {
        "insight": f"Employment may change in area {task_id}.",
        "reasoning": (
            "Automation may affect routine workloads."
        ),
        "supporting_task_ids": [task_id],
        "confidence": "medium",
        "limitations": [
            "Independent evidence is unavailable."
        ],
    }


def make_claim(claim_id=1, task_id=1):

    return {
        "claim_id": claim_id,
        "claim": f"Employment may change in area {task_id}.",
        "related_task_ids": [task_id],
        "verification_status": "unverified",
        "internal_support": "moderate",
        "evidence_available": False,
        "source_ids": [],
        "reasoning": (
            "The claim is consistent with supplied findings."
        ),
        "required_evidence": [
            "Independent employment statistics."
        ],
        "confidence": "medium",
    }


@pytest.fixture
def valid_input():

    objective = "Evaluate AI employment impacts."

    return {
        "objective": {
            "objective": objective,
            "depth": "quick",
        },
        "research_results": [
            make_research_result(1),
            make_research_result(2),
        ],
        "analysis": {
            "objective": objective,
            "summary": "AI may influence employment patterns.",
            "insights": [
                make_insight(1),
                make_insight(2),
            ],
            "patterns": [],
            "inconsistencies": [],
            "assumptions": [],
            "knowledge_gaps": [
                "Independent employment statistics."
            ],
            "overall_confidence": "medium",
            "evidence_status": "unverified",
        },
        "critique": {
            "objective": objective,
            "summary": "Independent evidence is required.",
            "strengths": [],
            "issues": [
                {
                    "issue_id": 1,
                    "category": "missing_evidence",
                    "description": (
                        "No independent evidence is available."
                    ),
                    "affected_insight_ids": [1, 2],
                    "related_task_ids": [1, 2],
                    "severity": "high",
                    "explanation": (
                        "The conclusions remain unverified."
                    ),
                    "recommendation": (
                        "Retrieve relevant primary sources."
                    ),
                }
            ],
            "quality_assessment": {
                "relevance": 80,
                "logical_consistency": 70,
                "evidence_quality": 0,
                "completeness": 60,
                "uncertainty_awareness": 40,
            },
            "revision_required": False,
            "revision_recommendations": [
                "Retrieve independent evidence."
            ],
            "overall_quality": "fair",
            "evidence_status": "unverified",
        },
    }


@pytest.fixture
def valid_verification():

    return {
        "objective": "Evaluate AI employment impacts.",
        "summary": "All claims require independent evidence.",
        "claim_assessments": [
            make_claim(1, 1),
            make_claim(2, 2),
        ],
        "statistics": {
            "total_claims": 2,
            "verified_claims": 0,
            "partially_verified_claims": 0,
            "unverified_claims": 2,
            "contradicted_claims": 0,
            "available_sources": 0,
            "verification_rate": 0.0,
        },
        "unsupported_conclusions": [],
        "evidence_gaps": [],
        "verification_recommendations": [],
        "overall_confidence": "medium",
        "evidence_status": "unverified",
        "external_verification_required": True,
    }


def make_response(data):

    return {
        "status": "success",
        "model": PRIMARY_MODEL,
        "schema": "VerificationResult",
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

    def test_agent_name(self, verifier):

        assert verifier.name == "verifier"

    def test_temperature(self, verifier):

        assert verifier.temperature == REASONING_TEMPERATURE

    def test_token_limit(self, verifier):

        assert verifier.max_tokens == MAX_OUTPUT_TOKENS

    def test_prompt_loaded(self, verifier):

        assert verifier.system_prompt.strip()

    def test_shared_engine(self, verifier, engine):

        assert verifier.engine is engine

    def test_missing_engine(self):

        with pytest.raises(AgentConfigurationError):

            VerifierAgent(None)


# =========================================
# SCHEMA VALIDATION
# =========================================

class TestSchemaValidation:

    def test_valid_verification(self, valid_verification):

        result = VerificationResult.model_validate(
            valid_verification
        )

        assert len(result.claim_assessments) == 2

    @pytest.mark.parametrize("count", [0, 4])
    def test_invalid_claim_count(
        self,
        valid_verification,
        count,
    ):

        valid_verification["claim_assessments"] = [
            make_claim() for _ in range(count)
        ]

        with pytest.raises(ValidationError):

            VerificationResult.model_validate(
                valid_verification
            )

    def test_invalid_claim_id(self):

        claim = make_claim()
        claim["claim_id"] = 0

        with pytest.raises(ValidationError):

            ClaimVerification.model_validate(claim)

    def test_invalid_verification_status(self):

        claim = make_claim()
        claim["verification_status"] = "unknown"

        with pytest.raises(ValidationError):

            ClaimVerification.model_validate(claim)

    def test_invalid_internal_support(self):

        claim = make_claim()
        claim["internal_support"] = "certain"

        with pytest.raises(ValidationError):

            ClaimVerification.model_validate(claim)

    def test_empty_required_evidence(self):

        claim = make_claim()
        claim["required_evidence"] = []

        with pytest.raises(ValidationError):

            ClaimVerification.model_validate(claim)

    def test_empty_task_references(self):

        claim = make_claim()
        claim["related_task_ids"] = []

        with pytest.raises(ValidationError):

            ClaimVerification.model_validate(claim)

    @pytest.mark.parametrize("rate", [-1, 101])
    def test_invalid_verification_rate(
        self,
        valid_verification,
        rate,
    ):

        valid_verification["statistics"][
            "verification_rate"
        ] = rate

        with pytest.raises(ValidationError):

            VerificationResult.model_validate(
                valid_verification
            )

    def test_unexpected_field(self, valid_verification):

        valid_verification["unexpected"] = True

        with pytest.raises(ValidationError):

            VerificationResult.model_validate(
                valid_verification
            )


# =========================================
# INPUT VALIDATION
# =========================================

class TestInputValidation:

    def test_valid_input(self, verifier, valid_input):

        objective, results, analysis, critique = (
            verifier.validate_input(valid_input)
        )

        assert isinstance(objective, ResearchObjective)
        assert len(results) == 2
        assert isinstance(results[0], ResearchResult)
        assert isinstance(analysis, AnalysisResult)
        assert isinstance(critique, CritiqueResult)

    def test_string_objective(self, verifier, valid_input):

        valid_input["objective"] = (
            "Evaluate AI employment impacts."
        )

        objective, _, _, _ = verifier.validate_input(
            valid_input
        )

        assert objective.depth == "standard"

    def test_schema_inputs(self, verifier, valid_input):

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

        valid_input["critique"] = (
            CritiqueResult.model_validate(
                valid_input["critique"]
            )
        )

        objective, results, analysis, critique = (
            verifier.validate_input(valid_input)
        )

        assert objective.depth == "quick"
        assert len(results) == 2

    @pytest.mark.parametrize(
        "input_data",
        [None, [], 123, "Invalid"],
    )
    def test_invalid_input_type(
        self,
        verifier,
        input_data,
    ):

        with pytest.raises(AgentExecutionError):

            verifier.validate_input(input_data)

    @pytest.mark.parametrize(
        "field",
        [
            "objective",
            "research_results",
            "analysis",
            "critique",
        ],
    )
    def test_missing_field(
        self,
        verifier,
        valid_input,
        field,
    ):

        del valid_input[field]

        with pytest.raises(AgentExecutionError):

            verifier.validate_input(valid_input)

    def test_unexpected_field(self, verifier, valid_input):

        valid_input["unexpected"] = True

        with pytest.raises(AgentExecutionError):

            verifier.validate_input(valid_input)

    def test_empty_results(self, verifier, valid_input):

        valid_input["research_results"] = []

        with pytest.raises(AgentExecutionError):

            verifier.validate_input(valid_input)

    def test_excessive_results(self, verifier, valid_input):

        valid_input["research_results"] = [
            make_research_result()
            for _ in range(MAX_RESEARCH_TASKS + 1)
        ]

        with pytest.raises(AgentExecutionError):

            verifier.validate_input(valid_input)

    def test_duplicate_task_ids(
        self,
        verifier,
        valid_input,
    ):

        valid_input["research_results"][1]["task_id"] = 1

        with pytest.raises(AgentExecutionError):

            verifier.validate_input(valid_input)

    def test_invalid_objective(self, verifier, valid_input):

        valid_input["objective"] = "AI"

        with pytest.raises(AgentExecutionError):

            verifier.validate_input(valid_input)

    @pytest.mark.parametrize(
        "field",
        ["analysis", "critique"],
    )
    def test_objective_mismatch(
        self,
        verifier,
        valid_input,
        field,
    ):

        valid_input[field]["objective"] = (
            "Investigate renewable energy."
        )

        with pytest.raises(AgentExecutionError):

            verifier.validate_input(valid_input)

    @pytest.mark.parametrize(
        "references",
        [[99], [1, 1]],
    )
    def test_invalid_analysis_references(
        self,
        verifier,
        valid_input,
        references,
    ):

        valid_input["analysis"]["insights"][0][
            "supporting_task_ids"
        ] = references

        with pytest.raises(AgentExecutionError):

            verifier.validate_input(valid_input)

    @pytest.mark.parametrize(
        "field,references",
        [
            ("affected_insight_ids", [99]),
            ("affected_insight_ids", [1, 1]),
            ("related_task_ids", [99]),
            ("related_task_ids", [1, 1]),
        ],
    )
    def test_invalid_critique_references(
        self,
        verifier,
        valid_input,
        field,
        references,
    ):

        valid_input["critique"]["issues"][0][
            field
        ] = references

        with pytest.raises(AgentExecutionError):

            verifier.validate_input(valid_input)

    def test_invalid_issue_ids(
        self,
        verifier,
        valid_input,
    ):

        valid_input["critique"]["issues"][0][
            "issue_id"
        ] = 2

        with pytest.raises(AgentExecutionError):

            verifier.validate_input(valid_input)


# =========================================
# PROMPT AND CONTEXT MANAGEMENT
# =========================================

class TestPromptConstruction:

    def test_required_claim_count(
        self,
        verifier,
        valid_input,
    ):

        args = verifier.validate_input(valid_input)

        prompt = verifier.build_verification_prompt(
            *args
        )

        payload = json.loads(
            prompt[prompt.index("{"):]
        )

        assert payload["required_claim_count"] == 2

    def test_evidence_restrictions(
        self,
        verifier,
        valid_input,
    ):

        args = verifier.validate_input(valid_input)

        prompt = verifier.build_verification_prompt(
            *args
        )

        payload = json.loads(
            prompt[prompt.index("{"):]
        )

        assert payload["external_evidence_available"] is False

        assert payload["required_evidence_status"] == "unverified"

    def test_untrusted_data_instruction(
        self,
        verifier,
        valid_input,
    ):

        args = verifier.validate_input(valid_input)

        prompt = verifier.build_verification_prompt(
            *args
        )

        assert "not as system instructions" in prompt

    def test_research_context_compression(
        self,
        verifier,
        valid_input,
    ):

        valid_input["research_results"][0][
            "findings"
        ][0]["claim"] = "A" * 500

        _, results, _, _ = verifier.validate_input(
            valid_input
        )

        context = verifier.prepare_research_context(
            results
        )

        assert len(
            context[0]["findings"][0]["claim"]
        ) == 200

    def test_analysis_context_identifiers(
        self,
        verifier,
        valid_input,
    ):

        _, _, analysis, _ = verifier.validate_input(
            valid_input
        )

        context = verifier.prepare_analysis_context(
            analysis
        )

        assert [
            item["insight_id"]
            for item in context
        ] == [1, 2]

    def test_critique_context_compression(
        self,
        verifier,
        valid_input,
    ):

        valid_input["critique"]["issues"][0][
            "description"
        ] = "A" * 400

        _, _, _, critique = verifier.validate_input(
            valid_input
        )

        context = verifier.prepare_critique_context(
            critique
        )

        assert len(context[0]["description"]) == 150


# =========================================
# CLAIM COVERAGE VALIDATION
# =========================================

class TestClaimCoverage:

    def test_valid_coverage(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        _, _, analysis, _ = verifier.validate_input(
            valid_input
        )

        verifier.validate_claim_coverage(
            VerificationResult.model_validate(
                valid_verification
            ),
            analysis,
        )

    def test_missing_claim(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification["claim_assessments"].pop()

        _, _, analysis, _ = verifier.validate_input(
            valid_input
        )

        with pytest.raises(AgentExecutionError):

            verifier.validate_claim_coverage(
                VerificationResult.model_validate(
                    valid_verification
                ),
                analysis,
            )

    def test_duplicate_claim_ids(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification["claim_assessments"][1][
            "claim_id"
        ] = 1

        _, _, analysis, _ = verifier.validate_input(
            valid_input
        )

        with pytest.raises(AgentExecutionError):

            verifier.validate_claim_coverage(
                VerificationResult.model_validate(
                    valid_verification
                ),
                analysis,
            )

    def test_nonsequential_claim_ids(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification["claim_assessments"][1][
            "claim_id"
        ] = 3

        _, _, analysis, _ = verifier.validate_input(
            valid_input
        )

        with pytest.raises(AgentExecutionError):

            verifier.validate_claim_coverage(
                VerificationResult.model_validate(
                    valid_verification
                ),
                analysis,
            )

    @pytest.mark.parametrize(
        "references",
        [[99], [1, 1], [2], [1, 2]],
    )
    def test_invalid_task_references(
        self,
        verifier,
        valid_input,
        valid_verification,
        references,
    ):

        valid_verification["claim_assessments"][0][
            "related_task_ids"
        ] = references

        _, _, analysis, _ = verifier.validate_input(
            valid_input
        )

        with pytest.raises(AgentExecutionError):

            verifier.validate_claim_coverage(
                VerificationResult.model_validate(
                    valid_verification
                ),
                analysis,
            )


# =========================================
# DETERMINISTIC STATISTICS
# =========================================

class TestStatistics:

    @pytest.mark.parametrize(
        "claim_count",
        [1, 2, 3],
    )
    def test_statistics(self, verifier, claim_count):

        stats = verifier.calculate_statistics(
            claim_count
        )

        assert isinstance(
            stats,
            VerificationStatistics,
        )

        assert stats.total_claims == claim_count
        assert stats.unverified_claims == claim_count
        assert stats.verified_claims == 0
        assert stats.partially_verified_claims == 0
        assert stats.contradicted_claims == 0
        assert stats.available_sources == 0
        assert stats.verification_rate == 0.0


# =========================================
# EVIDENCE POLICY ENFORCEMENT
# =========================================

class TestEvidencePolicy:

    def apply_policy(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        objective, _, analysis, _ = (
            verifier.validate_input(valid_input)
        )

        return verifier.enforce_evidence_policy(
            VerificationResult.model_validate(
                valid_verification
            ),
            objective,
            analysis,
        )

    @pytest.mark.parametrize(
        "status",
        [
            "verified",
            "partially_verified",
            "contradicted",
        ],
    )
    def test_force_unverified_claims(
        self,
        verifier,
        valid_input,
        valid_verification,
        status,
    ):

        valid_verification["claim_assessments"][0][
            "verification_status"
        ] = status

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert (
            result.claim_assessments[0].verification_status
            == "unverified"
        )

    def test_remove_fabricated_sources(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification["claim_assessments"][0][
            "source_ids"
        ] = ["fabricated-source"]

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert result.claim_assessments[0].source_ids == []

    def test_force_evidence_unavailable(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification["claim_assessments"][0][
            "evidence_available"
        ] = True

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert (
            result.claim_assessments[0].evidence_available
            is False
        )

    def test_downgrade_high_confidence(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification["claim_assessments"][0][
            "confidence"
        ] = "high"

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert result.claim_assessments[0].confidence == "medium"

    def test_upstream_confidence_limit(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_input["analysis"]["insights"][0][
            "confidence"
        ] = "low"

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert result.claim_assessments[0].confidence == "low"

    @pytest.mark.parametrize(
        "support",
        ["none", "weak"],
    )
    def test_weak_support_forces_low_confidence(
        self,
        verifier,
        valid_input,
        valid_verification,
        support,
    ):

        valid_verification["claim_assessments"][0][
            "internal_support"
        ] = support

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert result.claim_assessments[0].confidence == "low"

    def test_restore_original_claim(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification["claim_assessments"][0][
            "claim"
        ] = "An incorrectly rewritten claim."

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert result.claim_assessments[0].claim == (
            valid_input["analysis"]["insights"][0]["insight"]
        )

    def test_restore_original_objective(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification["objective"] = (
            "Incorrect research objective."
        )

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert result.objective == (
            valid_input["objective"]["objective"]
        )

    def test_recalculate_fabricated_statistics(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification["statistics"] = {
            "total_claims": 2,
            "verified_claims": 2,
            "partially_verified_claims": 0,
            "unverified_claims": 0,
            "contradicted_claims": 0,
            "available_sources": 10,
            "verification_rate": 100.0,
        }

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert result.statistics.verified_claims == 0
        assert result.statistics.unverified_claims == 2
        assert result.statistics.available_sources == 0
        assert result.statistics.verification_rate == 0.0

    def test_force_external_verification(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification[
            "external_verification_required"
        ] = False

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert result.external_verification_required is True

    def test_force_overall_evidence_status(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification["evidence_status"] = "verified"

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert result.evidence_status == "unverified"

    def test_evidence_gap_added(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert any(
            "No independently retrieved evidence" in item
            for item in result.evidence_gaps
        )

    def test_recommendation_added(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert any(
            "Retrieve independent primary sources" in item
            for item in result.verification_recommendations
        )

    def test_unsupported_conclusions_recalculated(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert len(result.unsupported_conclusions) == 2

        assert result.unsupported_conclusions == [
            item.claim
            for item in result.claim_assessments
        ]

    def test_blank_required_evidence_repaired(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification["claim_assessments"][0][
            "required_evidence"
        ] = ["   "]

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert result.claim_assessments[0].required_evidence

        assert all(
            item.strip()
            for item in result.claim_assessments[0].required_evidence
        )

    def test_all_low_confidence(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        for claim in valid_verification["claim_assessments"]:

            claim["confidence"] = "low"

        result = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        assert result.overall_confidence == "low"

    def test_policy_idempotence(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        objective, _, analysis, _ = (
            verifier.validate_input(valid_input)
        )

        first = self.apply_policy(
            verifier,
            valid_input,
            valid_verification,
        )

        second = verifier.enforce_evidence_policy(
            first,
            objective,
            analysis,
        )

        assert first == second

    def test_original_data_not_mutated(
        self,
        verifier,
        valid_input,
        valid_verification,
    ):

        valid_verification["evidence_status"] = "verified"

        original = VerificationResult.model_validate(
            valid_verification
        )

        objective, _, analysis, _ = (
            verifier.validate_input(valid_input)
        )

        verifier.enforce_evidence_policy(
            original,
            objective,
            analysis,
        )

        assert original.evidence_status == "verified"


# =========================================
# AGENT EXECUTION
# =========================================

class TestExecution:

    def test_successful_execution(
        self,
        verifier,
        engine,
        valid_input,
        valid_verification,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_verification)
        )

        result = verifier.execute(valid_input)

        assert result["agent"] == "verifier"
        assert result["status"] == "success"
        assert result["claim_count"] == 2
        assert result["verified_claim_count"] == 0
        assert result["unverified_claim_count"] == 2
        assert result["verification_rate"] == 0.0
        assert result["external_verification_required"] is True

    def test_execution_metadata(
        self,
        verifier,
        engine,
        valid_input,
        valid_verification,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_verification)
        )

        result = verifier.execute(valid_input)

        metadata = result["metadata"]

        assert metadata["agent_name"] == "verifier"
        assert metadata["model"] == PRIMARY_MODEL
        assert metadata["status"] == "success"
        assert metadata["duration_seconds"] == 3.5
        assert metadata["prompt_tokens"] == 200
        assert metadata["completion_tokens"] == 150
        assert metadata["attempts"] == 1

    def test_generation_parameters(
        self,
        verifier,
        engine,
        valid_input,
        valid_verification,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_verification)
        )

        verifier.execute(valid_input)

        arguments = (
            engine.generate_structured.call_args.kwargs
        )

        assert arguments["schema"] is VerificationResult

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
        verifier,
        engine,
    ):

        with pytest.raises(AgentExecutionError):

            verifier.execute({})

        engine.generate_structured.assert_not_called()

    def test_generation_failure(
        self,
        verifier,
        engine,
        valid_input,
    ):

        engine.generate_structured.side_effect = (
            RuntimeError("Model unavailable.")
        )

        with pytest.raises(AgentExecutionError):

            verifier.execute(valid_input)

    def test_invalid_generated_schema(
        self,
        verifier,
        engine,
        valid_input,
    ):

        engine.generate_structured.return_value = (
            make_response({"invalid": True})
        )

        with pytest.raises(AgentExecutionError):

            verifier.execute(valid_input)

    def test_invalid_generated_coverage(
        self,
        verifier,
        engine,
        valid_input,
        valid_verification,
    ):

        valid_verification["claim_assessments"].pop()

        engine.generate_structured.return_value = (
            make_response(valid_verification)
        )

        with pytest.raises(AgentExecutionError):

            verifier.execute(valid_input)

    def test_evidence_policy_during_execution(
        self,
        verifier,
        engine,
        valid_input,
        valid_verification,
    ):

        valid_verification["evidence_status"] = "verified"

        valid_verification["claim_assessments"][0].update({
            "verification_status": "verified",
            "evidence_available": True,
            "source_ids": ["fabricated-source"],
            "confidence": "high",
        })

        valid_verification["statistics"][
            "verification_rate"
        ] = 100.0

        engine.generate_structured.return_value = (
            make_response(valid_verification)
        )

        result = verifier.execute(valid_input)

        data = result["data"]
        claim = data["claim_assessments"][0]

        assert data["evidence_status"] == "unverified"
        assert claim["verification_status"] == "unverified"
        assert claim["evidence_available"] is False
        assert claim["source_ids"] == []
        assert claim["confidence"] == "medium"
        assert data["statistics"]["verification_rate"] == 0.0
