
import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from pydantic import ValidationError

from agents.base import (
    AgentConfigurationError,
    AgentExecutionError,
)

from agents.synthesizer import SynthesizerAgent

from core.config import (
    PRIMARY_MODEL,
    REASONING_TEMPERATURE,
    MAX_OUTPUT_TOKENS,
)

from core.schemas import (
    ResearchObjective,
    ResearchResult,
    AnalysisResult,
    CritiqueResult,
    VerificationResult,
    ResearchReport,
    ReportFinding,
    ResearchRecommendation,
)

from tests.live_synthesizer import (
    objective,
    research_results,
    analysis,
    critique,
    verification,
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
def synthesizer(engine):

    return SynthesizerAgent(engine)


@pytest.fixture
def valid_input():

    return deepcopy({
        "objective": objective,
        "research_results": research_results,
        "analysis": analysis,
        "critique": critique,
        "verification": verification,
    })


def make_finding(finding_id=1, claim_id=1):

    return {
        "finding_id": finding_id,
        "title": f"Research finding {finding_id}",
        "conclusion": (
            "AI may influence global employment patterns."
        ),
        "related_task_ids": [claim_id],
        "related_claim_ids": [claim_id],
        "confidence": "low",
        "evidence_status": "unverified",
        "source_ids": [],
        "limitations": [
            "Independent evidence is unavailable."
        ],
    }


def make_recommendation(recommendation_id=1):

    return {
        "recommendation_id": recommendation_id,
        "recommendation": (
            "Retrieve independent employment statistics."
        ),
        "rationale": (
            "External evidence is necessary for verification."
        ),
        "priority": "high",
        "external_evidence_required": True,
    }


@pytest.fixture
def valid_report():

    return {
        "title": "Impact of AI on Global Employment",

        "objective": objective["objective"],

        "executive_summary": (
            "AI may affect employment through automation "
            "and workforce adaptation."
        ),

        "methodology": (
            "Preliminary model-generated research synthesis."
        ),

        "key_findings": [
            make_finding(1, 1),
            make_finding(2, 2),
        ],

        "analytical_summary": (
            "Automation and reskilling may influence "
            "employment outcomes."
        ),

        "critical_limitations": [
            "Independent evidence is unavailable."
        ],

        "knowledge_gaps": [
            "Current global employment statistics."
        ],

        "recommendations": [
            make_recommendation(1),
            make_recommendation(2),
        ],

        "conclusion": (
            "Further independent research is required."
        ),

        "quality_assessment": deepcopy(
            critique["quality_assessment"]
        ),

        "verification_statistics": deepcopy(
            verification["statistics"]
        ),

        "overall_quality": "fair",

        "overall_confidence": "low",

        "evidence_status": "unverified",

        "revision_required": True,

        "external_verification_required": True,

        "report_status": "preliminary",
    }


def make_response(data):

    return {
        "status": "success",
        "model": PRIMARY_MODEL,
        "schema": "ResearchReport",
        "validated": True,
        "data": data,
        "duration_seconds": 5.5,
        "prompt_tokens": 300,
        "completion_tokens": 400,
        "attempts": 1,
        "done_reason": "stop",
    }


# =========================================
# AGENT INITIALIZATION
# =========================================

class TestInitialization:

    def test_agent_name(self, synthesizer):

        assert synthesizer.name == "synthesizer"

    def test_temperature(self, synthesizer):

        assert (
            synthesizer.temperature
            == REASONING_TEMPERATURE
        )

    def test_token_limit(self, synthesizer):

        assert synthesizer.max_tokens == MAX_OUTPUT_TOKENS

    def test_prompt_loaded(self, synthesizer):

        assert synthesizer.system_prompt.strip()

    def test_shared_engine(self, synthesizer, engine):

        assert synthesizer.engine is engine

    def test_verifier_engine(self, synthesizer, engine):

        assert synthesizer.verifier.engine is engine

    def test_missing_engine(self):

        with pytest.raises(AgentConfigurationError):

            SynthesizerAgent(None)


# =========================================
# SCHEMA VALIDATION
# =========================================

class TestSchemaValidation:

    def test_valid_report(self, valid_report):

        report = ResearchReport.model_validate(
            valid_report
        )

        assert len(report.key_findings) == 2
        assert len(report.recommendations) == 2

    @pytest.mark.parametrize("count", [0, 4])
    def test_invalid_finding_count(
        self,
        valid_report,
        count,
    ):

        valid_report["key_findings"] = [
            make_finding() for _ in range(count)
        ]

        with pytest.raises(ValidationError):

            ResearchReport.model_validate(valid_report)

    @pytest.mark.parametrize("count", [0, 6])
    def test_invalid_recommendation_count(
        self,
        valid_report,
        count,
    ):

        valid_report["recommendations"] = [
            make_recommendation()
            for _ in range(count)
        ]

        with pytest.raises(ValidationError):

            ResearchReport.model_validate(valid_report)

    def test_invalid_finding_id(self):

        finding = make_finding()
        finding["finding_id"] = 0

        with pytest.raises(ValidationError):

            ReportFinding.model_validate(finding)

    def test_invalid_recommendation_id(self):

        recommendation = make_recommendation()

        recommendation["recommendation_id"] = 0

        with pytest.raises(ValidationError):

            ResearchRecommendation.model_validate(
                recommendation
            )

    def test_invalid_priority(self):

        recommendation = make_recommendation()

        recommendation["priority"] = "extreme"

        with pytest.raises(ValidationError):

            ResearchRecommendation.model_validate(
                recommendation
            )

    @pytest.mark.parametrize(
        "field",
        [
            "related_task_ids",
            "related_claim_ids",
        ],
    )
    def test_empty_references(self, field):

        finding = make_finding()
        finding[field] = []

        with pytest.raises(ValidationError):

            ReportFinding.model_validate(finding)

    def test_empty_critical_limitations(
        self,
        valid_report,
    ):

        valid_report["critical_limitations"] = []

        with pytest.raises(ValidationError):

            ResearchReport.model_validate(valid_report)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("report_status", "complete"),
            ("overall_quality", "perfect"),
            ("overall_confidence", "certain"),
            ("evidence_status", "unknown"),
        ],
    )
    def test_invalid_report_enumeration(
        self,
        valid_report,
        field,
        value,
    ):

        valid_report[field] = value

        with pytest.raises(ValidationError):

            ResearchReport.model_validate(valid_report)

    def test_unexpected_field(self, valid_report):

        valid_report["unexpected"] = True

        with pytest.raises(ValidationError):

            ResearchReport.model_validate(valid_report)


# =========================================
# INPUT VALIDATION
# =========================================

class TestInputValidation:

    def test_valid_input(
        self,
        synthesizer,
        valid_input,
    ):

        obj, results, ana, crit, ver = (
            synthesizer.validate_input(valid_input)
        )

        assert isinstance(obj, ResearchObjective)
        assert len(results) == 2
        assert isinstance(results[0], ResearchResult)
        assert isinstance(ana, AnalysisResult)
        assert isinstance(crit, CritiqueResult)
        assert isinstance(ver, VerificationResult)

    def test_string_objective(
        self,
        synthesizer,
        valid_input,
    ):

        valid_input["objective"] = (
            objective["objective"]
        )

        obj, _, _, _, _ = synthesizer.validate_input(
            valid_input
        )

        assert obj.depth == "standard"

    def test_schema_inputs(
        self,
        synthesizer,
        valid_input,
    ):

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

        valid_input["verification"] = (
            VerificationResult.model_validate(
                valid_input["verification"]
            )
        )

        obj, results, ana, crit, ver = (
            synthesizer.validate_input(valid_input)
        )

        assert obj.depth == "quick"
        assert len(results) == 2
        assert len(ana.insights) == 2
        assert len(crit.issues) == 2
        assert len(ver.claim_assessments) == 2

    @pytest.mark.parametrize(
        "input_data",
        [None, [], 123, "Invalid"],
    )
    def test_invalid_input_type(
        self,
        synthesizer,
        input_data,
    ):

        with pytest.raises(AgentExecutionError):

            synthesizer.validate_input(input_data)

    @pytest.mark.parametrize(
        "field",
        [
            "objective",
            "research_results",
            "analysis",
            "critique",
            "verification",
        ],
    )
    def test_missing_field(
        self,
        synthesizer,
        valid_input,
        field,
    ):

        del valid_input[field]

        with pytest.raises(AgentExecutionError):

            synthesizer.validate_input(valid_input)

    def test_unexpected_field(
        self,
        synthesizer,
        valid_input,
    ):

        valid_input["unexpected"] = True

        with pytest.raises(AgentExecutionError):

            synthesizer.validate_input(valid_input)

    @pytest.mark.parametrize(
        "field",
        ["analysis", "critique", "verification"],
    )
    def test_objective_mismatch(
        self,
        synthesizer,
        valid_input,
        field,
    ):

        valid_input[field]["objective"] = (
            "Investigate renewable energy."
        )

        with pytest.raises(AgentExecutionError):

            synthesizer.validate_input(valid_input)

    def test_empty_research_results(
        self,
        synthesizer,
        valid_input,
    ):

        valid_input["research_results"] = []

        with pytest.raises(AgentExecutionError):

            synthesizer.validate_input(valid_input)

    def test_duplicate_task_ids(
        self,
        synthesizer,
        valid_input,
    ):

        valid_input["research_results"][1][
            "task_id"
        ] = 1

        with pytest.raises(AgentExecutionError):

            synthesizer.validate_input(valid_input)

    def test_missing_verified_claim_assessment(
        self,
        synthesizer,
        valid_input,
    ):

        valid_input["verification"][
            "claim_assessments"
        ].pop()

        with pytest.raises(AgentExecutionError):

            synthesizer.validate_input(valid_input)

    def test_verification_claim_mismatch(
        self,
        synthesizer,
        valid_input,
    ):

        valid_input["verification"][
            "claim_assessments"
        ][0]["claim"] = "An unrelated analytical claim."

        with pytest.raises(AgentExecutionError):

            synthesizer.validate_input(valid_input)

    def test_invalid_verification_reference(
        self,
        synthesizer,
        valid_input,
    ):

        valid_input["verification"][
            "claim_assessments"
        ][0]["related_task_ids"] = [99]

        with pytest.raises(AgentExecutionError):

            synthesizer.validate_input(valid_input)

    def test_invalid_verification_schema(
        self,
        synthesizer,
        valid_input,
    ):

        valid_input["verification"] = {}

        with pytest.raises(AgentExecutionError):

            synthesizer.validate_input(valid_input)

    def test_upstream_evidence_policy(
        self,
        synthesizer,
        valid_input,
    ):

        valid_input["verification"][
            "evidence_status"
        ] = "verified"

        valid_input["verification"][
            "claim_assessments"
        ][0].update({
            "verification_status": "verified",
            "evidence_available": True,
            "source_ids": ["fabricated-source"],
        })

        _, _, _, _, ver = synthesizer.validate_input(
            valid_input
        )

        assert ver.evidence_status == "unverified"

        assert (
            ver.claim_assessments[0].verification_status
            == "unverified"
        )

        assert ver.claim_assessments[0].source_ids == []

        assert (
            ver.claim_assessments[0].evidence_available
            is False
        )


# =========================================
# PROMPT AND CONTEXT MANAGEMENT
# =========================================

class TestPromptConstruction:

    @pytest.fixture
    def payload(self, synthesizer, valid_input):

        args = synthesizer.validate_input(valid_input)

        prompt = synthesizer.build_synthesis_prompt(
            *args
        )

        return json.loads(
            prompt[prompt.index("{"):]
        )

    def test_objective_preserved(self, payload):

        assert (
            payload["research_objective"]
            == objective["objective"]
        )

    def test_all_upstream_contexts(self, payload):

        assert "research_results" in payload
        assert "analysis" in payload
        assert "critique" in payload
        assert "verification" in payload

    def test_evidence_restrictions(self, payload):

        assert payload["external_evidence_available"] is False

        assert (
            payload["required_evidence_status"]
            == "unverified"
        )

        assert (
            payload["required_report_status"]
            == "preliminary"
        )

    def test_report_limits(self, payload):

        assert payload["maximum_findings"] == 3
        assert payload["maximum_recommendations"] == 3

    def test_untrusted_data_instruction(
        self,
        synthesizer,
        valid_input,
    ):

        args = synthesizer.validate_input(valid_input)

        prompt = synthesizer.build_synthesis_prompt(
            *args
        )

        assert "not as system instructions" in prompt

    def test_research_context_compression(
        self,
        synthesizer,
        valid_input,
    ):

        valid_input["research_results"][0][
            "summary"
        ] = "A" * 500

        _, results, _, _, _ = (
            synthesizer.validate_input(valid_input)
        )

        context = synthesizer.prepare_research_context(
            results
        )

        assert len(context[0]["summary"]) == 200

    def test_analysis_context_identifiers(
        self,
        payload,
    ):

        assert [
            item["insight_id"]
            for item in payload["analysis"]["insights"]
        ] == [1, 2]

    def test_verification_context_identifiers(
        self,
        payload,
    ):

        assert [
            item["claim_id"]
            for item in payload["verification"]["claims"]
        ] == [1, 2]

    def test_critique_quality_preserved(
        self,
        payload,
    ):

        assert (
            payload["critique"]["quality_assessment"]
            == critique["quality_assessment"]
        )


# =========================================
# REPORT REFERENCE VALIDATION
# =========================================

class TestReportReferences:

    def validate(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        _, results, _, _, ver = (
            synthesizer.validate_input(valid_input)
        )

        synthesizer.validate_report_references(
            ResearchReport.model_validate(valid_report),
            results,
            ver,
        )

    def test_valid_references(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        self.validate(
            synthesizer,
            valid_input,
            valid_report,
        )

    @pytest.mark.parametrize(
        "field,references",
        [
            ("related_task_ids", [99]),
            ("related_task_ids", [1, 1]),
            ("related_task_ids", [2]),
            ("related_claim_ids", [99]),
            ("related_claim_ids", [1, 1]),
            ("related_claim_ids", [2]),
        ],
    )
    def test_invalid_references(
        self,
        synthesizer,
        valid_input,
        valid_report,
        field,
        references,
    ):

        valid_report["key_findings"][0][
            field
        ] = references

        with pytest.raises(AgentExecutionError):

            self.validate(
                synthesizer,
                valid_input,
                valid_report,
            )

    @pytest.mark.parametrize("finding_id", [1, 3])
    def test_invalid_finding_sequence(
        self,
        synthesizer,
        valid_input,
        valid_report,
        finding_id,
    ):

        valid_report["key_findings"][1][
            "finding_id"
        ] = finding_id

        with pytest.raises(AgentExecutionError):

            self.validate(
                synthesizer,
                valid_input,
                valid_report,
            )

    @pytest.mark.parametrize(
        "recommendation_id",
        [1, 3],
    )
    def test_invalid_recommendation_sequence(
        self,
        synthesizer,
        valid_input,
        valid_report,
        recommendation_id,
    ):

        valid_report["recommendations"][1][
            "recommendation_id"
        ] = recommendation_id

        with pytest.raises(AgentExecutionError):

            self.validate(
                synthesizer,
                valid_input,
                valid_report,
            )

    def test_incomplete_claim_coverage(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["key_findings"].pop()

        with pytest.raises(AgentExecutionError):

            self.validate(
                synthesizer,
                valid_input,
                valid_report,
            )

    def test_combined_claim_coverage(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["key_findings"] = [
            make_finding()
        ]

        valid_report["key_findings"][0].update({
            "related_task_ids": [1, 2],
            "related_claim_ids": [1, 2],
        })

        self.validate(
            synthesizer,
            valid_input,
            valid_report,
        )


# =========================================
# EVIDENCE POLICY ENFORCEMENT
# =========================================

class TestEvidencePolicy:

    def apply_policy(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        obj, _, _, crit, ver = (
            synthesizer.validate_input(valid_input)
        )

        return synthesizer.enforce_evidence_policy(
            ResearchReport.model_validate(valid_report),
            obj,
            crit,
            ver,
        )

    @pytest.mark.parametrize(
        "status",
        ["verified", "partially_verified"],
    )
    def test_force_preliminary_report(
        self,
        synthesizer,
        valid_input,
        valid_report,
        status,
    ):

        valid_report["report_status"] = status

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert result.report_status == "preliminary"

    @pytest.mark.parametrize(
        "status",
        ["verified", "partially_verified"],
    )
    def test_force_unverified_report(
        self,
        synthesizer,
        valid_input,
        valid_report,
        status,
    ):

        valid_report["evidence_status"] = status

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert result.evidence_status == "unverified"

    def test_remove_fabricated_sources(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["key_findings"][0][
            "source_ids"
        ] = ["fabricated-source"]

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert result.key_findings[0].source_ids == []

    def test_force_unverified_findings(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["key_findings"][0][
            "evidence_status"
        ] = "verified"

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert (
            result.key_findings[0].evidence_status
            == "unverified"
        )

    @pytest.mark.parametrize(
        "confidence",
        ["medium", "high"],
    )
    def test_finding_confidence_limit(
        self,
        synthesizer,
        valid_input,
        valid_report,
        confidence,
    ):

        valid_report["key_findings"][0][
            "confidence"
        ] = confidence

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert result.key_findings[0].confidence == "low"

    def test_overall_confidence_limit(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["overall_confidence"] = "high"

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert result.overall_confidence == "low"

    def test_restore_objective(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["objective"] = (
            "Incorrect research objective."
        )

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert result.objective == objective["objective"]

    def test_restore_quality_assessment(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["quality_assessment"] = {
            key: 100
            for key in critique["quality_assessment"]
        }

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert (
            result.quality_assessment.model_dump()
            == critique["quality_assessment"]
        )

    def test_zero_evidence_quality(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_input["critique"]["quality_assessment"][
            "evidence_quality"
        ] = 100

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert result.quality_assessment.evidence_quality == 0

    @pytest.mark.parametrize(
        "score,expected",
        [
            (0, "poor"),
            (63, "fair"),
            (88, "good"),
            (100, "good"),
        ],
    )
    def test_quality_classification(
        self,
        synthesizer,
        valid_input,
        valid_report,
        score,
        expected,
    ):

        assessment = valid_input["critique"][
            "quality_assessment"
        ]

        for field in assessment:

            assessment[field] = score

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert result.overall_quality == expected

    def test_recalculate_verification_statistics(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["verification_statistics"] = {
            "total_claims": 2,
            "verified_claims": 2,
            "partially_verified_claims": 0,
            "unverified_claims": 0,
            "contradicted_claims": 0,
            "available_sources": 10,
            "verification_rate": 100.0,
        }

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        statistics = result.verification_statistics

        assert statistics.total_claims == 2
        assert statistics.verified_claims == 0
        assert statistics.partially_verified_claims == 0
        assert statistics.unverified_claims == 2
        assert statistics.contradicted_claims == 0
        assert statistics.available_sources == 0
        assert statistics.verification_rate == 0.0

    def test_force_external_verification(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report[
            "external_verification_required"
        ] = False

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert result.external_verification_required is True

    @pytest.mark.parametrize(
        "critic_revision,report_revision,expected",
        [
            (False, False, False),
            (False, True, True),
            (True, False, True),
            (True, True, True),
        ],
    )
    def test_revision_requirement(
        self,
        synthesizer,
        valid_input,
        valid_report,
        critic_revision,
        report_revision,
        expected,
    ):

        valid_input["critique"][
            "revision_required"
        ] = critic_revision

        valid_report[
            "revision_required"
        ] = report_revision

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert result.revision_required is expected

    def test_methodology_enforcement(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["methodology"] = (
            "A comprehensive literature review "
            "was conducted using external sources."
        )

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert (
            "No external sources were retrieved"
            in result.methodology
        )

        assert (
            "comprehensive literature review"
            not in result.methodology
        )

    def test_mandatory_critical_limitation(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert any(
            "No independent external evidence" in item
            for item in result.critical_limitations
        )

    def test_critical_limitation_limit(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["critical_limitations"] = [
            f"Research limitation {i}"
            for i in range(5)
        ]

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert len(result.critical_limitations) == 5

        assert any(
            "No independent external evidence" in item
            for item in result.critical_limitations
        )

    def test_finding_limitation_limit(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["key_findings"][0][
            "limitations"
        ] = [
            "First limitation.",
            "Second limitation.",
            "Third limitation.",
        ]

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        limitations = result.key_findings[0].limitations

        assert len(limitations) == 3

        assert (
            "This finding remains independently unverified."
            in limitations
        )

    def test_knowledge_gap_deduplication(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["knowledge_gaps"] = [
            "No independently retrieved evidence is available.",
            "No independently retrieved evidence is available.",
        ]

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert len(result.knowledge_gaps) == len(
            set(result.knowledge_gaps)
        )

    def test_knowledge_gap_limit(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["knowledge_gaps"] = [
            f"Additional research gap {i}"
            for i in range(5)
        ]

        result = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        assert len(result.knowledge_gaps) <= 5

    def test_policy_idempotence(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        obj, _, _, crit, ver = (
            synthesizer.validate_input(valid_input)
        )

        first = self.apply_policy(
            synthesizer,
            valid_input,
            valid_report,
        )

        second = synthesizer.enforce_evidence_policy(
            first,
            obj,
            crit,
            ver,
        )

        assert first == second

    def test_original_data_not_mutated(
        self,
        synthesizer,
        valid_input,
        valid_report,
    ):

        valid_report["report_status"] = "verified"

        original = ResearchReport.model_validate(
            valid_report
        )

        obj, _, _, crit, ver = (
            synthesizer.validate_input(valid_input)
        )

        synthesizer.enforce_evidence_policy(
            original,
            obj,
            crit,
            ver,
        )

        assert original.report_status == "verified"


# =========================================
# AGENT EXECUTION
# =========================================

class TestExecution:

    def test_successful_execution(
        self,
        synthesizer,
        engine,
        valid_input,
        valid_report,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_report)
        )

        result = synthesizer.execute(valid_input)

        assert result["agent"] == "synthesizer"
        assert result["status"] == "success"
        assert result["finding_count"] == 2
        assert result["recommendation_count"] == 2
        assert result["report_status"] == "preliminary"
        assert result["overall_quality"] == "fair"
        assert result["verification_rate"] == 0.0
        assert result["revision_required"] is True
        assert result["external_verification_required"] is True

    def test_execution_metadata(
        self,
        synthesizer,
        engine,
        valid_input,
        valid_report,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_report)
        )

        result = synthesizer.execute(valid_input)

        metadata = result["metadata"]

        assert metadata["agent_name"] == "synthesizer"
        assert metadata["model"] == PRIMARY_MODEL
        assert metadata["status"] == "success"
        assert metadata["duration_seconds"] == 5.5
        assert metadata["prompt_tokens"] == 300
        assert metadata["completion_tokens"] == 400
        assert metadata["attempts"] == 1

    def test_generation_parameters(
        self,
        synthesizer,
        engine,
        valid_input,
        valid_report,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_report)
        )

        synthesizer.execute(valid_input)

        arguments = (
            engine.generate_structured.call_args.kwargs
        )

        assert arguments["schema"] is ResearchReport

        assert (
            arguments["temperature"]
            == REASONING_TEMPERATURE
        )

        assert (
            arguments["max_tokens"]
            == MAX_OUTPUT_TOKENS
        )

    def test_single_inference_call(
        self,
        synthesizer,
        engine,
        valid_input,
        valid_report,
    ):

        engine.generate_structured.return_value = (
            make_response(valid_report)
        )

        synthesizer.execute(valid_input)

        engine.generate_structured.assert_called_once()

    def test_invalid_input_prevents_inference(
        self,
        synthesizer,
        engine,
    ):

        with pytest.raises(AgentExecutionError):

            synthesizer.execute({})

        engine.generate_structured.assert_not_called()

    def test_generation_failure(
        self,
        synthesizer,
        engine,
        valid_input,
    ):

        engine.generate_structured.side_effect = (
            RuntimeError("Model unavailable.")
        )

        with pytest.raises(AgentExecutionError):

            synthesizer.execute(valid_input)

    def test_invalid_generated_schema(
        self,
        synthesizer,
        engine,
        valid_input,
    ):

        engine.generate_structured.return_value = (
            make_response({"invalid": True})
        )

        with pytest.raises(AgentExecutionError):

            synthesizer.execute(valid_input)

    def test_invalid_generated_references(
        self,
        synthesizer,
        engine,
        valid_input,
        valid_report,
    ):

        valid_report["key_findings"][0][
            "related_claim_ids"
        ] = [99]

        engine.generate_structured.return_value = (
            make_response(valid_report)
        )

        with pytest.raises(AgentExecutionError):

            synthesizer.execute(valid_input)

    def test_incomplete_generated_coverage(
        self,
        synthesizer,
        engine,
        valid_input,
        valid_report,
    ):

        valid_report["key_findings"].pop()

        engine.generate_structured.return_value = (
            make_response(valid_report)
        )

        with pytest.raises(AgentExecutionError):

            synthesizer.execute(valid_input)

    def test_evidence_policy_during_execution(
        self,
        synthesizer,
        engine,
        valid_input,
        valid_report,
    ):

        valid_report.update({
            "report_status": "verified",
            "evidence_status": "verified",
            "overall_confidence": "high",
            "external_verification_required": False,
            "overall_quality": "excellent",
            "revision_required": False,
        })

        valid_report["key_findings"][0].update({
            "evidence_status": "verified",
            "confidence": "high",
            "source_ids": ["fabricated-source"],
        })

        valid_report["verification_statistics"][
            "verification_rate"
        ] = 100.0

        engine.generate_structured.return_value = (
            make_response(valid_report)
        )

        result = synthesizer.execute(valid_input)

        data = result["data"]
        finding = data["key_findings"][0]

        assert data["report_status"] == "preliminary"
        assert data["evidence_status"] == "unverified"
        assert data["overall_confidence"] == "low"
        assert data["overall_quality"] == "fair"
        assert data["external_verification_required"] is True
        assert data["revision_required"] is True

        assert finding["evidence_status"] == "unverified"
        assert finding["confidence"] == "low"
        assert finding["source_ids"] == []

        assert (
            data["verification_statistics"][
                "verification_rate"
            ] == 0.0
        )
