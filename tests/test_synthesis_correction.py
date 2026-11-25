
from copy import deepcopy
from unittest.mock import Mock

import pytest

from agents.base import AgentExecutionError

from agents.synthesizer import (
    SynthesizerAgent,
    ClaimCoverageError,
    MAX_SYNTHESIS_CORRECTIONS,
)

from core.config import PRIMARY_MODEL

from core.schemas import ResearchReport

from tests.live_workflow_mock import (
    make_report,
    make_response,
)

from tests.live_synthesizer import (
    objective,
    research_results,
    analysis,
    critique,
    verification,
)


# =========================================
# TEST HELPERS
# =========================================

def make_input():

    return deepcopy({
        "objective": objective,
        "research_results": research_results,
        "analysis": analysis,
        "critique": critique,
        "verification": verification,
    })


def make_incomplete_report():

    report = make_report()

    report["key_findings"] = (
        report["key_findings"][:1]
    )

    return report


def make_engine(*reports):

    engine = Mock()

    engine.model = PRIMARY_MODEL

    engine.generate_structured.side_effect = [
        make_response(
            ResearchReport,
            report,
        )
        for report in reports
    ]

    return engine


# =========================================
# CORRECTION CONFIGURATION
# =========================================

def test_correction_limit():

    assert MAX_SYNTHESIS_CORRECTIONS == 1


# =========================================
# SUCCESSFUL FIRST GENERATION
# =========================================

def test_valid_report_requires_no_correction():

    engine = make_engine(
        make_report()
    )

    agent = SynthesizerAgent(engine)

    result = agent.execute(
        make_input()
    )

    assert result["status"] == "success"

    assert result["synthesis_corrections"] == 0

    assert engine.generate_structured.call_count == 1

    assert result["metadata"]["attempts"] == 1


# =========================================
# MISSING CLAIM IDENTIFICATION
# =========================================

def test_missing_claim_identification():

    agent = SynthesizerAgent(
        make_engine()
    )

    (
        validated_objective,
        validated_results,
        validated_analysis,
        validated_critique,
        validated_verification,
    ) = agent.validate_input(
        make_input()
    )

    report = ResearchReport.model_validate(
        make_incomplete_report()
    )

    with pytest.raises(
        ClaimCoverageError
    ) as captured:

        agent.validate_report_references(
            report,
            validated_results,
            validated_verification,
        )

    assert captured.value.missing_claim_ids == [2]


# =========================================
# SUCCESSFUL CORRECTIVE GENERATION
# =========================================

def test_missing_claim_corrected():

    engine = make_engine(
        make_incomplete_report(),
        make_report(),
    )

    agent = SynthesizerAgent(engine)

    result = agent.execute(
        make_input()
    )

    assert result["status"] == "success"

    assert result["synthesis_corrections"] == 1

    assert engine.generate_structured.call_count == 2

    assert result["finding_count"] == 2

    covered_claim_ids = {
        claim_id
        for finding in result["data"]["key_findings"]
        for claim_id in finding["related_claim_ids"]
    }

    assert covered_claim_ids == {1, 2}


# =========================================
# CORRECTION PROMPT VALIDATION
# =========================================

def test_correction_prompt_contains_missing_ids():

    engine = make_engine(
        make_incomplete_report(),
        make_report(),
    )

    agent = SynthesizerAgent(engine)

    agent.execute(
        make_input()
    )

    correction_call = (
        engine.generate_structured.call_args_list[1]
    )

    prompt = correction_call.kwargs[
        "user_prompt"
    ]

    assert (
        "CORRECTIVE SYNTHESIS REQUIRED"
        in prompt
    )

    assert "Missing claim IDs: [2]" in prompt

    assert "required_finding_references" in prompt

    assert "ORIGINAL RESEARCH CONTEXT" in prompt


# =========================================
# INITIAL CLAIM REFERENCE MAP
# =========================================

def test_initial_prompt_contains_claim_map():

    engine = make_engine(
        make_report()
    )

    agent = SynthesizerAgent(engine)

    agent.execute(
        make_input()
    )

    prompt = (
        engine.generate_structured
        .call_args.kwargs["user_prompt"]
    )

    assert "Required analytical claim IDs: [1, 2]" in prompt

    assert "required_claim_reference_map" in prompt

    assert "preferred_finding_count" in prompt


# =========================================
# AGGREGATED CORRECTION METADATA
# =========================================

def test_corrective_metadata_aggregation():

    engine = make_engine(
        make_incomplete_report(),
        make_report(),
    )

    agent = SynthesizerAgent(engine)

    result = agent.execute(
        make_input()
    )

    metadata = result["metadata"]

    assert metadata["prompt_tokens"] == 200

    assert metadata["completion_tokens"] == 100

    assert metadata["attempts"] == 2

    assert metadata["duration_seconds"] == pytest.approx(
        0.5
    )


# =========================================
# CORRECTION EXHAUSTION
# =========================================

def test_correction_limit_enforced():

    engine = make_engine(
        make_incomplete_report(),
        make_incomplete_report(),
    )

    agent = SynthesizerAgent(engine)

    with pytest.raises(
        AgentExecutionError,
        match="Corrective synthesis exhausted",
    ):

        agent.execute(
            make_input()
        )

    assert engine.generate_structured.call_count == 2


# =========================================
# UNKNOWN CLAIM REFERENCES
# =========================================

def test_unknown_claim_rejected_without_retry():

    report = make_report()

    report["key_findings"][0][
        "related_claim_ids"
    ] = [3]

    engine = make_engine(report)

    agent = SynthesizerAgent(engine)

    with pytest.raises(
        AgentExecutionError,
        match="unknown claim",
    ):

        agent.execute(
            make_input()
        )

    assert engine.generate_structured.call_count == 1


# =========================================
# INCORRECT TASK REFERENCES
# =========================================

def test_incorrect_task_references_rejected():

    report = make_report()

    report["key_findings"][0][
        "related_task_ids"
    ] = [2]

    engine = make_engine(report)

    agent = SynthesizerAgent(engine)

    with pytest.raises(
        AgentExecutionError,
        match="Report task references do not match",
    ):

        agent.execute(
            make_input()
        )

    assert engine.generate_structured.call_count == 1


# =========================================
# CORRECTED REPORT EVIDENCE POLICY
# =========================================

def test_corrected_report_remains_unverified():

    corrected = make_report()

    corrected["evidence_status"] = "verified"

    corrected["report_status"] = "verified"

    corrected["external_verification_required"] = False

    corrected["overall_confidence"] = "high"

    for finding in corrected["key_findings"]:

        finding["confidence"] = "high"

        finding["evidence_status"] = "verified"

        finding["source_ids"] = [
            "fabricated-source-001"
        ]

    engine = make_engine(
        make_incomplete_report(),
        corrected,
    )

    agent = SynthesizerAgent(engine)

    result = agent.execute(
        make_input()
    )

    report = result["data"]

    assert report["report_status"] == "preliminary"

    assert report["evidence_status"] == "unverified"

    assert report["external_verification_required"] is True

    assert report["overall_confidence"] != "high"

    assert (
        report["verification_statistics"]
        ["verification_rate"] == 0.0
    )

    for finding in report["key_findings"]:

        assert finding["source_ids"] == []

        assert finding["evidence_status"] == "unverified"

        assert finding["confidence"] != "high"


# =========================================
# INVALID CORRECTED REPORT
# =========================================

def test_invalid_corrected_report_rejected():

    corrected = make_report()

    corrected["key_findings"][0][
        "related_claim_ids"
    ] = [3]

    engine = make_engine(
        make_incomplete_report(),
        corrected,
    )

    agent = SynthesizerAgent(engine)

    with pytest.raises(
        AgentExecutionError,
        match="unknown claim",
    ):

        agent.execute(
            make_input()
        )

    assert engine.generate_structured.call_count == 2


# =========================================
# CORRECTION STATE ISOLATION
# =========================================

def test_correction_state_does_not_leak():

    engine = make_engine(
        make_incomplete_report(),
        make_report(),
        make_report(),
    )

    agent = SynthesizerAgent(engine)

    first = agent.execute(
        make_input()
    )

    second = agent.execute(
        make_input()
    )

    assert first["synthesis_corrections"] == 1

    assert second["synthesis_corrections"] == 0

    assert first["metadata"]["attempts"] == 2

    assert second["metadata"]["attempts"] == 1

    assert engine.generate_structured.call_count == 3
