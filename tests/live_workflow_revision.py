
import json

from copy import deepcopy
from unittest.mock import Mock

from core.config import PRIMARY_MODEL

from core.schemas import (
    ResearchPlan,
    ResearchResult,
    AnalysisResult,
    CritiqueResult,
    VerificationResult,
    ResearchReport,
)

from workflows.graph import ResearchWorkflow

from tests.live_workflow_mock import (
    make_plan,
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
# REVISED ANALYTICAL ASSESSMENT
# =========================================

def make_revised_analysis():

    revised = deepcopy(analysis)

    revised["summary"] = (
        "AI may influence employment through automation "
        "and reskilling, but empirical evidence is required."
    )

    revised["insights"][0]["insight"] = (
        "AI adoption may contribute to employment "
        "displacement, but an empirical correlation "
        "has not been established."
    )

    revised["insights"][0]["reasoning"] = (
        "The supplied findings describe possible automation "
        "effects rather than observed statistical correlations."
    )

    revised["insights"][0]["confidence"] = "low"

    revised["overall_confidence"] = "low"

    return revised


# =========================================
# RESOLVED CRITICAL ASSESSMENT
# =========================================

def make_resolved_critique():

    resolved = deepcopy(critique)

    resolved["summary"] = (
        "Unsupported correlation claims have been qualified. "
        "Independent verification remains necessary."
    )

    resolved["issues"] = [
        {
            "issue_id": 1,
            "category": "missing_evidence",
            "description": (
                "Independent supporting evidence is unavailable."
            ),
            "affected_insight_ids": [1, 2],
            "related_task_ids": [1, 2],
            "severity": "high",
            "explanation": (
                "The revised analysis acknowledges uncertainty, "
                "but independent evidence remains unavailable."
            ),
            "recommendation": (
                "Retrieve independent employment and training data."
            ),
        }
    ]

    resolved["revision_required"] = False

    resolved["revision_recommendations"] = [
        "Retrieve independent supporting evidence."
    ]

    resolved["quality_assessment"] = {
        "relevance": 80,
        "logical_consistency": 85,
        "evidence_quality": 0,
        "completeness": 60,
        "uncertainty_awareness": 85,
    }

    resolved["overall_quality"] = "fair"

    return resolved


# =========================================
# UPDATED VERIFICATION RESULTS
# =========================================

def make_updated_verification(current_analysis):

    updated = deepcopy(verification)

    for index, insight in enumerate(
        current_analysis["insights"]
    ):

        updated["claim_assessments"][index]["claim"] = (
            insight["insight"]
        )

        updated["claim_assessments"][index][
            "related_task_ids"
        ] = insight["supporting_task_ids"]

    updated["unsupported_conclusions"] = [
        item["insight"]
        for item in current_analysis["insights"]
    ]

    return updated


# =========================================
# UPDATED RESEARCH REPORT
# =========================================

def make_updated_report(
    current_analysis,
    current_critique,
):

    report = make_report()

    report["revision_required"] = (
        current_critique["revision_required"]
    )

    report["quality_assessment"] = deepcopy(
        current_critique["quality_assessment"]
    )

    report["overall_quality"] = (
        current_critique["overall_quality"]
    )

    for index, finding in enumerate(
        report["key_findings"]
    ):

        finding["conclusion"] = (
            current_analysis["insights"][index]["insight"]
        )

    return report


# =========================================
# MOCK INFERENCE ENGINE
# =========================================

def create_revision_engine(expected_responses):

    engine = Mock()

    engine.model = PRIMARY_MODEL

    response_iterator = iter(expected_responses)

    def generate_structured(**kwargs):

        expected_schema, data = next(
            response_iterator
        )

        actual_schema = kwargs["schema"]

        assert actual_schema is expected_schema, (
            f"Expected {expected_schema.__name__}, "
            f"received {actual_schema.__name__}"
        )

        print(
            f"Mock inference: {actual_schema.__name__}"
        )

        return make_response(
            actual_schema,
            data,
        )

    engine.generate_structured.side_effect = (
        generate_structured
    )

    return engine


# =========================================
# INITIAL RESPONSE SEQUENCE
# =========================================

def initial_responses():

    return [
        (ResearchPlan, make_plan()),
        (ResearchResult, research_results[0]),
        (ResearchResult, research_results[1]),
        (AnalysisResult, analysis),
    ]


# =========================================
# COMMON VALIDATION
# =========================================

def validate_common(
    state,
    engine,
    expected_executions,
    expected_revisions,
    expected_stop_reason,
):

    if state["status"] != "completed":

        print(
            json.dumps(
                state["errors"],
                indent=4,
            )
        )

        raise AssertionError(
            "Workflow did not complete."
        )

    assert state["errors"] == []

    assert state["execution_count"] == (
        expected_executions
    )

    assert state["revision_count"] == (
        expected_revisions
    )

    assert state["revision_stop_reason"] == (
        expected_stop_reason
    )

    assert state["revision_feedback"] == []

    assert len(state["revision_history"]) == (
        expected_revisions + 1
    )

    assert len(state["execution_history"]) == (
        expected_executions
    )

    assert engine.generate_structured.call_count == (
        expected_executions
    )

    assert len(state["research_results"]) == 2

    assert len(set(state["completed_agents"])) == 6

    assert state["report"] is not None

    assert state["report"].report_status == "preliminary"

    assert state["report"].evidence_status == "unverified"

    assert (
        state["report"].external_verification_required
        is True
    )

    assert (
        state["report"]
        .verification_statistics
        .verification_rate
        == 0.0
    )

    assert all(
        finding.source_ids == []
        for finding in state["report"].key_findings
    )


# =========================================
# SCENARIO 1
# SUCCESSFUL ANALYTICAL REVISION
# =========================================

def test_successful_revision():

    print("\n" + "=" * 60)
    print("SCENARIO 1 - SUCCESSFUL REVISION")
    print("=" * 60)

    revised = make_revised_analysis()

    resolved = make_resolved_critique()

    responses = initial_responses() + [
        (CritiqueResult, critique),
        (AnalysisResult, revised),
        (CritiqueResult, resolved),
        (
            VerificationResult,
            make_updated_verification(revised),
        ),
        (
            ResearchReport,
            make_updated_report(revised, resolved),
        ),
    ]

    engine = create_revision_engine(responses)

    workflow = ResearchWorkflow(engine)

    state = workflow.run(
        deepcopy(objective)
    )

    validate_common(
        state,
        engine,
        expected_executions=9,
        expected_revisions=1,
        expected_stop_reason="revision_not_required",
    )

    assert state["report"].revision_required is False

    assert state["analysis"].insights[0].insight == (
        revised["insights"][0]["insight"]
    )

    # Confirm that feedback actually reached the Analyst.

    revision_call = (
        engine.generate_structured.call_args_list[5]
    )

    revision_prompt = revision_call.kwargs[
        "user_prompt"
    ]

    assert "ANALYTICAL REVISION REQUIRED" in (
        revision_prompt
    )

    assert "revision_feedback" in revision_prompt

    assert critique["issues"][0]["description"] in (
        revision_prompt
    )

    print(
        json.dumps(
            workflow.get_metrics(state),
            indent=4,
        )
    )

    print("\nSCENARIO 1 PASSED")


# =========================================
# SCENARIO 2
# MAXIMUM REVISION LIMIT
# =========================================

def test_revision_limit():

    print("\n" + "=" * 60)
    print("SCENARIO 2 - MAXIMUM REVISION LIMIT")
    print("=" * 60)

    responses = initial_responses() + [
        (CritiqueResult, critique),

        (AnalysisResult, analysis),
        (CritiqueResult, critique),

        (AnalysisResult, analysis),
        (CritiqueResult, critique),

        (
            VerificationResult,
            make_updated_verification(analysis),
        ),
        (
            ResearchReport,
            make_updated_report(analysis, critique),
        ),
    ]

    engine = create_revision_engine(responses)

    workflow = ResearchWorkflow(
        engine,
        max_revisions=2,
    )

    state = workflow.run(
        deepcopy(objective)
    )

    validate_common(
        state,
        engine,
        expected_executions=11,
        expected_revisions=2,
        expected_stop_reason="revision_limit_reached",
    )

    assert state["report"].revision_required is True

    print(
        json.dumps(
            workflow.get_metrics(state),
            indent=4,
        )
    )

    print("\nSCENARIO 2 PASSED")


# =========================================
# SCENARIO 3
# EXTERNAL EVIDENCE LIMITATION
# =========================================

def test_missing_evidence_only():

    print("\n" + "=" * 60)
    print("SCENARIO 3 - MISSING EXTERNAL EVIDENCE")
    print("=" * 60)

    evidence_critique = make_resolved_critique()

    evidence_critique["revision_required"] = True

    responses = initial_responses() + [
        (CritiqueResult, evidence_critique),
        (
            VerificationResult,
            make_updated_verification(analysis),
        ),
        (
            ResearchReport,
            make_updated_report(
                analysis,
                evidence_critique,
            ),
        ),
    ]

    engine = create_revision_engine(responses)

    workflow = ResearchWorkflow(engine)

    state = workflow.run(
        deepcopy(objective)
    )

    validate_common(
        state,
        engine,
        expected_executions=7,
        expected_revisions=0,
        expected_stop_reason="no_actionable_feedback",
    )

    assert state["report"].revision_required is True

    print(
        json.dumps(
            workflow.get_metrics(state),
            indent=4,
        )
    )

    print("\nSCENARIO 3 PASSED")


# =========================================
# MAIN EXECUTION
# =========================================

def main():

    print("=" * 60)
    print("ATLAS AI - REVISION WORKFLOW VALIDATION")
    print("=" * 60)

    test_successful_revision()

    test_revision_limit()

    test_missing_evidence_only()

    print("\n" + "=" * 60)
    print("ALL 3 REVISION SCENARIOS PASSED")
    print("REVISION WORKFLOW VALIDATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
