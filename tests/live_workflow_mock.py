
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

from tests.live_synthesizer import (
    objective,
    research_results,
    analysis,
    critique,
    verification,
)


# =========================================
# MOCK RESEARCH PLAN
# =========================================

def make_plan():

    return {
        "objective": objective["objective"],
        "summary": (
            "Investigate employment displacement "
            "and workforce adaptation."
        ),
        "tasks": [
            {
                "task_id": 1,
                "title": research_results[0]["task_title"],
                "description": (
                    "Investigate how AI automation "
                    "may influence employment."
                ),
                "priority": "high",
                "expected_output": (
                    "Preliminary employment impact findings."
                ),
            },
            {
                "task_id": 2,
                "title": research_results[1]["task_title"],
                "description": (
                    "Investigate how workforce training "
                    "may support adaptation."
                ),
                "priority": "high",
                "expected_output": (
                    "Preliminary workforce adaptation findings."
                ),
            },
        ],
    }


# =========================================
# MOCK FINAL RESEARCH REPORT
# =========================================

def make_report():

    return {
        "title": (
            "Impact of Artificial Intelligence "
            "on Global Employment"
        ),

        "objective": objective["objective"],

        "executive_summary": (
            "AI may influence employment through "
            "automation and workforce adaptation. "
            "Independent evidence remains necessary."
        ),

        "methodology": (
            "Preliminary model-generated research."
        ),

        "key_findings": [
            {
                "finding_id": 1,
                "title": "Potential employment displacement",
                "conclusion": (
                    "AI may automate routine tasks, "
                    "but displacement rates remain unknown."
                ),
                "related_task_ids": [1],
                "related_claim_ids": [1],
                "confidence": "low",
                "evidence_status": "unverified",
                "source_ids": [],
                "limitations": [
                    "No empirical correlation data."
                ],
            },
            {
                "finding_id": 2,
                "title": "Potential workforce adaptation",
                "conclusion": (
                    "Reskilling may help workers adapt "
                    "to emerging employment opportunities."
                ),
                "related_task_ids": [2],
                "related_claim_ids": [2],
                "confidence": "low",
                "evidence_status": "unverified",
                "source_ids": [],
                "limitations": [
                    "Training effectiveness is unverified."
                ],
            },
        ],

        "analytical_summary": (
            "Automation and reskilling may influence "
            "employment outcomes."
        ),

        "critical_limitations": [
            "No empirical correlation data.",
            "Training effectiveness remains unverified.",
        ],

        "knowledge_gaps": [
            "Current employment statistics.",
            "Effectiveness of reskilling programmes.",
        ],

        "recommendations": [
            {
                "recommendation_id": 1,
                "recommendation": (
                    "Retrieve independent employment data."
                ),
                "rationale": (
                    "Empirical evidence is required "
                    "to assess employment impacts."
                ),
                "priority": "high",
                "external_evidence_required": True,
            },
            {
                "recommendation_id": 2,
                "recommendation": (
                    "Evaluate workforce training outcomes."
                ),
                "rationale": (
                    "Training effectiveness requires "
                    "independent assessment."
                ),
                "priority": "medium",
                "external_evidence_required": True,
            },
        ],

        "conclusion": (
            "AI may affect global employment, "
            "but further independent research is required."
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


# =========================================
# MOCK LLM RESPONSE
# =========================================

def make_response(schema, data):

    return {
        "status": "success",
        "model": PRIMARY_MODEL,
        "schema": schema.__name__,
        "validated": True,
        "data": deepcopy(data),
        "duration_seconds": 0.25,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "attempts": 1,
        "done_reason": "stop",
    }


# =========================================
# MOCK INFERENCE ENGINE
# =========================================

def create_mock_engine():

    engine = Mock()

    engine.model = PRIMARY_MODEL

    expected_responses = [
        (ResearchPlan, make_plan()),
        (ResearchResult, research_results[0]),
        (ResearchResult, research_results[1]),
        (AnalysisResult, analysis),
        (CritiqueResult, critique),
        (VerificationResult, verification),
        (ResearchReport, make_report()),
    ]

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
# WORKFLOW VALIDATION
# =========================================

def validate_workflow(state, metrics, engine):

    assert state["status"] == "completed"

    assert state["current_agent"] is None

    assert state["errors"] == []

    assert state["execution_count"] == 7

    assert state["revision_count"] == 0

    assert state["completed_agents"] == [
        "planner",
        "researcher",
        "analyst",
        "critic",
        "verifier",
        "synthesizer",
    ]

    assert state["plan"] is not None

    assert len(state["plan"].tasks) == 2

    assert len(state["research_results"]) == 2

    assert state["analysis"] is not None

    assert state["critique"] is not None

    assert state["verification"] is not None

    assert state["report"] is not None

    assert len(state["execution_history"]) == 7

    assert len(state["revision_history"]) == 1

    assert state["started_at"] is not None

    assert state["finished_at"] is not None

    assert (
        state["finished_at"]
        >= state["started_at"]
    )

    assert metrics["agent_executions"] == 7

    assert metrics["successful_executions"] == 7

    assert metrics["failed_executions"] == 0

    assert metrics["total_prompt_tokens"] == 700

    assert metrics["total_completion_tokens"] == 350

    assert metrics["total_inference_attempts"] == 7

    assert metrics["total_agent_duration_seconds"] == 1.75

    assert metrics["completed_agent_types"] == 6

    assert metrics["research_tasks_completed"] == 2

    assert engine.generate_structured.call_count == 7

    report = state["report"]

    assert report.report_status == "preliminary"

    assert report.evidence_status == "unverified"

    assert report.external_verification_required is True

    assert report.revision_required is True

    assert report.overall_confidence == "low"

    assert (
        report.verification_statistics.verification_rate
        == 0.0
    )

    assert (
        report.verification_statistics.unverified_claims
        == 2
    )

    assert len(report.key_findings) == 2

    assert all(
        finding.source_ids == []
        for finding in report.key_findings
    )


# =========================================
# MAIN EXECUTION
# =========================================

def main():

    print("=" * 60)
    print("ATLAS AI - MOCKED END-TO-END VALIDATION")
    print("=" * 60)

    engine = create_mock_engine()

    workflow = ResearchWorkflow(engine)

    print("\nWorkflow compiled successfully.")

    print("\nExecuting complete research pipeline...\n")

    state = workflow.run(
        deepcopy(objective)
    )

    metrics = workflow.get_metrics(state)

    print("\nWorkflow status:", state["status"])

    print("\nCompleted agents:")

    for agent in state["completed_agents"]:

        print(f"  - {agent}")

    print("\nWorkflow metrics:")

    print(
        json.dumps(
            metrics,
            indent=4,
        )
    )

    if state["status"] == "failed":

        print("\nWorkflow errors:")

        print(
            json.dumps(
                state["errors"],
                indent=4,
            )
        )

        raise RuntimeError(
            "Mocked workflow failed."
        )

    print("\nGenerated research report:")

    print(
        state["report"].model_dump_json(
            indent=4
        )
    )

    validate_workflow(
        state,
        metrics,
        engine,
    )

    print("\nAll end-to-end assertions passed.")

    print("\n" + "=" * 60)
    print("MOCKED WORKFLOW VALIDATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
