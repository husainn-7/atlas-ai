
import json

from agents.synthesizer import SynthesizerAgent

from core.llm import LLMEngine
from core.config import LIGHTWEIGHT_MODEL

from tests.live_verifier import (
    objective,
    research_results,
    analysis,
    critique,
)


# =========================================
# PREPARED VERIFICATION RESULTS
# =========================================

verification = {
    "objective": objective["objective"],

    "summary": (
        "Both analytical claims require "
        "independent supporting evidence."
    ),

    "claim_assessments": [
        {
            "claim_id": 1,
            "claim": analysis["insights"][0]["insight"],
            "related_task_ids": [1],
            "verification_status": "unverified",
            "internal_support": "moderate",
            "evidence_available": False,
            "source_ids": [],
            "reasoning": (
                "Automation may reduce manual workloads, "
                "but no empirical correlation is established."
            ),
            "required_evidence": [
                "Industry-specific displacement rates.",
                "Independent AI adoption statistics.",
            ],
            "confidence": "low",
        },
        {
            "claim_id": 2,
            "claim": analysis["insights"][1]["insight"],
            "related_task_ids": [2],
            "verification_status": "unverified",
            "internal_support": "weak",
            "evidence_available": False,
            "source_ids": [],
            "reasoning": (
                "Training may support career transitions, "
                "but its effectiveness remains unverified."
            ),
            "required_evidence": [
                "Effectiveness of reskilling programmes."
            ],
            "confidence": "low",
        },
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

    "unsupported_conclusions": [
        insight["insight"]
        for insight in analysis["insights"]
    ],

    "evidence_gaps": [
        "No independently retrieved evidence is available.",
        "Current employment statistics are unavailable.",
        "Reskilling effectiveness requires verification.",
    ],

    "verification_recommendations": [
        "Retrieve independent primary sources.",
        "Evaluate employment and AI adoption data.",
        "Assess workforce training outcomes.",
    ],

    "overall_confidence": "low",

    "evidence_status": "unverified",

    "external_verification_required": True,
}


# =========================================
# REPORT VALIDATION
# =========================================

def validate_report(result):

    report = result["data"]

    statistics = report["verification_statistics"]

    assert result["status"] == "success"

    assert result["agent"] == "synthesizer"

    assert report["objective"] == objective["objective"]

    assert report["report_status"] == "preliminary"

    assert report["evidence_status"] == "unverified"

    assert report["external_verification_required"] is True

    assert report["revision_required"] is True

    assert report["overall_confidence"] == "low"

    assert statistics["total_claims"] == 2

    assert statistics["verified_claims"] == 0

    assert statistics["partially_verified_claims"] == 0

    assert statistics["unverified_claims"] == 2

    assert statistics["contradicted_claims"] == 0

    assert statistics["available_sources"] == 0

    assert statistics["verification_rate"] == 0.0

    assert report["quality_assessment"] == (
        critique["quality_assessment"]
    )

    assert report["overall_quality"] == "fair"

    assert (
        "No external sources were retrieved"
        in report["methodology"]
    )

    covered_claim_ids = set()

    finding_ids = []

    for finding in report["key_findings"]:

        finding_ids.append(
            finding["finding_id"]
        )

        assert finding["confidence"] == "low"

        assert finding["source_ids"] == []

        assert finding["evidence_status"] == "unverified"

        assert set(
            finding["related_task_ids"]
        ).issubset({1, 2})

        assert set(
            finding["related_claim_ids"]
        ).issubset({1, 2})

        covered_claim_ids.update(
            finding["related_claim_ids"]
        )

    assert covered_claim_ids == {1, 2}

    assert finding_ids == list(
        range(1, len(finding_ids) + 1)
    )

    recommendation_ids = [
        item["recommendation_id"]
        for item in report["recommendations"]
    ]

    assert recommendation_ids == list(
        range(1, len(recommendation_ids) + 1)
    )

    assert any(
        "No independent external evidence" in item
        for item in report["critical_limitations"]
    )


# =========================================
# LIVE SYNTHESIZER EXECUTION
# =========================================

def main():

    print("=" * 60)
    print("ATLAS AI - LIVE SYNTHESIZER VALIDATION")
    print("=" * 60)

    print("\nInitialising Synthesizer Agent...")

    engine = LLMEngine(
        model=LIGHTWEIGHT_MODEL
    )

    agent = SynthesizerAgent(engine)

    print(f"Active model: {engine.model}")

    print(
        f"Research tasks: {len(research_results)}"
    )

    print(
        f"Analytical insights: "
        f"{len(analysis['insights'])}"
    )

    print(
        f"Critical issues: "
        f"{len(critique['issues'])}"
    )

    print(
        f"Assessed claims: "
        f"{len(verification['claim_assessments'])}"
    )

    print("\nGenerating preliminary research report...\n")

    result = agent.execute({
        "objective": objective,
        "research_results": research_results,
        "analysis": analysis,
        "critique": critique,
        "verification": verification,
    })

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
        )
    )

    validate_report(result)

    print("\nAll report validation assertions passed.")

    print("\n" + "=" * 60)
    print("LIVE SYNTHESIZER VALIDATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
