
import json

from agents.verifier import VerifierAgent

from core.llm import LLMEngine
from core.config import LIGHTWEIGHT_MODEL


# =========================================
# RESEARCH OBJECTIVE
# =========================================

objective = {
    "objective": (
        "Evaluate the impact of artificial "
        "intelligence on global employment."
    ),
    "depth": "quick",
}


# =========================================
# PREPARED RESEARCH RESULTS
# =========================================

research_results = [
    {
        "task_id": 1,
        "task_title": "Investigate employment displacement.",
        "summary": (
            "AI automation may affect routine employment."
        ),
        "findings": [
            {
                "claim": (
                    "AI may displace workers performing "
                    "repetitive tasks."
                ),
                "explanation": (
                    "Automation can reduce manual workloads."
                ),
                "confidence": "low",
                "source_ids": [],
                "limitations": [
                    "Independent evidence is unavailable."
                ],
            }
        ],
        "knowledge_gaps": [
            "Industry-specific displacement rates."
        ],
        "evidence_status": "unverified",
    },
    {
        "task_id": 2,
        "task_title": "Investigate workforce adaptation.",
        "summary": (
            "Reskilling may support workforce adaptation."
        ),
        "findings": [
            {
                "claim": (
                    "Reskilling may help workers transition "
                    "into emerging roles."
                ),
                "explanation": (
                    "Training can develop relevant skills."
                ),
                "confidence": "medium",
                "source_ids": [],
                "limitations": [
                    "Training effectiveness is unverified."
                ],
            }
        ],
        "knowledge_gaps": [
            "Effectiveness of reskilling programmes."
        ],
        "evidence_status": "unverified",
    },
]


# =========================================
# PREPARED ANALYTICAL CONCLUSIONS
# =========================================

analysis = {
    "objective": objective["objective"],

    "summary": (
        "AI may influence employment through "
        "automation and workforce adaptation."
    ),

    "insights": [
        {
            "insight": (
                "Correlation between AI adoption "
                "and employment displacement is "
                "observed across industries."
            ),
            "reasoning": (
                "AI may automate routine tasks."
            ),
            "supporting_task_ids": [1],
            "confidence": "low",
            "limitations": [
                "No empirical correlation data."
            ],
        },
        {
            "insight": (
                "Reskilling may help workers adapt "
                "to AI-driven employment changes."
            ),
            "reasoning": (
                "Training may support career transitions."
            ),
            "supporting_task_ids": [2],
            "confidence": "medium",
            "limitations": [
                "Training effectiveness is unverified."
            ],
        },
    ],

    "patterns": [],

    "inconsistencies": [],

    "assumptions": [
        "AI adoption continues across industries."
    ],

    "knowledge_gaps": [
        "Current employment statistics.",
        "Independent supporting evidence.",
    ],

    "overall_confidence": "low",

    "evidence_status": "unverified",
}


# =========================================
# PREPARED CRITICAL ASSESSMENT
# =========================================

critique = {
    "objective": objective["objective"],

    "summary": (
        "The conclusions require independent evidence."
    ),

    "strengths": [
        "Research limitations are acknowledged."
    ],

    "issues": [
        {
            "issue_id": 1,
            "category": "unsupported_claim",
            "description": (
                "The claimed correlation lacks empirical data."
            ),
            "affected_insight_ids": [1],
            "related_task_ids": [1],
            "severity": "high",
            "explanation": (
                "The available findings do not establish "
                "an observed statistical correlation."
            ),
            "recommendation": (
                "Obtain employment and AI adoption data."
            ),
        },
        {
            "issue_id": 2,
            "category": "missing_evidence",
            "description": (
                "Reskilling effectiveness is unverified."
            ),
            "affected_insight_ids": [2],
            "related_task_ids": [2],
            "severity": "medium",
            "explanation": (
                "No independent studies have been retrieved."
            ),
            "recommendation": (
                "Retrieve workforce training evaluations."
            ),
        },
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
        "Qualify unsupported correlation claims.",
        "Retrieve independent supporting evidence.",
    ],

    "overall_quality": "fair",

    "evidence_status": "unverified",
}


# =========================================
# LIVE VERIFIER EXECUTION
# =========================================

def main():

    print("=" * 60)
    print("ATLAS AI - LIVE VERIFIER VALIDATION")
    print("=" * 60)

    print("\nInitialising Verifier Agent...")

    engine = LLMEngine(
        model=LIGHTWEIGHT_MODEL
    )

    agent = VerifierAgent(engine)

    print(f"Active model: {engine.model}")

    print(
        f"Research tasks: {len(research_results)}"
    )

    print(
        f"Analytical claims: "
        f"{len(analysis['insights'])}"
    )

    print(
        "\nAssessing claim support "
        "and evidence requirements...\n"
    )

    result = agent.execute({
        "objective": objective,
        "research_results": research_results,
        "analysis": analysis,
        "critique": critique,
    })

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
        )
    )

    # =====================================
    # DETERMINISTIC VALIDATION
    # =====================================

    data = result["data"]
    statistics = data["statistics"]

    assert result["status"] == "success"
    assert statistics["total_claims"] == 2
    assert statistics["verified_claims"] == 0
    assert statistics["partially_verified_claims"] == 0
    assert statistics["unverified_claims"] == 2
    assert statistics["contradicted_claims"] == 0
    assert statistics["available_sources"] == 0
    assert statistics["verification_rate"] == 0.0

    assert data["evidence_status"] == "unverified"

    assert data["external_verification_required"] is True

    for claim in data["claim_assessments"]:

        assert claim["source_ids"] == []
        assert claim["evidence_available"] is False
        assert claim["verification_status"] == "unverified"
        assert claim["confidence"] in {"low", "medium"}

    print("\nAll verification assertions passed.")

    print("\n" + "=" * 60)
    print("LIVE VERIFIER VALIDATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
