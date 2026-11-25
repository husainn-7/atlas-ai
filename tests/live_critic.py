
import json

from agents.critic import CriticAgent
from core.llm import LLMEngine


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
            "AI automation may affect employment "
            "in industries involving routine tasks."
        ),
        "findings": [
            {
                "claim": (
                    "AI may displace workers performing "
                    "repetitive or routine tasks."
                ),
                "explanation": (
                    "Automation can reduce the need "
                    "for certain manual tasks."
                ),
                "confidence": "low",
                "source_ids": [],
                "limitations": [
                    "Impact varies across industries.",
                    "Independent evidence is unavailable.",
                ],
            }
        ],
        "knowledge_gaps": [
            "Current employment statistics.",
            "Industry-specific displacement rates.",
        ],
        "evidence_status": "unverified",
    },
    {
        "task_id": 2,
        "task_title": "Investigate workforce adaptation.",
        "summary": (
            "Workforce adaptation may influence "
            "the employment effects of AI."
        ),
        "findings": [
            {
                "claim": (
                    "Reskilling may help workers adapt "
                    "to AI-driven employment changes."
                ),
                "explanation": (
                    "Training may enable workers to "
                    "transition into emerging roles."
                ),
                "confidence": "medium",
                "source_ids": [],
                "limitations": [
                    "Access to training varies.",
                    "Independent evidence is unavailable.",
                ],
            }
        ],
        "knowledge_gaps": [
            "Effectiveness of reskilling programmes.",
            "Regional differences in AI adoption.",
        ],
        "evidence_status": "unverified",
    },
]


# =========================================
# PREPARED ANALYTICAL ASSESSMENT
# =========================================

analysis = {
    "objective": objective["objective"],

    "summary": "Analytical Insights",

    "insights": [
        {
            "insight": (
                "Correlation between AI adoption "
                "and employment displacement is "
                "observed across industries."
            ),
            "reasoning": (
                "The findings suggest that AI automation "
                "may affect employment in industries "
                "involving routine tasks."
            ),
            "supporting_task_ids": [1],
            "confidence": "low",
            "limitations": [
                "Impact varies across industries.",
                "Independent evidence is unavailable.",
            ],
        },
        {
            "insight": (
                "Reskilling may help workers adapt "
                "to AI-driven employment changes, "
                "but access to training varies."
            ),
            "reasoning": (
                "Training may enable workers to "
                "transition into emerging roles."
            ),
            "supporting_task_ids": [2],
            "confidence": "medium",
            "limitations": [
                "Access to training varies.",
                "Independent evidence is unavailable.",
            ],
        },
        {
            "insight": (
                "Industry-specific displacement rates "
                "and current global employment statistics "
                "are knowledge gaps in the research."
            ),
            "reasoning": (
                "More research is required to quantify "
                "the impact of AI on employment."
            ),
            "supporting_task_ids": [1, 2],
            "confidence": "low",
            "limitations": [
                "Current employment statistics.",
                "Industry-specific displacement rates.",
            ],
        },
    ],

    "patterns": [],

    "inconsistencies": [],

    "assumptions": [],

    "knowledge_gaps": [
        "Independent evidence is required "
        "to verify analytical conclusions."
    ],

    "overall_confidence": "low",

    "evidence_status": "unverified",
}


# =========================================
# LIVE CRITIC EXECUTION
# =========================================

def main():

    print("=" * 60)
    print("ATLAS AI - LIVE CRITIC VALIDATION")
    print("=" * 60)

    print("\nInitialising Critic Agent...")

    engine = LLMEngine()

    agent = CriticAgent(engine)

    print(f"Active model: {engine.model}")

    print(
        f"Research tasks: {len(research_results)}"
    )

    print(
        f"Analytical insights: "
        f"{len(analysis['insights'])}"
    )

    print("\nEvaluating research quality...\n")

    result = agent.execute({
        "objective": objective,
        "research_results": research_results,
        "analysis": analysis,
    })

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
        )
    )

    print("\n" + "=" * 60)
    print("LIVE CRITIC VALIDATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
