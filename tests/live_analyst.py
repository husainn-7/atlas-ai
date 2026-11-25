
import json

from agents.analyst import AnalystAgent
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
                    "for certain manual and cognitive tasks."
                ),
                "confidence": "low",
                "source_ids": [],
                "limitations": [
                    "Impact varies across industries.",
                    "Independent evidence is unavailable.",
                ],
            },
            {
                "claim": (
                    "AI may create new employment "
                    "opportunities in technical fields."
                ),
                "explanation": (
                    "AI development and deployment "
                    "require specialised expertise."
                ),
                "confidence": "medium",
                "source_ids": [],
                "limitations": [
                    "Employment growth is not quantified.",
                    "Independent evidence is unavailable.",
                ],
            },
        ],
        "knowledge_gaps": [
            "Current global employment statistics.",
            "Industry-specific displacement rates.",
        ],
        "evidence_status": "unverified",
    },
    {
        "task_id": 2,
        "task_title": "Investigate workforce adaptation.",
        "summary": (
            "Workforce adaptation may influence "
            "the employment effects of AI adoption."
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
            },
            {
                "claim": (
                    "AI adoption may affect industries "
                    "at different rates."
                ),
                "explanation": (
                    "Industries differ in technological "
                    "readiness and workforce requirements."
                ),
                "confidence": "medium",
                "source_ids": [],
                "limitations": [
                    "Current adoption rates are unavailable.",
                    "Independent evidence is unavailable.",
                ],
            },
        ],
        "knowledge_gaps": [
            "Effectiveness of reskilling programmes.",
            "Regional differences in AI adoption.",
        ],
        "evidence_status": "unverified",
    },
]


# =========================================
# LIVE ANALYST EXECUTION
# =========================================

def main():

    print("=" * 60)
    print("ATLAS AI - LIVE ANALYST VALIDATION")
    print("=" * 60)

    print("\nInitialising Analyst Agent...")

    engine = LLMEngine()

    agent = AnalystAgent(engine)

    print(f"Active model: {engine.model}")
    print(f"Research tasks: {len(research_results)}")

    print("\nAnalysing research findings...\n")

    result = agent.execute({
        "objective": objective,
        "research_results": research_results,
    })

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
        )
    )

    print("\n" + "=" * 60)
    print("LIVE ANALYST VALIDATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
