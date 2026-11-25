
import json

from copy import deepcopy

from core.config import LIGHTWEIGHT_MODEL

from core.llm import LLMEngine

from core.schemas import ResearchReport

from agents.synthesizer import SynthesizerAgent

from tests.live_synthesizer import (
    objective,
    research_results,
    analysis,
    critique,
    verification,
)


def main():

    print("=" * 60)
    print("ATLAS AI - LIVE SYNTHESIZER VALIDATION")
    print("=" * 60)

    engine = LLMEngine(
        model=LIGHTWEIGHT_MODEL
    )

    print(f"\nModel: {engine.model}")

    health = engine.health_check()

    if (
        not health["service_available"]
        or not health["model_available"]
    ):

        raise RuntimeError(
            "Ollama or the configured model is unavailable."
        )

    print("Ollama status: Operational")

    agent = SynthesizerAgent(engine)

    input_data = deepcopy({
        "objective": objective,
        "research_results": research_results,
        "analysis": analysis,
        "critique": critique,
        "verification": verification,
    })

    required_claim_ids = {
        claim["claim_id"]
        for claim in verification["claim_assessments"]
    }

    print(
        "\nRequired claim IDs:",
        sorted(required_claim_ids),
    )

    print(
        "\nExecuting live synthesis...",
        flush=True,
    )

    result = agent.execute(input_data)

    report = ResearchReport.model_validate(
        result["data"],
        strict=True,
    )

    covered_claim_ids = {
        claim_id
        for finding in report.key_findings
        for claim_id in finding.related_claim_ids
    }

    print("\nGENERATED RESEARCH REPORT")

    print(
        report.model_dump_json(indent=4)
    )

    print("\nEXECUTION METADATA")

    print(
        json.dumps(
            result["metadata"],
            indent=4,
        )
    )

    print("\nCLAIM COVERAGE")

    print(
        "Required claim IDs:",
        sorted(required_claim_ids),
    )

    print(
        "Covered claim IDs:",
        sorted(covered_claim_ids),
    )

    print(
        "Corrective generations:",
        result["synthesis_corrections"],
    )

    assert (
        covered_claim_ids
        == required_claim_ids
    )

    assert result["status"] == "success"

    assert report.report_status == "preliminary"

    assert report.evidence_status == "unverified"

    assert (
        report.external_verification_required
        is True
    )

    assert (
        report.verification_statistics
        .verification_rate == 0.0
    )

    assert all(
        finding.source_ids == []
        for finding in report.key_findings
    )

    assert (
        0 <= result["synthesis_corrections"] <= 1
    )

    print("\nAll live synthesis assertions passed.")

    print("\n" + "=" * 60)
    print("LIVE SYNTHESIZER VALIDATION PASSED")
    print("=" * 60)


if __name__ == "__main__":

    main()
