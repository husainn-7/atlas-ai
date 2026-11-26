
from pydantic import ValidationError

from evidence.collector import (
    EvidenceCollector,
    EvidenceCollectionError,
)

from evidence.assessment import (
    ClaimAssessmentEngine,
    ClaimAssessmentError,
)

from evidence.citations import (
    CitationBuilder,
    CitationError,
)

from evidence.ranking import EvidenceRankingError

from research.cli import safe_text


_shared_collector = None


def get_collector():

    global _shared_collector

    if _shared_collector is None:

        _shared_collector = EvidenceCollector()

    return _shared_collector


def display_assessment_report(report):

    builder = CitationBuilder()

    citations = builder.build(report)

    references = builder.reference_map(
        citations
    )

    print("\n" + "=" * 70)

    print("ATLAS AI - EVIDENCE ASSESSMENT")

    print("=" * 70)

    print(
        f"\nResearch query: "
        f"{safe_text(report.query)}"
    )

    print(
        f"Evidence collected: "
        f"{report.evidence.total_evidence}"
    )

    for index, assessment in enumerate(
        report.assessments,
        start=1,
    ):

        print("\n" + "-" * 70)

        print(f"CLAIM {index}")

        print("-" * 70)

        print(
            f"\nClaim: "
            f"{safe_text(assessment.claim)}"
        )

        print(
            f"Assessment: "
            f"{assessment.status.upper()}"
        )

        print(
            f"Explanation: "
            f"{safe_text(assessment.explanation)}"
        )

        supporting = builder.format_markers(
            assessment.supporting_evidence_ids,
            references,
        )

        contradicting = builder.format_markers(
            assessment.contradicting_evidence_ids,
            references,
        )

        print(
            f"\nSupporting evidence: "
            f"{supporting or 'None'}"
        )

        print(
            f"Contradicting evidence: "
            f"{contradicting or 'None'}"
        )

        if assessment.quotations:

            print("\nVALIDATED EVIDENCE QUOTATIONS")

            for quotation in assessment.quotations:

                number = references[
                    quotation.evidence_id
                ]

                print(
                    f"\n[{number}] "
                    f"{quotation.relation.upper()}"
                )

                print(
                    f'"{safe_text(quotation.quote)}"'
                )

        elif supporting or contradicting:

            print(
                "\nNo retained quotations available."
            )

        print("\nLIMITATIONS")

        for limitation in assessment.limitations:

            print(
                f"- {safe_text(limitation)}"
            )

    print("\n" + "=" * 70)

    print("EVIDENCE REFERENCES")

    print("=" * 70)

    if not citations:

        print(
            "\nNo supporting or contradicting "
            "evidence citations."
        )

    for citation in citations:

        print(
            f"\n[{citation.number}] "
            f"{safe_text(citation.reference_text)}"
        )

        if citation.url:

            print(
                f"URL: {safe_text(citation.url)}"
            )

        print(
            f"Evidence ID: {citation.evidence_id}"
        )

    if report.evidence.warnings:

        print("\nCOLLECTION WARNINGS")

        for warning in report.evidence.warnings:

            print(f"- {safe_text(warning)}")

    print("\nASSESSMENT METRICS")

    print(
        f"Claims assessed: "
        f"{len(report.assessments)}"
    )

    print(
        f"Evidence collected: "
        f"{report.evidence.total_evidence}"
    )

    print(
        f"Evidence citations: "
        f"{len(citations)}"
    )

    print(
        f"Collection duration: "
        f"{report.evidence.duration_seconds:.4f}s"
    )

    print(
        f"Assessment duration: "
        f"{report.duration_seconds:.4f}s"
    )

    print(
        "\nIndependent factual verification: No"
    )

    print(
        "Assessment results reflect model judgments "
        "about selected evidence."
    )

    print(
        "Quotation matching does not establish "
        "scientific truth or logical entailment."
    )

    print("=" * 70)


def handle_verification(
    llm_engine,
    collector=None,
    assessor=None,
):

    print("\n" + "=" * 70)

    print("ATLAS AI - CLAIM VERIFICATION")

    print("=" * 70)

    try:

        claim = input(
            "\nEnter a claim to assess "
            "(Enter to cancel): "
        ).strip()

        if not claim:

            print("\nAssessment cancelled.")

            return

        claim = ClaimAssessmentEngine.validate_claim(
            claim
        )

        print("\nSELECT EVIDENCE SOURCES")

        print("1. Local documents only")

        print("2. External academic sources only")

        print("3. Local and external evidence")

        choice = input(
            "\nSelect evidence source [1]: "
        ).strip() or "1"

        if choice not in {"1", "2", "3"}:

            print("\nInvalid evidence selection.")

            return

        include_local = choice in {"1", "3"}

        include_academic = choice in {"2", "3"}

        query = claim

        external_confirmed = False

        if include_academic:

            query = input(
                "\nAcademic search keywords "
                "(Enter to use claim): "
            ).strip() or claim

            if not 3 <= len(query) <= 500:

                print(
                    "\nAcademic search query must "
                    "contain 3 to 500 characters."
                )

                return

            print(
                f"\nExternal query: "
                f"{safe_text(query)}"
            )

            print(
                "This query will be transmitted "
                "to arXiv and Crossref."
            )

            print(
                "Local document passages will not "
                "be transmitted to academic APIs."
            )

        print(
            "\nThe local language model may assess "
            "up to three selected evidence excerpts."
        )

        print(
            "Results are provisional evidence judgments, "
            "not independent fact-checking."
        )

        confirmation = input(
            "\nProceed with assessment? [y/N]: "
        ).strip().lower()

        if confirmation not in {"y", "yes"}:

            print("\nAssessment cancelled.")

            return

        external_confirmed = include_academic

        if collector is None:

            collector = get_collector()

        if assessor is None:

            assessor = ClaimAssessmentEngine(
                llm_engine
            )

        print("\nCollecting evidence...")

        collection = collector.collect(
            query,

            include_local=include_local,

            include_academic=include_academic,

            external_confirmed=external_confirmed,

            local_top_k=5,

            academic_max_results=3,
        )

        print(
            f"Collected "
            f"{collection.total_evidence} "
            "evidence records."
        )

        print("\nRanking and assessing evidence...")

        report = assessor.assess(
            [claim],
            collection,
        )

        display_assessment_report(report)

        return report, collection.query

    except (
        EvidenceCollectionError,
        ClaimAssessmentError,
        EvidenceRankingError,
        CitationError,
        ValidationError,
    ) as exc:

        print(
            f"\nEvidence assessment error: "
            f"{safe_text(exc)}"
        )

    except (KeyboardInterrupt, EOFError):

        print("\nEvidence assessment interrupted.")
