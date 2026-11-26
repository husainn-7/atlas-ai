
import time

from core.llm import LLMEngine

from evidence.collector import EvidenceCollector

from evidence.ranking import EvidenceRanker

from evidence.assessment import ClaimAssessmentEngine

from evidence.cli import display_assessment_report

from retrieval.search import SemanticRetriever


def main():

    print("\n" + "=" * 70)

    print("ATLAS AI - LIVE EVIDENCE VALIDATION")

    print("=" * 70)

    started = time.perf_counter()

    # Reuse the same embedding model throughout
    # the entire validation session.

    retriever = SemanticRetriever()

    if not retriever.load_index():

        print("\nNo persistent semantic index found.")

        print("Build the index using /index first.")

        return

    if not retriever.is_index_current():

        print("\nThe semantic index is stale.")

        print("Rebuild it using /index.")

        return

    if retriever.vector_store.is_empty:

        print("\nThe semantic index is empty.")

        return

    collector = EvidenceCollector(
        local_retriever=retriever,
    )

    ranker = EvidenceRanker(
        embedding_engine=retriever.embedding_engine,
    )

    llm = LLMEngine(
        model="llama3.2:1b",
    )

    assessor = ClaimAssessmentEngine(
        llm_engine=llm,

        ranker=ranker,
    )

    # =====================================
    # TEST 1: SUPPORTED CLAIM
    # =====================================

    print("\nTEST 1 - DOCUMENT-SUPPORTED CLAIM")

    claim = (
        "Artificial intelligence can support "
        "cybersecurity through anomaly detection "
        "and pattern recognition."
    )

    collection = collector.collect(
        claim,

        include_local=True,

        include_academic=False,

        local_top_k=3,
    )

    report = assessor.assess(
        [claim],
        collection,
    )

    display_assessment_report(report)

    result = report.assessments[0]

    supported_passed = (
        result.status == "supported"
        and bool(result.supporting_evidence_ids)
        and bool(result.quotations)
        and not result.independently_verified
    )

    # =====================================
    # TEST 2: INSUFFICIENT EVIDENCE
    # =====================================

    print("\nTEST 2 - INSUFFICIENT EVIDENCE")

    unrelated_claim = (
        "Chocolate cake requires cocoa powder."
    )

    unrelated_collection = collector.collect(
        unrelated_claim,

        include_local=True,

        include_academic=False,

        local_top_k=3,
    )

    unrelated_report = assessor.assess(
        [unrelated_claim],
        unrelated_collection,
    )

    display_assessment_report(
        unrelated_report
    )

    unrelated_result = (
        unrelated_report.assessments[0]
    )

    abstention_passed = (
        unrelated_result.status
        == "insufficient_evidence"
        and not unrelated_result.supporting_evidence_ids
        and not unrelated_result.contradicting_evidence_ids
        and not unrelated_result.quotations
    )

    # =====================================
    # FINAL VALIDATION SUMMARY
    # =====================================

    print("\n" + "=" * 70)

    print("LIVE VALIDATION SUMMARY")

    print("=" * 70)

    print(
        "\nSupported claim assessment: "
        + (
            "PASSED"
            if supported_passed
            else "NOT PASSED"
        )
    )

    print(
        "Insufficient evidence handling: "
        + (
            "PASSED"
            if abstention_passed
            else "NOT PASSED"
        )
    )

    print(
        f"\nSupported claim status: "
        f"{result.status}"
    )

    print(
        f"Unrelated claim status: "
        f"{unrelated_result.status}"
    )

    print(
        f"Validated supporting quotations: "
        f"{len(result.quotations)}"
    )

    print(
        f"Supported claim assessment duration: "
        f"{report.duration_seconds:.4f}s"
    )

    print(
        f"Unrelated claim assessment duration: "
        f"{unrelated_report.duration_seconds:.4f}s"
    )

    print(
        f"Total validation duration: "
        f"{time.perf_counter() - started:.4f}s"
    )

    print("External API requests: 0")

    print("Independent factual verification: No")

    passed = (
        int(supported_passed)
        + int(abstention_passed)
    )

    print(f"\nLive validation: {passed}/2 passed")

    print("=" * 70)

    if not supported_passed or not abstention_passed:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
