
"""NLI-based evidence assessment for ATLAS AI."""

from evidence.assessment import (
    ClaimAssessmentEngine,
    ClaimAssessmentError,
    MAX_EVIDENCE_PER_CLAIM,
    MAX_EXCERPT_LENGTH,
)

from evidence.ranking import (
    EvidenceRanker,
    EvidenceRankingError,
)

from evidence.nli import (
    NLIEngine,
    NLIError,
    NLIValidationError,
)

from evidence.schemas import (
    EvidenceCollection,
    EvidenceQuotation,
    ClaimAssessment,
)


# =========================================
# HYBRID ASSESSMENT ENGINE
# =========================================

class HybridAssessmentEngine(ClaimAssessmentEngine):

    def __init__(
        self,
        nli_engine=None,
        ranker=None,
    ):

        self.nli_engine = (
            nli_engine
            if nli_engine is not None
            else NLIEngine()
        )

        self.ranker = (
            ranker
            if ranker is not None
            else EvidenceRanker()
        )

    # =====================================
    # FAILED ASSESSMENT
    # =====================================

    @staticmethod
    def unassessed(claim, explanation):

        return ClaimAssessment(
            claim=claim,

            status="unassessed",

            explanation=explanation,

            limitations=[
                "No support or contradiction "
                "classification was accepted.",

                "No automatic language model "
                "fallback was performed.",
            ],

            independently_verified=False,
        )

    # =====================================
    # EVIDENCE ELIGIBILITY
    # =====================================

    @staticmethod
    def eligible_evidence(item):

        if item.content_type not in {
            "document_passage",
            "abstract",
        }:

            return False

        # Do not silently truncate evidence.
        # The complete classified passage must
        # remain available as an exact quotation.

        if not 10 <= len(item.text) <= min(
            MAX_EXCERPT_LENGTH,
            700,
        ):

            return False

        return True

    # =====================================
    # CLAIM ASSESSMENT
    # =====================================

    def assess_claim(
        self,
        claim,
        collection,
    ):

        claim = self.validate_claim(claim)

        if not isinstance(
            collection,
            EvidenceCollection,
        ):

            raise ClaimAssessmentError(
                "Expected an evidence collection."
            )

        try:

            ranked = self.ranker.rank(
                collection,

                query=claim,

                top_k=MAX_EVIDENCE_PER_CLAIM,

                minimum_score=0.25,
            )

        except EvidenceRankingError:

            return self.unassessed(
                claim,
                "Evidence ranking failed.",
            )

        if not ranked.items:

            return ClaimAssessment(
                claim=claim,

                status="insufficient_evidence",

                explanation=(
                    "No eligible evidence passed "
                    "the relevance filter."
                ),

                limitations=[
                    "No NLI classification was performed.",

                    "Missing evidence does not "
                    "establish that a claim is false.",
                ],

                independently_verified=False,
            )

        supporting = []

        contradicting = []

        quotations = []

        neutral_count = 0

        uncertain_count = 0

        skipped_count = 0

        assessed_count = 0

        abstract_assessed = False

        # =================================
        # SEMANTIC CLASSIFICATION
        # =================================

        for item in ranked.items:

            if not self.eligible_evidence(item):

                skipped_count += 1

                continue

            try:

                prediction = self.nli_engine.classify(
                    premise=item.text,

                    hypothesis=claim,
                )

            except NLIValidationError:

                # An invalid or oversized sequence
                # must not be silently truncated.

                skipped_count += 1

                continue

            except NLIError:

                return self.unassessed(
                    claim,
                    "Local NLI inference failed.",
                )

            assessed_count += 1

            if item.content_type == "abstract":

                abstract_assessed = True

            if not prediction.accepted:

                uncertain_count += 1

                continue

            classification = prediction.classification

            if classification == "neutral":

                neutral_count += 1

                continue

            if classification == "entailment":

                relation = "supports"

            elif classification == "contradiction":

                relation = "contradicts"

            else:

                uncertain_count += 1

                continue

            quotation = EvidenceQuotation(
                evidence_id=item.evidence_id,

                relation=relation,

                quote=item.text,
            )

            # Ensure the original evidence remains
            # consistent with the classified text.

            if quotation.quote not in item.text:

                skipped_count += 1

                continue

            quotations.append(quotation)

            if relation == "supports":

                supporting.append(
                    item.evidence_id
                )

            else:

                contradicting.append(
                    item.evidence_id
                )

        # =================================
        # NO CLASSIFIABLE EVIDENCE
        # =================================

        if assessed_count == 0:

            return self.unassessed(
                claim,
                "No selected evidence could be "
                "safely classified by the NLI engine.",
            )

        # =================================
        # DETERMINISTIC DECISION POLICY
        # =================================

        status = self.determine_status(
            supporting,
            contradicting,
        )

        explanation = (
            "Local natural language inference assessed "
            f"{assessed_count} evidence passage(s): "
            f"{len(supporting)} supporting, "
            f"{len(contradicting)} contradicting, "
            f"{neutral_count} neutral and "
            f"{uncertain_count} uncertain. "
            f"{skipped_count} passage(s) were skipped."
        )

        limitations = [
            "NLI classifications describe textual "
            "relationships, not independent factual truth.",

            "Model confidence scores are not calibrated "
            "probabilities of factual correctness.",

            "Only selected evidence passages were assessed.",
        ]

        additional_limitations = []

        if supporting and contradicting:

            additional_limitations.append(
                "Selected evidence contains "
                "conflicting classifications."
            )

        if abstract_assessed:

            additional_limitations.append(
                "Academic abstracts do not represent "
                "complete research papers."
            )

        if skipped_count or uncertain_count:

            additional_limitations.append(
                "Some evidence was excluded or remained "
                "uncertain; the assessment is incomplete."
            )

        if additional_limitations:

            limitations.append(
                " ".join(additional_limitations)
            )

        limitations.append(
            "Assessment used local NLI without "
            "generative language model fallback."
        )

        # =================================
        # VALIDATED ASSESSMENT REPORT
        # =================================

        return ClaimAssessment(
            claim=claim,

            status=status,

            supporting_evidence_ids=supporting,

            contradicting_evidence_ids=contradicting,

            explanation=explanation,

            quotations=quotations,

            limitations=limitations,

            independently_verified=False,
        )
