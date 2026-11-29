
"""Hybrid evidence assessment regression tests for ATLAS AI."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evidence.hybrid import HybridAssessmentEngine

from evidence.assessment import ClaimAssessmentError

from evidence.ranking import EvidenceRankingError

from evidence.nli import (
    NLIModelError,
    NLIValidationError,
    NLIInferenceError,
)

from evidence.schemas import EvidenceAssessmentReport

from tests.test_evidence_assessment import (
    make_item,
    make_collection,
    CLAIM,
    SUPPORT,
    CONTRADICTION,
)


NEUTRAL = (
    "AI is widely used in financial forecasting."
)


def prediction(
    classification,
    accepted=True,
):

    return SimpleNamespace(
        classification=classification,
        accepted=accepted,
    )


@pytest.fixture
def nli_engine():

    engine = Mock()

    def classify(premise, hypothesis):

        if premise == SUPPORT:

            return prediction("entailment")

        if premise == CONTRADICTION:

            return prediction("contradiction")

        return prediction("neutral")

    engine.classify.side_effect = classify

    return engine


@pytest.fixture
def ranker():

    instance = Mock()

    def rank(collection, **kwargs):

        items = [
            item
            for item in collection.items
            if item.content_type != "bibliographic_metadata"
        ]

        return make_collection(items)

    instance.rank.side_effect = rank

    return instance


@pytest.fixture
def engine(nli_engine, ranker):

    return HybridAssessmentEngine(
        nli_engine=nli_engine,
        ranker=ranker,
    )


# =========================================
# ENGINE INITIALISATION
# =========================================

class TestInitialisation:

    def test_default_initialisation(self):

        engine = HybridAssessmentEngine()

        assert engine.nli_engine is not None

        assert engine.ranker is not None

    def test_lazy_model_loading(self):

        engine = HybridAssessmentEngine()

        assert engine.nli_engine.is_loaded is False

    def test_injected_dependencies(
        self,
        engine,
        nli_engine,
        ranker,
    ):

        assert engine.nli_engine is nli_engine

        assert engine.ranker is ranker


# =========================================
# CLASSIFICATION DECISIONS
# =========================================

class TestClassification:

    def test_supported_claim(self, engine):

        item = make_item(
            "support-1",
            SUPPORT,
        )

        result = engine.assess_claim(
            CLAIM,
            make_collection([item]),
        )

        assert result.status == "supported"

        assert result.supporting_evidence_ids == [
            item.evidence_id
        ]

        assert result.contradicting_evidence_ids == []

    def test_contradicted_claim(self, engine):

        item = make_item(
            "contradiction-1",
            CONTRADICTION,
        )

        result = engine.assess_claim(
            CLAIM,
            make_collection([item]),
        )

        assert result.status == "contradicted"

        assert result.contradicting_evidence_ids == [
            item.evidence_id
        ]

        assert result.supporting_evidence_ids == []

    def test_conflicting_evidence(self, engine):

        support = make_item(
            "support-1",
            SUPPORT,
        )

        contradiction = make_item(
            "contradiction-1",
            CONTRADICTION,
        )

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                support,
                contradiction,
            ]),
        )

        assert result.status == "partially_supported"

        assert result.supporting_evidence_ids == [
            support.evidence_id
        ]

        assert result.contradicting_evidence_ids == [
            contradiction.evidence_id
        ]

    def test_neutral_evidence(self, engine):

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("neutral-1", NEUTRAL),
            ]),
        )

        assert result.status == "insufficient_evidence"

        assert result.quotations == []

    def test_uncertain_evidence(
        self,
        engine,
        nli_engine,
    ):

        nli_engine.classify.side_effect = None

        nli_engine.classify.return_value = prediction(
            "uncertain",
            accepted=False,
        )

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("uncertain-1", SUPPORT),
            ]),
        )

        assert result.status == "insufficient_evidence"

        assert result.supporting_evidence_ids == []

        assert result.contradicting_evidence_ids == []

        assert result.quotations == []

    def test_rejected_entailment_not_accepted(
        self,
        engine,
        nli_engine,
    ):

        nli_engine.classify.side_effect = None

        nli_engine.classify.return_value = prediction(
            "entailment",
            accepted=False,
        )

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("rejected-1", SUPPORT),
            ]),
        )

        assert result.status == "insufficient_evidence"

        assert result.supporting_evidence_ids == []

    def test_multiple_supporting_passages(
        self,
        engine,
    ):

        items = [
            make_item("support-1", SUPPORT),
            make_item("support-2", SUPPORT),
        ]

        result = engine.assess_claim(
            CLAIM,
            make_collection(items),
        )

        assert result.status == "supported"

        assert len(result.supporting_evidence_ids) == 2

        assert len(result.quotations) == 2

    def test_support_with_neutral_evidence(
        self,
        engine,
    ):

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("support-1", SUPPORT),
                make_item("neutral-1", NEUTRAL),
            ]),
        )

        assert result.status == "supported"

        assert len(result.quotations) == 1


# =========================================
# EVIDENCE ELIGIBILITY
# =========================================

class TestEvidenceEligibility:

    def test_empty_collection(
        self,
        engine,
        nli_engine,
    ):

        result = engine.assess_claim(
            CLAIM,
            make_collection([]),
        )

        assert result.status == "insufficient_evidence"

        nli_engine.classify.assert_not_called()

    def test_metadata_only_collection(
        self,
        engine,
        nli_engine,
    ):

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("metadata-1"),
            ]),
        )

        assert result.status == "insufficient_evidence"

        nli_engine.classify.assert_not_called()

    def test_metadata_rejected_by_engine(
        self,
        engine,
        ranker,
        nli_engine,
    ):

        collection = make_collection([
            make_item("metadata-1"),
        ])

        ranker.rank.side_effect = None

        ranker.rank.return_value = collection

        result = engine.assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == "unassessed"

        nli_engine.classify.assert_not_called()

    def test_oversized_evidence_skipped(
        self,
        engine,
        nli_engine,
    ):

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("long-1", "x" * 701),
            ]),
        )

        assert result.status == "unassessed"

        nli_engine.classify.assert_not_called()

    def test_short_evidence_skipped(
        self,
        engine,
        nli_engine,
    ):

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("short-1", "Short"),
            ]),
        )

        assert result.status == "unassessed"

        nli_engine.classify.assert_not_called()

    def test_maximum_quotation_length(
        self,
        engine,
    ):

        item = make_item(
            "boundary-1",
            "x" * 700,
        )

        assert engine.eligible_evidence(item) is True

    def test_minimum_quotation_length(
        self,
        engine,
    ):

        item = make_item(
            "boundary-2",
            "x" * 10,
        )

        assert engine.eligible_evidence(item) is True

    def test_oversized_and_valid_evidence(
        self,
        engine,
        nli_engine,
    ):

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("long-1", "x" * 701),
                make_item("support-1", SUPPORT),
            ]),
        )

        assert result.status == "supported"

        assert nli_engine.classify.call_count == 1

        assert "1 passage(s) were skipped" in (
            result.explanation
        )


# =========================================
# QUOTATION INTEGRITY
# =========================================

class TestQuotationIntegrity:

    def test_exact_supporting_quotation(
        self,
        engine,
    ):

        item = make_item(
            "quote-1",
            SUPPORT,
        )

        result = engine.assess_claim(
            CLAIM,
            make_collection([item]),
        )

        quote = result.quotations[0]

        assert quote.quote == item.text

        assert quote.evidence_id == item.evidence_id

        assert quote.relation == "supports"

    def test_exact_contradicting_quotation(
        self,
        engine,
    ):

        item = make_item(
            "quote-2",
            CONTRADICTION,
        )

        result = engine.assess_claim(
            CLAIM,
            make_collection([item]),
        )

        quote = result.quotations[0]

        assert quote.quote == item.text

        assert quote.relation == "contradicts"

    def test_original_evidence_not_modified(
        self,
        engine,
    ):

        collection = make_collection([
            make_item("original-1", SUPPORT),
        ])

        original = collection.model_dump(
            mode="json"
        )

        engine.assess_claim(
            CLAIM,
            collection,
        )

        assert collection.model_dump(
            mode="json"
        ) == original

    def test_correct_premise_hypothesis_order(
        self,
        engine,
        nli_engine,
    ):

        engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("order-1", CONTRADICTION),
            ]),
        )

        nli_engine.classify.assert_called_once_with(
            premise=CONTRADICTION,
            hypothesis=CLAIM,
        )


# =========================================
# FAILURE HANDLING
# =========================================

class TestFailureHandling:

    def test_ranking_failure(
        self,
        engine,
        ranker,
        nli_engine,
    ):

        ranker.rank.side_effect = EvidenceRankingError(
            "Ranking failed."
        )

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("failure-1", SUPPORT),
            ]),
        )

        assert result.status == "unassessed"

        nli_engine.classify.assert_not_called()

    @pytest.mark.parametrize(
        "error",
        [
            NLIModelError("Model unavailable."),
            NLIInferenceError("Inference failed."),
        ],
    )
    def test_model_failure(
        self,
        engine,
        nli_engine,
        error,
    ):

        nli_engine.classify.side_effect = error

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("failure-2", SUPPORT),
            ]),
        )

        assert result.status == "unassessed"

        assert result.quotations == []

    def test_invalid_sequence_skipped(
        self,
        engine,
        nli_engine,
    ):

        nli_engine.classify.side_effect = (
            NLIValidationError("Sequence too long.")
        )

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("sequence-1", SUPPORT),
            ]),
        )

        assert result.status == "unassessed"

    def test_partial_sequence_failure(
        self,
        engine,
        nli_engine,
    ):

        nli_engine.classify.side_effect = [
            NLIValidationError("Sequence too long."),
            prediction("entailment"),
        ]

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("sequence-1", NEUTRAL),
                make_item("sequence-2", SUPPORT),
            ]),
        )

        assert result.status == "supported"

        assert len(result.quotations) == 1

    def test_model_failure_discards_partial_result(
        self,
        engine,
        nli_engine,
    ):

        nli_engine.classify.side_effect = [
            prediction("entailment"),
            NLIInferenceError("Inference failed."),
        ]

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("failure-1", SUPPORT),
                make_item("failure-2", NEUTRAL),
            ]),
        )

        assert result.status == "unassessed"

        assert result.supporting_evidence_ids == []

        assert result.quotations == []


# =========================================
# CLAIM AND REPORT VALIDATION
# =========================================

class TestReportValidation:

    @pytest.mark.parametrize(
        "claim",
        ["", " ", None, 123, "x" * 1001],
    )
    def test_invalid_claim(self, engine, claim):

        with pytest.raises(ClaimAssessmentError):

            engine.assess_claim(
                claim,
                make_collection([]),
            )

    def test_invalid_collection(self, engine):

        with pytest.raises(ClaimAssessmentError):

            engine.assess_claim(
                CLAIM,
                {},
            )

    def test_complete_assessment_report(
        self,
        engine,
    ):

        collection = make_collection([
            make_item("report-1", SUPPORT),
        ])

        result = engine.assess(
            [CLAIM],
            collection,
        )

        assert isinstance(
            result,
            EvidenceAssessmentReport,
        )

        assert len(result.assessments) == 1

        assert result.assessments[0].status == (
            "supported"
        )

    def test_multiple_claims(self, engine):

        collection = make_collection([
            make_item("report-1", SUPPORT),
        ])

        result = engine.assess(
            [
                CLAIM,
                "AI supports cybersecurity.",
            ],
            collection,
        )

        assert len(result.assessments) == 2

    def test_independent_verification_disabled(
        self,
        engine,
    ):

        result = engine.assess(
            [CLAIM],
            make_collection([
                make_item("report-1", SUPPORT),
            ]),
        )

        assert result.independently_verified is False

        assert (
            result.assessments[0].independently_verified
            is False
        )

    def test_schema_round_trip(self, engine):

        result = engine.assess(
            [CLAIM],
            make_collection([
                make_item("report-1", SUPPORT),
            ]),
        )

        restored = (
            EvidenceAssessmentReport.model_validate_json(
                result.model_dump_json(),
                strict=True,
            )
        )

        assert restored == result

    def test_limitations_within_schema_budget(
        self,
        engine,
    ):

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("support-1", SUPPORT),
                make_item(
                    "contradiction-1",
                    CONTRADICTION,
                ),
                make_item("long-1", "x" * 701),
            ]),
        )

        assert len(result.limitations) <= 5

    def test_academic_abstract_limitation(
        self,
        engine,
    ):

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("abstract-1", SUPPORT),
            ]),
        )

        assert any(
            "abstracts" in limitation.lower()
            for limitation in result.limitations
        )

    def test_no_generative_fallback(
        self,
        engine,
    ):

        result = engine.assess_claim(
            CLAIM,
            make_collection([
                make_item("fallback-1", SUPPORT),
            ]),
        )

        assert any(
            "without generative" in limitation.lower()
            for limitation in result.limitations
        )

        assert not hasattr(engine, "llm_engine")
