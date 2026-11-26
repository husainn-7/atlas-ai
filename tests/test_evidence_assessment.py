
from unittest.mock import Mock

import numpy as np

import pytest

from evidence.schemas import EvidenceCollection

from evidence.adapters import AcademicEvidenceAdapter

from evidence.ranking import (
    EvidenceRanker,
    EvidenceRankingError,
)

from evidence.assessment import (
    ClaimAssessmentEngine,
    ClaimAssessmentError,
    AssessmentDraft,
)

from core.llm import LLMGenerationError

from tests.test_academic_search import make_source


QUESTION = "AI cybersecurity research"

CLAIM = "AI can detect network anomalies."

SUPPORT = "AI can detect network anomalies."

CONTRADICTION = (
    "AI cannot detect network anomalies."
)


# =========================================
# FIXTURES
# =========================================

def make_item(
    identifier,
    abstract=None,
):

    source = make_source(
        provider="arxiv",

        provider_id=identifier,

        abstract=abstract,
    )

    return AcademicEvidenceAdapter().adapt(
        source
    )


def make_collection(items):

    return EvidenceCollection(
        query=QUESTION,

        items=items,

        total_evidence=len(items),

        duration_seconds=0.01,
    )


@pytest.fixture
def collection():

    return make_collection([
        make_item("paper-1", SUPPORT),

        make_item("paper-2", CONTRADICTION),

        make_item("paper-3"),
    ])


@pytest.fixture
def embedding_engine():

    engine = Mock()

    engine.embed_query.return_value = (
        np.array(
            [[1.0, 0.0]],
            dtype=np.float32,
        )
    )

    engine.embed_texts.return_value = (
        np.array(
            [
                [0.8, 0.6],
                [1.0, 0.0],
            ],
            dtype=np.float32,
        ),
        None,
    )

    return engine


@pytest.fixture
def ranker(embedding_engine):

    return EvidenceRanker(
        embedding_engine=embedding_engine
    )


@pytest.fixture
def llm_engine():

    return Mock()


@pytest.fixture
def assessment_engine(
    llm_engine,
    ranker,
):

    return ClaimAssessmentEngine(
        llm_engine=llm_engine,

        ranker=ranker,
    )


def model_result(judgments):

    return {
        "data": {
            "judgments": judgments,

            "explanation": (
                "Assessment of supplied excerpts."
            ),
        }
    }


def judgment(
    reference,
    relation,
    quote="",
):

    return {
        "reference": reference,

        "relation": relation,

        "quote": quote,
    }


# =========================================
# EVIDENCE RANKING
# =========================================

class TestEvidenceRanking:

    def test_ranked_evidence(
        self, ranker, collection
    ):

        result = ranker.rank(
            collection,
            query=CLAIM,
        )

        assert result.total_evidence == 2

        assert result.items[0].text == (
            CONTRADICTION
        )

        assert result.items[0].relevance_score == (
            pytest.approx(1.0)
        )

        assert result.items[1].relevance_score == (
            pytest.approx(0.8)
        )

    def test_metadata_excluded(
        self, ranker, collection
    ):

        result = ranker.rank(collection)

        assert all(
            item.content_type == "abstract"
            for item in result.items
        )

        assert any(
            "metadata-only" in warning
            for warning in result.warnings
        )

    def test_minimum_score(
        self, ranker, collection
    ):

        result = ranker.rank(
            collection,
            minimum_score=0.9,
        )

        assert result.total_evidence == 1

    def test_top_k(
        self, ranker, collection
    ):

        result = ranker.rank(
            collection,
            top_k=1,
        )

        assert result.total_evidence == 1

    def test_original_collection_unchanged(
        self, ranker, collection
    ):

        ranker.rank(collection)

        assert all(
            item.relevance_score is None
            for item in collection.items
        )

    def test_empty_collection(
        self, ranker, embedding_engine
    ):

        result = ranker.rank(
            make_collection([])
        )

        assert result.total_evidence == 0

        embedding_engine.embed_query.assert_not_called()

    def test_metadata_only(
        self, ranker, embedding_engine
    ):

        result = ranker.rank(
            make_collection([
                make_item("metadata-paper"),
            ])
        )

        assert result.total_evidence == 0

        embedding_engine.embed_texts.assert_not_called()

    def test_non_finite_embeddings(
        self,
        ranker,
        embedding_engine,
        collection,
    ):

        embedding_engine.embed_texts.return_value = (
            np.array([
                [np.nan, 0.0],
                [1.0, 0.0],
            ]),
            None,
        )

        with pytest.raises(
            EvidenceRankingError
        ):

            ranker.rank(collection)

    def test_zero_vector(
        self,
        ranker,
        embedding_engine,
        collection,
    ):

        embedding_engine.embed_texts.return_value = (
            np.array([
                [0.0, 0.0],
                [1.0, 0.0],
            ]),
            None,
        )

        with pytest.raises(
            EvidenceRankingError
        ):

            ranker.rank(collection)

    def test_invalid_dimensions(
        self,
        ranker,
        embedding_engine,
        collection,
    ):

        embedding_engine.embed_texts.return_value = (
            np.array([[1.0, 0.0]]),
            None,
        )

        with pytest.raises(
            EvidenceRankingError
        ):

            ranker.rank(collection)

    @pytest.mark.parametrize(
        "top_k",
        [0, -1, 21, True, 1.5],
    )
    def test_invalid_top_k(
        self, ranker, collection, top_k
    ):

        with pytest.raises(
            EvidenceRankingError
        ):

            ranker.rank(
                collection,
                top_k=top_k,
            )

    @pytest.mark.parametrize(
        "score",
        [-1.1, 1.1, float("nan"), True],
    )
    def test_invalid_score(
        self, ranker, collection, score
    ):

        with pytest.raises(
            EvidenceRankingError
        ):

            ranker.rank(
                collection,
                minimum_score=score,
            )


# =========================================
# CLAIM ASSESSMENT
# =========================================

class TestClaimAssessment:

    def test_supported_claim(
        self,
        assessment_engine,
        llm_engine,
        collection,
    ):

        llm_engine.generate_structured.return_value = (
            model_result([
                judgment("E1", "unclear"),

                judgment(
                    "E2",
                    "supports",
                    SUPPORT,
                ),
            ])
        )

        result = assessment_engine.assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == "supported"

        assert result.supporting_evidence_ids == [
            collection.items[0].evidence_id
        ]

        assert not result.independently_verified

    def test_contradicted_claim(
        self,
        assessment_engine,
        llm_engine,
        collection,
    ):

        llm_engine.generate_structured.return_value = (
            model_result([
                judgment(
                    "E1",
                    "contradicts",
                    CONTRADICTION,
                ),

                judgment("E2", "unclear"),
            ])
        )

        result = assessment_engine.assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == "contradicted"

        assert result.contradicting_evidence_ids == [
            collection.items[1].evidence_id
        ]

    def test_conflicting_evidence(
        self,
        assessment_engine,
        llm_engine,
        collection,
    ):

        llm_engine.generate_structured.return_value = (
            model_result([
                judgment(
                    "E1",
                    "contradicts",
                    CONTRADICTION,
                ),

                judgment(
                    "E2",
                    "supports",
                    SUPPORT,
                ),
            ])
        )

        result = assessment_engine.assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == (
            "partially_supported"
        )

        assert len(
            result.supporting_evidence_ids
        ) == 1

        assert len(
            result.contradicting_evidence_ids
        ) == 1

    def test_inconclusive_evidence(
        self,
        assessment_engine,
        llm_engine,
        collection,
    ):

        llm_engine.generate_structured.return_value = (
            model_result([
                judgment("E1", "unclear"),

                judgment("E2", "irrelevant"),
            ])
        )

        result = assessment_engine.assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == (
            "insufficient_evidence"
        )

    def test_empty_evidence_skips_inference(
        self,
        assessment_engine,
        llm_engine,
    ):

        result = assessment_engine.assess_claim(
            CLAIM,

            make_collection([]),
        )

        assert result.status == (
            "insufficient_evidence"
        )

        llm_engine.generate_structured.assert_not_called()

    def test_metadata_skips_inference(
        self,
        assessment_engine,
        llm_engine,
    ):

        result = assessment_engine.assess_claim(
            CLAIM,

            make_collection([
                make_item("metadata-only"),
            ]),
        )

        assert result.status == (
            "insufficient_evidence"
        )

        llm_engine.generate_structured.assert_not_called()

    def test_fabricated_quotation(
        self,
        assessment_engine,
        llm_engine,
        collection,
    ):

        llm_engine.generate_structured.return_value = (
            model_result([
                judgment("E1", "unclear"),

                judgment(
                    "E2",
                    "supports",
                    "Invented scientific finding.",
                ),
            ])
        )

        result = assessment_engine.assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == "unassessed"

        assert result.supporting_evidence_ids == []

    def test_unknown_reference(
        self,
        assessment_engine,
        llm_engine,
        collection,
    ):

        llm_engine.generate_structured.return_value = (
            model_result([
                judgment("E9", "unclear"),

                judgment("E2", "unclear"),
            ])
        )

        result = assessment_engine.assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == "unassessed"

    def test_duplicate_reference(
        self,
        assessment_engine,
        llm_engine,
        collection,
    ):

        llm_engine.generate_structured.return_value = (
            model_result([
                judgment("E1", "unclear"),

                judgment("E1", "unclear"),
            ])
        )

        result = assessment_engine.assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == "unassessed"

    def test_missing_judgment(
        self,
        assessment_engine,
        llm_engine,
        collection,
    ):

        llm_engine.generate_structured.return_value = (
            model_result([
                judgment("E1", "unclear"),
            ])
        )

        result = assessment_engine.assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == "unassessed"

    def test_invalid_model_output(
        self,
        assessment_engine,
        llm_engine,
        collection,
    ):

        llm_engine.generate_structured.return_value = {
            "data": {},
        }

        result = assessment_engine.assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == "unassessed"

    def test_generation_failure(
        self,
        assessment_engine,
        llm_engine,
        collection,
    ):

        llm_engine.generate_structured.side_effect = (
            LLMGenerationError(
                "Generation failed."
            )
        )

        result = assessment_engine.assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == "unassessed"

    def test_complete_report(
        self,
        assessment_engine,
        llm_engine,
        collection,
    ):

        llm_engine.generate_structured.return_value = (
            model_result([
                judgment("E1", "unclear"),

                judgment(
                    "E2",
                    "supports",
                    SUPPORT,
                ),
            ])
        )

        result = assessment_engine.assess(
            [CLAIM],
            collection,
        )

        assert len(result.assessments) == 1

        assert result.query == QUESTION

        assert result.evidence.total_evidence == 3

        assert not result.independently_verified

    def test_compact_generation_budget(
        self,
        assessment_engine,
        llm_engine,
        collection,
    ):

        llm_engine.generate_structured.return_value = (
            model_result([
                judgment("E1", "unclear"),

                judgment("E2", "unclear"),
            ])
        )

        assessment_engine.assess_claim(
            CLAIM,
            collection,
        )

        kwargs = (
            llm_engine.generate_structured
            .call_args.kwargs
        )

        assert kwargs["max_tokens"] == 384

        assert kwargs["schema"] is AssessmentDraft

    @pytest.mark.parametrize(
        "claim",
        ["", "   ", None, 123, "A" * 1001],
    )
    def test_invalid_claim(
        self,
        assessment_engine,
        collection,
        claim,
    ):

        with pytest.raises(
            ClaimAssessmentError
        ):

            assessment_engine.assess_claim(
                claim,
                collection,
            )

    @pytest.mark.parametrize(
        "claims",
        [[], None, "invalid", ["claim"] * 11],
    )
    def test_invalid_claim_collection(
        self,
        assessment_engine,
        collection,
        claims,
    ):

        with pytest.raises(
            ClaimAssessmentError
        ):

            assessment_engine.assess(
                claims,
                collection,
            )
