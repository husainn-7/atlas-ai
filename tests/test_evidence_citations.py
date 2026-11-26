
from unittest.mock import Mock, patch

import pytest

from pydantic import ValidationError

from evidence.schemas import (
    ClaimAssessment,
    EvidenceQuotation,
    EvidenceAssessmentReport,
)

from evidence.adapters import LocalEvidenceAdapter

from evidence.citations import (
    CitationBuilder,
    CitationError,
)

from evidence.assessment import ClaimAssessmentEngine

from evidence.ranking import EvidenceRankingError

from evidence.cli import handle_verification

from tests.test_evidence_assessment import (
    make_item,
    make_collection,
    model_result,
    judgment,
    CLAIM,
    SUPPORT,
    QUESTION,
)

from tests.test_rag import (
    make_result as make_local_result,
)


# =========================================
# FIXTURES
# =========================================

@pytest.fixture
def item():

    return make_item(
        "citation-paper",
        SUPPORT,
    )


@pytest.fixture
def collection(item):

    return make_collection([item])


@pytest.fixture
def assessment(item):

    return ClaimAssessment(
        claim=CLAIM,

        status="supported",

        supporting_evidence_ids=[
            item.evidence_id,
        ],

        explanation="The excerpt supports the claim.",

        quotations=[
            EvidenceQuotation(
                evidence_id=item.evidence_id,

                relation="supports",

                quote=SUPPORT,
            ),
        ],
    )


@pytest.fixture
def report(collection, assessment):

    return EvidenceAssessmentReport(
        query=QUESTION,

        evidence=collection,

        assessments=[assessment],

        duration_seconds=0.1,
    )


@pytest.fixture
def collector(collection):

    instance = Mock()

    instance.collect.return_value = collection

    return instance


@pytest.fixture
def assessor(report):

    instance = Mock()

    instance.assess.return_value = report

    return instance


# =========================================
# QUOTATION VALIDATION
# =========================================

class TestEvidenceQuotations:

    def test_quote_retained(self, assessment):

        assert assessment.quotations[0].quote == (
            SUPPORT
        )

    def test_invalid_short_quote(self, item):

        with pytest.raises(ValidationError):

            EvidenceQuotation(
                evidence_id=item.evidence_id,
                relation="supports",
                quote="short",
            )

    def test_unknown_quotation_relation(self, item):

        with pytest.raises(ValidationError):

            EvidenceQuotation(
                evidence_id=item.evidence_id,
                relation="unknown",
                quote=SUPPORT,
            )

    def test_duplicate_quotations(
        self, assessment
    ):

        data = assessment.model_dump()

        data["quotations"] *= 2

        with pytest.raises(ValidationError):

            ClaimAssessment.model_validate(data)

    def test_relation_mismatch(
        self, assessment
    ):

        data = assessment.model_dump()

        data["quotations"][0]["relation"] = (
            "contradicts"
        )

        with pytest.raises(ValidationError):

            ClaimAssessment.model_validate(data)

    def test_fabricated_quote(
        self, report
    ):

        data = report.model_dump()

        data["assessments"][0][
            "quotations"
        ][0]["quote"] = (
            "Fabricated research evidence."
        )

        with pytest.raises(ValidationError):

            EvidenceAssessmentReport.model_validate(
                data
            )

    def test_report_serialisation(
        self, report
    ):

        restored = (
            EvidenceAssessmentReport.model_validate_json(
                report.model_dump_json()
            )
        )

        assert restored == report

    def test_assessor_retains_quote(
        self, collection
    ):

        ranker = Mock()

        ranker.rank.return_value = collection

        llm = Mock()

        llm.generate_structured.return_value = (
            model_result([
                judgment(
                    "E1",
                    "supports",
                    SUPPORT,
                ),
            ])
        )

        engine = ClaimAssessmentEngine(
            llm,
            ranker=ranker,
        )

        result = engine.assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == "supported"

        assert result.quotations[0].quote == SUPPORT

        assert result.quotations[0].evidence_id == (
            collection.items[0].evidence_id
        )

    def test_ranking_failure(
        self, collection
    ):

        ranker = Mock()

        ranker.rank.side_effect = (
            EvidenceRankingError("Test failure")
        )

        llm = Mock()

        result = ClaimAssessmentEngine(
            llm,
            ranker=ranker,
        ).assess_claim(
            CLAIM,
            collection,
        )

        assert result.status == "unassessed"

        assert result.quotations == []

        llm.generate_structured.assert_not_called()


# =========================================
# CITATION CONSTRUCTION
# =========================================

class TestCitationBuilder:

    def test_academic_citation(
        self, report, item
    ):

        citations = CitationBuilder().build(
            report
        )

        assert len(citations) == 1

        assert citations[0].number == 1

        assert citations[0].origin == "arxiv"

        assert citations[0].url == item.source.url

        assert item.source.title in (
            citations[0].reference_text
        )

    def test_local_citation(self):

        result = make_local_result(
            rank=1,
            score=0.8,
            text=SUPPORT,
        )

        item = LocalEvidenceAdapter().adapt(
            result
        )

        citation = CitationBuilder().build_citation(
            item,
            1,
        )

        assert citation.origin == (
            "local_document"
        )

        assert item.source.filename in (
            citation.reference_text
        )

        assert "page 1" in citation.reference_text

        assert "characters" in citation.reference_text

    def test_repeated_reference(
        self, report, assessment
    ):

        data = report.model_dump()

        data["assessments"].append(
            assessment.model_dump()
        )

        updated = (
            EvidenceAssessmentReport.model_validate(
                data
            )
        )

        citations = CitationBuilder().build(
            updated
        )

        assert len(citations) == 1

    def test_reference_markers(
        self, report, item
    ):

        builder = CitationBuilder()

        citations = builder.build(report)

        references = builder.reference_map(
            citations
        )

        assert builder.format_markers(
            [item.evidence_id],
            references,
        ) == "[1]"

    def test_metadata_citation_rejected(self):

        item = make_item("metadata-paper")

        with pytest.raises(CitationError):

            CitationBuilder().build_citation(
                item,
                1,
            )

    def test_unknown_reference(self):

        with pytest.raises(CitationError):

            CitationBuilder.format_markers(
                ["unknown"],
                {},
            )

    def test_invalid_report(self):

        with pytest.raises(CitationError):

            CitationBuilder().build({})

    def test_no_citations(
        self, collection
    ):

        report = EvidenceAssessmentReport(
            query=QUESTION,

            evidence=collection,

            assessments=[
                ClaimAssessment(
                    claim=CLAIM,

                    status="insufficient_evidence",

                    explanation="No supporting evidence.",
                ),
            ],

            duration_seconds=0.1,
        )

        assert CitationBuilder().build(
            report
        ) == []


# =========================================
# VERIFICATION CLI
# =========================================

class TestVerificationCLI:

    def test_local_verification(
        self,
        collector,
        assessor,
        capsys,
    ):

        with patch(
            "builtins.input",
            side_effect=[CLAIM, "1", "y"],
        ):

            handle_verification(
                Mock(),
                collector=collector,
                assessor=assessor,
            )

        output = capsys.readouterr().out

        assert "SUPPORTED" in output

        assert "VALIDATED EVIDENCE QUOTATIONS" in output

        assert SUPPORT in output

        assert "EVIDENCE REFERENCES" in output

        assert "Independent factual verification: No" in output

        collector.collect.assert_called_once()

        assessor.assess.assert_called_once()

        assert (
            collector.collect.call_args.kwargs[
                "include_academic"
            ] is False
        )

    @pytest.mark.parametrize(
        "choice, include_local",
        [
            ("2", False),
            ("3", True),
        ],
    )
    def test_external_verification(
        self,
        collector,
        assessor,
        choice,
        include_local,
    ):

        with patch(
            "builtins.input",
            side_effect=[
                CLAIM,
                choice,
                QUESTION,
                "y",
            ],
        ):

            handle_verification(
                Mock(),
                collector=collector,
                assessor=assessor,
            )

        kwargs = (
            collector.collect.call_args.kwargs
        )

        assert kwargs["include_academic"] is True

        assert kwargs["include_local"] is include_local

        assert kwargs["external_confirmed"] is True

    def test_external_search_cancelled(
        self,
        collector,
        assessor,
    ):

        with patch(
            "builtins.input",
            side_effect=[
                CLAIM, "2", QUESTION, "n",
            ],
        ):

            handle_verification(
                Mock(),
                collector=collector,
                assessor=assessor,
            )

        collector.collect.assert_not_called()

        assessor.assess.assert_not_called()

    def test_empty_claim(
        self,
        collector,
        assessor,
    ):

        with patch(
            "builtins.input",
            return_value="",
        ):

            handle_verification(
                Mock(),
                collector=collector,
                assessor=assessor,
            )

        collector.collect.assert_not_called()

    def test_invalid_selection(
        self,
        collector,
        assessor,
    ):

        with patch(
            "builtins.input",
            side_effect=[CLAIM, "9"],
        ):

            handle_verification(
                Mock(),
                collector=collector,
                assessor=assessor,
            )

        collector.collect.assert_not_called()

    def test_invalid_external_query(
        self,
        collector,
        assessor,
    ):

        with patch(
            "builtins.input",
            side_effect=[CLAIM, "2", "A" * 501],
        ):

            handle_verification(
                Mock(),
                collector=collector,
                assessor=assessor,
            )

        collector.collect.assert_not_called()

    def test_default_confirmation(
        self,
        collector,
        assessor,
    ):

        with patch(
            "builtins.input",
            side_effect=[CLAIM, "", ""],
        ):

            handle_verification(
                Mock(),
                collector=collector,
                assessor=assessor,
            )

        collector.collect.assert_not_called()

    def test_interrupted_assessment(
        self,
        collector,
        assessor,
        capsys,
    ):

        with patch(
            "builtins.input",
            side_effect=KeyboardInterrupt,
        ):

            handle_verification(
                Mock(),
                collector=collector,
                assessor=assessor,
            )

        assert "interrupted" in (
            capsys.readouterr().out
        )

        collector.collect.assert_not_called()
