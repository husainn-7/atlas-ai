
"""Backend NLI integration tests for ATLAS AI."""

from threading import Lock
from unittest.mock import Mock

import pytest

from pydantic import ValidationError

from backend.data_schemas import EvidenceAPIRequest

from backend.data_service import DataService

from backend.research_service import (
    ResearchServiceError,
    ResearchBusyError,
)

from tests.test_evidence_assessment import (
    make_item,
    make_collection,
    CLAIM,
    SUPPORT,
)


# =========================================
# FIXTURES
# =========================================

@pytest.fixture
def research_service():

    service = Mock()

    service._inference_lock = Lock()

    return service


@pytest.fixture
def service(research_service):

    return DataService(
        research_service=research_service
    )


@pytest.fixture
def components(monkeypatch, service):

    retriever = Mock()

    service._retriever = retriever

    collection = make_collection([
        make_item("backend-nli-1", SUPPORT)
    ])

    collector = Mock()

    collector.collect.return_value = collection

    collector_class = Mock(
        return_value=collector
    )

    ranker = Mock()

    ranker_class = Mock(
        return_value=ranker
    )

    report = Mock()

    report.model_dump.return_value = {
        "query": collection.query,
        "independently_verified": False,
    }

    hybrid = Mock()

    hybrid.assess.return_value = report

    hybrid_class = Mock(
        return_value=hybrid
    )

    llm = Mock()

    llm.assess.return_value = report

    llm_class = Mock(
        return_value=llm
    )

    monkeypatch.setattr(
        "backend.data_service.EvidenceCollector",
        collector_class,
    )

    monkeypatch.setattr(
        "backend.data_service.EvidenceRanker",
        ranker_class,
    )

    monkeypatch.setattr(
        "backend.data_service.HybridAssessmentEngine",
        hybrid_class,
    )

    monkeypatch.setattr(
        "backend.data_service.ClaimAssessmentEngine",
        llm_class,
    )

    return {
        "collection": collection,
        "collector": collector,
        "collector_class": collector_class,
        "ranker": ranker,
        "ranker_class": ranker_class,
        "hybrid": hybrid,
        "hybrid_class": hybrid_class,
        "llm": llm,
        "llm_class": llm_class,
        "retriever": retriever,
        "report": report,
    }


def request(**kwargs):

    parameters = {
        "claim": CLAIM,
        "confirmed": True,
    }

    parameters.update(kwargs)

    return EvidenceAPIRequest(
        **parameters
    )


# =========================================
# REQUEST SCHEMA
# =========================================

class TestRequestSchema:

    def test_legacy_default(self):

        assert request().assessment_method == "llm"

    @pytest.mark.parametrize(
        "method",
        ["llm", "nli"],
    )
    def test_supported_methods(self, method):

        result = request(
            assessment_method=method
        )

        assert result.assessment_method == method

    @pytest.mark.parametrize(
        "method",
        ["invalid", "", None, True, 123, "NLI"],
    )
    def test_invalid_method(self, method):

        with pytest.raises(ValidationError):

            request(
                assessment_method=method
            )

    def test_default_model_preserved(self):

        assert request().model == "light"

    def test_external_query_validation(self):

        with pytest.raises(ValidationError):

            request(
                claim="x",
                source="academic",
                assessment_method="nli",
            )


# =========================================
# NLI ENGINE CACHING
# =========================================

class TestCaching:

    def test_initial_engine_not_created(self, service):

        assert service._nli_engine is None

    def test_lazy_engine_creation(self, service):

        engine = service.get_nli_engine()

        assert engine is not None

        assert engine.is_loaded is False

    def test_engine_reused(self, service):

        first = service.get_nli_engine()

        second = service.get_nli_engine()

        assert first is second

    def test_service_instances_are_isolated(
        self,
        research_service,
    ):

        first = DataService(
            research_service=research_service
        )

        second = DataService(
            research_service=research_service
        )

        assert (
            first.get_nli_engine()
            is not second.get_nli_engine()
        )


# =========================================
# ASSESSMENT METHOD SELECTION
# =========================================

class TestAssessmentSelection:

    def test_legacy_llm_method(
        self,
        service,
        components,
        research_service,
    ):

        service.assess_evidence(
            request()
        )

        components["llm_class"].assert_called_once()

        components["hybrid_class"].assert_not_called()

        research_service.get_engine.assert_called_once_with(
            "light"
        )

        assert service._nli_engine is None

    def test_explicit_llm_method(
        self,
        service,
        components,
    ):

        service.assess_evidence(
            request(assessment_method="llm")
        )

        components["llm_class"].assert_called_once()

        components["hybrid_class"].assert_not_called()

    def test_nli_method(
        self,
        service,
        components,
        research_service,
    ):

        result = service.assess_evidence(
            request(assessment_method="nli")
        )

        components["hybrid_class"].assert_called_once_with(
            nli_engine=service.get_nli_engine(),
            ranker=components["ranker"],
        )

        components["llm_class"].assert_not_called()

        research_service.get_engine.assert_not_called()

        assert result["independently_verified"] is False

    def test_correct_claim_and_collection(
        self,
        service,
        components,
    ):

        service.assess_evidence(
            request(assessment_method="nli")
        )

        components["hybrid"].assess.assert_called_once_with(
            [CLAIM],
            components["collection"],
        )

    def test_cached_engine_across_requests(
        self,
        service,
        components,
    ):

        service.assess_evidence(
            request(assessment_method="nli")
        )

        first = service._nli_engine

        service.assess_evidence(
            request(assessment_method="nli")
        )

        assert service._nli_engine is first

        assert (
            components["hybrid_class"].call_count
            == 2
        )

    def test_report_serialisation(
        self,
        service,
        components,
    ):

        service.assess_evidence(
            request(assessment_method="nli")
        )

        components["report"].model_dump.assert_called_once_with(
            mode="json"
        )

    def test_no_automatic_llm_fallback(
        self,
        service,
        components,
        research_service,
    ):

        components["report"].model_dump.return_value = {
            "assessments": [
                {"status": "unassessed"}
            ]
        }

        result = service.assess_evidence(
            request(assessment_method="nli")
        )

        assert (
            result["assessments"][0]["status"]
            == "unassessed"
        )

        components["llm_class"].assert_not_called()

        research_service.get_engine.assert_not_called()


# =========================================
# CONFIRMATION AND SECURITY
# =========================================

class TestConfirmation:

    @pytest.mark.parametrize(
        "method",
        ["llm", "nli"],
    )
    def test_confirmation_required(
        self,
        service,
        components,
        method,
    ):

        with pytest.raises(ResearchServiceError):

            service.assess_evidence(
                request(
                    assessment_method=method,
                    confirmed=False,
                )
            )

        components["collector_class"].assert_not_called()

    @pytest.mark.parametrize(
        "source",
        ["academic", "combined"],
    )
    def test_external_confirmation_required(
        self,
        service,
        components,
        source,
    ):

        with pytest.raises(ResearchServiceError):

            service.assess_evidence(
                request(
                    assessment_method="nli",
                    source=source,
                    external_confirmed=False,
                )
            )

        components["collector_class"].assert_not_called()

    def test_local_request_does_not_enable_external_search(
        self,
        service,
        components,
    ):

        service.assess_evidence(
            request(assessment_method="nli")
        )

        arguments = (
            components["collector"]
            .collect.call_args.kwargs
        )

        assert arguments["include_local"] is True

        assert arguments["include_academic"] is False

    def test_confirmed_academic_request(
        self,
        service,
        components,
    ):

        service.assess_evidence(
            request(
                assessment_method="nli",
                source="academic",
                external_confirmed=True,
                academic_query="AI anomaly detection",
            )
        )

        call = components["collector"].collect.call_args

        assert call.args[0] == "AI anomaly detection"

        assert call.kwargs["include_local"] is False

        assert call.kwargs["include_academic"] is True

        assert call.kwargs["external_confirmed"] is True


# =========================================
# CONCURRENCY
# =========================================

class TestConcurrency:

    def test_busy_operation_rejected(
        self,
        service,
        components,
        research_service,
    ):

        lock = research_service._inference_lock

        lock.acquire()

        try:

            with pytest.raises(ResearchBusyError):

                service.assess_evidence(
                    request(assessment_method="nli")
                )

            components[
                "collector_class"
            ].assert_not_called()

        finally:

            lock.release()

    def test_lock_released_after_success(
        self,
        service,
        components,
        research_service,
    ):

        service.assess_evidence(
            request(assessment_method="nli")
        )

        assert not (
            research_service._inference_lock.locked()
        )

    def test_lock_released_after_failure(
        self,
        service,
        components,
        research_service,
    ):

        components["hybrid"].assess.side_effect = (
            RuntimeError("Simulated assessment failure.")
        )

        with pytest.raises(RuntimeError):

            service.assess_evidence(
                request(assessment_method="nli")
            )

        assert not (
            research_service._inference_lock.locked()
        )
