
from unittest.mock import Mock

import pytest

from pydantic import ValidationError

from evidence.schemas import (
    EvidenceCollection,
    ClaimAssessment,
    EvidenceAssessmentReport,
)

from evidence.adapters import (
    LocalEvidenceAdapter,
    AcademicEvidenceAdapter,
    EvidenceAdapterError,
    create_evidence_id,
)

from evidence.collector import (
    EvidenceCollector,
    EvidenceCollectionError,
)

from research.schemas import (
    ResearchSearchResponse,
)

from retrieval.search import RetrievalError

from tests.test_rag import (
    make_result as make_local_result,
    make_response as make_local_response,
)

from tests.test_academic_search import (
    make_source,
    make_result as make_provider_result,
)


QUESTION = "AI cybersecurity research"


# =========================================
# FIXTURES
# =========================================

@pytest.fixture
def local_result():

    return make_local_result(
        rank=1,
        score=0.8,
        text="AI detects unusual network activity.",
    )


@pytest.fixture
def academic_source():

    return make_source(
        provider="arxiv",

        provider_id="2401.12345v1",

        arxiv_id="2401.12345v1",

        abstract="Machine learning detects anomalies.",
    )


@pytest.fixture
def local_retriever(local_result):

    retriever = Mock()

    retriever.load_index.return_value = True

    retriever.is_index_current.return_value = True

    retriever.vector_store.is_empty = False

    response = make_local_response([
        local_result,
    ])

    retriever.search.return_value = (
        response.model_copy(
            update={"query": QUESTION}
        )
    )

    return retriever


@pytest.fixture
def academic_engine(academic_source):

    engine = Mock()

    engine.search.return_value = (
        ResearchSearchResponse(
            query=QUESTION,

            sources=[academic_source],

            provider_results=[
                make_provider_result(
                    "arxiv",
                    [academic_source],
                    query=QUESTION,
                ),
            ],

            total_sources=1,

            duplicates_removed=0,

            duration_seconds=0.1,

            status="success",
        )
    )

    return engine


@pytest.fixture
def collector(
    local_retriever,
    academic_engine,
):

    return EvidenceCollector(
        local_retriever=local_retriever,

        academic_engine=academic_engine,
    )


# =========================================
# LOCAL ADAPTER TESTS
# =========================================

class TestLocalAdapter:

    def test_adapt_passage(self, local_result):

        item = LocalEvidenceAdapter().adapt(
            local_result
        )

        assert item.content_type == (
            "document_passage"
        )

        assert item.source.origin == (
            "local_document"
        )

        assert item.text == local_result.text

    def test_source_identifier(self, local_result):

        item = LocalEvidenceAdapter().adapt(
            local_result
        )

        assert item.source.source_id == (
            local_result.source.document_id
        )

        assert item.evidence_id == (
            local_result.source.chunk_id
        )

    def test_source_offsets(self, local_result):

        item = LocalEvidenceAdapter().adapt(
            local_result
        )

        assert item.start_character == (
            local_result.source.start_character
        )

        assert item.end_character == (
            local_result.source.end_character
        )

        assert item.page_number == 1

    def test_relevance_preserved(self, local_result):

        item = LocalEvidenceAdapter().adapt(
            local_result
        )

        assert item.relevance_score == 0.8

    def test_invalid_result(self):

        with pytest.raises(
            EvidenceAdapterError
        ):

            LocalEvidenceAdapter().adapt({})

    def test_empty_response(self):

        items = LocalEvidenceAdapter().adapt_response(
            make_local_response([])
        )

        assert items == []


# =========================================
# ACADEMIC ADAPTER TESTS
# =========================================

class TestAcademicAdapter:

    def test_abstract(self, academic_source):

        item = AcademicEvidenceAdapter().adapt(
            academic_source
        )

        assert item.content_type == "abstract"

        assert item.text == academic_source.abstract

    def test_missing_abstract(self):

        source = make_source(
            provider="crossref",

            provider_id="10.1234/example",

            doi="10.1234/example",
        )

        item = AcademicEvidenceAdapter().adapt(
            source
        )

        assert item.content_type == (
            "bibliographic_metadata"
        )

        assert source.title in item.text

        assert source.doi in item.text

    def test_source_provenance(
        self, academic_source
    ):

        item = AcademicEvidenceAdapter().adapt(
            academic_source
        )

        assert item.source.source_id == (
            academic_source.source_id
        )

        assert item.source.url == (
            academic_source.url
        )

        assert item.source.arxiv_id == (
            academic_source.arxiv_id
        )

    def test_no_local_offsets(
        self, academic_source
    ):

        item = AcademicEvidenceAdapter().adapt(
            academic_source
        )

        assert item.page_number is None

        assert item.chunk_id is None

        assert item.start_character is None

        assert item.end_character is None

    def test_unranked_academic_evidence(
        self, academic_source
    ):

        item = AcademicEvidenceAdapter().adapt(
            academic_source
        )

        assert item.relevance_score is None

    def test_deterministic_identifier(
        self, academic_source
    ):

        adapter = AcademicEvidenceAdapter()

        first = adapter.adapt(
            academic_source
        )

        second = adapter.adapt(
            academic_source
        )

        assert first.evidence_id == (
            second.evidence_id
        )

    def test_changed_content_identifier(
        self, academic_source
    ):

        adapter = AcademicEvidenceAdapter()

        first = adapter.adapt(
            academic_source
        )

        updated = academic_source.model_copy(
            update={
                "abstract": "Updated research findings."
            }
        )

        second = adapter.adapt(updated)

        assert first.evidence_id != (
            second.evidence_id
        )

    def test_invalid_source(self):

        with pytest.raises(
            EvidenceAdapterError
        ):

            AcademicEvidenceAdapter().adapt(None)


# =========================================
# EVIDENCE COLLECTION TESTS
# =========================================

class TestEvidenceCollector:

    def test_local_only(
        self, collector, academic_engine
    ):

        result = collector.collect(
            QUESTION
        )

        assert result.total_evidence == 1

        assert result.items[0].source.origin == (
            "local_document"
        )

        academic_engine.search.assert_not_called()

    def test_academic_only(
        self, collector, local_retriever
    ):

        result = collector.collect(
            QUESTION,

            include_local=False,

            include_academic=True,

            external_confirmed=True,

            providers=["arxiv"],
        )

        assert result.total_evidence == 1

        assert result.items[0].source.origin == (
            "arxiv"
        )

        local_retriever.search.assert_not_called()

    def test_combined_evidence(self, collector):

        result = collector.collect(
            QUESTION,

            include_academic=True,

            external_confirmed=True,

            providers=["arxiv"],
        )

        assert result.total_evidence == 2

        assert {
            item.source.origin
            for item in result.items
        } == {
            "local_document",
            "arxiv",
        }

    def test_external_confirmation(
        self,
        collector,
        academic_engine,
        local_retriever,
    ):

        with pytest.raises(
            EvidenceCollectionError
        ):

            collector.collect(
                QUESTION,
                include_academic=True,
            )

        academic_engine.search.assert_not_called()

        local_retriever.search.assert_not_called()

    def test_confirmation_forwarded(
        self, collector, academic_engine
    ):

        collector.collect(
            QUESTION,

            include_academic=True,

            external_confirmed=True,

            providers=["arxiv"],
        )

        assert (
            academic_engine.search.call_args
            .kwargs["confirmed"]
        ) is True

    def test_missing_local_index(
        self, collector, local_retriever
    ):

        local_retriever.load_index.return_value = (
            False
        )

        result = collector.collect(
            QUESTION
        )

        assert result.total_evidence == 0

        assert any(
            "No persistent" in warning
            for warning in result.warnings
        )

    def test_stale_index(
        self, collector, local_retriever
    ):

        local_retriever.is_index_current.return_value = (
            False
        )

        result = collector.collect(
            QUESTION
        )

        assert result.total_evidence == 0

        assert any(
            "stale" in warning
            for warning in result.warnings
        )

    def test_empty_index(
        self, collector, local_retriever
    ):

        local_retriever.vector_store.is_empty = True

        result = collector.collect(
            QUESTION
        )

        assert result.total_evidence == 0

    def test_local_failure_academic_success(
        self, collector, local_retriever
    ):

        local_retriever.search.side_effect = (
            RetrievalError("Test retrieval failure")
        )

        result = collector.collect(
            QUESTION,

            include_academic=True,

            external_confirmed=True,

            providers=["arxiv"],
        )

        assert result.total_evidence == 1

        assert result.items[0].source.origin == (
            "arxiv"
        )

        assert any(
            "Test retrieval failure" in warning
            for warning in result.warnings
        )

    def test_no_evidence_selection(self, collector):

        with pytest.raises(
            EvidenceCollectionError
        ):

            collector.collect(
                QUESTION,

                include_local=False,

                include_academic=False,
            )

    @pytest.mark.parametrize(
        "query",
        ["", "   ", None, 123, "A" * 4001],
    )
    def test_invalid_query(
        self, collector, query
    ):

        with pytest.raises(
            EvidenceCollectionError
        ):

            collector.collect(query)

    @pytest.mark.parametrize(
        "limit",
        [0, -1, 21, True, 1.5],
    )
    def test_invalid_result_limit(
        self, collector, limit
    ):

        with pytest.raises(
            EvidenceCollectionError
        ):

            collector.collect(
                QUESTION,
                local_top_k=limit,
            )

    def test_no_independent_verification(
        self, collector
    ):

        result = collector.collect(
            QUESTION
        )

        assert not result.independently_verified

        assert all(
            not item.source.independently_verified
            for item in result.items
        )

    def test_evidence_deduplication(
        self, local_result
    ):

        item = LocalEvidenceAdapter().adapt(
            local_result
        )

        items = EvidenceCollector.deduplicate([
            item,
            item,
        ])

        assert len(items) == 1

    def test_invalid_academic_configuration(
        self, collector
    ):

        with pytest.raises(
            EvidenceCollectionError
        ):

            collector.collect(
                QUESTION,

                include_academic=True,

                external_confirmed=True,

                providers=[],
            )


# =========================================
# EVIDENCE SCHEMA VALIDATION
# =========================================

class TestEvidenceSchemas:

    def test_collection_count_mismatch(self):

        with pytest.raises(ValidationError):

            EvidenceCollection(
                query=QUESTION,

                items=[],

                total_evidence=1,

                duration_seconds=0.1,
            )

    def test_duplicate_evidence(self, local_result):

        item = LocalEvidenceAdapter().adapt(
            local_result
        )

        with pytest.raises(ValidationError):

            EvidenceCollection(
                query=QUESTION,

                items=[item, item],

                total_evidence=2,

                duration_seconds=0.1,
            )

    def test_supported_claim_requires_evidence(self):

        with pytest.raises(ValidationError):

            ClaimAssessment(
                claim="AI detects anomalies.",

                status="supported",

                explanation="Example assessment.",
            )

    def test_contradicted_claim_requires_evidence(
        self
    ):

        with pytest.raises(ValidationError):

            ClaimAssessment(
                claim="AI detects anomalies.",

                status="contradicted",

                explanation="Example assessment.",
            )

    def test_unknown_evidence_reference(self):

        collection = EvidenceCollection(
            query=QUESTION,

            items=[],

            total_evidence=0,

            duration_seconds=0.1,
        )

        assessment = ClaimAssessment(
            claim="AI detects anomalies.",

            status="supported",

            supporting_evidence_ids=["a" * 64],

            explanation="Example assessment.",
        )

        with pytest.raises(ValidationError):

            EvidenceAssessmentReport(
                query=QUESTION,

                evidence=collection,

                assessments=[assessment],

                duration_seconds=0.1,
            )

    def test_metadata_cannot_support_claim(self):

        source = make_source(
            abstract=None
        )

        item = AcademicEvidenceAdapter().adapt(
            source
        )

        collection = EvidenceCollection(
            query=QUESTION,

            items=[item],

            total_evidence=1,

            duration_seconds=0.1,
        )

        assessment = ClaimAssessment(
            claim="AI detects anomalies.",

            status="supported",

            supporting_evidence_ids=[
                item.evidence_id,
            ],

            explanation="Example assessment.",
        )

        with pytest.raises(ValidationError):

            EvidenceAssessmentReport(
                query=QUESTION,

                evidence=collection,

                assessments=[assessment],

                duration_seconds=0.1,
            )
