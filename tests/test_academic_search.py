
from unittest.mock import Mock

import pytest

from research.schemas import (
    ResearchSource,
    ResearchSearchRequest,
    ProviderSearchResult,
)

from research.normalisation import (
    create_source_id,
)

from research.deduplication import (
    SourceDeduplicator,
    DeduplicationError,
)

from research.search import (
    AcademicSearchEngine,
    AcademicSearchError,
)

from research.client import (
    ResearchConnectionError,
)


QUESTION = "Artificial intelligence cybersecurity"


# =========================================
# TEST FIXTURES
# =========================================

def make_source(
    provider="arxiv",
    provider_id="2401.12345v1",
    doi=None,
    arxiv_id=None,
    abstract=None,
    title="Example academic paper",
):

    return ResearchSource(
        source_id=create_source_id(
            provider,
            provider_id,
        ),

        provider=provider,

        provider_id=provider_id,

        title=title,

        doi=doi,

        arxiv_id=arxiv_id,

        abstract=abstract,

        url="https://example.org/paper",

        retrieved_at="2026-01-01T00:00:00Z",
    )


def make_result(
    provider,
    sources=None,
    status="success",
    query=QUESTION,
):

    sources = sources or []

    return ProviderSearchResult(
        provider=provider,

        query=query,

        status=status,

        sources=sources,

        retrieved_count=len(sources),

        duration_seconds=0.01,

        error=(
            "Provider unavailable."
            if status == "failed"
            else None
        ),
    )


@pytest.fixture
def request_data():

    return ResearchSearchRequest(
        query=QUESTION,

        max_results=5,
    )


@pytest.fixture
def arxiv_source():

    return make_source(
        provider="arxiv",

        provider_id="2401.12345v1",

        arxiv_id="2401.12345v1",

        abstract="AI detects network anomalies.",
    )


@pytest.fixture
def crossref_source():

    return make_source(
        provider="crossref",

        provider_id="10.1234/paper",

        doi="10.1234/paper",
    )


@pytest.fixture
def providers(
    arxiv_source,
    crossref_source,
):

    arxiv = Mock()

    arxiv.search.return_value = make_result(
        "arxiv",
        [arxiv_source],
    )

    crossref = Mock()

    crossref.search.return_value = make_result(
        "crossref",
        [crossref_source],
    )

    return {
        "arxiv": arxiv,
        "crossref": crossref,
    }


@pytest.fixture
def engine(providers):

    return AcademicSearchEngine(
        providers=providers,
    )


# =========================================
# SOURCE DEDUPLICATION
# =========================================

class TestSourceDeduplicator:

    def test_empty_sources(self):

        sources, duplicates = (
            SourceDeduplicator().deduplicate([])
        )

        assert sources == []

        assert duplicates == 0

    def test_unique_sources(
        self,
        arxiv_source,
        crossref_source,
    ):

        sources, duplicates = (
            SourceDeduplicator().deduplicate([
                arxiv_source,
                crossref_source,
            ])
        )

        assert len(sources) == 2

        assert duplicates == 0

    def test_duplicate_source_id(
        self, arxiv_source
    ):

        sources, duplicates = (
            SourceDeduplicator().deduplicate([
                arxiv_source,
                arxiv_source,
            ])
        )

        assert len(sources) == 1

        assert duplicates == 1

    def test_duplicate_doi(self):

        first = make_source(
            provider_id="2401.12345",
            doi="10.1234/paper",
        )

        second = make_source(
            provider="crossref",
            provider_id="10.1234/paper",
            doi="10.1234/PAPER",
        )

        sources, duplicates = (
            SourceDeduplicator().deduplicate([
                first,
                second,
            ])
        )

        assert len(sources) == 1

        assert duplicates == 1

    def test_arxiv_versions(self):

        first = make_source(
            provider_id="2401.12345v1",
            arxiv_id="2401.12345v1",
        )

        second = make_source(
            provider_id="2401.12345v2",
            arxiv_id="2401.12345v2",
        )

        sources, duplicates = (
            SourceDeduplicator().deduplicate([
                first,
                second,
            ])
        )

        assert len(sources) == 1

        assert duplicates == 1

    def test_arxiv_doi(self):

        first = make_source(
            arxiv_id="2401.12345v1",
        )

        second = make_source(
            provider="crossref",

            provider_id=(
                "10.48550/arxiv.2401.12345"
            ),

            doi="10.48550/arxiv.2401.12345",
        )

        sources, duplicates = (
            SourceDeduplicator().deduplicate([
                first,
                second,
            ])
        )

        assert len(sources) == 1

        assert duplicates == 1

    def test_metadata_preference(self):

        first = make_source(
            doi="10.1234/paper",
        )

        second = make_source(
            provider="crossref",

            provider_id="10.1234/paper",

            doi="10.1234/paper",

            abstract="A detailed research abstract.",
        )

        sources, _ = (
            SourceDeduplicator().deduplicate([
                first,
                second,
            ])
        )

        assert sources[0].provider == "crossref"

        assert sources[0].abstract is not None

    def test_same_title_not_merged(self):

        first = make_source(
            provider_id="2401.12345",
            title="Artificial intelligence",
        )

        second = make_source(
            provider_id="2401.67890",
            title="Artificial intelligence",
        )

        sources, duplicates = (
            SourceDeduplicator().deduplicate([
                first,
                second,
            ])
        )

        assert len(sources) == 2

        assert duplicates == 0

    def test_connected_identity_groups(self):

        first = make_source(
            provider_id="first",
            doi="10.1234/paper",
        )

        second = make_source(
            provider_id="second",
            arxiv_id="2401.12345",
        )

        bridge = make_source(
            provider_id="bridge",
            doi="10.1234/paper",
            arxiv_id="2401.12345v2",
        )

        sources, duplicates = (
            SourceDeduplicator().deduplicate([
                first,
                second,
                bridge,
            ])
        )

        assert len(sources) == 1

        assert duplicates == 2

    def test_independent_source_copy(
        self, arxiv_source
    ):

        sources, _ = (
            SourceDeduplicator().deduplicate([
                arxiv_source,
            ])
        )

        sources[0].title = "Changed title"

        assert (
            arxiv_source.title
            != sources[0].title
        )

    @pytest.mark.parametrize(
        "value",
        [
            None,
            "invalid",
            [None],
            [{}],
        ],
    )
    def test_invalid_input(self, value):

        with pytest.raises(
            DeduplicationError
        ):

            SourceDeduplicator().deduplicate(
                value
            )


# =========================================
# ACADEMIC SEARCH ENGINE
# =========================================

class TestAcademicSearch:

    def test_successful_search(
        self, engine, request_data
    ):

        result = engine.search(
            request_data,
            confirmed=True,
        )

        assert result.status == "success"

        assert result.total_sources == 2

        assert len(result.provider_results) == 2

        assert result.duplicates_removed == 0

    def test_provider_execution(
        self, engine, providers, request_data
    ):

        engine.search(
            request_data,
            confirmed=True,
        )

        providers["arxiv"].search.assert_called_once_with(
            request_data
        )

        providers["crossref"].search.assert_called_once_with(
            request_data
        )

    def test_confirmation_required(
        self, engine, providers, request_data
    ):

        with pytest.raises(
            AcademicSearchError
        ):

            engine.search(request_data)

        providers["arxiv"].search.assert_not_called()

        providers["crossref"].search.assert_not_called()

    def test_confirmation_must_be_boolean(
        self, engine, request_data
    ):

        with pytest.raises(
            AcademicSearchError
        ):

            engine.search(
                request_data,
                confirmed=1,
            )

    def test_single_provider(
        self, engine, providers
    ):

        request = ResearchSearchRequest(
            query=QUESTION,
            providers=["arxiv"],
        )

        result = engine.search(
            request,
            confirmed=True,
        )

        assert result.status == "success"

        assert result.total_sources == 1

        providers["crossref"].search.assert_not_called()

    def test_partial_failure(
        self, engine, providers, request_data
    ):

        providers[
            "arxiv"
        ].search.return_value = make_result(
            "arxiv",
            status="failed",
        )

        result = engine.search(
            request_data,
            confirmed=True,
        )

        assert result.status == "partial_success"

        assert result.total_sources == 1

        assert result.sources[0].provider == (
            "crossref"
        )

    def test_complete_failure(
        self, engine, providers, request_data
    ):

        for name, provider in providers.items():

            provider.search.return_value = (
                make_result(
                    name,
                    status="failed",
                )
            )

        result = engine.search(
            request_data,
            confirmed=True,
        )

        assert result.status == "failed"

        assert result.sources == []

        assert result.total_sources == 0

    def test_empty_success(
        self, engine, providers, request_data
    ):

        for name, provider in providers.items():

            provider.search.return_value = (
                make_result(name)
            )

        result = engine.search(
            request_data,
            confirmed=True,
        )

        assert result.status == "success"

        assert result.total_sources == 0

    def test_cross_provider_duplicates(
        self, engine, providers, request_data
    ):

        first = make_source(
            doi="10.1234/paper",
        )

        second = make_source(
            provider="crossref",
            provider_id="10.1234/paper",
            doi="10.1234/paper",
        )

        providers[
            "arxiv"
        ].search.return_value = make_result(
            "arxiv",
            [first],
        )

        providers[
            "crossref"
        ].search.return_value = make_result(
            "crossref",
            [second],
        )

        result = engine.search(
            request_data,
            confirmed=True,
        )

        assert result.total_sources == 1

        assert result.duplicates_removed == 1

        assert sum(
            item.retrieved_count
            for item in result.provider_results
        ) == 2

    def test_missing_provider(
        self, providers, request_data
    ):

        del providers["arxiv"]

        engine = AcademicSearchEngine(
            providers=providers,
        )

        result = engine.search(
            request_data,
            confirmed=True,
        )

        assert result.status == "partial_success"

    def test_network_exception(
        self, engine, providers, request_data
    ):

        providers["arxiv"].search.side_effect = (
            ResearchConnectionError(
                "Network unavailable."
            )
        )

        result = engine.search(
            request_data,
            confirmed=True,
        )

        assert result.status == "partial_success"

        assert "Network unavailable" in (
            result.provider_results[0].error
        )

    def test_invalid_provider_response(
        self, engine, providers, request_data
    ):

        providers[
            "arxiv"
        ].search.return_value = {}

        result = engine.search(
            request_data,
            confirmed=True,
        )

        assert result.status == "partial_success"

    def test_provider_identity_mismatch(
        self, engine, providers, request_data
    ):

        providers[
            "arxiv"
        ].search.return_value = make_result(
            "crossref"
        )

        result = engine.search(
            request_data,
            confirmed=True,
        )

        assert result.status == "partial_success"

    def test_provider_query_mismatch(
        self, engine, providers, request_data
    ):

        providers[
            "arxiv"
        ].search.return_value = make_result(
            "arxiv",
            query="Different query",
        )

        result = engine.search(
            request_data,
            confirmed=True,
        )

        assert result.status == "partial_success"

    def test_result_limit_enforcement(
        self, engine, providers
    ):

        request = ResearchSearchRequest(
            query=QUESTION,
            max_results=1,
        )

        sources = [
            make_source(
                provider_id=f"paper-{index}"
            )
            for index in range(2)
        ]

        providers[
            "arxiv"
        ].search.return_value = make_result(
            "arxiv",
            sources,
        )

        result = engine.search(
            request,
            confirmed=True,
        )

        assert result.status == "partial_success"

    def test_interleaved_results(
        self, engine, providers, request_data
    ):

        arxiv_sources = [
            make_source(
                provider="arxiv",
                provider_id=f"arxiv-{index}",
            )
            for index in range(3)
        ]

        crossref_sources = [
            make_source(
                provider="crossref",
                provider_id=f"crossref-{index}",
            )
            for index in range(2)
        ]

        providers[
            "arxiv"
        ].search.return_value = make_result(
            "arxiv",
            arxiv_sources,
        )

        providers[
            "crossref"
        ].search.return_value = make_result(
            "crossref",
            crossref_sources,
        )

        result = engine.search(
            request_data,
            confirmed=True,
        )

        assert [
            source.provider
            for source in result.sources
        ] == [
            "arxiv",
            "crossref",
            "arxiv",
            "crossref",
            "arxiv",
        ]

    def test_not_independently_verified(
        self, engine, request_data
    ):

        result = engine.search(
            request_data,
            confirmed=True,
        )

        assert not result.independently_verified

        assert all(
            not source.independently_verified
            for source in result.sources
        )

    def test_invalid_request(self, engine):

        with pytest.raises(
            AcademicSearchError
        ):

            engine.search(
                "invalid",
                confirmed=True,
            )
