
import time

from research.client import (
    ResearchHTTPClient,
    ResearchClientError,
)

from research.arxiv import ArxivProvider

from research.crossref import CrossrefProvider

from research.schemas import (
    ResearchSearchRequest,
    ProviderSearchResult,
    ResearchSearchResponse,
)

from research.deduplication import (
    SourceDeduplicator,
)


class AcademicSearchError(Exception):
    pass


class AcademicSearchEngine:

    def __init__(
        self,
        client=None,
        providers=None,
        deduplicator=None,
    ):

        self.client = (
            client
            if client is not None
            else ResearchHTTPClient()
        )

        self.providers = (
            providers
            if providers is not None
            else {
                "arxiv": ArxivProvider(
                    self.client
                ),

                "crossref": CrossrefProvider(
                    self.client
                ),
            }
        )

        self.deduplicator = (
            deduplicator
            if deduplicator is not None
            else SourceDeduplicator()
        )

    @staticmethod
    def failed_provider_result(
        provider,
        query,
        error,
        started_at,
    ):

        return ProviderSearchResult(
            provider=provider,

            query=query,

            status="failed",

            sources=[],

            retrieved_count=0,

            duration_seconds=round(
                time.perf_counter() - started_at,
                4,
            ),

            error=str(error)[:2000]
            or "Unknown provider error.",
        )

    def execute_provider(
        self,
        provider_name,
        request,
    ):

        started_at = time.perf_counter()

        provider = self.providers.get(
            provider_name
        )

        if provider is None:

            return self.failed_provider_result(
                provider=provider_name,

                query=request.query,

                error="Provider is unavailable.",

                started_at=started_at,
            )

        try:

            result = provider.search(request)

            if not isinstance(
                result,
                ProviderSearchResult,
            ):

                raise AcademicSearchError(
                    "Invalid provider response."
                )

            if result.provider != provider_name:

                raise AcademicSearchError(
                    "Provider identity mismatch."
                )

            if result.query != request.query:

                raise AcademicSearchError(
                    "Provider query mismatch."
                )

            if (
                result.retrieved_count
                > request.max_results
            ):

                raise AcademicSearchError(
                    "Provider exceeded result limit."
                )

            return result

        except (
            ResearchClientError,
            AcademicSearchError,
        ) as exc:

            return self.failed_provider_result(
                provider=provider_name,

                query=request.query,

                error=exc,

                started_at=started_at,
            )

    @staticmethod
    def determine_status(provider_results):

        successful = sum(
            result.status == "success"
            for result in provider_results
        )

        if successful == 0:

            return "failed"

        if successful == len(provider_results):

            return "success"

        return "partial_success"

    @staticmethod
    def interleave_sources(provider_results):

        successful_results = [
            result
            for result in provider_results
            if result.status == "success"
        ]

        if not successful_results:

            return []

        maximum_length = max(
            len(result.sources)
            for result in successful_results
        )

        sources = []

        for index in range(maximum_length):

            for result in successful_results:

                if index < len(result.sources):

                    sources.append(
                        result.sources[index]
                    )

        return sources

    def search(
        self,
        request: ResearchSearchRequest,
        *,
        confirmed=False,
    ) -> ResearchSearchResponse:

        started_at = time.perf_counter()

        if not isinstance(
            request,
            ResearchSearchRequest,
        ):

            raise AcademicSearchError(
                "A validated research request is required."
            )

        if confirmed is not True:

            raise AcademicSearchError(
                "External research requires explicit "
                "user confirmation."
            )

        provider_results = []

        for provider_name in request.providers:

            result = self.execute_provider(
                provider_name,
                request,
            )

            provider_results.append(result)

        sources = self.interleave_sources(
            provider_results
        )

        unique_sources, duplicates_removed = (
            self.deduplicator.deduplicate(
                sources
            )
        )

        status = self.determine_status(
            provider_results
        )

        return ResearchSearchResponse(
            query=request.query,

            sources=unique_sources,

            provider_results=provider_results,

            total_sources=len(unique_sources),

            duplicates_removed=duplicates_removed,

            duration_seconds=round(
                time.perf_counter() - started_at,
                4,
            ),

            status=status,

            independently_verified=False,
        )
