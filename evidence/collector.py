
import time

from pydantic import ValidationError

from documents.validator import DocumentError

from retrieval.embeddings import EmbeddingError

from retrieval.vector_store import VectorStoreError

from retrieval.search import (
    SemanticRetriever,
    RetrievalError,
)

from research.schemas import ResearchSearchRequest

from research.search import (
    AcademicSearchEngine,
    AcademicSearchError,
)

from evidence.adapters import (
    LocalEvidenceAdapter,
    AcademicEvidenceAdapter,
    EvidenceAdapterError,
)

from evidence.schemas import EvidenceCollection


MAX_LOCAL_RESULTS = 20

MAX_ACADEMIC_RESULTS = 20

MAX_COMBINED_EVIDENCE = 100


class EvidenceCollectionError(Exception):
    pass


class EvidenceCollector:

    def __init__(
        self,
        local_retriever=None,
        academic_engine=None,
    ):

        self.local_retriever = local_retriever

        self.academic_engine = academic_engine

        self.local_adapter = (
            LocalEvidenceAdapter()
        )

        self.academic_adapter = (
            AcademicEvidenceAdapter()
        )

    def get_local_retriever(self):

        if self.local_retriever is None:

            self.local_retriever = (
                SemanticRetriever()
            )

        return self.local_retriever

    def get_academic_engine(self):

        if self.academic_engine is None:

            self.academic_engine = (
                AcademicSearchEngine()
            )

        return self.academic_engine

    @staticmethod
    def validate_query(query):

        if not isinstance(query, str):

            raise EvidenceCollectionError(
                "Research query must be text."
            )

        query = query.strip()

        if not 1 <= len(query) <= 4000:

            raise EvidenceCollectionError(
                "Research query must contain "
                "1 to 4000 characters."
            )

        return query

    @staticmethod
    def validate_limit(value, maximum):

        if (
            type(value) is not int
            or not 1 <= value <= maximum
        ):

            raise EvidenceCollectionError(
                f"Result limit must be between "
                f"1 and {maximum}."
            )

    @staticmethod
    def deduplicate(items):

        unique = []

        seen = set()

        for item in items:

            if item.evidence_id in seen:

                continue

            seen.add(item.evidence_id)

            unique.append(item)

        return unique

    # =====================================
    # LOCAL COLLECTION
    # =====================================

    def collect_local(
        self,
        query,
        top_k,
    ):

        retriever = self.get_local_retriever()

        if not retriever.load_index():

            return [], [
                "No persistent local semantic index. "
                "Use /index to build it."
            ]

        if not retriever.is_index_current():

            return [], [
                "Local semantic index is stale. "
                "Use /index to rebuild it."
            ]

        if retriever.vector_store.is_empty:

            return [], [
                "The local semantic index is empty."
            ]

        response = retriever.search(
            query,

            top_k=top_k,

            minimum_score=0.25,
        )

        items = self.local_adapter.adapt_response(
            response
        )

        warnings = []

        if not items:

            warnings.append(
                "No sufficiently relevant local "
                "document passages were retrieved."
            )

        return items, warnings

    # =====================================
    # ACADEMIC COLLECTION
    # =====================================

    def collect_academic(
        self,
        request,
    ):

        engine = self.get_academic_engine()

        response = engine.search(
            request,
            confirmed=True,
        )

        items = (
            self.academic_adapter.adapt_response(
                response
            )
        )

        warnings = []

        for result in response.provider_results:

            if result.status == "failed":

                warnings.append(
                    f"{result.provider} search failed: "
                    f"{result.error}"
                )

            for warning in result.warnings:

                warnings.append(
                    f"{result.provider}: {warning}"
                )

        if not items:

            warnings.append(
                "No academic evidence was retrieved."
            )

        metadata_only = sum(
            item.content_type
            == "bibliographic_metadata"
            for item in items
        )

        if metadata_only:

            warnings.append(
                f"{metadata_only} academic records "
                "contain bibliographic metadata "
                "without abstracts."
            )

        return items, warnings

    # =====================================
    # UNIFIED EVIDENCE COLLECTION
    # =====================================

    def collect(
        self,
        query,
        *,
        include_local=True,
        include_academic=False,
        external_confirmed=False,
        local_top_k=5,
        academic_max_results=5,
        providers=None,
    ):

        started_at = time.perf_counter()

        query = self.validate_query(query)

        if (
            type(include_local) is not bool
            or type(include_academic) is not bool
        ):

            raise EvidenceCollectionError(
                "Evidence selection flags must "
                "be boolean."
            )

        if not include_local and not include_academic:

            raise EvidenceCollectionError(
                "Select at least one evidence source."
            )

        self.validate_limit(
            local_top_k,
            MAX_LOCAL_RESULTS,
        )

        self.validate_limit(
            academic_max_results,
            MAX_ACADEMIC_RESULTS,
        )

        academic_request = None

        # Validate external search policy before
        # processing any evidence.

        if include_academic:

            if external_confirmed is not True:

                raise EvidenceCollectionError(
                    "External evidence collection "
                    "requires explicit confirmation."
                )

            try:

                academic_request = (
                    ResearchSearchRequest(
                        query=query,

                        max_results=(
                            academic_max_results
                        ),

                        providers=(
                            ["arxiv", "crossref"]
                            if providers is None
                            else providers
                        ),
                    )
                )

            except ValidationError as exc:

                raise EvidenceCollectionError(
                    "Invalid academic search configuration."
                ) from exc

        items = []

        warnings = []

        if include_local:

            try:

                local_items, local_warnings = (
                    self.collect_local(
                        query,
                        local_top_k,
                    )
                )

                items.extend(local_items)

                warnings.extend(local_warnings)

            except (
                DocumentError,
                EmbeddingError,
                VectorStoreError,
                RetrievalError,
                EvidenceAdapterError,
                ValidationError,
                OSError,
            ) as exc:

                warnings.append(
                    f"Local evidence collection failed: "
                    f"{str(exc)[:500]}"
                )

        if include_academic:

            try:

                academic_items, academic_warnings = (
                    self.collect_academic(
                        academic_request
                    )
                )

                items.extend(academic_items)

                warnings.extend(
                    academic_warnings
                )

            except (
                AcademicSearchError,
                EvidenceAdapterError,
                ValidationError,
            ) as exc:

                warnings.append(
                    f"Academic evidence collection failed: "
                    f"{str(exc)[:500]}"
                )

        items = self.deduplicate(items)

        items = items[:MAX_COMBINED_EVIDENCE]

        if not items:

            warnings.append(
                "No usable evidence records collected."
            )

        return EvidenceCollection(
            query=query,

            items=items,

            total_evidence=len(items),

            duration_seconds=round(
                time.perf_counter() - started_at,
                4,
            ),

            warnings=warnings[:50],

            independently_verified=False,
        )
