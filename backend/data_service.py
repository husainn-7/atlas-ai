
from contextlib import contextmanager

from retrieval.search import SemanticRetriever

from retrieval.rag import RAGEngine

from evidence.collector import EvidenceCollector

from evidence.ranking import EvidenceRanker

from evidence.assessment import ClaimAssessmentEngine

from evidence.hybrid import HybridAssessmentEngine

from evidence.nli import NLIEngine
from evidence.nli_manager import NLIModelManager
from evidence.nli_config import NLI_MODEL_NAME
from evidence.nli_registry import CITECHECK_MODEL_NAME

from backend.research_service import (
    ResearchService,
    ResearchServiceError,
    ResearchBusyError,
)



class ManagedNLIAdapter:
    """Bind an assessment engine to an approved model."""

    def __init__(self, manager, model_name):

        self.manager = manager

        self.model_name = model_name

    @property
    def is_loaded(self):
        status = self.manager.status()
        return status["loaded"] and status["active_model"] == self.model_name

    def classify(self, premise, hypothesis):

        return self.manager.classify(
            premise=premise,
            hypothesis=hypothesis,
            model_name=self.model_name,
        )


class DataService:

    def __init__(self, research_service=None):

        self.research_service = (
            research_service
            if research_service is not None
            else ResearchService()
        )

        self._retriever = None

        self._nli_engine = None

        self._nli_manager = NLIModelManager(
            engine_factory=NLIEngine,
        )

    @contextmanager
    def exclusive_operation(self):

        lock = self.research_service._inference_lock

        if not lock.acquire(blocking=False):

            raise ResearchBusyError(
                "Another research or retrieval "
                "operation is running."
            )

        try:

            yield

        finally:

            lock.release()

    def get_nli_engine(self):
        """Return a lazy, managed lightweight adapter."""

        if self._nli_engine is None:

            self._nli_engine = ManagedNLIAdapter(
                self._nli_manager,
                NLI_MODEL_NAME,
            )

        return self._nli_engine

    def get_scientific_nli_engine(self):

        return ManagedNLIAdapter(
            self._nli_manager,
            CITECHECK_MODEL_NAME,
        )

    def get_retriever(self):

        if self._retriever is None:

            self._retriever = SemanticRetriever()

        return self._retriever

    def load_retriever(self):

        retriever = self.get_retriever()

        if not retriever.load_index():

            raise ResearchServiceError(
                "No semantic index found. "
                "Build the index first."
            )

        if not retriever.is_index_current():

            raise ResearchServiceError(
                "The semantic index is stale. "
                "Rebuild the index first."
            )

        return retriever

    # =====================================
    # SEMANTIC INDEX
    # =====================================

    def build_index(self, request):

        if request.confirmed is not True:

            raise ResearchServiceError(
                "Index construction requires confirmation."
            )

        with self.exclusive_operation():

            retriever = self.get_retriever()

            retriever.build_index()

            return {
                "status": "success",
                "index_current": (
                    retriever.is_index_current()
                ),
                "message": (
                    "Semantic index construction completed."
                ),
            }

    # =====================================
    # SEMANTIC SEARCH
    # =====================================

    def semantic_search(self, request):

        with self.exclusive_operation():

            retriever = self.load_retriever()

            result = retriever.search(
                request.query,
                top_k=request.top_k,
                minimum_score=request.minimum_score,
            )

            return result.model_dump(
                mode="json"
            )

    # =====================================
    # DOCUMENT-GROUNDED RESEARCH
    # =====================================

    def grounded_answer(self, request):

        if request.confirmed is not True:

            raise ResearchServiceError(
                "Grounded generation requires confirmation."
            )

        with self.exclusive_operation():

            retriever = self.load_retriever()

            engine = self.research_service.get_engine(
                request.model
            )

            rag = RAGEngine(
                llm_engine=engine,
                retriever=retriever,
            )

            result = rag.answer(
                request.query
            )

            return result.model_dump(
                mode="json"
            )

    # =====================================
    # EVIDENCE ASSESSMENT
    # =====================================

    def assess_evidence(self, request):

        if request.confirmed is not True:

            raise ResearchServiceError(
                "Evidence assessment requires confirmation."
            )

        include_local = request.source in {
            "local",
            "combined",
        }

        include_academic = request.source in {
            "academic",
            "combined",
        }

        if (
            include_academic
            and request.external_confirmed is not True
        ):

            raise ResearchServiceError(
                "External academic search requires "
                "explicit confirmation."
            )

        with self.exclusive_operation():

            retriever = self.get_retriever()

            collector = EvidenceCollector(
                local_retriever=retriever,
            )

            query = (
                request.academic_query or request.claim
                if include_academic
                else request.claim
            )

            collection = collector.collect(
                query,

                include_local=include_local,

                include_academic=include_academic,

                external_confirmed=(
                    request.external_confirmed
                ),

                local_top_k=5,

                academic_max_results=3,
            )

            ranker = EvidenceRanker(
                embedding_engine=(
                    retriever.embedding_engine
                ),
            )

            if request.assessment_method == "nli":

                assessor = HybridAssessmentEngine(
                    nli_engine=(
                        self.get_scientific_nli_engine()
                        if request.nli_profile == 'scientific'
                        else self.get_nli_engine()
                    ),

                    ranker=ranker,
                )

            else:

                assessor = ClaimAssessmentEngine(
                    llm_engine=(
                        self.research_service.get_engine(
                            request.model
                        )
                    ),

                    ranker=ranker,
                )

            report = assessor.assess(
                [request.claim],
                collection,
            )

            return report.model_dump(
                mode="json"
            )
