
from fastapi import APIRouter, HTTPException

from pydantic import ValidationError

from core.llm import LLMError

from documents.registry import DocumentError

from retrieval.search import RetrievalError

from retrieval.embeddings import EmbeddingError

from retrieval.vector_store import VectorStoreError

from evidence.collector import EvidenceCollectionError

from evidence.assessment import ClaimAssessmentError

from evidence.ranking import EvidenceRankingError

from backend.data_schemas import (
    IndexRequest,
    SemanticSearchRequest,
    RAGRequest,
    EvidenceAPIRequest,
)

from backend.data_service import DataService

from backend.research_service import (
    ResearchBusyError,
    ResearchServiceError,
)


def execute(operation, request):

    try:

        return operation(request)

    except ResearchBusyError as exc:

        raise HTTPException(
            status_code=409,
            detail=str(exc),
        )

    except ResearchServiceError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except ValidationError:

        raise HTTPException(
            status_code=422,
            detail="Research data validation failed.",
        )

    except LLMError:

        raise HTTPException(
            status_code=503,
            detail="Local AI generation failed.",
        )

    except (
        DocumentError,
        RetrievalError,
        EmbeddingError,
        VectorStoreError,
        EvidenceCollectionError,
        ClaimAssessmentError,
        EvidenceRankingError,
        OSError,
    ):

        raise HTTPException(
            status_code=502,
            detail="Research data operation failed.",
        )


def require_confirmation(confirmed):

    if confirmed is not True:

        raise HTTPException(
            status_code=400,
            detail="Explicit confirmation required.",
        )


def create_data_router(service=None):

    router = APIRouter(
        prefix="/api/v1",
        tags=["Retrieval and Evidence"],
    )

    if service is None:

        service = DataService()

    @router.post("/retrieval/index")
    def build_index(request: IndexRequest):

        require_confirmation(request.confirmed)

        return execute(
            service.build_index,
            request,
        )

    @router.post("/retrieval/search")
    def semantic_search(
        request: SemanticSearchRequest,
    ):

        return execute(
            service.semantic_search,
            request,
        )

    @router.post("/retrieval/rag")
    def grounded_answer(request: RAGRequest):

        require_confirmation(request.confirmed)

        return execute(
            service.grounded_answer,
            request,
        )

    @router.post("/evidence/assess")
    def assess_evidence(
        request: EvidenceAPIRequest,
    ):

        require_confirmation(request.confirmed)

        if request.source != "local":

            require_confirmation(
                request.external_confirmed
            )

        return execute(
            service.assess_evidence,
            request,
        )

    return router
