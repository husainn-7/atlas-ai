
from fastapi import APIRouter, HTTPException

from pydantic import Field, ValidationError

from core.llm import LLMError

from workflows.executor import WorkflowError

from research.schemas import ResearchSearchRequest

from research.search import AcademicSearchError

from backend.schemas import (
    APISchema,
    ModelChoice,
    StructuredResearchRequest,
    WorkflowResearchRequest,
)

from backend.research_service import (
    ResearchService,
    ResearchServiceError,
    ResearchBusyError,
)


class AcademicAPIRequest(APISchema):

    search: ResearchSearchRequest

    confirmed: bool = Field(
        default=False,
        strict=True,
    )


def create_research_router(service=None):

    router = APIRouter(
        prefix="/api/v1",
        tags=["Research Intelligence"],
    )

    if service is None:

        service = ResearchService()

    @router.get("/system/ollama")
    def ollama_health(
        model: ModelChoice = "light",
    ):

        try:

            return service.health(model)

        except LLMError:

            raise HTTPException(
                status_code=503,
                detail="Local AI service unavailable.",
            )

    @router.post("/research/structured")
    def structured_research(
        request: StructuredResearchRequest,
    ):

        try:

            return service.structured_research(
                request
            )

        except ResearchBusyError as exc:

            raise HTTPException(
                status_code=409,
                detail=str(exc),
            )

        except ValidationError:

            raise HTTPException(
                status_code=422,
                detail="Research validation failed.",
            )

        except LLMError:

            raise HTTPException(
                status_code=503,
                detail="Local AI generation failed.",
            )

        except ResearchServiceError:

            raise HTTPException(
                status_code=502,
                detail="Research generation failed.",
            )

    @router.post("/research/workflow")
    def workflow_research(
        request: WorkflowResearchRequest,
    ):

        if request.confirmed is not True:

            raise HTTPException(
                status_code=400,
                detail="Workflow confirmation required.",
            )

        try:

            return service.workflow_research(
                request
            )

        except ResearchBusyError as exc:

            raise HTTPException(
                status_code=409,
                detail=str(exc),
            )

        except ValidationError:

            raise HTTPException(
                status_code=422,
                detail="Invalid workflow configuration.",
            )

        except LLMError:

            raise HTTPException(
                status_code=503,
                detail="Local AI service unavailable.",
            )

        except (
            WorkflowError,
            ResearchServiceError,
        ):

            raise HTTPException(
                status_code=502,
                detail="Research workflow failed.",
            )

    @router.post("/research/papers")
    def academic_search(
        request: AcademicAPIRequest,
    ):

        if request.confirmed is not True:

            raise HTTPException(
                status_code=400,
                detail="External search confirmation required.",
            )

        try:

            return service.academic_search(
                request.search,
                confirmed=True,
            )

        except ResearchBusyError as exc:

            raise HTTPException(
                status_code=409,
                detail=str(exc),
            )

        except (
            AcademicSearchError,
            ResearchServiceError,
        ):

            raise HTTPException(
                status_code=502,
                detail="Academic research search failed.",
            )

    return router
