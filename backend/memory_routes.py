
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException

from pydantic import ValidationError

from memory.database import MemoryDatabaseError

from memory.repository import (
    ResearchRepository,
    ResearchMemoryError,
)

from memory.history import ResearchHistory

from memory.restoration import ResearchRecordCodec

from memory.exporter import (
    ResearchExporter,
    ResearchExportError,
    ResearchExportExistsError,
)

from memory.schemas import HistorySearchRequest

from backend.data_schemas import (
    SaveResearchRequest,
    DeleteResearchRequest,
    ExportResearchRequest,
)


@contextmanager
def memory_operation():

    try:

        yield

    except ValidationError:

        raise HTTPException(
            status_code=422,
            detail="Research record validation failed.",
        )

    except ResearchMemoryError:

        raise HTTPException(
            status_code=400,
            detail="Invalid research memory operation.",
        )

    except ResearchExportExistsError:

        raise HTTPException(
            status_code=409,
            detail="An export for this research record already exists. Existing exports are protected against overwriting.",
        )

    except ResearchExportError:

        raise HTTPException(
            status_code=400,
            detail="Unable to export research record.",
        )

    except (MemoryDatabaseError, OSError):

        raise HTTPException(
            status_code=503,
            detail="Research memory unavailable.",
        )


def require_confirmation(confirmed):

    if confirmed is not True:

        raise HTTPException(
            status_code=400,
            detail="Explicit confirmation required.",
        )


def create_memory_router(
    repository_factory=ResearchRepository,
    exporter_factory=ResearchExporter,
):

    router = APIRouter(
        prefix="/api/v1/memory",
        tags=["Persistent Research Memory"],
    )

    # =====================================
    # DATABASE STATISTICS
    # =====================================

    @router.get("/stats")
    def statistics():

        with memory_operation():

            repository = repository_factory()

            result = repository.statistics()

            return result.model_dump(
                mode="json"
            )

    # =====================================
    # SAVE RESEARCH
    # =====================================

    @router.post("/save", status_code=201)
    def save_research(
        request: SaveResearchRequest,
    ):

        require_confirmation(request.confirmed)

        with memory_operation():

            schema = ResearchRecordCodec.get_schema(
                request.record_type
            )

            result = schema.model_validate(
                request.payload,
                strict=True,
            )

            record = ResearchRecordCodec.encode(
                result,

                query=request.query,

                title=request.title,

                tags=request.tags,

                model_name=request.model_name,
            )

            repository = repository_factory()

            identifier = repository.save(
                record,
                confirmed=True,
            )

            return {
                "status": "saved",
                "record_id": identifier,
                "record_type": record.record_type,
            }

    # =====================================
    # HISTORY
    # =====================================

    @router.post("/history")
    def search_history(
        request: HistorySearchRequest,
    ):

        with memory_operation():

            repository = repository_factory()

            result = ResearchHistory(
                repository
            ).search(request)

            return {
                **result.model_dump(mode="json"),
                "has_more": result.has_more,
            }

    # =====================================
    # RESTORE
    # =====================================

    @router.get("/records/{record_id}")
    def restore_record(record_id: str):

        with memory_operation():

            repository = repository_factory()

            record = repository.get(record_id)

            if record is None:

                raise HTTPException(
                    status_code=404,
                    detail="Research record not found.",
                )

            ResearchRecordCodec.decode(record)

            return record.model_dump(
                mode="json"
            )

    # =====================================
    # DELETE
    # =====================================

    @router.delete("/records/{record_id}")
    def delete_record(
        record_id: str,
        request: DeleteResearchRequest,
    ):

        require_confirmation(request.confirmed)

        with memory_operation():

            repository = repository_factory()

            deleted = repository.delete(
                record_id,
                confirmed=True,
            )

            if not deleted:

                raise HTTPException(
                    status_code=404,
                    detail="Research record not found.",
                )

            return {
                "status": "deleted",
                "record_id": record_id,
                "existing_exports_deleted": False,
            }

    # =====================================
    # EXPORT
    # =====================================

    @router.post("/export")
    def export_record(
        request: ExportResearchRequest,
    ):

        require_confirmation(request.confirmed)

        with memory_operation():

            repository = repository_factory()

            exporter = exporter_factory(
                repository
            )

            path = exporter.export(
                request.record_id,

                file_format=request.file_format,

                confirmed=True,
            )

            return {
                "status": "exported",
                "filename": path.name,
                "format": request.file_format,
            }

    return router
