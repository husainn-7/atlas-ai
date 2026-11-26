
import re

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    Query,
)

from starlette.concurrency import run_in_threadpool

from pydantic import Field

from core.config import MAX_DOCUMENT_SIZE_MB

from documents.registry import (
    DocumentRegistry,
    DocumentError,
)

from backend.schemas import APISchema

from backend.data_service import DataService

from backend.research_service import ResearchBusyError


MAX_UPLOAD_BYTES = (
    MAX_DOCUMENT_SIZE_MB * 1024 * 1024
)

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
}

RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


class DocumentDeleteRequest(APISchema):

    confirmed: bool = Field(
        default=False,
        strict=True,
    )


def validate_filename(filename):

    if not isinstance(filename, str):

        raise ValueError("Invalid filename.")

    if not 1 <= len(filename) <= 200:

        raise ValueError("Invalid filename length.")

    if filename != filename.strip():

        raise ValueError("Invalid filename whitespace.")

    if any(
        character in filename
        for character in '/\\:*?"<>|'
    ):

        raise ValueError("Invalid filename characters.")

    if any(
        ord(character) < 32
        for character in filename
    ):

        raise ValueError("Invalid filename characters.")

    if filename.endswith((".", " ")):

        raise ValueError("Invalid filename ending.")

    path = Path(filename)

    if path.suffix.lower() not in ALLOWED_EXTENSIONS:

        raise ValueError("Unsupported document format.")

    if filename.split(".")[0].upper() in RESERVED_NAMES:

        raise ValueError("Reserved filename.")

    return filename


def validate_document_id(document_id):

    if not re.fullmatch(
        r"[a-f0-9]{64}",
        document_id,
    ):

        raise HTTPException(
            status_code=422,
            detail="Invalid document identifier.",
        )


def create_document_router(
    data_service=None,
    registry_factory=DocumentRegistry,
):

    router = APIRouter(
        prefix="/api/v1/documents",
        tags=["Document Intelligence"],
    )

    if data_service is None:

        data_service = DataService()

    def execute(operation):

        try:

            with data_service.exclusive_operation():

                registry = registry_factory()

                return operation(registry)

        except ResearchBusyError:

            raise HTTPException(
                status_code=409,
                detail="Another research operation is running.",
            )

        except DocumentError:

            raise HTTPException(
                status_code=400,
                detail="Document operation failed.",
            )

        except OSError:

            raise HTTPException(
                status_code=503,
                detail="Document storage unavailable.",
            )

    # =====================================
    # LIST DOCUMENTS
    # =====================================

    @router.get("")
    def list_documents():

        def operation(registry):

            documents = registry.list_documents()

            return {
                "documents": documents,
                "total_documents": len(documents),
            }

        return execute(operation)

    # =====================================
    # IMPORT DOCUMENT
    # =====================================

    @router.post("/import", status_code=201)
    async def import_document(
        request: Request,

        filename: str = Query(
            min_length=1,
            max_length=200,
        ),

        confirmed: bool = False,
    ):

        if confirmed is not True:

            raise HTTPException(
                status_code=400,
                detail="Document import confirmation required.",
            )

        try:

            filename = validate_filename(filename)

        except ValueError as exc:

            raise HTTPException(
                status_code=400,
                detail=str(exc),
            )

        content_type = request.headers.get(
            "content-type", ""
        ).split(";")[0].strip().lower()

        if content_type != "application/octet-stream":

            raise HTTPException(
                status_code=415,
                detail="Expected application/octet-stream.",
            )

        declared_size = request.headers.get(
            "content-length"
        )

        if declared_size is not None:

            try:

                declared_size = int(declared_size)

            except ValueError:

                raise HTTPException(
                    status_code=400,
                    detail="Invalid content length.",
                )

            if declared_size < 0:

                raise HTTPException(
                    status_code=400,
                    detail="Invalid content length.",
                )

            if declared_size > MAX_UPLOAD_BYTES:

                raise HTTPException(
                    status_code=413,
                    detail="Document exceeds upload limit.",
                )

        with TemporaryDirectory(
            prefix="atlas_upload_"
        ) as directory:

            destination = Path(directory) / filename

            total_bytes = 0

            with destination.open("wb") as file:

                async for chunk in request.stream():

                    total_bytes += len(chunk)

                    if total_bytes > MAX_UPLOAD_BYTES:

                        raise HTTPException(
                            status_code=413,
                            detail="Document exceeds upload limit.",
                        )

                    file.write(chunk)

            if total_bytes == 0:

                raise HTTPException(
                    status_code=400,
                    detail="Empty document.",
                )

            def operation(registry):

                result = registry.import_document(
                    destination
                )

                return {
                    "status": "imported",
                    "filename": filename,
                    "size_bytes": total_bytes,
                    "document": result,
                    "index_rebuild_required": True,
                }

            return await run_in_threadpool(
                execute,
                operation,
            )

    # =====================================
    # INSPECT DOCUMENT
    # =====================================

    @router.get("/{document_id}")
    def inspect_document(document_id: str):

        validate_document_id(document_id)

        def operation(registry):

            document = registry.load(
                document_id
            )

            if document is None:

                raise HTTPException(
                    status_code=404,
                    detail="Document not found.",
                )

            return {
                "document_id": document_id,
                "document": document,
            }

        return execute(operation)

    # =====================================
    # DELETE DOCUMENT
    # =====================================

    @router.delete("/{document_id}")
    def delete_document(
        document_id: str,
        request: DocumentDeleteRequest,
    ):

        validate_document_id(document_id)

        if request.confirmed is not True:

            raise HTTPException(
                status_code=400,
                detail="Document deletion confirmation required.",
            )

        def operation(registry):

            document = registry.load(
                document_id
            )

            if document is None:

                raise HTTPException(
                    status_code=404,
                    detail="Document not found.",
                )

            registry.delete(document_id)

            return {
                "status": "deleted",
                "document_id": document_id,
                "index_rebuild_required": True,
                "saved_research_deleted": False,
            }

        return execute(operation)

    return router
