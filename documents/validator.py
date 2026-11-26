
from pathlib import Path

from core.config import (
    MAX_DOCUMENT_SIZE_MB,
    SUPPORTED_DOCUMENT_TYPES,
)


class DocumentError(Exception):
    pass


class DocumentValidationError(DocumentError):
    pass


class DocumentExtractionError(DocumentError):
    pass


class DocumentValidator:

    def __init__(self):

        self.max_size_bytes = (
            MAX_DOCUMENT_SIZE_MB * 1024 * 1024
        )

        self.supported_types = (
            SUPPORTED_DOCUMENT_TYPES
        )

    def validate(self, file_path: str | Path) -> Path:

        try:

            path = Path(file_path).expanduser().resolve()

            if not path.exists():

                raise DocumentValidationError(
                    f"Document not found: {path.name}"
                )

            if not path.is_file():

                raise DocumentValidationError(
                    "The supplied path is not a file."
                )

            extension = path.suffix.lower()

            if extension not in self.supported_types:

                raise DocumentValidationError(
                    f"Unsupported document type: {extension}"
                )

            size = path.stat().st_size

            if size == 0:

                raise DocumentValidationError(
                    "The document is empty."
                )

            if size > self.max_size_bytes:

                raise DocumentValidationError(
                    f"Document exceeds the "
                    f"{MAX_DOCUMENT_SIZE_MB} MB size limit."
                )

            with path.open("rb") as document:

                header = document.read(1024)

            if extension == ".pdf":

                if not header.startswith(b"%PDF-"):

                    raise DocumentValidationError(
                        "Invalid PDF file signature."
                    )

            elif b"\x00" in header:

                raise DocumentValidationError(
                    "Binary or unsupported encoded content."
                )

            return path

        except DocumentError:

            raise

        except (OSError, TypeError, ValueError) as exception:

            raise DocumentValidationError(
                "Unable to access the document."
            ) from exception
