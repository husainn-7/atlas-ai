
import json
import os
import re
import tempfile

from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
)

from core.config import DATA_DIR

from documents.schemas import (
    ExtractedDocument,
    DocumentChunk,
)

from documents.extractor import DocumentExtractor

from documents.chunker import DocumentChunker

from documents.validator import DocumentError


DOCUMENT_DIRECTORY = DATA_DIR / "documents"

REGISTRY_VERSION = 1

MAX_REGISTRY_FILE_SIZE = 128 * 1024 * 1024


# =========================================
# REGISTRY EXCEPTIONS
# =========================================

class DocumentRegistryError(DocumentError):
    pass


class DuplicateDocumentError(DocumentRegistryError):
    pass


class DocumentNotFoundError(DocumentRegistryError):
    pass


# =========================================
# REGISTERED DOCUMENT SCHEMA
# =========================================

class RegisteredDocument(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    registry_version: int

    document: ExtractedDocument

    chunks: list[DocumentChunk]


# =========================================
# DOCUMENT REGISTRY
# =========================================

class DocumentRegistry:

    def __init__(
        self,
        directory: Path = DOCUMENT_DIRECTORY,
        extractor=None,
        chunker=None,
    ):

        self.directory = Path(directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.extractor = (
            extractor
            if extractor is not None
            else DocumentExtractor()
        )

        self.chunker = (
            chunker
            if chunker is not None
            else DocumentChunker()
        )

    # =====================================
    # DOCUMENT ID VALIDATION
    # =====================================

    @staticmethod
    def validate_document_id(
        document_id: str,
    ) -> None:

        if (
            not isinstance(document_id, str)
            or re.fullmatch(
                r"[a-f0-9]{64}",
                document_id,
            ) is None
        ):

            raise DocumentRegistryError(
                "Invalid document ID."
            )

    def get_document_path(
        self,
        document_id: str,
    ) -> Path:

        self.validate_document_id(
            document_id
        )

        return self.directory / (
            f"{document_id}.json"
        )

    # =====================================
    # RECORD VALIDATION
    # =====================================

    def validate_record(
        self,
        record: RegisteredDocument,
        expected_id: str,
    ) -> None:

        if record.registry_version != REGISTRY_VERSION:

            raise DocumentRegistryError(
                "Unsupported document registry version."
            )

        metadata = record.document.metadata

        if metadata.document_id != expected_id:

            raise DocumentRegistryError(
                "Document ID mismatch."
            )

        pages = record.document.pages

        if metadata.page_count != len(pages):

            raise DocumentRegistryError(
                "Document page count mismatch."
            )

        if [
            page.page_number for page in pages
        ] != list(range(1, len(pages) + 1)):

            raise DocumentRegistryError(
                "Invalid document page numbering."
            )

        for page in pages:

            if page.character_count != len(page.text):

                raise DocumentRegistryError(
                    "Page character count mismatch."
                )

            if page.word_count != len(page.text.split()):

                raise DocumentRegistryError(
                    "Page word count mismatch."
                )

        if record.document.total_characters != sum(
            page.character_count for page in pages
        ):

            raise DocumentRegistryError(
                "Document character count mismatch."
            )

        if record.document.total_words != sum(
            page.word_count for page in pages
        ):

            raise DocumentRegistryError(
                "Document word count mismatch."
            )

        if not record.chunks:

            raise DocumentRegistryError(
                "Registered document contains no chunks."
            )

        page_map = {
            page.page_number: page
            for page in pages
        }

        chunk_ids = set()

        for index, chunk in enumerate(
            record.chunks
        ):

            if chunk.chunk_index != index:

                raise DocumentRegistryError(
                    "Invalid chunk index."
                )

            if chunk.chunk_id in chunk_ids:

                raise DocumentRegistryError(
                    "Duplicate chunk ID."
                )

            chunk_ids.add(chunk.chunk_id)

            if chunk.document_id != expected_id:

                raise DocumentRegistryError(
                    "Chunk document reference mismatch."
                )

            if chunk.filename != metadata.filename:

                raise DocumentRegistryError(
                    "Chunk filename mismatch."
                )

            if chunk.page_number not in page_map:

                raise DocumentRegistryError(
                    "Chunk references an unknown page."
                )

            page_text = page_map[
                chunk.page_number
            ].text

            if not (
                0 <= chunk.start_character
                < chunk.end_character
                <= len(page_text)
            ):

                raise DocumentRegistryError(
                    "Invalid chunk character offsets."
                )

            expected_text = page_text[
                chunk.start_character:
                chunk.end_character
            ]

            if chunk.text != expected_text:

                raise DocumentRegistryError(
                    "Chunk source text mismatch."
                )

            if chunk.character_count != len(chunk.text):

                raise DocumentRegistryError(
                    "Chunk character count mismatch."
                )

            if chunk.word_count != len(chunk.text.split()):

                raise DocumentRegistryError(
                    "Chunk word count mismatch."
                )

            expected_chunk_id = (
                DocumentChunker.generate_chunk_id(
                    expected_id,
                    chunk.page_number,
                    chunk.start_character,
                    chunk.end_character,
                    chunk.text,
                )
            )

            if chunk.chunk_id != expected_chunk_id:

                raise DocumentRegistryError(
                    "Chunk fingerprint mismatch."
                )

    # =====================================
    # ATOMIC DOCUMENT STORAGE
    # =====================================

    def save(
        self,
        record: RegisteredDocument,
    ) -> Path:

        document_id = (
            record.document.metadata.document_id
        )

        destination = self.get_document_path(
            document_id
        )

        self.validate_record(
            record,
            document_id,
        )

        if destination.exists():

            raise DuplicateDocumentError(
                "This document is already registered."
            )

        encoded = record.model_dump_json(
            indent=2,
        ).encode("utf-8")

        if len(encoded) > MAX_REGISTRY_FILE_SIZE:

            raise DocumentRegistryError(
                "Document registry record exceeds "
                "the storage limit."
            )

        temporary_path = None

        try:

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.directory,
                suffix=".tmp",
                delete=False,
            ) as temporary_file:

                temporary_path = Path(
                    temporary_file.name
                )

                temporary_file.write(encoded)

                temporary_file.flush()

                os.fsync(
                    temporary_file.fileno()
                )

            os.replace(
                temporary_path,
                destination,
            )

            return destination

        except OSError as exception:

            raise DocumentRegistryError(
                "Unable to save registered document."
            ) from exception

        finally:

            if (
                temporary_path is not None
                and temporary_path.exists()
            ):

                temporary_path.unlink(
                    missing_ok=True
                )

    # =====================================
    # DOCUMENT IMPORT
    # =====================================

    def import_document(
        self,
        file_path: str | Path,
    ) -> RegisteredDocument:

        document = self.extractor.extract(
            file_path
        )

        document_id = (
            document.metadata.document_id
        )

        destination = self.get_document_path(
            document_id
        )

        if destination.exists():

            raise DuplicateDocumentError(
                "A document with identical file content "
                "is already registered."
            )

        chunks = self.chunker.chunk(
            document
        )

        record = RegisteredDocument(
            registry_version=REGISTRY_VERSION,
            document=document,
            chunks=chunks,
        )

        self.save(record)

        return record

    # =====================================
    # DOCUMENT RESTORATION
    # =====================================

    def load(
        self,
        document_id: str,
    ) -> RegisteredDocument:

        path = self.get_document_path(
            document_id
        )

        if not path.is_file():

            raise DocumentNotFoundError(
                f"Document not found: {document_id}"
            )

        try:

            with path.open("rb") as document_file:

                raw = document_file.read(
                    MAX_REGISTRY_FILE_SIZE + 1
                )

            if len(raw) > MAX_REGISTRY_FILE_SIZE:

                raise DocumentRegistryError(
                    "Registry record exceeds "
                    "the storage limit."
                )

            payload = json.loads(
                raw.decode("utf-8")
            )

            record = RegisteredDocument.model_validate(
                payload,
                strict=True,
            )

            self.validate_record(
                record,
                document_id,
            )

            return record

        except DocumentRegistryError:

            raise

        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValidationError,
            RecursionError,
        ) as exception:

            raise DocumentRegistryError(
                "Unable to restore registered document."
            ) from exception

    # =====================================
    # DOCUMENT LISTING
    # =====================================

    def list_documents(self) -> list[dict]:

        documents = []

        for path in self.directory.glob("*.json"):

            record = self.load(
                path.stem
            )

            metadata = record.document.metadata

            documents.append({
                "document_id": metadata.document_id,

                "filename": metadata.filename,

                "file_format": metadata.file_format,

                "page_count": metadata.page_count,

                "total_words": (
                    record.document.total_words
                ),

                "total_chunks": len(record.chunks),

                "imported_at": metadata.imported_at,
            })

        documents.sort(
            key=lambda item: item["imported_at"],
            reverse=True,
        )

        return documents

    # =====================================
    # DOCUMENT DELETION
    # =====================================

    def delete(
        self,
        document_id: str,
    ) -> bool:

        path = self.get_document_path(
            document_id
        )

        try:

            path.unlink()

            return True

        except FileNotFoundError:

            return False

        except OSError as exception:

            raise DocumentRegistryError(
                "Unable to delete registered document."
            ) from exception
