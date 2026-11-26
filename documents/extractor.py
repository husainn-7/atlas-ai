
import hashlib
import time
import unicodedata

from pathlib import Path
from datetime import datetime, timezone

import pymupdf

from core.config import (
    MAX_DOCUMENT_PAGES,
    MAX_DOCUMENT_SIZE_MB,
)

from documents.schemas import (
    DocumentMetadata,
    DocumentPage,
    ExtractedDocument,
)

from documents.validator import (
    DocumentError,
    DocumentValidator,
    DocumentExtractionError,
)


MAX_EXTRACTED_CHARACTERS = 5_000_000


class DocumentExtractor:

    def __init__(self):

        self.validator = DocumentValidator()

    # =====================================
    # TEXT NORMALISATION
    # =====================================

    @staticmethod
    def clean_text(text: str) -> str:

        text = unicodedata.normalize(
            "NFC",
            text,
        )

        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")
        text = text.replace("\x00", "")

        lines = [
            line.rstrip()
            for line in text.split("\n")
        ]

        return "\n".join(lines).strip()

    # =====================================
    # DOCUMENT FINGERPRINT
    # =====================================

    @staticmethod
    def fingerprint(content: bytes) -> str:

        return hashlib.sha256(content).hexdigest()

    # =====================================
    # PAGE CONSTRUCTION
    # =====================================

    def build_page(
        self,
        page_number: int,
        text: str,
    ) -> DocumentPage:

        cleaned = self.clean_text(text)

        return DocumentPage(
            page_number=page_number,
            text=cleaned,
            character_count=len(cleaned),
            word_count=len(cleaned.split()),
        )

    # =====================================
    # PDF EXTRACTION
    # =====================================

    def extract_pdf(self, content: bytes):

        pages = []

        warnings = []

        total_characters = 0

        with pymupdf.open(
            stream=content,
            filetype="pdf",
        ) as pdf:

            if pdf.needs_pass:

                raise DocumentExtractionError(
                    "Password-protected PDFs "
                    "are not supported."
                )

            if pdf.page_count == 0:

                raise DocumentExtractionError(
                    "PDF contains no pages."
                )

            if pdf.page_count > MAX_DOCUMENT_PAGES:

                raise DocumentExtractionError(
                    f"PDF exceeds the "
                    f"{MAX_DOCUMENT_PAGES}-page limit."
                )

            metadata = pdf.metadata or {}

            for index, page in enumerate(
                pdf,
                start=1,
            ):

                extracted = self.build_page(
                    index,
                    page.get_text("text", sort=True),
                )

                total_characters += (
                    extracted.character_count
                )

                if total_characters > MAX_EXTRACTED_CHARACTERS:

                    raise DocumentExtractionError(
                        "Extracted text exceeds "
                        "the processing limit."
                    )

                if not extracted.text:

                    warnings.append(
                        f"Page {index} contains no "
                        "extractable text. OCR may be required."
                    )

                pages.append(extracted)

        return (
            pages,
            metadata,
            warnings,
            "pymupdf",
        )

    # =====================================
    # TXT AND MARKDOWN EXTRACTION
    # =====================================

    def extract_text(self, content: bytes):

        try:

            text = content.decode("utf-8-sig")

        except UnicodeDecodeError as exception:

            raise DocumentExtractionError(
                "Text documents must use UTF-8 encoding."
            ) from exception

        if "\x00" in text:

            raise DocumentExtractionError(
                "Unexpected binary content in document."
            )

        if len(text) > MAX_EXTRACTED_CHARACTERS:

            raise DocumentExtractionError(
                "Text exceeds the processing limit."
            )

        page = self.build_page(1, text)

        return (
            [page],
            {},
            [],
            "utf-8",
        )

    # =====================================
    # DOCUMENT EXTRACTION PIPELINE
    # =====================================

    def extract(
        self,
        file_path: str | Path,
    ) -> ExtractedDocument:

        started_at = time.perf_counter()

        try:

            path = self.validator.validate(
                file_path
            )

            extension = path.suffix.lower()

            max_bytes = (
                MAX_DOCUMENT_SIZE_MB * 1024 * 1024
            )

            with path.open("rb") as document:

                content = document.read(max_bytes + 1)

            if not content:

                raise DocumentExtractionError(
                    "Document contains no data."
                )

            if len(content) > max_bytes:

                raise DocumentExtractionError(
                    "Document exceeds the size limit."
                )

            document_id = self.fingerprint(content)

            if extension == ".pdf":

                (
                    pages,
                    metadata,
                    warnings,
                    method,
                ) = self.extract_pdf(content)

            else:

                (
                    pages,
                    metadata,
                    warnings,
                    method,
                ) = self.extract_text(content)

            total_characters = sum(
                page.character_count
                for page in pages
            )

            total_words = sum(
                page.word_count
                for page in pages
            )

            if total_words == 0:

                raise DocumentExtractionError(
                    "No extractable text was found. "
                    "Scanned PDFs may require OCR."
                )

            document_metadata = DocumentMetadata(
                document_id=document_id,
                filename=path.name,
                file_format=extension.lstrip("."),
                file_size_bytes=len(content),
                page_count=len(pages),
                title=metadata.get("title") or None,
                author=metadata.get("author") or None,

                imported_at=datetime.now(
                    timezone.utc
                ).isoformat(),

                extraction_method=method,
            )

            return ExtractedDocument(
                metadata=document_metadata,
                pages=pages,
                total_characters=total_characters,
                total_words=total_words,

                extraction_duration_seconds=round(
                    time.perf_counter() - started_at,
                    4,
                ),

                warnings=warnings,
            )

        except DocumentError:

            raise

        except Exception as exception:

            raise DocumentExtractionError(
                f"Document extraction failed: "
                f"{type(exception).__name__}: "
                f"{exception}"
            ) from exception
