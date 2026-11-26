
import hashlib

from core.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

from documents.schemas import (
    ExtractedDocument,
    DocumentChunk,
)

from documents.validator import DocumentError


class ChunkingError(DocumentError):
    pass


class DocumentChunker:

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP,
    ):

        if (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int)
            or chunk_size < 50
            or chunk_size > 10000
        ):

            raise ChunkingError(
                "Chunk size must be between "
                "50 and 10000 characters."
            )

        if (
            isinstance(overlap, bool)
            or not isinstance(overlap, int)
            or overlap < 0
            or overlap >= chunk_size
        ):

            raise ChunkingError(
                "Overlap must be non-negative "
                "and smaller than chunk size."
            )

        self.chunk_size = chunk_size

        self.overlap = overlap

    # =====================================
    # CHUNK IDENTIFICATION
    # =====================================

    @staticmethod
    def generate_chunk_id(
        document_id: str,
        page_number: int,
        start: int,
        end: int,
        text: str,
    ) -> str:

        identifier = (
            f"{document_id}:"
            f"{page_number}:"
            f"{start}:"
            f"{end}:"
            f"{text}"
        )

        return hashlib.sha256(
            identifier.encode("utf-8")
        ).hexdigest()

    # =====================================
    # NATURAL TEXT BOUNDARIES
    # =====================================

    def find_boundary(
        self,
        text: str,
        start: int,
        proposed_end: int,
    ) -> int:

        if proposed_end >= len(text):

            return len(text)

        minimum_boundary = start + max(
            self.overlap + 1,
            self.chunk_size // 2,
        )

        separators = (
            "\n\n",
            "\n",
            ". ",
            "! ",
            "? ",
            " ",
        )

        for separator in separators:

            position = text.rfind(
                separator,
                minimum_boundary,
                proposed_end,
            )

            if position != -1:

                return position + len(separator)

        return proposed_end

    # =====================================
    # DOCUMENT CHUNKING
    # =====================================

    def chunk(
        self,
        document: ExtractedDocument,
    ) -> list[DocumentChunk]:

        if not isinstance(
            document,
            ExtractedDocument,
        ):

            raise ChunkingError(
                "A validated extracted document "
                "is required."
            )

        chunks = []

        metadata = document.metadata

        for page in document.pages:

            text = page.text

            if not text.strip():

                continue

            start = 0

            while start < len(text):

                proposed_end = min(
                    start + self.chunk_size,
                    len(text),
                )

                end = self.find_boundary(
                    text,
                    start,
                    proposed_end,
                )

                raw_text = text[start:end]

                cleaned = raw_text.strip()

                if cleaned:

                    leading_spaces = (
                        len(raw_text)
                        - len(raw_text.lstrip())
                    )

                    trailing_spaces = (
                        len(raw_text)
                        - len(raw_text.rstrip())
                    )

                    actual_start = (
                        start + leading_spaces
                    )

                    actual_end = (
                        end - trailing_spaces
                    )

                    chunk = DocumentChunk(
                        chunk_id=self.generate_chunk_id(
                            metadata.document_id,
                            page.page_number,
                            actual_start,
                            actual_end,
                            cleaned,
                        ),

                        document_id=(
                            metadata.document_id
                        ),

                        filename=metadata.filename,

                        page_number=page.page_number,

                        chunk_index=len(chunks),

                        text=cleaned,

                        start_character=actual_start,

                        end_character=actual_end,

                        character_count=len(cleaned),

                        word_count=len(cleaned.split()),
                    )

                    chunks.append(chunk)

                if end >= len(text):

                    break

                next_start = max(
                    start + 1,
                    end - self.overlap,
                )

                # Prefer starting at a word boundary,
                # without skipping uncovered text.

                while (
                    next_start > start + 1
                    and not text[next_start - 1].isspace()
                    and not text[next_start].isspace()
                ):

                    next_start -= 1

                start = next_start

        if not chunks:

            raise ChunkingError(
                "Document contains no chunkable text."
            )

        return chunks

    # =====================================
    # CHUNK STATISTICS
    # =====================================

    @staticmethod
    def calculate_statistics(
        chunks: list[DocumentChunk],
    ) -> dict:

        if not chunks:

            return {
                "total_chunks": 0,
                "total_characters": 0,
                "total_words": 0,
                "average_chunk_size": 0,
                "minimum_chunk_size": 0,
                "maximum_chunk_size": 0,
                "pages_represented": 0,
            }

        lengths = [
            chunk.character_count
            for chunk in chunks
        ]

        return {
            "total_chunks": len(chunks),

            "total_characters": sum(lengths),

            "total_words": sum(
                chunk.word_count
                for chunk in chunks
            ),

            "average_chunk_size": round(
                sum(lengths) / len(lengths),
                2,
            ),

            "minimum_chunk_size": min(lengths),

            "maximum_chunk_size": max(lengths),

            "pages_represented": len({
                chunk.page_number
                for chunk in chunks
            }),
        }
