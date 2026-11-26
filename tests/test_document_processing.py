
import json

import pymupdf
import pytest

from documents.extractor import DocumentExtractor

from documents.chunker import (
    DocumentChunker,
    ChunkingError,
)

from documents.registry import (
    DocumentRegistry,
    DuplicateDocumentError,
    DocumentNotFoundError,
    DocumentRegistryError,
)

from documents.validator import (
    DocumentValidationError,
    DocumentExtractionError,
)


@pytest.fixture
def text_path(tmp_path):

    path = tmp_path / "research.txt"

    text = (
        "Artificial intelligence supports cybersecurity "
        "research through anomaly detection, behavioural "
        "analysis and pattern recognition. "
    ) * 30

    path.write_text(
        text,
        encoding="utf-8",
    )

    return path


@pytest.fixture
def extracted(text_path):

    return DocumentExtractor().extract(
        text_path
    )


@pytest.fixture
def registry(tmp_path):

    return DocumentRegistry(
        directory=tmp_path / "registry"
    )


# =========================================
# EXTRACTION TESTS
# =========================================

class TestExtraction:

    def test_text_extraction(
        self,
        extracted,
    ):

        assert extracted.metadata.file_format == "txt"

        assert extracted.metadata.page_count == 1

        assert extracted.total_words > 0

    def test_document_fingerprint(
        self,
        text_path,
    ):

        extractor = DocumentExtractor()

        first = extractor.extract(text_path)

        second = extractor.extract(text_path)

        assert (
            first.metadata.document_id
            == second.metadata.document_id
        )

    def test_markdown_extraction(
        self,
        tmp_path,
    ):

        path = tmp_path / "research.md"

        path.write_text(
            "# Research\n\nSample findings.",
            encoding="utf-8",
        )

        document = DocumentExtractor().extract(
            path
        )

        assert document.metadata.file_format == "md"

        assert "# Research" in document.pages[0].text

    def test_pdf_extraction(
        self,
        tmp_path,
    ):

        path = tmp_path / "research.pdf"

        with pymupdf.open() as pdf:

            for number in range(1, 4):

                page = pdf.new_page()

                page.insert_text(
                    (72, 72),
                    f"Research page {number}",
                )

            pdf.save(path)

        result = DocumentExtractor().extract(
            path
        )

        assert result.metadata.page_count == 3

        assert [
            page.page_number
            for page in result.pages
        ] == [1, 2, 3]

    def test_missing_file(
        self,
        tmp_path,
    ):

        with pytest.raises(
            DocumentValidationError
        ):

            DocumentExtractor().extract(
                tmp_path / "missing.txt"
            )

    def test_unsupported_extension(
        self,
        tmp_path,
    ):

        path = tmp_path / "invalid.exe"

        path.write_text("Invalid")

        with pytest.raises(
            DocumentValidationError
        ):

            DocumentExtractor().extract(path)

    def test_empty_file(
        self,
        tmp_path,
    ):

        path = tmp_path / "empty.txt"

        path.touch()

        with pytest.raises(
            DocumentValidationError
        ):

            DocumentExtractor().extract(path)

    def test_whitespace_only(
        self,
        tmp_path,
    ):

        path = tmp_path / "empty.txt"

        path.write_text("   \n   ")

        with pytest.raises(
            DocumentExtractionError
        ):

            DocumentExtractor().extract(path)

    def test_invalid_pdf(
        self,
        tmp_path,
    ):

        path = tmp_path / "fake.pdf"

        path.write_text("Not a PDF")

        with pytest.raises(
            DocumentValidationError
        ):

            DocumentExtractor().extract(path)

    def test_invalid_utf8(
        self,
        tmp_path,
    ):

        path = tmp_path / "invalid.txt"

        path.write_bytes(b"\xff\xfe\xff")

        with pytest.raises(
            DocumentExtractionError
        ):

            DocumentExtractor().extract(path)


# =========================================
# CHUNKING TESTS
# =========================================

class TestChunking:

    @pytest.mark.parametrize(
        "size,overlap",
        [
            (0, 0),
            (49, 10),
            (500, -1),
            (500, 500),
            (500, 600),
            (True, 0),
            (500, True),
            (10001, 0),
        ],
    )
    def test_invalid_configuration(
        self,
        size,
        overlap,
    ):

        with pytest.raises(ChunkingError):

            DocumentChunker(size, overlap)

    def test_multiple_chunks(
        self,
        extracted,
    ):

        chunks = DocumentChunker().chunk(
            extracted
        )

        assert len(chunks) > 1

    def test_chunk_size_limit(
        self,
        extracted,
    ):

        chunks = DocumentChunker(
            300,
            50,
        ).chunk(extracted)

        assert all(
            len(chunk.text) <= 300
            for chunk in chunks
        )

    def test_sequential_indexes(
        self,
        extracted,
    ):

        chunks = DocumentChunker().chunk(
            extracted
        )

        assert [
            chunk.chunk_index
            for chunk in chunks
        ] == list(range(len(chunks)))

    def test_source_offsets(
        self,
        extracted,
    ):

        chunks = DocumentChunker().chunk(
            extracted
        )

        text = extracted.pages[0].text

        for chunk in chunks:

            assert chunk.text == text[
                chunk.start_character:
                chunk.end_character
            ]

    def test_unique_chunk_ids(
        self,
        extracted,
    ):

        chunks = DocumentChunker().chunk(
            extracted
        )

        assert len({
            chunk.chunk_id
            for chunk in chunks
        }) == len(chunks)

    def test_deterministic_chunking(
        self,
        extracted,
    ):

        chunker = DocumentChunker()

        assert (
            chunker.chunk(extracted)
            == chunker.chunk(extracted)
        )

    def test_document_reference(
        self,
        extracted,
    ):

        chunks = DocumentChunker().chunk(
            extracted
        )

        assert all(
            chunk.document_id
            == extracted.metadata.document_id
            for chunk in chunks
        )

    def test_word_counts(
        self,
        extracted,
    ):

        chunks = DocumentChunker().chunk(
            extracted
        )

        assert all(
            chunk.word_count
            == len(chunk.text.split())
            for chunk in chunks
        )

    def test_overlapping_context(
        self,
        extracted,
    ):

        chunks = DocumentChunker(
            300,
            50,
        ).chunk(extracted)

        for previous, current in zip(
            chunks,
            chunks[1:],
        ):

            assert (
                current.start_character
                < previous.end_character
            )

    def test_complete_text_coverage(
        self,
        extracted,
    ):

        chunks = DocumentChunker().chunk(
            extracted
        )

        text = extracted.pages[0].text

        covered = set()

        for chunk in chunks:

            covered.update(
                range(
                    chunk.start_character,
                    chunk.end_character,
                )
            )

        assert all(
            character.isspace()
            or index in covered
            for index, character in enumerate(text)
        )

    def test_statistics(
        self,
        extracted,
    ):

        chunker = DocumentChunker()

        chunks = chunker.chunk(extracted)

        statistics = chunker.calculate_statistics(
            chunks
        )

        assert (
            statistics["total_chunks"]
            == len(chunks)
        )

        assert statistics["pages_represented"] == 1

    def test_empty_statistics(self):

        result = (
            DocumentChunker.calculate_statistics([])
        )

        assert result["total_chunks"] == 0


# =========================================
# DOCUMENT REGISTRY TESTS
# =========================================

class TestRegistry:

    def test_import_document(
        self,
        registry,
        text_path,
    ):

        record = registry.import_document(
            text_path
        )

        assert len(record.chunks) > 0

        document_id = (
            record.document.metadata.document_id
        )

        assert registry.get_document_path(
            document_id
        ).is_file()

    def test_duplicate_document(
        self,
        registry,
        text_path,
    ):

        registry.import_document(text_path)

        with pytest.raises(
            DuplicateDocumentError
        ):

            registry.import_document(text_path)

    def test_duplicate_renamed_file(
        self,
        registry,
        text_path,
        tmp_path,
    ):

        registry.import_document(text_path)

        duplicate = tmp_path / "renamed.txt"

        duplicate.write_bytes(
            text_path.read_bytes()
        )

        with pytest.raises(
            DuplicateDocumentError
        ):

            registry.import_document(duplicate)

    def test_restore_document(
        self,
        registry,
        text_path,
    ):

        imported = registry.import_document(
            text_path
        )

        restored = registry.load(
            imported.document.metadata.document_id
        )

        assert restored == imported

    def test_persistence_after_restart(
        self,
        registry,
        text_path,
    ):

        original = registry.import_document(
            text_path
        )

        restarted = DocumentRegistry(
            directory=registry.directory
        )

        restored = restarted.load(
            original.document.metadata.document_id
        )

        assert original == restored

    def test_document_listing(
        self,
        registry,
        text_path,
    ):

        registry.import_document(text_path)

        documents = registry.list_documents()

        assert len(documents) == 1

        assert documents[0]["filename"] == (
            text_path.name
        )

    def test_empty_registry(
        self,
        registry,
    ):

        assert registry.list_documents() == []

    def test_delete_document(
        self,
        registry,
        text_path,
    ):

        record = registry.import_document(
            text_path
        )

        document_id = (
            record.document.metadata.document_id
        )

        assert registry.delete(document_id)

        assert not registry.delete(document_id)

        assert registry.list_documents() == []

    def test_missing_document(
        self,
        registry,
    ):

        with pytest.raises(
            DocumentNotFoundError
        ):

            registry.load("a" * 64)

    @pytest.mark.parametrize(
        "document_id",
        [
            "../secret",
            "",
            "invalid",
            "A" * 64,
            "a" * 63,
        ],
    )
    def test_invalid_document_id(
        self,
        registry,
        document_id,
    ):

        with pytest.raises(
            DocumentRegistryError
        ):

            registry.get_document_path(document_id)

    def test_corrupted_registry(
        self,
        registry,
        text_path,
    ):

        record = registry.import_document(
            text_path
        )

        document_id = (
            record.document.metadata.document_id
        )

        path = registry.get_document_path(
            document_id
        )

        path.write_text("{invalid json")

        with pytest.raises(
            DocumentRegistryError
        ):

            registry.load(document_id)

    def test_modified_chunk_rejected(
        self,
        registry,
        text_path,
    ):

        record = registry.import_document(
            text_path
        )

        document_id = (
            record.document.metadata.document_id
        )

        path = registry.get_document_path(
            document_id
        )

        payload = json.loads(
            path.read_text(encoding="utf-8")
        )

        payload["chunks"][0]["text"] = (
            "Modified source text."
        )

        path.write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

        with pytest.raises(
            DocumentRegistryError
        ):

            registry.load(document_id)

    def test_no_temporary_files(
        self,
        registry,
        text_path,
    ):

        registry.import_document(text_path)

        assert list(
            registry.directory.glob("*.tmp")
        ) == []
