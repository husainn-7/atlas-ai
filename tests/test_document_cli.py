
from unittest.mock import patch

import pytest

from documents.cli import (
    display_documents,
    select_document,
    handle_document_import,
    handle_document_inspection,
    handle_document_deletion,
)

from documents.registry import DocumentRegistry


@pytest.fixture
def registry(tmp_path):

    return DocumentRegistry(
        directory=tmp_path / "registry"
    )


@pytest.fixture
def sample_file(tmp_path):

    path = tmp_path / "research.txt"

    path.write_text(
        "Artificial intelligence supports "
        "cybersecurity threat detection.",
        encoding="utf-8",
    )

    return path


@pytest.fixture
def registered(registry, sample_file):

    return registry.import_document(sample_file)


class TestDocumentImport:

    def test_successful_import(
        self, registry, sample_file, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=[str(sample_file), "y"],
        ):

            handle_document_import(registry)

        assert len(registry.list_documents()) == 1

        assert "Document imported successfully" in (
            capsys.readouterr().out
        )

    def test_empty_path(self, registry, capsys):

        with patch(
            "builtins.input",
            return_value="",
        ):

            handle_document_import(registry)

        assert registry.list_documents() == []

        assert "cancelled" in capsys.readouterr().out

    def test_cancelled_import(
        self, registry, sample_file
    ):

        with patch(
            "builtins.input",
            side_effect=[str(sample_file), "n"],
        ):

            handle_document_import(registry)

        assert registry.list_documents() == []

    def test_duplicate_import(
        self, registry, sample_file,
        registered, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=[str(sample_file), "y"],
        ):

            handle_document_import(registry)

        assert len(registry.list_documents()) == 1

        assert "Duplicate document" in (
            capsys.readouterr().out
        )

    def test_missing_document(
        self, registry, tmp_path, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=[
                str(tmp_path / "missing.txt"),
                "y",
            ],
        ):

            handle_document_import(registry)

        assert "Document import failed" in (
            capsys.readouterr().out
        )

    def test_interrupted_import(
        self, registry, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=KeyboardInterrupt,
        ):

            handle_document_import(registry)

        assert "interrupted" in (
            capsys.readouterr().out
        )


class TestDocumentListing:

    def test_empty_library(
        self, registry, capsys
    ):

        display_documents(registry)

        assert "No imported documents found" in (
            capsys.readouterr().out
        )

    def test_registered_document(
        self, registry, registered, capsys
    ):

        display_documents(registry)

        output = capsys.readouterr().out

        assert "research.txt" in output

        assert "Total documents: 1" in output

        assert registered.document.metadata.document_id in output


class TestDocumentSelection:

    def test_select_by_number(
        self, registry, registered
    ):

        with patch(
            "builtins.input",
            return_value="1",
        ):

            selected = select_document(registry)

        assert selected == (
            registered.document.metadata.document_id
        )

    def test_select_by_id(
        self, registry, registered
    ):

        document_id = (
            registered.document.metadata.document_id
        )

        with patch(
            "builtins.input",
            return_value=document_id,
        ):

            selected = select_document(registry)

        assert selected == document_id

    @pytest.mark.parametrize(
        "selection",
        ["0", "99", "-1", "invalid", "/exit"],
    )
    def test_invalid_selection(
        self, registry, registered, selection
    ):

        with patch(
            "builtins.input",
            return_value=selection,
        ):

            assert select_document(registry) is None

    def test_cancel_selection(
        self, registry, registered
    ):

        with patch(
            "builtins.input",
            return_value="",
        ):

            assert select_document(registry) is None

    def test_empty_library(self, registry):

        assert select_document(registry) is None


class TestDocumentInspection:

    def test_text_preview(
        self, registry, registered, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=["1", "1"],
        ):

            handle_document_inspection(registry)

        output = capsys.readouterr().out

        assert "EXTRACTED TEXT PREVIEW" in output

        assert "Artificial intelligence" in output

    def test_chunk_preview(
        self, registry, registered, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=["1", "2"],
        ):

            handle_document_inspection(registry)

        output = capsys.readouterr().out

        assert "DOCUMENT CHUNK PREVIEW" in output

        assert "Character offsets:" in output

        assert registered.chunks[0].chunk_id in output

    def test_return_to_menu(
        self, registry, registered, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=["1", "3"],
        ):

            handle_document_inspection(registry)

        output = capsys.readouterr().out

        assert "DOCUMENT SUMMARY" in output

        assert "DOCUMENT CHUNK PREVIEW" not in output

    def test_invalid_option(
        self, registry, registered, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=["1", "99"],
        ):

            handle_document_inspection(registry)

        assert "Invalid inspection option" in (
            capsys.readouterr().out
        )


class TestDocumentDeletion:

    def test_confirmed_deletion(
        self, registry, registered,
        sample_file, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=["1", "y"],
        ):

            handle_document_deletion(registry)

        assert registry.list_documents() == []

        assert sample_file.is_file()

        assert "Document deleted successfully" in (
            capsys.readouterr().out
        )

    def test_cancelled_deletion(
        self, registry, registered, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=["1", "n"],
        ):

            handle_document_deletion(registry)

        assert len(registry.list_documents()) == 1

        assert "Document deletion cancelled" in (
            capsys.readouterr().out
        )

    def test_empty_library(
        self, registry, capsys
    ):

        handle_document_deletion(registry)

        assert "No imported documents found" in (
            capsys.readouterr().out
        )

    def test_interrupted_deletion(
        self, registry, registered, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=KeyboardInterrupt,
        ):

            handle_document_deletion(registry)

        assert len(registry.list_documents()) == 1

        assert "interrupted" in (
            capsys.readouterr().out
        )
