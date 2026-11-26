
from unittest.mock import Mock

import pytest

from fastapi import FastAPI

from fastapi.testclient import TestClient

from backend.api import create_app

from backend.document_routes import (
    create_document_router,
    validate_filename,
    MAX_UPLOAD_BYTES,
)

from backend.data_service import DataService

from backend.research_service import ResearchService


DOCUMENT_ID = "a" * 64

BASE = "/api/v1/documents"


@pytest.fixture
def registry():

    return Mock()


@pytest.fixture
def service():

    return DataService(ResearchService())


@pytest.fixture
def client(registry, service):

    app = FastAPI()

    app.include_router(
        create_document_router(
            data_service=service,
            registry_factory=lambda: registry,
        )
    )

    with TestClient(app) as instance:

        yield instance


def upload(
    client,
    filename="research.txt",
    content=b"Example cybersecurity research.",
    confirmed=True,
    content_type="application/octet-stream",
):

    return client.post(
        BASE + "/import",

        params={
            "filename": filename,
            "confirmed": confirmed,
        },

        content=content,

        headers={
            "Content-Type": content_type
        },
    )


@pytest.mark.parametrize(
    "filename",
    [
        "research.pdf",
        "research.txt",
        "research.md",
        "Cybersecurity Research.PDF",
        "paper.v2.pdf",
    ],
)
def test_valid_filename(filename):

    assert validate_filename(filename) == filename


@pytest.mark.parametrize(
    "filename",
    [
        "../research.pdf",
        "..\\research.pdf",
        "C:\\research.pdf",
        "folder/research.txt",
        "research.exe",
        "research.html",
        "research",
        "",
        "CON.txt",
        "NUL.pdf",
        "COM1.md",
        " research.pdf",
        "research.pdf ",
        "bad\x00name.txt",
    ],
)
def test_invalid_filename(filename):

    with pytest.raises(ValueError):

        validate_filename(filename)


def test_list_documents(client, registry):

    registry.list_documents.return_value = [
        {
            "document_id": DOCUMENT_ID,
            "filename": "research.txt",
        }
    ]

    response = client.get(BASE)

    assert response.status_code == 200

    assert response.json()["total_documents"] == 1


def test_empty_document_registry(client, registry):

    registry.list_documents.return_value = []

    response = client.get(BASE)

    assert response.json()["total_documents"] == 0


def test_successful_upload(client, registry):

    temporary_paths = []

    def import_document(path):

        assert path.name == "research.txt"

        assert path.read_bytes() == (
            b"Example cybersecurity research."
        )

        temporary_paths.append(path)

        return {
            "document_id": DOCUMENT_ID
        }

    registry.import_document.side_effect = (
        import_document
    )

    response = upload(client)

    assert response.status_code == 201

    assert response.json()["status"] == "imported"

    assert response.json()["index_rebuild_required"]

    assert not temporary_paths[0].exists()


def test_upload_confirmation(client, registry):

    response = upload(
        client,
        confirmed=False,
    )

    assert response.status_code == 400

    registry.import_document.assert_not_called()


def test_empty_upload(client, registry):

    response = upload(
        client,
        content=b"",
    )

    assert response.status_code == 400

    registry.import_document.assert_not_called()


def test_unsupported_format(client, registry):

    response = upload(
        client,
        filename="research.exe",
    )

    assert response.status_code == 400


def test_path_traversal(client, registry):

    response = upload(
        client,
        filename="../research.txt",
    )

    assert response.status_code == 400

    registry.import_document.assert_not_called()


def test_invalid_content_type(client, registry):

    response = upload(
        client,
        content_type="text/plain",
    )

    assert response.status_code == 415


def test_declared_upload_limit(client, registry):

    response = client.post(
        BASE + "/import",

        params={
            "filename": "research.txt",
            "confirmed": True,
        },

        content=b"small body",

        headers={
            "Content-Type": "application/octet-stream",
            "Content-Length": str(MAX_UPLOAD_BYTES + 1),
        },
    )

    assert response.status_code == 413

    registry.import_document.assert_not_called()


def test_stream_upload_limit(
    client,
    registry,
    monkeypatch,
):

    monkeypatch.setattr(
        "backend.document_routes.MAX_UPLOAD_BYTES",
        10,
    )

    response = upload(
        client,
        content=b"a" * 11,
    )

    assert response.status_code == 413

    registry.import_document.assert_not_called()


def test_inspect_document(client, registry):

    registry.load.return_value = {
        "filename": "research.txt"
    }

    response = client.get(
        f"{BASE}/{DOCUMENT_ID}"
    )

    assert response.status_code == 200

    assert response.json()["document"]["filename"] == (
        "research.txt"
    )


def test_missing_document(client, registry):

    registry.load.return_value = None

    response = client.get(
        f"{BASE}/{DOCUMENT_ID}"
    )

    assert response.status_code == 404


def test_invalid_identifier(client, registry):

    response = client.get(
        BASE + "/invalid"
    )

    assert response.status_code == 422

    registry.load.assert_not_called()


def test_delete_confirmation(client, registry):

    response = client.request(
        "DELETE",
        f"{BASE}/{DOCUMENT_ID}",
        json={"confirmed": False},
    )

    assert response.status_code == 400

    registry.delete.assert_not_called()


def test_delete_document(client, registry):

    registry.load.return_value = {
        "filename": "research.txt"
    }

    response = client.request(
        "DELETE",
        f"{BASE}/{DOCUMENT_ID}",
        json={"confirmed": True},
    )

    assert response.status_code == 200

    assert response.json()["index_rebuild_required"]

    registry.delete.assert_called_once_with(
        DOCUMENT_ID
    )


def test_delete_missing_document(client, registry):

    registry.load.return_value = None

    response = client.request(
        "DELETE",
        f"{BASE}/{DOCUMENT_ID}",
        json={"confirmed": True},
    )

    assert response.status_code == 404

    registry.delete.assert_not_called()


def test_busy_document_operation(client, service):

    lock = service.research_service._inference_lock

    lock.acquire()

    try:

        response = client.get(BASE)

        assert response.status_code == 409

    finally:

        lock.release()


def test_document_routes_registered():

    with TestClient(create_app()) as client:

        paths = client.get(
            "/openapi.json"
        ).json()["paths"]

    assert BASE in paths

    assert BASE + "/import" in paths

    assert BASE + "/{document_id}" in paths
