
from unittest.mock import Mock

import pytest

from fastapi import FastAPI

from fastapi.testclient import TestClient

from backend.api import create_app

from backend.data_routes import create_data_router

from backend.memory_routes import create_memory_router

from backend.data_service import DataService

from backend.research_service import (
    ResearchService,
    ResearchBusyError,
)

from memory.database import MemoryDatabase

from memory.repository import ResearchRepository

from memory.exporter import ResearchExporter


@pytest.fixture
def service():

    return Mock()


@pytest.fixture
def data_client(service):

    app = FastAPI()

    app.include_router(
        create_data_router(service)
    )

    with TestClient(app) as client:

        yield client


@pytest.fixture
def repository(tmp_path):

    return ResearchRepository(
        MemoryDatabase(
            tmp_path / "atlas.db"
        )
    )


@pytest.fixture
def memory_client(repository, tmp_path):

    app = FastAPI()

    app.include_router(
        create_memory_router(

            repository_factory=lambda: repository,

            exporter_factory=lambda repo: (
                ResearchExporter(
                    repo,
                    export_directory=(
                        tmp_path / "reports"
                    ),
                )
            ),
        )
    )

    with TestClient(app) as client:

        yield client


@pytest.fixture
def research_payload():

    return {
        "record_type": "structured_answer",

        "query": "AI in cybersecurity",

        "payload": {
            "topic": "Cybersecurity",

            "summary": (
                "AI can detect anomalous activity."
            ),

            "key_points": [
                "Network anomaly detection."
            ],

            "limitations": [
                "Independent verification required."
            ],
        },

        "tags": ["AI"],

        "confirmed": True,
    }


@pytest.fixture
def saved_id(memory_client, research_payload):

    response = memory_client.post(
        "/api/v1/memory/save",
        json=research_payload,
    )

    assert response.status_code == 201

    return response.json()["record_id"]


# =========================================
# RETRIEVAL AND EVIDENCE ROUTES
# =========================================

def test_index_confirmation(
    data_client, service
):

    response = data_client.post(
        "/api/v1/retrieval/index",
        json={},
    )

    assert response.status_code == 400

    service.build_index.assert_not_called()


def test_build_index(
    data_client, service
):

    service.build_index.return_value = {
        "status": "success"
    }

    response = data_client.post(
        "/api/v1/retrieval/index",

        json={"confirmed": True},
    )

    assert response.status_code == 200


def test_semantic_search(
    data_client, service
):

    service.semantic_search.return_value = {
        "results": [],
        "retrieved_count": 0,
    }

    response = data_client.post(
        "/api/v1/retrieval/search",

        json={"query": "Cybersecurity"},
    )

    assert response.status_code == 200


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "a" * 4001},
        {"query": "AI", "top_k": 0},
        {"query": "AI", "top_k": 21},
        {"query": "AI", "minimum_score": 2},
    ],
)
def test_invalid_search(
    data_client, service, payload
):

    response = data_client.post(
        "/api/v1/retrieval/search",
        json=payload,
    )

    assert response.status_code == 422

    service.semantic_search.assert_not_called()


def test_rag_confirmation(
    data_client, service
):

    response = data_client.post(
        "/api/v1/retrieval/rag",

        json={"query": "Cybersecurity"},
    )

    assert response.status_code == 400

    service.grounded_answer.assert_not_called()


def test_rag_response(
    data_client, service
):

    service.grounded_answer.return_value = {
        "status": "insufficient_evidence"
    }

    response = data_client.post(
        "/api/v1/retrieval/rag",

        json={
            "query": "Cybersecurity",
            "confirmed": True,
        },
    )

    assert response.status_code == 200


def test_evidence_confirmation(
    data_client, service
):

    response = data_client.post(
        "/api/v1/evidence/assess",

        json={
            "claim": "AI detects anomalies."
        },
    )

    assert response.status_code == 400

    service.assess_evidence.assert_not_called()


def test_external_confirmation(
    data_client, service
):

    response = data_client.post(
        "/api/v1/evidence/assess",

        json={
            "claim": "AI detects anomalies.",
            "source": "academic",
            "confirmed": True,
        },
    )

    assert response.status_code == 400

    service.assess_evidence.assert_not_called()


def test_local_evidence(
    data_client, service
):

    service.assess_evidence.return_value = {
        "assessments": [],
        "independently_verified": False,
    }

    response = data_client.post(
        "/api/v1/evidence/assess",

        json={
            "claim": "AI detects anomalies.",
            "confirmed": True,
        },
    )

    assert response.status_code == 200


def test_busy_data_service(
    data_client, service
):

    service.semantic_search.side_effect = (
        ResearchBusyError("Busy")
    )

    response = data_client.post(
        "/api/v1/retrieval/search",

        json={"query": "Cybersecurity"},
    )

    assert response.status_code == 409


# =========================================
# SHARED INFERENCE LOCK
# =========================================

def test_shared_operation_lock():

    research = ResearchService()

    data = DataService(research)

    research._inference_lock.acquire()

    try:

        with pytest.raises(ResearchBusyError):

            with data.exclusive_operation():

                pass

    finally:

        research._inference_lock.release()


def test_lock_released_after_failure():

    research = ResearchService()

    data = DataService(research)

    with pytest.raises(RuntimeError):

        with data.exclusive_operation():

            raise RuntimeError("Test failure")

    assert not research._inference_lock.locked()


# =========================================
# REAL SQLITE MEMORY OPERATIONS
# =========================================

def test_memory_statistics(memory_client):

    response = memory_client.get(
        "/api/v1/memory/stats"
    )

    assert response.status_code == 200

    assert response.json()["total_records"] == 0


def test_memory_save(
    memory_client, repository, saved_id
):

    assert repository.exists(saved_id)


def test_save_requires_confirmation(
    memory_client, research_payload
):

    research_payload["confirmed"] = False

    response = memory_client.post(
        "/api/v1/memory/save",

        json=research_payload,
    )

    assert response.status_code == 400


def test_invalid_saved_payload(
    memory_client, research_payload
):

    research_payload["payload"] = {
        "invalid": True
    }

    response = memory_client.post(
        "/api/v1/memory/save",

        json=research_payload,
    )

    assert response.status_code == 422


def test_memory_history(
    memory_client, saved_id
):

    response = memory_client.post(
        "/api/v1/memory/history",

        json={
            "search_text": "cybersecurity"
        },
    )

    assert response.status_code == 200

    assert response.json()["total_matches"] == 1


def test_restore_record(
    memory_client, saved_id
):

    response = memory_client.get(
        f"/api/v1/memory/records/{saved_id}"
    )

    assert response.status_code == 200

    assert response.json()["payload"]["topic"] == (
        "Cybersecurity"
    )


def test_restore_missing_record(memory_client):

    response = memory_client.get(
        "/api/v1/memory/records/" + "a" * 32
    )

    assert response.status_code == 404


def test_delete_confirmation(
    memory_client, saved_id
):

    response = memory_client.request(
        "DELETE",

        f"/api/v1/memory/records/{saved_id}",

        json={"confirmed": False},
    )

    assert response.status_code == 400


def test_delete_record(
    memory_client, repository, saved_id
):

    response = memory_client.request(
        "DELETE",

        f"/api/v1/memory/records/{saved_id}",

        json={"confirmed": True},
    )

    assert response.status_code == 200

    assert not repository.exists(saved_id)


@pytest.mark.parametrize(
    "file_format, extension",
    [
        ("json", ".json"),
        ("markdown", ".md"),
    ],
)
def test_memory_export(
    memory_client,
    saved_id,
    tmp_path,
    file_format,
    extension,
):

    response = memory_client.post(
        "/api/v1/memory/export",

        json={
            "record_id": saved_id,
            "file_format": file_format,
            "confirmed": True,
        },
    )

    assert response.status_code == 200

    assert (
        tmp_path / "reports"
        / f"{saved_id}{extension}"
    ).exists()


# =========================================
# APPLICATION REGISTRATION
# =========================================

def test_data_routes_registered():

    with TestClient(create_app()) as client:

        paths = client.get(
            "/openapi.json"
        ).json()["paths"]

    assert "/api/v1/retrieval/search" in paths

    assert "/api/v1/evidence/assess" in paths

    assert "/api/v1/memory/save" in paths


def test_untrusted_host_rejected():

    with TestClient(create_app()) as client:

        response = client.get(
            "/api/v1/health",

            headers={
                "Host": "untrusted.example"
            },
        )

    assert response.status_code == 400
