
from unittest.mock import Mock

import pytest

from fastapi import FastAPI

from fastapi.testclient import TestClient

from backend.research_routes import (
    create_research_router,
)

from backend.research_service import (
    ResearchBusyError,
    ResearchServiceError,
)


@pytest.fixture
def service():

    return Mock()


@pytest.fixture
def client(service):

    app = FastAPI()

    app.include_router(
        create_research_router(service)
    )

    with TestClient(app) as client:

        yield client


def test_ollama_health(client, service):

    service.health.return_value = {
        "service_available": True,
        "model_available": True,
    }

    response = client.get(
        "/api/v1/system/ollama"
    )

    assert response.status_code == 200

    assert response.json()["service_available"]

    service.health.assert_called_once_with("light")


def test_structured_research(client, service):

    service.structured_research.return_value = {
        "result": {
            "topic": "Cybersecurity"
        },
        "independently_verified": False,
    }

    response = client.post(
        "/api/v1/research/structured",
        json={
            "objective": "AI in cybersecurity"
        },
    )

    assert response.status_code == 200

    assert response.json()["result"]["topic"] == (
        "Cybersecurity"
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"objective": ""},
        {"objective": "a"},
        {"objective": "a" * 4001},
        {
            "objective": "Valid objective",
            "model": "unknown",
        },
        {
            "objective": "Valid objective",
            "unexpected": True,
        },
    ],
)
def test_invalid_research_request(
    client, service, payload
):

    response = client.post(
        "/api/v1/research/structured",
        json=payload,
    )

    assert response.status_code == 422

    service.structured_research.assert_not_called()


def test_busy_inference(client, service):

    service.structured_research.side_effect = (
        ResearchBusyError("Inference busy.")
    )

    response = client.post(
        "/api/v1/research/structured",
        json={
            "objective": "AI in cybersecurity"
        },
    )

    assert response.status_code == 409


def test_workflow_confirmation(client, service):

    response = client.post(
        "/api/v1/research/workflow",
        json={
            "objective": "AI in cybersecurity"
        },
    )

    assert response.status_code == 400

    service.workflow_research.assert_not_called()


def test_confirmed_workflow(client, service):

    service.workflow_research.return_value = {
        "result": {"title": "Research report"}
    }

    response = client.post(
        "/api/v1/research/workflow",
        json={
            "objective": "AI in cybersecurity",
            "confirmed": True,
        },
    )

    assert response.status_code == 200


def test_workflow_failure(client, service):

    service.workflow_research.side_effect = (
        ResearchServiceError("Failed")
    )

    response = client.post(
        "/api/v1/research/workflow",
        json={
            "objective": "AI in cybersecurity",
            "confirmed": True,
        },
    )

    assert response.status_code == 502


def test_external_search_confirmation(
    client, service
):

    response = client.post(
        "/api/v1/research/papers",
        json={
            "search": {
                "query": "Network intrusion detection",
                "providers": ["arxiv"],
                "max_results": 3,
            },
        },
    )

    assert response.status_code == 400

    service.academic_search.assert_not_called()


def test_confirmed_academic_search(
    client, service
):

    service.academic_search.return_value = {
        "total_sources": 0,
        "sources": [],
    }

    response = client.post(
        "/api/v1/research/papers",
        json={
            "search": {
                "query": "Network intrusion detection",
                "providers": ["arxiv"],
                "max_results": 3,
            },
            "confirmed": True,
        },
    )

    assert response.status_code == 200

    assert response.json()["total_sources"] == 0
