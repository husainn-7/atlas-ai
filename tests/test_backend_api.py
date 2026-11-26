
import pytest

from fastapi.testclient import TestClient

from backend.api import create_app

from core.config import (
    APP_NAME,
    APP_VERSION,
    AGENT_NAMES,
    EMBEDDING_DIMENSION,
)


@pytest.fixture
def client():

    with TestClient(create_app()) as instance:

        yield instance


def test_root_endpoint(client):

    response = client.get("/")

    assert response.status_code == 200

    assert response.json()["application"] == APP_NAME


def test_root_version(client):

    response = client.get("/")

    assert response.json()["version"] == APP_VERSION


def test_health_endpoint(client):

    response = client.get("/api/v1/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


def test_api_version(client):

    response = client.get("/api/v1/health")

    assert response.json()["api_version"] == "v1"


def test_system_information(client):

    response = client.get("/api/v1/system/info")

    assert response.status_code == 200

    assert response.json()["application"] == APP_NAME


def test_agent_information(client):

    data = client.get("/api/v1/system/info").json()

    assert data["agent_count"] == len(AGENT_NAMES)

    assert data["agents"] == list(AGENT_NAMES)


def test_embedding_information(client):

    data = client.get("/api/v1/system/info").json()

    assert data["embedding_dimensions"] == (
        EMBEDDING_DIMENSION
    )


def test_local_inference_configuration(client):

    data = client.get("/api/v1/system/info").json()

    assert data["inference_mode"] == "local"


def test_verification_disclaimer(client):

    data = client.get("/api/v1/system/info").json()

    assert data["independently_verified"] is False


def test_capabilities_endpoint(client):

    response = client.get(
        "/api/v1/system/capabilities"
    )

    assert response.status_code == 200


@pytest.mark.parametrize(
    "capability",
    [
        "structured_research",
        "multi_agent_research",
        "workflow_recovery",
        "document_intelligence",
        "semantic_retrieval",
        "retrieval_augmented_generation",
        "academic_search",
        "evidence_assessment",
        "persistent_research_memory",
        "json_export",
        "markdown_export",
    ],
)
def test_enabled_capabilities(client, capability):

    data = client.get(
        "/api/v1/system/capabilities"
    ).json()

    assert data[capability] is True


@pytest.mark.parametrize(
    "capability",
    [
        "automatic_research_saving",
        "automatic_external_search",
        "independent_factual_verification",
    ],
)
def test_disabled_capabilities(client, capability):

    data = client.get(
        "/api/v1/system/capabilities"
    ).json()

    assert data[capability] is False


def test_openapi_schema(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    assert response.json()["info"]["version"] == (
        APP_VERSION
    )


def test_swagger_documentation(client):

    response = client.get("/docs")

    assert response.status_code == 200


def test_redoc_documentation(client):

    response = client.get("/redoc")

    assert response.status_code == 200


def test_unknown_endpoint(client):

    response = client.get("/api/v1/unknown")

    assert response.status_code == 404


def test_invalid_http_method(client):

    response = client.post("/api/v1/health")

    assert response.status_code == 405


def test_application_factory():

    first = create_app()

    second = create_app()

    assert first is not second
