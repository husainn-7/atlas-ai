
"""Regression tests for the ATLAS AI configuration API."""

import pytest

from fastapi.testclient import TestClient

from backend.api import app
from core import config as core_config


ENDPOINT = "/api/v1/system/configuration"

EXPECTED_CATEGORIES = {
    "application",
    "models",
    "generation",
    "research",
    "agents",
    "documents",
    "retrieval",
    "memory",
    "academic_search",
    "privacy",
    "backend",
}


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def configuration(client):
    response = client.get(ENDPOINT)

    assert response.status_code == 200

    return response.json()


def test_configuration_endpoint_available(client):
    response = client.get(ENDPOINT)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/json"
    )


def test_configuration_read_only(configuration):
    assert configuration["configuration_mode"] == "read_only"


def test_configuration_categories(configuration):
    categories = set(configuration) - {
        "configuration_mode",
        "configuration_notes",
    }

    assert categories == EXPECTED_CATEGORIES


@pytest.mark.parametrize(
    "category",
    sorted(EXPECTED_CATEGORIES),
)
def test_configuration_category_not_empty(
    configuration,
    category,
):
    section = configuration[category]

    assert isinstance(section, dict)
    assert section


def test_application_name_matches_backend(configuration):
    assert (
        configuration["application"]["name"]
        == core_config.APP_NAME
    )


def test_application_version_matches_backend(configuration):
    assert (
        configuration["application"]["version"]
        == core_config.APP_VERSION
    )


def test_primary_model_matches_backend(configuration):
    assert (
        configuration["models"]["primary_model"]
        == core_config.PRIMARY_MODEL
    )


def test_lightweight_model_matches_backend(configuration):
    assert (
        configuration["models"]["lightweight_model"]
        == core_config.LIGHTWEIGHT_MODEL
    )


def test_ollama_endpoint_matches_backend(configuration):
    assert (
        configuration["models"]["base_url"]
        == core_config.OLLAMA_BASE_URL
    )


def test_local_inference_mode(configuration):
    assert configuration["models"]["inference_mode"] == "local"


def test_default_temperature_matches_backend(configuration):
    assert (
        configuration["generation"]["default_temperature"]
        == core_config.DEFAULT_TEMPERATURE
    )


def test_context_window_matches_backend(configuration):
    assert (
        configuration["generation"]["context_window"]
        == core_config.CONTEXT_WINDOW
    )


def test_agent_count_matches_backend(configuration):
    assert (
        configuration["agents"]["agent_count"]
        == len(core_config.AGENT_NAMES)
    )


def test_agent_names_match_backend(configuration):
    assert (
        configuration["agents"]["agent_names"]
        == list(core_config.AGENT_NAMES)
    )


def test_document_formats_match_backend(configuration):
    assert set(
        configuration["documents"]["supported_formats"]
    ) == set(core_config.SUPPORTED_DOCUMENT_TYPES)


def test_embedding_model_matches_backend(configuration):
    assert (
        configuration["retrieval"]["embedding_model"]
        == core_config.EMBEDDING_MODEL
    )


def test_embedding_dimensions_match_backend(configuration):
    assert (
        configuration["retrieval"]["embedding_dimensions"]
        == core_config.EMBEDDING_DIMENSION
    )


def test_retrieval_top_k_matches_backend(configuration):
    assert (
        configuration["retrieval"]["default_top_k"]
        == core_config.RETRIEVAL_TOP_K
    )


def test_memory_storage_engine(configuration):
    assert configuration["memory"]["storage_engine"] == "SQLite"


def test_vector_storage_engine(configuration):
    assert configuration["retrieval"]["vector_store"] == "FAISS"


def test_database_filename_does_not_expose_path(configuration):
    filename = configuration["memory"]["database_file"]

    assert filename == "atlas.db"
    assert "/" not in filename
    assert "\\" not in filename


def test_vector_filename_does_not_expose_path(configuration):
    filename = configuration["retrieval"]["vector_index_file"]

    assert filename == "atlas_vectors.npz"
    assert "/" not in filename
    assert "\\" not in filename


@pytest.mark.parametrize(
    "policy",
    [
        "automatic_research_saving",
        "automatic_history_storage",
        "default_external_search",
        "automatic_agent_search",
        "command_execution_allowed",
        "external_memory_sync_allowed",
        "automatic_pdf_download",
        "independent_factual_verification",
    ],
)
def test_disabled_privacy_defaults(
    configuration,
    policy,
):
    assert configuration["privacy"][policy] is False


@pytest.mark.parametrize(
    "policy",
    [
        "source_citations_required",
        "save_confirmation_required",
        "delete_confirmation_required",
        "external_search_confirmation_required",
        "https_required",
    ],
)
def test_required_privacy_defaults(
    configuration,
    policy,
):
    assert configuration["privacy"][policy] is True


def test_academic_providers(configuration):
    assert set(
        configuration["academic_search"]["supported_providers"]
    ) == {"arxiv", "crossref"}


def test_academic_endpoints_use_https(configuration):
    academic = configuration["academic_search"]

    assert academic["arxiv_endpoint"].startswith("https://")
    assert academic["crossref_endpoint"].startswith("https://")


def test_configuration_updates_not_supported(configuration):
    assert (
        configuration["backend"]["configuration_updates_supported"]
        is False
    )


@pytest.mark.parametrize(
    "method",
    ["POST", "PUT", "PATCH", "DELETE"],
)
def test_configuration_rejects_write_methods(client, method):
    response = client.request(
        method,
        ENDPOINT,
        json={"default_temperature": 0.9},
    )

    assert response.status_code == 405


def test_configuration_registered_in_openapi(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert ENDPOINT in schema["paths"]
    assert set(schema["paths"][ENDPOINT]) == {"get"}


def test_configuration_notes_available(configuration):
    notes = configuration["configuration_notes"]

    assert isinstance(notes, list)
    assert notes

    assert all(
        isinstance(note, str) and note.strip()
        for note in notes
    )


def test_configuration_discloses_request_limit_scope(
    configuration,
):
    notes = " ".join(
        configuration["configuration_notes"]
    ).lower()

    assert "request body limit" in notes
    assert "middleware enforcement" in notes


def test_configuration_discloses_verification_limit(
    configuration,
):
    notes = " ".join(
        configuration["configuration_notes"]
    ).lower()

    assert "not independently factually verified" in notes


def test_configuration_response_stable(client):
    first = client.get(ENDPOINT)
    second = client.get(ENDPOINT)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()


# =========================================
# REQUEST SECURITY CONFIGURATION
# =========================================

class TestRequestSecurityConfiguration:

    @staticmethod
    def get_backend_configuration():

        from fastapi.testclient import TestClient
        from backend.api import app

        with TestClient(app) as client:

            response = client.get(
                "/api/v1/system/configuration"
            )

            assert response.status_code == 200

            return response.json()["backend"]

    def test_request_body_limit_enforced(self):

        backend = self.get_backend_configuration()

        assert backend["request_body_limit_enforced"] is True

    def test_default_request_body_limit(self):

        from core.config import MAX_REQUEST_BODY_BYTES

        backend = self.get_backend_configuration()

        assert (
            backend["configured_request_body_limit_bytes"]
            == MAX_REQUEST_BODY_BYTES
            == 1024 * 1024
        )

    def test_document_request_body_limit(self):

        from backend.security import DOCUMENT_REQUEST_LIMIT

        backend = self.get_backend_configuration()

        assert (
            backend["document_request_limit_bytes"]
            == DOCUMENT_REQUEST_LIMIT
            == 20 * 1024 * 1024
        )

    def test_memory_request_body_limit(self):

        from backend.security import MEMORY_REQUEST_LIMIT

        backend = self.get_backend_configuration()

        assert (
            backend["memory_request_limit_bytes"]
            == MEMORY_REQUEST_LIMIT
            == 12 * 1024 * 1024
        )

    def test_memory_request_allows_serialisation_overhead(self):

        from memory.config import MAX_RECORD_BYTES

        backend = self.get_backend_configuration()

        assert (
            backend["memory_request_limit_bytes"]
            > MAX_RECORD_BYTES
        )

    def test_document_limit_exceeds_default_limit(self):

        backend = self.get_backend_configuration()

        assert (
            backend["document_request_limit_bytes"]
            > backend["configured_request_body_limit_bytes"]
        )
