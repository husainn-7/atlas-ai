
"""HTTP security response header regression tests."""

import pytest

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from backend.security import SecurityHeadersMiddleware
from core.config import MAX_REQUEST_BODY_BYTES


EXPECTED_HEADERS = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
    "permissions-policy":
        "camera=(), microphone=(), geolocation=()",
    "cross-origin-resource-policy": "same-origin",
}


@pytest.fixture
def client():

    from backend.api import app

    with TestClient(app) as test_client:

        yield test_client


@pytest.mark.parametrize(
    "name,value",
    list(EXPECTED_HEADERS.items()),
)
def test_security_header(client, name, value):

    response = client.get("/api/v1/health")

    assert response.status_code == 200

    assert response.headers[name] == value


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/api/v1/health",
        "/api/v1/system/info",
        "/api/v1/system/configuration",
    ],
)
def test_headers_across_endpoints(client, path):

    response = client.get(path)

    assert response.status_code == 200

    for name, value in EXPECTED_HEADERS.items():

        assert response.headers[name] == value


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/health",
        "/api/v1/system/info",
        "/api/v1/system/configuration",
    ],
)
def test_api_cache_disabled(client, path):

    response = client.get(path)

    assert response.headers["cache-control"] == "no-store"


def test_security_headers_on_not_found(client):

    response = client.get(
        "/api/v1/nonexistent"
    )

    assert response.status_code == 404

    for name, value in EXPECTED_HEADERS.items():

        assert response.headers[name] == value


def test_security_headers_on_origin_rejection(client):

    response = client.get(
        "/api/v1/health",
        headers={
            "Origin": "https://example.com",
        },
    )

    assert response.status_code == 403

    for name, value in EXPECTED_HEADERS.items():

        assert response.headers[name] == value


def test_security_headers_on_oversized_request(client):

    response = client.post(
        "/api/v1/research/structured",
        content=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
    )

    assert response.status_code == 413

    for name, value in EXPECTED_HEADERS.items():

        assert response.headers[name] == value


def test_security_headers_on_invalid_host(client):

    response = client.get(
        "/api/v1/health",
        headers={
            "Host": "example.com",
        },
    )

    assert response.status_code == 400

    for name, value in EXPECTED_HEADERS.items():

        assert response.headers[name] == value


def test_security_headers_are_not_duplicated(client):

    response = client.get("/api/v1/health")

    for name in EXPECTED_HEADERS:

        assert len(
            response.headers.get_list(name)
        ) == 1


def test_existing_security_headers_are_overridden():

    app = FastAPI()

    app.add_middleware(
        SecurityHeadersMiddleware
    )

    @app.get("/api/test")
    def endpoint():

        return JSONResponse(
            {"status": "ok"},
            headers={
                "X-Frame-Options": "SAMEORIGIN",
                "Cache-Control": "public",
            },
        )

    with TestClient(app) as client:

        response = client.get("/api/test")

        assert response.headers[
            "x-frame-options"
        ] == "DENY"

        assert response.headers[
            "cache-control"
        ] == "no-store"

        assert len(
            response.headers.get_list(
                "x-frame-options"
            )
        ) == 1


def test_non_api_cache_policy_preserved():

    app = FastAPI()

    app.add_middleware(
        SecurityHeadersMiddleware
    )

    @app.get("/asset")
    def endpoint():

        return JSONResponse(
            {"status": "ok"},
            headers={
                "Cache-Control": "public, max-age=60",
            },
        )

    with TestClient(app) as client:

        response = client.get("/asset")

        assert response.headers[
            "cache-control"
        ] == "public, max-age=60"
