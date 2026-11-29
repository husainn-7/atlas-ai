
"""Integrated API security regression tests for ATLAS AI."""

import pytest

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from backend.security import (
    RequestBodyLimitMiddleware,
    BrowserOriginMiddleware,
    SecurityHeadersMiddleware,
    RequestConcurrencyMiddleware,
    DOCUMENT_REQUEST_LIMIT,
    MEMORY_REQUEST_LIMIT,
)

from core.config import MAX_REQUEST_BODY_BYTES


@pytest.fixture
def client():

    from backend.api import create_app

    with TestClient(create_app()) as test_client:

        yield test_client


@pytest.fixture
def payload_client():

    app = FastAPI()

    @app.post("/api/v1/documents/import")
    @app.post("/api/v1/memory/save")
    @app.post("/api/v1/test")
    async def receive_payload(request: Request):

        size = 0

        async for chunk in request.stream():

            size += len(chunk)

        return {"size": size}

    app.add_middleware(RequestBodyLimitMiddleware)
    app.add_middleware(BrowserOriginMiddleware)
    app.add_middleware(RequestConcurrencyMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)

    with TestClient(app) as test_client:

        yield test_client


def test_all_security_middleware_registered():

    from backend.api import create_app

    app = create_app()

    registered = {
        middleware.cls
        for middleware in app.user_middleware
    }

    assert {
        RequestBodyLimitMiddleware,
        BrowserOriginMiddleware,
        SecurityHeadersMiddleware,
        RequestConcurrencyMiddleware,
    }.issubset(registered)


def test_security_middleware_execution_order():

    from backend.api import create_app

    app = create_app()

    order = [
        middleware.cls
        for middleware in app.user_middleware
    ]

    assert (
        order.index(SecurityHeadersMiddleware)
        < order.index(RequestConcurrencyMiddleware)
        < order.index(BrowserOriginMiddleware)
        < order.index(RequestBodyLimitMiddleware)
    )


def test_trusted_browser_health_request(client):

    response = client.get(
        "/api/v1/health",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Sec-Fetch-Site": "same-origin",
        },
    )

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"

    assert response.headers["cache-control"] == "no-store"

    assert response.headers["x-frame-options"] == "DENY"


def test_untrusted_origin_rejected_before_body(client):

    response = client.post(
        "/api/v1/research/structured",
        headers={
            "Origin": "https://example.com",
        },
        content=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
    )

    assert response.status_code == 403

    assert response.headers["x-content-type-options"] == "nosniff"


def test_trusted_origin_still_subject_to_body_limit(client):

    response = client.post(
        "/api/v1/research/structured",
        headers={
            "Origin": "http://127.0.0.1:5173",
        },
        content=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
    )

    assert response.status_code == 413

    assert response.headers["cache-control"] == "no-store"


def test_invalid_host_remains_rejected(client):

    response = client.get(
        "/api/v1/health",
        headers={
            "Host": "example.com",
        },
    )

    assert response.status_code == 400

    assert response.headers["x-frame-options"] == "DENY"


def test_invalid_research_request(client):

    response = client.post(
        "/api/v1/research/structured",
        json={"objective": ""},
    )

    assert response.status_code == 422

    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "path,limit",
    [
        (
            "/api/v1/test",
            MAX_REQUEST_BODY_BYTES,
        ),
        (
            "/api/v1/documents/import",
            DOCUMENT_REQUEST_LIMIT,
        ),
        (
            "/api/v1/memory/save",
            MEMORY_REQUEST_LIMIT,
        ),
    ],
)
def test_exact_payload_boundary(
    payload_client,
    path,
    limit,
):

    response = payload_client.post(
        path,
        content=b"x" * limit,
    )

    assert response.status_code == 200

    assert response.json()["size"] == limit


@pytest.mark.parametrize(
    "path,limit",
    [
        (
            "/api/v1/test",
            MAX_REQUEST_BODY_BYTES,
        ),
        (
            "/api/v1/documents/import",
            DOCUMENT_REQUEST_LIMIT,
        ),
        (
            "/api/v1/memory/save",
            MEMORY_REQUEST_LIMIT,
        ),
    ],
)
def test_oversized_payload_boundary(
    payload_client,
    path,
    limit,
):

    response = payload_client.post(
        path,
        content=b"x" * (limit + 1),
    )

    assert response.status_code == 413


def test_document_request_exceeds_standard_limit(
    payload_client,
):

    size = MAX_REQUEST_BODY_BYTES + 1

    response = payload_client.post(
        "/api/v1/documents/import",
        content=b"x" * size,
    )

    assert response.status_code == 200

    assert response.json()["size"] == size


def test_memory_request_exceeds_standard_limit(
    payload_client,
):

    size = MAX_REQUEST_BODY_BYTES + 1

    response = payload_client.post(
        "/api/v1/memory/save",
        content=b"x" * size,
    )

    assert response.status_code == 200

    assert response.json()["size"] == size


def test_health_after_repeated_rejections(client):

    for _ in range(10):

        response = client.get(
            "/api/v1/health",
            headers={
                "Origin": "https://example.com",
            },
        )

        assert response.status_code == 403

    response = client.get("/api/v1/health")

    assert response.status_code == 200


def test_swagger_remains_accessible(client):

    response = client.get("/docs")

    assert response.status_code == 200

    assert "text/html" in response.headers["content-type"]


def test_openapi_remains_accessible(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    assert "paths" in response.json()
