
"""Browser origin security regression tests."""

import asyncio

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.security import (
    BrowserOriginMiddleware,
    TRUSTED_BROWSER_ORIGINS,
)


@pytest.fixture
def client():

    app = FastAPI()

    app.add_middleware(
        BrowserOriginMiddleware
    )

    @app.get("/health")
    def health():

        return {"status": "healthy"}

    @app.post("/operation")
    def operation():

        return {"status": "accepted"}

    @app.delete("/operation")
    def delete_operation():

        return {"status": "deleted"}

    with TestClient(app) as test_client:

        yield test_client


@pytest.mark.parametrize(
    "origin",
    sorted(TRUSTED_BROWSER_ORIGINS),
)
def test_trusted_browser_origins(client, origin):

    response = client.post(
        "/operation",
        headers={"Origin": origin},
    )

    assert response.status_code == 200


@pytest.mark.parametrize(
    "origin",
    [
        "https://example.com",
        "http://example.com",
        "null",
        "http://127.0.0.1:9999",
        "http://localhost:9999",
        "https://localhost:5173",
        "http://localhost.evil.example:5173",
        "http://127.0.0.1.evil.example:5173",
        "http://localhost:5173/",
        "",
    ],
)
def test_untrusted_browser_origins(client, origin):

    response = client.post(
        "/operation",
        headers={"Origin": origin},
    )

    assert response.status_code == 403


def test_terminal_request_without_origin(client):

    response = client.post("/operation")

    assert response.status_code == 200


def test_health_without_origin(client):

    response = client.get("/health")

    assert response.status_code == 200


def test_cross_site_without_origin(client):

    response = client.post(
        "/operation",
        headers={
            "Sec-Fetch-Site": "cross-site",
        },
    )

    assert response.status_code == 403


def test_cross_site_with_trusted_origin(client):

    response = client.post(
        "/operation",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Sec-Fetch-Site": "cross-site",
        },
    )

    assert response.status_code == 403


@pytest.mark.parametrize(
    "fetch_site",
    [
        "same-origin",
        "same-site",
        "none",
    ],
)
def test_acceptable_fetch_sites(client, fetch_site):

    response = client.get(
        "/health",
        headers={
            "Sec-Fetch-Site": fetch_site,
        },
    )

    assert response.status_code == 200


def test_invalid_fetch_site(client):

    response = client.get(
        "/health",
        headers={
            "Sec-Fetch-Site": "invalid",
        },
    )

    assert response.status_code == 400


def test_untrusted_delete_request(client):

    response = client.delete(
        "/operation",
        headers={
            "Origin": "https://example.com",
        },
    )

    assert response.status_code == 403


def test_untrusted_get_request(client):

    response = client.get(
        "/health",
        headers={
            "Origin": "https://example.com",
        },
    )

    assert response.status_code == 403


def test_untrusted_preflight_request(client):

    response = client.options(
        "/operation",
        headers={
            "Origin": "https://example.com",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 403


async def execute_raw_request(headers):

    statuses = []

    called = False

    async def application(scope, receive, send):

        nonlocal called

        called = True

        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [],
        })

        await send({
            "type": "http.response.body",
            "body": b"",
        })

    async def receive():

        return {
            "type": "http.disconnect",
        }

    async def send(message):

        if message["type"] == "http.response.start":

            statuses.append(message["status"])

    middleware = BrowserOriginMiddleware(
        application
    )

    await middleware(
        {
            "type": "http",
            "method": "POST",
            "path": "/operation",
            "headers": headers,
        },
        receive,
        send,
    )

    return statuses, called


def test_duplicate_origin_headers():

    statuses, called = asyncio.run(
        execute_raw_request([
            (
                b"origin",
                b"http://127.0.0.1:5173",
            ),
            (
                b"origin",
                b"https://example.com",
            ),
        ])
    )

    assert statuses == [400]
    assert called is False


def test_duplicate_fetch_site_headers():

    statuses, called = asyncio.run(
        execute_raw_request([
            (
                b"sec-fetch-site",
                b"same-origin",
            ),
            (
                b"sec-fetch-site",
                b"cross-site",
            ),
        ])
    )

    assert statuses == [400]
    assert called is False


def test_invalid_origin_encoding():

    statuses, called = asyncio.run(
        execute_raw_request([
            (b"origin", b"\xff"),
        ])
    )

    assert statuses == [400]
    assert called is False


def test_rejected_request_does_not_reach_endpoint():

    statuses, called = asyncio.run(
        execute_raw_request([
            (
                b"origin",
                b"https://example.com",
            ),
        ])
    )

    assert statuses == [403]
    assert called is False


def test_actual_atlas_application_rejects_origin():

    from backend.api import app

    with TestClient(app) as client:

        response = client.get(
            "/api/v1/health",
            headers={
                "Origin": "https://example.com",
            },
        )

        assert response.status_code == 403


def test_actual_atlas_application_accepts_origin():

    from backend.api import app

    with TestClient(app) as client:

        response = client.get(
            "/api/v1/health",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Sec-Fetch-Site": "same-origin",
            },
        )

        assert response.status_code == 200


def test_actual_atlas_swagger_available():

    from backend.api import app

    with TestClient(app) as client:

        response = client.get(
            "/docs",
            headers={
                "Sec-Fetch-Site": "none",
            },
        )

        assert response.status_code == 200
