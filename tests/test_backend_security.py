
"""Request body security regression tests."""

import asyncio

import pytest

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from backend.security import (
    RequestBodyLimitMiddleware,
    DOCUMENT_REQUEST_LIMIT,
    MEMORY_REQUEST_LIMIT,
)

from core.config import MAX_REQUEST_BODY_BYTES


@pytest.fixture
def client():

    app = FastAPI()

    app.add_middleware(
        RequestBodyLimitMiddleware
    )

    @app.post("/echo")
    async def echo(request: Request):

        body = await request.body()

        return {"size": len(body)}

    return TestClient(app)


def test_empty_request(client):

    response = client.post("/echo")

    assert response.status_code == 200
    assert response.json()["size"] == 0


def test_valid_request(client):

    response = client.post(
        "/echo",
        content=b"atlas",
    )

    assert response.status_code == 200
    assert response.json()["size"] == 5


def test_exact_request_limit(client):

    response = client.post(
        "/echo",
        content=b"x" * MAX_REQUEST_BODY_BYTES,
    )

    assert response.status_code == 200

    assert (
        response.json()["size"]
        == MAX_REQUEST_BODY_BYTES
    )


def test_oversized_request(client):

    response = client.post(
        "/echo",
        content=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
    )

    assert response.status_code == 413


def test_streamed_request(client):

    def chunks():

        yield b"atlas"
        yield b"research"

    response = client.post(
        "/echo",
        content=chunks(),
    )

    assert response.status_code == 200
    assert response.json()["size"] == 13


def test_oversized_streamed_request(client):

    def chunks():

        yield b"x" * MAX_REQUEST_BODY_BYTES
        yield b"x"

    response = client.post(
        "/echo",
        content=chunks(),
    )

    assert response.status_code == 413


@pytest.mark.parametrize(
    "path,method,expected",
    [
        (
            "/api/v1/documents/import",
            "POST",
            DOCUMENT_REQUEST_LIMIT,
        ),
        (
            "/api/v1/documents/import/",
            "POST",
            DOCUMENT_REQUEST_LIMIT,
        ),
        (
            "/api/v1/memory/save",
            "POST",
            MEMORY_REQUEST_LIMIT,
        ),
        (
            "/api/v1/documents/import",
            "GET",
            MAX_REQUEST_BODY_BYTES,
        ),
        (
            "/api/v1/research/workflow",
            "POST",
            MAX_REQUEST_BODY_BYTES,
        ),
        (
            "/api/v1/memory/history",
            "POST",
            MAX_REQUEST_BODY_BYTES,
        ),
        (
            "/unknown",
            "POST",
            MAX_REQUEST_BODY_BYTES,
        ),
    ],
)
def test_endpoint_specific_limits(
    path, method, expected
):

    scope = {
        "path": path,
        "method": method,
    }

    assert (
        RequestBodyLimitMiddleware
        .get_request_limit(scope)
        == expected
    )


async def execute_raw_request(headers, chunks):

    messages = []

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

    incoming = iter(chunks)

    async def receive():

        return next(
            incoming,
            {"type": "http.disconnect"},
        )

    async def send(message):

        messages.append(message)

    middleware = RequestBodyLimitMiddleware(
        application
    )

    await middleware(
        {
            "type": "http",
            "method": "POST",
            "path": "/echo",
            "headers": headers,
        },
        receive,
        send,
    )

    statuses = [
        message["status"]
        for message in messages
        if message["type"] == "http.response.start"
    ]

    return statuses, called


@pytest.mark.parametrize(
    "value",
    [
        b"-1",
        b"abc",
        b"",
        b"1.5",
        b"+5",
        b"5, 5",
        b" 5",
    ],
)
def test_invalid_content_length(value):

    statuses, called = asyncio.run(
        execute_raw_request(
            [(b"content-length", value)],
            [],
        )
    )

    assert statuses == [400]
    assert called is False


def test_duplicate_content_length():

    statuses, called = asyncio.run(
        execute_raw_request(
            [
                (b"content-length", b"5"),
                (b"content-length", b"5"),
            ],
            [],
        )
    )

    assert statuses == [400]
    assert called is False


def test_conflicting_framing_headers():

    statuses, called = asyncio.run(
        execute_raw_request(
            [
                (b"content-length", b"5"),
                (b"transfer-encoding", b"chunked"),
            ],
            [],
        )
    )

    assert statuses == [400]
    assert called is False


@pytest.mark.parametrize(
    "declared,body",
    [
        (b"1", b"atlas"),
        (b"10", b"atlas"),
    ],
)
def test_content_length_mismatch(declared, body):

    statuses, called = asyncio.run(
        execute_raw_request(
            [(b"content-length", declared)],
            [{
                "type": "http.request",
                "body": body,
                "more_body": False,
            }],
        )
    )

    assert statuses == [400]
    assert called is False


def test_false_content_length_cannot_bypass_limit():

    statuses, called = asyncio.run(
        execute_raw_request(
            [(b"content-length", b"1")],
            [{
                "type": "http.request",
                "body": (
                    b"x" * (MAX_REQUEST_BODY_BYTES + 1)
                ),
                "more_body": False,
            }],
        )
    )

    assert statuses == [413]
    assert called is False


def test_extremely_large_content_length():

    statuses, called = asyncio.run(
        execute_raw_request(
            [(b"content-length", b"9" * 5000)],
            [],
        )
    )

    assert statuses == [413]
    assert called is False


def test_disconnected_request_not_processed():

    statuses, called = asyncio.run(
        execute_raw_request(
            [],
            [
                {
                    "type": "http.request",
                    "body": b"partial",
                    "more_body": True,
                },
                {
                    "type": "http.disconnect",
                },
            ],
        )
    )

    assert statuses == []
    assert called is False
