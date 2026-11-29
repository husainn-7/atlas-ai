
"""Request body timeout security regression tests."""

import asyncio

import pytest

import backend.security as security

from backend.security import (
    RequestBodyLimitMiddleware,
    RequestConcurrencyMiddleware,
    REQUEST_BODY_TIMEOUT_SECONDS,
)


async def execute_request(
    receive,
    headers=None,
    use_concurrency=False,
):

    messages = []
    calls = []

    async def application(scope, receive, send):

        calls.append(True)

        body = b""

        while True:

            message = await receive()

            body += message.get("body", b"")

            if not message.get("more_body", False):

                break

        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [],
        })

        await send({
            "type": "http.response.body",
            "body": body,
        })

    middleware = RequestBodyLimitMiddleware(
        application
    )

    if use_concurrency:

        middleware = RequestConcurrencyMiddleware(
            middleware,
            max_requests=1,
        )

    async def send(message):

        messages.append(message)

    await middleware(
        {
            "type": "http",
            "method": "POST",
            "path": "/operation",
            "headers": headers or [],
        },
        receive,
        send,
    )

    statuses = [
        message["status"]
        for message in messages
        if message["type"] == "http.response.start"
    ]

    return statuses, calls, messages, middleware


def test_default_timeout():

    assert REQUEST_BODY_TIMEOUT_SECONDS == 30.0


def test_normal_request_before_deadline():

    async def receive():

        return {
            "type": "http.request",
            "body": b"atlas",
            "more_body": False,
        }

    statuses, calls, messages, _ = asyncio.run(
        execute_request(receive)
    )

    assert statuses == [200]

    assert calls == [True]

    assert messages[-1]["body"] == b"atlas"


def test_slow_initial_request(monkeypatch):

    monkeypatch.setattr(
        security,
        "REQUEST_BODY_TIMEOUT_SECONDS",
        0.05,
    )

    async def receive():

        await asyncio.sleep(1)

        return {
            "type": "http.request",
            "body": b"atlas",
            "more_body": False,
        }

    statuses, calls, _, _ = asyncio.run(
        execute_request(receive)
    )

    assert statuses == [408]

    assert calls == []


def test_stalled_partial_request(monkeypatch):

    monkeypatch.setattr(
        security,
        "REQUEST_BODY_TIMEOUT_SECONDS",
        0.05,
    )

    count = 0

    async def receive():

        nonlocal count

        count += 1

        if count == 1:

            return {
                "type": "http.request",
                "body": b"partial",
                "more_body": True,
            }

        await asyncio.sleep(1)

        return {
            "type": "http.request",
            "body": b"remaining",
            "more_body": False,
        }

    statuses, calls, _, _ = asyncio.run(
        execute_request(receive)
    )

    assert statuses == [408]

    assert calls == []


def test_deadline_not_reset_by_chunks(monkeypatch):

    monkeypatch.setattr(
        security,
        "REQUEST_BODY_TIMEOUT_SECONDS",
        0.2,
    )

    async def receive():

        await asyncio.sleep(0.08)

        return {
            "type": "http.request",
            "body": b"x",
            "more_body": True,
        }

    async def scenario():

        return await asyncio.wait_for(
            execute_request(receive),
            timeout=2,
        )

    statuses, calls, _, _ = asyncio.run(
        scenario()
    )

    assert statuses == [408]

    assert calls == []


def test_timeout_with_content_length(monkeypatch):

    monkeypatch.setattr(
        security,
        "REQUEST_BODY_TIMEOUT_SECONDS",
        0.05,
    )

    async def receive():

        await asyncio.sleep(1)

        return {
            "type": "http.request",
            "body": b"atlas",
            "more_body": False,
        }

    statuses, calls, _, _ = asyncio.run(
        execute_request(
            receive,
            headers=[
                (b"content-length", b"5"),
            ],
        )
    )

    assert statuses == [408]

    assert calls == []


def test_timeout_releases_concurrency_slot(monkeypatch):

    monkeypatch.setattr(
        security,
        "REQUEST_BODY_TIMEOUT_SECONDS",
        0.05,
    )

    async def receive():

        await asyncio.sleep(1)

        return {
            "type": "http.request",
            "body": b"",
            "more_body": False,
        }

    statuses, calls, _, middleware = asyncio.run(
        execute_request(
            receive,
            use_concurrency=True,
        )
    )

    assert statuses == [408]

    assert calls == []

    assert middleware.request_slots.acquire(
        blocking=False
    )

    middleware.request_slots.release()


def test_disconnection_does_not_execute_endpoint():

    async def receive():

        return {
            "type": "http.disconnect",
        }

    statuses, calls, _, _ = asyncio.run(
        execute_request(receive)
    )

    assert statuses == []

    assert calls == []


def test_complete_stream_before_deadline():

    chunks = iter([
        {
            "type": "http.request",
            "body": b"atlas",
            "more_body": True,
        },
        {
            "type": "http.request",
            "body": b"research",
            "more_body": False,
        },
    ])

    async def receive():

        return next(chunks)

    statuses, calls, messages, _ = asyncio.run(
        execute_request(receive)
    )

    assert statuses == [200]

    assert calls == [True]

    assert messages[-1]["body"] == b"atlasresearch"
