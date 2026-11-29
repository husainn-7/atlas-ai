
"""HTTP concurrency protection regression tests."""

import asyncio

import pytest

from fastapi.testclient import TestClient

from backend.security import (
    RequestConcurrencyMiddleware,
    MAX_CONCURRENT_HTTP_REQUESTS,
    MAX_CONCURRENT_HEALTH_REQUESTS,
)


async def execute_request(
    middleware,
    path="/operation",
    method="GET",
):

    messages = []

    async def receive():

        return {
            "type": "http.request",
            "body": b"",
            "more_body": False,
        }

    async def send(message):

        messages.append(message)

    await middleware(
        {
            "type": "http",
            "method": method,
            "path": path,
            "headers": [],
        },
        receive,
        send,
    )

    return next(
        message
        for message in messages
        if message["type"] == "http.response.start"
    )


async def success_application(scope, receive, send):

    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [],
    })

    await send({
        "type": "http.response.body",
        "body": b"",
    })


def test_default_request_capacity():

    assert MAX_CONCURRENT_HTTP_REQUESTS == 8


def test_default_health_capacity():

    assert MAX_CONCURRENT_HEALTH_REQUESTS == 2


@pytest.mark.parametrize(
    "max_requests,max_health",
    [
        (0, 2),
        (8, 0),
        (-1, 2),
        (8, -1),
    ],
)
def test_invalid_concurrency_limits(
    max_requests,
    max_health,
):

    with pytest.raises(ValueError):

        RequestConcurrencyMiddleware(
            success_application,
            max_requests=max_requests,
            max_health_requests=max_health,
        )


def test_normal_request():

    middleware = RequestConcurrencyMiddleware(
        success_application
    )

    response = asyncio.run(
        execute_request(middleware)
    )

    assert response["status"] == 200


def test_capacity_rejection():

    middleware = RequestConcurrencyMiddleware(
        success_application,
        max_requests=1,
    )

    assert middleware.request_slots.acquire(
        blocking=False
    )

    try:

        response = asyncio.run(
            execute_request(middleware)
        )

        assert response["status"] == 503

        assert (
            dict(response["headers"])[b"retry-after"]
            == b"2"
        )

    finally:

        middleware.request_slots.release()


def test_health_has_reserved_capacity():

    middleware = RequestConcurrencyMiddleware(
        success_application,
        max_requests=1,
    )

    assert middleware.request_slots.acquire(
        blocking=False
    )

    try:

        response = asyncio.run(
            execute_request(
                middleware,
                path="/api/v1/health",
            )
        )

        assert response["status"] == 200

    finally:

        middleware.request_slots.release()


def test_health_capacity_is_bounded():

    middleware = RequestConcurrencyMiddleware(
        success_application,
        max_health_requests=1,
    )

    assert middleware.health_slots.acquire(
        blocking=False
    )

    try:

        response = asyncio.run(
            execute_request(
                middleware,
                path="/api/v1/health",
            )
        )

        assert response["status"] == 503

    finally:

        middleware.health_slots.release()


def test_post_health_uses_normal_capacity():

    middleware = RequestConcurrencyMiddleware(
        success_application,
        max_requests=1,
    )

    assert middleware.request_slots.acquire(
        blocking=False
    )

    try:

        response = asyncio.run(
            execute_request(
                middleware,
                path="/api/v1/health",
                method="POST",
            )
        )

        assert response["status"] == 503

    finally:

        middleware.request_slots.release()


def test_slot_released_after_success():

    middleware = RequestConcurrencyMiddleware(
        success_application,
        max_requests=1,
    )

    async def scenario():

        first = await execute_request(middleware)

        second = await execute_request(middleware)

        assert first["status"] == 200

        assert second["status"] == 200

    asyncio.run(scenario())


def test_slot_released_after_exception():

    async def failing_application(
        scope,
        receive,
        send,
    ):

        raise RuntimeError("Test failure.")

    middleware = RequestConcurrencyMiddleware(
        failing_application,
        max_requests=1,
    )

    with pytest.raises(RuntimeError):

        asyncio.run(
            execute_request(middleware)
        )

    assert middleware.request_slots.acquire(
        blocking=False
    )

    middleware.request_slots.release()


def test_rejected_request_never_reaches_application():

    calls = []

    async def application(scope, receive, send):

        calls.append(True)

        await success_application(
            scope,
            receive,
            send,
        )

    middleware = RequestConcurrencyMiddleware(
        application,
        max_requests=1,
    )

    assert middleware.request_slots.acquire(
        blocking=False
    )

    try:

        response = asyncio.run(
            execute_request(middleware)
        )

        assert response["status"] == 503

        assert calls == []

    finally:

        middleware.request_slots.release()


def test_simultaneous_requests():

    async def scenario():

        entered = asyncio.Event()

        release = asyncio.Event()

        async def application(scope, receive, send):

            entered.set()

            await release.wait()

            await success_application(
                scope,
                receive,
                send,
            )

        middleware = RequestConcurrencyMiddleware(
            application,
            max_requests=1,
        )

        first = asyncio.create_task(
            execute_request(middleware)
        )

        try:

            await asyncio.wait_for(
                entered.wait(),
                timeout=2,
            )

            second = await execute_request(
                middleware
            )

            assert second["status"] == 503

        finally:

            release.set()

            first_response = await first

        assert first_response["status"] == 200

        third = await execute_request(middleware)

        assert third["status"] == 200

    asyncio.run(scenario())


def test_slot_released_after_cancellation():

    async def scenario():

        entered = asyncio.Event()

        async def application(scope, receive, send):

            entered.set()

            await asyncio.Event().wait()

        middleware = RequestConcurrencyMiddleware(
            application,
            max_requests=1,
        )

        task = asyncio.create_task(
            execute_request(middleware)
        )

        await asyncio.wait_for(
            entered.wait(),
            timeout=2,
        )

        task.cancel()

        with pytest.raises(asyncio.CancelledError):

            await task

        assert middleware.request_slots.acquire(
            blocking=False
        )

        middleware.request_slots.release()

    asyncio.run(scenario())


def test_middleware_registered_in_atlas():

    from backend.api import app

    assert any(
        middleware.cls is RequestConcurrencyMiddleware
        for middleware in app.user_middleware
    )


def test_atlas_health_remains_available():

    from backend.api import app

    with TestClient(app) as client:

        response = client.get("/api/v1/health")

        assert response.status_code == 200

        assert response.json()["status"] == "healthy"
