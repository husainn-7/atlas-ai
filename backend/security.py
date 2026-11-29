
"""HTTP request security middleware for ATLAS AI."""

import asyncio

from tempfile import SpooledTemporaryFile

from starlette.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from core.config import (
    MAX_REQUEST_BODY_BYTES,
    MAX_DOCUMENT_SIZE_MB,
)

from memory.config import MAX_RECORD_BYTES


DOCUMENT_REQUEST_LIMIT = (
    MAX_DOCUMENT_SIZE_MB * 1024 * 1024
)

MEMORY_REQUEST_LIMIT = (
    MAX_RECORD_BYTES + 2 * 1024 * 1024
)

REQUEST_BODY_TIMEOUT_SECONDS = 30.0

SPOOL_MEMORY_LIMIT = 256 * 1024

REPLAY_CHUNK_SIZE = 64 * 1024


class RequestBodyLimitMiddleware:

    def __init__(self, app):

        self.app = app

    @staticmethod
    def get_request_limit(scope):

        path = scope.get("path", "").rstrip("/")

        method = scope.get("method", "").upper()

        if method == "POST":

            if path == "/api/v1/documents/import":

                return DOCUMENT_REQUEST_LIMIT

            if path == "/api/v1/memory/save":

                return MEMORY_REQUEST_LIMIT

        return MAX_REQUEST_BODY_BYTES

    @staticmethod
    async def reject(scope, receive, send, status, detail):

        response = JSONResponse(
            status_code=status,
            content={"detail": detail},
        )

        await response(scope, receive, send)

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":

            await self.app(scope, receive, send)

            return

        limit = self.get_request_limit(scope)

        content_lengths = [
            value
            for name, value in scope.get("headers", [])
            if name.lower() == b"content-length"
        ]

        declared_size = None

        if len(content_lengths) > 1:

            await self.reject(
                scope,
                receive,
                send,
                400,
                "Multiple Content-Length headers.",
            )

            return

        if content_lengths:

            raw_length = content_lengths[0]

            if (
                not raw_length
                or not raw_length.isdigit()
            ):

                await self.reject(
                    scope,
                    receive,
                    send,
                    400,
                    "Invalid Content-Length header.",
                )

                return

            significant = raw_length.lstrip(b"0") or b"0"

            if len(significant) > len(str(limit)):

                await self.reject(
                    scope,
                    receive,
                    send,
                    413,
                    "Request body exceeds the allowed limit.",
                )

                return

            declared_size = int(significant)

            if declared_size > limit:

                await self.reject(
                    scope,
                    receive,
                    send,
                    413,
                    "Request body exceeds the allowed limit.",
                )

                return

        if content_lengths and any(
            name.lower() == b"transfer-encoding"
            for name, _ in scope.get("headers", [])
        ):

            await self.reject(
                scope,
                receive,
                send,
                400,
                "Conflicting request framing headers.",
            )

            return

        total_bytes = 0

        with SpooledTemporaryFile(
            max_size=SPOOL_MEMORY_LIMIT,
            mode="w+b",
        ) as body:

            deadline = asyncio.get_running_loop().time() + REQUEST_BODY_TIMEOUT_SECONDS

            while True:

                remaining = deadline - asyncio.get_running_loop().time()

                try:

                    if remaining <= 0:

                        raise TimeoutError

                    message = await asyncio.wait_for(receive(), timeout=remaining)

                except TimeoutError:

                    await self.reject(scope, receive, send, 408, "Request body reception timed out.")

                    return

                if message["type"] == "http.disconnect":

                    return

                if message["type"] != "http.request":

                    await self.reject(
                        scope,
                        receive,
                        send,
                        400,
                        "Invalid HTTP request message.",
                    )

                    return

                chunk = message.get("body", b"")

                total_bytes += len(chunk)

                if total_bytes > limit:

                    await self.reject(
                        scope,
                        receive,
                        send,
                        413,
                        "Request body exceeds the allowed limit.",
                    )

                    return

                if chunk:

                    await run_in_threadpool(
                        body.write,
                        chunk,
                    )

                if not message.get("more_body", False):

                    break

            if (
                declared_size is not None
                and declared_size != total_bytes
            ):

                await self.reject(
                    scope,
                    receive,
                    send,
                    400,
                    "Request body length mismatch.",
                )

                return

            await run_in_threadpool(body.seek, 0)

            remaining = total_bytes

            completed = False

            async def replay_receive():

                nonlocal remaining, completed

                if completed:

                    return await receive()

                chunk = await run_in_threadpool(
                    body.read,
                    REPLAY_CHUNK_SIZE,
                )

                remaining -= len(chunk)

                completed = remaining == 0

                return {
                    "type": "http.request",
                    "body": chunk,
                    "more_body": not completed,
                }

            await self.app(
                scope,
                replay_receive,
                send,
            )


# =========================================
# BROWSER ORIGIN SECURITY
# =========================================

TRUSTED_BROWSER_ORIGINS = frozenset({
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:8001",
    "http://localhost:8001",
})


class BrowserOriginMiddleware:

    def __init__(self, app):

        self.app = app

    @staticmethod
    async def reject(
        scope,
        receive,
        send,
        status,
        detail,
    ):

        response = JSONResponse(
            status_code=status,
            content={"detail": detail},
        )

        await response(
            scope,
            receive,
            send,
        )

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":

            await self.app(
                scope,
                receive,
                send,
            )

            return

        headers = scope.get("headers", [])

        origins = [
            value
            for name, value in headers
            if name.lower() == b"origin"
        ]

        fetch_sites = [
            value
            for name, value in headers
            if name.lower() == b"sec-fetch-site"
        ]

        if len(origins) > 1:

            await self.reject(
                scope,
                receive,
                send,
                400,
                "Multiple Origin headers.",
            )

            return

        if len(fetch_sites) > 1:

            await self.reject(
                scope,
                receive,
                send,
                400,
                "Multiple Sec-Fetch-Site headers.",
            )

            return

        if origins:

            try:

                origin = origins[0].decode("ascii")

            except UnicodeDecodeError:

                await self.reject(
                    scope,
                    receive,
                    send,
                    400,
                    "Invalid Origin header.",
                )

                return

            if origin not in TRUSTED_BROWSER_ORIGINS:

                await self.reject(
                    scope,
                    receive,
                    send,
                    403,
                    "Untrusted browser origin.",
                )

                return

        if fetch_sites:

            fetch_site = fetch_sites[0].lower()

            if fetch_site not in {
                b"same-origin",
                b"same-site",
                b"cross-site",
                b"none",
            }:

                await self.reject(
                    scope,
                    receive,
                    send,
                    400,
                    "Invalid Sec-Fetch-Site header.",
                )

                return

            if fetch_site == b"cross-site":

                await self.reject(
                    scope,
                    receive,
                    send,
                    403,
                    "Cross-site browser requests are forbidden.",
                )

                return

        await self.app(
            scope,
            receive,
            send,
        )


# =========================================
# HTTP SECURITY RESPONSE HEADERS
# =========================================

SECURITY_RESPONSE_HEADERS = (
    (
        b"x-content-type-options",
        b"nosniff",
    ),
    (
        b"x-frame-options",
        b"DENY",
    ),
    (
        b"referrer-policy",
        b"no-referrer",
    ),
    (
        b"permissions-policy",
        b"camera=(), microphone=(), geolocation=()",
    ),
    (
        b"cross-origin-resource-policy",
        b"same-origin",
    ),
)


class SecurityHeadersMiddleware:

    def __init__(self, app):

        self.app = app

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":

            await self.app(
                scope,
                receive,
                send,
            )

            return

        path = scope.get("path", "")

        async def secure_send(message):

            if message["type"] == "http.response.start":

                headers = list(
                    message.get("headers", [])
                )

                security_headers = dict(
                    SECURITY_RESPONSE_HEADERS
                )

                if (
                    path == "/api"
                    or path.startswith("/api/")
                ):

                    security_headers[b"cache-control"] = (
                        b"no-store"
                    )

                headers = [
                    (name, value)
                    for name, value in headers
                    if name.lower() not in security_headers
                ]

                headers.extend(
                    security_headers.items()
                )

                message = {
                    **message,
                    "headers": headers,
                }

            await send(message)

        await self.app(
            scope,
            receive,
            secure_send,
        )



# =========================================
# HTTP CONCURRENCY PROTECTION
# =========================================

from threading import BoundedSemaphore


MAX_CONCURRENT_HTTP_REQUESTS = 8

MAX_CONCURRENT_HEALTH_REQUESTS = 2


class RequestConcurrencyMiddleware:

    def __init__(
        self,
        app,
        max_requests=MAX_CONCURRENT_HTTP_REQUESTS,
        max_health_requests=MAX_CONCURRENT_HEALTH_REQUESTS,
    ):

        if max_requests < 1 or max_health_requests < 1:

            raise ValueError(
                "Concurrency limits must be positive."
            )

        self.app = app

        self.request_slots = BoundedSemaphore(
            max_requests
        )

        self.health_slots = BoundedSemaphore(
            max_health_requests
        )

    @staticmethod
    def is_health_request(scope):

        return (
            scope.get("method") == "GET"
            and scope.get("path") == "/api/v1/health"
        )

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":

            await self.app(
                scope,
                receive,
                send,
            )

            return

        slots = (
            self.health_slots
            if self.is_health_request(scope)
            else self.request_slots
        )

        if not slots.acquire(blocking=False):

            response = JSONResponse(
                status_code=503,
                content={
                    "detail": (
                        "Server concurrency limit reached. "
                        "Try again shortly."
                    ),
                },
                headers={
                    "Retry-After": "2",
                },
            )

            await response(
                scope,
                receive,
                send,
            )

            return

        try:

            await self.app(
                scope,
                receive,
                send,
            )

        finally:

            slots.release()



