
import json
import time
import threading

from email.utils import parsedate_to_datetime
from datetime import datetime, timezone

from urllib.parse import urlencode

from urllib.request import (
    Request,
    build_opener,
    HTTPRedirectHandler,
)

from urllib.error import (
    HTTPError,
    URLError,
)

from research.config import (
    ARXIV_API_URL,
    CROSSREF_API_URL,
    ARXIV_REQUEST_INTERVAL,
    CROSSREF_REQUEST_INTERVAL,
    RESEARCH_HTTP_TIMEOUT,
    RESEARCH_MAX_RETRIES,
    RESEARCH_RETRY_DELAY,
    RESEARCH_MAX_RESPONSE_BYTES,
    RESEARCH_USER_AGENT,
)


# =========================================
# NETWORK EXCEPTIONS
# =========================================

class ResearchClientError(Exception):
    pass


class ResearchConnectionError(ResearchClientError):
    pass


class ResearchHTTPError(ResearchClientError):
    pass


class ResearchResponseError(ResearchClientError):
    pass


class ResearchSecurityError(ResearchClientError):
    pass


# =========================================
# PROVIDER CONFIGURATION
# =========================================

PROVIDER_ENDPOINTS = {
    "arxiv": ARXIV_API_URL,
    "crossref": CROSSREF_API_URL,
}

PROVIDER_INTERVALS = {
    "arxiv": ARXIV_REQUEST_INTERVAL,
    "crossref": CROSSREF_REQUEST_INTERVAL,
}

RETRYABLE_STATUS_CODES = {
    408,
    429,
    500,
    502,
    503,
    504,
}

MAX_RETRY_WAIT = 60

MAX_REQUEST_URL_LENGTH = 10000


# =========================================
# REDIRECT SECURITY
# =========================================

class NoRedirectHandler(HTTPRedirectHandler):

    def redirect_request(
        self,
        req,
        fp,
        code,
        msg,
        headers,
        newurl,
    ):

        raise ResearchSecurityError(
            "External API redirects are disabled."
        )


# =========================================
# SHARED RATE LIMITING
# =========================================

_provider_locks = {
    provider: threading.Lock()
    for provider in PROVIDER_ENDPOINTS
}

_next_request_times = {
    provider: 0.0
    for provider in PROVIDER_ENDPOINTS
}


# =========================================
# HTTP RESEARCH CLIENT
# =========================================

class ResearchHTTPClient:

    def __init__(self, opener=None):

        self.opener = (
            opener
            if opener is not None
            else build_opener(NoRedirectHandler())
        )

    @staticmethod
    def build_url(provider, params):

        if provider not in PROVIDER_ENDPOINTS:

            raise ResearchSecurityError(
                "Unsupported research provider."
            )

        if not isinstance(params, dict):

            raise ResearchClientError(
                "Request parameters must be a dictionary."
            )

        endpoint = PROVIDER_ENDPOINTS[provider]

        query_string = urlencode(
            params,
            doseq=True,
        )

        url = (
            f"{endpoint}?{query_string}"
            if query_string
            else endpoint
        )

        if len(url) > MAX_REQUEST_URL_LENGTH:

            raise ResearchClientError(
                "Research request URL is too long."
            )

        return url

    @staticmethod
    def wait_for_provider(provider):

        remaining = (
            _next_request_times[provider]
            - time.monotonic()
        )

        if remaining > MAX_RETRY_WAIT:

            raise ResearchHTTPError(
                "Academic provider is in an extended cooldown. Try again later."
            )

        if remaining > 0:

            time.sleep(remaining)

    @staticmethod
    def calculate_retry_delay(headers, attempt):

        delay = RESEARCH_RETRY_DELAY * (2 ** attempt)

        retry_after = (
            headers.get("Retry-After")
            if headers is not None
            else None
        )

        if retry_after:

            try:

                requested = float(retry_after)

                if 0 <= requested < float("inf"):

                    delay = max(delay, requested)

            except (TypeError, ValueError):

                try:

                    retry_date = parsedate_to_datetime(
                        retry_after
                    )

                    if retry_date.tzinfo is None:

                        retry_date = retry_date.replace(
                            tzinfo=timezone.utc
                        )

                    seconds = (
                        retry_date
                        - datetime.now(timezone.utc)
                    ).total_seconds()

                    delay = max(delay, seconds)

                except (
                    TypeError,
                    ValueError,
                    OverflowError,
                ):

                    pass

        return delay

    @staticmethod
    def validate_response_size(response):

        length = response.headers.get(
            "Content-Length"
        )

        if length is not None:

            try:

                declared_size = int(length)

            except (TypeError, ValueError) as exc:

                raise ResearchResponseError(
                    "Invalid Content-Length header."
                ) from exc

            if (
                declared_size < 0
                or declared_size
                > RESEARCH_MAX_RESPONSE_BYTES
            ):

                raise ResearchResponseError(
                    "Research API response exceeds size limit."
                )

    def get_bytes(
        self,
        provider,
        params,
        accept="application/json",
    ):

        url = self.build_url(provider, params)

        request = Request(
            url,
            headers={
                "User-Agent": RESEARCH_USER_AGENT,
                "Accept": accept,
                "Accept-Encoding": "identity",
            },
            method="GET",
        )

        total_attempts = RESEARCH_MAX_RETRIES + 1

        for attempt in range(total_attempts):

            retry_delay = None

            with _provider_locks[provider]:

                self.wait_for_provider(provider)

                try:

                    with self.opener.open(
                        request,
                        timeout=RESEARCH_HTTP_TIMEOUT,
                    ) as response:

                        status = response.getcode()

                        if status != 200:

                            raise ResearchHTTPError(
                                f"Unexpected HTTP status: {status}"
                            )

                        if response.geturl() != url:

                            raise ResearchSecurityError(
                                "Unexpected response URL."
                            )

                        encoding = response.headers.get(
                            "Content-Encoding",
                            "identity",
                        ).lower()

                        if encoding != "identity":

                            raise ResearchResponseError(
                                "Compressed responses are unsupported."
                            )

                        self.validate_response_size(
                            response
                        )

                        data = response.read(
                            RESEARCH_MAX_RESPONSE_BYTES + 1
                        )

                        if (
                            len(data)
                            > RESEARCH_MAX_RESPONSE_BYTES
                        ):

                            raise ResearchResponseError(
                                "Research response exceeds size limit."
                            )

                        if not data:

                            raise ResearchResponseError(
                                "Research API returned an empty response."
                            )

                        return data

                except HTTPError as exc:

                    status = exc.code

                    try:

                        if (
                            status
                            not in RETRYABLE_STATUS_CODES
                            or attempt == total_attempts - 1
                        ):

                            raise ResearchHTTPError(
                                f"{provider} returned HTTP {status}."
                            ) from exc

                        retry_delay = (
                            self.calculate_retry_delay(
                                exc.headers,
                                attempt,
                            )
                        )

                        if retry_delay > MAX_RETRY_WAIT:

                            _next_request_times[provider] = max(
                                _next_request_times[provider],
                                time.monotonic() + retry_delay,
                            )

                            raise ResearchHTTPError(
                                f"{provider} requested a long "
                                "retry delay. Try again later."
                            ) from exc

                    finally:

                        exc.close()

                except (
                    URLError,
                    TimeoutError,
                    OSError,
                ) as exc:

                    if attempt == total_attempts - 1:

                        raise ResearchConnectionError(
                            f"Unable to connect to {provider}."
                        ) from exc

                    retry_delay = (
                        RESEARCH_RETRY_DELAY
                        * (2 ** attempt)
                    )

                finally:

                    _next_request_times[provider] = max(
                        _next_request_times[provider],
                        time.monotonic()
                        + PROVIDER_INTERVALS[provider],
                    )

                    if retry_delay is not None:

                        _next_request_times[provider] = max(
                            _next_request_times[provider],
                            time.monotonic() + retry_delay,
                        )

        raise ResearchClientError(
            "Research request failed."
        )

    def get_json(self, provider, params):

        data = self.get_bytes(
            provider,
            params,
            accept="application/json",
        )

        try:

            result = json.loads(data)

        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            RecursionError,
        ) as exc:

            raise ResearchResponseError(
                "Invalid JSON research response."
            ) from exc

        if not isinstance(result, dict):

            raise ResearchResponseError(
                "Expected a JSON object."
            )

        return result

    def get_xml(self, provider, params):

        data = self.get_bytes(
            provider,
            params,
            accept="application/atom+xml, application/xml",
        )

        try:

            text = data.decode("utf-8-sig")

        except UnicodeDecodeError as exc:

            raise ResearchResponseError(
                "Expected UTF-8 XML research response."
            ) from exc

        upper_text = text.upper()

        if (
            "<!DOCTYPE" in upper_text
            or "<!ENTITY" in upper_text
        ):

            raise ResearchSecurityError(
                "XML document type and entity declarations "
                "are prohibited."
            )

        return text
