
import io

from unittest.mock import Mock

from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, parse_qs

import pytest

from research import client as module

from research.client import (
    ResearchHTTPClient,
    ResearchClientError,
    ResearchConnectionError,
    ResearchHTTPError,
    ResearchResponseError,
    ResearchSecurityError,
    NoRedirectHandler,
)


# =========================================
# TEST FIXTURES
# =========================================

@pytest.fixture(autouse=True)
def reset_rate_limits(monkeypatch):

    for provider in module._next_request_times:

        monkeypatch.setitem(
            module._next_request_times,
            provider,
            0.0,
        )

    monkeypatch.setattr(
        module.time,
        "sleep",
        lambda seconds: None,
    )


@pytest.fixture
def opener():

    return Mock()


@pytest.fixture
def client(opener):

    return ResearchHTTPClient(
        opener=opener
    )


def make_response(
    data=b'{"message": "success"}',
    url=None,
    headers=None,
    status=200,
):

    response = Mock()

    response.__enter__ = Mock(
        return_value=response
    )

    response.__exit__ = Mock(
        return_value=False
    )

    response.getcode.return_value = status

    response.geturl.return_value = (
        url
        or module.CROSSREF_API_URL
    )

    response.headers = (
        headers
        if headers is not None
        else {}
    )

    response.read.return_value = data

    return response


def make_http_error(status, headers=None):

    return HTTPError(
        url=module.CROSSREF_API_URL,
        code=status,
        msg="Test HTTP error",
        hdrs=headers or {},
        fp=io.BytesIO(b""),
    )


# =========================================
# URL AND ENDPOINT TESTS
# =========================================

class TestResearchURL:

    def test_arxiv_endpoint(self, client):

        url = client.build_url(
            "arxiv",
            {"search_query": "machine learning"},
        )

        assert url.startswith(
            module.ARXIV_API_URL
        )

    def test_crossref_endpoint(self, client):

        url = client.build_url(
            "crossref",
            {"query": "cybersecurity"},
        )

        assert url.startswith(
            module.CROSSREF_API_URL
        )

    def test_query_encoding(self, client):

        url = client.build_url(
            "crossref",
            {"query": "AI & cybersecurity"},
        )

        params = parse_qs(
            urlparse(url).query
        )

        assert params["query"] == [
            "AI & cybersecurity"
        ]

    def test_empty_parameters(self, client):

        assert client.build_url(
            "crossref",
            {},
        ) == module.CROSSREF_API_URL

    @pytest.mark.parametrize(
        "provider",
        [
            "unknown",
            "http://localhost",
            "https://example.com",
            "file:///test",
        ],
    )
    def test_unknown_provider(
        self, client, provider
    ):

        with pytest.raises(
            ResearchSecurityError
        ):

            client.build_url(provider, {})

    def test_invalid_parameters(self, client):

        with pytest.raises(
            ResearchClientError
        ):

            client.build_url(
                "crossref",
                "invalid",
            )

    def test_excessive_url_length(self, client):

        with pytest.raises(
            ResearchClientError
        ):

            client.build_url(
                "crossref",
                {"query": "A" * 11000},
            )


# =========================================
# RESPONSE PROCESSING TESTS
# =========================================

class TestResponseProcessing:

    def test_successful_json(
        self, client, opener
    ):

        opener.open.return_value = (
            make_response()
        )

        result = client.get_json(
            "crossref",
            {},
        )

        assert result == {
            "message": "success"
        }

    def test_successful_xml(
        self, client, opener
    ):

        opener.open.return_value = (
            make_response(
                data=b"<feed></feed>",
                url=module.ARXIV_API_URL,
            )
        )

        result = client.get_xml(
            "arxiv",
            {},
        )

        assert result == "<feed></feed>"

    def test_invalid_json(
        self, client, opener
    ):

        opener.open.return_value = (
            make_response(data=b"not-json")
        )

        with pytest.raises(
            ResearchResponseError
        ):

            client.get_json(
                "crossref",
                {},
            )

    def test_json_array_rejected(
        self, client, opener
    ):

        opener.open.return_value = (
            make_response(data=b"[]")
        )

        with pytest.raises(
            ResearchResponseError
        ):

            client.get_json(
                "crossref",
                {},
            )

    def test_empty_response(
        self, client, opener
    ):

        opener.open.return_value = (
            make_response(data=b"")
        )

        with pytest.raises(
            ResearchResponseError
        ):

            client.get_bytes(
                "crossref",
                {},
            )

    def test_declared_oversized_response(
        self, client, opener
    ):

        opener.open.return_value = (
            make_response(
                headers={
                    "Content-Length": str(
                        module.RESEARCH_MAX_RESPONSE_BYTES + 1
                    ),
                }
            )
        )

        with pytest.raises(
            ResearchResponseError
        ):

            client.get_bytes(
                "crossref",
                {},
            )

    def test_actual_oversized_response(
        self, client, opener, monkeypatch
    ):

        monkeypatch.setattr(
            module,
            "RESEARCH_MAX_RESPONSE_BYTES",
            10,
        )

        opener.open.return_value = (
            make_response(
                data=b"A" * 11
            )
        )

        with pytest.raises(
            ResearchResponseError
        ):

            client.get_bytes(
                "crossref",
                {},
            )

    def test_invalid_content_length(
        self, client, opener
    ):

        opener.open.return_value = (
            make_response(
                headers={
                    "Content-Length": "invalid"
                }
            )
        )

        with pytest.raises(
            ResearchResponseError
        ):

            client.get_bytes(
                "crossref",
                {},
            )

    def test_compressed_response_rejected(
        self, client, opener
    ):

        opener.open.return_value = (
            make_response(
                headers={
                    "Content-Encoding": "gzip"
                }
            )
        )

        with pytest.raises(
            ResearchResponseError
        ):

            client.get_bytes(
                "crossref",
                {},
            )

    def test_unexpected_response_url(
        self, client, opener
    ):

        opener.open.return_value = (
            make_response(
                url="https://example.com"
            )
        )

        with pytest.raises(
            ResearchSecurityError
        ):

            client.get_bytes(
                "crossref",
                {},
            )

    @pytest.mark.parametrize(
        "payload",
        [
            b'<!DOCTYPE feed><feed/>',
            b'<!ENTITY test "value"><feed/>',
        ],
    )
    def test_unsafe_xml(
        self, client, opener, payload
    ):

        opener.open.return_value = (
            make_response(
                data=payload,
                url=module.ARXIV_API_URL,
            )
        )

        with pytest.raises(
            ResearchSecurityError
        ):

            client.get_xml(
                "arxiv",
                {},
            )

    def test_invalid_xml_encoding(
        self, client, opener
    ):

        opener.open.return_value = (
            make_response(
                data=b"\xff\xff",
                url=module.ARXIV_API_URL,
            )
        )

        with pytest.raises(
            ResearchResponseError
        ):

            client.get_xml(
                "arxiv",
                {},
            )

    def test_request_timeout(
        self, client, opener
    ):

        opener.open.return_value = (
            make_response()
        )

        client.get_json(
            "crossref",
            {},
        )

        assert (
            opener.open.call_args.kwargs["timeout"]
            == module.RESEARCH_HTTP_TIMEOUT
        )


# =========================================
# RETRY AND CONNECTION TESTS
# =========================================

class TestNetworkFailures:

    @pytest.mark.parametrize(
        "status",
        [400, 401, 403, 404],
    )
    def test_non_retryable_http_error(
        self, client, opener, status
    ):

        opener.open.side_effect = (
            make_http_error(status)
        )

        with pytest.raises(
            ResearchHTTPError
        ):

            client.get_json(
                "crossref",
                {},
            )

        assert opener.open.call_count == 1

    def test_retryable_error_recovery(
        self, client, opener
    ):

        opener.open.side_effect = [
            make_http_error(503),
            make_response(),
        ]

        result = client.get_json(
            "crossref",
            {},
        )

        assert result["message"] == "success"

        assert opener.open.call_count == 2

    def test_rate_limit_recovery(
        self, client, opener
    ):

        opener.open.side_effect = [
            make_http_error(
                429,
                {"Retry-After": "5"},
            ),
            make_response(),
        ]

        assert client.get_json(
            "crossref",
            {},
        )["message"] == "success"

        assert opener.open.call_count == 2

    def test_retry_exhaustion(
        self, client, opener
    ):

        opener.open.side_effect = [
            make_http_error(503)
            for _ in range(
                module.RESEARCH_MAX_RETRIES + 1
            )
        ]

        with pytest.raises(
            ResearchHTTPError
        ):

            client.get_json(
                "crossref",
                {},
            )

        assert opener.open.call_count == (
            module.RESEARCH_MAX_RETRIES + 1
        )

    def test_connection_failure(
        self, client, opener
    ):

        opener.open.side_effect = (
            URLError("Network unavailable")
        )

        with pytest.raises(
            ResearchConnectionError
        ):

            client.get_json(
                "crossref",
                {},
            )

    def test_timeout_failure(
        self, client, opener
    ):

        opener.open.side_effect = TimeoutError(
            "Request timed out"
        )

        with pytest.raises(
            ResearchConnectionError
        ):

            client.get_json(
                "crossref",
                {},
            )

    def test_long_retry_delay(
        self, client, opener
    ):

        opener.open.side_effect = (
            make_http_error(
                429,
                {"Retry-After": "120"},
            )
        )

        with pytest.raises(
            ResearchHTTPError
        ):

            client.get_json(
                "crossref",
                {},
            )

        assert opener.open.call_count == 1

    def test_retry_after_header(self, client):

        delay = client.calculate_retry_delay(
            {"Retry-After": "10"},
            attempt=0,
        )

        assert delay == 10

    def test_exponential_backoff(self, client):

        delay = client.calculate_retry_delay(
            {},
            attempt=1,
        )

        assert delay == (
            module.RESEARCH_RETRY_DELAY * 2
        )

    def test_invalid_retry_after(self, client):

        delay = client.calculate_retry_delay(
            {"Retry-After": "invalid"},
            attempt=0,
        )

        assert delay == (
            module.RESEARCH_RETRY_DELAY
        )

    def test_redirect_blocked(self):

        handler = NoRedirectHandler()

        with pytest.raises(
            ResearchSecurityError
        ):

            handler.redirect_request(
                None,
                None,
                302,
                "Redirect",
                {},
                "https://example.com",
            )
