
"""Academic provider cooldown security regression tests."""

from unittest.mock import Mock

import pytest

import research.client as client_module

from research.client import (
    ResearchHTTPClient,
    ResearchHTTPError,
    MAX_RETRY_WAIT,
)


@pytest.fixture
def clock(monkeypatch):

    sleep = Mock()

    monkeypatch.setattr(
        client_module.time,
        "monotonic",
        lambda: 1000.0,
    )

    monkeypatch.setattr(
        client_module.time,
        "sleep",
        sleep,
    )

    monkeypatch.setattr(
        client_module,
        "_next_request_times",
        {
            "arxiv": 0.0,
            "crossref": 0.0,
        },
    )

    return sleep


def test_default_maximum_retry_wait():

    assert MAX_RETRY_WAIT == 60


def test_no_cooldown_requires_no_sleep(clock):

    ResearchHTTPClient.wait_for_provider(
        "arxiv"
    )

    clock.assert_not_called()


def test_expired_cooldown(clock):

    client_module._next_request_times[
        "arxiv"
    ] = 999.0

    ResearchHTTPClient.wait_for_provider(
        "arxiv"
    )

    clock.assert_not_called()


def test_normal_provider_interval(clock):

    client_module._next_request_times[
        "arxiv"
    ] = 1003.0

    ResearchHTTPClient.wait_for_provider(
        "arxiv"
    )

    clock.assert_called_once_with(3.0)


def test_exact_maximum_wait_allowed(clock):

    client_module._next_request_times[
        "arxiv"
    ] = 1000.0 + MAX_RETRY_WAIT

    ResearchHTTPClient.wait_for_provider(
        "arxiv"
    )

    clock.assert_called_once_with(
        MAX_RETRY_WAIT
    )


@pytest.mark.parametrize(
    "delay",
    [
        61,
        120,
        3600,
        86400,
        1000000,
    ],
)
def test_excessive_cooldown_rejected(
    clock,
    delay,
):

    client_module._next_request_times[
        "arxiv"
    ] = 1000.0 + delay

    with pytest.raises(ResearchHTTPError):

        ResearchHTTPClient.wait_for_provider(
            "arxiv"
        )

    clock.assert_not_called()


def test_rejected_cooldown_is_preserved(clock):

    cooldown = 10000.0

    client_module._next_request_times[
        "arxiv"
    ] = cooldown

    with pytest.raises(ResearchHTTPError):

        ResearchHTTPClient.wait_for_provider(
            "arxiv"
        )

    assert (
        client_module._next_request_times["arxiv"]
        == cooldown
    )

    clock.assert_not_called()


def test_provider_cooldowns_are_independent(clock):

    client_module._next_request_times[
        "arxiv"
    ] = 10000.0

    with pytest.raises(ResearchHTTPError):

        ResearchHTTPClient.wait_for_provider(
            "arxiv"
        )

    ResearchHTTPClient.wait_for_provider(
        "crossref"
    )

    clock.assert_not_called()


def test_no_network_request_during_cooldown(clock):

    opener = Mock()

    client = ResearchHTTPClient(
        opener=opener
    )

    client_module._next_request_times[
        "arxiv"
    ] = 10000.0

    with pytest.raises(ResearchHTTPError):

        client.get_bytes(
            "arxiv",
            {"search_query": "AI"},
        )

    opener.open.assert_not_called()

    clock.assert_not_called()


def test_repeated_requests_do_not_extend_cooldown(
    clock,
):

    cooldown = 10000.0

    client_module._next_request_times[
        "arxiv"
    ] = cooldown

    for _ in range(3):

        with pytest.raises(ResearchHTTPError):

            ResearchHTTPClient.wait_for_provider(
                "arxiv"
            )

    assert (
        client_module._next_request_times["arxiv"]
        == cooldown
    )

    clock.assert_not_called()
