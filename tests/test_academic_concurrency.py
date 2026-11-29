
"""Academic search concurrency regression tests."""

from unittest.mock import Mock

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.research_service import (
    ResearchService,
    ResearchServiceError,
    ResearchBusyError,
)

from backend.research_routes import create_research_router

from research.schemas import ResearchSearchRequest


@pytest.fixture
def service():

    return ResearchService()


@pytest.fixture
def request_data():

    return ResearchSearchRequest(
        query="Artificial intelligence",
        providers=["crossref"],
        max_results=2,
    )


@pytest.fixture
def mock_engine(monkeypatch):

    engine = Mock()

    engine.search.return_value.model_dump.return_value = {
        "status": "success",
        "sources": [],
    }

    factory = Mock(return_value=engine)

    monkeypatch.setattr(
        "backend.research_service.AcademicSearchEngine",
        factory,
    )

    return engine, factory


def test_academic_lock_initialised(service):

    assert service._academic_lock.acquire(
        blocking=False
    )

    service._academic_lock.release()


def test_academic_lock_independent_of_inference(service):

    assert (
        service._academic_lock
        is not service._inference_lock
    )


def test_confirmation_required(
    service,
    request_data,
    mock_engine,
):

    engine, factory = mock_engine

    with pytest.raises(ResearchServiceError):

        service.academic_search(
            request_data,
            confirmed=False,
        )

    factory.assert_not_called()

    engine.search.assert_not_called()


def test_academic_search_success(
    service,
    request_data,
    mock_engine,
):

    engine, factory = mock_engine

    result = service.academic_search(
        request_data,
        confirmed=True,
    )

    assert result["status"] == "success"

    engine.search.assert_called_once_with(
        request_data,
        confirmed=True,
    )


def test_busy_academic_search_rejected(
    service,
    request_data,
    mock_engine,
):

    engine, factory = mock_engine

    assert service._academic_lock.acquire(
        blocking=False
    )

    try:

        with pytest.raises(ResearchBusyError):

            service.academic_search(
                request_data,
                confirmed=True,
            )

        factory.assert_not_called()

    finally:

        service._academic_lock.release()


def test_academic_lock_released_after_success(
    service,
    request_data,
    mock_engine,
):

    service.academic_search(
        request_data,
        confirmed=True,
    )

    assert service._academic_lock.acquire(
        blocking=False
    )

    service._academic_lock.release()


def test_academic_lock_released_after_failure(
    service,
    request_data,
    mock_engine,
):

    engine, factory = mock_engine

    engine.search.side_effect = RuntimeError(
        "Simulated provider failure."
    )

    with pytest.raises(RuntimeError):

        service.academic_search(
            request_data,
            confirmed=True,
        )

    assert service._academic_lock.acquire(
        blocking=False
    )

    service._academic_lock.release()


def test_academic_lock_released_after_initialisation_failure(
    service,
    request_data,
    mock_engine,
):

    engine, factory = mock_engine

    factory.side_effect = RuntimeError(
        "Simulated initialisation failure."
    )

    with pytest.raises(RuntimeError):

        service.academic_search(
            request_data,
            confirmed=True,
        )

    assert service._academic_lock.acquire(
        blocking=False
    )

    service._academic_lock.release()


def test_consecutive_academic_searches(
    service,
    request_data,
    mock_engine,
):

    engine, factory = mock_engine

    for _ in range(3):

        result = service.academic_search(
            request_data,
            confirmed=True,
        )

        assert result["status"] == "success"

    assert engine.search.call_count == 3


def test_academic_search_during_inference(
    service,
    request_data,
    mock_engine,
):

    assert service._inference_lock.acquire(
        blocking=False
    )

    try:

        result = service.academic_search(
            request_data,
            confirmed=True,
        )

        assert result["status"] == "success"

    finally:

        service._inference_lock.release()


def test_busy_academic_endpoint_returns_409(
    service,
    request_data,
    mock_engine,
):

    app = FastAPI()

    app.include_router(
        create_research_router(service)
    )

    assert service._academic_lock.acquire(
        blocking=False
    )

    try:

        with TestClient(app) as client:

            response = client.post(
                "/api/v1/research/papers",
                json={
                    "search": request_data.model_dump(
                        mode="json"
                    ),
                    "confirmed": True,
                },
            )

        assert response.status_code == 409

        assert (
            "Another academic search"
            in response.json()["detail"]
        )

    finally:

        service._academic_lock.release()


def test_available_academic_endpoint(
    service,
    request_data,
    mock_engine,
):

    app = FastAPI()

    app.include_router(
        create_research_router(service)
    )

    with TestClient(app) as client:

        response = client.post(
            "/api/v1/research/papers",
            json={
                "search": request_data.model_dump(
                    mode="json"
                ),
                "confirmed": True,
            },
        )

    assert response.status_code == 200

    assert response.json()["status"] == "success"
