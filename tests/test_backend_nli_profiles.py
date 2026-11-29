
"""Regression tests for managed backend NLI profiles."""

from unittest.mock import Mock

import pytest

from pydantic import ValidationError

from backend.data_schemas import EvidenceAPIRequest

from backend.data_service import (
    DataService,
    ManagedNLIAdapter,
)

from evidence.nli_config import NLI_MODEL_NAME

from evidence.nli_registry import CITECHECK_MODEL_NAME

from evidence.nli_manager import NLIModelManager


def test_default_profile():

    request = EvidenceAPIRequest(
        claim="Test claim",
        assessment_method="nli",
    )

    assert request.nli_profile == "lightweight"


@pytest.mark.parametrize(
    "profile",
    ["lightweight", "scientific"],
)
def test_approved_profiles(profile):

    request = EvidenceAPIRequest(
        claim="Test claim",
        assessment_method="nli",
        nli_profile=profile,
    )

    assert request.nli_profile == profile


@pytest.mark.parametrize(
    "profile",
    [
        "unknown",
        "cuda",
        "../model",
        "",
        None,
        123,
        "hassanedwan/citecheck-nli-ft-base",
    ],
)
def test_invalid_profiles(profile):

    with pytest.raises(ValidationError):

        EvidenceAPIRequest(
            claim="Test claim",
            assessment_method="nli",
            nli_profile=profile,
        )


def test_existing_llm_default():

    request = EvidenceAPIRequest(
        claim="Test claim",
    )

    assert request.assessment_method == "llm"

    assert request.model == "light"


def test_manager_initialisation():

    service = DataService(
        research_service=Mock()
    )

    assert isinstance(
        service._nli_manager,
        NLIModelManager,
    )

    assert service._nli_manager.active_model is None

    assert service._nli_manager.is_loaded is False


def test_lightweight_adapter():

    service = DataService(
        research_service=Mock()
    )

    adapter = service.get_nli_engine()

    assert isinstance(
        adapter,
        ManagedNLIAdapter,
    )

    assert adapter.model_name == NLI_MODEL_NAME


def test_scientific_adapter():

    service = DataService(
        research_service=Mock()
    )

    adapter = (
        service.get_scientific_nli_engine()
    )

    assert isinstance(
        adapter,
        ManagedNLIAdapter,
    )

    assert adapter.model_name == CITECHECK_MODEL_NAME


def test_lightweight_adapter_reuse():

    service = DataService(
        research_service=Mock()
    )

    assert (
        service.get_nli_engine()
        is service.get_nli_engine()
    )


def test_shared_manager():

    service = DataService(
        research_service=Mock()
    )

    lightweight = service.get_nli_engine()

    scientific = (
        service.get_scientific_nli_engine()
    )

    assert (
        lightweight.manager
        is scientific.manager
    )


def test_adapters_do_not_load_models():

    service = DataService(
        research_service=Mock()
    )

    service.get_nli_engine()

    service.get_scientific_nli_engine()

    assert service._nli_manager.is_loaded is False


@pytest.mark.parametrize(
    "model_name",
    [
        NLI_MODEL_NAME,
        CITECHECK_MODEL_NAME,
    ],
)
def test_adapter_dispatch(model_name):

    manager = Mock()

    adapter = ManagedNLIAdapter(
        manager,
        model_name,
    )

    result = adapter.classify(
        premise="Scientific evidence",
        hypothesis="Research claim",
    )

    manager.classify.assert_called_once_with(
        premise="Scientific evidence",
        hypothesis="Research claim",
        model_name=model_name,
    )

    assert result is manager.classify.return_value


def test_manager_failure_propagates():

    manager = Mock()

    manager.classify.side_effect = RuntimeError(
        "Inference failed"
    )

    adapter = ManagedNLIAdapter(
        manager,
        CITECHECK_MODEL_NAME,
    )

    with pytest.raises(RuntimeError):

        adapter.classify(
            "Evidence",
            "Claim",
        )

    manager.classify.assert_called_once()


def test_separate_service_instances():

    first = DataService(
        research_service=Mock()
    )

    second = DataService(
        research_service=Mock()
    )

    assert (
        first._nli_manager
        is not second._nli_manager
    )
