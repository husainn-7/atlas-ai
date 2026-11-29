
"""Tests for approved NLI model configuration."""

import ast
import re

from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import pytest

from evidence.nli_config import (
    NLI_MODEL_NAME,
    NLI_MODEL_REVISION,
)

from evidence.nli_registry import (
    MODEL_REGISTRY,
    CITECHECK_MODEL_NAME,
    CITECHECK_MODEL_REVISION,
    NLIRegistryError,
    get_model_profile,
    list_model_profiles,
    is_approved_model,
    load_scientific_model,
)

from evidence.nli import (
    NLIEngine,
    NLIModelError,
)


def test_registry_count():

    assert len(MODEL_REGISTRY) == 2


def test_default_model_preserved():

    profile = get_model_profile(NLI_MODEL_NAME)

    assert profile.revision == NLI_MODEL_REVISION

    assert profile.profile == "lightweight"

    assert profile.scientific_specialisation is False


def test_scientific_model():

    profile = get_model_profile(
        CITECHECK_MODEL_NAME
    )

    assert profile.revision == (
        CITECHECK_MODEL_REVISION
    )

    assert profile.profile == "scientific"

    assert profile.scientific_specialisation is True


def test_profile_listing():

    profiles = list_model_profiles()

    assert isinstance(profiles, tuple)

    assert len(profiles) == 2


@pytest.mark.parametrize(
    "name",
    [
        NLI_MODEL_NAME,
        CITECHECK_MODEL_NAME,
    ],
)
def test_approved_models(name):

    assert is_approved_model(name) is True


@pytest.mark.parametrize(
    "name",
    [
        "",
        "unknown/model",
        "main",
        "../model",
        "https://example.com/model",
        None,
        123,
    ],
)
def test_unapproved_models(name):

    assert is_approved_model(name) is False

    with pytest.raises(NLIRegistryError):

        get_model_profile(name)


def test_registry_is_immutable():

    with pytest.raises(TypeError):

        MODEL_REGISTRY["unknown/model"] = None


def test_profile_is_immutable():

    profile = get_model_profile(
        CITECHECK_MODEL_NAME
    )

    with pytest.raises(FrozenInstanceError):

        profile.revision = "main"


@pytest.mark.parametrize(
    "name",
    [
        NLI_MODEL_NAME,
        CITECHECK_MODEL_NAME,
    ],
)
def test_revision_is_full_commit_hash(name):

    profile = get_model_profile(name)

    assert re.fullmatch(
        r"[a-f0-9]{40}",
        profile.revision,
    )


@pytest.mark.parametrize(
    "name",
    [
        NLI_MODEL_NAME,
        CITECHECK_MODEL_NAME,
    ],
)
def test_secure_loading_policy(name):

    profile = get_model_profile(name)

    assert profile.local_files_only is True

    assert profile.trust_remote_code is False

    assert profile.use_safetensors is True


@pytest.mark.parametrize(
    "name",
    [
        NLI_MODEL_NAME,
        CITECHECK_MODEL_NAME,
    ],
)
def test_classification_labels(name):

    profile = get_model_profile(name)

    assert len(profile.labels) == 3

    assert set(profile.labels) == {
        "entailment",
        "contradiction",
        "neutral",
    }


def test_scientific_label_order():

    profile = get_model_profile(
        CITECHECK_MODEL_NAME
    )

    assert profile.labels == (
        "entailment",
        "neutral",
        "contradiction",
    )


def test_scientific_batch_recommendation():

    profile = get_model_profile(
        CITECHECK_MODEL_NAME
    )

    assert profile.recommended_batch_size == 1


def test_scientific_loader_revision_consistency():

    path = (
        Path(__file__).resolve().parent.parent
        / "evidence"
        / "nli_registry.py"
    )

    tree = ast.parse(
        path.read_text(encoding="utf-8")
    )

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "CrossEncoder"
    ]

    assert len(calls) == 1

    keywords = {
        keyword.arg: keyword.value
        for keyword in calls[0].keywords
    }

    assert ast.literal_eval(
        keywords["revision"]
    ) == CITECHECK_MODEL_REVISION

    assert ast.literal_eval(
        keywords["local_files_only"]
    ) is True

    assert ast.literal_eval(
        keywords["trust_remote_code"]
    ) is False


def test_scientific_loader_rejects_gpu():

    with pytest.raises(NLIRegistryError):

        load_scientific_model(
            device="cuda"
        )


def test_scientific_loader_arguments():

    with patch(
        "sentence_transformers.CrossEncoder"
    ) as loader:

        result = load_scientific_model()

        assert result is loader.return_value

        loader.assert_called_once_with(
            CITECHECK_MODEL_NAME,
            revision=CITECHECK_MODEL_REVISION,
            device="cpu",
            max_length=512,
            trust_remote_code=False,
            local_files_only=True,
            model_kwargs={
                "use_safetensors": True,
                "low_cpu_mem_usage": True,
            },
        )


def test_engine_blocks_unknown_repository():

    engine = NLIEngine(
        model_name="unknown/model"
    )

    with patch(
        "sentence_transformers.CrossEncoder"
    ) as loader:

        with pytest.raises(NLIModelError):

            engine.load_model()

        loader.assert_not_called()


def test_scientific_engine_dispatch():

    engine = NLIEngine(
        model_name=CITECHECK_MODEL_NAME,
        batch_size=1,
    )

    with patch(
        "evidence.nli.load_scientific_model"
    ) as loader:

        candidate = loader.return_value

        candidate.config.id2label = {
            0: "entailment",
            1: "neutral",
            2: "contradiction",
        }

        assert engine.load_model() is candidate

        assert engine.labels == (
            "entailment",
            "neutral",
            "contradiction",
        )

        loader.assert_called_once_with(
            device="cpu"
        )

        engine.unload_model()

        assert engine.is_loaded is False
