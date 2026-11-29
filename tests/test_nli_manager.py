
"""Regression tests for memory-conscious NLI model management."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from evidence.nli import NLIModelError

from evidence.nli_config import NLI_MODEL_NAME

from evidence.nli_registry import (
    CITECHECK_MODEL_NAME,
    get_model_profile,
)

from evidence.nli_manager import NLIModelManager


class FakeEngine:

    def __init__(
        self,
        model_name,
        batch_size,
        events,
    ):

        self.model_name = model_name

        self.batch_size = batch_size

        self.events = events

        self.is_loaded = False

        self.labels = get_model_profile(
            model_name
        ).labels

    def load_model(self):

        self.events.append(
            ("load", self.model_name)
        )

        self.is_loaded = True

        return self

    def unload_model(self):

        self.events.append(
            ("unload", self.model_name)
        )

        self.is_loaded = False

    def classify(self, premise, hypothesis):

        assert self.is_loaded

        self.events.append(
            ("classify", self.model_name)
        )

        return {
            "model": self.model_name,
            "premise": premise,
            "hypothesis": hypothesis,
        }

    def predict(self, pairs):

        assert self.is_loaded

        return {
            "model": self.model_name,
            "pairs": pairs,
        }


@pytest.fixture
def setup_manager(monkeypatch):

    events = []

    engines = []

    monkeypatch.setattr(
        "evidence.nli_manager.gc.collect",
        lambda: 0,
    )

    def factory(model_name, batch_size):

        engine = FakeEngine(
            model_name,
            batch_size,
            events,
        )

        engines.append(engine)

        return engine

    manager = NLIModelManager(
        engine_factory=factory
    )

    return manager, events, engines


def test_initial_state(setup_manager):

    manager, _, engines = setup_manager

    assert manager.active_model is None

    assert manager.is_loaded is False

    assert engines == []


def test_default_model(setup_manager):

    manager, _, engines = setup_manager

    result = manager.classify(
        "Evidence",
        "Claim",
    )

    assert result["model"] == NLI_MODEL_NAME

    assert len(engines) == 1

    assert manager.is_loaded


def test_scientific_model(setup_manager):

    manager, _, engines = setup_manager

    result = manager.classify(
        "Evidence",
        "Claim",
        model_name=CITECHECK_MODEL_NAME,
    )

    assert result["model"] == CITECHECK_MODEL_NAME

    assert engines[0].batch_size == 1


def test_lightweight_batch_size(setup_manager):

    manager, _, engines = setup_manager

    manager.classify("Evidence", "Claim")

    assert engines[0].batch_size == 4


def test_model_reuse(setup_manager):

    manager, events, engines = setup_manager

    manager.classify("Evidence one", "Claim")

    manager.classify("Evidence two", "Claim")

    assert len(engines) == 1

    assert events.count(
        ("load", NLI_MODEL_NAME)
    ) == 1


def test_switching_order(setup_manager):

    manager, events, _ = setup_manager

    manager.classify("Evidence", "Claim")

    manager.classify(
        "Evidence",
        "Claim",
        model_name=CITECHECK_MODEL_NAME,
    )

    assert events.index(
        ("unload", NLI_MODEL_NAME)
    ) < events.index(
        ("load", CITECHECK_MODEL_NAME)
    )


def test_only_one_loaded_model(setup_manager):

    manager, _, engines = setup_manager

    manager.classify("Evidence", "Claim")

    manager.classify(
        "Evidence",
        "Claim",
        model_name=CITECHECK_MODEL_NAME,
    )

    assert sum(
        engine.is_loaded
        for engine in engines
    ) == 1


def test_switch_back(setup_manager):

    manager, _, engines = setup_manager

    manager.classify("Evidence", "Claim")

    manager.classify(
        "Evidence",
        "Claim",
        model_name=CITECHECK_MODEL_NAME,
    )

    manager.classify("Evidence", "Claim")

    assert manager.active_model == NLI_MODEL_NAME

    assert len(engines) == 3

    assert sum(
        engine.is_loaded
        for engine in engines
    ) == 1


def test_unload(setup_manager):

    manager, _, engines = setup_manager

    manager.classify("Evidence", "Claim")

    manager.unload()

    assert manager.is_loaded is False

    assert manager.active_model is None

    assert engines[0].is_loaded is False


def test_repeated_unload(setup_manager):

    manager, _, _ = setup_manager

    manager.classify("Evidence", "Claim")

    manager.unload()

    manager.unload()

    assert manager.status()["unload_count"] == 1


def test_reload_after_unload(setup_manager):

    manager, _, engines = setup_manager

    manager.classify("Evidence", "Claim")

    manager.unload()

    manager.classify("Evidence", "Claim")

    assert len(engines) == 2

    assert manager.is_loaded


@pytest.mark.parametrize(
    "name",
    [
        "unknown/model",
        "../model",
        "",
        None,
        123,
    ],
)
def test_unapproved_models(
    setup_manager,
    name,
):

    manager, _, engines = setup_manager

    with pytest.raises(NLIModelError):

        manager.classify(
            "Evidence",
            "Claim",
            model_name=name,
        )

    assert engines == []


def test_invalid_model_preserves_active_model(
    setup_manager,
):

    manager, _, _ = setup_manager

    manager.classify("Evidence", "Claim")

    with pytest.raises(NLIModelError):

        manager.classify(
            "Evidence",
            "Claim",
            model_name="unknown/model",
        )

    assert manager.active_model == NLI_MODEL_NAME

    assert manager.is_loaded


def test_failed_loading(monkeypatch):

    monkeypatch.setattr(
        "evidence.nli_manager.gc.collect",
        lambda: 0,
    )

    engine = Mock()

    engine.load_model.side_effect = (
        NLIModelError("Loading failed")
    )

    manager = NLIModelManager(
        engine_factory=lambda **kwargs: engine
    )

    with pytest.raises(NLIModelError):

        manager.classify("Evidence", "Claim")

    engine.unload_model.assert_called_once()

    assert manager.active_model is None

    assert manager.is_loaded is False


def test_failed_switch_releases_old_model(
    setup_manager,
    monkeypatch,
):

    manager, _, engines = setup_manager

    manager.classify("Evidence", "Claim")

    failed = Mock()

    failed.load_model.side_effect = (
        NLIModelError("Loading failed")
    )

    monkeypatch.setattr(
        manager,
        "_engine_factory",
        lambda **kwargs: failed,
    )

    with pytest.raises(NLIModelError):

        manager.classify(
            "Evidence",
            "Claim",
            model_name=CITECHECK_MODEL_NAME,
        )

    assert engines[0].is_loaded is False

    assert manager.active_model is None

    assert manager.is_loaded is False

    failed.unload_model.assert_called_once()


def test_label_mismatch(monkeypatch):

    monkeypatch.setattr(
        "evidence.nli_manager.gc.collect",
        lambda: 0,
    )

    engine = Mock()

    engine.is_loaded = True

    engine.labels = (
        "neutral",
        "entailment",
        "contradiction",
    )

    manager = NLIModelManager(
        engine_factory=lambda **kwargs: engine
    )

    with pytest.raises(NLIModelError):

        manager.classify("Evidence", "Claim")

    engine.unload_model.assert_called_once()

    assert manager.active_model is None


def test_batch_prediction(setup_manager):

    manager, _, _ = setup_manager

    pairs = ["test pair"]

    result = manager.predict(
        pairs,
        model_name=CITECHECK_MODEL_NAME,
    )

    assert result["model"] == CITECHECK_MODEL_NAME

    assert result["pairs"] == pairs


def test_lifecycle_counters(setup_manager):

    manager, _, _ = setup_manager

    manager.classify("Evidence", "Claim")

    manager.classify("Evidence", "Claim")

    manager.classify(
        "Evidence",
        "Claim",
        model_name=CITECHECK_MODEL_NAME,
    )

    manager.unload()

    status = manager.status()

    assert status["load_count"] == 2

    assert status["switch_count"] == 1

    assert status["unload_count"] == 2


def test_security_status(setup_manager):

    manager, _, _ = setup_manager

    status = manager.status()

    assert status["maximum_managed_models"] == 1

    assert status["automatic_fallback"] is False

    assert status["automatic_download"] is False


def test_concurrent_model_reuse(setup_manager):

    manager, _, engines = setup_manager

    def classify(index):

        return manager.classify(
            f"Evidence {index}",
            "Claim",
        )

    with ThreadPoolExecutor(
        max_workers=4
    ) as executor:

        results = list(
            executor.map(classify, range(12))
        )

    assert len(results) == 12

    assert len(engines) == 1


def test_concurrent_model_switching(setup_manager):

    manager, events, engines = setup_manager

    models = [
        NLI_MODEL_NAME,
        CITECHECK_MODEL_NAME,
    ] * 6

    def classify(model_name):

        return manager.classify(
            "Evidence",
            "Claim",
            model_name=model_name,
        )

    with ThreadPoolExecutor(
        max_workers=4
    ) as executor:

        results = list(
            executor.map(classify, models)
        )

    assert [
        result["model"]
        for result in results
    ] == models

    active = set()

    for action, model_name in events:

        if action == "load":

            assert not active

            active.add(model_name)

        elif action == "unload":

            active.remove(model_name)

        elif action == "classify":

            assert active == {model_name}

    assert sum(
        engine.is_loaded
        for engine in engines
    ) == 1
