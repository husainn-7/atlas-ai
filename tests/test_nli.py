
"""Natural language inference regression tests for ATLAS AI."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from evidence.nli import (
    NLIEngine,
    NLIModelError,
    NLIValidationError,
    NLIInferenceError,
)

from evidence.nli_config import (
    NLI_MODEL_NAME,
    NLI_MAX_PAIRS,
    NLI_MAX_BATCH_SIZE,
    NLI_MAX_SEQUENCE_LENGTH,
)

from evidence.nli_schemas import NLIPair


PREMISE = (
    "Artificial intelligence supports cybersecurity "
    "through anomaly detection and pattern recognition."
)

HYPOTHESIS = (
    "Artificial intelligence supports cybersecurity "
    "through anomaly detection."
)


@pytest.fixture
def model():

    instance = Mock()

    instance.config = SimpleNamespace(
        id2label={
            0: "contradiction",
            1: "entailment",
            2: "neutral",
        }
    )

    instance.tokenizer.return_value = {
        "input_ids": list(range(30))
    }

    instance.predict.side_effect = (
        lambda inputs, **kwargs: np.tile(
            [0.02, 0.94, 0.04],
            (len(inputs), 1),
        )
    )

    return instance


@pytest.fixture
def engine(model):

    return NLIEngine(model=model)


@pytest.fixture
def pair():

    return NLIPair(
        premise=PREMISE,
        hypothesis=HYPOTHESIS,
    )


# =========================================
# ENGINE INITIALISATION
# =========================================

class TestInitialisation:

    def test_default_model(self):

        engine = NLIEngine()

        assert engine.model_name == NLI_MODEL_NAME

    def test_cpu_device(self):

        assert NLIEngine().device == "cpu"

    def test_lazy_initialisation(self):

        engine = NLIEngine()

        assert engine.is_loaded is False

        assert engine.labels is None

    def test_injected_model(self, engine):

        assert engine.is_loaded is True

    def test_default_batch_size(self):

        assert NLIEngine().batch_size == 4

    @pytest.mark.parametrize(
        "name",
        ["", " ", None, 123],
    )
    def test_invalid_model_name(self, name):

        with pytest.raises(NLIValidationError):

            NLIEngine(model_name=name)

    @pytest.mark.parametrize(
        "device",
        ["cuda", "mps", "gpu"],
    )
    def test_unsupported_device(self, device):

        with pytest.raises(NLIValidationError):

            NLIEngine(device=device)

    @pytest.mark.parametrize(
        "size",
        [0, -1, True, 1.5, NLI_MAX_BATCH_SIZE + 1],
    )
    def test_invalid_batch_size(self, size):

        with pytest.raises(NLIValidationError):

            NLIEngine(batch_size=size)

    @pytest.mark.parametrize(
        "value",
        [-0.1, 1.1, True, float("nan"), float("inf")],
    )
    def test_invalid_confidence_threshold(self, value):

        with pytest.raises(NLIValidationError):

            NLIEngine(minimum_confidence=value)

    @pytest.mark.parametrize(
        "value",
        [-0.1, 1.1, True, float("nan")],
    )
    def test_invalid_margin_threshold(self, value):

        with pytest.raises(NLIValidationError):

            NLIEngine(minimum_margin=value)


# =========================================
# MODEL LABEL VALIDATION
# =========================================

class TestLabelMapping:

    def test_default_label_mapping(self, engine):

        assert engine.labels == (
            "contradiction",
            "entailment",
            "neutral",
        )

    def test_reordered_labels(self, model):

        model.config.id2label = {
            0: "neutral",
            1: "contradiction",
            2: "entailment",
        }

        engine = NLIEngine(model=model)

        assert engine.labels == (
            "neutral",
            "contradiction",
            "entailment",
        )

    def test_string_label_identifiers(self, model):

        model.config.id2label = {
            "0": "contradiction",
            "1": "entailment",
            "2": "neutral",
        }

        engine = NLIEngine(model=model)

        assert len(engine.labels) == 3

    def test_uppercase_labels(self, model):

        model.config.id2label = {
            0: "CONTRADICTION",
            1: "ENTAILMENT",
            2: "NEUTRAL",
        }

        engine = NLIEngine(model=model)

        assert engine.labels[1] == "entailment"

    @pytest.mark.parametrize(
        "mapping",
        [
            {},
            {0: "entailment"},
            {
                0: "LABEL_0",
                1: "LABEL_1",
                2: "LABEL_2",
            },
            {
                0: "entailment",
                1: "entailment",
                2: "neutral",
            },
            {
                0: "contradiction",
                1: "entailment",
                3: "neutral",
            },
        ],
    )
    def test_invalid_mapping(self, model, mapping):

        model.config.id2label = mapping

        with pytest.raises(NLIModelError):

            NLIEngine(model=model)


# =========================================
# INPUT VALIDATION
# =========================================

class TestInputValidation:

    @pytest.mark.parametrize(
        "pairs",
        [None, [], "invalid", [None], [{}]],
    )
    def test_invalid_pairs(self, engine, pairs):

        with pytest.raises(NLIValidationError):

            engine.predict(pairs)

        engine._model.predict.assert_not_called()

    def test_excessive_pairs(self, engine, pair):

        with pytest.raises(NLIValidationError):

            engine.predict(
                [pair] * (NLI_MAX_PAIRS + 1)
            )

        engine._model.predict.assert_not_called()

    def test_empty_premise(self, engine):

        with pytest.raises(NLIValidationError):

            engine.classify("", HYPOTHESIS)

    def test_empty_hypothesis(self, engine):

        with pytest.raises(NLIValidationError):

            engine.classify(PREMISE, "")

    def test_control_character_rejected(self, engine):

        with pytest.raises(NLIValidationError):

            engine.classify(
                "Research\x00evidence",
                HYPOTHESIS,
            )

        engine._model.predict.assert_not_called()


# =========================================
# TOKEN SEQUENCE PROTECTION
# =========================================

class TestSequenceProtection:

    def test_exact_sequence_limit(
        self,
        engine,
        model,
        pair,
    ):

        model.tokenizer.return_value = {
            "input_ids": list(
                range(NLI_MAX_SEQUENCE_LENGTH)
            )
        }

        result = engine.predict([pair])

        assert result.total_pairs == 1

    def test_excessive_sequence_rejected(
        self,
        engine,
        model,
        pair,
    ):

        model.tokenizer.return_value = {
            "input_ids": list(
                range(NLI_MAX_SEQUENCE_LENGTH + 1)
            )
        }

        with pytest.raises(NLIValidationError):

            engine.predict([pair])

        model.predict.assert_not_called()

    def test_no_silent_truncation(
        self,
        engine,
        model,
        pair,
    ):

        engine.predict([pair])

        arguments = (
            model.tokenizer.call_args.kwargs
        )

        assert arguments["truncation"] is False

        assert arguments["add_special_tokens"] is True

    def test_missing_tokenizer(
        self,
        engine,
        model,
        pair,
    ):

        model.tokenizer = None

        with pytest.raises(NLIModelError):

            engine.predict([pair])

    def test_tokenizer_failure(
        self,
        engine,
        model,
        pair,
    ):

        model.tokenizer.side_effect = RuntimeError(
            "Tokenizer failure"
        )

        with pytest.raises(NLIValidationError):

            engine.predict([pair])


# =========================================
# PROBABILITY VALIDATION
# =========================================

class TestProbabilityValidation:

    def test_valid_probabilities(self, engine):

        values = engine.validate_probabilities(
            [[0.02, 0.94, 0.04]],
            expected_count=1,
        )

        assert values.shape == (1, 3)

    @pytest.mark.parametrize(
        "values",
        [
            [[0.4, 0.6]],
            [[0.2, 0.3, 0.4]],
            [[-0.1, 0.9, 0.2]],
            [[1.1, 0.0, 0.0]],
            [[float("nan"), 0.5, 0.5]],
            [[float("inf"), 0.0, 0.0]],
            ["invalid"],
            [[0.2, 0.4, 0.4], [0.2, 0.4, 0.4]],
        ],
    )
    def test_invalid_probabilities(
        self,
        engine,
        values,
    ):

        with pytest.raises(NLIValidationError):

            engine.validate_probabilities(
                values,
                expected_count=1,
            )


# =========================================
# CLASSIFICATION AND ABSTENTION
# =========================================

class TestClassification:

    @pytest.mark.parametrize(
        "scores,expected",
        [
            ([0.02, 0.94, 0.04], "entailment"),
            ([0.95, 0.02, 0.03], "contradiction"),
            ([0.03, 0.02, 0.95], "neutral"),
        ],
    )
    def test_accepted_classification(
        self,
        engine,
        model,
        pair,
        scores,
        expected,
    ):

        model.predict.side_effect = None

        model.predict.return_value = np.array(
            [scores]
        )

        result = engine.predict([pair])

        prediction = result.predictions[0]

        assert prediction.classification == expected

        assert prediction.accepted is True

        assert prediction.independently_verified is False

    def test_low_confidence_abstention(
        self,
        engine,
        model,
        pair,
    ):

        model.predict.side_effect = None

        model.predict.return_value = np.array(
            [[0.15, 0.70, 0.15]]
        )

        prediction = engine.predict(
            [pair]
        ).predictions[0]

        assert prediction.classification == "uncertain"

        assert prediction.accepted is False

    def test_small_margin_abstention(
        self,
        model,
        pair,
    ):

        engine = NLIEngine(
            model=model,
            minimum_confidence=0.4,
            minimum_margin=0.15,
        )

        model.predict.side_effect = None

        model.predict.return_value = np.array(
            [[0.45, 0.50, 0.05]]
        )

        prediction = engine.predict(
            [pair]
        ).predictions[0]

        assert prediction.classification == "uncertain"

    def test_tied_prediction_rejected(
        self,
        model,
        pair,
    ):

        engine = NLIEngine(
            model=model,
            minimum_confidence=0.0,
            minimum_margin=0.0,
        )

        model.predict.side_effect = None

        model.predict.return_value = np.array(
            [[0.5, 0.5, 0.0]]
        )

        prediction = engine.predict(
            [pair]
        ).predictions[0]

        assert prediction.accepted is False

    def test_confidence_and_margin(
        self,
        engine,
        pair,
    ):

        prediction = engine.predict(
            [pair]
        ).predictions[0]

        assert prediction.confidence == pytest.approx(
            0.94
        )

        assert prediction.margin == pytest.approx(
            0.90
        )

    def test_reordered_label_classification(
        self,
        model,
        pair,
    ):

        model.config.id2label = {
            0: "neutral",
            1: "contradiction",
            2: "entailment",
        }

        engine = NLIEngine(model=model)

        prediction = engine.predict(
            [pair]
        ).predictions[0]

        assert (
            prediction.classification
            == "contradiction"
        )

    def test_single_pair_classification(self, engine):

        prediction = engine.classify(
            PREMISE,
            HYPOTHESIS,
        )

        assert prediction.classification == "entailment"

        assert prediction.pair.premise == PREMISE

        assert prediction.pair.hypothesis == HYPOTHESIS


# =========================================
# BATCH INFERENCE
# =========================================

class TestBatchInference:

    def test_batch_processing(
        self,
        engine,
        model,
        pair,
    ):

        result = engine.predict(
            [pair] * 9
        )

        assert result.total_pairs == 9

        assert model.predict.call_count == 3

    def test_prediction_counts(
        self,
        engine,
        pair,
    ):

        result = engine.predict(
            [pair] * 5
        )

        assert result.accepted_predictions == 5

        assert result.uncertain_predictions == 0

    def test_input_order_preserved(
        self,
        engine,
    ):

        pairs = [
            NLIPair(
                premise=f"Research evidence {i}",
                hypothesis=f"Research claim {i}",
            )
            for i in range(7)
        ]

        result = engine.predict(pairs)

        assert [
            prediction.pair
            for prediction in result.predictions
        ] == pairs

    def test_softmax_requested(
        self,
        engine,
        model,
        pair,
    ):

        engine.predict([pair])

        arguments = (
            model.predict.call_args.kwargs
        )

        assert arguments["apply_softmax"] is True

        assert arguments["convert_to_numpy"] is True

        assert arguments["convert_to_tensor"] is False

    def test_inference_failure(
        self,
        engine,
        model,
        pair,
    ):

        model.predict.side_effect = RuntimeError(
            "Inference failed"
        )

        with pytest.raises(NLIInferenceError):

            engine.predict([pair])


# =========================================
# MODEL RESOURCE MANAGEMENT
# =========================================

class TestResourceManagement:

    def test_unload_model(self, engine):

        engine.unload_model()

        assert engine.is_loaded is False

        assert engine.labels is None

    def test_unload_uninitialised_model(self):

        engine = NLIEngine()

        engine.unload_model()

        assert engine.is_loaded is False

    def test_reuse_loaded_model(
        self,
        engine,
        model,
    ):

        assert engine.load_model() is model

        assert engine.load_model() is model

    def test_offline_loading_configuration(
        self,
        monkeypatch,
        model,
    ):

        constructor = Mock(
            return_value=model
        )

        monkeypatch.setattr(
            "sentence_transformers.CrossEncoder",
            constructor,
        )

        engine = NLIEngine()

        assert engine.load_model() is model

        arguments = constructor.call_args.kwargs

        assert arguments["device"] == "cpu"

        assert arguments["local_files_only"] is True

        assert arguments["trust_remote_code"] is False

        assert arguments["max_length"] == 512

        assert arguments["model_kwargs"] == {
            "use_safetensors": True
        }

    def test_missing_local_model(
        self,
        monkeypatch,
    ):

        constructor = Mock(
            side_effect=OSError(
                "Model unavailable"
            )
        )

        monkeypatch.setattr(
            "sentence_transformers.CrossEncoder",
            constructor,
        )

        engine = NLIEngine()

        with pytest.raises(NLIModelError):

            engine.load_model()

        assert engine.is_loaded is False

        assert engine.labels is None
