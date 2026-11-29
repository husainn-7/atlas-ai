
"""Local natural language inference engine for ATLAS AI."""

import time

from threading import RLock

import numpy as np

from evidence.nli_registry import (
    get_model_profile,
    load_scientific_model,
)


from evidence.nli_config import (
    NLI_MODEL_NAME,
    NLI_DEVICE,
    NLI_MAX_SEQUENCE_LENGTH,
    NLI_DEFAULT_BATCH_SIZE,
    NLI_MAX_BATCH_SIZE,
    NLI_MAX_PAIRS,
    NLI_LABELS,
    NLI_MINIMUM_CONFIDENCE,
    NLI_MINIMUM_MARGIN,
)

from evidence.nli_schemas import (
    NLIPair,
    NLIProbabilities,
    NLIPrediction,
    NLIResponse,
)

from core.prompt_security import (
    validate_prompt,
    PromptSecurityError,
)

from evidence.nli_config import (
    NLI_MAX_PREMISE_CHARACTERS,
    NLI_MAX_HYPOTHESIS_CHARACTERS,
)


# =========================================
# NLI EXCEPTIONS
# =========================================

class NLIError(Exception):
    """Base exception for NLI operations."""


class NLIModelError(NLIError):
    """Raised when the NLI model cannot be loaded."""


class NLIValidationError(NLIError):
    """Raised when NLI inputs or outputs are invalid."""


class NLIInferenceError(NLIError):
    """Raised when local NLI inference fails."""


# =========================================
# NATURAL LANGUAGE INFERENCE ENGINE
# =========================================

class NLIEngine:

    def __init__(
        self,
        model_name: str = NLI_MODEL_NAME,
        device: str = NLI_DEVICE,
        batch_size: int = NLI_DEFAULT_BATCH_SIZE,
        minimum_confidence: float = NLI_MINIMUM_CONFIDENCE,
        minimum_margin: float = NLI_MINIMUM_MARGIN,
        model=None,
    ):

        if (
            not isinstance(model_name, str)
            or not model_name.strip()
            or len(model_name.strip()) > 250
        ):

            raise NLIValidationError(
                "Invalid NLI model name."
            )

        if device != "cpu":

            raise NLIValidationError(
                "Only CPU inference is supported."
            )

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or not 1 <= batch_size <= NLI_MAX_BATCH_SIZE
        ):

            raise NLIValidationError(
                "Invalid NLI batch size."
            )

        self.validate_threshold(
            minimum_confidence,
            "confidence",
        )

        self.validate_threshold(
            minimum_margin,
            "margin",
        )

        self.model_name = model_name.strip()

        self.device = device

        self.batch_size = batch_size

        self.minimum_confidence = float(
            minimum_confidence
        )

        self.minimum_margin = float(
            minimum_margin
        )

        self._model = None

        self._labels = None

        self._lock = RLock()

        if model is not None:

            labels = self.resolve_labels(model)

            self._model = model

            self._labels = labels

    # =====================================
    # CONFIGURATION VALIDATION
    # =====================================

    @staticmethod
    def validate_threshold(value, label):

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0.0 <= value <= 1.0
        ):

            raise NLIValidationError(
                f"Invalid NLI {label} threshold."
            )

    # =====================================
    # MODEL STATE
    # =====================================

    @property
    def is_loaded(self) -> bool:

        with self._lock:

            return self._model is not None

    @property
    def labels(self):

        with self._lock:

            if self._labels is None:

                return None

            return tuple(self._labels)

    # =====================================
    # MODEL LABEL VALIDATION
    # =====================================

    @staticmethod
    def resolve_labels(model):

        config = getattr(
            model,
            "config",
            None,
        )

        if config is None:

            underlying_model = getattr(
                model,
                "model",
                None,
            )

            config = getattr(
                underlying_model,
                "config",
                None,
            )

        if config is None:

            raise NLIModelError(
                "NLI model configuration is unavailable."
            )

        mapping = getattr(
            config,
            "id2label",
            None,
        )

        if (
            not isinstance(mapping, dict)
            or len(mapping) != 3
        ):

            raise NLIModelError(
                "Expected three NLI classification labels."
            )

        labels = {}

        for index, label in mapping.items():

            if isinstance(index, bool):

                raise NLIModelError(
                    "Invalid NLI label identifier."
                )

            if isinstance(index, str):

                if index not in {"0", "1", "2"}:

                    raise NLIModelError(
                        "Invalid NLI label identifier."
                    )

                index = int(index)

            if (
                not isinstance(index, int)
                or index not in {0, 1, 2}
                or index in labels
            ):

                raise NLIModelError(
                    "Invalid NLI label mapping."
                )

            if not isinstance(label, str):

                raise NLIModelError(
                    "Invalid NLI label."
                )

            labels[index] = (
                label.strip().lower()
            )

        ordered_labels = tuple(
            labels[index]
            for index in range(3)
        )

        if set(ordered_labels) != set(NLI_LABELS):

            raise NLIModelError(
                "Unsupported NLI classification labels."
            )

        return ordered_labels

    # =====================================
    # LAZY OFFLINE MODEL LOADING
    # =====================================

    def load_model(self):

        with self._lock:

            if self._model is not None:

                return self._model

            try:

                from sentence_transformers import (
                    CrossEncoder,
                )

                profile = get_model_profile(self.model_name)
                if profile.scientific_specialisation:
                    candidate = load_scientific_model(
                        device=self.device,
                    )
                else:
                    candidate = CrossEncoder(
                        self.model_name,
                        device=self.device,
                        max_length=NLI_MAX_SEQUENCE_LENGTH,
                        trust_remote_code=False,
                        revision="b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",
                        local_files_only=True,
                        model_kwargs={
                            "use_safetensors": True,
                        },
                    )

                labels = self.resolve_labels(
                    candidate
                )

                self._model = candidate

                self._labels = labels

                return self._model

            except NLIError:

                raise

            except Exception as exception:

                raise NLIModelError(
                    "Unable to load the local NLI model. "
                    "Ensure the approved model is installed "
                    "in the local model cache."
                ) from exception

    # =====================================
    # INPUT VALIDATION
    # =====================================

    @staticmethod
    def validate_pairs(pairs):

        if (
            not isinstance(pairs, list)
            or not 1 <= len(pairs) <= NLI_MAX_PAIRS
        ):

            raise NLIValidationError(
                f"Supply between 1 and "
                f"{NLI_MAX_PAIRS} NLI pairs."
            )

        validated = []

        for pair in pairs:

            if not isinstance(pair, NLIPair):

                raise NLIValidationError(
                    "Expected validated NLIPair objects."
                )

            try:

                premise = validate_prompt(
                    pair.premise,
                    maximum_characters=(
                        NLI_MAX_PREMISE_CHARACTERS
                    ),
                    label="NLI premise",
                )

                hypothesis = validate_prompt(
                    pair.hypothesis,
                    maximum_characters=(
                        NLI_MAX_HYPOTHESIS_CHARACTERS
                    ),
                    label="NLI hypothesis",
                )

                validated.append(
                    NLIPair(
                        premise=premise,
                        hypothesis=hypothesis,
                    )
                )

            except (
                PromptSecurityError,
                ValueError,
            ) as exception:

                raise NLIValidationError(
                    "Invalid NLI text input."
                ) from exception

        return validated

    # =====================================
    # SEQUENCE LENGTH PROTECTION
    # =====================================

    @staticmethod
    def validate_sequence_lengths(model, pairs):

        tokenizer = getattr(
            model,
            "tokenizer",
            None,
        )

        if tokenizer is None:

            raise NLIModelError(
                "NLI tokenizer is unavailable."
            )

        for index, pair in enumerate(pairs):

            try:

                encoded = tokenizer(
                    pair.premise,
                    pair.hypothesis,
                    add_special_tokens=True,
                    truncation=False,
                    return_attention_mask=False,
                    return_token_type_ids=False,
                    verbose=False,
                )

                token_count = len(
                    encoded["input_ids"]
                )

            except Exception as exception:

                raise NLIValidationError(
                    "Unable to validate NLI sequence length."
                ) from exception

            if token_count > NLI_MAX_SEQUENCE_LENGTH:

                raise NLIValidationError(
                    f"NLI pair {index + 1} exceeds "
                    "the model sequence limit. "
                    "Silent truncation is not permitted."
                )

    # =====================================
    # PROBABILITY VALIDATION
    # =====================================

    @staticmethod
    def validate_probabilities(
        probabilities,
        expected_count,
    ):

        try:

            values = np.asarray(
                probabilities,
                dtype=np.float64,
            )

        except (TypeError, ValueError) as exception:

            raise NLIValidationError(
                "Invalid NLI probability data."
            ) from exception

        if values.shape != (expected_count, 3):

            raise NLIValidationError(
                "Unexpected NLI probability shape."
            )

        if not np.isfinite(values).all():

            raise NLIValidationError(
                "NLI probabilities contain "
                "non-finite values."
            )

        if np.any(values < 0.0) or np.any(values > 1.0):

            raise NLIValidationError(
                "NLI probabilities are outside "
                "the valid range."
            )

        totals = values.sum(
            axis=1
        )

        if not np.allclose(
            totals,
            1.0,
            atol=0.0001,
            rtol=0.0,
        ):

            raise NLIValidationError(
                "NLI probabilities must sum to one."
            )

        return values

    # =====================================
    # CONFIDENCE-BASED CLASSIFICATION
    # =====================================

    def build_prediction(
        self,
        pair,
        values,
        labels,
    ):

        scores = {
            label: float(value)
            for label, value in zip(
                labels,
                values,
                strict=True,
            )
        }

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        predicted_label = ranked[0][0]

        confidence = ranked[0][1]

        margin = (
            ranked[0][1]
            - ranked[1][1]
        )

        accepted = (
            confidence >= self.minimum_confidence
            and margin >= self.minimum_margin
            and margin > 0.0
        )

        classification = (
            predicted_label
            if accepted
            else "uncertain"
        )

        return NLIPrediction(
            pair=pair,

            probabilities=NLIProbabilities(
                **scores
            ),

            predicted_label=predicted_label,

            classification=classification,

            confidence=confidence,

            margin=margin,

            accepted=accepted,

            independently_verified=False,
        )

    # =====================================
    # BATCH INFERENCE
    # =====================================

    def predict(
        self,
        pairs: list[NLIPair],
    ) -> NLIResponse:

        started_at = time.perf_counter()

        pairs = self.validate_pairs(
            pairs
        )

        with self._lock:

            model = self.load_model()

            labels = self._labels

            self.validate_sequence_lengths(
                model,
                pairs,
            )

            predictions = []

            try:

                from torch.nn import Identity

                for start in range(
                    0,
                    len(pairs),
                    self.batch_size,
                ):

                    batch = pairs[
                        start:start + self.batch_size
                    ]

                    inputs = [
                        (
                            pair.premise,
                            pair.hypothesis,
                        )
                        for pair in batch
                    ]

                    raw_probabilities = model.predict(
                        inputs,

                        batch_size=self.batch_size,

                        show_progress_bar=False,

                        activation_fn=Identity(),

                        apply_softmax=True,

                        convert_to_numpy=True,

                        convert_to_tensor=False,
                    )

                    probabilities = (
                        self.validate_probabilities(
                            raw_probabilities,
                            expected_count=len(batch),
                        )
                    )

                    for pair, values in zip(
                        batch,
                        probabilities,
                        strict=True,
                    ):

                        predictions.append(
                            self.build_prediction(
                                pair,
                                values,
                                labels,
                            )
                        )

            except NLIError:

                raise

            except Exception as exception:

                raise NLIInferenceError(
                    "Local NLI classification failed."
                ) from exception

        accepted = sum(
            prediction.accepted
            for prediction in predictions
        )

        return NLIResponse(
            model_name=self.model_name,

            device=self.device,

            predictions=predictions,

            total_pairs=len(predictions),

            accepted_predictions=accepted,

            uncertain_predictions=(
                len(predictions) - accepted
            ),

            duration_seconds=round(
                time.perf_counter() - started_at,
                4,
            ),

            independently_verified=False,
        )

    # =====================================
    # SINGLE PAIR CLASSIFICATION
    # =====================================

    def classify(
        self,
        premise: str,
        hypothesis: str,
    ) -> NLIPrediction:

        try:

            pair = NLIPair(
                premise=premise,
                hypothesis=hypothesis,
            )

        except ValueError as exception:

            raise NLIValidationError(
                "Invalid premise or hypothesis."
            ) from exception

        response = self.predict(
            [pair]
        )

        return response.predictions[0]

    # =====================================
    # MODEL RESOURCE RELEASE
    # =====================================

    def unload_model(self):

        with self._lock:

            self._model = None

            self._labels = None
