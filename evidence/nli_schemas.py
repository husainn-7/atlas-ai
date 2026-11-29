
"""Validated natural language inference schemas."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from evidence.nli_config import (
    NLI_MAX_PREMISE_CHARACTERS,
    NLI_MAX_HYPOTHESIS_CHARACTERS,
    NLI_MAX_PAIRS,
)


class NLISchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
        strict=True,
    )


NLILabel = Literal[
    "entailment",
    "contradiction",
    "neutral",
]


NLIClassification = Literal[
    "entailment",
    "contradiction",
    "neutral",
    "uncertain",
]


# =========================================
# INFERENCE INPUT
# =========================================

class NLIPair(NLISchema):

    premise: str = Field(
        min_length=1,
        max_length=NLI_MAX_PREMISE_CHARACTERS,
    )

    hypothesis: str = Field(
        min_length=1,
        max_length=NLI_MAX_HYPOTHESIS_CHARACTERS,
    )


# =========================================
# CLASSIFICATION PROBABILITIES
# =========================================

class NLIProbabilities(NLISchema):

    entailment: float = Field(
        ge=0.0,
        le=1.0,
    )

    contradiction: float = Field(
        ge=0.0,
        le=1.0,
    )

    neutral: float = Field(
        ge=0.0,
        le=1.0,
    )

    @model_validator(mode="after")
    def validate_probability_sum(self):

        total = (
            self.entailment
            + self.contradiction
            + self.neutral
        )

        if abs(total - 1.0) > 0.0001:

            raise ValueError(
                "NLI probabilities must sum to one."
            )

        return self


# =========================================
# INDIVIDUAL PREDICTION
# =========================================

class NLIPrediction(NLISchema):

    pair: NLIPair

    probabilities: NLIProbabilities

    predicted_label: NLILabel

    classification: NLIClassification

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    margin: float = Field(
        ge=0.0,
        le=1.0,
    )

    accepted: bool

    independently_verified: Literal[False] = False

    @model_validator(mode="after")
    def validate_prediction(self):

        scores = self.probabilities.model_dump()

        ranked = sorted(
            scores.values(),
            reverse=True,
        )

        expected_confidence = ranked[0]

        expected_margin = (
            ranked[0] - ranked[1]
        )

        selected_score = scores[
            self.predicted_label
        ]

        if abs(
            selected_score - expected_confidence
        ) > 0.0001:

            raise ValueError(
                "Predicted label does not match "
                "the highest probability."
            )

        if abs(
            self.confidence - expected_confidence
        ) > 0.0001:

            raise ValueError(
                "Prediction confidence mismatch."
            )

        if abs(
            self.margin - expected_margin
        ) > 0.0001:

            raise ValueError(
                "Prediction margin mismatch."
            )

        if self.accepted:

            if (
                self.classification
                != self.predicted_label
            ):

                raise ValueError(
                    "Accepted classification must match "
                    "the predicted label."
                )

        elif self.classification != "uncertain":

            raise ValueError(
                "Rejected predictions must be uncertain."
            )

        return self


# =========================================
# BATCH INFERENCE RESPONSE
# =========================================

class NLIResponse(NLISchema):

    model_name: str = Field(
        min_length=1,
        max_length=250,
    )

    device: Literal["cpu"] = "cpu"

    predictions: list[NLIPrediction] = Field(
        min_length=1,
        max_length=NLI_MAX_PAIRS,
    )

    total_pairs: int = Field(
        ge=1,
        le=NLI_MAX_PAIRS,
    )

    accepted_predictions: int = Field(
        ge=0,
        le=NLI_MAX_PAIRS,
    )

    uncertain_predictions: int = Field(
        ge=0,
        le=NLI_MAX_PAIRS,
    )

    duration_seconds: float = Field(
        ge=0,
    )

    independently_verified: Literal[False] = False

    @model_validator(mode="after")
    def validate_response(self):

        if self.total_pairs != len(
            self.predictions
        ):

            raise ValueError(
                "NLI prediction count mismatch."
            )

        accepted = sum(
            prediction.accepted
            for prediction in self.predictions
        )

        uncertain = (
            len(self.predictions) - accepted
        )

        if self.accepted_predictions != accepted:

            raise ValueError(
                "Accepted prediction count mismatch."
            )

        if self.uncertain_predictions != uncertain:

            raise ValueError(
                "Uncertain prediction count mismatch."
            )

        return self
