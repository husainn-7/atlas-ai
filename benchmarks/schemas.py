
"""Validated benchmark schemas for ATLAS AI."""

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
)


# =========================================
# BENCHMARK TYPES
# =========================================

BenchmarkLabel = Literal[
    "entailment",
    "contradiction",
    "neutral",
]

BenchmarkPrediction = Literal[
    "entailment",
    "contradiction",
    "neutral",
    "uncertain",
]

BenchmarkCategory = Literal[
    "direct_entailment",
    "explicit_contradiction",
    "neutral_evidence",
    "numerical_reasoning",
    "logical_reasoning",
    "scientific_terminology",
    "partial_support",
    "ambiguous_evidence",
    "adversarial_evidence",
]

BenchmarkDifficulty = Literal[
    "easy",
    "medium",
    "hard",
]

BenchmarkSplit = Literal[
    "calibration",
    "evaluation",
]


# =========================================
# BASE SCHEMA
# =========================================

class BenchmarkSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )


# =========================================
# BENCHMARK TEST CASE
# =========================================

class BenchmarkCase(BenchmarkSchema):

    case_id: str = Field(
        min_length=1,
        max_length=50,
        pattern=r"^[a-zA-Z0-9_-]+$",
    )

    category: BenchmarkCategory

    difficulty: BenchmarkDifficulty

    split: BenchmarkSplit

    premise: str = Field(
        min_length=1,
        max_length=NLI_MAX_PREMISE_CHARACTERS,
    )

    hypothesis: str = Field(
        min_length=1,
        max_length=NLI_MAX_HYPOTHESIS_CHARACTERS,
    )

    expected_label: BenchmarkLabel

    rationale: str = Field(
        min_length=10,
        max_length=1000,
    )


# =========================================
# BENCHMARK DATASET
# =========================================

class BenchmarkDataset(BenchmarkSchema):

    name: str = Field(
        min_length=1,
        max_length=200,
    )

    version: str = Field(
        pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$",
    )

    description: str = Field(
        min_length=10,
        max_length=2000,
    )

    source: Literal[
        "synthetic",
        "external",
        "mixed",
    ]

    cases: list[BenchmarkCase] = Field(
        min_length=2,
        max_length=10000,
    )

    independently_reviewed: bool = False

    @model_validator(mode="after")
    def validate_dataset(self):

        identifiers = [
            case.case_id
            for case in self.cases
        ]

        if len(identifiers) != len(set(identifiers)):

            raise ValueError(
                "Duplicate benchmark case identifiers."
            )

        pairs = [
            (
                case.premise.casefold(),
                case.hypothesis.casefold(),
            )
            for case in self.cases
        ]

        if len(pairs) != len(set(pairs)):

            raise ValueError(
                "Duplicate benchmark text pairs."
            )

        splits = {
            case.split
            for case in self.cases
        }

        if splits != {
            "calibration",
            "evaluation",
        }:

            raise ValueError(
                "Both calibration and evaluation "
                "splits are required."
            )

        return self


# =========================================
# INDIVIDUAL BENCHMARK RESULT
# =========================================

class BenchmarkCaseResult(BenchmarkSchema):

    case_id: str

    category: BenchmarkCategory

    difficulty: BenchmarkDifficulty

    split: BenchmarkSplit

    expected_label: BenchmarkLabel

    predicted_label: BenchmarkLabel

    classification: BenchmarkPrediction

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    margin: float = Field(
        ge=0.0,
        le=1.0,
    )

    accepted: bool

    raw_correct: bool

    accepted_correct: bool

    duration_seconds: float = Field(
        ge=0.0,
    )

    @model_validator(mode="after")
    def validate_result(self):

        if self.raw_correct != (
            self.predicted_label == self.expected_label
        ):

            raise ValueError(
                "Inconsistent raw correctness."
            )

        if self.accepted:

            if self.classification != self.predicted_label:

                raise ValueError(
                    "Accepted classification must match "
                    "the predicted label."
                )

        else:

            if self.classification != "uncertain":

                raise ValueError(
                    "Rejected predictions must abstain."
                )

        expected_correctness = (
            self.accepted and self.raw_correct
        )

        if self.accepted_correct != expected_correctness:

            raise ValueError(
                "Inconsistent accepted correctness."
            )

        return self


# =========================================
# CLASSIFICATION METRICS
# =========================================

class ClassificationMetrics(BenchmarkSchema):

    precision: float = Field(
        ge=0.0,
        le=1.0,
    )

    recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    f1_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    support: int = Field(
        ge=0,
    )


# =========================================
# LATENCY METRICS
# =========================================

class LatencyMetrics(BenchmarkSchema):

    minimum_seconds: float = Field(ge=0.0)

    maximum_seconds: float = Field(ge=0.0)

    mean_seconds: float = Field(ge=0.0)

    p50_seconds: float = Field(ge=0.0)

    p95_seconds: float = Field(ge=0.0)

    @model_validator(mode="after")
    def validate_latency(self):

        if not (
            self.minimum_seconds
            <= self.p50_seconds
            <= self.p95_seconds
            <= self.maximum_seconds
        ):

            raise ValueError(
                "Inconsistent latency percentiles."
            )

        if not (
            self.minimum_seconds
            <= self.mean_seconds
            <= self.maximum_seconds
        ):

            raise ValueError(
                "Mean latency is outside the valid range."
            )

        return self


# =========================================
# BENCHMARK SUMMARY
# =========================================

class BenchmarkSummary(BenchmarkSchema):

    total_cases: int = Field(ge=1)

    raw_correct_predictions: int = Field(ge=0)

    accepted_predictions: int = Field(ge=0)

    accepted_correct_predictions: int = Field(ge=0)

    uncertain_predictions: int = Field(ge=0)

    raw_accuracy: float = Field(
        ge=0.0,
        le=1.0,
    )

    selective_accuracy: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    coverage: float = Field(
        ge=0.0,
        le=1.0,
    )

    abstention_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    macro_precision: float = Field(
        ge=0.0,
        le=1.0,
    )

    macro_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    macro_f1: float = Field(
        ge=0.0,
        le=1.0,
    )

    per_class: dict[
        BenchmarkLabel,
        ClassificationMetrics,
    ]

    latency: LatencyMetrics

    @model_validator(mode="after")
    def validate_summary(self):

        if (
            self.accepted_predictions
            + self.uncertain_predictions
            != self.total_cases
        ):

            raise ValueError(
                "Inconsistent prediction counts."
            )

        if (
            self.raw_correct_predictions
            > self.total_cases
        ):

            raise ValueError(
                "Invalid raw correctness count."
            )

        if self.accepted_correct_predictions > min(
            self.raw_correct_predictions,
            self.accepted_predictions,
        ):

            raise ValueError(
                "Invalid accepted correctness count."
            )

        if (
            self.raw_correct_predictions
            - self.accepted_correct_predictions
            > self.uncertain_predictions
        ):

            raise ValueError(
                "Inconsistent abstained correctness count."
            )

        expected_metrics = [
            (
                self.raw_accuracy,
                self.raw_correct_predictions
                / self.total_cases,
            ),
            (
                self.coverage,
                self.accepted_predictions
                / self.total_cases,
            ),
            (
                self.abstention_rate,
                self.uncertain_predictions
                / self.total_cases,
            ),
        ]

        if self.accepted_predictions:

            if self.selective_accuracy is None:

                raise ValueError(
                    "Selective accuracy is required "
                    "when predictions are accepted."
                )

            expected_metrics.append(
                (
                    self.selective_accuracy,
                    self.accepted_correct_predictions
                    / self.accepted_predictions,
                )
            )

        elif self.selective_accuracy is not None:

            raise ValueError(
                "Selective accuracy is undefined "
                "when no predictions are accepted."
            )

        for actual, expected in expected_metrics:

            if abs(actual - expected) > 0.000001:

                raise ValueError(
                    "Inconsistent benchmark metric."
                )

        if set(self.per_class) != {
            "entailment",
            "contradiction",
            "neutral",
        }:

            raise ValueError(
                "All three NLI classes are required."
            )

        if sum(
            metric.support
            for metric in self.per_class.values()
        ) != self.total_cases:

            raise ValueError(
                "Inconsistent class support counts."
            )

        for field, macro in [
            ("precision", self.macro_precision),
            ("recall", self.macro_recall),
            ("f1_score", self.macro_f1),
        ]:

            expected = sum(
                getattr(metric, field)
                for metric in self.per_class.values()
            ) / 3

            if abs(macro - expected) > 0.000001:

                raise ValueError(
                    "Inconsistent macro metric."
                )

        return self
