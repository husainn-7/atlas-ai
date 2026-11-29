
"""Regression tests for ATLAS AI benchmark metrics."""

import pytest

from benchmarks.schemas import BenchmarkCaseResult

from benchmarks.metrics import (
    BenchmarkMetricsError,
    validate_results,
    safe_divide,
    confusion_matrix,
    calculate_class_metrics,
    percentile,
    calculate_latency,
    calculate_summary,
    calculate_category_metrics,
    calculate_difficulty_metrics,
    analyse_errors,
)


# =========================================
# TEST FIXTURES
# =========================================

def make_result(
    identifier,
    expected="entailment",
    predicted="entailment",
    accepted=True,
    duration=0.1,
    category="direct_entailment",
    difficulty="easy",
    split="evaluation",
):

    raw_correct = expected == predicted

    return BenchmarkCaseResult(
        case_id=identifier,
        category=category,
        difficulty=difficulty,
        split=split,
        expected_label=expected,
        predicted_label=predicted,
        classification=(
            predicted
            if accepted
            else "uncertain"
        ),
        confidence=0.95 if accepted else 0.60,
        margin=0.90 if accepted else 0.20,
        accepted=accepted,
        raw_correct=raw_correct,
        accepted_correct=accepted and raw_correct,
        duration_seconds=duration,
    )


@pytest.fixture
def results():

    return [
        make_result(
            "case-1",
            expected="entailment",
            predicted="entailment",
            duration=0.1,
        ),
        make_result(
            "case-2",
            expected="entailment",
            predicted="contradiction",
            duration=0.2,
        ),
        make_result(
            "case-3",
            expected="contradiction",
            predicted="contradiction",
            duration=0.3,
            category="explicit_contradiction",
        ),
        make_result(
            "case-4",
            expected="contradiction",
            predicted="neutral",
            accepted=False,
            duration=0.4,
            category="logical_reasoning",
            difficulty="hard",
        ),
        make_result(
            "case-5",
            expected="neutral",
            predicted="neutral",
            duration=0.5,
            category="neutral_evidence",
        ),
        make_result(
            "case-6",
            expected="neutral",
            predicted="neutral",
            accepted=False,
            duration=0.6,
            category="ambiguous_evidence",
            difficulty="hard",
        ),
    ]


# =========================================
# INPUT VALIDATION
# =========================================

class TestValidation:

    def test_valid_results(self, results):

        assert validate_results(results) == results

    @pytest.mark.parametrize(
        "invalid",
        [None, [], "invalid", {}, [None], [{}]],
    )
    def test_invalid_results(self, invalid):

        with pytest.raises(BenchmarkMetricsError):

            validate_results(invalid)

    def test_duplicate_identifiers(self):

        result = make_result("duplicate")

        with pytest.raises(BenchmarkMetricsError):

            validate_results([result, result])

    def test_mixed_splits_rejected(self):

        results = [
            make_result("one", split="calibration"),
            make_result("two", split="evaluation"),
        ]

        with pytest.raises(BenchmarkMetricsError):

            calculate_summary(results)


# =========================================
# SAFE DIVISION
# =========================================

class TestSafeDivision:

    def test_normal_division(self):

        assert safe_divide(3, 4) == 0.75

    def test_zero_denominator(self):

        assert safe_divide(1, 0) == 0.0

    def test_zero_numerator(self):

        assert safe_divide(0, 5) == 0.0


# =========================================
# CONFUSION MATRICES
# =========================================

class TestConfusionMatrix:

    def test_raw_matrix(self, results):

        matrix = confusion_matrix(results)

        assert matrix == {
            "entailment": {
                "entailment": 1,
                "contradiction": 1,
                "neutral": 0,
            },
            "contradiction": {
                "entailment": 0,
                "contradiction": 1,
                "neutral": 1,
            },
            "neutral": {
                "entailment": 0,
                "contradiction": 0,
                "neutral": 2,
            },
        }

    def test_selective_matrix(self, results):

        matrix = confusion_matrix(
            results,
            selective=True,
        )

        assert matrix == {
            "entailment": {
                "entailment": 1,
                "contradiction": 1,
                "neutral": 0,
                "uncertain": 0,
            },
            "contradiction": {
                "entailment": 0,
                "contradiction": 1,
                "neutral": 0,
                "uncertain": 1,
            },
            "neutral": {
                "entailment": 0,
                "contradiction": 0,
                "neutral": 1,
                "uncertain": 1,
            },
        }

    @pytest.mark.parametrize(
        "selective",
        [True, False],
    )
    def test_matrix_total(self, results, selective):

        matrix = confusion_matrix(
            results,
            selective=selective,
        )

        total = sum(
            sum(row.values())
            for row in matrix.values()
        )

        assert total == len(results)

    def test_invalid_selective_argument(self, results):

        with pytest.raises(BenchmarkMetricsError):

            confusion_matrix(
                results,
                selective="true",
            )


# =========================================
# CLASSIFICATION METRICS
# =========================================

class TestClassMetrics:

    def test_entailment_metrics(self, results):

        metrics = calculate_class_metrics(
            results
        )["entailment"]

        assert metrics.precision == pytest.approx(1.0)

        assert metrics.recall == pytest.approx(0.5)

        assert metrics.f1_score == pytest.approx(2 / 3)

        assert metrics.support == 2

    def test_contradiction_metrics(self, results):

        metrics = calculate_class_metrics(
            results
        )["contradiction"]

        assert metrics.precision == pytest.approx(0.5)

        assert metrics.recall == pytest.approx(0.5)

        assert metrics.f1_score == pytest.approx(0.5)

        assert metrics.support == 2

    def test_neutral_metrics(self, results):

        metrics = calculate_class_metrics(
            results
        )["neutral"]

        assert metrics.precision == pytest.approx(2 / 3)

        assert metrics.recall == pytest.approx(1.0)

        assert metrics.f1_score == pytest.approx(0.8)

        assert metrics.support == 2

    def test_absent_class(self):

        metrics = calculate_class_metrics([
            make_result("one")
        ])

        neutral = metrics["neutral"]

        assert neutral.support == 0

        assert neutral.precision == 0.0

        assert neutral.recall == 0.0

        assert neutral.f1_score == 0.0


# =========================================
# PERCENTILE CALCULATIONS
# =========================================

class TestPercentiles:

    @pytest.mark.parametrize(
        "percentage,expected",
        [
            (0, 1.0),
            (25, 2.0),
            (50, 3.0),
            (75, 4.0),
            (95, 4.8),
            (100, 5.0),
        ],
    )
    def test_known_percentiles(
        self,
        percentage,
        expected,
    ):

        assert percentile(
            [1, 2, 3, 4, 5],
            percentage,
        ) == pytest.approx(expected)

    def test_unsorted_values(self):

        assert percentile(
            [5, 2, 4, 1, 3],
            50,
        ) == 3.0

    def test_single_value(self):

        assert percentile([0.25], 95) == 0.25

    def test_interpolation(self):

        assert percentile(
            [1.0, 3.0],
            25,
        ) == pytest.approx(1.5)

    @pytest.mark.parametrize(
        "percentage",
        [
            -1,
            101,
            None,
            True,
            float("nan"),
            float("inf"),
        ],
    )
    def test_invalid_percentiles(self, percentage):

        with pytest.raises(BenchmarkMetricsError):

            percentile([1, 2], percentage)

    @pytest.mark.parametrize(
        "values",
        [
            [],
            None,
            [-1],
            [True],
            ["invalid"],
            [float("nan")],
            [float("inf")],
        ],
    )
    def test_invalid_values(self, values):

        with pytest.raises(BenchmarkMetricsError):

            percentile(values, 50)


# =========================================
# LATENCY METRICS
# =========================================

class TestLatency:

    def test_latency_summary(self, results):

        latency = calculate_latency(results)

        assert latency.minimum_seconds == pytest.approx(0.1)

        assert latency.maximum_seconds == pytest.approx(0.6)

        assert latency.mean_seconds == pytest.approx(0.35)

        assert latency.p50_seconds == pytest.approx(0.35)

        assert latency.p95_seconds == pytest.approx(0.575)

    def test_single_measurement(self):

        latency = calculate_latency([
            make_result("one", duration=0.2)
        ])

        assert latency.minimum_seconds == 0.2

        assert latency.maximum_seconds == 0.2

        assert latency.mean_seconds == 0.2

        assert latency.p50_seconds == 0.2

        assert latency.p95_seconds == 0.2

    def test_zero_latency(self):

        latency = calculate_latency([
            make_result("one", duration=0.0)
        ])

        assert latency.mean_seconds == 0.0


# =========================================
# SUMMARY METRICS
# =========================================

class TestSummary:

    def test_prediction_counts(self, results):

        summary = calculate_summary(results)

        assert summary.total_cases == 6

        assert summary.raw_correct_predictions == 4

        assert summary.accepted_predictions == 4

        assert summary.accepted_correct_predictions == 3

        assert summary.uncertain_predictions == 2

    def test_raw_accuracy(self, results):

        summary = calculate_summary(results)

        assert summary.raw_accuracy == pytest.approx(4 / 6)

    def test_selective_accuracy(self, results):

        summary = calculate_summary(results)

        assert summary.selective_accuracy == pytest.approx(0.75)

    def test_coverage(self, results):

        summary = calculate_summary(results)

        assert summary.coverage == pytest.approx(4 / 6)

    def test_abstention_rate(self, results):

        summary = calculate_summary(results)

        assert summary.abstention_rate == pytest.approx(2 / 6)

    def test_macro_precision(self, results):

        summary = calculate_summary(results)

        expected = (
            1.0 + 0.5 + 2 / 3
        ) / 3

        assert summary.macro_precision == pytest.approx(expected)

    def test_macro_recall(self, results):

        summary = calculate_summary(results)

        expected = (
            0.5 + 0.5 + 1.0
        ) / 3

        assert summary.macro_recall == pytest.approx(expected)

    def test_macro_f1(self, results):

        summary = calculate_summary(results)

        expected = (
            2 / 3 + 0.5 + 0.8
        ) / 3

        assert summary.macro_f1 == pytest.approx(expected)

    def test_perfect_classification(self):

        results = [
            make_result(
                label,
                expected=label,
                predicted=label,
            )

            for label in [
                "entailment",
                "contradiction",
                "neutral",
            ]
        ]

        summary = calculate_summary(results)

        assert summary.raw_accuracy == 1.0

        assert summary.selective_accuracy == 1.0

        assert summary.coverage == 1.0

        assert summary.macro_f1 == 1.0

        assert summary.abstention_rate == 0.0

    def test_all_predictions_rejected(self):

        results = [
            make_result(
                "one",
                accepted=False,
            ),
            make_result(
                "two",
                expected="neutral",
                predicted="contradiction",
                accepted=False,
            ),
        ]

        summary = calculate_summary(results)

        assert summary.coverage == 0.0

        assert summary.abstention_rate == 1.0

        assert summary.selective_accuracy is None

        assert summary.raw_accuracy == 0.5

    def test_all_predictions_incorrect(self):

        results = [
            make_result(
                "one",
                expected="entailment",
                predicted="neutral",
            ),
            make_result(
                "two",
                expected="neutral",
                predicted="contradiction",
            ),
        ]

        summary = calculate_summary(results)

        assert summary.raw_accuracy == 0.0

        assert summary.selective_accuracy == 0.0

        assert summary.macro_f1 == 0.0

    def test_coverage_and_abstention_sum(self, results):

        summary = calculate_summary(results)

        assert (
            summary.coverage
            + summary.abstention_rate
        ) == pytest.approx(1.0)


# =========================================
# GROUPED METRICS
# =========================================

class TestGroupedMetrics:

    def test_category_grouping(self, results):

        groups = calculate_category_metrics(results)

        assert len(groups) == 5

        assert (
            groups["direct_entailment"].total_cases
            == 2
        )

        assert (
            groups["direct_entailment"].raw_accuracy
            == 0.5
        )

    def test_category_total(self, results):

        groups = calculate_category_metrics(results)

        assert sum(
            group.total_cases
            for group in groups.values()
        ) == len(results)

    def test_difficulty_grouping(self, results):

        groups = calculate_difficulty_metrics(results)

        assert set(groups) == {"easy", "hard"}

        assert groups["easy"].total_cases == 4

        assert groups["hard"].total_cases == 2

        assert groups["hard"].coverage == 0.0

    def test_difficulty_accuracy(self, results):

        groups = calculate_difficulty_metrics(results)

        assert groups["easy"].raw_accuracy == 0.75

        assert groups["hard"].raw_accuracy == 0.5


# =========================================
# ERROR ANALYSIS
# =========================================

class TestErrorAnalysis:

    def test_error_counts(self, results):

        errors = analyse_errors(results)

        assert errors["total_raw_errors"] == 2

        assert errors["accepted_errors"] == 1

        assert errors["correct_but_rejected"] == 1

    def test_incorrect_case_identifiers(self, results):

        errors = analyse_errors(results)

        assert errors["incorrect_case_ids"] == [
            "case-2",
            "case-4",
        ]

    def test_accepted_error_identifiers(self, results):

        errors = analyse_errors(results)

        assert errors["accepted_error_case_ids"] == [
            "case-2"
        ]

    def test_rejected_correct_identifiers(self, results):

        errors = analyse_errors(results)

        assert errors["rejected_correct_case_ids"] == [
            "case-6"
        ]

    def test_errors_by_category(self, results):

        errors = analyse_errors(results)

        assert errors["errors_by_category"] == {
            "direct_entailment": 1,
            "logical_reasoning": 1,
        }

    def test_confusion_pairs(self, results):

        errors = analyse_errors(results)

        pairs = {
            (
                pair["expected"],
                pair["predicted"],
            ): pair["count"]

            for pair in errors["confusion_pairs"]
        }

        assert pairs == {
            ("entailment", "contradiction"): 1,
            ("contradiction", "neutral"): 1,
        }

    def test_no_errors(self):

        errors = analyse_errors([
            make_result("one")
        ])

        assert errors["total_raw_errors"] == 0

        assert errors["accepted_errors"] == 0

        assert errors["incorrect_case_ids"] == []

        assert errors["confusion_pairs"] == []
