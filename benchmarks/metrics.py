
"""Scientific NLI evaluation metrics for ATLAS AI."""

import math

from collections import Counter

from benchmarks.schemas import (
    BenchmarkCaseResult,
    BenchmarkSummary,
    ClassificationMetrics,
    LatencyMetrics,
)


LABELS = (
    "entailment",
    "contradiction",
    "neutral",
)

SELECTIVE_LABELS = (
    *LABELS,
    "uncertain",
)


class BenchmarkMetricsError(ValueError):
    """Raised when benchmark metrics cannot be calculated."""


# =========================================
# INPUT VALIDATION
# =========================================

def validate_results(results):

    if not isinstance(results, list) or not results:

        raise BenchmarkMetricsError(
            "At least one benchmark result is required."
        )

    if any(
        not isinstance(result, BenchmarkCaseResult)
        for result in results
    ):

        raise BenchmarkMetricsError(
            "Expected BenchmarkCaseResult objects."
        )

    identifiers = [
        result.case_id
        for result in results
    ]

    if len(identifiers) != len(set(identifiers)):

        raise BenchmarkMetricsError(
            "Duplicate benchmark result identifiers."
        )

    splits = {
        result.split
        for result in results
    }

    if len(splits) != 1:

        raise BenchmarkMetricsError(
            "Calibration and evaluation results "
            "must be analysed separately."
        )

    return results


# =========================================
# SAFE DIVISION
# =========================================

def safe_divide(numerator, denominator):

    if denominator == 0:

        return 0.0

    return float(
        numerator / denominator
    )


# =========================================
# CONFUSION MATRIX
# =========================================

def confusion_matrix(
    results,
    selective=False,
):

    results = validate_results(results)

    if type(selective) is not bool:

        raise BenchmarkMetricsError(
            "Selective mode must be boolean."
        )

    columns = (
        SELECTIVE_LABELS
        if selective
        else LABELS
    )

    matrix = {
        expected: {
            predicted: 0
            for predicted in columns
        }

        for expected in LABELS
    }

    for result in results:

        predicted = (
            result.classification
            if selective
            else result.predicted_label
        )

        matrix[result.expected_label][predicted] += 1

    return matrix


# =========================================
# INDIVIDUAL CLASS METRICS
# =========================================

def calculate_class_metrics(results):

    results = validate_results(results)

    matrix = confusion_matrix(
        results,
        selective=False,
    )

    metrics = {}

    for label in LABELS:

        true_positives = matrix[label][label]

        false_positives = sum(
            matrix[expected][label]

            for expected in LABELS

            if expected != label
        )

        false_negatives = sum(
            matrix[label][predicted]

            for predicted in LABELS

            if predicted != label
        )

        support = sum(
            matrix[label].values()
        )

        precision = safe_divide(
            true_positives,
            true_positives + false_positives,
        )

        recall = safe_divide(
            true_positives,
            true_positives + false_negatives,
        )

        f1_score = safe_divide(
            2.0 * precision * recall,
            precision + recall,
        )

        metrics[label] = ClassificationMetrics(
            precision=precision,

            recall=recall,

            f1_score=f1_score,

            support=support,
        )

    return metrics


# =========================================
# PERCENTILE CALCULATION
# =========================================

def percentile(values, percentage):

    if not isinstance(values, list) or not values:

        raise BenchmarkMetricsError(
            "Percentile calculation requires values."
        )

    if (
        isinstance(percentage, bool)
        or not isinstance(percentage, (int, float))
        or not math.isfinite(percentage)
        or not 0 <= percentage <= 100
    ):

        raise BenchmarkMetricsError(
            "Invalid percentile."
        )

    for value in values:

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):

            raise BenchmarkMetricsError(
                "Invalid latency measurement."
            )

    ordered = sorted(
        float(value)
        for value in values
    )

    if len(ordered) == 1:

        return ordered[0]

    position = (
        (len(ordered) - 1)
        * percentage
        / 100.0
    )

    lower = math.floor(position)

    upper = math.ceil(position)

    if lower == upper:

        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower]
        + (
            ordered[upper]
            - ordered[lower]
        ) * fraction
    )


# =========================================
# LATENCY METRICS
# =========================================

def calculate_latency(results):

    results = validate_results(results)

    durations = [
        result.duration_seconds
        for result in results
    ]

    return LatencyMetrics(
        minimum_seconds=min(durations),

        maximum_seconds=max(durations),

        mean_seconds=(
            math.fsum(
                value / len(durations)
                for value in durations
            )
        ),

        p50_seconds=percentile(
            durations,
            50,
        ),

        p95_seconds=percentile(
            durations,
            95,
        ),
    )


# =========================================
# COMPLETE BENCHMARK SUMMARY
# =========================================

def calculate_summary(results):

    results = validate_results(results)

    total = len(results)

    raw_correct = sum(
        result.raw_correct
        for result in results
    )

    accepted = sum(
        result.accepted
        for result in results
    )

    accepted_correct = sum(
        result.accepted_correct
        for result in results
    )

    uncertain = total - accepted

    per_class = calculate_class_metrics(
        results
    )

    macro_precision = (
        sum(
            metrics.precision
            for metrics in per_class.values()
        ) / len(LABELS)
    )

    macro_recall = (
        sum(
            metrics.recall
            for metrics in per_class.values()
        ) / len(LABELS)
    )

    macro_f1 = (
        sum(
            metrics.f1_score
            for metrics in per_class.values()
        ) / len(LABELS)
    )

    selective_accuracy = (
        accepted_correct / accepted
        if accepted
        else None
    )

    return BenchmarkSummary(
        total_cases=total,

        raw_correct_predictions=raw_correct,

        accepted_predictions=accepted,

        accepted_correct_predictions=accepted_correct,

        uncertain_predictions=uncertain,

        raw_accuracy=(
            raw_correct / total
        ),

        selective_accuracy=selective_accuracy,

        coverage=(
            accepted / total
        ),

        abstention_rate=(
            uncertain / total
        ),

        macro_precision=macro_precision,

        macro_recall=macro_recall,

        macro_f1=macro_f1,

        per_class=per_class,

        latency=calculate_latency(results),
    )


# =========================================
# CATEGORY-LEVEL ANALYSIS
# =========================================

def calculate_category_metrics(results):

    results = validate_results(results)

    groups = {}

    for result in results:

        groups.setdefault(
            result.category,
            [],
        ).append(result)

    return {
        category: calculate_summary(group)

        for category, group in sorted(
            groups.items()
        )
    }


# =========================================
# DIFFICULTY-LEVEL ANALYSIS
# =========================================

def calculate_difficulty_metrics(results):

    results = validate_results(results)

    groups = {}

    for result in results:

        groups.setdefault(
            result.difficulty,
            [],
        ).append(result)

    return {
        difficulty: calculate_summary(group)

        for difficulty, group in sorted(
            groups.items()
        )
    }


# =========================================
# CLASSIFICATION ERROR ANALYSIS
# =========================================

def analyse_errors(results):

    results = validate_results(results)

    incorrect = [
        result

        for result in results

        if not result.raw_correct
    ]

    accepted_errors = [
        result

        for result in incorrect

        if result.accepted
    ]

    rejected_correct = [
        result

        for result in results

        if result.raw_correct
        and not result.accepted
    ]

    error_categories = Counter(
        result.category
        for result in incorrect
    )

    confusion_pairs = Counter(
        (
            result.expected_label,
            result.predicted_label,
        )

        for result in incorrect
    )

    return {
        "total_raw_errors": len(incorrect),

        "accepted_errors": len(accepted_errors),

        "correct_but_rejected": len(rejected_correct),

        "incorrect_case_ids": [
            result.case_id
            for result in incorrect
        ],

        "accepted_error_case_ids": [
            result.case_id
            for result in accepted_errors
        ],

        "rejected_correct_case_ids": [
            result.case_id
            for result in rejected_correct
        ],

        "errors_by_category": dict(
            sorted(
                error_categories.items()
            )
        ),

        "confusion_pairs": [
            {
                "expected": expected,

                "predicted": predicted,

                "count": count,
            }

            for (
                expected,
                predicted,
            ), count in sorted(
                confusion_pairs.items()
            )
        ],
    }
