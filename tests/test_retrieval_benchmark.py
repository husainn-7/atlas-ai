
"""Regression tests for controlled retrieval benchmark metrics."""

import pytest

from benchmarks.retrieval_benchmark import (
    calculate_metrics,
    validate_dataset,
    PASSAGES,
    QUERIES,
)


def test_dataset_validation():
    validate_dataset()


def test_dataset_size():
    assert len(PASSAGES) == 20
    assert len(QUERIES) == 15


def test_perfect_top_one():
    result = calculate_metrics(
        ["A", "B", "C"],
        ["A"],
        1,
    )

    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["reciprocal_rank"] == 1.0
    assert result["hit_rate"] == 1.0


def test_no_relevant_results():
    result = calculate_metrics(
        ["A", "B", "C"],
        ["D"],
        3,
    )

    assert all(value == 0.0 for value in result.values())


def test_relevant_result_at_second_rank():
    result = calculate_metrics(
        ["A", "B", "C"],
        ["B"],
        3,
    )

    assert result["precision"] == pytest.approx(1 / 3)
    assert result["recall"] == 1.0
    assert result["reciprocal_rank"] == 0.5
    assert result["hit_rate"] == 1.0


def test_multiple_relevant_results():
    result = calculate_metrics(
        ["A", "B", "C", "D", "E"],
        ["A", "C"],
        5,
    )

    assert result["precision"] == 0.4
    assert result["recall"] == 1.0
    assert result["reciprocal_rank"] == 1.0


def test_partial_recall():
    result = calculate_metrics(
        ["A", "B"],
        ["A", "C"],
        2,
    )

    assert result["precision"] == 0.5
    assert result["recall"] == 0.5


def test_cutoff_enforcement():
    result = calculate_metrics(
        ["A", "B", "C"],
        ["C"],
        2,
    )

    assert result["hit_rate"] == 0.0
    assert result["reciprocal_rank"] == 0.0


def test_third_rank():
    result = calculate_metrics(
        ["A", "B", "C"],
        ["C"],
        3,
    )

    assert result["reciprocal_rank"] == pytest.approx(1 / 3)


def test_short_result_list():
    result = calculate_metrics(
        ["A"],
        ["A"],
        5,
    )

    assert result["precision"] == 0.2
    assert result["recall"] == 1.0


def test_duplicate_results_rejected():
    with pytest.raises(ValueError):
        calculate_metrics(
            ["A", "A"],
            ["A"],
            2,
        )


def test_empty_relevance_rejected():
    with pytest.raises(ValueError):
        calculate_metrics(
            ["A"],
            [],
            1,
        )


@pytest.mark.parametrize("k", [0, -1, -5])
def test_invalid_cutoff(k):
    with pytest.raises(ValueError):
        calculate_metrics(
            ["A"],
            ["A"],
            k,
        )
