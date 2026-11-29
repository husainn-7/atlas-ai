
"""Threshold optimisation regression tests for ATLAS AI."""

import pytest

from benchmarks.schemas import BenchmarkCaseResult

from benchmarks.threshold_analysis import (
    ThresholdAnalysisError,
    validate_threshold,
    apply_thresholds,
    evaluate_thresholds,
    search_thresholds,
    rank_candidates,
    load_calibration_report,
)


def make_result(
    identifier,
    expected="entailment",
    predicted="entailment",
    confidence=0.95,
    margin=0.90,
    split="calibration",
):

    accepted = (
        confidence >= 0.80
        and margin >= 0.15
        and margin > 0.0
    )

    correct = expected == predicted

    return BenchmarkCaseResult(
        case_id=identifier,
        category="logical_reasoning",
        difficulty="hard",
        split=split,
        expected_label=expected,
        predicted_label=predicted,
        classification=(
            predicted if accepted else "uncertain"
        ),
        confidence=confidence,
        margin=margin,
        accepted=accepted,
        raw_correct=correct,
        accepted_correct=accepted and correct,
        duration_seconds=0.04,
    )


@pytest.fixture
def results():

    return [
        make_result("one"),

        make_result(
            "two",
            expected="neutral",
            predicted="contradiction",
            confidence=0.97,
            margin=0.95,
        ),

        make_result(
            "three",
            expected="neutral",
            predicted="neutral",
            confidence=0.77,
            margin=0.60,
        ),

        make_result(
            "four",
            expected="contradiction",
            predicted="contradiction",
            confidence=0.70,
            margin=0.45,
        ),

        make_result(
            "five",
            expected="neutral",
            predicted="entailment",
            confidence=0.65,
            margin=0.30,
        ),
    ]


# =========================================
# THRESHOLD VALIDATION
# =========================================

class TestThresholdValidation:

    @pytest.mark.parametrize(
        "value",
        [0, 0.15, 0.75, 0.80, 1],
    )
    def test_valid_threshold(self, value):

        assert validate_threshold(value) == float(value)

    @pytest.mark.parametrize(
        "value",
        [
            -0.01,
            1.01,
            None,
            True,
            False,
            "0.8",
            float("nan"),
            float("inf"),
            float("-inf"),
        ],
    )
    def test_invalid_threshold(self, value):

        with pytest.raises(ThresholdAnalysisError):

            validate_threshold(value)


# =========================================
# THRESHOLD APPLICATION
# =========================================

class TestThresholdApplication:

    def test_original_thresholds(self, results):

        updated = apply_thresholds(
            results,
            0.80,
            0.15,
        )

        assert updated == results

    def test_lower_confidence(self, results):

        updated = apply_thresholds(
            results,
            0.75,
            0.15,
        )

        assert updated[2].accepted is True

        assert (
            updated[2].classification
            == "neutral"
        )

    def test_higher_confidence(self, results):

        updated = apply_thresholds(
            results,
            0.98,
            0.15,
        )

        assert not any(
            result.accepted
            for result in updated
        )

    def test_margin_threshold(self):

        result = make_result(
            "margin",
            confidence=0.50,
            margin=0.10,
        )

        updated = apply_thresholds(
            [result],
            0.40,
            0.15,
        )

        assert updated[0].accepted is False

    def test_equal_threshold_accepted(self):

        result = make_result(
            "boundary",
            confidence=0.75,
            margin=0.50,
        )

        updated = apply_thresholds(
            [result],
            0.75,
            0.50,
        )

        assert updated[0].accepted is True

    def test_zero_margin_rejected(self):

        result = make_result(
            "tie",
            confidence=0.50,
            margin=0.0,
        )

        updated = apply_thresholds(
            [result],
            0.0,
            0.0,
        )

        assert updated[0].accepted is False

    def test_raw_predictions_preserved(self, results):

        updated = apply_thresholds(
            results,
            0.95,
            0.50,
        )

        assert [
            item.predicted_label
            for item in updated
        ] == [
            item.predicted_label
            for item in results
        ]

    def test_raw_correctness_preserved(self, results):

        updated = apply_thresholds(
            results,
            0.75,
            0.15,
        )

        assert [
            item.raw_correct
            for item in updated
        ] == [
            item.raw_correct
            for item in results
        ]

    def test_original_results_unchanged(self, results):

        original = [
            item.model_dump()
            for item in results
        ]

        apply_thresholds(
            results,
            0.50,
            0.05,
        )

        assert [
            item.model_dump()
            for item in results
        ] == original

    def test_evaluation_split_rejected(self):

        result = make_result(
            "evaluation-case",
            split="evaluation",
        )

        with pytest.raises(ThresholdAnalysisError):

            apply_thresholds(
                [result],
                0.75,
                0.15,
            )

    def test_mixed_splits_rejected(self, results):

        evaluation = make_result(
            "evaluation-case",
            split="evaluation",
        )

        with pytest.raises(ThresholdAnalysisError):

            apply_thresholds(
                results + [evaluation],
                0.75,
                0.15,
            )


# =========================================
# METRIC EVALUATION
# =========================================

class TestThresholdEvaluation:

    def test_original_configuration(self, results):

        metrics = evaluate_thresholds(
            results,
            0.80,
            0.15,
        )

        assert metrics["raw_accuracy"] == 0.60

        assert metrics["coverage"] == 0.40

        assert metrics["selective_accuracy"] == 0.50

        assert metrics["accepted_errors"] == 1

    def test_improved_coverage(self, results):

        metrics = evaluate_thresholds(
            results,
            0.75,
            0.15,
        )

        assert metrics["coverage"] == 0.60

        assert metrics["selective_accuracy"] == (
            pytest.approx(2 / 3)
        )

        assert metrics["accepted_errors"] == 1

    def test_false_contradictions(self, results):

        metrics = evaluate_thresholds(
            results,
            0.75,
            0.15,
        )

        assert metrics["false_contradictions"] == 1

    def test_false_entailments(self, results):

        metrics = evaluate_thresholds(
            results,
            0.60,
            0.15,
        )

        assert metrics["false_entailments"] == 1

    def test_correct_but_rejected(self, results):

        metrics = evaluate_thresholds(
            results,
            0.75,
            0.15,
        )

        assert metrics["correct_but_rejected"] == 1

    def test_all_predictions_rejected(self, results):

        metrics = evaluate_thresholds(
            results,
            1.0,
            1.0,
        )

        assert metrics["coverage"] == 0.0

        assert metrics["selective_accuracy"] is None

        assert metrics["accepted_errors"] == 0

    def test_raw_accuracy_invariant(self, results):

        first = evaluate_thresholds(
            results,
            0.50,
            0.05,
        )

        second = evaluate_thresholds(
            results,
            0.95,
            0.50,
        )

        assert (
            first["raw_accuracy"]
            == second["raw_accuracy"]
        )


# =========================================
# GRID SEARCH
# =========================================

class TestGridSearch:

    def test_candidate_count(self, results):

        assert len(search_thresholds(results)) == 80

    def test_unique_combinations(self, results):

        candidates = search_thresholds(results)

        combinations = {
            (
                candidate["minimum_confidence"],
                candidate["minimum_margin"],
            )
            for candidate in candidates
        }

        assert len(combinations) == 80

    def test_original_configuration_included(self, results):

        candidates = search_thresholds(results)

        assert any(
            candidate["minimum_confidence"] == 0.80
            and candidate["minimum_margin"] == 0.15
            for candidate in candidates
        )

    def test_accuracy_preserved(self, results):

        candidates = search_thresholds(results)

        assert all(
            candidate["raw_accuracy"] == 0.60
            for candidate in candidates
        )


# =========================================
# CANDIDATE RANKING
# =========================================

class TestCandidateRanking:

    def test_minimum_coverage(self, results):

        ranked = rank_candidates(
            search_thresholds(results),
            minimum_coverage=0.60,
            minimum_accuracy=0.0,
        )

        assert ranked

        assert all(
            candidate["coverage"] >= 0.60
            for candidate in ranked
        )

    def test_minimum_accuracy(self, results):

        ranked = rank_candidates(
            search_thresholds(results),
            minimum_coverage=0.0,
            minimum_accuracy=0.60,
        )

        assert ranked

        assert all(
            candidate["selective_accuracy"] >= 0.60
            for candidate in ranked
        )

    def test_no_eligible_configuration(self, results):

        ranked = rank_candidates(
            search_thresholds(results),
            minimum_coverage=1.0,
            minimum_accuracy=1.0,
        )

        assert ranked == []

    def test_undefined_accuracy_excluded(self, results):

        candidate = evaluate_thresholds(
            results,
            1.0,
            1.0,
        )

        ranked = rank_candidates(
            [candidate],
            minimum_coverage=0.0,
            minimum_accuracy=0.0,
        )

        assert ranked == []

    def test_fewer_false_judgments_prioritised(self):

        common = {
            "selective_accuracy": 0.95,
            "coverage": 0.80,
            "accepted_errors": 1,
            "minimum_confidence": 0.80,
            "minimum_margin": 0.15,
        }

        first = {
            **common,
            "false_contradictions": 1,
            "false_entailments": 0,
        }

        second = {
            **common,
            "false_contradictions": 0,
            "false_entailments": 0,
        }

        ranked = rank_candidates(
            [first, second]
        )

        assert ranked[0] == second

    def test_deterministic_ranking(self, results):

        candidates = search_thresholds(results)

        first = rank_candidates(
            candidates,
            minimum_coverage=0.0,
            minimum_accuracy=0.0,
        )

        second = rank_candidates(
            list(reversed(candidates)),
            minimum_coverage=0.0,
            minimum_accuracy=0.0,
        )

        assert first == second


# =========================================
# REPORT ISOLATION
# =========================================

class TestReportIsolation:

    def test_evaluation_report_rejected(self, tmp_path):

        path = tmp_path / "evaluation.json"

        path.write_text(
            '{"split":"evaluation"}',
            encoding="utf-8",
        )

        with pytest.raises(ThresholdAnalysisError):

            load_calibration_report(path)

    def test_invalid_report_type(self, tmp_path):

        path = tmp_path / "invalid.json"

        path.write_text(
            "[]",
            encoding="utf-8",
        )

        with pytest.raises(ThresholdAnalysisError):

            load_calibration_report(path)

    def test_invalid_dataset_fingerprint(self, tmp_path):

        path = tmp_path / "calibration.json"

        path.write_text(
            '{"split":"calibration",'
            '"dataset_sha256":"incorrect"}',
            encoding="utf-8",
        )

        with pytest.raises(ThresholdAnalysisError):

            load_calibration_report(path)
