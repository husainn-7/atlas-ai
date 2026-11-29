
"""Regression tests for the SciFact benchmark runner."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks import scifact_benchmark as benchmark

from benchmarks.schemas import BenchmarkCaseResult

from benchmarks.metrics import calculate_summary


def make_case(
    identifier,
    claim_id=1,
    document_id=100,
    expected="entailment",
):

    return SimpleNamespace(
        case_id=identifier,
        claim_id=claim_id,
        document_id=document_id,
        rationale_index=0,
        sentence_indices=[0],
        premise=f"Evidence for {identifier}.",
        hypothesis=f"Claim for {identifier}.",
        expected_label=expected,
        original_label=(
            "SUPPORT"
            if expected == "entailment"
            else "CONTRADICT"
        ),
    )


def make_result(
    identifier,
    expected="entailment",
    predicted="entailment",
    accepted=True,
):

    correct = expected == predicted

    return BenchmarkCaseResult(
        case_id=identifier,
        category="scientific_terminology",
        difficulty="hard",
        split="evaluation",
        expected_label=expected,
        predicted_label=predicted,
        classification=(
            predicted if accepted else "uncertain"
        ),
        confidence=0.95 if accepted else 0.60,
        margin=0.90 if accepted else 0.20,
        accepted=accepted,
        raw_correct=correct,
        accepted_correct=accepted and correct,
        duration_seconds=0.04,
    )


@pytest.fixture
def cases():

    return [
        make_case("one", 1, 100),
        make_case("two", 1, 100),
        make_case("three", 1, 200),
        make_case(
            "four",
            2,
            300,
            expected="contradiction",
        ),
    ]


@pytest.fixture
def results():

    return [
        make_result("one"),

        make_result(
            "two",
            predicted="contradiction",
        ),

        make_result(
            "three",
            predicted="neutral",
            accepted=False,
        ),

        make_result(
            "four",
            expected="contradiction",
            predicted="contradiction",
        ),
    ]


@pytest.fixture
def dataset(cases, monkeypatch):

    monkeypatch.setattr(
        benchmark,
        "EXPECTED_CASE_COUNT",
        4,
    )

    monkeypatch.setattr(
        benchmark,
        "EXPECTED_LABELS",
        {
            "entailment": 3,
            "contradiction": 1,
        },
    )

    return SimpleNamespace(
        name="SciFact",
        source_split="development",
        evaluation_unit="gold_rationale",
        adapter_version="1.0.0",
        archive_sha256="a" * 64,
        corpus_sha256="b" * 64,
        claims_sha256="c" * 64,
        total_source_claims=3,
        claims_with_evidence=2,
        claims_without_evidence=1,
        annotated_document_pairs=3,
        excluded_rationales=0,
        cases=cases,
    )


# =========================================
# SUPPORTED CLASS METRICS
# =========================================

class TestSupportedMetrics:

    def test_supported_labels(self, results):

        summary = calculate_summary(results)

        metrics = (
            benchmark.calculate_supported_metrics(
                summary
            )
        )

        assert metrics["labels"] == [
            "entailment",
            "contradiction",
        ]

    def test_macro_precision(self, results):

        metrics = (
            benchmark.calculate_supported_metrics(
                calculate_summary(results)
            )
        )

        assert metrics["macro_precision"] == (
            pytest.approx(0.75)
        )

    def test_macro_recall(self, results):

        metrics = (
            benchmark.calculate_supported_metrics(
                calculate_summary(results)
            )
        )

        assert metrics["macro_recall"] == (
            pytest.approx(2 / 3)
        )

    def test_macro_f1(self, results):

        metrics = (
            benchmark.calculate_supported_metrics(
                calculate_summary(results)
            )
        )

        assert metrics["macro_f1"] == (
            pytest.approx(7 / 12)
        )

    def test_three_class_metric_distinguished(
        self,
        results,
    ):

        summary = calculate_summary(results)

        supported = (
            benchmark.calculate_supported_metrics(
                summary
            )
        )

        assert (
            supported["macro_f1"]
            > summary.macro_f1
        )


# =========================================
# GROUP-WEIGHTED METRICS
# =========================================

class TestGroupMetrics:

    def test_claim_count(self, results, cases):

        metrics = benchmark.calculate_group_metrics(
            results,
            cases,
            "claim",
        )

        assert metrics["total_groups"] == 2

    def test_claim_weighted_accuracy(
        self,
        results,
        cases,
    ):

        metrics = benchmark.calculate_group_metrics(
            results,
            cases,
            "claim",
        )

        assert (
            metrics["group_weighted_raw_accuracy"]
            == pytest.approx(2 / 3)
        )

    def test_claim_weighted_coverage(
        self,
        results,
        cases,
    ):

        metrics = benchmark.calculate_group_metrics(
            results,
            cases,
            "claim",
        )

        assert (
            metrics["group_weighted_coverage"]
            == pytest.approx(5 / 6)
        )

    def test_fully_correct_claims(
        self,
        results,
        cases,
    ):

        metrics = benchmark.calculate_group_metrics(
            results,
            cases,
            "claim",
        )

        assert metrics["fully_correct_groups"] == 1

        assert (
            metrics["fully_correct_group_rate"]
            == 0.5
        )

    def test_document_pair_count(
        self,
        results,
        cases,
    ):

        metrics = benchmark.calculate_group_metrics(
            results,
            cases,
            "document_pair",
        )

        assert metrics["total_groups"] == 3

    def test_document_pair_weighted_accuracy(
        self,
        results,
        cases,
    ):

        metrics = benchmark.calculate_group_metrics(
            results,
            cases,
            "document_pair",
        )

        assert (
            metrics["group_weighted_raw_accuracy"]
            == pytest.approx(0.5)
        )

    def test_document_pair_coverage(
        self,
        results,
        cases,
    ):

        metrics = benchmark.calculate_group_metrics(
            results,
            cases,
            "document_pair",
        )

        assert (
            metrics["group_weighted_coverage"]
            == pytest.approx(2 / 3)
        )

    def test_invalid_grouping(self, results, cases):

        with pytest.raises(
            benchmark.SciFactBenchmarkError
        ):

            benchmark.calculate_group_metrics(
                results,
                cases,
                "invalid",
            )

    def test_empty_results(self):

        with pytest.raises(
            benchmark.SciFactBenchmarkError
        ):

            benchmark.calculate_group_metrics(
                [],
                [],
                "claim",
            )

    def test_incomplete_results(
        self,
        results,
        cases,
    ):

        with pytest.raises(
            benchmark.SciFactBenchmarkError
        ):

            benchmark.calculate_group_metrics(
                results[:-1],
                cases,
                "claim",
            )

    def test_identifier_mismatch(
        self,
        results,
        cases,
    ):

        with pytest.raises(
            benchmark.SciFactBenchmarkError
        ):

            benchmark.calculate_group_metrics(
                list(reversed(results)),
                cases,
                "claim",
            )


# =========================================
# DATASET INTEGRITY
# =========================================

class TestDatasetValidation:

    def test_valid_dataset(self, dataset):

        benchmark.validate_dataset(dataset)

    def test_missing_case(self, dataset):

        dataset.cases.pop()

        with pytest.raises(
            benchmark.SciFactBenchmarkError
        ):

            benchmark.validate_dataset(dataset)

    def test_unexpected_exclusions(
        self,
        dataset,
    ):

        dataset.excluded_rationales = 1

        with pytest.raises(
            benchmark.SciFactBenchmarkError
        ):

            benchmark.validate_dataset(dataset)

    def test_invalid_label_distribution(
        self,
        dataset,
    ):

        dataset.cases[0].expected_label = "neutral"

        with pytest.raises(
            benchmark.SciFactBenchmarkError
        ):

            benchmark.validate_dataset(dataset)

    def test_duplicate_text_pairs(
        self,
        dataset,
    ):

        dataset.cases[1].premise = (
            dataset.cases[0].premise
        )

        dataset.cases[1].hypothesis = (
            dataset.cases[0].hypothesis
        )

        with pytest.raises(
            benchmark.SciFactBenchmarkError
        ):

            benchmark.validate_dataset(dataset)


# =========================================
# MOCKED INFERENCE
# =========================================

def make_engine():

    engine = Mock()

    engine.model_name = benchmark.NLI_MODEL_NAME

    engine.minimum_confidence = 0.80

    engine.minimum_margin = 0.15

    engine.labels = (
        "contradiction",
        "entailment",
        "neutral",
    )

    def classify(premise, hypothesis):

        return SimpleNamespace(
            pair=SimpleNamespace(
                premise=premise,
                hypothesis=hypothesis,
            ),
            predicted_label="entailment",
            classification="entailment",
            confidence=0.95,
            margin=0.90,
            accepted=True,
        )

    engine.classify.side_effect = classify

    return engine


class TestRunner:

    def test_all_cases_processed(self, dataset):

        engine = make_engine()

        execution = benchmark.run_benchmark(
            dataset,
            engine=engine,
            show_progress=False,
        )

        assert len(execution["results"]) == 4

    def test_model_loaded_once(self, dataset):

        engine = make_engine()

        benchmark.run_benchmark(
            dataset,
            engine=engine,
            show_progress=False,
        )

        engine.load_model.assert_called_once()

    def test_warmup_excluded(self, dataset):

        engine = make_engine()

        execution = benchmark.run_benchmark(
            dataset,
            engine=engine,
            show_progress=False,
        )

        assert engine.classify.call_count == 5

        assert len(execution["results"]) == 4

    def test_model_unloaded(self, dataset):

        engine = make_engine()

        benchmark.run_benchmark(
            dataset,
            engine=engine,
            show_progress=False,
        )

        engine.unload_model.assert_called_once()

    def test_unload_after_failure(self, dataset):

        engine = make_engine()

        engine.classify.side_effect = RuntimeError(
            "Mock inference failure"
        )

        with pytest.raises(RuntimeError):

            benchmark.run_benchmark(
                dataset,
                engine=engine,
                show_progress=False,
            )

        engine.unload_model.assert_called_once()

    def test_incorrect_model_rejected(self, dataset):

        engine = make_engine()

        engine.model_name = "incorrect-model"

        with pytest.raises(
            benchmark.SciFactBenchmarkError
        ):

            benchmark.run_benchmark(
                dataset,
                engine=engine,
                show_progress=False,
            )

        engine.load_model.assert_not_called()

    def test_incorrect_confidence_rejected(
        self,
        dataset,
    ):

        engine = make_engine()

        engine.minimum_confidence = 0.75

        with pytest.raises(
            benchmark.SciFactBenchmarkError
        ):

            benchmark.run_benchmark(
                dataset,
                engine=engine,
                show_progress=False,
            )

    def test_incorrect_margin_rejected(
        self,
        dataset,
    ):

        engine = make_engine()

        engine.minimum_margin = 0.05

        with pytest.raises(
            benchmark.SciFactBenchmarkError
        ):

            benchmark.run_benchmark(
                dataset,
                engine=engine,
                show_progress=False,
            )

    def test_prediction_correctness(self, dataset):

        execution = benchmark.run_benchmark(
            dataset,
            engine=make_engine(),
            show_progress=False,
        )

        summary = calculate_summary(
            execution["results"]
        )

        assert summary.raw_accuracy == 0.75

        assert summary.coverage == 1.0

    def test_prediction_text_mismatch(
        self,
        dataset,
    ):

        engine = make_engine()

        engine.classify.side_effect = None

        engine.classify.return_value = SimpleNamespace(
            pair=SimpleNamespace(
                premise="Incorrect evidence.",
                hypothesis="Incorrect claim.",
            ),
        )

        with pytest.raises(
            benchmark.SciFactBenchmarkError
        ):

            benchmark.run_benchmark(
                dataset,
                engine=engine,
                show_progress=False,
            )

        engine.unload_model.assert_called_once()


# =========================================
# REPORT CONSTRUCTION
# =========================================

@pytest.fixture
def report(dataset, monkeypatch):

    monkeypatch.setattr(
        benchmark,
        "environment_metadata",
        lambda: {"device": "cpu"},
    )

    monkeypatch.setattr(
        benchmark,
        "collect_model_provenance",
        lambda: {
            "revision": "a" * 40,
            "files": {},
        },
    )

    execution = benchmark.run_benchmark(
        dataset,
        engine=make_engine(),
        show_progress=False,
    )

    return benchmark.build_report(
        dataset,
        "d" * 64,
        execution,
    )


class TestReport:

    def test_dataset_fingerprint(self, report):

        assert (
            report["dataset"]["dataset_sha256"]
            == "d" * 64
        )

    def test_model_provenance(self, report):

        assert (
            report["model_provenance"]["revision"]
            == "a" * 40
        )

    def test_prediction_count(self, report):

        assert len(report["predictions"]) == 4

    def test_provenance_preserved(self, report):

        prediction = report["predictions"][0]

        assert prediction["claim_id"] == 1

        assert prediction["document_id"] == 100

        assert prediction["sentence_indices"] == [0]

        assert prediction["original_label"] == "SUPPORT"

    def test_synthetic_fields_removed(self, report):

        for prediction in report["predictions"]:

            assert "category" not in prediction

            assert "difficulty" not in prediction

    def test_majority_baseline(self, report):

        assert report["majority_class_baseline"] == 0.75

    def test_no_threshold_tuning(self, report):

        assert (
            report["model"]["threshold_tuning_performed"]
            is False
        )

    def test_no_factual_verification(self, report):

        assert (
            report["independent_factual_verification"]
            is False
        )

    def test_report_saved(
        self,
        report,
        tmp_path,
        monkeypatch,
    ):

        monkeypatch.setattr(
            benchmark,
            "RESULTS_DIR",
            tmp_path,
        )

        path = benchmark.save_report(report)

        assert path.is_file()

        assert path.suffix == ".json"

        assert path.parent == tmp_path
