
"""Regression tests for conservative reasoning safeguards."""

import pytest

from evidence.reasoning_guard import (
    normalise,
    extract_metrics,
    inspect_reasoning,
    requires_abstention,
    ReasoningRisk,
)


@pytest.mark.parametrize(
    "premise,hypothesis,expected",
    [
        (
            "The classifier reported 90% accuracy.",
            "The classifier reported 90% recall.",
            "metric_mismatch",
        ),
        (
            "The diagnostic test achieved high specificity.",
            "The diagnostic test achieved high sensitivity.",
            "metric_mismatch",
        ),
        (
            "The experiment reported an F1 score of 0.72.",
            "The experiment reported precision of 0.72.",
            "metric_mismatch",
        ),
        (
            "The treatment might improve recovery.",
            "The treatment improves recovery.",
            "uncertainty_escalation",
        ),
        (
            "The mechanism remains uncertain.",
            "The mechanism is established.",
            "uncertainty_escalation",
        ),
        (
            "The study found a correlation between two variables.",
            "The first variable causes the second.",
            "causal_inference_risk",
        ),
        (
            "An observational study examined exposure.",
            "The exposure caused the outcome.",
            "causal_inference_risk",
        ),
        (
            "Either the primary or backup server responded.",
            "The primary server responded.",
            "disjunction_risk",
        ),
        (
            "The temperature increased by 5 degrees.",
            "The final temperature was 30 degrees.",
            "absolute_quantity_risk",
        ),
        (
            "The pressure decreased by 10 units.",
            "The final pressure was 90 units.",
            "absolute_quantity_risk",
        ),
        (
            "The difference was statistically significant.",
            "The difference was clinically meaningful.",
            "significance_mismatch",
        ),
    ],
)
def test_reasoning_risks(
    premise,
    hypothesis,
    expected,
):

    risks = inspect_reasoning(
        premise,
        hypothesis,
    )

    assert expected in {
        risk.code for risk in risks
    }


@pytest.mark.parametrize(
    "premise,hypothesis",
    [
        (
            "The device records temperature.",
            "Temperature is recorded by the device.",
        ),
        (
            "The classifier achieved high precision.",
            "The classifier reported high precision.",
        ),
        (
            "The study reported sensitivity and specificity.",
            "The study reported specificity.",
        ),
        (
            "The treatment might reduce symptoms.",
            "The treatment may reduce symptoms.",
        ),
        (
            "The study found an association.",
            "An association was reported.",
        ),
        (
            "The treatment caused the measured improvement.",
            "The treatment caused improvement.",
        ),
        (
            "The temperature increased by 5 degrees.",
            "The temperature increased.",
        ),
        (
            "The association was statistically significant.",
            "Statistical significance was reported.",
        ),
    ],
)
def test_unflagged_evidence(
    premise,
    hypothesis,
):

    assert inspect_reasoning(
        premise,
        hypothesis,
    ) == ()


def test_identical_uncertain_text():

    text = "The treatment may improve recovery."

    assert inspect_reasoning(
        text,
        text,
    ) == ()


def test_multiple_risks():

    risks = inspect_reasoning(
        "The observational study might indicate an association.",
        "The exposure causes disease.",
    )

    codes = {
        risk.code for risk in risks
    }

    assert "uncertainty_escalation" in codes

    assert "causal_inference_risk" in codes


@pytest.mark.parametrize(
    "classification",
    [
        "entailment",
        "contradiction",
    ],
)
def test_flagged_classification_abstains(
    classification,
):

    assert requires_abstention(
        "The classifier reported high precision.",
        "The classifier reported high recall.",
        classification,
    )


@pytest.mark.parametrize(
    "classification",
    [
        "neutral",
        "uncertain",
    ],
)
def test_existing_abstention_preserved(
    classification,
):

    assert not requires_abstention(
        "The treatment might help.",
        "The treatment definitely helps.",
        classification,
    )


def test_unflagged_classification_preserved():

    assert not requires_abstention(
        "The device measures pressure.",
        "Pressure is measured by the device.",
        "entailment",
    )


@pytest.mark.parametrize(
    "value",
    [
        None,
        123,
        [],
        {},
        "x" * 2001,
    ],
)
def test_invalid_input(value):

    with pytest.raises(ValueError):

        normalise(value)


def test_normalisation():

    assert normalise(
        "  HIGH   Precision  "
    ) == "high precision"


def test_metric_extraction():

    assert extract_metrics(
        "precision, recall and f1-score"
    ) == {
        "precision",
        "recall",
        "f1",
    }


def test_invalid_classification():

    with pytest.raises(ValueError):

        requires_abstention(
            "Evidence",
            "Claim",
            "unknown",
        )


def test_risk_structure():

    risks = inspect_reasoning(
        "The study reported sensitivity.",
        "The study reported specificity.",
    )

    assert isinstance(risks, tuple)

    assert isinstance(risks[0], ReasoningRisk)

    assert risks[0].explanation
