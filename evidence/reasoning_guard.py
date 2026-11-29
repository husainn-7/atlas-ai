
"""Conservative reasoning safeguards for NLI assessments."""

import re
import unicodedata

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ReasoningRisk:

    code: str

    explanation: str


METRIC_PATTERNS = {
    "precision": r"\bprecision\b",
    "recall": r"\brecall\b",
    "f1": r"\bf[\s-]?1(?:[\s-]?score)?\b",
    "accuracy": r"\baccuracy\b",
    "sensitivity": r"\bsensitivity\b",
    "specificity": r"\bspecificity\b",
    "auc": r"\b(?:auc|auroc)\b",
}


UNCERTAINTY_PATTERN = re.compile(
    r"\b(?:"
    r"may|might|could|possibly|potentially|"
    r"hypothesised|hypothesized|"
    r"speculated|suspected|"
    r"cannot rule out|could not rule out|"
    r"requires further investigation|"
    r"remains uncertain|"
    r"inconclusive"
    r")\b"
)


CAUSAL_PATTERN = re.compile(
    r"\b(?:"
    r"causes?|caused|causing|"
    r"causal|causation|"
    r"results? in|resulted in|"
    r"leads? to|led to|"
    r"responsible for"
    r")\b"
)


OBSERVATIONAL_PATTERN = re.compile(
    r"\b(?:"
    r"observational|cross[\s-]sectional|"
    r"correlation|correlated|"
    r"association|associated"
    r")\b"
)


DISJUNCTION_PATTERN = re.compile(
    r"\beither\b.{1,200}?\bor\b"
)


NUMBER_PATTERN = re.compile(
    r"(?<!\w)[+-]?\d+(?:\.\d+)?(?!\w)"
)


QUANTITY_CHANGE_PATTERN = re.compile(
    r"\b(?:"
    r"increased|decreased|"
    r"rose|fell|"
    r"reduced|changed"
    r")\s+by\b"
)


ABSOLUTE_QUANTITY_PATTERN = re.compile(
    r"\b(?:"
    r"final|initial|absolute|"
    r"total|starting|ending"
    r")\b"
)


SIGNIFICANCE_PATTERN = re.compile(
    r"\bstatistic(?:al|ally)\s+significan(?:t|ce)\b"
)


CLINICAL_IMPORTANCE_PATTERN = re.compile(
    r"\bclinical(?:ly)?\s+"
    r"(?:important|meaningful|significant|"
    r"importance|benefit)\b"
)


def normalise(text):

    if not isinstance(text, str):

        raise ValueError(
            "Reasoning safeguards require text."
        )

    if len(text) > 2000:

        raise ValueError(
            "Reasoning safeguard input is too long."
        )

    normalised = unicodedata.normalize(
        "NFKC",
        text,
    ).casefold()

    return " ".join(
        normalised.split()
    )


def extract_metrics(text):

    return {
        metric
        for metric, pattern in METRIC_PATTERNS.items()
        if re.search(pattern, text)
    }


def inspect_reasoning(
    premise,
    hypothesis,
):

    evidence = normalise(premise)

    claim = normalise(hypothesis)

    risks = []

    if evidence == claim:

        return ()

    # Distinct quantitative evaluation metrics.

    evidence_metrics = extract_metrics(evidence)

    claim_metrics = extract_metrics(claim)

    if (
        evidence_metrics
        and claim_metrics
        and not claim_metrics.issubset(
            evidence_metrics
        )
    ):

        risks.append(
            ReasoningRisk(
                code="metric_mismatch",
                explanation=(
                    "The claim introduces a quantitative "
                    "metric not identified in the evidence."
                ),
            )
        )

    # Uncertain evidence must not become certainty.

    if (
        UNCERTAINTY_PATTERN.search(evidence)
        and not UNCERTAINTY_PATTERN.search(claim)
    ):

        risks.append(
            ReasoningRisk(
                code="uncertainty_escalation",
                explanation=(
                    "The evidence contains uncertainty "
                    "that may not be preserved by the claim."
                ),
            )
        )

    # Observational association is not automatically causation.

    if (
        OBSERVATIONAL_PATTERN.search(evidence)
        and CAUSAL_PATTERN.search(claim)
        and not CAUSAL_PATTERN.search(evidence)
    ):

        risks.append(
            ReasoningRisk(
                code="causal_inference_risk",
                explanation=(
                    "Observational or associational evidence "
                    "may not establish a causal relationship."
                ),
            )
        )

    # A disjunction does not establish each alternative.

    if (
        DISJUNCTION_PATTERN.search(evidence)
        and not DISJUNCTION_PATTERN.search(claim)
    ):

        risks.append(
            ReasoningRisk(
                code="disjunction_risk",
                explanation=(
                    "Alternative possibilities appear in "
                    "the evidence but not in the claim."
                ),
            )
        )

    # A relative change does not determine an absolute value.

    if (
        QUANTITY_CHANGE_PATTERN.search(evidence)
        and ABSOLUTE_QUANTITY_PATTERN.search(claim)
        and NUMBER_PATTERN.search(claim)
    ):

        risks.append(
            ReasoningRisk(
                code="absolute_quantity_risk",
                explanation=(
                    "A reported numerical change may not "
                    "establish an absolute quantity."
                ),
            )
        )

    # Statistical significance differs from clinical importance.

    if (
        SIGNIFICANCE_PATTERN.search(evidence)
        and CLINICAL_IMPORTANCE_PATTERN.search(claim)
        and not CLINICAL_IMPORTANCE_PATTERN.search(evidence)
    ):

        risks.append(
            ReasoningRisk(
                code="significance_mismatch",
                explanation=(
                    "Statistical significance alone may not "
                    "establish clinical importance."
                ),
            )
        )

    return tuple(risks)


def requires_abstention(
    premise,
    hypothesis,
    classification,
):

    if classification not in {
        "entailment",
        "contradiction",
        "neutral",
        "uncertain",
    }:

        raise ValueError(
            "Unknown NLI classification."
        )

    if classification in {
        "neutral",
        "uncertain",
    }:

        return False

    return bool(
        inspect_reasoning(
            premise,
            hypothesis,
        )
    )
