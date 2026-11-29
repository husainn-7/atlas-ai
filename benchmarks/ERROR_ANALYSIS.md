
# ATLAS AI — NLI Benchmark Error Analysis

## Evaluation Configuration

- Model: cross-encoder/nli-MiniLM2-L6-H768
- Dataset version: 1.0.0
- Evaluation cases: 98
- Confidence threshold: 0.75
- Margin threshold: 0.15
- Device: CPU

## Held-Out Results

| Metric | Result |
|---|---:|
| Raw accuracy | 80.61% |
| Selective accuracy | 85.19% |
| Coverage | 82.65% |
| Macro precision | 0.8123 |
| Macro recall | 0.8100 |
| Macro F1 | 0.8065 |
| Raw classification errors | 19 |
| Accepted classification errors | 12 |
| Abstentions | 17 |
| Mean latency | 30.360 ms |
| Median latency | 30.219 ms |
| P95 latency | 34.497 ms |

## Acceptance Targets

Three of four preliminary engineering targets were met.

The selective accuracy target of 90% was not met.

The evaluation results must not be modified to satisfy
the original acceptance criteria.

## Observed Failure Categories

| Category | Raw errors |
|---|---:|
| Numerical reasoning | 5 |
| Logical reasoning | 3 |
| Scientific terminology | 3 |
| Direct entailment | 2 |
| Neutral evidence | 2 |
| Ambiguous evidence | 2 |
| Explicit contradiction | 1 |
| Partial support | 1 |
| Adversarial evidence | 0 |

## Critical Findings

### Numerical reasoning

The model incorrectly classified equivalent quantities,
including 180 minutes and three hours.

It also incorrectly accepted a temperature comparison
involving 25 degrees Celsius and a threshold of 20 degrees
Celsius.

These observations motivate deterministic numerical
comparison and unit normalisation.

### Logical reasoning

The model incorrectly inferred administrator status from
dashboard access.

This represents confusion between necessary and sufficient
conditions.

The model also struggled with inclusive disjunction and
incomplete information.

### Semantic contradiction

The largest recurring classification error involved neutral
evidence being classified as contradiction.

Different properties or missing information do not
necessarily imply logical incompatibility.

### Scientific terminology

The model struggled with some domain-specific relationships,
including pH neutrality and unsupervised clustering.

Additional terminology-aware verification may be useful.

### Confidence reliability

Several incorrect classifications received confidence
scores exceeding 95%.

Model confidence must not be interpreted as a calibrated
probability of scientific correctness.

## Annotation Limitations

The benchmark is synthetic and AI-authored.

Some expected labels depend on implicit assumptions.

For example:

- ambiguous_evidence_004 may admit a contradiction
  interpretation.
- explicit_contradiction_008 assumes mutually exclusive
  class assignments.

These observations are documented without modifying the
original dataset or evaluation metrics.

Independent annotation review remains necessary.

## Proposed Improvements

1. Deterministic numerical verification.
2. Unit conversion and quantity normalisation.
3. Conservative logical inference safeguards.
4. Improved handling of incomplete evidence.
5. Explicit abstention when verification mechanisms disagree.
6. Evaluation against an independent public dataset.

These improvements have not yet been implemented.

## Evaluation Integrity

The original dataset and held-out evaluation report
must remain unchanged.

Future improvements developed using these observed
errors require fresh evaluation data.

The existing production thresholds remain:

- Minimum confidence: 0.80
- Minimum margin: 0.15

The proposed calibrated thresholds have not been deployed.

## Conclusion

The MiniLM NLI model provides fast local CPU inference
and useful textual classification capabilities.

However, numerical reasoning failures, high-confidence
incorrect predictions and ambiguity handling limit its
reliability as a standalone evidence verification system.

ATLAS does not establish independent factual truth.
