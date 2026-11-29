
# ATLAS AI — NLI Evaluation Protocol

## 1. Evaluation Objective

Evaluate the classification accuracy, selective reliability,
abstention behaviour and CPU inference performance of the
ATLAS AI natural language inference subsystem.

This evaluation concerns textual relationships rather than
independent factual verification.

## 2. Model Configuration

- Model: cross-encoder/nli-MiniLM2-L6-H768
- Device: CPU
- Maximum sequence length: 512 tokens
- Remote model code execution: Disabled
- Automatic model download: Disabled
- Model fine-tuning: None
- Inference batch size: 1
- Warm-up examples: 1

## 3. Dataset

- Name: ATLAS AI Scientific NLI Benchmark
- Version: 1.0.0
- Source: Synthetic
- Language: English
- Total cases: 140
- Calibration cases: 42
- Held-out evaluation cases: 98
- Independent human annotation review: Not performed

Dataset SHA-256:

d57e9c0627f319952530097c9af3584cf1d98e70d4fbb144a35f73ae80f061da

### Evaluation Class Distribution

| Class | Cases |
|---|---:|
| Entailment | 32 |
| Contradiction | 31 |
| Neutral | 35 |
| Total | 98 |

## 4. Calibration Results

Original thresholds:

- Minimum confidence: 0.80
- Minimum margin: 0.15

Observed calibration results:

- Raw accuracy: 85.71%
- Selective accuracy: 90.91%
- Coverage: 78.57%
- Macro F1: 0.8610
- Accepted incorrect predictions: 3

## 5. Threshold Selection

Eighty threshold combinations were examined using only
the 42 calibration predictions.

Selection requirements:

- Minimum selective accuracy: 90%
- Minimum coverage: 70%
- Minimise false entailment and contradiction judgments
- Minimise accepted classification errors

The automated threshold search recommended:

- Confidence: 0.75
- Margin: 0.05

The final evaluation configuration retains a margin of
0.15 because it produced identical calibration outcomes
without weakening the original margin requirement.

## 6. Frozen Evaluation Configuration

- Minimum confidence: 0.75
- Minimum margin: 0.15
- Minimum positive prediction margin required: Yes

Expected calibration outcomes under this configuration:

- Raw accuracy: 85.71%
- Selective accuracy: 91.43%
- Coverage: 83.33%
- Accepted correct predictions: 32
- Accepted incorrect predictions: 3
- Abstentions: 7

These are calibration outcomes, not evaluation results.

## 7. Evaluation Rules

1. Do not optimise thresholds using evaluation results.
2. Do not remove incorrectly classified evaluation cases.
3. Do not silently modify expected labels after inference.
4. Report all evaluation predictions.
5. Report raw accuracy independently of selective accuracy.
6. Report prediction coverage alongside selective accuracy.
7. Preserve the original evaluation report.
8. Record any subsequent experiments separately.
9. Do not claim independent factual verification.
10. Do not change production thresholds automatically.

## 8. Evaluation Metrics

- Raw classification accuracy
- Selective classification accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Per-class precision, recall and F1
- Coverage
- Abstention rate
- Raw confusion matrix
- Selective confusion matrix
- Accepted classification errors
- Category-level performance
- Difficulty-level performance
- Mean inference latency
- Median inference latency
- P95 inference latency
- Model loading time

## 9. Preliminary Acceptance Targets

The following are engineering targets, not guarantees:

- Raw accuracy: At least 80%
- Selective accuracy: At least 90%
- Coverage: At least 70%
- Macro F1-score: At least 0.80

Results below these targets must still be reported.

## 10. Known Limitations

- The dataset is synthetic and AI-authored.
- Dataset labels have not been independently reviewed.
- Calibration and evaluation cases may share reasoning patterns.
- The benchmark is limited to English-language evidence.
- Model confidence is not a calibrated probability of truth.
- High-confidence classification errors remain possible.
- The benchmark does not evaluate source credibility.
- The benchmark does not establish scientific factual accuracy.
- Exact model weight fingerprints are not yet recorded.
- Memory consumption requires separate measurement.
- The benchmark evaluates NLI rather than the complete
  retrieval and evidence assessment pipeline.

## 11. Evaluation Status

Protocol defined before held-out model inference.

Production confidence and margin thresholds remain unchanged.

The held-out evaluation results must be interpreted as
preliminary synthetic benchmark results.
