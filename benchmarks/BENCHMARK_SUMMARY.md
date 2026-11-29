# ATLAS AI — NLI Benchmark Summary

## Overview

ATLAS AI implements local natural language inference for evidence-based research claim assessment. Its evaluation includes synthetic reasoning tasks, scientific evidence classification, model comparison, context enrichment and experimental reasoning safeguards.

## Scientific Benchmark

Dataset: SciFact development split.

Evaluation configuration:

- 338 annotated evidence rationale cases.
- 216 entailment cases.
- 122 contradiction cases.
- CPU-only inference.
- Confidence threshold: 0.80.
- Margin threshold: 0.15.
- No automatic model downloads.
- Pinned model revisions.
- SHA-256 dataset and model asset fingerprinting.

## Model Comparison

| Model | Raw Accuracy | Selective Accuracy | Coverage | Supported Macro F1 |
|---|---:|---:|---:|---:|
| MiniLM2 | 30.77% | 25.94% | 70.71% | 0.4665 |
| MiniLM2 + title | 33.43% | 32.67% | 59.76% | 0.4927 |
| MiniLM2 + context | 26.92% | 26.97% | 52.66% | 0.4175 |
| DeBERTa-v3-small | 35.80% | 35.67% | 88.76% | 0.5143 |
| CiteCheck | 85.21% | 87.23% | 94.97% | 0.8827 |

CiteCheck achieved 288 correct classifications out of 338 cases, compared with 104 for MiniLM2.

The scientific-domain candidate passed all five predefined screening targets.

## Synthetic Evaluation

The synthetic evaluation dataset contains 98 evaluation cases covering nine reasoning categories.

| Metric | MiniLM2 | CiteCheck |
|---|---:|---:|
| Raw accuracy | 80.61% | 85.71% |
| Selective accuracy | 85.19% | 89.13% |
| Coverage | 82.65% | 93.88% |
| Macro F1 | 0.8065 | 0.8536 |

The models used different confidence thresholds during synthetic evaluation. Selective metrics are therefore not strictly comparable.

## Reasoning Safeguards

Experimental deterministic safeguards were evaluated using frozen predictions.

| Metric | Synthetic | SciFact |
|---|---:|---:|
| Original selective accuracy | 89.13% | 87.23% |
| Guarded selective accuracy | 96.43% | 86.38% |
| Prevented errors | 7 | 0 |
| Additional correct predictions rejected | 1 | 20 |

The safeguards remain experimental and disabled in production because they did not improve scientific benchmark reliability.

## Production Architecture

ATLAS supports two approved NLI profiles:

- Lightweight: MiniLM2.
- Scientific: CiteCheck.

The implementation includes immutable model configuration, pinned revisions, offline loading, safetensors weights, dynamic label mapping, confidence-based abstention and thread-safe managed model switching.

The manager maintains at most one active managed NLI model per instance.

## Validation

- Full regression suite: 2,391 passing tests.
- Regression duration: 69.42 seconds.
- Bandit security scan: 22,246 lines.
- Reported Bandit findings: zero.
- Suppressed Bandit findings: zero.
- Frontend production build: successful.
- Document import and semantic index construction: successful.
- Live evidence assessment and research archive saving: successful.

## Limitations

- SciFact development results influenced model selection.
- CiteCheck was fine-tuned on SciFact training data.
- Independent scientific generalisation remains unverified.
- The synthetic dataset has not been independently reviewed.
- The scientific rationale benchmark excludes neutral ground-truth cases.
- Gold rationale locations are supplied, so this is not an end-to-end fact verification benchmark.
- CPU thread configurations differ between some experiments.
- Model confidence does not establish factual correctness.
- Backend execution provenance is not independently exposed in assessment responses.
- Actual memory release during live switching has not been quantitatively verified.
- Zero Bandit findings do not establish complete application security.

## Conclusion

Scientific-domain model selection substantially improved measured scientific evidence classification. ATLAS retains both lightweight and scientific inference profiles, allowing users to balance computational cost against observed classification performance.

All original evaluation reports are preserved. Experimental results are presented transparently without claims of independent factual verification.