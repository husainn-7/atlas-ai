
# ATLAS AI

### Autonomous Research Intelligence Platform

![Version](https://img.shields.io/badge/version-0.1.0-blue)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-201%20passed-brightgreen)
![Status](https://img.shields.io/badge/status-in%20development-orange)
![Inference](https://img.shields.io/badge/inference-local-purple)

## Overview

ATLAS AI is a local-first research intelligence platform
being developed to coordinate specialised AI agents,
retrieve relevant evidence, evaluate research findings,
and generate structured research reports.

The project focuses on agentic AI, retrieval-augmented
generation, structured reasoning, evidence verification,
and resource-efficient local inference.

## Current Capabilities — v0.1

- Local language model inference through Ollama.
- Schema-constrained JSON generation.
- Strict Pydantic response validation.
- Automatic generation retries.
- Language model availability diagnostics.
- Configurable generation parameters.
- Token consumption and latency monitoring.
- Interactive command-line interface.
- Dynamic switching between local language models.
- 201 passing automated tests.

## Planned Agent Architecture

| Agent | Responsibility |
|---|---|
| Planner | Research objective decomposition |
| Researcher | Information and evidence retrieval |
| Analyst | Evidence analysis |
| Critic | Critical evaluation of findings |
| Verifier | Evidence and citation validation |
| Synthesizer | Structured report generation |

The specialised agents are planned features and are
not yet implemented in v0.1.

## Technology Stack

- Python
- Ollama
- Llama 3.2
- Pydantic
- Pytest
- Git

## Installation

### Prerequisites

- Python 3.12
- Git
- Ollama
- Approximately 8 GB RAM for the initial configuration

### Create a virtual environment

```cmd
python -m venv .venv
.venv\Scripts\activate
```

### Install dependencies

```cmd
python -m pip install -r requirements.txt
```

### Prepare local language models

```cmd
ollama pull llama3.2:latest
ollama pull llama3.2:1b
```

### Launch ATLAS

Ensure Ollama is running.

```cmd
python main.py
```

## Available Commands

| Command | Description |
|---|---|
| /help | Display available commands |
| /health | Check local AI service |
| /model | Display the active model |
| /model primary | Select the primary model |
| /model light | Select the lightweight model |
| /research | Generate a structured answer |
| /about | Display application information |
| /exit | Exit the application |

## Automated Testing

```cmd
python -m pytest tests -q
```

### Current Test Coverage

| Module | Passing Tests |
|---|---:|
| Configuration | 35 |
| Schema validation | 51 |
| LLM communication | 52 |
| Structured generation | 36 |
| Command-line interface | 27 |
| Total | 201 |

Language model requests are mocked during automated
testing. Live inference has been tested separately.

## Project Structure

```text
atlas-ai/
├── agents/
├── backend/
├── core/
│   ├── __init__.py
│   ├── config.py
│   ├── llm.py
│   └── schemas.py
├── data/
├── docs/
├── memory/
├── prompts/
├── reports/
├── retrieval/
├── tests/
├── tools/
├── workflows/
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```

## Development Roadmap

- [x] v0.1 — Core AI foundation
- [ ] v0.2 — Multi-agent architecture
- [ ] v0.3 — Document intelligence
- [ ] v0.4 — Retrieval-augmented generation
- [ ] v0.5 — Autonomous research workflows
- [ ] v0.6 — Evidence and citation verification
- [ ] v0.7 — Persistent research memory
- [ ] v0.8 — Full-stack research dashboard
- [ ] v0.9 — Evaluation, security and optimisation
- [ ] v1.0 — Public release

## Privacy

The current implementation performs AI inference
through a locally running Ollama service.

Local research documents, generated reports and
database files are excluded from Git by default.

## Known Limitations

- External information retrieval is not implemented.
- AI-generated findings are independently unverified.
- Schema validation does not guarantee factual accuracy.
- Multi-agent orchestration is not yet implemented.
- Persistent research history is not yet implemented.
- Inference performance depends on available hardware.
- Input context budgeting requires further development.
- Fresh-machine installation remains unverified.

## Development Status

ATLAS AI is currently an experimental research
and engineering project under active development.
