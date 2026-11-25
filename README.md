
# ATLAS AI

### Autonomous Research Intelligence Platform

![Version](https://img.shields.io/badge/version-0.2.0-blue)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-814%20passed-brightgreen)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-orange)
![Inference](https://img.shields.io/badge/inference-local-purple)
![Status](https://img.shields.io/badge/status-active%20development-orange)

## Overview

ATLAS AI is a local-first, multi-agent research intelligence
platform designed to coordinate specialised AI agents,
evaluate analytical findings, manage research workflows,
and generate structured research reports.

The platform combines local large language models,
graph-based workflow orchestration, strict schema validation,
persistent checkpoints, and selective failure recovery.

ATLAS is being developed as an end-to-end AI engineering
project exploring agentic AI, retrieval-augmented generation,
document intelligence, evidence verification, and
resource-efficient inference.

## Key Features

- Six specialised AI research agents.
- LangGraph-based workflow orchestration.
- Automatic research objective decomposition.
- Conditional analytical revision loops.
- Structured research report generation.
- Pydantic-based schema validation.
- Persistent workflow checkpoints.
- Selective recovery of failed workflow stages.
- Atomic JSON checkpoint storage.
- Execution and revision budget enforcement.
- Detailed exception diagnostics.
- Real-time agent execution progress.
- Token consumption and latency monitoring.
- Model-aware synthesis optimisation.
- Deterministic report construction.
- Local inference through Ollama.
- 814 passing automated tests.

## System Architecture

```mermaid
flowchart TD
    U[Research Objective] --> P[Planner Agent]
    P --> R[Researcher Agent]
    R --> A[Analyst Agent]
    A --> C[Critic Agent]
    C --> D{Revision Required?}
    D -->|Yes - Within Budget| A
    D -->|No or Budget Reached| V[Verifier Agent]
    V --> S[Synthesizer Agent]
    S --> O[Structured Research Report]

    P -.-> CP[Checkpoint Storage]
    R -.-> CP
    A -.-> CP
    C -.-> CP
    V -.-> CP
    S -.-> CP

    CP --> RC[Recovery Controller]
    RC --> RN[Saved Workflow Node]
```

## Specialised Research Agents

| Agent | Responsibility |
|---|---|
| Planner | Decomposes research objectives into structured research tasks |
| Researcher | Generates preliminary findings using local model knowledge |
| Analyst | Identifies analytical insights, patterns, and inconsistencies |
| Critic | Evaluates methodological weaknesses and analytical limitations |
| Verifier | Assesses internal claim support and evidence requirements |
| Synthesizer | Constructs a structured preliminary research report |

The current Researcher and Verifier agents do not retrieve
external evidence or independently verify factual claims.

## Workflow Orchestration

ATLAS uses LangGraph to coordinate its research agents
through a sequential, conditionally branching workflow.

The orchestration layer supports:

- Structured workflow state management.
- Conditional routing.
- Automated analytical revisions.
- Agent execution limits.
- Revision limits.
- Failure propagation.
- Persistent checkpoint integration.
- Consolidated execution metrics.

### Research Depth

| Mode | Research Tasks |
|---|---:|
| Quick | 2 |
| Standard | 3-4 |
| Deep | 5 |

Users can configure up to two automatic analytical revisions.

## Fault-Tolerant Workflow Recovery

Long-running local AI workflows can be expensive to repeat
when a single agent fails.

ATLAS addresses this problem through optional persistent
workflow checkpoints.

When checkpointing is enabled, completed graph-node outputs
are stored locally and can be restored during recovery.

Checkpoint storage preserves:

- Research objectives.
- Research plans.
- Completed research results.
- Analytical assessments.
- Critical assessments.
- Verification results.
- Execution history.
- Revision history.
- Error diagnostics.
- Completed reports.

Checkpoint files are stored in:

```text
data/checkpoints/
```

Checkpoint writes use temporary files and atomic replacement
to reduce the risk of incomplete checkpoint files.

Users can list and resume saved workflows through the
interactive terminal interface.

### Validated Recovery Scenario

```mermaid
flowchart TD
    P[Planner - Completed] --> R[Researcher - Completed]
    R --> A[Analyst - Completed]
    A --> C[Critic - Completed]
    C --> V[Verifier - Completed]
    V --> S[Synthesizer - Failed]
    S --> CP[Restore Persistent Checkpoint]
    CP --> RS[Retry Synthesizer Only]
    RS --> F[Completed Research Report]
```

Live recovery has been successfully demonstrated without
repeating any of the six successful upstream agent
invocations.

## Model-Aware Synthesis

ATLAS supports two synthesis approaches.

### Full Synthesis

The primary model generates a complete structured research
report, followed by reference validation and evidence
policy enforcement.

Incomplete analytical claim coverage can trigger a
corrective synthesis attempt.

### Compact Synthesis

The lightweight model uses a hybrid architecture combining
LLM-generated narrative content with deterministic
report construction.

The language model generates:

- Report title.
- Executive summary.
- Final conclusion.

Python constructs the remaining report fields using
validated upstream research assessments.

This reduces redundant generation and ensures that all
analytical claims are represented in the final report.

## Performance Case Study

A live cybersecurity research workflow was executed using
the lightweight Llama 3.2 model on a resource-constrained
Intel Core i5 laptop with 8 GB RAM.

Research objective:

> Evaluate the advantages and limitations of artificial
> intelligence in cybersecurity threat detection.

The original Synthesizer execution failed because its
structured response exceeded the configured output
token limit.

The Synthesizer was subsequently optimised using compact
generation, and the workflow was recovered from its
persistent checkpoint.

| Metric | Original Attempt | Compact Recovery |
|---|---:|---:|
| Output token budget | 1,024 | 384 |
| Synthesizer duration | 479.04 seconds | 63.72 seconds |
| Execution result | Failed | Successful |
| Upstream invocations repeated during recovery | N/A | 0 |

### Observed Results

- 86.7% lower observed Synthesizer execution time.
- Approximately 7.52x observed execution speed ratio.
- 62.5% reduction in the configured output token budget.
- Approximately 16 minutes of completed upstream
  computation preserved through checkpoint recovery.
- All six specialised agent types successfully executed.
- Complete preliminary research report generated.

These results describe one observed recovery scenario.
The original attempt failed while the optimised attempt
succeeded, so this is not a controlled performance
benchmark or a general speedup guarantee.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core application development |
| Ollama | Local language model inference |
| Llama 3.2 | Language model generation |
| LangGraph | Multi-agent workflow orchestration |
| Pydantic | Structured data and schema validation |
| Pytest | Automated testing |
| JSON | Persistent workflow checkpoints |
| Git | Version control |

## Installation

### Prerequisites

- Python 3.12
- Git
- Ollama
- Approximately 8 GB RAM for the tested configuration

Additional memory and faster hardware are recommended
for larger models and complex research workflows.

### Create a virtual environment

Windows Command Prompt:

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

Ensure the local Ollama service is running.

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
| /atlas | Start multi-agent research |
| /graph | Display the research workflow graph |
| /checkpoints | List saved research workflows |
| /resume | Restore a saved research workflow |
| /about | Display application information |
| /exit | Exit ATLAS |

## Example Usage

Start the application:

```cmd
python main.py
```

Select the lightweight model:

```text
/model light
```

Start a research workflow:

```text
/atlas
```

Enter a research objective:

```text
Evaluate the advantages and limitations of artificial
intelligence in cybersecurity threat detection.
```

Select the research configuration:

```text
Research depth: 1
Revision limit: 0
Enable persistent checkpoints: y
Start research: y
```

If a workflow fails, use:

```text
/checkpoints
/resume
```

Select the saved workflow using its number or unique ID.

Recovery requires a compatible checkpoint, sufficient
remaining execution budget, and the original active model.

## Automated Testing

ATLAS AI uses automated regression testing to validate
its core application, individual agents, and workflow
orchestration.

Run the complete test suite:

```cmd
python -m pytest tests -q
```

Latest validated regression result:

```text
814 passed in 6.03s
```

### Testing Scope

- Configuration validation.
- Schema validation.
- Local LLM communication.
- Structured generation.
- Individual research agents.
- Agent input and output validation.
- Multi-agent orchestration.
- Conditional revision loops.
- Execution budget enforcement.
- Claim coverage validation.
- Synthesis correction.
- Checkpoint serialization and restoration.
- Invalid checkpoint handling.
- Selective workflow recovery.
- Command-line interface integration.

Automated tests primarily use mocked language model
responses to provide fast and repeatable validation.

Live inference and live checkpoint recovery have been
tested separately.

## Project Structure

```text
atlas-ai/
|-- agents/
|   |-- __init__.py
|   |-- base.py
|   |-- planner.py
|   |-- researcher.py
|   |-- analyst.py
|   |-- critic.py
|   |-- verifier.py
|   |-- synthesizer.py
|   `-- compact_synthesis.py
|-- backend/
|-- core/
|   |-- __init__.py
|   |-- config.py
|   |-- llm.py
|   `-- schemas.py
|-- data/
|-- docs/
|-- memory/
|-- prompts/
|-- reports/
|-- retrieval/
|-- tests/
|-- tools/
|-- workflows/
|   |-- state.py
|   |-- executor.py
|   |-- nodes.py
|   |-- revision.py
|   |-- graph.py
|   |-- checkpoint.py
|   |-- recovery.py
|   |-- recovery_cli.py
|   `-- cli.py
|-- .gitignore
|-- main.py
|-- README.md
`-- requirements.txt
```

## Privacy and Security

ATLAS performs language model inference through a
locally running Ollama service.

Persistent checkpoint storage is optional and disabled
unless explicitly selected by the user.

Checkpoint files contain unencrypted research data
and should not be treated as secure storage for
sensitive information.

Local research documents, checkpoint files, generated
reports, environment files, and database files are
excluded from Git by default.

ATLAS currently does not perform external research
retrieval or autonomous command execution.

## Known Limitations

- Research findings remain independently unverified.
- External evidence retrieval is not implemented.
- Retrieval-augmented generation is not implemented.
- Schema validation does not guarantee factual accuracy.
- Internal quality scores are heuristic assessments.
- Small language models may produce generic findings.
- Inference latency depends on available hardware.
- Checkpoints operate at graph-node boundaries.
- Individual research-task recovery is not implemented.
- Concurrent workflow recovery is not supported.
- Input context budgeting requires further optimisation.
- Compact synthesis requires broader live evaluation.
- Fresh-machine installation remains unverified.

## Development Roadmap

- [x] v0.1 - Core AI foundation
- [x] v0.2 - Multi-agent intelligence and workflow recovery
- [ ] v0.3 - Document intelligence
- [ ] v0.4 - Retrieval-augmented generation
- [ ] v0.5 - External research engine
- [ ] v0.6 - Evidence and citation verification
- [ ] v0.7 - Persistent research memory
- [ ] v0.8 - Full-stack research dashboard
- [ ] v0.9 - Evaluation, security and optimisation
- [ ] v1.0 - Public release

## Development Status

ATLAS AI is an experimental AI engineering project
under active development.

Version 0.2 establishes the multi-agent research
architecture, workflow orchestration, fault-tolerant
execution, and model-aware synthesis foundation.

Future versions will extend the platform with document
processing, semantic retrieval, external evidence,
persistent memory, and a full-stack research interface.
