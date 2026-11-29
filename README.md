
## Application Preview

### Command Centre

![ATLAS Command Centre](docs/screenshots/dashboard.png)

### Multi-Agent Orchestration

![Agent Orchestration](docs/screenshots/agents.png)

### Evidence Intelligence

![Evidence Intelligence](docs/screenshots/evidence.png)

### Semantic Retrieval

![Semantic Retrieval](docs/screenshots/retrieval.png)

### Research Studio

![Research Studio](docs/screenshots/research.png)

# ATLAS AI

### Autonomous Research Intelligence Platform

A local-first, full-stack AI research platform combining multi-agent orchestration, scientific evidence assessment, retrieval-augmented generation, academic discovery and persistent research intelligence.

![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6)
![React](https://img.shields.io/badge/React-61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-009688)
![Tests](https://img.shields.io/badge/tests-2406_passed-brightgreen)
![Inference](https://img.shields.io/badge/inference-local-orange)

---

## Overview

ATLAS AI is an experimental research intelligence platform designed to support structured investigation, document-grounded reasoning and scientific evidence assessment through locally executed AI models.

Rather than operating as a conventional chatbot, ATLAS combines specialised research agents, semantic retrieval, natural language inference and persistent research storage within a unified application.

The platform prioritises traceability, structured outputs, controlled execution and local data processing.

## Key Features

| Component | Capability |
|---|---|
| Multi-Agent Intelligence | Six specialised research agents orchestrated through LangGraph |
| Document Intelligence | PDF, TXT and Markdown extraction, fingerprinting and chunking |
| Semantic Retrieval | Normalised 384-dimensional embeddings and FAISS similarity search |
| Retrieval-Augmented Generation | Document-grounded answers with source references and citation validation |
| Scientific Evidence Assessment | Lightweight and scientific NLI model profiles with confidence-based abstention |
| Academic Discovery | Confirmed academic searches through arXiv and Crossref |
| Research Memory | SQLite-backed research history, restoration and report exports |
| Workflow Recovery | Checkpoint-based recovery through the command-line interface |
| Research Dashboard | Ten interactive research and system workspaces |
| Security Controls | Request limits, concurrency controls, origin validation and prompt-injection mitigations |

## System Architecture

```mermaid
flowchart TD
    UI["React + TypeScript Dashboard"]
    API["FastAPI REST API"]
    SECURITY["Request Validation and Security Middleware"]

    UI --> SECURITY
    SECURITY --> API

    API --> AGENTS["Multi-Agent Research"]
    API --> DOCS["Document Intelligence"]
    API --> RETRIEVAL["Semantic Retrieval and RAG"]
    API --> EVIDENCE["Evidence Intelligence"]
    API --> ACADEMIC["Academic Discovery"]
    API --> MEMORY["Research Memory"]

    AGENTS --> GRAPH["LangGraph"]
    GRAPH --> OLLAMA["Local Ollama / Llama 3.2"]

    DOCS --> CHUNKS["Document Chunking"]
    CHUNKS --> RETRIEVAL
    RETRIEVAL --> EMBEDDINGS["MiniLM Embeddings"]
    EMBEDDINGS --> FAISS["FAISS Vector Index"]
    RETRIEVAL --> OLLAMA

    EVIDENCE --> NLI["MiniLM / CiteCheck NLI"]
    EVIDENCE --> OLLAMA

    ACADEMIC --> ARXIV["arXiv"]
    ACADEMIC --> CROSSREF["Crossref"]

    MEMORY --> SQLITE["SQLite"]
    MEMORY --> EXPORT["JSON / Markdown Exports"]
```

The diagram represents logical subsystem relationships. Academic discovery, evidence assessment and RAG remain separate from the six-agent research workflow.

## Research Agent Architecture

ATLAS implements six specialised agents:

| Agent | Responsibility |
|---|---|
| Planner | Decomposes research objectives into structured tasks |
| Researcher | Produces task-specific research findings |
| Analyst | Examines findings and identifies relationships |
| Critic | Identifies weaknesses and inconsistencies |
| Verifier | Performs internal claim and evidence assessment |
| Synthesizer | Produces consolidated research reports |

Workflow orchestration includes conditional revision, structured state management, execution budgets and checkpoint recovery.

Internal verification does not constitute independent factual verification.

## Application Workspaces

1. Command Centre
2. Research Studio
3. Agent Orchestration
4. Document Library
5. Semantic Retrieval
6. Academic Discovery
7. Evidence Intelligence
8. Research Archive
9. Diagnostics
10. Configuration

## AI Models

| Model | Purpose |
|---|---|
| llama3.2:latest | Primary language model |
| llama3.2:1b | Lightweight language model |
| sentence-transformers/all-MiniLM-L6-v2 | Semantic embeddings |
| cross-encoder/nli-MiniLM2-L6-H768 | Lightweight natural language inference |
| hassanedwan/citecheck-nli-ft-base | Scientific natural language inference |

The NLI models use pinned revisions, local model loading and safetensors weights.

A dedicated NLI model manager switches between approved model profiles while retaining only one active NLI engine per manager instance.

## Evaluation and Benchmarks

### Scientific Evidence Assessment

Evaluation was performed using 338 gold-rationale cases derived from the SciFact development dataset.

| Metric | MiniLM | CiteCheck |
|---|---:|---:|
| Raw accuracy | 30.77% | 85.21% |
| Selective accuracy | 25.94% | 87.23% |
| Prediction coverage | 70.71% | 94.97% |
| Supported-class macro F1 | 0.4665 | 0.8827 |
| Mean inference latency | 90.64 ms | 443.36 ms |

CiteCheck achieved all five predefined scientific screening targets.

These results concern classification of supplied gold evidence rather than end-to-end scientific fact verification. CiteCheck was selected using development-set evaluation and has not undergone independent external validation.

### Synthetic NLI Evaluation

A separate controlled evaluation used 98 synthetic inference cases.

| Metric | CiteCheck |
|---|---:|
| Raw accuracy | 85.71% |
| Selective accuracy | 89.13% |
| Coverage | 93.88% |
| Macro F1 | 0.8536 |

The synthetic evaluation includes logical reasoning, numerical comparisons, uncertainty, contradiction and adversarial evidence cases.

The dataset is not independently annotated. The model remains susceptible to reasoning errors.

### Semantic Retrieval

Evaluation used 20 synthetic passages and 15 manually labelled queries.

| Metric | Top 1 | Top 3 | Top 5 |
|---|---:|---:|---:|
| Precision | 100% | 42.22% | 26.67% |
| Recall | 85.56% | 97.78% | 100% |
| Mean Reciprocal Rank | 1.0000 | 1.0000 | 1.0000 |
| Hit Rate | 100% | 100% | 100% |

Mean query latency: **17.89 ms**

All five predefined retrieval screening targets were achieved.

The retrieval benchmark uses a small, isolated in-memory index and does not establish performance on large document collections or measure complete API latency.

### Reproducibility

Benchmark methodology, evaluation scripts, recorded results and limitations are maintained in the `benchmarks/` directory.

- [NLI benchmark summary](benchmarks/BENCHMARK_SUMMARY.md)
- [Retrieval benchmark summary](benchmarks/RETRIEVAL_SUMMARY.md)

## Engineering Validation

| Validation | Recorded Result |
|---|---|
| Automated regression tests | 2,406 passed |
| Regression execution time | 46.62 seconds |
| Python static security analysis | 27,118 lines scanned |
| Bandit findings | 0 |
| Suppressed Bandit warnings | 0 |
| Python dependency consistency | Passed |
| Python dependency vulnerability audit | No known vulnerabilities in audited packages |
| Frontend dependency audit | 0 reported vulnerabilities |
| ESLint | Passed |
| TypeScript compilation | Passed |
| Frontend production build | Passed |

The CPU-specific PyTorch package was excluded from the Python vulnerability audit because its installed build could not be resolved through PyPI.

These results do not establish comprehensive security, factual accuracy or complete browser interaction coverage.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI, Uvicorn |
| Workflow Orchestration | LangGraph |
| Local Language Models | Ollama, Llama 3.2 |
| Natural Language Inference | Transformers, Sentence Transformers, PyTorch |
| Vector Retrieval | FAISS, NumPy |
| Document Processing | PyMuPDF |
| Persistence | SQLite |
| Validation | Pydantic |
| Testing | Pytest, FastAPI TestClient |
| Security Analysis | Bandit, pip-audit, npm audit |

## Installation

The following instructions target the Windows CMD environment used during development.

### Prerequisites

- Python 3.12
- Git
- Node.js and npm
- Ollama
- Internet access for initial dependency and model downloads
- Sufficient memory and disk space for local AI inference

The application was developed and evaluated on an Intel Core i5-8250U system with 8 GB RAM. Scientific inference can place substantial pressure on available memory.

### 1. Create a Python environment

From the repository root:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

### 2. Install Python dependencies

Install the pinned CPU-specific PyTorch build first:

```cmd
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining project dependencies:

```cmd
python -m pip install -r requirements.txt
python -m pip check
```

The requirements file records the development environment's dependency versions. Fresh-machine installation has not been comprehensively validated.

### 3. Install local language models

Ensure Ollama is running, then execute:

```cmd
ollama pull llama3.2:latest
ollama pull llama3.2:1b
```


### 4. Download embedding and NLI models

The embedding model can be downloaded during initialisation.

Download the approved NLI models using their pinned revisions:

```cmd
hf download cross-encoder/nli-MiniLM2-L6-H768 --revision b95119ce93d3e065de6214e38cd4a97b0f2f2c6d

hf download hassanedwan/citecheck-nli-ft-base --revision cf2566668b5d6535252a6663f0ac0324700c074e
```

The model registry in `evidence/nli_registry.py` defines approved model names and revisions.

Model downloads require internet access. Model weights are not distributed as part of this repository.

### 5. Start the backend

Open a terminal from the repository root:

```cmd
.venv\Scripts\activate
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8001
```

### 6. Start the frontend

Open a separate terminal:

```cmd
cd frontend
npm ci
npm run dev
```

### Application URLs

| Interface | Address |
|---|---|
| Research Dashboard | http://127.0.0.1:5173 |
| Backend API | http://127.0.0.1:8001 |
| Interactive API Documentation | http://127.0.0.1:8001/docs |
| OpenAPI Specification | http://127.0.0.1:8001/openapi.json |

The application is intended for localhost use.

## Project Structure

```text
atlas-ai/
├── agents/          # Specialised research agents
├── backend/         # FastAPI routes and services
├── benchmarks/      # Evaluation scripts and results
├── core/            # Configuration and LLM engine
├── documents/       # Document processing and registry
├── evidence/        # Evidence ranking and NLI
├── frontend/        # React and TypeScript application
├── memory/          # Persistent research storage
├── prompts/         # Research prompt definitions
├── research/        # Academic provider integrations
├── retrieval/       # Embeddings, FAISS and RAG
├── tests/           # Automated regression suite
├── workflows/       # LangGraph orchestration
├── main.py
├── requirements.txt
└── README.md
```

## Running Tests

Backend regression suite:

```cmd
python -m pytest -q
```

Frontend validation:

```cmd
cd frontend
npm run lint
npm run build
```

Controlled retrieval benchmark, with the embedding model already cached:

```cmd
set HF_HUB_OFFLINE=1
python -m benchmarks.retrieval_benchmark
set HF_HUB_OFFLINE=
```

## Security and Privacy

ATLAS incorporates several defensive engineering controls:

- Request-body size limits and request-reading timeouts.
- Concurrency limits for computationally expensive operations.
- Browser-origin and trusted-host validation.
- Security response headers.
- Parameterised database operations.
- Restricted external academic provider endpoints.
- Hardened XML parsing.
- Structured prompt validation.
- Treatment of retrieved evidence as untrusted input.
- Approved and revision-pinned NLI model loading.
- Explicit confirmation for external searches and destructive operations.

Language model inference runs locally through Ollama. NLI inference runs locally through approved transformer models.

External academic searches transmit submitted queries to selected providers. Initial model downloads require external connectivity.

Local documents, databases, vector archives and research exports are not encrypted.

User confirmation is not authentication. ATLAS does not implement production-grade authentication, authorisation or complete prompt-injection protection.

Do not expose the development backend directly to untrusted networks.

## Resource Management

ATLAS uses lazy model loading and a dedicated NLI model lifecycle manager.

Ollama generation requests specify a 60-second idle model retention policy.

The embedding engine supports explicit release of its cached model reference. Automatic embedding unloading is not enabled.

Actual memory savings have not been quantitatively established.

## Known Limitations

- Research outputs are not independently fact-checked.
- Scientific benchmark results are development-set screening results.
- Retrieval evaluation uses a small synthetic dataset.
- Citation matching does not guarantee factual entailment.
- Evidence classification remains susceptible to logical and numerical errors.
- Embedding model revisions are not pinned.
- OCR and specialised table extraction are not implemented.
- Document changes require index rebuilding.
- Comprehensive automated browser interaction testing remains pending.
- Fresh-machine installation and production deployment remain unverified.
- Local storage is not encrypted.
- Scientific inference may be slow on memory-constrained hardware.

ATLAS is an experimental research engineering platform, not an authoritative scientific verification system.

## Development Milestones

| Version | Milestone | Passing Tests |
|---|---|---:|
| v0.1 | Core AI foundation | — |
| v0.2 | Multi-agent intelligence and recovery | 814 |
| v0.3 | Document intelligence | 886 |
| v0.4 | Retrieval-augmented generation | 1,014 |
| v0.5 | External research engine | 1,165 |
| v0.6 | Evidence and citation assessment | 1,276 |
| v0.7 | Persistent research memory | 1,397 |
| v0.8 | Full-stack research dashboard | 1,564 |
| v1.0 | Security, scientific evaluation and release preparation | 2,406 |

## Acknowledgements

ATLAS builds upon open-source software, pretrained models and publicly available research resources, including:

- Ollama and Meta Llama
- Hugging Face
- Sentence Transformers
- LangGraph
- FAISS
- FastAPI
- React
- Allen Institute for AI — SciFact
- CiteCheck NLI model contributors
- arXiv and Crossref

Third-party models, datasets and dependencies remain subject to their respective licences and usage terms.

---

**ATLAS AI v1.0.0 — Autonomous Research Intelligence Platform**

Local-first AI. Structured research. Traceable evidence.