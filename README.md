
# ATLAS AI

### Autonomous Research Intelligence Platform

![Version](https://img.shields.io/badge/version-0.3.0-blue)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-886%20passed-brightgreen)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-orange)
![Inference](https://img.shields.io/badge/inference-local-purple)
![Documents](https://img.shields.io/badge/documents-PDF%20%7C%20TXT%20%7C%20MD-blue)
![Status](https://img.shields.io/badge/status-active%20development-orange)

## Overview

ATLAS AI is a local-first, multi-agent research intelligence
platform designed to coordinate specialised AI agents,
process research documents, evaluate analytical findings,
manage research workflows, and generate structured
research reports.

The platform combines local large language models,
graph-based workflow orchestration, strict schema validation,
persistent checkpoints, selective failure recovery, and
a deterministic document intelligence pipeline.

ATLAS is being developed as an end-to-end AI engineering
project exploring agentic AI, retrieval-augmented generation,
document intelligence, evidence verification, and
resource-efficient inference.

## Key Features

### Multi-Agent Intelligence

- Six specialised AI research agents.
- LangGraph-based workflow orchestration.
- Automatic research objective decomposition.
- Conditional analytical revision loops.
- Structured research report generation.
- Pydantic-based schema validation.
- Execution and revision budget enforcement.
- Model-aware synthesis optimisation.
- Deterministic report construction.
- Local inference through Ollama.

### Workflow Reliability

- Optional persistent workflow checkpoints.
- Selective recovery of failed workflow stages.
- Atomic JSON checkpoint storage.
- Detailed exception diagnostics.
- Real-time agent execution progress.
- Token consumption and latency monitoring.
- Saved research report restoration.

### Document Intelligence

- PDF, TXT and Markdown document ingestion.
- Document format, size and content validation.
- PDF title and author metadata extraction.
- Page-aware text extraction.
- Unicode text normalisation.
- SHA-256 document fingerprinting.
- Deterministic overlapping text chunking.
- Page-level and character-level source traceability.
- Persistent local document registry.
- Exact-content duplicate detection.
- Document inspection and deletion.
- Registry consistency validation.
- 886 passing automated tests across the platform.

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

### Document Intelligence Architecture

```mermaid
flowchart TD
    PDF[PDF Documents] --> VAL[Document Validator]
    TXT[Text Documents] --> VAL
    MD[Markdown Documents] --> VAL

    VAL --> EXT[Document Extractor]
    EXT --> META[Metadata Extraction]
    EXT --> CLEAN[Text Normalisation]
    EXT --> HASH[SHA-256 Fingerprinting]

    CLEAN --> PAGE[Page-Aware Text]
    PAGE --> CHUNK[Overlapping Text Chunking]

    META --> REG[Document Registry]
    HASH --> REG
    CHUNK --> REG

    REG --> STORE[Persistent JSON Storage]
    STORE --> CLI[Document Inspection Interface]
    STORE -.-> FUTURE[Future Semantic Retrieval]
```

The research workflow and document intelligence pipeline
currently operate independently.

Semantic retrieval and document-grounded research will
be introduced in a subsequent version.

## Specialised Research Agents

| Agent | Responsibility |
|---|---|
| Planner | Decomposes research objectives into structured tasks |
| Researcher | Generates preliminary findings using local model knowledge |
| Analyst | Identifies analytical insights, patterns and inconsistencies |
| Critic | Evaluates methodological weaknesses and limitations |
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

- Research objectives and plans.
- Completed research results.
- Analytical and critical assessments.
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

## Document Intelligence

Version 0.3 introduces a deterministic document processing
pipeline that operates independently of language model
inference.

### Supported Document Formats

| Format | Extension | Extraction Method |
|---|---|---|
| Portable Document Format | .pdf | PyMuPDF |
| Plain text | .txt | UTF-8 |
| Markdown | .md | UTF-8 |

### Document Processing Configuration

| Parameter | Value |
|---|---|
| Maximum document size | 20 MB |
| Maximum PDF pages | 200 |
| Maximum extracted characters | 5,000,000 |
| Default chunk size | 500 characters |
| Target chunk overlap | 75 characters |
| Document fingerprint | SHA-256 |
| Registry storage | Local JSON |
| OCR support | Not available |

### Document Validation

The document validator checks:

- File existence and accessibility.
- Supported file extensions.
- Empty files.
- Maximum file size.
- PDF file signatures.
- Unexpected binary content.

The extraction engine additionally handles:

- Invalid UTF-8 text.
- Password-protected PDFs.
- Excessive PDF page counts.
- Documents without extractable text.
- Extraction character limits.

### Text Extraction and Normalisation

PDF text is extracted with page-level provenance.

Text and Markdown documents are represented as a
single logical page.

Extracted content undergoes Unicode NFC normalisation,
line-ending standardisation, null-character removal,
and whitespace cleanup.

PDF pages without extractable text generate warnings.
Documents containing no usable text are rejected.

### Document Fingerprinting

Each document receives a SHA-256 identifier derived
from its original file bytes.

Documents with identical binary content receive the
same identifier, even when their filenames differ.

Duplicate detection is based on exact file content,
not semantic similarity.

### Overlapping Text Chunking

Documents are divided into text chunks using configurable
chunk sizes and overlapping context.

The chunker attempts to preserve natural boundaries,
including paragraphs, sentences and words.

Each chunk contains:

- Unique deterministic chunk identifier.
- Parent document identifier.
- Original filename.
- Page number.
- Sequential chunk index.
- Extracted text.
- Starting character offset.
- Ending character offset.
- Character count.
- Word count.

Character offsets refer to the normalised extracted
page text rather than original PDF byte positions.

Chunk statistics include overlapping content.

### Persistent Document Registry

Imported documents are stored inside:

```text
data/documents/
```

Each registered document contains its metadata,
extracted pages and generated chunks.

Registry writes use temporary files and atomic
replacement.

Stored records are validated during restoration,
including:

- Registry version.
- Document identifier consistency.
- Page numbering.
- Text character and word counts.
- Chunk identifier uniqueness.
- Chunk source references.
- Character offset validity.
- Chunk text consistency.
- Chunk fingerprint consistency.

Document deletion removes the registered JSON record
without deleting the original source file.

The registry is designed for local, single-user operation.
Concurrent document imports are not supported.

## Performance Case Studies

### Multi-Agent Workflow Recovery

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
| Upstream invocations repeated | N/A | 0 |

Observed results:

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

### Document Extraction

The document intelligence pipeline was validated using
locally generated PDF, TXT and Markdown documents.

| Metric | Sample PDF | Sample TXT |
|---|---:|---:|
| Original file size | 1,351 bytes | 103 bytes |
| Pages | 2 | 1 |
| Extracted words | 6 | 11 |
| Extraction duration | 0.0267 s | 0.0081 s |
| LLM inference required | No | No |
| Extraction result | Successful | Successful |

These observations are from individual small sample
documents, not controlled large-document benchmarks.

Actual performance depends on document size, structure,
content complexity and available hardware.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core application development |
| Ollama | Local language model inference |
| Llama 3.2 | Language model generation |
| LangGraph | Multi-agent workflow orchestration |
| Pydantic | Structured data and schema validation |
| PyMuPDF | PDF text and metadata extraction |
| SHA-256 | Document and chunk fingerprinting |
| JSON | Persistent checkpoints and document storage |
| Pytest | Automated testing |
| Git | Version control |

## Installation

### Prerequisites

- Python 3.12
- Git
- Ollama for AI research features
- Approximately 8 GB RAM for the tested configuration

Additional memory and faster hardware are recommended
for larger models and complex research workflows.

### Create a Virtual Environment

Windows Command Prompt:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

### Install Dependencies

```cmd
python -m pip install -r requirements.txt
```

### Prepare Local Language Models

```cmd
ollama pull llama3.2:latest
ollama pull llama3.2:1b
```

### Launch ATLAS

```cmd
python main.py
```

Ensure the local Ollama service is running for AI research.

Document processing does not require language model
inference.

## Available Commands

### System Commands

| Command | Description |
|---|---|
| /help | Display available commands |
| /health | Check local AI service |
| /model | Display the active model |
| /model primary | Select the primary model |
| /model light | Select the lightweight model |
| /about | Display application information |
| /exit | Exit ATLAS |

### Research Commands

| Command | Description |
|---|---|
| /research | Generate a structured answer |
| /atlas | Start multi-agent research |
| /graph | Display the research workflow graph |
| /checkpoints | List saved research workflows |
| /resume | Restore a saved research workflow |

### Document Commands

| Command | Description |
|---|---|
| /import | Import a PDF, TXT or Markdown document |
| /documents | List imported documents |
| /document | Inspect document metadata, text and chunks |
| /delete | Remove a registered document |

## Example Usage

### Multi-Agent Research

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

### Import a Research Document

Start document import:

```text
/import
```

Provide the source file path:

```text
Enter document path: data/sample_research.txt
Import and store this document? [y/N]: y
```

The document is validated, extracted, fingerprinted,
chunked and registered locally.

List imported documents:

```text
/documents
```

Inspect a document:

```text
/document
```

Select a document using its number or unique ID.

Available inspection options:

```text
1. Preview extracted text
2. Preview document chunks
3. Return to main menu
```

Chunk previews display source page numbers, character
offsets, unique identifiers and extracted text.

### Delete a Registered Document

```text
/delete
```

Select the document and confirm deletion.

The original document file remains unchanged.

## Automated Testing

ATLAS AI uses automated regression testing to validate
its core application, research agents, workflow
orchestration and document processing pipeline.

Run the complete test suite:

```cmd
python -m pytest tests -q
```

Latest observed regression result during v0.3 development:

```text
886 passed in 11.23s
```

### Test Growth

| Milestone | Passing Tests |
|---|---:|
| v0.2 | 814 |
| v0.3 | 886 |

Version 0.3 introduces 72 additional automated tests.

### Research Testing Scope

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

### Document Testing Scope

- PDF, TXT and Markdown extraction.
- Document fingerprinting.
- Invalid document rejection.
- Invalid UTF-8 rejection.
- Chunk configuration validation.
- Deterministic chunk generation.
- Chunk size enforcement.
- Source offset consistency.
- Text coverage.
- Overlapping context.
- Duplicate document detection.
- Document registry persistence.
- Registry corruption handling.
- Modified chunk rejection.
- Document import and listing.
- Document selection and inspection.
- Document deletion and cancellation.
- Original file preservation.

Research tests primarily use mocked language model
responses to provide fast and repeatable validation.

Document tests use automatically generated temporary
files and do not require LLM inference.

Live inference, workflow recovery and document CLI
integration have been tested separately.

### Standalone Document Validation

```cmd
python -m tests.live_document_mock
```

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
|   |-- checkpoints/       # Generated locally
|   `-- documents/         # Generated locally
|-- docs/
|-- documents/
|   |-- __init__.py
|   |-- schemas.py
|   |-- validator.py
|   |-- extractor.py
|   |-- chunker.py
|   |-- registry.py
|   `-- cli.py
|-- memory/
|-- prompts/
|-- reports/
|-- retrieval/
|-- tests/
|   |-- live_document_mock.py
|   |-- test_document_processing.py
|   |-- test_document_cli.py
|   `-- Other automated tests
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

Document imports require user confirmation before
extracted content is stored locally.

Checkpoint and document registry files contain
unencrypted research data.

These files should not be treated as secure storage
for sensitive information.

Local research documents, checkpoint files, generated
reports, environment files and database files are
excluded from Git by default.

ATLAS currently does not perform external research
retrieval or autonomous command execution.

Registry consistency checks are intended to detect
invalid or inconsistent stored records, not provide
cryptographic authentication against malicious changes.

## Known Limitations

### Research Limitations

- Research findings remain independently unverified.
- External evidence retrieval is not implemented.
- Retrieval-augmented generation is not implemented.
- Imported documents are not yet used by research agents.
- Schema validation does not guarantee factual accuracy.
- Internal quality scores are heuristic assessments.
- Small language models may produce generic findings.
- Inference latency depends on available hardware.

### Document Limitations

- OCR is not implemented.
- Scanned PDFs may contain no extractable text.
- Password-protected PDFs are not supported.
- Non-UTF-8 text documents are not supported.
- Complex PDF layouts may affect extraction order.
- Dedicated table and image extraction is not implemented.
- Duplicate detection is based on exact file content.
- Local document storage is not encrypted.
- Concurrent document registry operations are unsupported.
- Registry listing loads and validates stored records.
- Chunking uses character counts rather than token counts.
- Chunk overlap varies with natural text boundaries.

### System Limitations

- Checkpoints operate at graph-node boundaries.
- Individual research-task recovery is not implemented.
- Concurrent workflow recovery is not supported.
- Input context budgeting requires further optimisation.
- Compact synthesis requires broader live evaluation.
- Fresh-machine installation remains unverified.

## Development Roadmap

- [x] v0.1 - Core AI foundation
- [x] v0.2 - Multi-agent intelligence and workflow recovery
- [x] v0.3 - Document intelligence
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

Version 0.3 establishes a document intelligence foundation
alongside the existing multi-agent research architecture,
fault-tolerant workflow execution, and model-aware synthesis.

The next development milestone introduces CPU-based text
embeddings, vector indexing, semantic similarity search,
and retrieval-augmented generation with traceable
document references.
