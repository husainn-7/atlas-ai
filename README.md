
# ATLAS AI

### Autonomous Research Intelligence Platform

![Version](https://img.shields.io/badge/version-0.8.0-blue)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-1397%20passed-brightgreen)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-orange)
![Inference](https://img.shields.io/badge/inference-local-purple)
![Documents](https://img.shields.io/badge/documents-PDF%20%7C%20TXT%20%7C%20MD-blue)
![RAG](https://img.shields.io/badge/RAG-FAISS-green)
![Embeddings](https://img.shields.io/badge/embeddings-MiniLM-purple)
![Research](https://img.shields.io/badge/research-arXiv%20%7C%20Crossref-blue)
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
a deterministic document intelligence pipeline,
semantic retrieval and document-grounded generation.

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
### Retrieval-Augmented Generation

- CPU-based Sentence Transformer embeddings.
- MiniLM 384-dimensional vector representations.
- Lazy embedding model loading.
- Batch embedding generation.
- FAISS IndexFlatIP similarity search.
- Persistent NumPy vector archives.
- Exact cosine similarity ranking.
- Relevance-based passage filtering.
- Persistent index restoration.
- Stale-index detection.
- Bounded evidence context construction.
- Redundant passage filtering.
- Structured document-grounded generation.
- Claim-level source references.
- Citation identifier validation.
- Insufficient evidence abstention.
- Conditional language model inference avoidance.
- 1,276 passing automated tests across the platform.

### External Research Intelligence

- Academic research discovery through arXiv and Crossref.
- Unified academic source schemas.
- DOI and arXiv identifier normalisation.
- Author, abstract and publication metadata extraction.
- Provider-specific request rate limiting.
- Controlled retries and network error handling.
- HTTPS endpoint restrictions.
- Bounded HTTP response sizes.
- Cross-provider source deduplication.
- Partial provider failure handling.
- Explicit external search confirmation.
- Research search performance monitoring.

### Evidence and Citation Verification

- Unified local and academic evidence collection.
- Semantic evidence relevance ranking.
- Structured claim support assessment.
- Supporting and contradicting evidence classification.
- Exact evidence quotation validation.
- Persistent source identifiers within assessment reports.
- Numbered document and academic citations.
- Insufficient evidence abstention.
- Conditional language model inference.
- Explicit external search confirmation.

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
    STORE --> RET[Semantic Retrieval]
```

The standalone RAG pipeline now connects document
intelligence to semantic retrieval and grounded generation.

The six-agent research workflow remains independent
of the retrieval pipeline in this version.

### Retrieval-Augmented Generation Architecture

```mermaid
flowchart TD
    DOC[Document Registry] --> CH[Document Chunks]
    CH --> EMB[MiniLM Embedding Engine]
    EMB --> IDX[FAISS IndexFlatIP]
    IDX --> SAVE[Persistent NumPy Archive]

    Q[Research Question] --> QE[Query Embedding]
    QE --> SEARCH[Cosine Similarity Search]
    IDX --> SEARCH

    SEARCH --> FILTER[Relevance Filtering]
    FILTER --> CTX[Bounded Evidence Context]
    CTX --> CHECK{Evidence Available?}

    CHECK -->|No| ABSTAIN[Insufficient Evidence]
    CHECK -->|Yes| LLM[Local Llama Generation]

    LLM --> SCHEMA[Structured Output Validation]
    SCHEMA --> CITE[Citation Identifier Validation]
    CITE --> ANSWER[Document-Grounded Answer]
```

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

## Retrieval-Augmented Generation

Version 0.4 introduces semantic document retrieval
and standalone document-grounded answer generation.

### Embedding Engine

ATLAS uses the pretrained all-MiniLM-L6-v2 Sentence
Transformer model to convert document passages and
research questions into dense vector representations.

The embedding engine supports:

- CPU-based computation.
- Lazy model initialisation.
- Batch embedding generation.
- Float32 vector representations.
- Shape and dimensional validation.
- Non-finite value rejection.
- L2 vector normalisation.

The embedding model may require an initial download
from Hugging Face. Subsequent executions can reuse
the local model cache.

### Retrieval Configuration

| Parameter | Value |
|---|---|
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Embedding device | CPU |
| Embedding dimensions | 384 |
| Default embedding batch size | 16 |
| Vector index | FAISS IndexFlatIP |
| Similarity metric | Cosine similarity |
| Default retrieval count | 5 |
| Default CLI relevance threshold | 0.25 |
| Maximum indexed chunks | 25,000 |
| Maximum vector archive size | 128 MiB |
| Default RAG context budget | 2,500 characters |
| Default maximum evidence passages | 5 |
| Maximum RAG question length | 1,000 characters |
| RAG output token budget | 384 |

Similarity thresholds are initial engineering
heuristics rather than calibrated confidence scores.

### Persistent Vector Storage

Vectors and associated source metadata are stored
locally in:

```text
data/atlas_vectors.npz
```

The persistent archive contains:

- Normalised embedding vectors.
- Embedding model identity.
- Embedding dimensions.
- Registry format version.
- Document chunk metadata.
- Original source passage text.

FAISS indexes are reconstructed from the stored
vectors when the archive is restored.

NumPy archive loading disables pickle deserialisation.

Temporary files and atomic replacement reduce the
risk of incomplete archive writes.

### Index Consistency

ATLAS compares indexed chunks against the current
document registry before semantic retrieval.

Document imports and deletions can invalidate
the existing index.

Stale indexes are rejected until rebuilt using
the /index command.

The current implementation performs full index
rebuilding rather than incremental updates.

### Evidence Context Construction

Retrieved passages are ranked by cosine similarity.

The context builder applies:

- Minimum similarity filtering.
- Maximum passage limits.
- Character-based context budgeting.
- Redundant passage detection.
- Deterministic source identifier assignment.

Each selected passage receives a short identifier,
such as S1 or S2, while retaining its original
document and chunk references.

### Grounded Generation

The local language model receives the research question
and selected evidence passages.

It generates a structured claims list and limitations.

Each generated claim must reference at least one
available evidence identifier.

Answerability is derived deterministically from
the presence of validated claims rather than
a separate model-generated boolean field.

This design removes a redundant generation decision
that caused contradictory output during live testing
with the lightweight 1B model.

### Citation Validation

Generated citations are checked against the available
evidence context.

Unknown and duplicate citation identifiers are rejected.

Citations preserve:

- Source filename.
- Original document identifier.
- Chunk identifier.
- Page number.
- Character offsets.
- Retrieved passage text.
- Semantic similarity score.

Citation validation establishes reference consistency,
not logical entailment or independent factual accuracy.

### Insufficient Evidence Handling

If no relevant evidence survives context construction,
ATLAS returns an insufficient evidence response
without invoking the language model.

The language model can also abstain by generating
an empty claims list.

This mechanism avoids unnecessary inference for
questions that cannot be supported by the available
document collection.

## External Research Intelligence

Version 0.5 introduces direct academic research
discovery using external scholarly APIs.

### Research Providers

| Provider | Capabilities |
|---|---|
| arXiv | Preprints, abstracts, authors and subject categories |
| Crossref | DOI records, publication metadata and citation counts |

Both providers operate independently of language
model inference.

### Research Architecture

```mermaid
flowchart TD
    Q[Research Query] --> C[User Confirmation]
    C --> H[Research HTTP Client]
    H --> A[arXiv Provider]
    H --> B[Crossref Provider]
    A --> N[Metadata Normalisation]
    B --> N
    N --> D[Identifier Deduplication]
    D --> R[Unified Academic Results]
    R --> CLI[Research CLI]
```

### Network Configuration

| Parameter | Value |
|---|---|
| HTTP timeout | 20 seconds |
| Maximum request attempts | 3 |
| Maximum response size | 5 MiB |
| arXiv request interval | 3.1 seconds |
| Crossref request interval | 1.1 seconds |
| Default results per provider | 5 |
| Maximum results per provider | 20 |
| HTTP redirects | Disabled |
| Automatic PDF downloads | Disabled |

The networking layer uses Python's standard urllib
library and fixed provider endpoints.

Network requests are serialised per provider within
the running Python process.

Retry handling supports exponential backoff and
Retry-After response headers.

### Academic Source Normalisation

Retrieved records are converted into a common
structured source representation containing:

- Deterministic SHA-256 source identifier.
- Original provider and provider identifier.
- Research title and author information.
- Abstract, when available.
- Publication date and venue.
- DOI and arXiv identifiers.
- Source and PDF URLs.
- Citation count, when available.
- Retrieval timestamp.

Missing metadata is represented explicitly rather
than generated by a language model.

### Source Deduplication

Duplicate records are identified using source
identifiers, normalised DOIs and base arXiv identifiers.

Connected identifier groups are consolidated.

The most complete metadata record is retained,
while original provider results remain available.

Metadata completeness is not a scientific
credibility or research quality score.

### Provider Failure Handling

The unified research engine distinguishes between:

- Successful searches across all selected providers.
- Partial success when one provider fails.
- Complete failure when no provider succeeds.

Individual provider diagnostics are preserved.

### External Search Policy

External research requires explicit confirmation.

Only the submitted query and required API request
parameters are transmitted to the selected providers.

Imported documents are not automatically transmitted.

Full-text paper downloads, autonomous agent searches
and automatic academic evidence integration remain
disabled or unimplemented in this version.

## Evidence and Citation Verification

Version 0.6 connects local document retrieval and
external academic discovery through a unified
evidence assessment pipeline.

### Evidence Architecture

```mermaid
flowchart TD
    Q[Research Claim] --> C[Evidence Collector]
    C --> L[Local Semantic Retrieval]
    C --> A[Academic Research APIs]
    L --> U[Unified Evidence Collection]
    A --> U
    U --> R[Semantic Evidence Ranking]
    R --> F{Eligible Evidence?}
    F -->|No| I[Insufficient Evidence]
    F -->|Yes| M[Local Language Model]
    M --> V[Quotation and Reference Validation]
    V --> S[Claim Assessment]
    S --> B[Numbered Citations]
    B --> O[Evidence Assessment Report]
    I --> O
```

### Evidence Types

| Type | Description |
|---|---|
| Document passage | Extracted text with page and character offsets |
| Academic abstract | Research summary supplied by an academic provider |
| Bibliographic metadata | Publication identity and descriptive information |

Bibliographic metadata alone is excluded from
scientific claim support assessment.

### Evidence Collection

Local and academic adapters convert retrieved
records into common validated evidence schemas.

Document provenance preserves document identifiers,
chunk identifiers, filenames, page numbers and
normalised character offsets.

Academic provenance preserves provider identifiers,
authors, publication years, DOIs and source URLs.

External collection requires explicit confirmation.

### Semantic Evidence Ranking

Evidence records are ranked using MiniLM embeddings
and cosine similarity.

The ranker excludes bibliographic metadata and
applies a configurable relevance threshold.

Similarity indicates semantic relevance rather
than factual accuracy or logical entailment.

### Claim Assessment Configuration

| Parameter | Value |
|---|---|
| Default minimum relevance score | 0.25 |
| Maximum evidence excerpts per claim | 3 |
| Maximum excerpt length | 700 characters |
| Maximum claim length | 1,000 characters |
| Maximum claims per engine assessment | 10 |
| Structured generation token budget | 384 |
| CLI claims per assessment | 1 |

### Assessment Outcomes

| Status | Meaning |
|---|---|
| supported | Selected evidence provisionally supports the claim |
| partially_supported | Supporting and contradicting judgments coexist |
| contradicted | Selected evidence provisionally contradicts the claim |
| insufficient_evidence | No eligible or conclusive evidence |
| unassessed | Assessment failed generation or validation |

All classifications remain model-generated
judgments rather than independently verified facts.

### Quotation Validation

Supporting and contradicting judgments require
exact quotations from supplied evidence excerpts.

ATLAS validates:

- Evidence identifier existence.
- Duplicate judgment rejection.
- Complete judgment coverage.
- Exact quotation matching.
- Supporting and contradicting reference consistency.
- Quotation classification consistency.

Validated quotations are retained in the
assessment report.

Exact quotation matching does not establish
that the model interpreted the evidence correctly.

### Citation Construction

Numbered references preserve local document
provenance and academic source metadata.

Repeated evidence references reuse their
assigned citation numbers within a report.

The citation format is an internal numbered
reference format rather than formal APA or IEEE.

### Conditional Inference

When no eligible evidence passes the relevance
filter, claim assessment returns insufficient
evidence without invoking the language model.

Missing evidence does not establish that
a claim is false.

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

### Live Semantic Retrieval

A four-document collection containing cybersecurity,
machine learning, cooking and sports passages was
indexed using the MiniLM embedding model.

Research query:

> How can AI detect cybersecurity threats?

| Rank | Source | Cosine Similarity |
|---:|---|---:|
| 1 | cybersecurity.txt | 0.6613 |
| 2 | machine_learning.txt | 0.4830 |
| 3 | cooking.txt | 0.0654 |
| 4 | sports.txt | -0.0591 |

Both relevant cybersecurity passages ranked above
the unrelated documents.

The live retrieval test also validated:

- FAISS index construction.
- Persistent vector storage.
- Source traceability.
- Index restoration.
- Stale-index detection.
- Index rebuilding.
- Deleted-document exclusion.

Four 384-dimensional Float32 vectors required
6,144 bytes of raw vector storage.

Observed index construction duration was 14.3035 seconds,
including initial embedding model loading.

A separate warm semantic search against a single
indexed document completed in 0.1154 seconds.

### Live RAG Generation

The complete RAG pipeline was demonstrated using
Llama 3.2 1B on the local CPU-based environment.

Research question:

> How can artificial intelligence support cybersecurity?

Generated answer:

> Artificial intelligence can support cybersecurity
> through anomaly detection and pattern recognition. [S1]

The cited source was sample_research.txt, page 1,
with character offsets 0:100.

The generated claim matched the retrieved source passage.

### Grounded Generation and Abstention

An unrelated cooking question was subsequently
submitted against the same cybersecurity document
collection.

| Metric | Relevant Question | Unrelated Question |
|---|---:|---:|
| Retrieved passages | 1 | 0 |
| Context characters | 177 | 0 |
| LLM generation performed | Yes | No |
| Prompt tokens | 322 | 0 |
| Completion tokens | 46 | 0 |
| Total latency | 61.8050 s | 0.1141 s |
| Status | document_grounded | insufficient_evidence |

The relevant source received a cosine similarity
score of 0.7959.

The unrelated question was rejected without
language model inference or token consumption.

These results demonstrate functional end-to-end
behaviour on a small document collection.

They are not comprehensive retrieval accuracy,
factual correctness or hardware performance benchmarks.

### Live Academic Research Discovery

A live external search was conducted on
26 November 2026 using both research providers.

Research query:

> network intrusion detection

| Metric | arXiv | Crossref |
|---|---:|---:|
| Requested results | 3 | 3 |
| Retrieved records | 3 | 3 |
| Search duration | 1.9249 s | 1.1897 s |
| Provider status | Successful | Successful |

Unified search results:

- Six unique academic source records.
- Zero duplicate records in this sample.
- Total search duration: 3.1161 seconds.
- Zero language model inference calls.
- Successful extraction of scholarly metadata.
- Missing abstracts and dates handled explicitly.

Example retrieved academic records included:

- Few-Shot Network Intrusion Detection Using Online
  Triplet Mining.
- Real-time Network Intrusion Detection via
  Decision Transformers.
- Network Intrusion Detection Data.

These records were retrieved from external APIs,
rather than generated by a language model.

This demonstration establishes basic API compatibility
and functional academic source discovery.

It does not establish comprehensive retrieval accuracy,
peer-review status, scientific quality or factual
correctness of the retrieved publications.

### Live Evidence Assessment

The evidence assessment pipeline was validated
using Llama 3.2 1B and a local cybersecurity
document on the existing CPU-based environment.

Two claims were evaluated:

1. Artificial intelligence can support cybersecurity
   through anomaly detection and pattern recognition.
2. Chocolate cake requires cocoa powder.

| Metric | Supported Claim | Unrelated Claim |
|---|---:|---:|
| Evidence records | 1 | 0 |
| Collection duration | 30.6165 s | 0.4636 s |
| Assessment duration | 51.8857 s | 0.0002 s |
| Validated quotations | 1 | 0 |
| Supporting citations | 1 | 0 |
| Language model inference | Yes | No |
| Assessment status | supported | insufficient_evidence |

The supported claim retained an exact quotation
from sample_research.txt, page 1, characters 0:100.

The unrelated claim returned insufficient evidence
without language model assessment.

Both live validation scenarios passed.

Total observed validation duration: 84.3903 seconds.

These results demonstrate functional local evidence
assessment, quotation validation, source traceability
and conditional inference avoidance.

They are not comprehensive factual accuracy,
entailment or performance benchmarks.

Combined academic and local assessment has been
tested using mocked components. Broader live
academic assessment remains pending.

## Persistent Research Memory

Version 0.7 introduces SQLite-backed research
persistence with explicit user-controlled saving,
typed restoration and local report exports.

### Supported Research Records

| Record Type | Source Command |
|---|---|
| Structured answer | /research |
| Multi-agent research report | /atlas |
| Academic search results | /papers |
| Document-grounded answer | /rag |
| Evidence assessment | /verify |

### Memory Architecture

```mermaid
flowchart TD
    A[Research Commands] --> B[Validated Research Results]
    B --> C[Temporary Research Session]
    C --> D{Explicit Save Confirmation}
    D -->|No| E[No Database Write]
    D -->|Yes| F[Research Record Codec]
    F --> G[SQLite Repository]
    G --> H[Research History]
    G --> I[Typed Restoration]
    G --> J[JSON and Markdown Export]
    G --> K[Confirmed Record Deletion]
```

### Storage Capabilities

- SQLite-backed persistent research storage.
- Schema version management.
- Transaction-based database operations.
- Unique research record identifiers.
- SHA-256 payload integrity fingerprints.
- Parameterised SQL queries.
- Foreign key enforcement.
- Research titles, tags and timestamps.
- Keyword and record-type filtering.
- Paginated research history.
- Typed research result restoration.
- JSON and Markdown report exports.
- Database statistics and integrity diagnostics.
- Explicit saving, export and deletion confirmation.

### Storage Configuration

| Parameter | Value |
|---|---|
| Database location | memory/atlas.db |
| Database schema version | 1 |
| Maximum payload size | 10 MiB |
| Maximum record title length | 250 characters |
| Maximum query length | 4,000 characters |
| Maximum tags per record | 10 |
| Default history page size | 20 records |
| Maximum history page size | 100 records |
| Automatic research saving | Disabled |
| Database encryption | Disabled |
| External memory synchronisation | Disabled |

Research records retain their original structured
payloads rather than storing only generated text.

Restoration reconstructs supported Pydantic objects
without repeating language model generation or
external academic API requests.

SHA-256 payload fingerprints help detect inconsistent
stored data but do not establish authenticity.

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
| PyTorch CPU | Local embedding computation |
| Sentence Transformers | Dense semantic embeddings |
| MiniLM | Lightweight pretrained embedding model |
| FAISS CPU | Exact vector similarity search |
| NumPy | Vector operations and persistent archives |
| arXiv API | Academic preprint discovery |
| Crossref REST API | Scholarly publication metadata |
| urllib | Standard-library HTTP networking |
| ElementTree | Atom XML response processing |
| SQLite | Persistent research memory |
| sqlite3 | Standard-library database operations |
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

### CPU-Based PyTorch Installation

For a CPU-only environment, install PyTorch using
the official CPU wheel index before installing
the remaining dependencies.

```cmd
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### Prepare the Embedding Model

The model is loaded automatically on first use.

To initialise its local cache manually:

```cmd
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')"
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

### External Research Commands

| Command | Description |
|---|---|
| /papers | Discover academic research sources |

External academic research requires an internet
connection but does not require Ollama inference.

### Research Memory Commands

| Command | Description |
|---|---|
| /save | Save the latest research result |
| /history | Search and browse saved research |
| /restore | Restore a saved research result |
| /export | Export research as JSON or Markdown |
| /forget | Delete a saved research record |
| /memory | Display database statistics |

Research saving is optional and requires explicit
confirmation.

### Evidence Assessment Commands

| Command | Description |
|---|---|
| /verify | Assess claims against available evidence |

The verification interface supports local documents,
external academic abstracts or combined evidence.

### Semantic Retrieval Commands

| Command | Description |
|---|---|
| /index | Build the persistent semantic document index |
| /search | Search indexed documents using semantic similarity |
| /rag | Generate document-grounded answers with citations |

Semantic search does not require Ollama inference.

At the main command prompt, exit and quit are
also accepted as aliases for /exit.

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

### Semantic Search and RAG

First create a sample document from Windows
Command Prompt:

```cmd
echo Artificial intelligence can support cybersecurity through anomaly detection and pattern recognition. > data\sample_research.txt
```

Launch ATLAS and import the document using /import.

Build the semantic index:

```text
/index
```

Confirm index construction when prompted.

Search the indexed documents:

```text
/search
```

Example query:

```text
How can AI help detect cybersecurity threats?
```

Semantic search returns ranked source passages
without language model generation.

For document-grounded generation, select the
lightweight language model:

```text
/model light
```

Then enter:

```text
/rag
```

Example research question:

```text
How can artificial intelligence support cybersecurity?
```

Confirm generation when prompted.

The resulting response includes supported claims,
source identifiers, evidence passages, limitations
and generation metrics.

Rebuild the semantic index after importing or
deleting registered documents.

### Academic Research Discovery

Launch ATLAS:

```cmd
python main.py
```

Enter the academic research command:

```text
/papers
```

Example configuration:

```text
Enter research query: network intrusion detection
Select provider: 1
Results per provider: 3
Proceed with external search? [y/N]: y
```

Provider selection options:

1. arXiv and Crossref.
2. arXiv only.
3. Crossref only.

ATLAS displays academic titles, authors, abstracts,
publication dates, source identifiers, URLs and
individual provider execution metrics.

The results are not automatically inserted into
the local document registry or research workflow.

### Evidence Assessment

Launch ATLAS:

```cmd
python main.py
```

Select the lightweight language model:

```text
/model light
```

Start evidence assessment:

```text
/verify
```

Enter a claim to assess.

Available evidence sources:

1. Local documents only.
2. External academic sources only.
3. Local and external evidence.

Local assessment requires a current semantic index.

External assessment requires confirmation before
search queries are transmitted to academic APIs.

The resulting report includes claim classifications,
supporting and contradicting references, validated
quotations, limitations and execution metrics.

### Persistent Research Memory

Launch ATLAS:

```cmd
python main.py
```

Generate a supported research result using
/research, /atlas, /papers, /rag or /verify.

Save the latest available result:

```text
/save
```

Provide an optional custom title and comma-separated
tags, then confirm permanent storage.

Browse saved research:

```text
/history
```

History can be filtered by keyword, research
record type and tag.

Copy the unique record identifier to restore
the original research result:

```text
/restore
```

Restoration does not require another model
generation or external research request.

Export a saved research result:

```text
/export
```

Select JSON or Markdown and confirm the export.

Exported files are stored in the reports directory.
Existing exports are not overwritten.

Inspect database statistics:

```text
/memory
```

Delete a saved research record:

```text
/forget
```

Enter the record identifier and confirm deletion.

Deleting a research record does not remove
previous exports, original documents or
workflow checkpoints.


## Full-Stack Research Intelligence Platform

Version 0.8 introduces a unified web-based research
environment built with React, TypeScript and FastAPI.

The existing command-line interface remains available.

### Platform Capabilities

| Component | Implementation |
|---|---|
| Frontend workspaces | 10 |
| REST API operations | 23 |
| Research agents | 6 |
| Automated regression tests | 1,564 |
| Configuration categories | 11 |
| Exposed configuration settings | 87 |
| Local language models | Llama 3.2 1B and 3B |
| Embedding dimensions | 384 |
| Vector retrieval | FAISS |
| Persistent memory | SQLite |
| Academic providers | arXiv and Crossref |

### System Architecture

```mermaid
flowchart TD
    UI[React and TypeScript Frontend]
    API[FastAPI REST API]
    CLI[Command-Line Interface]
    CORE[Research Intelligence Services]

    UI <--> API
    API --> CORE
    CLI --> CORE

    CORE --> AGENTS[Six-Agent Research Workflow]
    CORE --> DOCS[Document Intelligence]
    CORE --> RAG[Semantic Retrieval and RAG]
    CORE --> EVIDENCE[Evidence Assessment]
    CORE --> ACADEMIC[Academic Discovery]
    CORE --> MEMORY[Research Memory]

    AGENTS --> LLM[Local Ollama Inference]
    RAG --> LLM
    EVIDENCE --> LLM

    DOCS --> REGISTRY[Local Document Registry]
    RAG --> EMBEDDINGS[MiniLM Embeddings]
    EMBEDDINGS --> FAISS[FAISS Vector Index]

    MEMORY --> SQLITE[SQLite Database]
    MEMORY --> EXPORTS[JSON and Markdown Exports]

    ACADEMIC --> ARXIV[arXiv API]
    ACADEMIC --> CROSSREF[Crossref API]
```

External academic searches require explicit user
confirmation. The diagram represents logical
component relationships rather than live telemetry.

### Frontend Workspaces

| Workspace | Description |
|---|---|
| Command Centre | Central dashboard with system information, research metrics and workspace navigation |
| Research Studio | Structured research and multi-agent research workflow execution |
| Agent Orchestration | Interactive agent architecture and workflow inspection |
| Document Library | Document import, inspection, deletion and index management |
| Semantic Retrieval | Similarity search and document-grounded generation |
| Academic Discovery | Academic publication search through arXiv and Crossref |
| Evidence Intelligence | Claim assessment, evidence ranking and quotation inspection |
| Research Archive | Searchable persistent research history, restoration and report exports |
| Diagnostics | Backend connectivity, model availability and subsystem diagnostics |
| Configuration | Searchable, read-only backend configuration inspection |

### Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite, CSS |
| Interface icons | Lucide React |
| Backend | Python, FastAPI, Uvicorn |
| Validation | Pydantic |
| Workflow orchestration | LangGraph |
| Local inference | Ollama, Llama 3.2 |
| Embeddings | Sentence Transformers, MiniLM |
| Vector indexing | FAISS |
| Document extraction | PyMuPDF |
| Database | SQLite |
| Academic discovery | arXiv, Crossref |
| Testing | Pytest, FastAPI TestClient |
| Frontend validation | ESLint, TypeScript, Vite |

### Running the Web Application

The following instructions describe the Windows
development environment used during implementation.

Prerequisites:

- Python and the project virtual environment.
- Installed Python dependencies.
- Node.js and npm.
- A locally running Ollama service.
- The required Llama models.
- Internet access for initial model downloads and
  explicitly confirmed academic searches.

Install the configured language models:

```cmd
ollama pull llama3.2:latest
ollama pull llama3.2:1b
```

#### Terminal 1: Frontend

From the project root:

```cmd
cd frontend
npm ci
npm run dev
```

#### Terminal 2: Backend

From the project root:

```cmd
.venv\Scripts\activate
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8001
```

#### Application URLs

| Interface | URL |
|---|---|
| Research dashboard | http://127.0.0.1:5173 |
| Backend API | http://127.0.0.1:8001 |
| Swagger documentation | http://127.0.0.1:8001/docs |
| OpenAPI specification | http://127.0.0.1:8001/openapi.json |

The Vite development server proxies API requests
to the locally running FastAPI backend.

This is a local development configuration, not a
production deployment configuration.

### REST API Reference

#### System and Configuration

| Method | Endpoint |
|---|---|
| GET | `/` |
| GET | `/api/v1/health` |
| GET | `/api/v1/system/info` |
| GET | `/api/v1/system/capabilities` |
| GET | `/api/v1/system/ollama` |
| GET | `/api/v1/system/configuration` |

#### Research

| Method | Endpoint |
|---|---|
| POST | `/api/v1/research/structured` |
| POST | `/api/v1/research/workflow` |
| POST | `/api/v1/research/papers` |

#### Semantic Retrieval

| Method | Endpoint |
|---|---|
| POST | `/api/v1/retrieval/index` |
| POST | `/api/v1/retrieval/search` |
| POST | `/api/v1/retrieval/rag` |

#### Evidence Intelligence

| Method | Endpoint |
|---|---|
| POST | `/api/v1/evidence/assess` |

#### Research Memory

| Method | Endpoint |
|---|---|
| GET | `/api/v1/memory/stats` |
| POST | `/api/v1/memory/save` |
| POST | `/api/v1/memory/history` |
| GET | `/api/v1/memory/records/{record_id}` |
| DELETE | `/api/v1/memory/records/{record_id}` |
| POST | `/api/v1/memory/export` |

#### Document Intelligence

| Method | Endpoint |
|---|---|
| GET | `/api/v1/documents` |
| POST | `/api/v1/documents/import` |
| GET | `/api/v1/documents/{document_id}` |
| DELETE | `/api/v1/documents/{document_id}` |

Interactive request schemas and validation rules
are available through the generated Swagger
documentation.

### Example API Requests

Check backend availability:

```cmd
curl http://127.0.0.1:8001/api/v1/health
```

Retrieve application configuration:

```cmd
curl http://127.0.0.1:8001/api/v1/system/configuration
```

Retrieve research memory statistics:

```cmd
curl http://127.0.0.1:8001/api/v1/memory/stats
```

Search the semantic document index:

```cmd
curl -X POST http://127.0.0.1:8001/api/v1/retrieval/search -H "Content-Type: application/json" -d "{\"query\":\"artificial intelligence in cybersecurity\",\"top_k\":5,\"minimum_score\":0.25}"
```

Semantic retrieval requires a constructed,
current document index.

### Backend Validation

Version 0.8 adds automated tests for:

- REST API registration.
- Request and response validation.
- Structured research execution.
- Research workflow API integration.
- Academic provider integration.
- Retrieval and evidence endpoints.
- Document import and deletion.
- Upload validation and size limits.
- Research persistence and restoration.
- Export conflict handling.
- Confirmation requirements.
- Configuration consistency.
- Read-only configuration enforcement.

Run the complete regression suite:

```cmd
python -m pytest -q
```

Latest recorded complete regression result:

```text
1564 passed in 57.43s
```

Version 0.8 adds 167 tests compared with v0.7,
including 57 configuration-specific tests.

### Frontend Validation

From the frontend directory:

```cmd
npm run lint
npm run build
```

Observed frontend validation:

| Check | Result |
|---|---|
| ESLint errors | 0 |
| ESLint warnings | 0 |
| TypeScript compilation | Passed |
| Production build | Passed |
| Workspace rendering | 10 of 10 |

Automated backend tests and successful frontend
compilation do not establish complete browser
interaction coverage or factual accuracy.

### Frontend Project Structure

```text
frontend/
|-- public/
|   `-- favicon.svg
|-- src/
|   |-- App.tsx
|   |-- App.css
|   |-- index.css
|   |-- main.tsx
|   `-- pages/
|       |-- ResearchStudio.tsx
|       |-- AgentOrchestration.tsx
|       |-- DocumentLibrary.tsx
|       |-- SemanticRetrieval.tsx
|       |-- AcademicDiscovery.tsx
|       |-- EvidenceIntelligence.tsx
|       |-- ResearchArchive.tsx
|       |-- Diagnostics.tsx
|       `-- Configuration.tsx
|-- index.html
|-- package.json
|-- package-lock.json
|-- eslint.config.js
|-- tsconfig.json
`-- vite.config.ts
```

Each dedicated workspace has an associated
stylesheet. The Command Centre is implemented
within the main application shell.

### Backend Project Structure

```text
backend/
|-- api.py
|-- schemas.py
|-- research_routes.py
|-- research_service.py
|-- data_routes.py
|-- data_schemas.py
|-- data_service.py
|-- document_routes.py
|-- memory_routes.py
`-- configuration_routes.py
```

### Web Application Security and Privacy

- Backend services are intended for localhost use.
- Language model inference runs through local Ollama.
- External academic search requires confirmation.
- Persistent research saving requires confirmation.
- Research and document deletion require confirmation.
- Configuration inspection is read-only.
- Document uploads have a configured size limit.
- Existing report exports are protected against
  accidental overwriting.
- Local database and vector files are not encrypted.
- User confirmation is not equivalent to authentication.
- The configured general request-body limit is not
  enforced through global request-size middleware.
- Production authentication, authorisation and
  deployment security remain future work.

Do not expose the development backend directly
to an untrusted network.

### Current Full-Stack Limitations

- Local language model performance depends on
  available CPU, memory and GPU resources.
- Long research workflows may require substantial
  execution time.
- Small language models can misclassify evidence.
- Exact quotations do not establish factual entailment.
- Academic API availability depends on external
  providers and their rate limits.
- Full index rebuilding is required following
  document registry changes.
- Research memory exports are written to the local
  backend reports directory.
- Configuration changes are not supported through
  the browser.
- Workflow checkpoint recovery remains available
  through the command-line interface.
- Comprehensive automated browser testing remains
  pending.
- Fresh-machine installation and production
  deployment have not been comprehensively validated.

### Version 0.8 Development Summary

Version 0.8 integrates the existing research,
document, retrieval, evidence and persistence
subsystems into a unified full-stack application.

The release includes a REST API, ten interactive
workspaces, local model diagnostics, read-only
configuration inspection and expanded automated
regression coverage.

The next milestone focuses on security hardening,
evidence evaluation, performance optimisation
and operational reliability.


## Automated Testing

ATLAS AI uses automated regression testing to validate
its core application, research agents, workflow
orchestration and document processing pipeline.

Run the complete test suite:

```cmd
python -m pytest tests -q
```

Latest observed regression result during v0.8 development:

```text
1564 passed in 57.43s
```

### Test Growth

| Milestone | Passing Tests |
|---|---:|
| v0.2 | 814 |
| v0.3 | 886 |
| v0.4 | 1,014 |
| v0.5 | 1,165 |
| v0.6 | 1,276 |
| v0.7 | 1,397 |
| v0.8 | 1,564 |

Version 0.3 introduced 72 additional automated tests.

Version 0.4 introduced 128 additional automated tests.

Version 0.5 introduced 151 additional automated tests.

Version 0.6 introduced 111 additional automated tests.

Version 0.7 introduces 121 additional automated tests.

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

### Retrieval and RAG Testing Scope

- Embedding input validation.
- Embedding dimensionality.
- Float32 vector validation.
- Vector normalisation.
- Cosine similarity calculation.
- Batch embedding generation.
- FAISS indexing and search.
- Duplicate chunk rejection.
- Persistent vector restoration.
- Corrupted archive handling.
- Model and dimension mismatch rejection.
- Stale-index detection.
- Document source traceability.
- Context budget enforcement.
- Passage relevance filtering.
- Redundant context filtering.
- Citation identifier validation.
- Insufficient evidence abstention.
- Conditional inference avoidance.
- RAG CLI integration.

Automated retrieval tests use deterministic mock
embeddings with actual FAISS indexing operations.

Separate live tests exercise the pretrained MiniLM
embedding model and local Llama generation.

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

### External Research Testing Scope

- Provider endpoint restrictions.
- HTTP response validation.
- Response size enforcement.
- Timeout and retry handling.
- XML declaration restrictions.
- Academic metadata normalisation.
- DOI and arXiv identifier handling.
- Missing metadata handling.
- Provider response parsing.
- Cross-provider source deduplication.
- Partial and complete provider failures.
- Explicit search confirmation.
- Academic search CLI integration.

Automated external research tests use simulated
HTTP and provider responses.

Real arXiv and Crossref API compatibility has
been validated separately through a live search.

### Evidence Assessment Testing Scope

- Unified evidence schema validation.
- Local and academic evidence adapters.
- Evidence collection and deduplication.
- External search confirmation.
- Missing and stale index handling.
- Semantic evidence ranking.
- Invalid embedding rejection.
- Metadata-only evidence exclusion.
- Structured claim assessment.
- Supporting and contradicting classifications.
- Fabricated quotation rejection.
- Unknown and duplicate reference rejection.
- Citation numbering and reference construction.
- Ranking and generation failure handling.
- Insufficient evidence abstention.
- Verification CLI integration.

### Standalone Evidence Validation

```cmd
python -m tests.live_evidence
```

### Persistent Research Memory Testing Scope

- Research record schema validation.
- Timestamp and tag normalisation.
- JSON payload validation.
- Database schema initialisation.
- Unsupported schema version rejection.
- Transaction rollback.
- Foreign key enforcement.
- Persistent record storage.
- Duplicate record rejection.
- Payload fingerprint validation.
- Parameterised SQL operations.
- Research metadata updates.
- Confirmed record deletion.
- Database statistics.
- History keyword and tag filtering.
- Record-type filtering and pagination.
- Typed structured-answer restoration.
- JSON export round trips.
- Markdown report generation.
- Existing export protection.
- Temporary research session management.
- Memory CLI confirmation handling.

Memory tests use temporary databases and
export directories.

The persistence demonstration can be executed
without Ollama inference:

```cmd
python -m tests.live_memory
```

The demonstration uses a controlled structured
research result rather than newly generated
language model output.

Comprehensive end-to-end memory capture testing
across all five research handlers remains pending.

### Standalone Retrieval Validation

```cmd
python -m tests.live_embeddings
python -m tests.live_retrieval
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
|   |-- documents/         # Generated locally
|   `-- atlas_vectors.npz   # Generated locally
|-- docs/
|-- documents/
|   |-- __init__.py
|   |-- schemas.py
|   |-- validator.py
|   |-- extractor.py
|   |-- chunker.py
|   |-- registry.py
|   `-- cli.py
|-- evidence/
|   |-- __init__.py
|   |-- schemas.py
|   |-- adapters.py
|   |-- collector.py
|   |-- ranking.py
|   |-- assessment.py
|   |-- citations.py
|   `-- cli.py
|-- memory/
|   |-- config.py
|   |-- schemas.py
|   |-- database.py
|   |-- repository.py
|   |-- history.py
|   |-- restoration.py
|   |-- exporter.py
|   |-- session.py
|   |-- integration.py
|   |-- cli.py
|   `-- atlas.db          # Generated locally
|-- prompts/
|-- reports/
|-- research/
|   |-- __init__.py
|   |-- config.py
|   |-- schemas.py
|   |-- client.py
|   |-- normalisation.py
|   |-- arxiv.py
|   |-- crossref.py
|   |-- deduplication.py
|   |-- search.py
|   `-- cli.py
|-- retrieval/
|   |-- __init__.py
|   |-- schemas.py
|   |-- embeddings.py
|   |-- vector_store.py
|   |-- search.py
|   |-- rag_schemas.py
|   |-- context.py
|   |-- rag.py
|   `-- cli.py
|-- tests/
|   |-- live_document_mock.py
|   |-- test_document_processing.py
|   |-- test_document_cli.py
|   |-- live_embeddings.py
|   |-- live_retrieval.py
|   |-- test_retrieval.py
|   |-- test_rag.py
|   |-- test_retrieval_cli.py
|   |-- test_research_client.py
|   |-- test_research_providers.py
|   |-- test_academic_search.py
|   |-- test_research_cli.py
|   |-- live_evidence.py
|   |-- test_evidence_collection.py
|   |-- test_evidence_assessment.py
|   |-- test_evidence_citations.py
|   |-- test_research_memory.py
|   |-- test_memory_services.py
|   |-- test_memory_cli.py
|   |-- live_memory.py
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

Checkpoint files, document registry files and vector
archives contain unencrypted research data.

These files should not be treated as secure storage
for sensitive information.

Local research documents, checkpoint files, generated
reports, environment files and database files are
excluded from Git by default.

ATLAS supports explicitly confirmed academic research
queries through arXiv and Crossref.

Submitted queries and required request parameters
are transmitted to selected external providers.

Users should avoid including confidential information
in external research queries.

Imported local documents are not automatically transmitted.

Autonomous command execution and automatic agent
network searches remain disabled.

Embedding model downloads may require an internet
connection to Hugging Face.

Retrieved document content is treated as untrusted
data within RAG prompts.

Prompt instructions mitigate some document-based
instruction injection risks but do not guarantee
complete prompt-injection resistance.

Vector archives may retain copies of deleted document
text until the index is rebuilt or the archive is removed.

Registry consistency checks are intended to detect
invalid or inconsistent stored records, not provide
cryptographic authentication against malicious changes.

### Research Memory Privacy

Research results are temporarily retained in
application memory until replaced or the process exits.

Permanent research storage requires explicit
user confirmation through /save.

The SQLite database and exported reports are
unencrypted local files.

SQLite secure deletion is enabled, but this does
not guarantee forensic erasure from backups,
journals or physical storage devices.

No external memory synchronisation is implemented.

## Known Limitations

### Research Limitations

- Research findings remain independently unverified.
- External academic discovery is implemented as a standalone feature.
- External sources are not yet integrated into research agents.
- RAG currently operates independently of the six-agent workflow.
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

### Retrieval and RAG Limitations

- Citation validation does not establish factual entailment.
- Retrieved documents are not independently fact-checked.
- Similarity thresholds are heuristic and uncalibrated.
- Embedding inputs may be truncated by the model.
- Context budgeting uses characters rather than exact tokens.
- Long or complex questions may reduce retrieval quality.
- FAISS search uses exact similarity computation.
- Full index rebuilding is required after document changes.
- Persistent vector archives are not encrypted.
- Embedding model revisions are not yet pinned.
- Concurrent vector-store operations are unsupported.
- Prompt-injection resistance requires further evaluation.
- Comprehensive retrieval benchmarks remain pending.
- Small language models may abstain incorrectly or generate unsupported claims.

### External Research Limitations

- Retrieved records are not independently fact-checked.
- Full research papers are not automatically downloaded.
- Abstract availability depends on provider metadata.
- Peer-review status is not independently established.
- Citation counts do not establish scientific quality.
- Provider rankings are not globally calibrated.
- arXiv phrase matching may restrict search recall.
- Deduplication depends on explicit source identifiers.
- Network rate limiting is process-local.
- HTTP timeout is not a strict total execution deadline.
- Dynamic provider rate limits are not fully integrated.
- Retrieved academic results can be saved explicitly through research memory.
- Automatic evidence integration remains unimplemented.

### Evidence Assessment Limitations

- Claim assessments are not independent factual verification.
- Exact quotation matching does not establish entailment.
- Evidence ranking uses uncalibrated similarity thresholds.
- Long evidence records may be truncated.
- Academic assessment is primarily abstract-based.
- Only selected evidence excerpts are assessed.
- Small language models may misinterpret evidence.
- Conflicting judgments receive partially_supported status.
- Citation formatting is not formal APA or IEEE.
- Evidence assessment remains separate from the six-agent workflow.
- Comprehensive factual accuracy evaluation remains pending.
- Evidence assessments can be saved explicitly through research memory.

### Research Memory Limitations

- Database contents and exported reports are unencrypted.
- History search uses literal keyword matching.
- Semantic research history search is not implemented.
- SQLite case folding is primarily ASCII-based.
- Restoration depends on research schema compatibility.
- Full cross-version payload migration is not implemented.
- Markdown exports use generic structured formatting.
- Payload fingerprints do not provide cryptographic authentication.
- Deleting records does not delete external copies or exports.
- Resumed workflows are not automatically captured by research memory.
- Comprehensive end-to-end capture testing remains pending.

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
- [x] v0.4 - Retrieval-augmented generation
- [x] v0.5 - External research engine
- [x] v0.6 - Evidence and citation verification
- [x] v0.7 - Persistent research memory
- [x] v0.8 - Full-stack research dashboard
- [ ] v0.9 - Evaluation, security and optimisation
- [ ] v1.0 - Public release


## Development Status

ATLAS AI is an experimental AI engineering project
under active development.

**Current version: 0.8.0**

Version 0.8 introduces a complete local full-stack
research intelligence environment using FastAPI,
React and TypeScript.

The platform combines six-agent research orchestration,
document intelligence, semantic retrieval, academic
discovery, evidence assessment and persistent research
memory through ten frontend workspaces.

The current implementation includes 23 REST API
operations and 1,564 passing automated regression tests.

Research outputs remain independently unverified.
The application is not intended to provide guaranteed
factual conclusions or production-grade security.

The next development milestone, v0.9, focuses on:

- Security hardening.
- Evidence assessment accuracy.
- Natural language inference evaluation.
- Retrieval performance benchmarking.
- Resource optimisation.
- API reliability.
- Frontend interaction testing.
- Installation reproducibility.

Version 1.0 will focus on public release preparation,
installation documentation and portfolio presentation.
