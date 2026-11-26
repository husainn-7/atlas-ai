
import json

from pydantic import ValidationError

from core.config import (
    APP_NAME,
    APP_VERSION,
    APP_DESCRIPTION,
    PRIMARY_MODEL,
    LIGHTWEIGHT_MODEL,
    MAX_RESEARCH_OBJECTIVE_LENGTH,
)

from core.llm import (
    LLMEngine,
    LLMError,
)

from core.schemas import (
    ResearchObjective,
    StructuredAnswer,
)

from workflows.cli import (
    handle_multi_agent_research,
    display_workflow_graph,
)

from workflows.recovery_cli import (
    display_checkpoints,
    handle_resume_workflow,
)

from workflows.executor import WorkflowError
from workflows.checkpoint import CheckpointError

from documents.cli import (
    handle_document_import,
    display_documents,
    handle_document_inspection,
    handle_document_deletion,
)

from documents.validator import DocumentError

from research.cli import handle_paper_search
from evidence.cli import handle_verification

from memory.cli import (
    handle_save,
    handle_history,
    handle_restore,
    handle_export,
    handle_forget,
    handle_memory,
)

from memory.integration import capture_research_result

from retrieval.cli import (
    handle_index_build,
    handle_semantic_search,
    handle_rag_query,
)


# =========================================
# SYSTEM PROMPTS
# =========================================

SYSTEM_PROMPT = """
You are ATLAS, an analytical research assistant.

Your responsibilities are to:

- Provide clear and logically structured explanations.
- Distinguish facts from assumptions.
- Identify uncertainty and limitations.
- Avoid inventing evidence, sources or citations.
- Maintain an objective and professional tone.

This conversation mode does not retrieve external
research sources or internet search results.

Do not claim that information has been independently
verified when it has not.
""".strip()


STRUCTURED_PROMPT = """
You are ATLAS, an analytical research assistant.

Generate a concise structured answer containing:

- A descriptive topic.
- A clear summary.
- Up to five important findings.
- Relevant limitations and uncertainties.

Do not fabricate evidence or citations.

Your response is based on existing model knowledge,
not independently retrieved research sources.
""".strip()


# =========================================
# TERMINAL INTERFACE
# =========================================

def display_banner():

    print()
    print("=" * 64)
    print("                         ATLAS AI")
    print("          AUTONOMOUS RESEARCH INTELLIGENCE PLATFORM")
    print("=" * 64)
    print(f"Version: {APP_VERSION}")
    print(f"Model:   {PRIMARY_MODEL}")
    print("Mode:    Local inference")
    print("=" * 64)
    print()
    print("Type /help to view available commands.")
    print()


def display_help():

    print()
    print("AVAILABLE COMMANDS")
    print("-" * 64)

    print("\nSYSTEM COMMANDS")

    print("/help             Display available commands")
    print("/health           Check local AI service")
    print("/model            Display the active model")
    print("/model primary    Switch to the primary model")
    print("/model light      Switch to the lightweight model")
    print("/about            Display application information")
    print("/exit             Exit ATLAS")

    print("\nRESEARCH COMMANDS")

    print("/research         Generate a structured answer")
    print("/atlas            Start multi-agent research")
    print("/graph            Display research workflow graph")
    print("/checkpoints      List saved research workflows")
    print("/resume           Resume a saved workflow")

    print("\nDOCUMENT COMMANDS")

    print("/import           Import PDF, TXT or Markdown")
    print("/documents        List imported documents")
    print("/document         Inspect document content and chunks")
    print("/delete           Delete a registered document")

    print("\nEXTERNAL RESEARCH COMMANDS")

    print("/papers           Discover academic research sources")

    print("\nRESEARCH MEMORY COMMANDS")

    print("/save             Save the latest research result")
    print("/history          Search saved research")
    print("/restore          Restore a saved research result")
    print("/export           Export saved research")
    print("/forget           Delete a saved research record")
    print("/memory           Display research memory statistics")

    print("\nEVIDENCE ASSESSMENT COMMANDS")

    print("/verify           Assess claims against available evidence")

    print("\nSEMANTIC RETRIEVAL COMMANDS")

    print("/index            Build the semantic document index")
    print("/search           Search indexed research documents")
    print("/rag              Generate document-grounded answers")

    print()
    print("Enter ordinary text to ask ATLAS a question.")
    print("-" * 64)


# =========================================
# GENERATION METADATA
# =========================================

def display_metadata(result):

    print()
    print("-" * 64)

    print(f"Model: {result['model']}")

    print(
        f"Duration: "
        f"{result['duration_seconds']:.3f} seconds"
    )

    print(
        f"Prompt tokens: "
        f"{result['prompt_tokens']}"
    )

    print(
        f"Completion tokens: "
        f"{result['completion_tokens']}"
    )

    print(f"Attempts: {result['attempts']}")

    print(
        f"Completion reason: "
        f"{result.get('done_reason', 'unknown')}"
    )

    print("-" * 64)


# =========================================
# SYSTEM DIAGNOSTICS
# =========================================

def display_health(engine):

    print()
    print("Checking local AI service...")

    health = engine.health_check()

    print()
    print(json.dumps(health, indent=4))


# =========================================
# STANDARD AI QUERY
# =========================================

def handle_query(engine, query):

    if len(query) > MAX_RESEARCH_OBJECTIVE_LENGTH:

        print(
            f"Input exceeds the maximum length of "
            f"{MAX_RESEARCH_OBJECTIVE_LENGTH} characters."
        )

        return

    print()
    print("ATLAS is processing your question...")
    print()

    result = engine.generate(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=query,
        max_tokens=400,
    )

    print("ATLAS:")
    print()
    print(result["content"])

    display_metadata(result)


# =========================================
# STRUCTURED RESEARCH
# =========================================

def handle_research(engine):

    print()
    print("STRUCTURED RESEARCH MODE")
    print("-" * 64)

    objective = input(
        "Enter research objective: "
    ).strip()

    if not objective:

        print("Research objective cannot be empty.")

        return

    try:

        validated_objective = ResearchObjective(
            objective=objective,
        )

    except ValidationError as exception:

        print()
        print("Invalid research objective.")
        print(exception)

        return

    print()
    print("ATLAS is generating a structured answer...")
    print()

    result = engine.generate_structured(
        system_prompt=STRUCTURED_PROMPT,
        user_prompt=validated_objective.objective,
        schema=StructuredAnswer,
        temperature=0.1,
        max_tokens=600,
    )

    data = result["data"]

    print("=" * 64)
    print("STRUCTURED RESEARCH RESPONSE")
    print("=" * 64)

    print()
    print(f"TOPIC: {data['topic']}")

    print()
    print("SUMMARY")
    print("-" * 64)
    print(data["summary"])

    print()
    print("KEY FINDINGS")
    print("-" * 64)

    for index, point in enumerate(
        data["key_points"],
        start=1,
    ):

        print(f"{index}. {point}")

    print()
    print("LIMITATIONS")
    print("-" * 64)

    if data["limitations"]:

        for index, limitation in enumerate(
            data["limitations"],
            start=1,
        ):

            print(f"{index}. {limitation}")

    else:

        print("No limitations generated.")

    print()
    print("EVIDENCE STATUS: Independently unverified.")

    print(
        "Source retrieval is not yet implemented "
        "for this research mode."
    )

    print(
        "Use /rag for document-grounded answers."
    )

    display_metadata(result)

    return (StructuredAnswer.model_validate(data), validated_objective.objective)


# =========================================
# MODEL SWITCHING
# =========================================

def switch_model(current_engine, model_name):

    candidate = LLMEngine(
        model=model_name,
    )

    health = candidate.health_check()

    if not health["service_available"]:

        print("Ollama service is unavailable.")

        return current_engine

    if not health["model_available"]:

        print(f"Model not available: {model_name}")

        return current_engine

    print(f"Active model changed to: {model_name}")

    return candidate


# =========================================
# APPLICATION INFORMATION
# =========================================

def display_about():

    print()
    print("=" * 64)

    print(f"Application: {APP_NAME}")
    print(f"Version: {APP_VERSION}")
    print(f"Description: {APP_DESCRIPTION}")

    print()
    print("Current capabilities:")

    print("\nCORE AI ENGINE")

    print("- Local AI inference")
    print("- Structured JSON generation")
    print("- Schema validation")
    print("- Model switching")
    print("- Generation performance monitoring")

    print("\nMULTI-AGENT INTELLIGENCE")

    print("- Six specialised research agents")
    print("- LangGraph workflow orchestration")
    print("- Conditional analytical revision loops")
    print("- Agent execution budget enforcement")
    print("- Workflow failure handling")
    print("- Research quality assessment")
    print("- Internal claim support assessment")
    print("- Preliminary research report generation")
    print("- Consolidated workflow performance metrics")
    print("- Validation-aware synthesis correction")
    print("- Model-aware compact synthesis")

    print("\nWORKFLOW RELIABILITY")

    print("- Detailed exception diagnostics")
    print("- Live agent progress logging")
    print("- Optional persistent workflow checkpoints")
    print("- Failed and interrupted workflow recovery")
    print("- Saved research report restoration")

    print("\nDOCUMENT INTELLIGENCE")

    print("- PDF, TXT and Markdown ingestion")
    print("- Document format and size validation")
    print("- PDF metadata extraction")
    print("- Page-aware text extraction")
    print("- Unicode text normalisation")
    print("- SHA-256 document fingerprinting")
    print("- Overlapping text chunking")
    print("- Page-level source traceability")
    print("- Character-level source offsets")
    print("- Persistent document registry")
    print("- Duplicate document detection")
    print("- Document inspection and deletion")

    print("\nSEMANTIC RETRIEVAL")

    print("- CPU-based Sentence Transformer embeddings")
    print("- MiniLM 384-dimensional embeddings")
    print("- Lazy embedding model loading")
    print("- Batch embedding generation")
    print("- Normalised vector representations")
    print("- FAISS IndexFlatIP vector indexing")
    print("- Exact cosine similarity search")
    print("- Persistent NumPy vector storage")
    print("- Semantic document retrieval")
    print("- Relevance-based passage filtering")
    print("- Persistent index restoration")
    print("- Stale-index detection")
    print("- Document source traceability")

    print("\nPERSISTENT RESEARCH MEMORY")

    print("- SQLite-backed research history")
    print("- Explicit research saving")
    print("- Typed research restoration")
    print("- Keyword and tag filtering")
    print("- JSON and Markdown exports")
    print("- Research record deletion")
    print("- Database integrity checks")
    print("- Automatic research saving disabled")

    print("\nEVIDENCE AND CITATION VERIFICATION")

    print("- Unified local and academic evidence collection")
    print("- Semantic evidence relevance ranking")
    print("- Structured claim support assessment")
    print("- Supporting and contradicting evidence classification")
    print("- Exact evidence quotation validation")
    print("- Numbered evidence citations")
    print("- Document-level source provenance")
    print("- Academic source references")
    print("- Insufficient evidence abstention")
    print("- Explicit external search confirmation")
    print("- Independent verification limitations")

    print("\nEXTERNAL RESEARCH INTELLIGENCE")

    print("- arXiv academic preprint discovery")
    print("- Crossref scholarly metadata retrieval")
    print("- Academic author and abstract extraction")
    print("- DOI and arXiv source identifiers")
    print("- Cross-provider source deduplication")
    print("- Provider-specific request rate limiting")
    print("- Controlled network retries")
    print("- HTTPS endpoint restrictions")
    print("- External search confirmation")
    print("- Partial provider failure handling")
    print("- Academic source provenance")
    print("- Research search performance metrics")

    print("\nRETRIEVAL-AUGMENTED GENERATION")

    print("- Bounded evidence context construction")
    print("- Redundant passage filtering")
    print("- Document-grounded structured generation")
    print("- Claim-level source identifiers")
    print("- Citation identifier validation")
    print("- Insufficient evidence abstention")
    print("- Conditional inference avoidance")
    print("- Source passage inspection")
    print("- RAG generation performance metrics")

    print()
    print("Specialised research agents:")

    print("1. Planner")
    print("2. Researcher")
    print("3. Analyst")
    print("4. Critic")
    print("5. Verifier")
    print("6. Synthesizer")

    print()
    print("Development status: Persistent research memory")
    print("Multi-agent orchestration: Implemented")
    print("Document intelligence: Implemented")
    print("Persistent document registry: Implemented")
    print("Persistent workflow checkpoints: Optional")
    print("Workflow recovery: Implemented")
    print("Semantic retrieval: Implemented")
    print("Standalone RAG generation: Implemented")
    print("Manual academic research discovery: Implemented")
    print("Automatic agent research retrieval: Disabled")
    print("Automatic PDF downloads: Disabled")
    print("Independent factual verification: Not available")

    print(
        "Use /papers to discover academic sources. "
        "External searches require confirmation."
    )

    print(
        "Academic search queries are transmitted "
        "to selected external providers."
    )
    print("OCR: Not available")

    print()
    print(
        "Checkpoint files contain locally stored, "
        "unencrypted research data."
    )

    print(
        "Imported documents and extracted chunks "
        "are stored locally as unencrypted JSON."
    )

    print(
        "Persistent vector archives contain embeddings "
        "and document text without encryption."
    )

    print(
        "The embedding model may require an initial "
        "download from Hugging Face."
    )

    print(
        "Use /rag for document-grounded answers."
    )

    print(
        "Imported documents are not yet used "
        "automatically during AI research."
    )

    print(
        "Research reports remain preliminary "
        "and independently unverified."
    )

    print(
        "Citation identifiers are validated, but "
        "claim support is not independently verified."
    )

    print("=" * 64)


# =========================================
# MAIN APPLICATION
# =========================================

def main():

    engine = LLMEngine()

    display_banner()

    health = engine.health_check()

    if health["status"] != "operational":

        print(
            "WARNING: The configured AI model "
            "is not currently operational."
        )

        print("Use /health to inspect the service.")

        print(
            "Document processing does not require "
            "language model inference."
        )

        print(
            "Semantic search does not require "
            "Ollama inference."
        )

        print()

    while True:

        try:

            user_input = input(
                "\nYou > "
            ).strip()

            if not user_input:

                continue

            command = user_input.lower()

            # =============================
            # SYSTEM COMMANDS
            # =============================

            if command in {"/exit", "exit", "/quit", "quit"}:

                print()
                print("ATLAS session ended.")
                print("Goodbye.")

                break

            elif command == "/help":

                display_help()

            elif command == "/health":

                display_health(engine)

            elif command == "/model":

                print(f"Active model: {engine.model}")

            elif command == "/model primary":

                engine = switch_model(
                    engine,
                    PRIMARY_MODEL,
                )

            elif command == "/model light":

                engine = switch_model(
                    engine,
                    LIGHTWEIGHT_MODEL,
                )

            elif command == "/about":

                display_about()

            # =============================
            # MULTI-AGENT RESEARCH
            # =============================

            elif command == "/research":

                capture_research_result(
                    handle_research(engine),
                    model_name=engine.model,
                )

            elif command == "/atlas":

                capture_research_result(
                    handle_multi_agent_research(engine),
                    model_name=engine.model,
                )

            elif command == "/graph":

                display_workflow_graph(engine)

            elif command == "/checkpoints":

                display_checkpoints()

            elif command == "/resume":

                handle_resume_workflow(engine)

            # =============================
            # DOCUMENT INTELLIGENCE
            # =============================

            elif command == "/import":

                handle_document_import()

            elif command == "/documents":

                display_documents()

            elif command == "/document":

                handle_document_inspection()

            elif command == "/delete":

                handle_document_deletion()

            # =============================
            # SEMANTIC RETRIEVAL AND RAG
            # =============================

            elif command == "/save":

                handle_save()

            elif command == "/history":

                handle_history()

            elif command == "/restore":

                handle_restore()

            elif command == "/export":

                handle_export()

            elif command == "/forget":

                handle_forget()

            elif command == "/memory":

                handle_memory()

            elif command == "/verify":

                capture_research_result(
                    handle_verification(engine),
                    model_name=engine.model,
                )

            elif command == "/papers":

                capture_research_result(
                    handle_paper_search(),
                    model_name=None,
                )

            elif command == "/index":

                handle_index_build()

            elif command == "/search":

                handle_semantic_search()

            elif command == "/rag":

                capture_research_result(
                    handle_rag_query(engine),
                    model_name=engine.model,
                )

            # =============================
            # UNKNOWN COMMANDS AND QUERIES
            # =============================

            elif command.startswith("/"):

                print(
                    "Unknown command. "
                    "Type /help for available commands."
                )

            else:

                handle_query(
                    engine,
                    user_input,
                )

        except LLMError as exception:

            print()
            print(f"ATLAS error: {exception}")

        except CheckpointError as exception:

            print()
            print(f"ATLAS checkpoint error: {exception}")

        except WorkflowError as exception:

            print()
            print(f"ATLAS workflow error: {exception}")

        except DocumentError as exception:

            print()
            print(f"ATLAS document error: {exception}")

        except KeyboardInterrupt:

            print()
            print("Operation interrupted.")
            print("ATLAS session ended.")

            break

        except EOFError:

            print()
            print("ATLAS session ended.")

            break


if __name__ == "__main__":

    main()
