
from fastapi import APIRouter

from backend.security import (
    DOCUMENT_REQUEST_LIMIT,
    MEMORY_REQUEST_LIMIT,
)

from core import config as core_config

from memory import config as memory_config

from research import config as research_config


def create_configuration_router():

    router = APIRouter(
        prefix="/api/v1/system",
        tags=["System Configuration"],
    )

    @router.get("/configuration")
    def configuration():

        return {
            "configuration_mode": "read_only",

            "application": {
                "name": core_config.APP_NAME,
                "version": core_config.APP_VERSION,
                "description": core_config.APP_DESCRIPTION,
                "development_mode": core_config.DEVELOPMENT_MODE,
            },

            "models": {
                "provider": "Ollama",
                "inference_mode": "local",
                "base_url": core_config.OLLAMA_BASE_URL,
                "primary_model": core_config.PRIMARY_MODEL,
                "lightweight_model": core_config.LIGHTWEIGHT_MODEL,
                "request_timeout_seconds": core_config.OLLAMA_TIMEOUT,
                "health_check_timeout_seconds":
                    core_config.HEALTH_CHECK_TIMEOUT,
            },

            "generation": {
                "default_temperature":
                    core_config.DEFAULT_TEMPERATURE,
                "reasoning_temperature":
                    core_config.REASONING_TEMPERATURE,
                "creative_temperature":
                    core_config.CREATIVE_TEMPERATURE,
                "max_output_tokens":
                    core_config.MAX_OUTPUT_TOKENS,
                "context_window":
                    core_config.CONTEXT_WINDOW,
                "max_retries":
                    core_config.MAX_RETRIES,
                "retry_delay_seconds":
                    core_config.RETRY_DELAY,
                "random_seed":
                    core_config.RANDOM_SEED,
            },

            "research": {
                "max_objective_length":
                    core_config.MAX_RESEARCH_OBJECTIVE_LENGTH,
                "max_research_tasks":
                    core_config.MAX_RESEARCH_TASKS,
                "max_research_iterations":
                    core_config.MAX_RESEARCH_ITERATIONS,
                "max_sources_per_task":
                    core_config.MAX_SOURCES_PER_TASK,
                "max_agent_executions":
                    core_config.MAX_AGENT_EXECUTIONS,
                "max_workflow_revisions":
                    core_config.MAX_WORKFLOW_REVISIONS,
            },

            "agents": {
                "agent_count": len(core_config.AGENT_NAMES),
                "agent_names": list(core_config.AGENT_NAMES),
                "execution_mode":
                    core_config.AGENT_EXECUTION_MODE,
                "max_concurrent_agents":
                    core_config.MAX_CONCURRENT_AGENTS,
            },

            "documents": {
                "max_document_size_mb":
                    core_config.MAX_DOCUMENT_SIZE_MB,
                "max_document_pages":
                    core_config.MAX_DOCUMENT_PAGES,
                "chunk_size":
                    core_config.CHUNK_SIZE,
                "chunk_overlap":
                    core_config.CHUNK_OVERLAP,
                "supported_formats":
                    list(core_config.SUPPORTED_DOCUMENT_TYPES),
            },

            "retrieval": {
                "embedding_model":
                    core_config.EMBEDDING_MODEL,
                "embedding_device":
                    core_config.EMBEDDING_DEVICE,
                "embedding_dimensions":
                    core_config.EMBEDDING_DIMENSION,
                "default_top_k":
                    core_config.RETRIEVAL_TOP_K,
                "vector_store": "FAISS",
                "vector_index_file":
                    core_config.VECTOR_INDEX_PATH.name,
            },

            "memory": {
                "storage_engine": "SQLite",
                "database_file":
                    memory_config.MEMORY_DATABASE_PATH.name,
                "schema_version":
                    memory_config.DATABASE_SCHEMA_VERSION,
                "database_timeout_seconds":
                    memory_config.DATABASE_TIMEOUT,
                "database_busy_timeout_ms":
                    memory_config.DATABASE_BUSY_TIMEOUT_MS,
                "max_record_bytes":
                    memory_config.MAX_RECORD_BYTES,
                "max_title_length":
                    memory_config.MAX_RECORD_TITLE_LENGTH,
                "max_query_length":
                    memory_config.MAX_RECORD_QUERY_LENGTH,
                "max_record_tags":
                    memory_config.MAX_RECORD_TAGS,
                "max_tag_length":
                    memory_config.MAX_TAG_LENGTH,
                "max_history_results":
                    memory_config.MAX_HISTORY_RESULTS,
                "default_history_results":
                    memory_config.DEFAULT_HISTORY_RESULTS,
                "max_history_search_length":
                    memory_config.MAX_HISTORY_SEARCH_LENGTH,
                "supported_record_types":
                    list(memory_config.SUPPORTED_RECORD_TYPES),
            },

            "academic_search": {
                "supported_providers":
                    list(research_config.SUPPORTED_PROVIDERS),
                "arxiv_endpoint":
                    research_config.ARXIV_API_URL,
                "crossref_endpoint":
                    research_config.CROSSREF_API_URL,
                "http_timeout_seconds":
                    research_config.RESEARCH_HTTP_TIMEOUT,
                "max_retries":
                    research_config.RESEARCH_MAX_RETRIES,
                "retry_delay_seconds":
                    research_config.RESEARCH_RETRY_DELAY,
                "max_response_bytes":
                    research_config.RESEARCH_MAX_RESPONSE_BYTES,
                "arxiv_request_interval_seconds":
                    research_config.ARXIV_REQUEST_INTERVAL,
                "crossref_request_interval_seconds":
                    research_config.CROSSREF_REQUEST_INTERVAL,
                "default_search_results":
                    research_config.DEFAULT_SEARCH_RESULTS,
                "max_search_results":
                    research_config.MAX_SEARCH_RESULTS,
                "min_query_length":
                    research_config.MIN_RESEARCH_QUERY_LENGTH,
                "max_query_length":
                    research_config.MAX_RESEARCH_QUERY_LENGTH,
                "user_agent":
                    research_config.RESEARCH_USER_AGENT,
            },

            "privacy": {
                "automatic_research_saving":
                    core_config.SAVE_RESEARCH_HISTORY,
                "automatic_history_storage":
                    memory_config.AUTOMATIC_HISTORY_STORAGE,
                "default_external_search":
                    core_config.ALLOW_EXTERNAL_SEARCH,
                "automatic_agent_search":
                    research_config.ALLOW_AUTOMATIC_AGENT_SEARCH,
                "command_execution_allowed":
                    core_config.ALLOW_COMMAND_EXECUTION,
                "source_citations_required":
                    core_config.REQUIRE_SOURCE_CITATIONS,
                "save_confirmation_required":
                    memory_config.REQUIRE_SAVE_CONFIRMATION,
                "delete_confirmation_required":
                    memory_config.REQUIRE_DELETE_CONFIRMATION,
                "external_memory_sync_allowed":
                    memory_config.ALLOW_EXTERNAL_MEMORY_SYNC,
                "external_search_confirmation_required":
                    research_config.REQUIRE_EXTERNAL_SEARCH_CONFIRMATION,
                "automatic_pdf_download":
                    research_config.ALLOW_AUTOMATIC_PDF_DOWNLOAD,
                "https_required":
                    research_config.REQUIRE_HTTPS,
                "independent_factual_verification": False,
            },

            "backend": {
                "framework": "FastAPI",
                "api_version": "v1",
                "configured_host":
                    core_config.API_HOST,
                "configured_port":
                    core_config.API_PORT,
                "configured_request_body_limit_bytes":
                    core_config.MAX_REQUEST_BODY_BYTES,
                "request_body_limit_enforced": True,
                "document_request_limit_bytes": DOCUMENT_REQUEST_LIMIT,
                "memory_request_limit_bytes": MEMORY_REQUEST_LIMIT,
                "configuration_updates_supported": False,
            },

            "configuration_notes": [
                "This endpoint exposes selected backend "
                "configuration values.",

                "Configuration values may represent defaults "
                "rather than parameters used by every operation.",

                "Individual research operations may use "
                "different generation settings.",

                "Automatic external search is disabled. "
                "Explicitly confirmed academic searches "
                "remain available.",

                "The default request body limit is enforced by "
                "global middleware enforcement, with endpoint-specific exceptions.",

                "Configuration cannot be modified through "
                "this endpoint.",

                "Backend configuration changes may require "
                "an application restart.",

                "Research results are not independently "
                "factually verified.",
            ],
        }

    return router
