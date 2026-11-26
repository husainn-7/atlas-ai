
from core import config


def test_application_name():
    assert config.APP_NAME == "ATLAS AI"


def test_application_version():
    assert config.APP_VERSION == "0.3.0"


def test_primary_model():
    assert config.PRIMARY_MODEL == "llama3.2:latest"


def test_lightweight_model():
    assert config.LIGHTWEIGHT_MODEL == "llama3.2:1b"


def test_models_are_distinct():
    assert config.PRIMARY_MODEL != config.LIGHTWEIGHT_MODEL


def test_ollama_local_address():
    assert config.OLLAMA_BASE_URL == "http://127.0.0.1:11434"


def test_generation_timeout():
    assert config.OLLAMA_TIMEOUT > 0


def test_health_check_timeout():
    assert config.HEALTH_CHECK_TIMEOUT > 0
    assert config.HEALTH_CHECK_TIMEOUT < config.OLLAMA_TIMEOUT


def test_default_temperature():
    assert 0 <= config.DEFAULT_TEMPERATURE <= 2


def test_reasoning_temperature():
    assert 0 <= config.REASONING_TEMPERATURE <= 2


def test_output_token_limit():
    assert config.MAX_OUTPUT_TOKENS > 0


def test_context_window():
    assert config.CONTEXT_WINDOW > config.MAX_OUTPUT_TOKENS


def test_retry_configuration():
    assert config.MAX_RETRIES >= 0
    assert config.RETRY_DELAY >= 0


def test_research_task_limit():
    assert config.MAX_RESEARCH_TASKS > 0


def test_research_iteration_limit():
    assert config.MAX_RESEARCH_ITERATIONS > 0


def test_agent_execution_limit():
    assert config.MAX_AGENT_EXECUTIONS > 0


def test_agent_count():
    assert len(config.AGENT_NAMES) == 6


def test_agent_names_are_unique():
    assert len(set(config.AGENT_NAMES)) == 6


def test_agent_execution_mode():
    assert config.AGENT_EXECUTION_MODE == "sequential"


def test_concurrent_agent_limit():
    assert config.MAX_CONCURRENT_AGENTS == 1


def test_document_size_limit():
    assert config.MAX_DOCUMENT_SIZE_MB > 0


def test_document_page_limit():
    assert config.MAX_DOCUMENT_PAGES > 0


def test_chunk_configuration():
    assert config.CHUNK_SIZE > 0
    assert 0 <= config.CHUNK_OVERLAP < config.CHUNK_SIZE


def test_embedding_configuration():
    assert config.EMBEDDING_DEVICE == "cpu"
    assert config.EMBEDDING_DIMENSION > 0


def test_retrieval_limit():
    assert config.RETRIEVAL_TOP_K > 0


def test_history_disabled_by_default():
    assert config.SAVE_RESEARCH_HISTORY is False


def test_external_search_disabled():
    assert config.ALLOW_EXTERNAL_SEARCH is False


def test_command_execution_disabled():
    assert config.ALLOW_COMMAND_EXECUTION is False


def test_source_citation_requirement():
    assert config.REQUIRE_SOURCE_CITATIONS is True


def test_backend_localhost():
    assert config.API_HOST == "127.0.0.1"


def test_backend_port():
    assert config.API_PORT == 8001


def test_request_body_limit():
    assert config.MAX_REQUEST_BODY_BYTES == 1024 * 1024


def test_project_directory():
    assert config.BASE_DIR.exists()
    assert config.BASE_DIR.is_dir()


def test_project_paths():
    directories = [
        config.AGENTS_DIR,
        config.PROMPTS_DIR,
        config.DATA_DIR,
        config.REPORTS_DIR,
        config.MEMORY_DIR,
        config.RETRIEVAL_DIR,
    ]

    for directory in directories:
        assert directory.exists()
        assert directory.is_dir()


def test_database_path():
    assert config.DATABASE_PATH.parent == config.MEMORY_DIR
    assert config.DATABASE_PATH.suffix == ".db"
