
from types import SimpleNamespace
from unittest.mock import Mock

import ollama
import pytest

from core.config import (
    PRIMARY_MODEL,
    MAX_OUTPUT_TOKENS,
    DEFAULT_TEMPERATURE,
    CONTEXT_WINDOW,
    RANDOM_SEED,
    MAX_RETRIES,
)

from core.llm import (
    LLMEngine,
    LLMConnectionError,
    LLMGenerationError,
)


# =========================================
# TEST FIXTURES
# =========================================

@pytest.fixture
def engine(monkeypatch):

    monkeypatch.setattr(
        "core.llm.ollama.Client",
        Mock(),
    )

    monkeypatch.setattr(
        "core.llm.time.sleep",
        Mock(),
    )

    instance = LLMEngine()

    instance.client = Mock()
    instance.health_client = Mock()

    return instance


@pytest.fixture
def successful_response():

    return SimpleNamespace(
        message=SimpleNamespace(
            content="ATLAS test response."
        ),
        prompt_eval_count=25,
        eval_count=40,
        done_reason="stop",
    )


# =========================================
# ENGINE INITIALIZATION
# =========================================

class TestInitialization:

    def test_default_model(self, engine):

        assert engine.model == PRIMARY_MODEL

    def test_custom_model(self, engine):

        instance = LLMEngine(
            model="llama3.2:1b"
        )

        assert instance.model == "llama3.2:1b"

    def test_model_whitespace(self, engine):

        instance = LLMEngine(
            model="  llama3.2:1b  "
        )

        assert instance.model == "llama3.2:1b"

    @pytest.mark.parametrize(
        "model",
        ["", "   ", None, 123],
    )
    def test_invalid_model(self, engine, model):

        with pytest.raises(ValueError):

            LLMEngine(model=model)


# =========================================
# HEALTH CHECK TESTS
# =========================================

class TestHealthCheck:

    def test_operational_service(self, engine):

        engine.health_client.list.return_value = (
            SimpleNamespace(
                models=[
                    SimpleNamespace(
                        model=PRIMARY_MODEL
                    )
                ]
            )
        )

        result = engine.health_check()

        assert result["service_available"] is True
        assert result["model_available"] is True
        assert result["status"] == "operational"

    def test_missing_model(self, engine):

        engine.health_client.list.return_value = (
            SimpleNamespace(
                models=[
                    SimpleNamespace(
                        model="another-model"
                    )
                ]
            )
        )

        result = engine.health_check()

        assert result["service_available"] is True
        assert result["model_available"] is False
        assert result["status"] == "degraded"

    def test_unavailable_service(self, engine):

        engine.health_client.list.side_effect = (
            ConnectionError("Service unavailable")
        )

        result = engine.health_check()

        assert result["service_available"] is False
        assert result["model_available"] is False
        assert result["status"] == "unavailable"

    def test_empty_model_list(self, engine):

        engine.health_client.list.return_value = (
            SimpleNamespace(models=[])
        )

        result = engine.health_check()

        assert result["status"] == "degraded"
        assert result["available_models"] == []

    def test_latency_measurement(self, engine):

        engine.health_client.list.return_value = (
            SimpleNamespace(models=[])
        )

        result = engine.health_check()

        assert result["latency_ms"] >= 0

    def test_configured_model(self, engine):

        engine.health_client.list.return_value = (
            SimpleNamespace(models=[])
        )

        result = engine.health_check()

        assert result["configured_model"] == PRIMARY_MODEL


# =========================================
# GENERATION OPTIONS
# =========================================

class TestGenerationOptions:

    def test_default_temperature(self, engine):

        options = engine._build_options()

        assert (
            options["temperature"]
            == DEFAULT_TEMPERATURE
        )

    def test_default_token_limit(self, engine):

        options = engine._build_options()

        assert (
            options["num_predict"]
            == MAX_OUTPUT_TOKENS
        )

    def test_context_window(self, engine):

        options = engine._build_options()

        assert options["num_ctx"] == CONTEXT_WINDOW

    def test_generation_seed(self, engine):

        options = engine._build_options()

        assert options["seed"] == RANDOM_SEED

    def test_custom_temperature(self, engine):

        options = engine._build_options(
            temperature=0.7
        )

        assert options["temperature"] == 0.7

    def test_custom_token_limit(self, engine):

        options = engine._build_options(
            max_tokens=100
        )

        assert options["num_predict"] == 100

    @pytest.mark.parametrize(
        "temperature",
        [-0.1, 2.1, 100],
    )
    def test_invalid_temperature(
        self,
        engine,
        temperature,
    ):

        with pytest.raises(ValueError):

            engine._build_options(
                temperature=temperature
            )

    @pytest.mark.parametrize(
        "max_tokens",
        [
            0,
            -1,
            MAX_OUTPUT_TOKENS + 1,
            True,
            12.5,
        ],
    )
    def test_invalid_token_limit(
        self,
        engine,
        max_tokens,
    ):

        with pytest.raises(ValueError):

            engine._build_options(
                max_tokens=max_tokens
            )


# =========================================
# MESSAGE VALIDATION
# =========================================

class TestMessages:

    def test_message_roles(self, engine):

        messages = engine._build_messages(
            "System instructions",
            "Research objective",
        )

        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_message_content(self, engine):

        messages = engine._build_messages(
            "System instructions",
            "Research objective",
        )

        assert messages[0]["content"] == (
            "System instructions"
        )

        assert messages[1]["content"] == (
            "Research objective"
        )

    def test_message_whitespace(self, engine):

        messages = engine._build_messages(
            "  System instructions  ",
            "  Research objective  ",
        )

        assert messages[0]["content"] == (
            "System instructions"
        )

        assert messages[1]["content"] == (
            "Research objective"
        )

    @pytest.mark.parametrize(
        "prompt",
        ["", "   ", None, 123],
    )
    def test_invalid_system_prompt(
        self,
        engine,
        prompt,
    ):

        with pytest.raises(ValueError):

            engine._build_messages(
                prompt,
                "Valid user prompt",
            )

    @pytest.mark.parametrize(
        "prompt",
        ["", "   ", None, 123],
    )
    def test_invalid_user_prompt(
        self,
        engine,
        prompt,
    ):

        with pytest.raises(ValueError):

            engine._build_messages(
                "Valid system prompt",
                prompt,
            )


# =========================================
# STANDARD GENERATION
# =========================================

class TestGeneration:

    def test_successful_generation(
        self,
        engine,
        successful_response,
    ):

        engine.client.chat.return_value = (
            successful_response
        )

        result = engine.generate(
            "System instructions",
            "Research question",
        )

        assert result["status"] == "success"
        assert result["content"] == "ATLAS test response."
        assert result["attempts"] == 1

    def test_generation_metadata(
        self,
        engine,
        successful_response,
    ):

        engine.client.chat.return_value = (
            successful_response
        )

        result = engine.generate(
            "System instructions",
            "Research question",
        )

        assert result["model"] == PRIMARY_MODEL
        assert result["prompt_tokens"] == 25
        assert result["completion_tokens"] == 40
        assert result["duration_seconds"] >= 0
        assert result["done_reason"] == "stop"

    def test_generation_request_parameters(
        self,
        engine,
        successful_response,
    ):

        engine.client.chat.return_value = (
            successful_response
        )

        engine.generate(
            "System instructions",
            "Research question",
            temperature=0.2,
            max_tokens=100,
        )

        arguments = (
            engine.client.chat.call_args.kwargs
        )

        assert arguments["model"] == PRIMARY_MODEL
        assert arguments["stream"] is False
        assert arguments["options"]["temperature"] == 0.2
        assert arguments["options"]["num_predict"] == 100
        assert arguments["messages"][0]["role"] == "system"

    def test_missing_token_metadata(
        self,
        engine,
        successful_response,
    ):

        successful_response.prompt_eval_count = None
        successful_response.eval_count = None

        engine.client.chat.return_value = (
            successful_response
        )

        result = engine.generate(
            "System instructions",
            "Research question",
        )

        assert result["prompt_tokens"] == 0
        assert result["completion_tokens"] == 0

    def test_response_whitespace(
        self,
        engine,
        successful_response,
    ):

        successful_response.message.content = (
            "  ATLAS response.  "
        )

        engine.client.chat.return_value = (
            successful_response
        )

        result = engine.generate(
            "System instructions",
            "Research question",
        )

        assert result["content"] == "ATLAS response."

    def test_invalid_input_prevents_request(
        self,
        engine,
    ):

        with pytest.raises(ValueError):

            engine.generate(
                "",
                "Research question",
            )

        engine.client.chat.assert_not_called()


# =========================================
# ERROR HANDLING AND RETRIES
# =========================================

class TestRetries:

    def test_connection_failure(self, engine):

        engine.client.chat.side_effect = (
            ConnectionError("Unavailable")
        )

        with pytest.raises(LLMConnectionError):

            engine.generate(
                "System instructions",
                "Research question",
            )

        assert (
            engine.client.chat.call_count
            == MAX_RETRIES + 1
        )

    def test_successful_retry(
        self,
        engine,
        successful_response,
    ):

        engine.client.chat.side_effect = [
            ConnectionError("Temporary failure"),
            successful_response,
        ]

        result = engine.generate(
            "System instructions",
            "Research question",
        )

        assert result["status"] == "success"
        assert result["attempts"] == 2

    def test_empty_response(
        self,
        engine,
        successful_response,
    ):

        successful_response.message.content = ""

        engine.client.chat.return_value = (
            successful_response
        )

        with pytest.raises(LLMGenerationError):

            engine.generate(
                "System instructions",
                "Research question",
            )

        assert (
            engine.client.chat.call_count
            == MAX_RETRIES + 1
        )

    def test_generic_generation_failure(
        self,
        engine,
    ):

        engine.client.chat.side_effect = (
            RuntimeError("Unexpected failure")
        )

        with pytest.raises(LLMGenerationError):

            engine.generate(
                "System instructions",
                "Research question",
            )

    def test_client_error_no_retry(self, engine):

        engine.client.chat.side_effect = (
            ollama.ResponseError(
                "Model not found",
                status_code=404,
            )
        )

        with pytest.raises(LLMGenerationError):

            engine.generate(
                "System instructions",
                "Research question",
            )

        assert engine.client.chat.call_count == 1

    def test_server_error_retry(
        self,
        engine,
        successful_response,
    ):

        engine.client.chat.side_effect = [
            ollama.ResponseError(
                "Temporary server error",
                status_code=500,
            ),
            successful_response,
        ]

        result = engine.generate(
            "System instructions",
            "Research question",
        )

        assert result["attempts"] == 2

    def test_rate_limit_retry(
        self,
        engine,
        successful_response,
    ):

        engine.client.chat.side_effect = [
            ollama.ResponseError(
                "Rate limited",
                status_code=429,
            ),
            successful_response,
        ]

        result = engine.generate(
            "System instructions",
            "Research question",
        )

        assert result["attempts"] == 2

    def test_retry_limit(self, engine):

        engine.client.chat.side_effect = (
            ollama.ResponseError(
                "Server unavailable",
                status_code=503,
            )
        )

        with pytest.raises(LLMGenerationError):

            engine.generate(
                "System instructions",
                "Research question",
            )

        assert (
            engine.client.chat.call_count
            == MAX_RETRIES + 1
        )
