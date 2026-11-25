
import json

from types import SimpleNamespace
from unittest.mock import Mock

import ollama
import pytest

from core.config import (
    MAX_RETRIES,
    PRIMARY_MODEL,
    RANDOM_SEED,
)

from core.llm import (
    LLMEngine,
    LLMConnectionError,
    LLMGenerationError,
)

from core.schemas import StructuredAnswer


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

    return instance


@pytest.fixture
def valid_data():

    return {
        "topic": "Artificial Intelligence",
        "summary": "AI supports computational tasks.",
        "key_points": [
            "Supports automation.",
            "Requires suitable training data.",
        ],
        "limitations": [
            "Potential model bias.",
        ],
    }


def make_response(
    content,
    done_reason="stop",
    prompt_tokens=30,
    completion_tokens=80,
):

    return SimpleNamespace(
        message=SimpleNamespace(
            content=content
        ),
        prompt_eval_count=prompt_tokens,
        eval_count=completion_tokens,
        done_reason=done_reason,
    )


def generate(engine):

    return engine.generate_structured(
        system_prompt="You are ATLAS.",
        user_prompt="Explain artificial intelligence.",
        schema=StructuredAnswer,
    )


# =========================================
# SUCCESSFUL STRUCTURED GENERATION
# =========================================

class TestStructuredGeneration:

    def test_successful_generation(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data)
            )
        )

        result = generate(engine)

        assert result["status"] == "success"
        assert result["validated"] is True

    def test_correct_schema_name(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data)
            )
        )

        result = generate(engine)

        assert result["schema"] == "StructuredAnswer"

    def test_correct_model(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data)
            )
        )

        result = generate(engine)

        assert result["model"] == PRIMARY_MODEL

    def test_validated_data(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data)
            )
        )

        result = generate(engine)

        assert result["data"] == valid_data

    def test_generation_metadata(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data)
            )
        )

        result = generate(engine)

        assert result["duration_seconds"] >= 0
        assert result["prompt_tokens"] == 30
        assert result["completion_tokens"] == 80
        assert result["attempts"] == 1
        assert result["done_reason"] == "stop"

    def test_schema_sent_to_ollama(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data)
            )
        )

        generate(engine)

        arguments = (
            engine.client.chat.call_args.kwargs
        )

        assert arguments["format"] == (
            StructuredAnswer.model_json_schema()
        )

        assert arguments["stream"] is False

    def test_json_prompt_instruction(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data)
            )
        )

        generate(engine)

        arguments = (
            engine.client.chat.call_args.kwargs
        )

        system_message = arguments["messages"][0]

        assert system_message["role"] == "system"

        assert "valid JSON object" in (
            system_message["content"]
        )

    def test_default_optional_fields(
        self,
        engine,
        valid_data,
    ):

        del valid_data["limitations"]

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data)
            )
        )

        result = generate(engine)

        assert result["data"]["limitations"] == []


# =========================================
# INVALID SCHEMA INPUT
# =========================================

class TestInvalidSchema:

    @pytest.mark.parametrize(
        "schema",
        [None, dict, str, 123],
    )
    def test_invalid_schema(
        self,
        engine,
        schema,
    ):

        with pytest.raises(TypeError):

            engine.generate_structured(
                system_prompt="You are ATLAS.",
                user_prompt="Research AI.",
                schema=schema,
            )

        engine.client.chat.assert_not_called()

    def test_invalid_prompt(self, engine):

        with pytest.raises(ValueError):

            engine.generate_structured(
                system_prompt="",
                user_prompt="Research AI.",
                schema=StructuredAnswer,
            )

        engine.client.chat.assert_not_called()


# =========================================
# MALFORMED JSON AND INVALID DATA
# =========================================

class TestInvalidResponses:

    @pytest.mark.parametrize(
        "content",
        [
            "Not valid JSON.",
            "{invalid JSON}",
            "[]",
            "null",
            "{}",
        ],
    )
    def test_invalid_json(
        self,
        engine,
        content,
    ):

        engine.client.chat.return_value = (
            make_response(content)
        )

        with pytest.raises(LLMGenerationError):

            generate(engine)

        assert (
            engine.client.chat.call_count
            == MAX_RETRIES + 1
        )

    def test_unexpected_field(
        self,
        engine,
        valid_data,
    ):

        valid_data["invented_field"] = "Unexpected"

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data)
            )
        )

        with pytest.raises(LLMGenerationError):

            generate(engine)

    def test_missing_required_field(
        self,
        engine,
        valid_data,
    ):

        del valid_data["summary"]

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data)
            )
        )

        with pytest.raises(LLMGenerationError):

            generate(engine)

    def test_incorrect_field_type(
        self,
        engine,
        valid_data,
    ):

        valid_data["topic"] = 123

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data)
            )
        )

        with pytest.raises(LLMGenerationError):

            generate(engine)

    def test_empty_key_points(
        self,
        engine,
        valid_data,
    ):

        valid_data["key_points"] = []

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data)
            )
        )

        with pytest.raises(LLMGenerationError):

            generate(engine)

    @pytest.mark.parametrize(
        "content",
        ["", "   ", None],
    )
    def test_empty_response(
        self,
        engine,
        content,
    ):

        engine.client.chat.return_value = (
            make_response(content)
        )

        with pytest.raises(LLMGenerationError):

            generate(engine)

        assert (
            engine.client.chat.call_count
            == MAX_RETRIES + 1
        )

    def test_truncated_response(self, engine):

        engine.client.chat.return_value = (
            make_response(
                '{"topic": "Artificial Intelligence"',
                done_reason="length",
            )
        )

        with pytest.raises(
            LLMGenerationError,
            match="output token limit",
        ):

            generate(engine)

        assert engine.client.chat.call_count == 1

    def test_valid_json_with_length_stop(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.return_value = (
            make_response(
                json.dumps(valid_data),
                done_reason="length",
            )
        )

        with pytest.raises(LLMGenerationError):

            generate(engine)


# =========================================
# RETRY AND ERROR HANDLING
# =========================================

class TestStructuredRetries:

    def test_invalid_json_then_success(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.side_effect = [
            make_response("Invalid JSON."),
            make_response(
                json.dumps(valid_data)
            ),
        ]

        result = generate(engine)

        assert result["validated"] is True
        assert result["attempts"] == 2

    def test_cumulative_token_counts(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.side_effect = [
            make_response("Invalid JSON."),
            make_response(
                json.dumps(valid_data)
            ),
        ]

        result = generate(engine)

        assert result["prompt_tokens"] == 60
        assert result["completion_tokens"] == 160

    def test_seed_changes_after_retry(
        self,
        engine,
        valid_data,
    ):

        seeds = []

        def respond(**kwargs):

            seeds.append(
                kwargs["options"]["seed"]
            )

            if len(seeds) == 1:

                return make_response(
                    "Invalid JSON."
                )

            return make_response(
                json.dumps(valid_data)
            )

        engine.client.chat.side_effect = respond

        generate(engine)

        assert seeds == [
            RANDOM_SEED,
            RANDOM_SEED + 1,
        ]

    def test_connection_failure(self, engine):

        engine.client.chat.side_effect = (
            ConnectionError(
                "Ollama unavailable."
            )
        )

        with pytest.raises(LLMConnectionError):

            generate(engine)

        assert (
            engine.client.chat.call_count
            == MAX_RETRIES + 1
        )

    def test_connection_retry_success(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.side_effect = [
            ConnectionError(
                "Temporary connection failure."
            ),
            make_response(
                json.dumps(valid_data)
            ),
        ]

        result = generate(engine)

        assert result["attempts"] == 2

    def test_client_error_no_retry(self, engine):

        engine.client.chat.side_effect = (
            ollama.ResponseError(
                "Invalid request.",
                status_code=400,
            )
        )

        with pytest.raises(LLMGenerationError):

            generate(engine)

        assert engine.client.chat.call_count == 1

    def test_server_error_retry(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.side_effect = [
            ollama.ResponseError(
                "Server unavailable.",
                status_code=503,
            ),
            make_response(
                json.dumps(valid_data)
            ),
        ]

        result = generate(engine)

        assert result["attempts"] == 2

    def test_rate_limit_retry(
        self,
        engine,
        valid_data,
    ):

        engine.client.chat.side_effect = [
            ollama.ResponseError(
                "Rate limited.",
                status_code=429,
            ),
            make_response(
                json.dumps(valid_data)
            ),
        ]

        result = generate(engine)

        assert result["attempts"] == 2

    def test_retry_exhaustion(self, engine):

        engine.client.chat.side_effect = (
            RuntimeError(
                "Unexpected generation failure."
            )
        )

        with pytest.raises(LLMGenerationError):

            generate(engine)

        assert (
            engine.client.chat.call_count
            == MAX_RETRIES + 1
        )
