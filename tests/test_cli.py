
from unittest.mock import Mock

import pytest

import main as cli

from core.config import (
    APP_NAME,
    APP_VERSION,
    PRIMARY_MODEL,
    LIGHTWEIGHT_MODEL,
    MAX_RESEARCH_OBJECTIVE_LENGTH,
)

from core.llm import LLMGenerationError


# =========================================
# TEST FIXTURES
# =========================================

@pytest.fixture
def engine():

    instance = Mock()

    instance.model = PRIMARY_MODEL

    instance.health_check.return_value = {
        "service_available": True,
        "model_available": True,
        "status": "operational",
        "configured_model": PRIMARY_MODEL,
        "available_models": [
            PRIMARY_MODEL,
            LIGHTWEIGHT_MODEL,
        ],
        "latency_ms": 10.5,
    }

    return instance


@pytest.fixture
def standard_result():

    return {
        "status": "success",
        "model": PRIMARY_MODEL,
        "content": "Artificial intelligence supports automation.",
        "duration_seconds": 1.5,
        "prompt_tokens": 30,
        "completion_tokens": 50,
        "attempts": 1,
        "done_reason": "stop",
    }


@pytest.fixture
def structured_result():

    return {
        "status": "success",
        "model": PRIMARY_MODEL,
        "schema": "StructuredAnswer",
        "validated": True,
        "data": {
            "topic": "Artificial Intelligence",
            "summary": "AI supports computational tasks.",
            "key_points": [
                "Improves automation.",
                "Supports data analysis.",
            ],
            "limitations": [
                "Potential model bias.",
            ],
        },
        "duration_seconds": 2.5,
        "prompt_tokens": 40,
        "completion_tokens": 80,
        "attempts": 1,
        "done_reason": "stop",
    }


# =========================================
# TERMINAL DISPLAY TESTS
# =========================================

class TestDisplay:

    def test_banner(self, capsys):

        cli.display_banner()

        output = capsys.readouterr().out

        assert APP_NAME in output
        assert APP_VERSION in output
        assert PRIMARY_MODEL in output

    def test_help(self, capsys):

        cli.display_help()

        output = capsys.readouterr().out

        for command in [
            "/help",
            "/health",
            "/model",
            "/research",
            "/about",
            "/exit",
        ]:

            assert command in output

    def test_about(self, capsys):

        cli.display_about()

        output = capsys.readouterr().out

        assert APP_NAME in output
        assert APP_VERSION in output
        assert "Workflow recovery: Implemented" in output
        assert "Persistent workflow checkpoints: Optional" in output
        assert "Manual academic research discovery: Implemented" in output
        assert "Independent factual verification: Not available" in output

    def test_metadata(
        self,
        standard_result,
        capsys,
    ):

        cli.display_metadata(standard_result)

        output = capsys.readouterr().out

        assert "1.500 seconds" in output
        assert "Prompt tokens: 30" in output
        assert "Completion tokens: 50" in output
        assert "Attempts: 1" in output
        assert "Completion reason: stop" in output

    def test_health(self, engine, capsys):

        cli.display_health(engine)

        output = capsys.readouterr().out

        assert "operational" in output

        engine.health_check.assert_called_once()


# =========================================
# STANDARD QUERY TESTS
# =========================================

class TestQueries:

    def test_successful_query(
        self,
        engine,
        standard_result,
        capsys,
    ):

        engine.generate.return_value = standard_result

        cli.handle_query(
            engine,
            "Explain artificial intelligence.",
        )

        output = capsys.readouterr().out

        assert standard_result["content"] in output

        engine.generate.assert_called_once()

    def test_query_parameters(
        self,
        engine,
        standard_result,
    ):

        engine.generate.return_value = standard_result

        query = "Explain machine learning."

        cli.handle_query(engine, query)

        arguments = engine.generate.call_args.kwargs

        assert arguments["user_prompt"] == query
        assert arguments["max_tokens"] == 400
        assert arguments["system_prompt"] == cli.SYSTEM_PROMPT

    def test_oversized_query(
        self,
        engine,
        capsys,
    ):

        query = "A" * (
            MAX_RESEARCH_OBJECTIVE_LENGTH + 1
        )

        cli.handle_query(engine, query)

        output = capsys.readouterr().out

        assert "maximum length" in output

        engine.generate.assert_not_called()

    def test_query_generation_error(self, engine):

        engine.generate.side_effect = (
            LLMGenerationError("Generation failed.")
        )

        with pytest.raises(LLMGenerationError):

            cli.handle_query(
                engine,
                "Explain artificial intelligence.",
            )


# =========================================
# STRUCTURED RESEARCH TESTS
# =========================================

class TestResearch:

    def test_successful_research(
        self,
        engine,
        structured_result,
        monkeypatch,
        capsys,
    ):

        monkeypatch.setattr(
            "builtins.input",
            lambda _: "Research artificial intelligence.",
        )

        engine.generate_structured.return_value = (
            structured_result
        )

        cli.handle_research(engine)

        output = capsys.readouterr().out

        assert "STRUCTURED RESEARCH RESPONSE" in output
        assert "Artificial Intelligence" in output
        assert "Improves automation." in output
        assert "Potential model bias." in output

    def test_evidence_disclosure(
        self,
        engine,
        structured_result,
        monkeypatch,
        capsys,
    ):

        monkeypatch.setattr(
            "builtins.input",
            lambda _: "Research artificial intelligence.",
        )

        engine.generate_structured.return_value = (
            structured_result
        )

        cli.handle_research(engine)

        output = capsys.readouterr().out

        assert "Independently unverified" in output
        assert "Source retrieval is not yet implemented" in output

    def test_empty_objective(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        monkeypatch.setattr(
            "builtins.input",
            lambda _: "",
        )

        cli.handle_research(engine)

        output = capsys.readouterr().out

        assert "cannot be empty" in output

        engine.generate_structured.assert_not_called()

    def test_short_objective(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        monkeypatch.setattr(
            "builtins.input",
            lambda _: "AI",
        )

        cli.handle_research(engine)

        output = capsys.readouterr().out

        assert "Invalid research objective" in output

        engine.generate_structured.assert_not_called()

    def test_oversized_objective(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        monkeypatch.setattr(
            "builtins.input",
            lambda _: "A" * (
                MAX_RESEARCH_OBJECTIVE_LENGTH + 1
            ),
        )

        cli.handle_research(engine)

        output = capsys.readouterr().out

        assert "Invalid research objective" in output

        engine.generate_structured.assert_not_called()

    def test_no_limitations(
        self,
        engine,
        structured_result,
        monkeypatch,
        capsys,
    ):

        monkeypatch.setattr(
            "builtins.input",
            lambda _: "Research artificial intelligence.",
        )

        structured_result["data"]["limitations"] = []

        engine.generate_structured.return_value = (
            structured_result
        )

        cli.handle_research(engine)

        output = capsys.readouterr().out

        assert "No limitations generated" in output

    def test_research_generation_parameters(
        self,
        engine,
        structured_result,
        monkeypatch,
    ):

        objective = "Research renewable energy."

        monkeypatch.setattr(
            "builtins.input",
            lambda _: objective,
        )

        engine.generate_structured.return_value = (
            structured_result
        )

        cli.handle_research(engine)

        arguments = (
            engine.generate_structured.call_args.kwargs
        )

        assert arguments["user_prompt"] == objective
        assert arguments["max_tokens"] == 600
        assert arguments["temperature"] == 0.1
        assert arguments["schema"] is cli.StructuredAnswer


# =========================================
# MODEL SWITCHING TESTS
# =========================================

class TestModelSwitching:

    def test_successful_switch(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        candidate = Mock()

        candidate.model = LIGHTWEIGHT_MODEL

        candidate.health_check.return_value = {
            "service_available": True,
            "model_available": True,
        }

        monkeypatch.setattr(
            cli,
            "LLMEngine",
            Mock(return_value=candidate),
        )

        result = cli.switch_model(
            engine,
            LIGHTWEIGHT_MODEL,
        )

        output = capsys.readouterr().out

        assert result is candidate
        assert "Active model changed" in output

    def test_unavailable_service(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        candidate = Mock()

        candidate.health_check.return_value = {
            "service_available": False,
            "model_available": False,
        }

        monkeypatch.setattr(
            cli,
            "LLMEngine",
            Mock(return_value=candidate),
        )

        result = cli.switch_model(
            engine,
            LIGHTWEIGHT_MODEL,
        )

        output = capsys.readouterr().out

        assert result is engine
        assert "service is unavailable" in output

    def test_unavailable_model(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        candidate = Mock()

        candidate.health_check.return_value = {
            "service_available": True,
            "model_available": False,
        }

        monkeypatch.setattr(
            cli,
            "LLMEngine",
            Mock(return_value=candidate),
        )

        result = cli.switch_model(
            engine,
            LIGHTWEIGHT_MODEL,
        )

        output = capsys.readouterr().out

        assert result is engine
        assert "Model not available" in output


# =========================================
# MAIN APPLICATION LOOP
# =========================================

class TestApplicationLoop:

    def test_exit(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        monkeypatch.setattr(
            cli,
            "LLMEngine",
            Mock(return_value=engine),
        )

        monkeypatch.setattr(
            "builtins.input",
            Mock(side_effect=["/exit"]),
        )

        cli.main()

        output = capsys.readouterr().out

        assert "ATLAS session ended" in output

    def test_unknown_command(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        monkeypatch.setattr(
            cli,
            "LLMEngine",
            Mock(return_value=engine),
        )

        monkeypatch.setattr(
            "builtins.input",
            Mock(
                side_effect=[
                    "/unknown",
                    "/exit",
                ]
            ),
        )

        cli.main()

        output = capsys.readouterr().out

        assert "Unknown command" in output

    def test_empty_input(
        self,
        engine,
        monkeypatch,
    ):

        monkeypatch.setattr(
            cli,
            "LLMEngine",
            Mock(return_value=engine),
        )

        monkeypatch.setattr(
            "builtins.input",
            Mock(
                side_effect=[
                    "",
                    "   ",
                    "/exit",
                ]
            ),
        )

        cli.main()

        engine.generate.assert_not_called()

    def test_keyboard_interrupt(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        monkeypatch.setattr(
            cli,
            "LLMEngine",
            Mock(return_value=engine),
        )

        monkeypatch.setattr(
            "builtins.input",
            Mock(side_effect=KeyboardInterrupt),
        )

        cli.main()

        output = capsys.readouterr().out

        assert "Operation interrupted" in output

    def test_end_of_input(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        monkeypatch.setattr(
            cli,
            "LLMEngine",
            Mock(return_value=engine),
        )

        monkeypatch.setattr(
            "builtins.input",
            Mock(side_effect=EOFError),
        )

        cli.main()

        output = capsys.readouterr().out

        assert "ATLAS session ended" in output

    def test_generation_error_recovery(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        engine.generate.side_effect = (
            LLMGenerationError("Test generation failure.")
        )

        monkeypatch.setattr(
            cli,
            "LLMEngine",
            Mock(return_value=engine),
        )

        monkeypatch.setattr(
            "builtins.input",
            Mock(
                side_effect=[
                    "Research artificial intelligence.",
                    "/exit",
                ]
            ),
        )

        cli.main()

        output = capsys.readouterr().out

        assert "ATLAS error" in output
        assert "Test generation failure" in output
        assert "ATLAS session ended" in output

    def test_active_model_command(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        monkeypatch.setattr(
            cli,
            "LLMEngine",
            Mock(return_value=engine),
        )

        monkeypatch.setattr(
            "builtins.input",
            Mock(
                side_effect=[
                    "/model",
                    "/exit",
                ]
            ),
        )

        cli.main()

        output = capsys.readouterr().out

        assert f"Active model: {PRIMARY_MODEL}" in output

    def test_startup_warning(
        self,
        engine,
        monkeypatch,
        capsys,
    ):

        engine.health_check.return_value = {
            "status": "unavailable",
        }

        monkeypatch.setattr(
            cli,
            "LLMEngine",
            Mock(return_value=engine),
        )

        monkeypatch.setattr(
            "builtins.input",
            Mock(side_effect=["/exit"]),
        )

        cli.main()

        output = capsys.readouterr().out

        assert "WARNING" in output
        assert "not currently operational" in output
