
from unittest.mock import Mock, patch

import pytest

from research.cli import (
    handle_paper_search,
    safe_text,
)

from research.schemas import (
    ResearchSearchResponse,
    ResearchAuthor,
)

from research.search import AcademicSearchError

from tests.test_academic_search import (
    QUESTION,
    make_source,
    make_result,
)


@pytest.fixture
def engine():

    instance = Mock()

    source = make_source(
        provider="arxiv",
        provider_id="2401.12345v1",
        arxiv_id="2401.12345v1",
        abstract="AI supports cybersecurity.",
    )

    source.authors = [
        ResearchAuthor(
            name="Example Researcher"
        )
    ]

    instance.search.return_value = (
        ResearchSearchResponse(
            query=QUESTION,

            sources=[source],

            provider_results=[
                make_result(
                    "arxiv",
                    [source],
                ),

                make_result(
                    "crossref",
                ),
            ],

            total_sources=1,

            duplicates_removed=0,

            duration_seconds=0.01,

            status="success",
        )
    )

    return instance


class TestAcademicSearchCLI:

    def test_successful_search(
        self, engine, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=[
                QUESTION,
                "",
                "",
                "y",
            ],
        ):

            handle_paper_search(engine)

        output = capsys.readouterr().out

        assert "ACADEMIC RESEARCH RESULTS" in output

        assert "Example academic paper" in output

        assert "Example Researcher" in output

        assert "AI supports cybersecurity." in output

        assert "Source URL:" in output

        assert "LLM inference: Not required" in output

        engine.search.assert_called_once()

    def test_default_providers(self, engine):

        with patch(
            "builtins.input",
            side_effect=[
                QUESTION, "", "", "y"
            ],
        ):

            handle_paper_search(engine)

        request = engine.search.call_args.args[0]

        assert request.providers == [
            "arxiv", "crossref"
        ]

        assert request.max_results == 5

        assert engine.search.call_args.kwargs[
            "confirmed"
        ] is True

    @pytest.mark.parametrize(
        "choice, expected",
        [
            ("2", ["arxiv"]),
            ("3", ["crossref"]),
        ],
    )
    def test_provider_selection(
        self, engine, choice, expected
    ):

        with patch(
            "builtins.input",
            side_effect=[
                QUESTION, choice, "3", "y"
            ],
        ):

            handle_paper_search(engine)

        request = engine.search.call_args.args[0]

        assert request.providers == expected

        assert request.max_results == 3

    def test_cancelled_query(self, engine):

        with patch(
            "builtins.input",
            return_value="",
        ):

            handle_paper_search(engine)

        engine.search.assert_not_called()

    def test_cancelled_confirmation(self, engine):

        with patch(
            "builtins.input",
            side_effect=[
                QUESTION, "", "", "n"
            ],
        ):

            handle_paper_search(engine)

        engine.search.assert_not_called()

    def test_default_confirmation_is_no(
        self, engine
    ):

        with patch(
            "builtins.input",
            side_effect=[
                QUESTION, "", "", ""
            ],
        ):

            handle_paper_search(engine)

        engine.search.assert_not_called()

    def test_invalid_provider(
        self, engine, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=[QUESTION, "9"],
        ):

            handle_paper_search(engine)

        engine.search.assert_not_called()

        assert "Invalid provider" in (
            capsys.readouterr().out
        )

    @pytest.mark.parametrize(
        "limit",
        ["0", "-1", "21", "invalid", "1.5"],
    )
    def test_invalid_result_limit(
        self, engine, limit
    ):

        with patch(
            "builtins.input",
            side_effect=[
                QUESTION, "", limit
            ],
        ):

            handle_paper_search(engine)

        engine.search.assert_not_called()

    @pytest.mark.parametrize(
        "query",
        ["AI", "A" * 501],
    )
    def test_invalid_query(
        self, engine, query
    ):

        with patch(
            "builtins.input",
            side_effect=[query, "", ""],
        ):

            handle_paper_search(engine)

        engine.search.assert_not_called()

    def test_external_search_disclosure(
        self, engine, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=[
                QUESTION, "", "", "n"
            ],
        ):

            handle_paper_search(engine)

        output = capsys.readouterr().out

        assert "transmitted" in output

        assert "external research APIs" in output

        engine.search.assert_not_called()

    def test_partial_failure(
        self, engine, capsys
    ):

        response = engine.search.return_value

        response.status = "partial_success"

        response.provider_results[1] = (
            make_result(
                "crossref",
                status="failed",
            )
        )

        with patch(
            "builtins.input",
            side_effect=[
                QUESTION, "", "", "y"
            ],
        ):

            handle_paper_search(engine)

        output = capsys.readouterr().out

        assert "partial_success" in output

        assert "Provider unavailable." in output

    def test_complete_failure(
        self, engine, capsys
    ):

        engine.search.return_value = (
            ResearchSearchResponse(
                query=QUESTION,

                sources=[],

                provider_results=[
                    make_result(
                        "arxiv",
                        status="failed",
                    ),

                    make_result(
                        "crossref",
                        status="failed",
                    ),
                ],

                total_sources=0,

                duplicates_removed=0,

                duration_seconds=0.01,

                status="failed",
            )
        )

        with patch(
            "builtins.input",
            side_effect=[
                QUESTION, "", "", "y"
            ],
        ):

            handle_paper_search(engine)

        assert "All selected research providers failed" in (
            capsys.readouterr().out
        )

    def test_search_error(
        self, engine, capsys
    ):

        engine.search.side_effect = (
            AcademicSearchError("Search failed")
        )

        with patch(
            "builtins.input",
            side_effect=[
                QUESTION, "", "", "y"
            ],
        ):

            handle_paper_search(engine)

        assert "Search failed" in (
            capsys.readouterr().out
        )

    def test_interrupted_search(
        self, engine, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=KeyboardInterrupt,
        ):

            handle_paper_search(engine)

        engine.search.assert_not_called()

        assert "interrupted" in (
            capsys.readouterr().out
        )


def test_terminal_control_character_removal():

    assert safe_text(
        "Research\x07\x00"
    ) == "Research"


def test_missing_metadata_display():

    assert safe_text(None) == "Not available"
