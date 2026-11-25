
from copy import deepcopy
from unittest.mock import Mock, patch

import pytest

import main as atlas_main

from core.config import (
    PRIMARY_MODEL,
    MAX_AGENT_EXECUTIONS,
)

from core.schemas import (
    ResearchReport,
    ResearchObjective,
)

from workflows.cli import (
    select_research_depth,
    select_revision_limit,
    display_research_report,
    display_workflow_metrics,
    display_workflow_errors,
    display_workflow_graph,
    handle_multi_agent_research,
)

from workflows.graph import ResearchWorkflow

from workflows.state import (
    create_initial_state,
    calculate_workflow_metrics,
)

from tests.live_workflow_mock import make_report

from tests.live_workflow_revision import (
    initial_responses,
    make_resolved_critique,
    make_updated_verification,
    make_updated_report,
    create_revision_engine,
)

from tests.live_synthesizer import (
    objective,
    analysis,
)

from core.schemas import (
    CritiqueResult,
    VerificationResult,
)


# =========================================
# TEST HELPERS
# =========================================

def make_engine():

    engine = Mock()

    engine.model = PRIMARY_MODEL

    engine.health_check.return_value = {
        "status": "operational",
        "service_available": True,
        "model_available": True,
    }

    return engine


def make_mock_workflow_engine():

    resolved = make_resolved_critique()

    responses = initial_responses() + [
        (CritiqueResult, resolved),
        (
            VerificationResult,
            make_updated_verification(analysis),
        ),
        (
            ResearchReport,
            make_updated_report(
                analysis,
                resolved,
            ),
        ),
    ]

    engine = create_revision_engine(
        responses
    )

    engine.health_check.return_value = {
        "status": "operational",
        "service_available": True,
        "model_available": True,
    }

    return engine


# =========================================
# RESEARCH DEPTH SELECTION
# =========================================

class TestResearchDepth:

    @pytest.mark.parametrize(
        "selection,expected",
        [
            ("1", "quick"),
            ("2", "standard"),
            ("3", "deep"),
            ("", "quick"),
            (" 2 ", "standard"),
        ],
    )
    def test_valid_selection(
        self,
        selection,
        expected,
    ):

        with patch(
            "builtins.input",
            return_value=selection,
        ):

            assert (
                select_research_depth()
                == expected
            )

    def test_invalid_then_valid(self, capsys):

        with patch(
            "builtins.input",
            side_effect=["9", "invalid", "2"],
        ):

            assert (
                select_research_depth()
                == "standard"
            )

        output = capsys.readouterr().out

        assert "Invalid selection" in output


# =========================================
# REVISION LIMIT SELECTION
# =========================================

class TestRevisionLimit:

    @pytest.mark.parametrize(
        "selection,expected",
        [
            ("0", 0),
            ("1", 1),
            ("2", 2),
            ("", 0),
            (" 1 ", 1),
        ],
    )
    def test_valid_selection(
        self,
        selection,
        expected,
    ):

        with patch(
            "builtins.input",
            return_value=selection,
        ):

            assert (
                select_revision_limit()
                == expected
            )

    def test_invalid_then_valid(self, capsys):

        with patch(
            "builtins.input",
            side_effect=["3", "-1", "abc", "2"],
        ):

            assert select_revision_limit() == 2

        output = capsys.readouterr().out

        assert "Invalid revision limit" in output


# =========================================
# REPORT DISPLAY TESTING
# =========================================

class TestResearchReportDisplay:

    def test_report_title(self, capsys):

        report = ResearchReport.model_validate(
            make_report()
        )

        display_research_report(report)

        output = capsys.readouterr().out

        assert report.title in output

        assert (
            "PRELIMINARY RESEARCH REPORT"
            in output
        )

    def test_report_sections(self, capsys):

        report = ResearchReport.model_validate(
            make_report()
        )

        display_research_report(report)

        output = capsys.readouterr().out

        sections = [
            "EXECUTIVE SUMMARY",
            "RESEARCH METHODOLOGY",
            "KEY FINDINGS",
            "ANALYTICAL SUMMARY",
            "CRITICAL LIMITATIONS",
            "KNOWLEDGE GAPS",
            "RESEARCH RECOMMENDATIONS",
            "RESEARCH QUALITY ASSESSMENT",
            "VERIFICATION ASSESSMENT",
            "FINAL CONCLUSION",
        ]

        for section in sections:

            assert section in output

    def test_evidence_disclosure(self, capsys):

        report = ResearchReport.model_validate(
            make_report()
        )

        display_research_report(report)

        output = capsys.readouterr().out

        assert "UNVERIFIED" in output

        assert (
            "External verification required: Yes"
            in output
        )

        assert "Verification rate: 0.00%" in output

        assert "independently unverified" in output

    def test_quality_disclaimer(self, capsys):

        report = ResearchReport.model_validate(
            make_report()
        )

        display_research_report(report)

        output = capsys.readouterr().out

        assert "heuristic assessments" in output

    def test_empty_knowledge_gaps(self, capsys):

        data = make_report()

        data["knowledge_gaps"] = []

        report = ResearchReport.model_validate(
            data
        )

        display_research_report(report)

        output = capsys.readouterr().out

        assert (
            "No additional gaps identified."
            in output
        )


# =========================================
# WORKFLOW METRICS TESTING
# =========================================

class TestMetricsDisplay:

    def test_initial_metrics(self, capsys):

        state = create_initial_state(objective)

        metrics = calculate_workflow_metrics(
            state
        )

        display_workflow_metrics(metrics)

        output = capsys.readouterr().out

        assert "Workflow status: pending" in output

        assert (
            "Total duration: Unavailable"
            in output
        )

        assert "Agent invocations: 0" in output

    def test_completed_metrics(self, capsys):

        engine = make_mock_workflow_engine()

        workflow = ResearchWorkflow(engine)

        state = workflow.run(
            deepcopy(objective)
        )

        display_workflow_metrics(
            workflow.get_metrics(state)
        )

        output = capsys.readouterr().out

        assert (
            "Workflow status: completed"
            in output
        )

        assert "Agent invocations: 7" in output

        assert "Successful executions: 7" in output

        assert "Failed executions: 0" in output

        assert "Prompt tokens: 700" in output

        assert "Completion tokens: 350" in output

    def test_failed_metrics_disclaimer(self, capsys):

        engine = make_engine()

        engine.generate_structured.side_effect = (
            RuntimeError("Inference failed.")
        )

        workflow = ResearchWorkflow(engine)

        state = workflow.run(objective)

        display_workflow_metrics(
            workflow.get_metrics(state)
        )

        output = capsys.readouterr().out

        assert "Workflow status: failed" in output

        assert "Failed executions: 1" in output

        assert (
            "attempt counts may be incomplete"
            in output
        )


# =========================================
# WORKFLOW ERROR DISPLAY
# =========================================

class TestErrorDisplay:

    def test_error_information(self, capsys):

        state = create_initial_state(objective)

        state["status"] = "failed"

        state["errors"] = [
            {
                "agent": "planner",
                "error_type": "RuntimeError",
                "message": "Inference unavailable.",
            }
        ]

        display_workflow_errors(state)

        output = capsys.readouterr().out

        assert "WORKFLOW FAILED" in output

        assert "Agent: planner" in output

        assert "RuntimeError" in output

        assert "Inference unavailable." in output

        assert (
            "Research tasks preserved: 0"
            in output
        )


# =========================================
# INTERACTIVE RESEARCH TESTING
# =========================================

class TestInteractiveResearch:

    def test_successful_research(self, capsys):

        engine = make_mock_workflow_engine()

        with patch(
            "builtins.input",
            side_effect=[
                objective["objective"],
                "1",
                "0",
                "n",
                "y",
            ],
        ):

            handle_multi_agent_research(engine)

        output = capsys.readouterr().out

        assert (
            "Research workflow completed."
            in output
        )

        assert (
            "PRELIMINARY RESEARCH REPORT"
            in output
        )

        assert (
            engine.generate_structured.call_count
            == 7
        )

    def test_cancelled_research(self, capsys):

        engine = make_engine()

        with patch(
            "builtins.input",
            side_effect=[
                objective["objective"],
                "1",
                "0",
                "n",
                "n",
            ],
        ):

            handle_multi_agent_research(engine)

        output = capsys.readouterr().out

        assert "Research cancelled." in output

        engine.health_check.assert_not_called()

        engine.generate_structured.assert_not_called()

    @pytest.mark.parametrize(
        "invalid",
        ["", "AI", "x" * 4001],
    )
    def test_invalid_objective(
        self,
        invalid,
        capsys,
    ):

        engine = make_engine()

        with patch(
            "builtins.input",
            return_value=invalid,
        ):

            handle_multi_agent_research(engine)

        output = capsys.readouterr().out

        assert (
            "Invalid research configuration."
            in output
        )

        engine.generate_structured.assert_not_called()

    def test_service_unavailable(self, capsys):

        engine = make_engine()

        engine.health_check.return_value = {
            "service_available": False,
            "model_available": False,
        }

        with patch(
            "builtins.input",
            side_effect=[
                objective["objective"],
                "1",
                "0",
                "n",
                "y",
            ],
        ):

            handle_multi_agent_research(engine)

        output = capsys.readouterr().out

        assert (
            "Ollama service is unavailable."
            in output
        )

        engine.generate_structured.assert_not_called()

    def test_model_unavailable(self, capsys):

        engine = make_engine()

        engine.health_check.return_value = {
            "service_available": True,
            "model_available": False,
        }

        with patch(
            "builtins.input",
            side_effect=[
                objective["objective"],
                "1",
                "0",
                "n",
                "y",
            ],
        ):

            handle_multi_agent_research(engine)

        output = capsys.readouterr().out

        assert (
            "The configured model is unavailable."
            in output
        )

        engine.generate_structured.assert_not_called()

    def test_workflow_failure(self, capsys):

        engine = make_engine()

        engine.generate_structured.side_effect = (
            RuntimeError("Model inference failed.")
        )

        with patch(
            "builtins.input",
            side_effect=[
                objective["objective"],
                "1",
                "0",
                "n",
                "y",
            ],
        ):

            handle_multi_agent_research(engine)

        output = capsys.readouterr().out

        assert "WORKFLOW FAILED" in output

        assert (
            "No complete research report was produced."
            in output
        )

        assert (
            engine.generate_structured.call_count
            == 1
        )

    @pytest.mark.parametrize(
        "exception",
        [KeyboardInterrupt, EOFError],
    )
    def test_interrupted_research(
        self,
        exception,
        capsys,
    ):

        engine = make_engine()

        with patch(
            "builtins.input",
            side_effect=exception,
        ):

            handle_multi_agent_research(engine)

        output = capsys.readouterr().out

        assert "Research interrupted." in output

        engine.generate_structured.assert_not_called()

    def test_configuration_forwarding(self):

        engine = make_engine()

        state = create_initial_state(objective)

        state["status"] = "failed"

        fake_workflow = Mock()
        fake_workflow.enable_checkpoints = False
        fake_workflow.run_id = None
        fake_workflow.checkpoint_manager = None

        fake_workflow.run.return_value = state

        fake_workflow.get_metrics.return_value = (
            calculate_workflow_metrics(state)
        )

        with patch(
            "workflows.cli.ResearchWorkflow",
            return_value=fake_workflow,
        ) as constructor:

            with patch(
                "builtins.input",
                side_effect=[
                    objective["objective"],
                    "3",
                    "2",
                    "n",
                "y",
                ],
            ):

                handle_multi_agent_research(engine)

        constructor.assert_called_once_with(
            engine=engine,
            max_executions=MAX_AGENT_EXECUTIONS,
            max_revisions=2,
            enable_checkpoints=False,
        )

        passed_objective = (
            fake_workflow.run.call_args.args[0]
        )

        assert isinstance(
            passed_objective,
            ResearchObjective,
        )

        assert passed_objective.depth == "deep"


# =========================================
# GRAPH DISPLAY TESTING
# =========================================

class TestGraphDisplay:

    def test_graph_rendering(self, capsys):

        engine = make_engine()

        display_workflow_graph(engine)

        output = capsys.readouterr().out

        assert "WORKFLOW GRAPH" in output

        assert "planner" in output

        assert "analyst" in output

        assert "revision" in output

        assert "synthesizer" in output

        engine.generate_structured.assert_not_called()


# =========================================
# MAIN APPLICATION COMMAND TESTING
# =========================================

class TestMainIntegration:

    def test_help_commands(self, capsys):

        atlas_main.display_help()

        output = capsys.readouterr().out

        assert "/atlas" in output
        assert "/graph" in output
        assert "/research" in output
        assert "/exit" in output

    def test_about_information(self, capsys):

        atlas_main.display_about()

        output = capsys.readouterr().out

        assert (
            "Multi-agent orchestration: Implemented"
            in output
        )

        assert "LangGraph" in output

        assert "independently unverified" in output

    def test_atlas_command_dispatch(self):

        engine = make_engine()

        with patch(
            "main.LLMEngine",
            return_value=engine,
        ):

            with patch(
                "main.handle_multi_agent_research"
            ) as handler:

                with patch(
                    "builtins.input",
                    side_effect=[
                        "/atlas",
                        "/exit",
                    ],
                ):

                    atlas_main.main()

        handler.assert_called_once_with(engine)

    def test_graph_command_dispatch(self):

        engine = make_engine()

        with patch(
            "main.LLMEngine",
            return_value=engine,
        ):

            with patch(
                "main.display_workflow_graph"
            ) as handler:

                with patch(
                    "builtins.input",
                    side_effect=[
                        "/graph",
                        "/exit",
                    ],
                ):

                    atlas_main.main()

        handler.assert_called_once_with(engine)

    def test_case_insensitive_command(self):

        engine = make_engine()

        with patch(
            "main.LLMEngine",
            return_value=engine,
        ):

            with patch(
                "main.handle_multi_agent_research"
            ) as handler:

                with patch(
                    "builtins.input",
                    side_effect=[
                        "/ATLAS",
                        "/exit",
                    ],
                ):

                    atlas_main.main()

        handler.assert_called_once_with(engine)

    def test_active_model_forwarding(self):

        original_engine = make_engine()

        lightweight_engine = make_engine()

        lightweight_engine.model = "llama3.2:1b"

        with patch(
            "main.LLMEngine",
            return_value=original_engine,
        ):

            with patch(
                "main.switch_model",
                return_value=lightweight_engine,
            ):

                with patch(
                    "main.handle_multi_agent_research"
                ) as handler:

                    with patch(
                        "builtins.input",
                        side_effect=[
                            "/model light",
                            "/atlas",
                            "/exit",
                        ],
                    ):

                        atlas_main.main()

        handler.assert_called_once_with(
            lightweight_engine
        )
