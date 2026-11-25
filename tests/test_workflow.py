
from copy import deepcopy
from unittest.mock import Mock

import pytest

from pydantic import ValidationError

from core.config import (
    PRIMARY_MODEL,
    MAX_AGENT_EXECUTIONS,
    MAX_WORKFLOW_REVISIONS,
)

from core.schemas import (
    ResearchObjective,
    ResearchPlan,
    ResearchResult,
    CritiqueResult,
    VerificationResult,
    ResearchReport,
    AgentExecutionMetadata,
)

from workflows.state import (
    create_initial_state,
    calculate_workflow_metrics,
)

from workflows.executor import (
    AgentExecutor,
    WorkflowExecutionError,
    WorkflowExecutionLimitError,
)

from workflows.nodes import ResearchWorkflowNodes
from workflows.revision import RevisionController
from workflows.graph import ResearchWorkflow

from tests.live_workflow_mock import (
    make_plan,
    make_report,
    make_response,
)

from tests.live_workflow_revision import (
    initial_responses,
    make_revised_analysis,
    make_resolved_critique,
    make_updated_verification,
    make_updated_report,
    create_revision_engine,
)

from tests.live_synthesizer import (
    objective,
    research_results,
    analysis,
    critique,
    verification,
)


# =========================================
# TEST HELPERS
# =========================================

def make_engine():

    engine = Mock()

    engine.model = PRIMARY_MODEL

    return engine


def make_running_state():

    state = create_initial_state(
        deepcopy(objective)
    )

    state["status"] = "running"
    state["started_at"] = 10.0

    return state


def make_completed_response_sequence():

    resolved = make_resolved_critique()

    return initial_responses() + [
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


# =========================================
# SHARED STATE TESTING
# =========================================

class TestWorkflowState:

    def test_string_objective(self):

        state = create_initial_state(
            "Investigate artificial intelligence."
        )

        assert isinstance(
            state["objective"],
            ResearchObjective,
        )

        assert state["objective"].depth == "standard"

    def test_dictionary_objective(self):

        state = create_initial_state(
            deepcopy(objective)
        )

        assert state["objective"].depth == "quick"

    def test_schema_objective(self):

        obj = ResearchObjective.model_validate(
            objective
        )

        state = create_initial_state(obj)

        assert state["objective"] == obj
        assert state["objective"] is not obj

    @pytest.mark.parametrize(
        "invalid",
        ["AI", None, [], 123, {}],
    )
    def test_invalid_objective(self, invalid):

        with pytest.raises(ValidationError):

            create_initial_state(invalid)

    def test_initial_status(self):

        state = create_initial_state(objective)

        assert state["status"] == "pending"

    def test_initial_outputs(self):

        state = create_initial_state(objective)

        for field in (
            "plan",
            "analysis",
            "critique",
            "verification",
            "report",
        ):

            assert state[field] is None

    def test_initial_counters(self):

        state = create_initial_state(objective)

        assert state["execution_count"] == 0
        assert state["revision_count"] == 0

    def test_state_isolation(self):

        first = create_initial_state(objective)

        second = create_initial_state(objective)

        first["completed_agents"].append("planner")

        first["revision_feedback"].append(
            "Revise analytical reasoning."
        )

        assert second["completed_agents"] == []
        assert second["revision_feedback"] == []

    def test_initial_metrics(self):

        state = create_initial_state(objective)

        metrics = calculate_workflow_metrics(state)

        assert metrics["agent_executions"] == 0
        assert metrics["successful_executions"] == 0
        assert metrics["failed_executions"] == 0
        assert metrics["total_prompt_tokens"] == 0
        assert metrics["total_completion_tokens"] == 0
        assert metrics["duration_seconds"] is None

    def test_duration_calculation(self):

        state = make_running_state()

        state["finished_at"] = 15.5

        metrics = calculate_workflow_metrics(state)

        assert metrics["duration_seconds"] == 5.5

    def test_metadata_aggregation(self):

        state = make_running_state()

        state["execution_count"] = 2

        state["execution_history"] = [
            AgentExecutionMetadata(
                agent_name="planner",
                model=PRIMARY_MODEL,
                status="success",
                duration_seconds=2.0,
                prompt_tokens=100,
                completion_tokens=50,
                attempts=1,
            ),
            AgentExecutionMetadata(
                agent_name="researcher",
                model=PRIMARY_MODEL,
                status="success",
                duration_seconds=3.0,
                prompt_tokens=200,
                completion_tokens=150,
                attempts=2,
            ),
        ]

        metrics = calculate_workflow_metrics(state)

        assert metrics["successful_executions"] == 2
        assert metrics["total_prompt_tokens"] == 300
        assert metrics["total_completion_tokens"] == 200
        assert metrics["total_inference_attempts"] == 3

        assert (
            metrics["total_agent_duration_seconds"]
            == 5.0
        )


# =========================================
# EXECUTION CONTROLLER TESTING
# =========================================

class TestAgentExecutor:

    def test_default_limit(self):

        executor = AgentExecutor()

        assert (
            executor.max_executions
            == MAX_AGENT_EXECUTIONS
        )

    @pytest.mark.parametrize(
        "limit",
        [0, -1, 21, True, 2.5, "10", None],
    )
    def test_invalid_execution_limit(self, limit):

        with pytest.raises(ValueError):

            AgentExecutor(limit)

    def test_remaining_budget(self):

        executor = AgentExecutor(10)

        state = make_running_state()

        state["execution_count"] = 3

        assert executor.remaining_executions(state) == 7

    def test_exhausted_budget(self):

        executor = AgentExecutor(2)

        state = make_running_state()

        state["execution_count"] = 2

        with pytest.raises(
            WorkflowExecutionLimitError
        ):

            executor.check_execution_budget(state)

    def test_successful_execution(self):

        executor = AgentExecutor()

        state = make_running_state()

        agent = Mock()

        agent.name = "planner"
        agent.engine.model = PRIMARY_MODEL

        agent.execute.return_value = {
            "agent": "planner",
            "status": "success",
            "data": make_plan(),
            "metadata": {
                "agent_name": "planner",
                "model": PRIMARY_MODEL,
                "status": "success",
                "duration_seconds": 1.0,
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "attempts": 1,
            },
        }

        result = executor.execute(
            state,
            agent,
            state["objective"],
            ResearchPlan,
        )

        assert isinstance(result, ResearchPlan)
        assert state["execution_count"] == 1
        assert state["completed_agents"] == ["planner"]
        assert len(state["execution_history"]) == 1

    def test_failed_execution(self):

        executor = AgentExecutor()

        state = make_running_state()

        agent = Mock()

        agent.name = "planner"
        agent.engine.model = PRIMARY_MODEL

        agent.execute.side_effect = RuntimeError(
            "Inference unavailable."
        )

        with pytest.raises(WorkflowExecutionError):

            executor.execute(
                state,
                agent,
                state["objective"],
                ResearchPlan,
            )

        assert state["status"] == "failed"
        assert state["execution_count"] == 1
        assert len(state["errors"]) == 1
        assert len(state["execution_history"]) == 1

        assert (
            state["execution_history"][0].status
            == "failed"
        )

    def test_pending_workflow_rejected(self):

        executor = AgentExecutor()

        state = create_initial_state(objective)

        agent = Mock()

        with pytest.raises(WorkflowExecutionError):

            executor.execute(
                state,
                agent,
                state["objective"],
                ResearchPlan,
            )

        agent.execute.assert_not_called()

        assert state["execution_count"] == 0

    def test_budget_prevents_inference(self):

        executor = AgentExecutor(1)

        state = make_running_state()

        state["execution_count"] = 1

        agent = Mock()

        with pytest.raises(
            WorkflowExecutionLimitError
        ):

            executor.execute(
                state,
                agent,
                state["objective"],
                ResearchPlan,
            )

        agent.execute.assert_not_called()

    def test_custom_operation(self):

        executor = AgentExecutor()

        state = make_running_state()

        agent = Mock()
        agent.name = "planner"
        agent.engine.model = PRIMARY_MODEL

        operation = Mock()

        operation.return_value = {
            "agent": "planner",
            "status": "success",
            "data": make_plan(),
            "metadata": {
                "agent_name": "planner",
                "model": PRIMARY_MODEL,
                "status": "success",
                "duration_seconds": 1.0,
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "attempts": 1,
            },
        }

        executor.execute(
            state=state,
            agent=agent,
            input_data=state["objective"],
            output_schema=ResearchPlan,
            operation=operation,
        )

        operation.assert_called_once()

        agent.execute.assert_not_called()


# =========================================
# REVISION CONTROLLER TESTING
# =========================================

class TestRevisionController:

    def make_state(self):

        state = make_running_state()

        state["critique"] = (
            CritiqueResult.model_validate(
                deepcopy(critique)
            )
        )

        return state

    def test_default_revision_limit(self):

        controller = RevisionController()

        assert (
            controller.max_revisions
            == MAX_WORKFLOW_REVISIONS
        )

    @pytest.mark.parametrize(
        "limit",
        [-1, 3, True, 1.5, "2", None],
    )
    def test_invalid_revision_limit(self, limit):

        with pytest.raises(ValueError):

            RevisionController(limit)

    def test_actionable_feedback(self):

        controller = RevisionController()

        state = self.make_state()

        result = controller.evaluate(state, 10)

        assert result["revise"] is True

        assert (
            result["reason"]
            == "actionable_revision_required"
        )

        assert result["feedback"]

    def test_revision_disabled(self):

        controller = RevisionController(
            max_revisions=0
        )

        result = controller.evaluate(
            self.make_state(),
            10,
        )

        assert result["revise"] is False

        assert (
            result["reason"]
            == "revision_limit_reached"
        )

    def test_revision_limit_reached(self):

        controller = RevisionController()

        state = self.make_state()

        state["revision_count"] = 2

        result = controller.evaluate(state, 10)

        assert result["revise"] is False

        assert (
            result["reason"]
            == "revision_limit_reached"
        )

    @pytest.mark.parametrize(
        "budget",
        [0, 1, 2, 3],
    )
    def test_insufficient_revision_budget(self, budget):

        controller = RevisionController()

        result = controller.evaluate(
            self.make_state(),
            budget,
        )

        assert result["revise"] is False

        assert (
            result["reason"]
            == "insufficient_execution_budget"
        )

    def test_exact_revision_budget(self):

        controller = RevisionController()

        result = controller.evaluate(
            self.make_state(),
            4,
        )

        assert result["revise"] is True

    def test_missing_evidence_only(self):

        controller = RevisionController()

        state = make_running_state()

        data = make_resolved_critique()

        data["revision_required"] = True

        state["critique"] = (
            CritiqueResult.model_validate(data)
        )

        result = controller.evaluate(state, 10)

        assert result["revise"] is False

        assert (
            result["reason"]
            == "no_actionable_feedback"
        )

    def test_revision_not_required(self):

        controller = RevisionController()

        state = make_running_state()

        state["critique"] = (
            CritiqueResult.model_validate(
                make_resolved_critique()
            )
        )

        result = controller.evaluate(state, 10)

        assert result["revise"] is False

        assert (
            result["reason"]
            == "revision_not_required"
        )

    def test_missing_critique(self):

        controller = RevisionController()

        result = controller.evaluate(
            make_running_state(),
            10,
        )

        assert result["revise"] is False

        assert result["reason"] == "critique_unavailable"

    def test_pending_workflow(self):

        controller = RevisionController()

        state = create_initial_state(objective)

        result = controller.evaluate(state, 10)

        assert result["revise"] is False

        assert result["reason"] == "workflow_not_running"


# =========================================
# WORKFLOW NODE TESTING
# =========================================

class TestWorkflowNodes:

    def test_initialization(self):

        nodes = ResearchWorkflowNodes(
            make_engine()
        )

        state = create_initial_state(objective)

        updated = nodes.initialize_node(state)

        assert updated["status"] == "running"
        assert updated["started_at"] is not None

        assert state["status"] == "pending"

    def test_missing_research_plan(self):

        nodes = ResearchWorkflowNodes(
            make_engine()
        )

        state = make_running_state()

        result = nodes.researcher_node(state)

        assert result["status"] == "failed"
        assert result["execution_count"] == 0

    def test_missing_research_results(self):

        nodes = ResearchWorkflowNodes(
            make_engine()
        )

        result = nodes.analyst_node(
            make_running_state()
        )

        assert result["status"] == "failed"

    def test_missing_analysis(self):

        nodes = ResearchWorkflowNodes(
            make_engine()
        )

        result = nodes.critic_node(
            make_running_state()
        )

        assert result["status"] == "failed"

    def test_missing_verifier_inputs(self):

        nodes = ResearchWorkflowNodes(
            make_engine()
        )

        result = nodes.verifier_node(
            make_running_state()
        )

        assert result["status"] == "failed"

    def test_missing_synthesizer_inputs(self):

        nodes = ResearchWorkflowNodes(
            make_engine()
        )

        result = nodes.synthesizer_node(
            make_running_state()
        )

        assert result["status"] == "failed"

    def test_finalize_without_report(self):

        nodes = ResearchWorkflowNodes(
            make_engine()
        )

        result = nodes.finalize_node(
            make_running_state()
        )

        assert result["status"] == "failed"

    def test_finalize_failed_state(self):

        nodes = ResearchWorkflowNodes(
            make_engine()
        )

        state = make_running_state()

        state["status"] = "failed"

        result = nodes.finalize_node(state)

        assert result["status"] == "failed"


# =========================================
# END-TO-END WORKFLOW TESTING
# =========================================

class TestWorkflowIntegration:

    def test_graph_compilation(self):

        workflow = ResearchWorkflow(
            make_engine()
        )

        assert workflow.graph is not None

    def test_registered_nodes(self):

        workflow = ResearchWorkflow(
            make_engine()
        )

        nodes = set(
            workflow.graph.get_graph().nodes
        )

        assert nodes == {
            "__start__",
            "initialize",
            "planner",
            "researcher",
            "analyst",
            "critic",
            "revision",
            "verifier",
            "synthesizer",
            "finalize",
            "__end__",
        }

    def test_mermaid_definition(self):

        workflow = ResearchWorkflow(
            make_engine()
        )

        definition = workflow.get_graph_definition()

        assert "analyst" in definition
        assert "critic" in definition
        assert "revision" in definition

    def test_successful_workflow(self):

        engine = create_revision_engine(
            make_completed_response_sequence()
        )

        workflow = ResearchWorkflow(engine)

        result = workflow.run(
            deepcopy(objective)
        )

        assert result["status"] == "completed"
        assert result["execution_count"] == 7
        assert result["revision_count"] == 0
        assert result["errors"] == []

        assert engine.generate_structured.call_count == 7

    def test_planner_failure(self):

        engine = make_engine()

        engine.generate_structured.side_effect = (
            RuntimeError("Model unavailable.")
        )

        workflow = ResearchWorkflow(engine)

        result = workflow.run(objective)

        assert result["status"] == "failed"
        assert result["execution_count"] == 1
        assert result["current_agent"] == "planner"
        assert result["report"] is None
        assert len(result["errors"]) == 1

        assert engine.generate_structured.call_count == 1

    def test_partial_research_failure(self):

        engine = make_engine()

        engine.generate_structured.side_effect = [
            make_response(
                ResearchPlan,
                make_plan(),
            ),
            make_response(
                ResearchResult,
                research_results[0],
            ),
            RuntimeError("Research inference failed."),
        ]

        workflow = ResearchWorkflow(engine)

        result = workflow.run(objective)

        assert result["status"] == "failed"
        assert result["execution_count"] == 3
        assert result["current_agent"] == "researcher"
        assert len(result["research_results"]) == 1
        assert result["analysis"] is None
        assert result["report"] is None

        assert engine.generate_structured.call_count == 3

    @pytest.mark.parametrize(
        "failure_index,agent_name",
        [
            (3, "analyst"),
            (4, "critic"),
            (5, "verifier"),
            (6, "synthesizer"),
        ],
    )
    def test_downstream_failure(
        self,
        failure_index,
        agent_name,
    ):

        engine = make_engine()

        responses = make_completed_response_sequence()

        engine.generate_structured.side_effect = [
            make_response(schema, data)
            for schema, data in responses[:failure_index]
        ] + [
            RuntimeError("Simulated agent failure.")
        ]

        workflow = ResearchWorkflow(engine)

        result = workflow.run(objective)

        assert result["status"] == "failed"

        assert (
            result["execution_count"]
            == failure_index + 1
        )

        assert result["current_agent"] == agent_name
        assert result["report"] is None
        assert len(result["errors"]) == 1

        assert (
            engine.generate_structured.call_count
            == failure_index + 1
        )

    def test_execution_budget_exhaustion(self):

        engine = create_revision_engine(
            make_completed_response_sequence()
        )

        workflow = ResearchWorkflow(
            engine,
            max_executions=1,
        )

        result = workflow.run(objective)

        assert result["status"] == "failed"
        assert result["execution_count"] == 1
        assert result["report"] is None

        assert engine.generate_structured.call_count == 1

    def test_exact_completion_budget(self):

        responses = initial_responses() + [
            (CritiqueResult, critique),
            (
                VerificationResult,
                make_updated_verification(analysis),
            ),
            (
                ResearchReport,
                make_updated_report(
                    analysis,
                    critique,
                ),
            ),
        ]

        engine = create_revision_engine(responses)

        workflow = ResearchWorkflow(
            engine,
            max_executions=7,
        )

        result = workflow.run(objective)

        assert result["status"] == "completed"
        assert result["execution_count"] == 7
        assert result["revision_count"] == 0

        assert (
            result["revision_stop_reason"]
            == "insufficient_execution_budget"
        )

    def test_insufficient_finalization_budget(self):

        engine = create_revision_engine(
            make_completed_response_sequence()
        )

        workflow = ResearchWorkflow(
            engine,
            max_executions=6,
        )

        result = workflow.run(objective)

        assert result["status"] == "failed"
        assert result["execution_count"] == 5

        assert result["report"] is None

        assert (
            result["revision_stop_reason"]
            == "insufficient_execution_budget"
        )

    def test_revision_failure(self):

        engine = make_engine()

        responses = initial_responses() + [
            (CritiqueResult, critique),
        ]

        engine.generate_structured.side_effect = [
            make_response(schema, data)
            for schema, data in responses
        ] + [
            RuntimeError("Revision inference failed.")
        ]

        workflow = ResearchWorkflow(engine)

        result = workflow.run(objective)

        assert result["status"] == "failed"
        assert result["execution_count"] == 6
        assert result["revision_count"] == 1
        assert result["current_agent"] == "analyst"

        assert result["report"] is None

        assert len(result["revision_history"]) == 1

    def test_invalid_objective_prevents_inference(self):

        engine = make_engine()

        workflow = ResearchWorkflow(engine)

        with pytest.raises(ValidationError):

            workflow.run("AI")

        engine.generate_structured.assert_not_called()

    def test_workflow_metrics(self):

        engine = create_revision_engine(
            make_completed_response_sequence()
        )

        workflow = ResearchWorkflow(engine)

        state = workflow.run(objective)

        metrics = workflow.get_metrics(state)

        assert metrics["agent_executions"] == 7
        assert metrics["successful_executions"] == 7
        assert metrics["failed_executions"] == 0
        assert metrics["total_prompt_tokens"] == 700
        assert metrics["total_completion_tokens"] == 350
        assert metrics["total_inference_attempts"] == 7
        assert metrics["completed_agent_types"] == 6

    def test_workflow_state_isolation(self):

        engine = make_engine()

        responses = make_completed_response_sequence()

        engine.generate_structured.side_effect = [
            make_response(schema, data)
            for schema, data in responses + responses
        ]

        workflow = ResearchWorkflow(engine)

        first = workflow.run(objective)

        second = workflow.run(objective)

        assert first["status"] == "completed"
        assert second["status"] == "completed"

        assert first["execution_count"] == 7
        assert second["execution_count"] == 7

        assert first["report"] is not second["report"]

        assert (
            first["execution_history"]
            is not second["execution_history"]
        )

        assert engine.generate_structured.call_count == 14


# =========================================
# REVISION INTEGRATION REGRESSION TESTS
# =========================================

class TestRevisionIntegration:

    def test_successful_revision(self):

        from tests.live_workflow_revision import (
            test_successful_revision,
        )

        test_successful_revision()

    def test_revision_limit(self):

        from tests.live_workflow_revision import (
            test_revision_limit,
        )

        test_revision_limit()

    def test_missing_evidence_only(self):

        from tests.live_workflow_revision import (
            test_missing_evidence_only,
        )

        test_missing_evidence_only()
