
import time

from copy import deepcopy

from agents.planner import PlannerAgent
from agents.researcher import ResearcherAgent
from agents.analyst import AnalystAgent
from agents.critic import CriticAgent
from agents.verifier import VerifierAgent
from agents.synthesizer import SynthesizerAgent

from core.llm import LLMEngine

from core.config import MAX_AGENT_EXECUTIONS

from core.schemas import (
    ResearchPlan,
    ResearchResult,
    AnalysisResult,
    CritiqueResult,
    VerificationResult,
    ResearchReport,
)

from workflows.state import ResearchWorkflowState

from workflows.executor import (
    AgentExecutor,
    WorkflowExecutionError,
)


# =========================================
# RESEARCH WORKFLOW NODES
# =========================================

class ResearchWorkflowNodes:

    def __init__(
        self,
        engine: LLMEngine,
        max_executions: int = MAX_AGENT_EXECUTIONS,
    ):

        self.engine = engine

        self.executor = AgentExecutor(
            max_executions=max_executions
        )

        self.planner = PlannerAgent(engine)

        self.researcher = ResearcherAgent(engine)

        self.analyst = AnalystAgent(engine)

        self.critic = CriticAgent(engine)

        self.verifier = VerifierAgent(engine)

        self.synthesizer = SynthesizerAgent(engine)

    # =====================================
    # WORKFLOW INITIALIZATION
    # =====================================

    def initialize_node(
        self,
        state: ResearchWorkflowState,
    ) -> dict:

        if state["status"] != "pending":

            raise WorkflowExecutionError(
                "Only pending workflows can be initialized."
            )

        return {
            "status": "running",
            "started_at": time.perf_counter(),
            "finished_at": None,
        }

    # =====================================
    # PLANNER NODE
    # =====================================

    def planner_node(
        self,
        state: ResearchWorkflowState,
    ) -> dict:

        updated = deepcopy(state)

        try:

            updated["plan"] = self.executor.execute(
                state=updated,
                agent=self.planner,
                input_data=updated["objective"],
                output_schema=ResearchPlan,
            )

        except Exception as exception:

            if updated["status"] != "failed":

                self.executor.record_failure(
                    updated,
                    "planner",
                    exception,
                )

        return updated

    # =====================================
    # RESEARCHER NODE
    # =====================================

    def researcher_node(
        self,
        state: ResearchWorkflowState,
    ) -> dict:

        updated = deepcopy(state)

        try:

            plan = updated["plan"]

            if plan is None:

                raise WorkflowExecutionError(
                    "Research plan is unavailable."
                )

            required_executions = len(plan.tasks)

            if (
                self.executor.remaining_executions(
                    updated
                )
                < required_executions
            ):

                raise WorkflowExecutionError(
                    "Insufficient execution budget "
                    "for the research plan."
                )

            updated["research_results"] = []

            for task in plan.tasks:

                research_result = self.executor.execute(
                    state=updated,
                    agent=self.researcher,
                    input_data={
                        "objective": updated["objective"],
                        "task": task,
                    },
                    output_schema=ResearchResult,
                )

                updated["research_results"] = (
                    updated["research_results"]
                    + [research_result]
                )

        except Exception as exception:

            if updated["status"] != "failed":

                self.executor.record_failure(
                    updated,
                    "researcher",
                    exception,
                )

        return updated

    # =====================================
    # REVISION-AWARE ANALYST NODE
    # =====================================

    def analyst_node(
        self,
        state: ResearchWorkflowState,
    ) -> dict:

        updated = deepcopy(state)

        try:

            if not updated["research_results"]:

                raise WorkflowExecutionError(
                    "Research results are unavailable."
                )

            if updated["revision_feedback"]:

                if updated["analysis"] is None:

                    raise WorkflowExecutionError(
                        "Previous analysis is unavailable."
                    )

                updated["analysis"] = self.executor.execute(
                    state=updated,
                    agent=self.analyst,
                    input_data={
                        "objective": updated["objective"],
                        "research_results": (
                            updated["research_results"]
                        ),
                        "previous_analysis": (
                            updated["analysis"]
                        ),
                        "revision_feedback": (
                            updated["revision_feedback"]
                        ),
                    },
                    output_schema=AnalysisResult,
                    operation=self.analyst.revise,
                )

                updated["revision_feedback"] = []

            else:

                updated["analysis"] = self.executor.execute(
                    state=updated,
                    agent=self.analyst,
                    input_data={
                        "objective": updated["objective"],
                        "research_results": (
                            updated["research_results"]
                        ),
                    },
                    output_schema=AnalysisResult,
                )

        except Exception as exception:

            if updated["status"] != "failed":

                self.executor.record_failure(
                    updated,
                    "analyst",
                    exception,
                )

        return updated

    # =====================================
    # CRITIC NODE
    # =====================================

    def critic_node(
        self,
        state: ResearchWorkflowState,
    ) -> dict:

        updated = deepcopy(state)

        try:

            if updated["analysis"] is None:

                raise WorkflowExecutionError(
                    "Analytical results are unavailable."
                )

            updated["critique"] = self.executor.execute(
                state=updated,
                agent=self.critic,
                input_data={
                    "objective": updated["objective"],
                    "research_results": (
                        updated["research_results"]
                    ),
                    "analysis": updated["analysis"],
                },
                output_schema=CritiqueResult,
            )

            updated["revision_history"] = (
                updated["revision_history"]
                + [updated["critique"]]
            )

        except Exception as exception:

            if updated["status"] != "failed":

                self.executor.record_failure(
                    updated,
                    "critic",
                    exception,
                )

        return updated

    # =====================================
    # VERIFIER NODE
    # =====================================

    def verifier_node(
        self,
        state: ResearchWorkflowState,
    ) -> dict:

        updated = deepcopy(state)

        try:

            if (
                updated["analysis"] is None
                or updated["critique"] is None
            ):

                raise WorkflowExecutionError(
                    "Analysis or critique is unavailable."
                )

            updated["verification"] = (
                self.executor.execute(
                    state=updated,
                    agent=self.verifier,
                    input_data={
                        "objective": updated["objective"],
                        "research_results": (
                            updated["research_results"]
                        ),
                        "analysis": updated["analysis"],
                        "critique": updated["critique"],
                    },
                    output_schema=VerificationResult,
                )
            )

        except Exception as exception:

            if updated["status"] != "failed":

                self.executor.record_failure(
                    updated,
                    "verifier",
                    exception,
                )

        return updated

    # =====================================
    # SYNTHESIZER NODE
    # =====================================

    def synthesizer_node(
        self,
        state: ResearchWorkflowState,
    ) -> dict:

        updated = deepcopy(state)

        try:

            if (
                updated["analysis"] is None
                or updated["critique"] is None
                or updated["verification"] is None
            ):

                raise WorkflowExecutionError(
                    "Required upstream outputs "
                    "are unavailable."
                )

            updated["report"] = self.executor.execute(
                state=updated,
                agent=self.synthesizer,
                input_data={
                    "objective": updated["objective"],
                    "research_results": (
                        updated["research_results"]
                    ),
                    "analysis": updated["analysis"],
                    "critique": updated["critique"],
                    "verification": (
                        updated["verification"]
                    ),
                },
                output_schema=ResearchReport,
            )

        except Exception as exception:

            if updated["status"] != "failed":

                self.executor.record_failure(
                    updated,
                    "synthesizer",
                    exception,
                )

        return updated

    # =====================================
    # WORKFLOW FINALIZATION
    # =====================================

    def finalize_node(
        self,
        state: ResearchWorkflowState,
    ) -> dict:

        updated = deepcopy(state)

        if updated["status"] == "failed":

            return updated

        if (
            updated["status"] != "running"
            or updated["report"] is None
        ):

            self.executor.record_failure(
                updated,
                "workflow",
                WorkflowExecutionError(
                    "Workflow cannot complete "
                    "without a research report."
                ),
            )

            return updated

        updated["status"] = "completed"

        updated["current_agent"] = None

        updated["finished_at"] = time.perf_counter()

        return updated
