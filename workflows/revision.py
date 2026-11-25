
from core.config import MAX_WORKFLOW_REVISIONS

from core.schemas import CritiqueResult

from workflows.state import ResearchWorkflowState


# =========================================
# REVISION POLICY CONSTANTS
# =========================================

ACTIONABLE_CATEGORIES = frozenset({
    "unsupported_claim",
    "logical_fallacy",
    "overconfidence",
    "inconsistency",
    "bias",
})

ACTIONABLE_SEVERITIES = frozenset({
    "medium",
    "high",
    "critical",
})


# Reserve executions for:
#
# 1. Revised Analyst
# 2. Updated Critic
# 3. Verifier
# 4. Synthesizer

MINIMUM_REVISION_BUDGET = 4


# =========================================
# REVISION CONTROLLER
# =========================================

class RevisionController:

    def __init__(
        self,
        max_revisions: int = MAX_WORKFLOW_REVISIONS,
    ):

        if (
            isinstance(max_revisions, bool)
            or not isinstance(max_revisions, int)
            or not 0 <= max_revisions
            <= MAX_WORKFLOW_REVISIONS
        ):

            raise ValueError(
                "Invalid workflow revision limit."
            )

        self.max_revisions = max_revisions

    # =====================================
    # ACTIONABLE FEEDBACK EXTRACTION
    # =====================================

    def extract_feedback(
        self,
        critique: CritiqueResult,
    ) -> list[str]:

        severity_rank = {
            "low": 0,
            "medium": 1,
            "high": 2,
            "critical": 3,
        }

        actionable_issues = [
            issue
            for issue in critique.issues
            if (
                issue.category
                in ACTIONABLE_CATEGORIES

                and issue.severity
                in ACTIONABLE_SEVERITIES
            )
        ]

        actionable_issues.sort(
            key=lambda issue: severity_rank[
                issue.severity
            ],
            reverse=True,
        )

        feedback = []

        for issue in actionable_issues:

            recommendation = (
                f"[{issue.severity.upper()}] "
                f"{issue.description[:150]} "
                f"Revision: {issue.recommendation[:150]}"
            )

            if recommendation not in feedback:

                feedback.append(recommendation)

        return feedback[:5]

    # =====================================
    # REVISION DECISION
    # =====================================

    def evaluate(
        self,
        state: ResearchWorkflowState,
        remaining_executions: int,
    ) -> dict:

        if state["status"] != "running":

            return {
                "revise": False,
                "reason": "workflow_not_running",
                "feedback": [],
            }

        critique = state["critique"]

        if critique is None:

            return {
                "revise": False,
                "reason": "critique_unavailable",
                "feedback": [],
            }

        if not critique.revision_required:

            return {
                "revise": False,
                "reason": "revision_not_required",
                "feedback": [],
            }

        feedback = self.extract_feedback(
            critique
        )

        if not feedback:

            return {
                "revise": False,
                "reason": "no_actionable_feedback",
                "feedback": [],
            }

        if (
            state["revision_count"]
            >= self.max_revisions
        ):

            return {
                "revise": False,
                "reason": "revision_limit_reached",
                "feedback": [],
            }

        if (
            remaining_executions
            < MINIMUM_REVISION_BUDGET
        ):

            return {
                "revise": False,
                "reason": "insufficient_execution_budget",
                "feedback": [],
            }

        return {
            "revise": True,
            "reason": "actionable_revision_required",
            "feedback": feedback,
        }
