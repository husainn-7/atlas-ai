
from pydantic import ValidationError

from core.llm import LLMEngine

from core.config import (
    MAX_AGENT_EXECUTIONS,
    MAX_WORKFLOW_REVISIONS,
)

from core.schemas import (
    ResearchObjective,
    ResearchReport,
)

from workflows.graph import ResearchWorkflow

from workflows.executor import WorkflowError

from workflows.checkpoint import (
    CheckpointError,
    CHECKPOINT_DIR,
)


# =========================================
# RESEARCH REPORT DISPLAY
# =========================================

def display_research_report(
    report: ResearchReport,
) -> None:

    print("\n" + "=" * 70)
    print("ATLAS AI - PRELIMINARY RESEARCH REPORT")
    print("=" * 70)

    print(f"\nTITLE: {report.title}")

    print(f"\nOBJECTIVE:\n{report.objective}")

    print(
        f"\nREPORT STATUS: "
        f"{report.report_status.upper()}"
    )

    print(
        f"EVIDENCE STATUS: "
        f"{report.evidence_status.upper()}"
    )

    print(
        f"OVERALL CONFIDENCE: "
        f"{report.overall_confidence.upper()}"
    )

    print(
        f"OVERALL QUALITY: "
        f"{report.overall_quality.upper()}"
    )

    print("\n" + "-" * 70)
    print("1. EXECUTIVE SUMMARY")
    print("-" * 70)

    print(report.executive_summary)

    print("\n" + "-" * 70)
    print("2. RESEARCH METHODOLOGY")
    print("-" * 70)

    print(report.methodology)

    print("\n" + "-" * 70)
    print("3. KEY FINDINGS")
    print("-" * 70)

    for finding in report.key_findings:

        print(
            f"\nFinding {finding.finding_id}: "
            f"{finding.title}"
        )

        print(finding.conclusion)

        print(
            f"Confidence: "
            f"{finding.confidence.upper()}"
        )

        print(
            f"Evidence: "
            f"{finding.evidence_status.upper()}"
        )

        print(
            "Related research tasks: "
            + ", ".join(
                str(item)
                for item in finding.related_task_ids
            )
        )

        print(
            "Related analytical claims: "
            + ", ".join(
                str(item)
                for item in finding.related_claim_ids
            )
        )

        if finding.limitations:

            print("Limitations:")

            for limitation in finding.limitations:

                print(f"  - {limitation}")

    print("\n" + "-" * 70)
    print("4. ANALYTICAL SUMMARY")
    print("-" * 70)

    print(report.analytical_summary)

    print("\n" + "-" * 70)
    print("5. CRITICAL LIMITATIONS")
    print("-" * 70)

    for index, limitation in enumerate(
        report.critical_limitations,
        start=1,
    ):

        print(f"{index}. {limitation}")

    print("\n" + "-" * 70)
    print("6. KNOWLEDGE GAPS")
    print("-" * 70)

    if report.knowledge_gaps:

        for index, gap in enumerate(
            report.knowledge_gaps,
            start=1,
        ):

            print(f"{index}. {gap}")

    else:

        print("No additional gaps identified.")

    print("\n" + "-" * 70)
    print("7. RESEARCH RECOMMENDATIONS")
    print("-" * 70)

    for recommendation in report.recommendations:

        print(
            f"\nRecommendation "
            f"{recommendation.recommendation_id}"
        )

        print(recommendation.recommendation)

        print(
            f"Rationale: {recommendation.rationale}"
        )

        print(
            f"Priority: "
            f"{recommendation.priority.upper()}"
        )

        print(
            "External evidence required: "
            + (
                "Yes"
                if recommendation.external_evidence_required
                else "No"
            )
        )

    print("\n" + "-" * 70)
    print("8. RESEARCH QUALITY ASSESSMENT")
    print("-" * 70)

    quality = report.quality_assessment

    print(f"Relevance: {quality.relevance}/100")

    print(
        f"Logical consistency: "
        f"{quality.logical_consistency}/100"
    )

    print(
        f"Evidence quality: "
        f"{quality.evidence_quality}/100"
    )

    print(
        f"Completeness: "
        f"{quality.completeness}/100"
    )

    print(
        f"Uncertainty awareness: "
        f"{quality.uncertainty_awareness}/100"
    )

    print(
        "\nQuality scores are heuristic assessments, "
        "not calibrated scientific measurements."
    )

    print("\n" + "-" * 70)
    print("9. VERIFICATION ASSESSMENT")
    print("-" * 70)

    statistics = report.verification_statistics

    print(
        f"Total claims: "
        f"{statistics.total_claims}"
    )

    print(
        f"Verified claims: "
        f"{statistics.verified_claims}"
    )

    print(
        f"Partially verified claims: "
        f"{statistics.partially_verified_claims}"
    )

    print(
        f"Unverified claims: "
        f"{statistics.unverified_claims}"
    )

    print(
        f"Contradicted claims: "
        f"{statistics.contradicted_claims}"
    )

    print(
        f"Available sources: "
        f"{statistics.available_sources}"
    )

    print(
        f"Verification rate: "
        f"{statistics.verification_rate:.2f}%"
    )

    print("\n" + "-" * 70)
    print("10. FINAL CONCLUSION")
    print("-" * 70)

    print(report.conclusion)

    print(
        "\nFurther revision required: "
        + (
            "Yes"
            if report.revision_required
            else "No"
        )
    )

    print(
        "External verification required: "
        + (
            "Yes"
            if report.external_verification_required
            else "No"
        )
    )

    print("\n" + "=" * 70)

    print(
        "NOTICE: This is a preliminary, independently "
        "unverified, model-generated research report."
    )

    print("=" * 70)


# =========================================
# WORKFLOW METRICS DISPLAY
# =========================================

def display_workflow_metrics(metrics: dict) -> None:

    print("\n" + "=" * 70)
    print("ATLAS AI - WORKFLOW PERFORMANCE")
    print("=" * 70)

    print(
        f"Workflow status: "
        f"{metrics['workflow_status']}"
    )

    duration = metrics["duration_seconds"]

    if duration is not None:

        print(
            f"Total duration: {duration:.3f} seconds"
        )

    else:

        print("Total duration: Unavailable")

    print(
        f"Agent invocations: "
        f"{metrics['agent_executions']}"
    )

    print(
        f"Successful executions: "
        f"{metrics['successful_executions']}"
    )

    print(
        f"Failed executions: "
        f"{metrics['failed_executions']}"
    )

    print(
        f"Completed agent types: "
        f"{metrics['completed_agent_types']}"
    )

    print(
        f"Research tasks completed: "
        f"{metrics['research_tasks_completed']}"
    )

    print(
        f"Workflow revisions scheduled: "
        f"{metrics['workflow_revisions']}"
    )

    print(
        f"Prompt tokens: "
        f"{metrics['total_prompt_tokens']}"
    )

    print(
        f"Completion tokens: "
        f"{metrics['total_completion_tokens']}"
    )

    print(
        f"Total inference attempts: "
        f"{metrics['total_inference_attempts']}"
    )

    print(
        f"Total agent duration: "
        f"{metrics['total_agent_duration_seconds']:.3f}"
        " seconds"
    )

    print(
        f"Errors: {metrics['error_count']}"
    )

    reason = metrics["revision_stop_reason"]

    print(
        f"Revision stop reason: "
        f"{reason or 'Not available'}"
    )

    if metrics["failed_executions"]:

        print(
            "\nNOTICE: Failed inference token counts "
            "and attempt counts may be incomplete."
        )

    print("=" * 70)


# =========================================
# RESEARCH DEPTH SELECTION
# =========================================

def select_research_depth() -> str:

    print("\nSelect research depth:")

    print("1. Quick    - 2 research tasks")
    print("2. Standard - 3 to 4 research tasks")
    print("3. Deep     - 5 research tasks")

    options = {
        "1": "quick",
        "2": "standard",
        "3": "deep",
        "": "quick",
    }

    while True:

        choice = input(
            "\nResearch depth [1]: "
        ).strip()

        if choice in options:

            return options[choice]

        print(
            "Invalid selection. "
            "Please enter 1, 2 or 3."
        )


# =========================================
# REVISION LIMIT SELECTION
# =========================================

def select_revision_limit() -> int:

    print("\nConfigure automatic revisions:")

    print("0. Disabled")
    print("1. Maximum one revision")
    print("2. Maximum two revisions")

    while True:

        choice = input(
            "\nRevision limit [0]: "
        ).strip()

        if not choice:

            return 0

        if choice in {
            str(value)
            for value in range(
                MAX_WORKFLOW_REVISIONS + 1
            )
        }:

            return int(choice)

        print("Invalid revision limit.")


# =========================================
# CHECKPOINT CONFIGURATION
# =========================================

def select_checkpoint_mode() -> bool:

    print("\nPersistent workflow checkpoints:")

    print(
        "Checkpoints preserve completed research "
        "if a later agent fails."
    )

    print(
        "Research objectives and intermediate results "
        "will be stored locally as unencrypted JSON."
    )

    print(f"Storage location: {CHECKPOINT_DIR}")

    while True:

        choice = input(
            "\nEnable persistent checkpoints? [y/N]: "
        ).strip().lower()

        if choice in {"y", "yes"}:

            return True

        if choice in {"", "n", "no"}:

            return False

        print("Please enter y or n.")


# =========================================
# WORKFLOW ERROR DISPLAY
# =========================================

def display_workflow_errors(state: dict) -> None:

    print("\n" + "=" * 70)
    print("ATLAS AI - WORKFLOW FAILED")
    print("=" * 70)

    for error in state["errors"]:

        print(f"\nAgent: {error['agent']}")

        print(
            f"Error type: "
            f"{error['error_type']}"
        )

        print(f"Message: {error['message']}")

    print(
        "\nResearch tasks preserved: "
        f"{len(state['research_results'])}"
    )

    print(
        "\nNo complete research report was produced."
    )

    print("=" * 70)


# =========================================
# CHECKPOINT AVAILABILITY DISPLAY
# =========================================

def display_checkpoint_status(workflow) -> None:

    if workflow is None:

        return

    if not workflow.enable_checkpoints:

        return

    if workflow.run_id is None:

        return

    try:

        manager = workflow.checkpoint_manager

        if manager is None:

            return

        checkpoint = manager.load(
            workflow.run_id
        )

        print("\n" + "-" * 70)
        print("SAVED WORKFLOW CHECKPOINT")
        print("-" * 70)

        print(f"Workflow ID: {workflow.run_id}")

        print(
            f"Saved status: "
            f"{checkpoint['state']['status']}"
        )

        print(
            f"Resume node: "
            f"{checkpoint['next_node']}"
        )

        print(
            "Saved agent invocations: "
            f"{checkpoint['state']['execution_count']}"
        )

        print(
            "Saved research tasks: "
            f"{len(checkpoint['state']['research_results'])}"
        )

        print(
            "\nUse /checkpoints to list saved workflows."
        )

        print(
            "Use /resume to restore this workflow."
        )

        print("-" * 70)

    except (CheckpointError, OSError) as exception:

        print(
            "\nUnable to confirm checkpoint availability: "
            f"{exception}"
        )


# =========================================
# INTERACTIVE MULTI-AGENT RESEARCH
# =========================================

def handle_multi_agent_research(
    engine: LLMEngine,
) -> None:

    workflow = None

    print("\n" + "=" * 70)
    print("ATLAS AI - MULTI-AGENT RESEARCH")
    print("=" * 70)

    print(f"\nActive model: {engine.model}")

    print(
        "Research is currently based on local "
        "language model knowledge."
    )

    print(
        "Independent external evidence retrieval "
        "is not yet available."
    )

    try:

        raw_objective = input(
            "\nEnter research objective: "
        ).strip()

        objective = ResearchObjective(
            objective=raw_objective,
            depth="quick",
        )

        depth = select_research_depth()

        max_revisions = select_revision_limit()

        enable_checkpoints = (
            select_checkpoint_mode()
        )

        objective = ResearchObjective(
            objective=objective.objective,
            depth=depth,
        )

        print("\nResearch configuration:")

        print(
            f"Objective: {objective.objective}"
        )

        print(f"Depth: {objective.depth}")

        print(f"Model: {engine.model}")

        print(
            f"Maximum revisions: {max_revisions}"
        )

        print(
            f"Maximum agent invocations: "
            f"{MAX_AGENT_EXECUTIONS}"
        )

        print(
            "Persistent checkpoints: "
            + (
                "Enabled"
                if enable_checkpoints
                else "Disabled"
            )
        )

        print(
            "\nLocal inference may take considerable "
            "time depending on your hardware."
        )

        confirmation = input(
            "\nStart research? [y/N]: "
        ).strip().lower()

        if confirmation not in {"y", "yes"}:

            print("\nResearch cancelled.")

            return

        health = engine.health_check()

        if not health["service_available"]:

            print("\nOllama service is unavailable.")

            return

        if not health["model_available"]:

            print(
                "\nThe configured model "
                "is unavailable."
            )

            return

        workflow = ResearchWorkflow(
            engine=engine,
            max_executions=MAX_AGENT_EXECUTIONS,
            max_revisions=max_revisions,
            enable_checkpoints=enable_checkpoints,
        )

        print("\nExecuting research workflow...")

        print(
            "Planner -> Researcher -> Analyst -> "
            "Critic -> Verifier -> Synthesizer"
        )

        print(
            "Analyst-Critic revision loops may run "
            "when enabled."
        )

        if enable_checkpoints:

            print(
                "\nCheckpoint storage is enabled."
            )

            print(
                "Completed graph nodes will be "
                "saved to local storage."
            )

        state = workflow.run(objective)

        metrics = workflow.get_metrics(state)

        if state["status"] == "failed":

            display_workflow_errors(state)

            display_workflow_metrics(metrics)

            display_checkpoint_status(workflow)

            return

        report = state["report"]

        if report is None:

            print(
                "\nWorkflow completed without a report."
            )

            display_checkpoint_status(workflow)

            return

        display_research_report(report)

        display_workflow_metrics(metrics)

        display_checkpoint_status(workflow)

        print("\nResearch workflow completed.")

        return report, report.objective

    except ValidationError as exception:

        print("\nInvalid research configuration.")

        print(str(exception))

    except CheckpointError as exception:

        print(f"\nCheckpoint error: {exception}")

        display_checkpoint_status(workflow)

    except WorkflowError as exception:

        print(f"\nWorkflow error: {exception}")

        display_checkpoint_status(workflow)

    except (KeyboardInterrupt, EOFError):

        print("\nResearch interrupted.")

        display_checkpoint_status(workflow)

    except Exception as exception:

        print(
            "\nUnexpected research error: "
            f"{type(exception).__name__}: "
            f"{exception}"
        )

        display_checkpoint_status(workflow)


# =========================================
# GRAPH DEFINITION DISPLAY
# =========================================

def display_workflow_graph(
    engine: LLMEngine,
) -> None:

    workflow = ResearchWorkflow(engine)

    print("\n" + "=" * 70)
    print("ATLAS AI - WORKFLOW GRAPH")
    print("=" * 70)

    print(workflow.get_graph_definition())


# =========================================
# STANDALONE CLI EXECUTION
# =========================================

def main():

    from core.config import LIGHTWEIGHT_MODEL

    engine = LLMEngine(
        model=LIGHTWEIGHT_MODEL
    )

    handle_multi_agent_research(engine)


if __name__ == "__main__":

    main()
