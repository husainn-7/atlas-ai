
from threading import Lock

from core.config import (
    PRIMARY_MODEL,
    LIGHTWEIGHT_MODEL,
    MAX_AGENT_EXECUTIONS,
)

from core.llm import LLMEngine

from core.schemas import (
    StructuredAnswer,
    ResearchObjective,
)

from workflows.graph import ResearchWorkflow

from research.search import AcademicSearchEngine


class ResearchServiceError(Exception):
    pass


class ResearchBusyError(ResearchServiceError):
    pass


class ResearchService:

    def __init__(self):

        self._engines = {}
        self._inference_lock = Lock()
        self._academic_lock = Lock()

    def get_engine(self, model="light"):

        models = {
            "primary": PRIMARY_MODEL,
            "light": LIGHTWEIGHT_MODEL,
        }

        if model not in models:

            raise ResearchServiceError(
                "Unsupported language model."
            )

        name = models[model]

        if name not in self._engines:

            self._engines[name] = LLMEngine(
                model=name
            )

        return self._engines[name]

    def health(self, model="light"):

        engine = self.get_engine(model)

        return engine.health_check()

    def structured_research(self, request):

        if not self._inference_lock.acquire(
            blocking=False
        ):

            raise ResearchBusyError(
                "Another inference operation is running."
            )

        try:

            from main import STRUCTURED_PROMPT

            objective = ResearchObjective(
                objective=request.objective,
            )

            engine = self.get_engine(
                request.model
            )

            result = engine.generate_structured(
                system_prompt=STRUCTURED_PROMPT,
                user_prompt=objective.objective,
                schema=StructuredAnswer,
                temperature=0.1,
                max_tokens=600,
            )

            answer = StructuredAnswer.model_validate(
                result["data"]
            )

            return {
                "query": objective.objective,
                "model": engine.model,
                "result": answer.model_dump(
                    mode="json"
                ),
                "metrics": {
                    "duration_seconds": result.get(
                        "duration_seconds"
                    ),
                    "prompt_tokens": result.get(
                        "prompt_tokens"
                    ),
                    "completion_tokens": result.get(
                        "completion_tokens"
                    ),
                    "attempts": result.get(
                        "attempts"
                    ),
                },
                "independently_verified": False,
            }

        finally:

            self._inference_lock.release()

    def workflow_research(self, request):

        if request.confirmed is not True:

            raise ResearchServiceError(
                "Workflow execution requires confirmation."
            )

        if not self._inference_lock.acquire(
            blocking=False
        ):

            raise ResearchBusyError(
                "Another inference operation is running."
            )

        try:

            engine = self.get_engine(
                request.model
            )

            objective = ResearchObjective(
                objective=request.objective,
                depth=request.depth,
            )

            workflow = ResearchWorkflow(
                engine=engine,
                max_executions=MAX_AGENT_EXECUTIONS,
                max_revisions=request.max_revisions,
                enable_checkpoints=False,
            )

            state = workflow.run(objective)

            if state["status"] == "failed":

                raise ResearchServiceError(
                    "Research workflow failed."
                )

            report = state.get("report")

            if report is None:

                raise ResearchServiceError(
                    "No research report was produced."
                )

            return {
                "query": objective.objective,
                "model": engine.model,
                "result": report.model_dump(
                    mode="json"
                ),
                "metrics": workflow.get_metrics(
                    state
                ),
                "independently_verified": False,
            }

        finally:

            self._inference_lock.release()


    def academic_search(
        self,
        request,
        *,
        confirmed=False,
    ):

        if confirmed is not True:

            raise ResearchServiceError(
                "External academic search "
                "requires confirmation."
            )

        if not self._academic_lock.acquire(
            blocking=False
        ):

            raise ResearchBusyError(
                "Another academic search is running."
            )

        try:

            engine = AcademicSearchEngine()

            result = engine.search(
                request,
                confirmed=True,
            )

            return result.model_dump(
                mode="json"
            )

        finally:

            self._academic_lock.release()
