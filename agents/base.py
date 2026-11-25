
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel

from core.config import (
    AGENT_NAMES,
    PROMPTS_DIR,
    REASONING_TEMPERATURE,
    MAX_OUTPUT_TOKENS,
)

from core.llm import LLMEngine

from core.schemas import AgentExecutionMetadata


# =========================================
# AGENT EXCEPTIONS
# =========================================

class AgentError(Exception):
    """Base exception for ATLAS agents."""


class AgentConfigurationError(AgentError):
    """Raised when an agent configuration is invalid."""


class AgentExecutionError(AgentError):
    """Raised when an agent cannot complete its task."""


# =========================================
# ABSTRACT BASE AGENT
# =========================================

class BaseAgent(ABC):

    def __init__(
        self,
        name: str,
        engine: LLMEngine,
        temperature: float = REASONING_TEMPERATURE,
        max_tokens: int = MAX_OUTPUT_TOKENS,
    ):

        if name not in AGENT_NAMES:

            raise AgentConfigurationError(
                f"Unknown agent: {name}"
            )

        if engine is None:

            raise AgentConfigurationError(
                "An LLM engine is required."
            )

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not 0 <= temperature <= 2
        ):

            raise AgentConfigurationError(
                "Temperature must be between 0 and 2."
            )

        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or not 1 <= max_tokens <= MAX_OUTPUT_TOKENS
        ):

            raise AgentConfigurationError(
                "Invalid agent output token limit."
            )

        self.name = name
        self.engine = engine
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.system_prompt = self.load_system_prompt()

    # =====================================
    # PROMPT MANAGEMENT
    # =====================================

    def load_system_prompt(self) -> str:

        prompt_path = (
            PROMPTS_DIR / f"{self.name}.txt"
        )

        if not prompt_path.is_file():

            raise AgentConfigurationError(
                f"Prompt file not found: {prompt_path.name}"
            )

        try:

            content = prompt_path.read_text(
                encoding="utf-8"
            ).strip()

        except (OSError, UnicodeError) as exception:

            raise AgentConfigurationError(
                "Unable to read agent system prompt."
            ) from exception

        if not content:

            raise AgentConfigurationError(
                f"Empty system prompt for {self.name}."
            )

        return content

    # =====================================
    # STRUCTURED INFERENCE
    # =====================================

    def generate_structured(
        self,
        user_prompt: str,
        schema: type[BaseModel],
    ) -> dict:

        try:

            result = self.engine.generate_structured(
                system_prompt=self.system_prompt,
                user_prompt=user_prompt,
                schema=schema,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            validated = schema.model_validate(
                result["data"],
                strict=True,
            )

            metadata = AgentExecutionMetadata(
                agent_name=self.name,
                model=result["model"],
                status="success",
                duration_seconds=result[
                    "duration_seconds"
                ],
                prompt_tokens=result[
                    "prompt_tokens"
                ],
                completion_tokens=result[
                    "completion_tokens"
                ],
                attempts=result["attempts"],
            )

            return {
                "agent": self.name,
                "status": "success",
                "data": validated.model_dump(
                    mode="json"
                ),
                "metadata": metadata.model_dump(
                    mode="json"
                ),
            }

        except Exception as exception:

            raise AgentExecutionError(
                f"{self.name} agent execution failed."
            ) from exception

    # =====================================
    # REQUIRED AGENT INTERFACE
    # =====================================

    @abstractmethod
    def execute(self, input_data) -> dict:

        """
        Execute an agent-specific task.

        Every specialised agent must implement
        this method.
        """

        raise NotImplementedError
