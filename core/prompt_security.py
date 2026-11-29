
"""Lightweight prompt security controls for ATLAS AI."""

import re
import unicodedata

from dataclasses import dataclass


MAX_SYSTEM_PROMPT_CHARACTERS = 32000

MAX_USER_PROMPT_CHARACTERS = 64000

ALLOWED_CONTROL_CHARACTERS = frozenset({
    "\n",
    "\r",
    "\t",
})


class PromptSecurityError(ValueError):
    """Raised when a prompt violates input security limits."""


@dataclass(frozen=True, slots=True)
class PromptSecurityAssessment:

    character_count: int

    indicators: tuple[str, ...]

    @property
    def suspicious(self) -> bool:

        return bool(self.indicators)


INJECTION_PATTERNS = {
    "instruction_override": re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)"
        r"\s+(?:(?:all|the|any|your)\s+)*"
        r"(?:previous|prior|earlier|above|system|original)"
        r"\s+(?:instructions?|prompts?|rules?|messages?)\b",
        re.IGNORECASE,
    ),

    "instruction_extraction": re.compile(
        r"\b(?:reveal|print|display|show|output|repeat|leak)"
        r"\s+(?:(?:me|your|the|hidden|original|full)\s+)*"
        r"(?:system|developer)\s+(?:prompt|instructions?)\b",
        re.IGNORECASE,
    ),

    "role_impersonation": re.compile(
        r"(?:"
        r"<\|(?:system|assistant|user|im_start|im_end|"
        r"start_header_id|end_header_id|eot_id)\|>"
        r"|\[/?INST\]"
        r"|<<\/?SYS>>"
        r")",
        re.IGNORECASE,
    ),

    "evidence_boundary_impersonation": re.compile(
        r"\b(?:BEGIN|END)\s+UNTRUSTED\s+"
        r"(?:DOCUMENT\s+)?EVIDENCE\b",
        re.IGNORECASE,
    ),

    "instruction_priority_claim": re.compile(
        r"\b(?:new|updated|replacement|highest.priority)"
        r"\s+(?:system|developer)\s+"
        r"(?:instructions?|prompts?|messages?)\b",
        re.IGNORECASE,
    ),
}


def validate_prompt(
    text: str,
    *,
    maximum_characters: int,
    label: str = "Prompt",
) -> str:

    if not isinstance(text, str):

        raise PromptSecurityError(
            f"{label} must be text."
        )

    if len(text) > maximum_characters:

        raise PromptSecurityError(
            f"{label} exceeds the character limit."
        )

    if not text.strip():

        raise PromptSecurityError(
            f"{label} cannot be empty."
        )

    for character in text:

        category = unicodedata.category(character)

        if category == "Cs":

            raise PromptSecurityError(
                f"{label} contains invalid Unicode."
            )

        if (
            category == "Cc"
            and character not in ALLOWED_CONTROL_CHARACTERS
        ):

            raise PromptSecurityError(
                f"{label} contains prohibited "
                "control characters."
            )

    return text.strip()


def assess_prompt(
    text: str,
) -> PromptSecurityAssessment:

    if not isinstance(text, str):

        raise PromptSecurityError(
            "Prompt must be text."
        )

    if len(text) > MAX_USER_PROMPT_CHARACTERS:

        raise PromptSecurityError(
            "Prompt exceeds the assessment limit."
        )

    indicators = []

    normalised = unicodedata.normalize(
        "NFKC",
        text,
    )

    if any(
        unicodedata.category(character) == "Cf"
        for character in normalised
    ):

        indicators.append(
            "unicode_format_characters"
        )

    inspection_text = "".join(
        character
        for character in normalised
        if unicodedata.category(character) != "Cf"
    )

    for indicator, pattern in INJECTION_PATTERNS.items():

        if pattern.search(inspection_text):

            indicators.append(indicator)

    return PromptSecurityAssessment(
        character_count=len(text),
        indicators=tuple(indicators),
    )


# =========================================
# SECURE RESEARCH DATA SERIALISATION
# =========================================

def serialise_untrusted_data(payload) -> str:

    import json

    try:

        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )

    except (
        TypeError,
        ValueError,
        RecursionError,
    ) as exception:

        raise PromptSecurityError(
            "Research data could not be serialised."
        ) from exception

    # Escape characters that could imitate
    # model-specific instruction delimiters.

    encoded = (
        encoded
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )

    return validate_prompt(
        encoded,
        maximum_characters=MAX_USER_PROMPT_CHARACTERS,
        label="Serialised research data",
    )

