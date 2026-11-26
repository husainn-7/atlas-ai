
import json

from retrieval.schemas import RetrievalResponse

from retrieval.rag_schemas import (
    EvidencePassage,
    ResearchContext,
)


DEFAULT_CONTEXT_CHARACTERS = 2500

MAX_CONTEXT_CHARACTERS = 6000

DEFAULT_MAX_PASSAGES = 5

DEFAULT_MINIMUM_SCORE = 0.25


# =========================================
# CONTEXT EXCEPTIONS
# =========================================

class ContextError(Exception):
    pass


# =========================================
# CONTEXT CONSTRUCTION
# =========================================

class ContextBuilder:

    def __init__(
        self,
        max_characters: int = DEFAULT_CONTEXT_CHARACTERS,
        max_passages: int = DEFAULT_MAX_PASSAGES,
        minimum_score: float = DEFAULT_MINIMUM_SCORE,
    ):

        if (
            isinstance(max_characters, bool)
            or not isinstance(max_characters, int)
            or not 100 <= max_characters <= MAX_CONTEXT_CHARACTERS
        ):

            raise ContextError(
                "Invalid context character budget."
            )

        if (
            isinstance(max_passages, bool)
            or not isinstance(max_passages, int)
            or not 1 <= max_passages <= 10
        ):

            raise ContextError(
                "Invalid maximum passage count."
            )

        if (
            isinstance(minimum_score, bool)
            or not isinstance(
                minimum_score,
                (int, float),
            )
            or not -1.0 <= minimum_score <= 1.0
        ):

            raise ContextError(
                "Invalid minimum similarity score."
            )

        self.max_characters = max_characters

        self.max_passages = max_passages

        self.minimum_score = minimum_score

    # =====================================
    # EVIDENCE SERIALISATION
    # =====================================

    @staticmethod
    def serialise_passage(
        passage: EvidencePassage,
    ) -> str:

        payload = {
            "source_id": passage.source_id,

            "filename": passage.source.filename,

            "page": passage.source.page_number,

            "text": passage.text,
        }

        return json.dumps(
            payload,
            ensure_ascii=False,
        )

    # =====================================
    # OVERLAPPING PASSAGE DETECTION
    # =====================================

    @staticmethod
    def is_redundant(
        candidate,
        selected: list[EvidencePassage],
    ) -> bool:

        for passage in selected:

            previous = passage.source

            current = candidate.source

            if (
                previous.document_id
                != current.document_id
            ):

                continue

            if (
                previous.page_number
                != current.page_number
            ):

                continue

            if (
                previous.chunk_id
                == current.chunk_id
            ):

                return True

            overlap = max(
                0,
                min(
                    previous.end_character,
                    current.end_character,
                )
                - max(
                    previous.start_character,
                    current.start_character,
                ),
            )

            shortest_length = min(
                previous.end_character
                - previous.start_character,

                current.end_character
                - current.start_character,
            )

            if (
                shortest_length > 0
                and overlap / shortest_length >= 0.8
            ):

                return True

        return False

    # =====================================
    # BUILD RESEARCH CONTEXT
    # =====================================

    def build(
        self,
        response: RetrievalResponse,
    ) -> ResearchContext:

        if not isinstance(
            response,
            RetrievalResponse,
        ):

            raise ContextError(
                "A validated retrieval response "
                "is required."
            )

        passages = []

        blocks = []

        ranked_results = sorted(
            response.results,
            key=lambda result: (
                -result.similarity_score,
                result.rank,
            ),
        )

        for result in ranked_results:

            if len(passages) >= self.max_passages:

                break

            if (
                result.similarity_score
                < self.minimum_score
            ):

                continue

            if self.is_redundant(
                result,
                passages,
            ):

                continue

            passage = EvidencePassage(
                source_id=f"S{len(passages) + 1}",

                source=result.source,

                text=result.text,

                similarity_score=(
                    result.similarity_score
                ),
            )

            block = self.serialise_passage(
                passage
            )

            candidate_context = "\n".join(
                blocks + [block]
            )

            if (
                len(candidate_context)
                > self.max_characters
            ):

                continue

            passages.append(passage)

            blocks.append(block)

        context_text = "\n".join(blocks)

        return ResearchContext(
            query=response.query,

            passages=passages,

            context_text=context_text,

            context_characters=len(context_text),

            omitted_passages=(
                len(response.results)
                - len(passages)
            ),
        )
