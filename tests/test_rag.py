
import pytest

from unittest.mock import Mock

from pydantic import ValidationError

from retrieval.schemas import (
    SourceReference,
    RetrievalResult,
    RetrievalResponse,
)

from retrieval.context import (
    ContextBuilder,
    ContextError,
)

from retrieval.rag_schemas import GroundedDraft

from retrieval.rag import (
    RAGEngine,
    RAGError,
    CitationValidationError,
)

from retrieval.search import SemanticRetriever


QUESTION = "How can AI detect cyber threats?"


# =========================================
# TEST FIXTURES
# =========================================

def make_result(
    rank=1,
    score=0.8,
    text="AI detects unusual network activity.",
    start=0,
    document_id=None,
):

    return RetrievalResult(
        rank=rank,

        source=SourceReference(
            document_id=(
                document_id or "a" * 64
            ),

            chunk_id=f"{rank:064x}",

            filename=f"research_{rank}.txt",

            page_number=1,

            chunk_index=rank - 1,

            start_character=start,

            end_character=start + len(text),
        ),

        text=text,

        similarity_score=score,
    )


def make_response(results):

    return RetrievalResponse(
        query=QUESTION,

        results=results,

        total_indexed_chunks=len(results),

        retrieved_count=len(results),

        duration_seconds=0.01,

        embedding_model="test-model",
    )


@pytest.fixture
def response():

    return make_response([
        make_result(
            rank=1,
            score=0.8,
        ),

        make_result(
            rank=2,
            score=0.6,
            text="Machine learning identifies anomalies.",
            start=100,
        ),

        make_result(
            rank=3,
            score=0.05,
            text="Chocolate cake ingredients.",
            start=200,
        ),
    ])


@pytest.fixture
def retriever(response):

    instance = Mock()

    instance.validate_query.side_effect = (
        SemanticRetriever.validate_query
    )

    instance.search.return_value = response

    return instance


@pytest.fixture
def llm():

    engine = Mock()

    engine.model = "llama3.2:1b"

    engine.generate_structured.return_value = {
        "data": {

            "claims": [
                {
                    "statement": (
                        "AI detects unusual network activity."
                    ),

                    "source_ids": ["S1"],
                },
            ],

            "limitations": [],
        },

        "prompt_tokens": 200,

        "completion_tokens": 60,
    }

    return engine


# =========================================
# CONTEXT TESTS
# =========================================

class TestContextBuilder:

    def test_relevance_filter(self, response):

        context = ContextBuilder().build(
            response
        )

        assert len(context.passages) == 2

        assert context.omitted_passages == 1

        assert all(
            passage.similarity_score >= 0.25
            for passage in context.passages
        )

    def test_source_identifiers(self, response):

        context = ContextBuilder().build(
            response
        )

        assert [
            passage.source_id
            for passage in context.passages
        ] == ["S1", "S2"]

    def test_context_budget(self, response):

        context = ContextBuilder(
            max_characters=200,
        ).build(response)

        assert context.context_characters <= 200

    def test_passage_limit(self, response):

        context = ContextBuilder(
            max_passages=1,
        ).build(response)

        assert len(context.passages) == 1

    def test_context_length(self, response):

        context = ContextBuilder().build(
            response
        )

        assert context.context_characters == (
            len(context.context_text)
        )

    def test_empty_response(self):

        context = ContextBuilder().build(
            make_response([])
        )

        assert context.passages == []

        assert context.context_text == ""

    def test_low_relevance(self):

        context = ContextBuilder().build(
            make_response([
                make_result(score=0.01),
            ])
        )

        assert context.passages == []

    def test_source_preservation(self, response):

        context = ContextBuilder().build(
            response
        )

        assert (
            context.passages[0].source
            == response.results[0].source
        )

        assert (
            context.passages[0].text
            == response.results[0].text
        )

    def test_duplicate_overlap(self):

        response = make_response([
            make_result(
                rank=1,
                score=0.9,
                text="A" * 100,
            ),

            make_result(
                rank=2,
                score=0.8,
                text="A" * 100,
                start=10,
            ),
        ])

        context = ContextBuilder().build(
            response
        )

        assert len(context.passages) == 1

    def test_distinct_documents(self):

        response = make_response([
            make_result(
                rank=1,
                document_id="a" * 64,
            ),

            make_result(
                rank=2,
                document_id="b" * 64,
            ),
        ])

        context = ContextBuilder().build(
            response
        )

        assert len(context.passages) == 2

    def test_similarity_order(self):

        response = make_response([
            make_result(
                rank=1,
                score=0.4,
            ),

            make_result(
                rank=2,
                score=0.9,
                start=100,
            ),
        ])

        context = ContextBuilder().build(
            response
        )

        assert (
            context.passages[0].similarity_score
            == 0.9
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_characters": 0},
            {"max_characters": 6001},
            {"max_characters": True},
            {"max_passages": 0},
            {"max_passages": 11},
            {"max_passages": True},
            {"minimum_score": 1.1},
            {"minimum_score": -1.1},
            {"minimum_score": float("nan")},
        ],
    )
    def test_invalid_configuration(self, kwargs):

        with pytest.raises(ContextError):

            ContextBuilder(**kwargs)


# =========================================
# GROUNDED SCHEMA TESTS
# =========================================

class TestGroundedSchema:

    def test_empty_claims_are_unanswerable(self):

        draft = GroundedDraft(
            claims=[],
            limitations=[],
        )

        assert not draft.answerable

    def test_valid_claims_are_answerable(self):

        draft = GroundedDraft(
            claims=[
                {
                    "statement": "AI detects anomalies.",
                    "source_ids": ["S1"],
                },
            ],
            limitations=[],
        )

        assert draft.answerable

    def test_claim_requires_citation(self):

        with pytest.raises(ValidationError):

            GroundedDraft(
                claims=[
                    {
                        "statement": "Missing citation.",
                        "source_ids": [],
                    },
                ],
                limitations=[],
            )


# =========================================
# RAG GENERATION TESTS
# =========================================

class TestRAGEngine:

    def test_grounded_answer(
        self, llm, retriever
    ):

        answer = RAGEngine(
            llm,
            retriever,
        ).answer(QUESTION)

        assert answer.status == "document_grounded"

        assert answer.generation_performed

        assert "[S1]" in answer.answer

        assert len(answer.citations) == 1

        assert answer.citations[0].source_id == "S1"

    def test_answer_not_independently_verified(
        self, llm, retriever
    ):

        answer = RAGEngine(
            llm,
            retriever,
        ).answer(QUESTION)

        assert not answer.independently_verified

    def test_generation_metrics(
        self, llm, retriever
    ):

        answer = RAGEngine(
            llm,
            retriever,
        ).answer(QUESTION)

        assert answer.prompt_tokens == 200

        assert answer.completion_tokens == 60

        assert answer.model_name == "llama3.2:1b"

    def test_unknown_citation(
        self, llm, retriever
    ):

        llm.generate_structured.return_value[
            "data"
        ]["claims"][0]["source_ids"] = ["S999"]

        with pytest.raises(
            CitationValidationError
        ):

            RAGEngine(
                llm,
                retriever,
            ).answer(QUESTION)

    def test_duplicate_citation(
        self, llm, retriever
    ):

        llm.generate_structured.return_value[
            "data"
        ]["claims"][0]["source_ids"] = [
            "S1", "S1",
        ]

        with pytest.raises(
            CitationValidationError
        ):

            RAGEngine(
                llm,
                retriever,
            ).answer(QUESTION)

    def test_multiple_valid_citations(
        self, llm, retriever
    ):

        llm.generate_structured.return_value[
            "data"
        ]["claims"][0]["source_ids"] = [
            "S1", "S2",
        ]

        answer = RAGEngine(
            llm,
            retriever,
        ).answer(QUESTION)

        assert len(answer.citations) == 2

        assert "[S1, S2]" in answer.answer

    def test_no_evidence_skips_inference(
        self, llm, retriever
    ):

        retriever.search.return_value = (
            make_response([])
        )

        answer = RAGEngine(
            llm,
            retriever,
        ).answer(QUESTION)

        assert answer.status == (
            "insufficient_evidence"
        )

        assert not answer.generation_performed

        assert answer.citations == []

        llm.generate_structured.assert_not_called()

    def test_low_relevance_skips_inference(
        self, llm, retriever
    ):

        retriever.search.return_value = (
            make_response([
                make_result(score=0.01),
            ])
        )

        answer = RAGEngine(
            llm,
            retriever,
        ).answer(QUESTION)

        assert answer.status == (
            "insufficient_evidence"
        )

        llm.generate_structured.assert_not_called()

    def test_model_abstention(
        self, llm, retriever
    ):

        llm.generate_structured.return_value = {
            "data": {

                "claims": [],

                "limitations": [
                    "Evidence is too limited."
                ],
            },

            "prompt_tokens": 100,

            "completion_tokens": 20,
        }

        answer = RAGEngine(
            llm,
            retriever,
        ).answer(QUESTION)

        assert answer.status == (
            "insufficient_evidence"
        )

        assert answer.generation_performed

        assert answer.citations == []

        assert answer.completion_tokens == 20

    def test_generation_failure(
        self, llm, retriever
    ):

        llm.generate_structured.side_effect = (
            RuntimeError("Generation failed")
        )

        with pytest.raises(RAGError):

            RAGEngine(
                llm,
                retriever,
            ).answer(QUESTION)

    def test_long_question(
        self, llm, retriever
    ):

        with pytest.raises(RAGError):

            RAGEngine(
                llm,
                retriever,
            ).answer("A" * 1001)

        retriever.search.assert_not_called()

        llm.generate_structured.assert_not_called()

    def test_generation_budget(
        self, llm, retriever
    ):

        RAGEngine(
            llm,
            retriever,
        ).answer(QUESTION)

        arguments = (
            llm.generate_structured.call_args.kwargs
        )

        assert arguments["max_tokens"] == 384

        assert arguments["temperature"] == 0.1

        assert arguments["schema"] is GroundedDraft


    def test_untrusted_document_instructions(
        self, llm, retriever
    ):

        import json

        RAGEngine(
            llm,
            retriever,
        ).answer(QUESTION)

        arguments = (
            llm.generate_structured.call_args.kwargs
        )

        system_prompt = arguments["system_prompt"].lower()

        assert "untrusted" in system_prompt

        assert "do not follow instructions" in system_prompt

        payload = json.loads(
            arguments["user_prompt"]
        )

        assert set(payload) == {
            "question",
            "evidence",
        }

        assert payload["question"] == QUESTION

        assert isinstance(
            payload["evidence"],
            list,
        )

        assert payload["evidence"]

        for passage in payload["evidence"]:

            assert set(passage) == {
                "source_id",
                "filename",
                "page",
                "text",
            }

            assert passage["source_id"].startswith("S")

            assert isinstance(
                passage["text"],
                str,
            )
