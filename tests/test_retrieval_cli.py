
from unittest.mock import Mock, patch

import pytest

from retrieval.cli import (
    prepare_retriever,
    handle_index_build,
    handle_semantic_search,
    handle_rag_query,
    display_retrieval_error,
)

from retrieval.search import RetrievalError

from tests.test_rag import (
    QUESTION,
    make_result,
    make_response,
)


@pytest.fixture
def retriever():

    instance = Mock()

    instance.load_index.return_value = True

    instance.is_index_current.return_value = True

    instance.vector_store.is_empty = False

    instance.embedding_engine.model_name = (
        "test-embedding-model"
    )

    instance.embedding_engine.device = "cpu"

    instance.registry.list_documents.return_value = [
        {
            "filename": "research.txt",
            "total_chunks": 1,
        },
    ]

    instance.validate_query.side_effect = (
        lambda query: query.strip()
    )

    instance.build_index.return_value = {
        "index_type": "FAISS IndexFlatIP",
        "similarity_metric": "cosine",
        "indexed_documents": 1,
        "total_vectors": 1,
        "dimensions": 384,
        "raw_vector_bytes": 1536,
        "duration_seconds": 0.01,
        "storage_path": "test_vectors.npz",
    }

    instance.search.return_value = make_response([
        make_result(),
    ])

    return instance


@pytest.fixture
def llm():

    instance = Mock()

    instance.model = "llama3.2:1b"

    instance.generate_structured.return_value = {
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

    return instance


# =========================================
# INDEX PREPARATION TESTS
# =========================================

class TestIndexPreparation:

    def test_valid_index(self, retriever):

        assert prepare_retriever(retriever)

    def test_missing_index(
        self, retriever, capsys
    ):

        retriever.load_index.return_value = False

        assert not prepare_retriever(retriever)

        assert "No persistent semantic index" in (
            capsys.readouterr().out
        )

    def test_stale_index(
        self, retriever, capsys
    ):

        retriever.is_index_current.return_value = False

        assert not prepare_retriever(retriever)

        assert "document library has changed" in (
            capsys.readouterr().out
        )

    def test_empty_index(
        self, retriever, capsys
    ):

        retriever.vector_store.is_empty = True

        assert not prepare_retriever(retriever)

        assert "contains no documents" in (
            capsys.readouterr().out
        )


# =========================================
# INDEX CONSTRUCTION TESTS
# =========================================

class TestIndexBuild:

    def test_successful_build(
        self, retriever, capsys
    ):

        with patch(
            "builtins.input",
            return_value="y",
        ):

            handle_index_build(retriever)

        retriever.build_index.assert_called_once()

        assert "Semantic index built successfully" in (
            capsys.readouterr().out
        )

    def test_cancelled_build(
        self, retriever, capsys
    ):

        with patch(
            "builtins.input",
            return_value="n",
        ):

            handle_index_build(retriever)

        retriever.build_index.assert_not_called()

        assert "cancelled" in capsys.readouterr().out

    def test_empty_library(
        self, retriever, capsys
    ):

        retriever.registry.list_documents.return_value = []

        handle_index_build(retriever)

        retriever.build_index.assert_not_called()

        assert "No imported documents found" in (
            capsys.readouterr().out
        )

    def test_build_error(
        self, retriever, capsys
    ):

        retriever.build_index.side_effect = (
            RetrievalError("Test failure")
        )

        with patch(
            "builtins.input",
            return_value="y",
        ):

            handle_index_build(retriever)

        assert "Test failure" in (
            capsys.readouterr().out
        )

    def test_build_interruption(
        self, retriever, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=KeyboardInterrupt,
        ):

            handle_index_build(retriever)

        assert "interrupted" in (
            capsys.readouterr().out
        )


# =========================================
# SEMANTIC SEARCH TESTS
# =========================================

class TestSemanticSearch:

    def test_successful_search(
        self, retriever, capsys
    ):

        with patch(
            "builtins.input",
            return_value=QUESTION,
        ):

            handle_semantic_search(retriever)

        output = capsys.readouterr().out

        assert "SEMANTIC SEARCH RESULTS" in output

        assert "Similarity:" in output

        assert "Character offsets:" in output

        assert "LLM inference: Not required" in output

        retriever.search.assert_called_once_with(
            QUESTION,
            top_k=5,
            minimum_score=0.25,
        )

    def test_cancelled_search(
        self, retriever
    ):

        with patch(
            "builtins.input",
            return_value="",
        ):

            handle_semantic_search(retriever)

        retriever.search.assert_not_called()

    def test_missing_index(
        self, retriever
    ):

        retriever.load_index.return_value = False

        with patch(
            "builtins.input",
            return_value=QUESTION,
        ):

            handle_semantic_search(retriever)

        retriever.search.assert_not_called()

    def test_no_relevant_results(
        self, retriever, capsys
    ):

        retriever.search.return_value = (
            make_response([])
        )

        with patch(
            "builtins.input",
            return_value=QUESTION,
        ):

            handle_semantic_search(retriever)

        assert "No sufficiently relevant passages" in (
            capsys.readouterr().out
        )

    def test_search_error(
        self, retriever, capsys
    ):

        retriever.search.side_effect = (
            RetrievalError("Search failed")
        )

        with patch(
            "builtins.input",
            return_value=QUESTION,
        ):

            handle_semantic_search(retriever)

        assert "Search failed" in (
            capsys.readouterr().out
        )


# =========================================
# RAG CLI TESTS
# =========================================

class TestRAGCLI:

    def test_grounded_answer(
        self, llm, retriever, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=[QUESTION, "y"],
        ):

            handle_rag_query(llm, retriever)

        output = capsys.readouterr().out

        assert "DOCUMENT-GROUNDED RESPONSE" in output

        assert "document_grounded" in output

        assert "[S1]" in output

        assert "SOURCE EVIDENCE" in output

        assert "Independent factual verification: No" in output

        llm.generate_structured.assert_called_once()

    def test_cancelled_question(
        self, llm, retriever
    ):

        with patch(
            "builtins.input",
            return_value="",
        ):

            handle_rag_query(llm, retriever)

        llm.generate_structured.assert_not_called()

    def test_cancelled_generation(
        self, llm, retriever
    ):

        with patch(
            "builtins.input",
            side_effect=[QUESTION, "n"],
        ):

            handle_rag_query(llm, retriever)

        llm.generate_structured.assert_not_called()

    def test_missing_index(
        self, llm, retriever
    ):

        retriever.load_index.return_value = False

        with patch(
            "builtins.input",
            return_value=QUESTION,
        ):

            handle_rag_query(llm, retriever)

        llm.generate_structured.assert_not_called()

    def test_stale_index(
        self, llm, retriever
    ):

        retriever.is_index_current.return_value = False

        with patch(
            "builtins.input",
            return_value=QUESTION,
        ):

            handle_rag_query(llm, retriever)

        llm.generate_structured.assert_not_called()

    def test_insufficient_evidence(
        self, llm, retriever, capsys
    ):

        retriever.search.return_value = (
            make_response([])
        )

        with patch(
            "builtins.input",
            side_effect=[QUESTION, "y"],
        ):

            handle_rag_query(llm, retriever)

        assert "insufficient_evidence" in (
            capsys.readouterr().out
        )

        llm.generate_structured.assert_not_called()

    def test_long_question(
        self, llm, retriever, capsys
    ):

        with patch(
            "builtins.input",
            return_value="A" * 1001,
        ):

            handle_rag_query(llm, retriever)

        assert "1000 characters" in (
            capsys.readouterr().out
        )

        llm.generate_structured.assert_not_called()

    def test_interrupted_query(
        self, llm, retriever, capsys
    ):

        with patch(
            "builtins.input",
            side_effect=KeyboardInterrupt,
        ):

            handle_rag_query(llm, retriever)

        assert "interrupted" in (
            capsys.readouterr().out
        )


def test_exception_diagnostics(capsys):

    try:

        try:

            raise RuntimeError("Underlying failure")

        except RuntimeError as cause:

            raise RetrievalError(
                "Retrieval failed"
            ) from cause

    except RetrievalError as exception:

        display_retrieval_error(exception)

    output = capsys.readouterr().out

    assert "Retrieval failed" in output

    assert "Underlying failure" in output
