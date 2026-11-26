
from unittest.mock import Mock

import numpy as np
import pytest

from documents.registry import DocumentRegistry

from retrieval.embeddings import (
    EmbeddingEngine,
    EmbeddingValidationError,
    EmbeddingError,
)

from retrieval.vector_store import (
    VectorStore,
    VectorStoreValidationError,
    VectorStorePersistenceError,
)

from retrieval.search import (
    SemanticRetriever,
    RetrievalError,
    StaleIndexError,
)


# =========================================
# TEST FIXTURES
# =========================================

@pytest.fixture
def registry(tmp_path):

    instance = DocumentRegistry(
        directory=tmp_path / "documents"
    )

    documents = {
        "cybersecurity.txt": (
            "Artificial intelligence detects "
            "malicious network activity."
        ),

        "cooking.txt": (
            "Chocolate cake contains flour "
            "and cocoa powder."
        ),

        "sports.txt": (
            "Football teams compete in tournaments."
        ),
    }

    for filename, text in documents.items():

        path = tmp_path / filename

        path.write_text(
            text,
            encoding="utf-8",
        )

        instance.import_document(path)

    return instance


@pytest.fixture
def chunks(registry):

    results = []

    for document in registry.list_documents():

        record = registry.load(
            document["document_id"]
        )

        results.extend(record.chunks)

    return results


@pytest.fixture
def model():

    instance = Mock()

    def encode(texts, **kwargs):

        vectors = []

        for text in texts:

            text = text.lower()

            if any(
                word in text
                for word in [
                    "intelligence",
                    "network",
                    "cybersecurity",
                ]
            ):

                vector = [1.0, 0.0, 0.0]

            elif any(
                word in text
                for word in [
                    "cake",
                    "chocolate",
                    "cooking",
                ]
            ):

                vector = [0.0, 1.0, 0.0]

            else:

                vector = [0.0, 0.0, 1.0]

            vectors.append(vector)

        return np.array(
            vectors,
            dtype=np.float32,
        )

    instance.encode.side_effect = encode

    return instance


@pytest.fixture
def engine(model):

    return EmbeddingEngine(
        model_name="test-embedding-model",
        dimensions=3,
        model=model,
    )


@pytest.fixture
def store(tmp_path):

    return VectorStore(
        dimensions=3,

        model_name="test-embedding-model",

        storage_path=tmp_path / "vectors.npz",
    )


@pytest.fixture
def retriever(registry, engine, store):

    return SemanticRetriever(
        registry=registry,

        embedding_engine=engine,

        vector_store=store,
    )


# =========================================
# EMBEDDING ENGINE TESTS
# =========================================

class TestEmbeddingEngine:

    def test_lazy_initialisation(self):

        engine = EmbeddingEngine()

        assert not engine.is_loaded

    def test_embedding_shape(self, engine):

        vectors, metadata = engine.embed_texts([
            "Artificial intelligence",
            "Chocolate cake",
        ])

        assert vectors.shape == (2, 3)

        assert metadata.dimensions == 3

        assert metadata.total_embeddings == 2

    def test_embedding_dtype(self, engine):

        vectors, _ = engine.embed_texts([
            "Artificial intelligence",
        ])

        assert vectors.dtype == np.float32

    def test_normalisation(self, engine):

        vectors = engine.validate_vectors(
            [[3.0, 4.0, 0.0]],
            expected_count=1,
        )

        assert np.allclose(
            np.linalg.norm(vectors, axis=1),
            1.0,
        )

    def test_query_embedding(self, engine):

        vector = engine.embed_query(
            "Artificial intelligence"
        )

        assert vector.shape == (1, 3)

    def test_batch_processing(self, model):

        engine = EmbeddingEngine(
            model_name="test-model",
            dimensions=3,
            batch_size=2,
            model=model,
        )

        vectors, metadata = engine.embed_texts([
            "Artificial intelligence",
            "Chocolate cake",
            "Football",
            "Network security",
            "Cooking",
        ])

        assert vectors.shape == (5, 3)

        assert metadata.total_embeddings == 5

        assert model.encode.call_count == 3

    def test_identical_similarity(self, engine):

        first = engine.embed_query(
            "Artificial intelligence"
        )

        second = engine.embed_query(
            "Network cybersecurity"
        )

        assert engine.calculate_similarity(
            first,
            second,
        ) == pytest.approx(1.0)

    def test_orthogonal_similarity(self, engine):

        first = engine.embed_query(
            "Artificial intelligence"
        )

        second = engine.embed_query(
            "Chocolate cake"
        )

        assert engine.calculate_similarity(
            first,
            second,
        ) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "texts",
        [
            [],
            "",
            [""],
            ["   "],
            [None],
            [123],
            ["A" * 10001],
        ],
    )
    def test_invalid_texts(self, engine, texts):

        with pytest.raises(
            EmbeddingValidationError
        ):

            engine.embed_texts(texts)

    @pytest.mark.parametrize(
        "vectors",
        [
            [[0.0, 0.0, 0.0]],
            [[float("nan"), 1.0, 0.0]],
            [[float("inf"), 1.0, 0.0]],
            [[1.0, 0.0]],
            [1.0, 0.0, 0.0],
        ],
    )
    def test_invalid_vectors(self, engine, vectors):

        with pytest.raises(
            EmbeddingValidationError
        ):

            engine.validate_vectors(
                vectors,
                expected_count=1,
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dimensions": 0},
            {"dimensions": True},
            {"batch_size": 0},
            {"batch_size": 129},
            {"batch_size": True},
            {"model_name": ""},
            {"device": "cuda"},
        ],
    )
    def test_invalid_configuration(self, kwargs):

        with pytest.raises(
            EmbeddingValidationError
        ):

            EmbeddingEngine(**kwargs)

    def test_generation_failure(self, engine, model):

        model.encode.side_effect = RuntimeError(
            "Test embedding failure"
        )

        with pytest.raises(EmbeddingError):

            engine.embed_query("Research question")


# =========================================
# FAISS VECTOR STORE TESTS
# =========================================

class TestVectorStore:

    def test_empty_store(self, store):

        assert store.is_empty

        assert store.total_vectors == 0

    def test_add_vectors(
        self, store, chunks, engine
    ):

        vectors, _ = engine.embed_texts([
            chunk.text for chunk in chunks
        ])

        assert store.add(vectors, chunks) == 3

        assert store.total_vectors == 3

    def test_semantic_ranking(
        self, store, chunks, engine
    ):

        vectors, _ = engine.embed_texts([
            chunk.text for chunk in chunks
        ])

        store.add(vectors, chunks)

        query = engine.embed_query(
            "Artificial intelligence"
        )

        results = store.search(query, top_k=3)

        assert results[0]["chunk"].filename == (
            "cybersecurity.txt"
        )

        assert results[0]["similarity_score"] == (
            pytest.approx(1.0)
        )

    def test_empty_search(self, store, engine):

        query = engine.embed_query(
            "Artificial intelligence"
        )

        assert store.search(query) == []

    def test_top_k_limit(
        self, store, chunks, engine
    ):

        vectors, _ = engine.embed_texts([
            chunk.text for chunk in chunks
        ])

        store.add(vectors, chunks)

        query = engine.embed_query(
            "Artificial intelligence"
        )

        assert len(
            store.search(query, top_k=100)
        ) == 3

    @pytest.mark.parametrize(
        "top_k",
        [0, -1, 101, True, 1.5],
    )
    def test_invalid_top_k(
        self, store, engine, top_k
    ):

        with pytest.raises(
            VectorStoreValidationError
        ):

            store.search(
                engine.embed_query("Research"),
                top_k=top_k,
            )

    def test_duplicate_chunk(
        self, store, chunks, engine
    ):

        vectors, _ = engine.embed_texts([
            chunks[0].text
        ])

        store.add(vectors, [chunks[0]])

        with pytest.raises(
            VectorStoreValidationError
        ):

            store.add(vectors, [chunks[0]])

    def test_duplicate_batch(
        self, store, chunks, engine
    ):

        vectors, _ = engine.embed_texts([
            chunks[0].text,
            chunks[0].text,
        ])

        with pytest.raises(
            VectorStoreValidationError
        ):

            store.add(
                vectors,
                [chunks[0], chunks[0]],
            )

    def test_invalid_shape(self, store, chunks):

        with pytest.raises(
            VectorStoreValidationError
        ):

            store.add(
                np.ones((1, 2)),
                [chunks[0]],
            )

    def test_non_finite_vector(
        self, store, chunks
    ):

        with pytest.raises(
            VectorStoreValidationError
        ):

            store.add(
                [[float("nan"), 1.0, 0.0]],
                [chunks[0]],
            )

    def test_zero_vector(self, store, chunks):

        with pytest.raises(
            VectorStoreValidationError
        ):

            store.add(
                [[0.0, 0.0, 0.0]],
                [chunks[0]],
            )

    def test_persistent_restoration(
        self, store, chunks, engine
    ):

        vectors, _ = engine.embed_texts([
            chunk.text for chunk in chunks
        ])

        store.add(vectors, chunks)

        store.save()

        restored = VectorStore(
            dimensions=3,
            model_name=store.model_name,
            storage_path=store.storage_path,
        )

        assert restored.load()

        assert restored.total_vectors == 3

        assert restored.chunks == store.chunks

        query = engine.embed_query(
            "Artificial intelligence"
        )

        original_results = store.search(query)

        restored_results = restored.search(query)

        assert [
            result["chunk"].chunk_id
            for result in original_results
        ] == [
            result["chunk"].chunk_id
            for result in restored_results
        ]

        assert [
            result["similarity_score"]
            for result in original_results
        ] == pytest.approx([
            result["similarity_score"]
            for result in restored_results
        ])

    def test_empty_store_restoration(self, store):

        store.save()

        assert store.load()

        assert store.is_empty

    def test_missing_store(self, store):

        assert not store.load()

    def test_corrupted_store(self, store):

        store.storage_path.write_bytes(
            b"Invalid vector archive"
        )

        with pytest.raises(
            VectorStorePersistenceError
        ):

            store.load()

    def test_model_mismatch(self, store):

        store.save()

        incompatible = VectorStore(
            dimensions=3,
            model_name="different-model",
            storage_path=store.storage_path,
        )

        with pytest.raises(
            VectorStorePersistenceError
        ):

            incompatible.load()

    def test_dimension_mismatch(self, store):

        store.save()

        incompatible = VectorStore(
            dimensions=4,
            model_name=store.model_name,
            storage_path=store.storage_path,
        )

        with pytest.raises(
            VectorStorePersistenceError
        ):

            incompatible.load()

    def test_clear(self, store, chunks, engine):

        vectors, _ = engine.embed_texts([
            chunk.text for chunk in chunks
        ])

        store.add(vectors, chunks)

        store.clear()

        assert store.total_vectors == 0

        assert store.chunks == []

        assert store.chunk_ids == set()

    def test_statistics(
        self, store, chunks, engine
    ):

        vectors, _ = engine.embed_texts([
            chunk.text for chunk in chunks
        ])

        store.add(vectors, chunks)

        statistics = store.statistics()

        assert statistics["total_vectors"] == 3

        assert statistics["indexed_documents"] == 3

        assert statistics["raw_vector_bytes"] == 36

        assert statistics["dimensions"] == 3


# =========================================
# SEMANTIC RETRIEVAL TESTS
# =========================================

class TestSemanticRetriever:

    def test_build_index(self, retriever):

        statistics = retriever.build_index()

        assert statistics["total_vectors"] == 3

        assert retriever.is_index_current()

    def test_relevant_document(self, retriever):

        retriever.build_index()

        response = retriever.search(
            "Artificial intelligence",
            minimum_score=0.25,
        )

        assert response.retrieved_count == 1

        assert response.results[0].source.filename == (
            "cybersecurity.txt"
        )

    def test_relevance_threshold(self, retriever):

        retriever.build_index()

        response = retriever.search(
            "Chocolate cake",
            minimum_score=0.5,
        )

        assert response.retrieved_count == 1

        assert response.results[0].source.filename == (
            "cooking.txt"
        )

    def test_source_traceability(
        self, retriever, registry
    ):

        retriever.build_index()

        response = retriever.search(
            "Artificial intelligence",
            minimum_score=0.25,
        )

        result = response.results[0]

        record = registry.load(
            result.source.document_id
        )

        page = record.document.pages[
            result.source.page_number - 1
        ]

        assert result.text == page.text[
            result.source.start_character:
            result.source.end_character
        ]

    def test_index_restoration(
        self, retriever, registry, engine
    ):

        retriever.build_index()

        restored_store = VectorStore(
            dimensions=3,

            model_name=engine.model_name,

            storage_path=(
                retriever.vector_store.storage_path
            ),
        )

        restored = SemanticRetriever(
            registry=registry,
            embedding_engine=engine,
            vector_store=restored_store,
        )

        assert restored.load_index()

        assert restored.is_index_current()

        assert restored.vector_store.total_vectors == 3

    def test_deleted_document_stale_index(
        self, retriever, registry
    ):

        retriever.build_index()

        document_id = registry.list_documents()[0][
            "document_id"
        ]

        registry.delete(document_id)

        assert not retriever.is_index_current()

        with pytest.raises(StaleIndexError):

            retriever.search(
                "Artificial intelligence"
            )

    def test_imported_document_stale_index(
        self, retriever, registry, tmp_path
    ):

        retriever.build_index()

        path = tmp_path / "new.txt"

        path.write_text(
            "New artificial intelligence findings.",
            encoding="utf-8",
        )

        registry.import_document(path)

        assert not retriever.is_index_current()

    def test_rebuild_index(
        self, retriever, registry
    ):

        retriever.build_index()

        document_id = registry.list_documents()[0][
            "document_id"
        ]

        registry.delete(document_id)

        statistics = retriever.build_index()

        assert statistics["total_vectors"] == 2

        assert retriever.is_index_current()

        response = retriever.search(
            "Artificial intelligence",
            minimum_score=-1.0,
        )

        assert all(
            result.source.document_id != document_id
            for result in response.results
        )

    @pytest.mark.parametrize(
        "query",
        ["", "   ", None, 123, "A" * 4001],
    )
    def test_invalid_query(self, retriever, query):

        with pytest.raises(RetrievalError):

            retriever.search(query)

    @pytest.mark.parametrize(
        "score",
        [-1.1, 1.1, True, float("nan")],
    )
    def test_invalid_minimum_score(
        self, retriever, score
    ):

        with pytest.raises(RetrievalError):

            retriever.search(
                "Artificial intelligence",
                minimum_score=score,
            )
