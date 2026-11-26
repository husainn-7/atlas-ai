
from pathlib import Path
from tempfile import TemporaryDirectory

from documents.registry import DocumentRegistry

from retrieval.embeddings import EmbeddingEngine

from retrieval.vector_store import VectorStore

from retrieval.search import (
    SemanticRetriever,
    StaleIndexError,
)


def main():

    print("=" * 70)

    print("ATLAS AI - LIVE SEMANTIC RETRIEVAL VALIDATION")

    print("=" * 70)

    with TemporaryDirectory() as directory:

        root = Path(directory)

        registry = DocumentRegistry(
            directory=root / "documents",
        )

        samples = {
            "cybersecurity.txt": (
                "Artificial intelligence supports "
                "intrusion detection and cybersecurity "
                "monitoring through anomaly detection."
            ),

            "machine_learning.txt": (
                "Machine learning models identify "
                "malicious network activity and unusual "
                "patterns in computer systems."
            ),

            "cooking.txt": (
                "Chocolate cakes are prepared using "
                "flour, sugar, cocoa powder and eggs."
            ),

            "sports.txt": (
                "Football players compete in "
                "international sporting tournaments."
            ),
        }

        for filename, text in samples.items():

            path = root / filename

            path.write_text(
                text,
                encoding="utf-8",
            )

            registry.import_document(path)

        print("\nDocument collection: PASSED")

        engine = EmbeddingEngine()

        store = VectorStore(
            storage_path=root / "vectors.npz",
        )

        retriever = SemanticRetriever(
            registry=registry,

            embedding_engine=engine,

            vector_store=store,
        )

        print("\nBuilding semantic index...")

        statistics = retriever.build_index()

        assert statistics["total_vectors"] == 4

        assert statistics["indexed_documents"] == 4

        print("FAISS index construction: PASSED")

        print("Persistent vector storage: PASSED")

        print("\nINDEX STATISTICS")

        for key, value in statistics.items():

            print(f"{key}: {value}")

        query = (
            "How can AI detect cybersecurity threats?"
        )

        response = retriever.search(
            query,
            top_k=4,
            minimum_score=-1.0,
        )

        assert response.retrieved_count == 4

        print("\nRESEARCH QUERY")

        print(response.query)

        print("\nSEMANTIC RETRIEVAL RESULTS")

        for result in response.results:

            print("\n" + "-" * 70)

            print(f"Rank: {result.rank}")

            print(
                f"Similarity: "
                f"{result.similarity_score:.4f}"
            )

            print(
                f"Source: {result.source.filename}"
            )

            print(
                f"Page: {result.source.page_number}"
            )

            print(
                "Character offsets: "
                f"{result.source.start_character}:"
                f"{result.source.end_character}"
            )

            print(
                f"Chunk ID: {result.source.chunk_id}"
            )

            print(f"\n{result.text}")

        assert {
            result.source.filename
            for result in response.results[:2]
        } == {
            "cybersecurity.txt",
            "machine_learning.txt",
        }

        print("\nSemantic relevance ranking: PASSED")

        for result in response.results:

            original = registry.load(
                result.source.document_id
            )

            page = original.document.pages[
                result.source.page_number - 1
            ]

            assert result.text == page.text[
                result.source.start_character:
                result.source.end_character
            ]

        print("Source traceability: PASSED")

        # RESTORE THE VECTOR STORE

        restored_store = VectorStore(
            storage_path=root / "vectors.npz",
        )

        restored = SemanticRetriever(
            registry=registry,

            embedding_engine=engine,

            vector_store=restored_store,
        )

        assert restored.load_index()

        assert restored.vector_store.total_vectors == 4

        restored_response = restored.search(
            query,
            top_k=4,
            minimum_score=-1.0,
        )

        assert [
            result.source.chunk_id
            for result in response.results
        ] == [
            result.source.chunk_id
            for result in restored_response.results
        ]

        print("Persistent index restoration: PASSED")

        # STALE INDEX VALIDATION

        document_id = (
            response.results[0].source.document_id
        )

        registry.delete(document_id)

        assert not restored.is_index_current()

        try:

            restored.search(query)

        except StaleIndexError:

            print("Stale index detection: PASSED")

        else:

            raise AssertionError(
                "Outdated index was not rejected."
            )

        statistics = restored.build_index()

        assert statistics["total_vectors"] == 3

        assert restored.is_index_current()

        print("Index rebuilding: PASSED")

        updated_response = restored.search(
            query,
            top_k=3,
            minimum_score=-1.0,
        )

        assert all(
            result.source.document_id != document_id
            for result in updated_response.results
        )

        print("Deleted document exclusion: PASSED")

    print("\n" + "=" * 70)

    print("LIVE SEMANTIC RETRIEVAL VALIDATION PASSED")

    print("=" * 70)


if __name__ == "__main__":

    main()
