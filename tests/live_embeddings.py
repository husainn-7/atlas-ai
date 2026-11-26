
import numpy as np

from retrieval.embeddings import EmbeddingEngine


def main():

    print("=" * 65)
    print("ATLAS AI - LIVE EMBEDDING VALIDATION")
    print("=" * 65)

    engine = EmbeddingEngine()

    assert not engine.is_loaded

    print("\nLazy model initialisation: PASSED")

    query = (
        "How can AI identify cybersecurity threats?"
    )

    documents = [
        (
            "Machine learning detects malicious network "
            "activity through anomaly detection."
        ),
        (
            "Artificial intelligence supports intrusion "
            "detection and cybersecurity monitoring."
        ),
        (
            "Chocolate cakes are prepared using flour, "
            "sugar, cocoa powder and eggs."
        ),
        (
            "Football players compete in international "
            "sporting tournaments."
        ),
    ]

    print("\nGenerating document embeddings...")

    vectors, metadata = engine.embed_texts(
        documents
    )

    assert engine.is_loaded

    assert vectors.shape == (4, 384)

    assert vectors.dtype == np.float32

    assert np.isfinite(vectors).all()

    print("Embedding dimensionality: PASSED")

    print("Float32 vector validation: PASSED")

    norms = np.linalg.norm(
        vectors,
        axis=1,
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5,
    )

    print("Vector normalisation: PASSED")

    query_vector = engine.embed_query(query)

    assert query_vector.shape == (1, 384)

    print("Query embedding: PASSED")

    scores = [
        engine.calculate_similarity(
            query_vector,
            vectors[index:index + 1],
        )
        for index in range(len(documents))
    ]

    ranked = sorted(
        enumerate(scores),
        key=lambda item: item[1],
        reverse=True,
    )

    print("\nRESEARCH QUERY")

    print(query)

    print("\nSEMANTIC SIMILARITY RANKING")

    for rank, (index, score) in enumerate(
        ranked,
        start=1,
    ):

        print("\n" + "-" * 65)

        print(f"Rank: {rank}")

        print(f"Similarity: {score:.4f}")

        print(f"Text: {documents[index]}")

    assert {
        ranked[0][0],
        ranked[1][0],
    } == {0, 1}

    print("\nSemantic relevance ranking: PASSED")

    print("\nEMBEDDING METADATA")

    print(
        metadata.model_dump_json(
            indent=4,
        )
    )

    print("\n" + "=" * 65)

    print("LIVE EMBEDDING VALIDATION PASSED")

    print("=" * 65)


if __name__ == "__main__":

    main()
