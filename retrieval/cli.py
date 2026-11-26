
from documents.validator import DocumentError

from retrieval.embeddings import EmbeddingError

from retrieval.vector_store import VectorStoreError

from retrieval.search import (
    SemanticRetriever,
    RetrievalError,
    StaleIndexError,
)

from retrieval.context import ContextError

from retrieval.rag import (
    RAGEngine,
    RAGError,
)

from core.llm import LLMError


RETRIEVAL_EXCEPTIONS = (
    DocumentError,
    EmbeddingError,
    VectorStoreError,
    RetrievalError,
    ContextError,
    RAGError,
    LLMError,
    OSError,
)


# =========================================
# SHARED RETRIEVAL SESSION
# =========================================

_shared_retriever = None


def get_retriever():

    global _shared_retriever

    if _shared_retriever is None:

        _shared_retriever = SemanticRetriever()

    return _shared_retriever


# =========================================
# INDEX RESTORATION
# =========================================

def prepare_retriever(retriever):

    if not retriever.load_index():

        print("\nNo persistent semantic index found.")

        print("Use /index to build the index first.")

        return False

    if not retriever.is_index_current():

        print("\nThe document library has changed.")

        print("Use /index to rebuild the semantic index.")

        return False

    if retriever.vector_store.is_empty:

        print("\nThe semantic index contains no documents.")

        print("Import documents using /import first.")

        return False

    return True


# =========================================
# EXCEPTION DIAGNOSTICS
# =========================================

def display_retrieval_error(exception):

    print(
        f"\nATLAS retrieval error: {exception}"
    )

    cause = exception.__cause__

    depth = 0

    while cause is not None and depth < 4:

        print(
            f"Caused by: "
            f"{type(cause).__name__}: "
            f"{str(cause)[:500]}"
        )

        cause = cause.__cause__

        depth += 1


# =========================================
# SEMANTIC INDEX CONSTRUCTION
# =========================================

def handle_index_build(retriever=None):

    print("\n" + "=" * 70)

    print("ATLAS AI - SEMANTIC INDEX CONSTRUCTION")

    print("=" * 70)

    try:

        if retriever is None:

            retriever = get_retriever()

        documents = retriever.registry.list_documents()

        if not documents:

            print("\nNo imported documents found.")

            print("Use /import to add research documents.")

            return

        total_chunks = sum(
            document["total_chunks"]
            for document in documents
        )

        print(f"\nAvailable documents: {len(documents)}")

        print(f"Available chunks: {total_chunks}")

        print(
            "Embedding model: "
            f"{retriever.embedding_engine.model_name}"
        )

        print(
            "Device: "
            f"{retriever.embedding_engine.device}"
        )

        print(
            "\nThis operation rebuilds the local "
            "semantic index."
        )

        print(
            "Document text and vectors will be "
            "stored locally without encryption."
        )

        confirmation = input(
            "\nBuild semantic index? [y/N]: "
        ).strip().lower()

        if confirmation not in {"y", "yes"}:

            print("\nIndex construction cancelled.")

            return

        print("\nGenerating embeddings...")

        print("Constructing FAISS vector index...")

        statistics = retriever.build_index()

        print("\n" + "=" * 70)

        print("SEMANTIC INDEX SUMMARY")

        print("=" * 70)

        print(
            f"\nIndex type: "
            f"{statistics['index_type']}"
        )

        print(
            f"Similarity metric: "
            f"{statistics['similarity_metric']}"
        )

        print(
            f"Indexed documents: "
            f"{statistics['indexed_documents']}"
        )

        print(
            f"Indexed vectors: "
            f"{statistics['total_vectors']}"
        )

        print(
            f"Embedding dimensions: "
            f"{statistics['dimensions']}"
        )

        print(
            f"Raw vector storage: "
            f"{statistics['raw_vector_bytes']:,} bytes"
        )

        print(
            f"Construction duration: "
            f"{statistics['duration_seconds']:.4f} seconds"
        )

        print(
            f"Storage path: "
            f"{statistics['storage_path']}"
        )

        print("\nSemantic index built successfully.")

        print("Use /search or /rag to query documents.")

    except RETRIEVAL_EXCEPTIONS as exception:

        display_retrieval_error(exception)

    except (KeyboardInterrupt, EOFError):

        print("\nIndex construction interrupted.")


# =========================================
# RETRIEVAL RESULT DISPLAY
# =========================================

def display_search_results(response):

    print("\n" + "=" * 70)

    print("ATLAS AI - SEMANTIC SEARCH RESULTS")

    print("=" * 70)

    print(f"\nQuery: {response.query}")

    print(
        f"Indexed chunks: "
        f"{response.total_indexed_chunks}"
    )

    print(
        f"Retrieved passages: "
        f"{response.retrieved_count}"
    )

    if not response.results:

        print("\nNo sufficiently relevant passages found.")

    for result in response.results:

        source = result.source

        print("\n" + "-" * 70)

        print(f"Rank: {result.rank}")

        print(
            f"Similarity: "
            f"{result.similarity_score:.4f}"
        )

        print(f"Source: {source.filename}")

        print(f"Page: {source.page_number}")

        print(
            f"Chunk: {source.chunk_index + 1}"
        )

        print(
            "Character offsets: "
            f"{source.start_character}:"
            f"{source.end_character}"
        )

        print(f"Document ID: {source.document_id}")

        print(f"Chunk ID: {source.chunk_id}")

        print(f"\n{result.text}")

    print("\n" + "=" * 70)

    print(
        f"Retrieval duration: "
        f"{response.duration_seconds:.4f} seconds"
    )

    print(f"Embedding model: {response.embedding_model}")

    print(
        "Similarity scores measure semantic relevance, "
        "not factual accuracy."
    )

    print("LLM inference: Not required")

    print("=" * 70)


# =========================================
# SEMANTIC SEARCH
# =========================================

def handle_semantic_search(retriever=None):

    print("\n" + "=" * 70)

    print("ATLAS AI - SEMANTIC DOCUMENT SEARCH")

    print("=" * 70)

    try:

        query = input(
            "\nEnter search query (Enter to cancel): "
        ).strip()

        if not query:

            print("\nSemantic search cancelled.")

            return

        if retriever is None:

            retriever = get_retriever()

        if not prepare_retriever(retriever):

            return

        query = retriever.validate_query(query)

        print("\nSearching indexed documents...")

        response = retriever.search(
            query,

            top_k=5,

            minimum_score=0.25,
        )

        display_search_results(response)

    except RETRIEVAL_EXCEPTIONS as exception:

        display_retrieval_error(exception)

    except (KeyboardInterrupt, EOFError):

        print("\nSemantic search interrupted.")


# =========================================
# GROUNDED ANSWER DISPLAY
# =========================================

def display_grounded_answer(answer):

    print("\n" + "=" * 70)

    print("ATLAS AI - DOCUMENT-GROUNDED RESPONSE")

    print("=" * 70)

    print(f"\nQuestion: {answer.query}")

    print(f"\nStatus: {answer.status}")

    print("\nANSWER")

    print("-" * 70)

    print(answer.answer)

    if answer.citations:

        print("\nSOURCE EVIDENCE")

        print("-" * 70)

        for passage in answer.citations:

            source = passage.source

            print(
                f"\n[{passage.source_id}] "
                f"{source.filename}"
            )

            print(f"Page: {source.page_number}")

            print(
                "Similarity: "
                f"{passage.similarity_score:.4f}"
            )

            print(
                "Character offsets: "
                f"{source.start_character}:"
                f"{source.end_character}"
            )

            print(
                f"Document ID: {source.document_id}"
            )

            print(f"Chunk ID: {source.chunk_id}")

            print(f"\nEvidence: {passage.text}")

    if answer.limitations:

        print("\nLIMITATIONS")

        print("-" * 70)

        for index, limitation in enumerate(
            answer.limitations,
            start=1,
        ):

            print(f"{index}. {limitation}")

    print("\n" + "=" * 70)

    print("GENERATION METRICS")

    print("=" * 70)

    print(f"\nLanguage model: {answer.model_name}")

    print(
        f"Retrieved passages: "
        f"{answer.retrieved_count}"
    )

    print(
        f"Context characters: "
        f"{answer.context_characters}"
    )

    print(
        f"Generation performed: "
        f"{answer.generation_performed}"
    )

    print(
        f"Prompt tokens: "
        f"{answer.prompt_tokens}"
    )

    print(
        f"Completion tokens: "
        f"{answer.completion_tokens}"
    )

    print(
        f"Total duration: "
        f"{answer.duration_seconds:.4f} seconds"
    )

    print("Independent factual verification: No")

    print("=" * 70)


# =========================================
# RETRIEVAL-AUGMENTED GENERATION
# =========================================

def handle_rag_query(llm_engine, retriever=None):

    print("\n" + "=" * 70)

    print("ATLAS AI - RETRIEVAL-AUGMENTED GENERATION")

    print("=" * 70)

    try:

        query = input(
            "\nEnter research question (Enter to cancel): "
        ).strip()

        if not query:

            print("\nRAG query cancelled.")

            return

        if retriever is None:

            retriever = get_retriever()

        if not prepare_retriever(retriever):

            return

        query = retriever.validate_query(query)

        if len(query) > 1000:

            print(
                "\nRAG questions cannot exceed "
                "1000 characters."
            )

            return

        print(f"\nActive model: {llm_engine.model}")

        print(
            "Answers will use retrieved document "
            "evidence."
        )

        print(
            "Language model generation may take "
            "considerable time on CPU."
        )

        confirmation = input(
            "\nGenerate document-grounded answer? [y/N]: "
        ).strip().lower()

        if confirmation not in {"y", "yes"}:

            print("\nRAG query cancelled.")

            return

        engine = RAGEngine(
            llm_engine=llm_engine,

            retriever=retriever,
        )

        print("\nRetrieving relevant evidence...")

        print("Evaluating available document context...")

        answer = engine.answer(query)

        display_grounded_answer(answer)

        return (answer, answer.query)

    except RETRIEVAL_EXCEPTIONS as exception:

        display_retrieval_error(exception)

    except (KeyboardInterrupt, EOFError):

        print("\nRAG query interrupted.")
