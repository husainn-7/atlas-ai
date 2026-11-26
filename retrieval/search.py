
import time

from documents.registry import DocumentRegistry

from retrieval.embeddings import EmbeddingEngine

from retrieval.vector_store import (
    VectorStore,
    MAX_INDEXED_CHUNKS,
    MAX_TOP_K,
)

from retrieval.schemas import (
    SourceReference,
    RetrievalResult,
    RetrievalResponse,
)

from core.config import (
    RETRIEVAL_TOP_K,
    MAX_RESEARCH_OBJECTIVE_LENGTH,
)


# =========================================
# RETRIEVAL EXCEPTIONS
# =========================================

class RetrievalError(Exception):
    pass


class StaleIndexError(RetrievalError):
    pass


# =========================================
# SEMANTIC RETRIEVAL ENGINE
# =========================================

class SemanticRetriever:

    def __init__(
        self,
        registry=None,
        embedding_engine=None,
        vector_store=None,
    ):

        self.registry = (
            registry
            if registry is not None
            else DocumentRegistry()
        )

        self.embedding_engine = (
            embedding_engine
            if embedding_engine is not None
            else EmbeddingEngine()
        )

        self.vector_store = (
            vector_store
            if vector_store is not None
            else VectorStore(
                dimensions=(
                    self.embedding_engine.dimensions
                ),

                model_name=(
                    self.embedding_engine.model_name
                ),
            )
        )

        if (
            self.vector_store.dimensions
            != self.embedding_engine.dimensions
        ):

            raise RetrievalError(
                "Embedding and index dimensions mismatch."
            )

        if (
            self.vector_store.model_name
            != self.embedding_engine.model_name
        ):

            raise RetrievalError(
                "Embedding and index model mismatch."
            )

    # =====================================
    # DOCUMENT COLLECTION
    # =====================================

    def collect_chunks(self):

        chunks = []

        documents = self.registry.list_documents()

        for document in documents:

            record = self.registry.load(
                document["document_id"]
            )

            if (
                len(chunks) + len(record.chunks)
                > MAX_INDEXED_CHUNKS
            ):

                raise RetrievalError(
                    "Document collection exceeds index capacity."
                )

            chunks.extend(record.chunks)

        return chunks

    # =====================================
    # BUILD SEMANTIC INDEX
    # =====================================

    def build_index(self) -> dict:

        started_at = time.perf_counter()

        chunks = self.collect_chunks()

        candidate = VectorStore(
            dimensions=(
                self.embedding_engine.dimensions
            ),

            model_name=(
                self.embedding_engine.model_name
            ),

            storage_path=(
                self.vector_store.storage_path
            ),
        )

        batch_size = 128

        for start in range(
            0,
            len(chunks),
            batch_size,
        ):

            batch = chunks[
                start:start + batch_size
            ]

            texts = [
                chunk.text
                for chunk in batch
            ]

            vectors, _ = (
                self.embedding_engine.embed_texts(
                    texts
                )
            )

            candidate.add(
                vectors,
                batch,
            )

        candidate.save()

        self.vector_store = candidate

        statistics = candidate.statistics()

        statistics["duration_seconds"] = round(
            time.perf_counter() - started_at,
            4,
        )

        return statistics

    # =====================================
    # RESTORE PERSISTENT INDEX
    # =====================================

    def load_index(self) -> bool:

        return self.vector_store.load()

    # =====================================
    # INDEX CONSISTENCY CHECK
    # =====================================

    def is_index_current(self) -> bool:

        current_chunks = {
            chunk.chunk_id: chunk
            for chunk in self.collect_chunks()
        }

        indexed_chunks = {
            chunk.chunk_id: chunk
            for chunk in self.vector_store.chunks
        }

        return current_chunks == indexed_chunks

    # =====================================
    # QUERY VALIDATION
    # =====================================

    @staticmethod
    def validate_query(query: str) -> str:

        if (
            not isinstance(query, str)
            or not query.strip()
        ):

            raise RetrievalError(
                "Search query cannot be empty."
            )

        query = query.strip()

        if len(query) > MAX_RESEARCH_OBJECTIVE_LENGTH:

            raise RetrievalError(
                "Search query exceeds maximum length."
            )

        return query

    # =====================================
    # SEMANTIC RETRIEVAL
    # =====================================

    def search(
        self,
        query: str,
        top_k: int = RETRIEVAL_TOP_K,
        minimum_score: float = 0.0,
    ) -> RetrievalResponse:

        started_at = time.perf_counter()

        query = self.validate_query(query)

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= MAX_TOP_K
        ):

            raise RetrievalError(
                "Invalid top-k value."
            )

        if (
            isinstance(minimum_score, bool)
            or not isinstance(
                minimum_score,
                (int, float),
            )
            or not -1.0 <= minimum_score <= 1.0
        ):

            raise RetrievalError(
                "Invalid minimum similarity score."
            )

        if not self.is_index_current():

            raise StaleIndexError(
                "The document library has changed. "
                "Rebuild the semantic index."
            )

        results = []

        if not self.vector_store.is_empty:

            query_vector = (
                self.embedding_engine.embed_query(
                    query
                )
            )

            matches = self.vector_store.search(
                query_vector,
                top_k=top_k,
            )

            for match in matches:

                score = match["similarity_score"]

                if score < minimum_score:

                    continue

                chunk = match["chunk"]

                source = SourceReference(
                    document_id=chunk.document_id,

                    chunk_id=chunk.chunk_id,

                    filename=chunk.filename,

                    page_number=chunk.page_number,

                    chunk_index=chunk.chunk_index,

                    start_character=(
                        chunk.start_character
                    ),

                    end_character=(
                        chunk.end_character
                    ),
                )

                result = RetrievalResult(
                    rank=len(results) + 1,

                    source=source,

                    text=chunk.text,

                    similarity_score=score,
                )

                results.append(result)

        return RetrievalResponse(
            query=query,

            results=results,

            total_indexed_chunks=(
                self.vector_store.total_vectors
            ),

            retrieved_count=len(results),

            duration_seconds=round(
                time.perf_counter() - started_at,
                4,
            ),

            embedding_model=(
                self.embedding_engine.model_name
            ),
        )
