
import json
import os
import tempfile

from pathlib import Path

import faiss
import numpy as np

from core.config import (
    VECTOR_INDEX_PATH,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
)

from documents.schemas import DocumentChunk


VECTOR_STORE_PATH = VECTOR_INDEX_PATH

VECTOR_STORE_VERSION = 1

MAX_INDEXED_CHUNKS = 25000

MAX_STORE_BYTES = 128 * 1024 * 1024

MAX_TOP_K = 100


# =========================================
# VECTOR STORE EXCEPTIONS
# =========================================

class VectorStoreError(Exception):
    pass


class VectorStoreValidationError(VectorStoreError):
    pass


class VectorStorePersistenceError(VectorStoreError):
    pass


# =========================================
# FAISS VECTOR STORE
# =========================================

class VectorStore:

    def __init__(
        self,
        dimensions: int = EMBEDDING_DIMENSION,
        model_name: str = EMBEDDING_MODEL,
        storage_path: Path = VECTOR_STORE_PATH,
    ):

        if (
            isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or not 1 <= dimensions <= 4096
        ):

            raise VectorStoreValidationError(
                "Invalid vector dimensions."
            )

        if (
            not isinstance(model_name, str)
            or not model_name.strip()
        ):

            raise VectorStoreValidationError(
                "Invalid embedding model name."
            )

        self.dimensions = dimensions

        self.model_name = model_name.strip()

        self.storage_path = Path(storage_path)

        self.index = faiss.IndexFlatIP(
            self.dimensions
        )

        self.chunks = []

        self.chunk_ids = set()

        self._vectors = np.empty(
            (0, self.dimensions),
            dtype=np.float32,
        )

    # =====================================
    # INDEX PROPERTIES
    # =====================================

    @property
    def total_vectors(self) -> int:

        return int(self.index.ntotal)

    @property
    def is_empty(self) -> bool:

        return self.total_vectors == 0

    # =====================================
    # VECTOR VALIDATION
    # =====================================

    def validate_vectors(
        self,
        vectors,
        expected_count: int,
    ) -> np.ndarray:

        try:

            vectors = np.asarray(
                vectors,
                dtype=np.float32,
            )

        except (TypeError, ValueError) as exception:

            raise VectorStoreValidationError(
                "Invalid vector data."
            ) from exception

        if vectors.shape != (
            expected_count,
            self.dimensions,
        ):

            raise VectorStoreValidationError(
                "Vector shape mismatch."
            )

        if not np.isfinite(vectors).all():

            raise VectorStoreValidationError(
                "Vectors contain non-finite values."
            )

        norms = np.linalg.norm(
            vectors.astype(np.float64),
            axis=1,
            keepdims=True,
        )

        if (
            not np.isfinite(norms).all()
            or np.any(norms <= 1e-12)
        ):

            raise VectorStoreValidationError(
                "Invalid vector norms."
            )

        return np.ascontiguousarray(
            vectors / norms,
            dtype=np.float32,
        )

    # =====================================
    # CHUNK VALIDATION
    # =====================================

    def validate_chunks(
        self,
        chunks,
    ) -> None:

        if not isinstance(chunks, list):

            raise VectorStoreValidationError(
                "Chunks must be supplied as a list."
            )

        incoming_ids = set()

        for chunk in chunks:

            if not isinstance(
                chunk,
                DocumentChunk,
            ):

                raise VectorStoreValidationError(
                    "Invalid document chunk."
                )

            if chunk.chunk_id in incoming_ids:

                raise VectorStoreValidationError(
                    "Duplicate chunk in supplied batch."
                )

            if chunk.chunk_id in self.chunk_ids:

                raise VectorStoreValidationError(
                    "Chunk is already indexed."
                )

            incoming_ids.add(chunk.chunk_id)

    # =====================================
    # ADD VECTORS
    # =====================================

    def add(
        self,
        vectors,
        chunks: list[DocumentChunk],
    ) -> int:

        self.validate_chunks(chunks)

        if not chunks:

            raise VectorStoreValidationError(
                "At least one chunk is required."
            )

        if (
            self.total_vectors + len(chunks)
            > MAX_INDEXED_CHUNKS
        ):

            raise VectorStoreValidationError(
                "Maximum index capacity exceeded."
            )

        vectors = self.validate_vectors(
            vectors,
            expected_count=len(chunks),
        )

        combined = np.ascontiguousarray(
            np.concatenate(
                [self._vectors, vectors],
                axis=0,
            ),
            dtype=np.float32,
        )

        copied_chunks = [
            chunk.model_copy(deep=True)
            for chunk in chunks
        ]

        self.index.add(vectors)

        self._vectors = combined

        self.chunks.extend(copied_chunks)

        self.chunk_ids.update(
            chunk.chunk_id
            for chunk in copied_chunks
        )

        return len(chunks)

    # =====================================
    # SEMANTIC SEARCH
    # =====================================

    def search(
        self,
        query_vector,
        top_k: int = 5,
    ) -> list[dict]:

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= MAX_TOP_K
        ):

            raise VectorStoreValidationError(
                "Invalid top-k search value."
            )

        query_vector = self.validate_vectors(
            query_vector,
            expected_count=1,
        )

        if self.is_empty:

            return []

        effective_k = min(
            top_k,
            self.total_vectors,
        )

        scores, indexes = self.index.search(
            query_vector,
            effective_k,
        )

        results = []

        for score, index in zip(
            scores[0],
            indexes[0],
        ):

            index = int(index)

            if index < 0:

                continue

            results.append({
                "rank": len(results) + 1,

                "similarity_score": float(
                    np.clip(score, -1.0, 1.0)
                ),

                "chunk": self.chunks[
                    index
                ].model_copy(deep=True),
            })

        return results

    # =====================================
    # RESET VECTOR STORE
    # =====================================

    def clear(self):

        self.index = faiss.IndexFlatIP(
            self.dimensions
        )

        self.chunks = []

        self.chunk_ids = set()

        self._vectors = np.empty(
            (0, self.dimensions),
            dtype=np.float32,
        )

    # =====================================
    # PERSISTENT STORAGE
    # =====================================

    def save(self) -> Path:

        metadata = {
            "version": VECTOR_STORE_VERSION,

            "dimensions": self.dimensions,

            "model_name": self.model_name,

            "total_vectors": self.total_vectors,

            "chunks": [
                chunk.model_dump(mode="json")
                for chunk in self.chunks
            ],
        }

        encoded_metadata = json.dumps(
            metadata,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

        temporary_path = None

        try:

            self.storage_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.storage_path.parent,
                suffix=".tmp",
                delete=False,
            ) as temporary_file:

                temporary_path = Path(
                    temporary_file.name
                )

                np.savez(
                    temporary_file,

                    vectors=self._vectors,

                    metadata=np.frombuffer(
                        encoded_metadata,
                        dtype=np.uint8,
                    ),
                )

                temporary_file.flush()

                os.fsync(
                    temporary_file.fileno()
                )

            if (
                temporary_path.stat().st_size
                > MAX_STORE_BYTES
            ):

                raise VectorStorePersistenceError(
                    "Vector store exceeds storage limit."
                )

            os.replace(
                temporary_path,
                self.storage_path,
            )

            return self.storage_path

        except VectorStoreError:

            raise

        except Exception as exception:

            raise VectorStorePersistenceError(
                "Unable to save vector store."
            ) from exception

        finally:

            if (
                temporary_path is not None
                and temporary_path.exists()
            ):

                temporary_path.unlink(
                    missing_ok=True
                )

    # =====================================
    # VECTOR STORE RESTORATION
    # =====================================

    def load(self) -> bool:

        if not self.storage_path.is_file():

            return False

        try:

            if (
                self.storage_path.stat().st_size
                > MAX_STORE_BYTES
            ):

                raise VectorStorePersistenceError(
                    "Stored vector data exceeds size limit."
                )

            from zipfile import ZipFile

            with ZipFile(
                self.storage_path
            ) as archive:

                members = archive.infolist()

                if (
                    len(members) != 2
                    or {
                        member.filename
                        for member in members
                    } != {
                        "vectors.npy",
                        "metadata.npy",
                    }
                ):

                    raise VectorStorePersistenceError(
                        "Invalid vector store archive."
                    )

                if sum(
                    member.file_size
                    for member in members
                ) > MAX_STORE_BYTES:

                    raise VectorStorePersistenceError(
                        "Uncompressed store exceeds size limit."
                    )

            with np.load(
                self.storage_path,
                allow_pickle=False,
            ) as payload:

                vectors = payload["vectors"]

                metadata_array = payload["metadata"]

                if (
                    metadata_array.dtype != np.uint8
                    or metadata_array.ndim != 1
                ):

                    raise VectorStorePersistenceError(
                        "Invalid stored metadata."
                    )

                metadata = json.loads(
                    metadata_array.tobytes().decode(
                        "utf-8"
                    )
                )

            if metadata["version"] != VECTOR_STORE_VERSION:

                raise VectorStorePersistenceError(
                    "Unsupported vector store version."
                )

            if metadata["dimensions"] != self.dimensions:

                raise VectorStorePersistenceError(
                    "Stored embedding dimensions mismatch."
                )

            if metadata["model_name"] != self.model_name:

                raise VectorStorePersistenceError(
                    "Stored embedding model mismatch."
                )

            raw_chunks = metadata["chunks"]

            if not isinstance(raw_chunks, list):

                raise VectorStorePersistenceError(
                    "Invalid stored chunk data."
                )

            if len(raw_chunks) > MAX_INDEXED_CHUNKS:

                raise VectorStorePersistenceError(
                    "Stored index capacity exceeded."
                )

            chunks = [
                DocumentChunk.model_validate(
                    item,
                    strict=True,
                )
                for item in raw_chunks
            ]

            if metadata["total_vectors"] != len(chunks):

                raise VectorStorePersistenceError(
                    "Stored vector count mismatch."
                )

            vectors = self.validate_vectors(
                vectors,
                expected_count=len(chunks),
            )

            candidate = VectorStore(
                dimensions=self.dimensions,
                model_name=self.model_name,
                storage_path=self.storage_path,
            )

            if chunks:

                candidate.add(
                    vectors,
                    chunks,
                )

            self.index = candidate.index

            self.chunks = candidate.chunks

            self.chunk_ids = candidate.chunk_ids

            self._vectors = candidate._vectors

            return True

        except VectorStoreError:

            raise

        except Exception as exception:

            raise VectorStorePersistenceError(
                "Unable to restore vector store."
            ) from exception

    # =====================================
    # INDEX STATISTICS
    # =====================================

    def statistics(self) -> dict:

        return {
            "index_type": "FAISS IndexFlatIP",

            "similarity_metric": "cosine",

            "total_vectors": self.total_vectors,

            "dimensions": self.dimensions,

            "embedding_model": self.model_name,

            "indexed_documents": len({
                chunk.document_id
                for chunk in self.chunks
            }),

            "raw_vector_bytes": int(
                self._vectors.nbytes
            ),

            "storage_path": str(
                self.storage_path
            ),

            "persistent_store_exists": (
                self.storage_path.is_file()
            ),
        }
