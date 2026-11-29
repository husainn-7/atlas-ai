
import time

import numpy as np

from core.config import (
    EMBEDDING_MODEL,
    EMBEDDING_DEVICE,
    EMBEDDING_DIMENSION,
)

from retrieval.schemas import EmbeddingMetadata


MAX_EMBEDDING_BATCH_SIZE = 128

DEFAULT_EMBEDDING_BATCH_SIZE = 16

MAX_EMBEDDING_TEXT_LENGTH = 10000


# =========================================
# EMBEDDING EXCEPTIONS
# =========================================

class EmbeddingError(Exception):
    pass


class EmbeddingModelError(EmbeddingError):
    pass


class EmbeddingValidationError(EmbeddingError):
    pass


# =========================================
# EMBEDDING ENGINE
# =========================================

class EmbeddingEngine:

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        device: str = EMBEDDING_DEVICE,
        dimensions: int = EMBEDDING_DIMENSION,
        batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        model=None,
    ):

        if (
            not isinstance(model_name, str)
            or not model_name.strip()
        ):

            raise EmbeddingValidationError(
                "Embedding model name cannot be empty."
            )

        if device != "cpu":

            raise EmbeddingValidationError(
                "Only CPU embeddings are supported."
            )

        if (
            isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or dimensions <= 0
        ):

            raise EmbeddingValidationError(
                "Invalid embedding dimensions."
            )

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or not 1 <= batch_size <= MAX_EMBEDDING_BATCH_SIZE
        ):

            raise EmbeddingValidationError(
                "Invalid embedding batch size."
            )

        self.model_name = model_name.strip()

        self.device = device

        self.dimensions = dimensions

        self.batch_size = batch_size

        self._model = model

    # =====================================
    # LAZY MODEL LOADING
    # =====================================

    @property
    def is_loaded(self) -> bool:

        return self._model is not None

    def unload_model(self):
        """Release the cached embedding model reference."""
        self._model = None

    def load_model(self):

        if self._model is not None:

            return self._model

        try:

            from sentence_transformers import (
                SentenceTransformer,
            )

            candidate = SentenceTransformer(
                self.model_name,
                device=self.device,
                trust_remote_code=False,
            )

            actual_dimensions = (
                candidate.get_embedding_dimension()
            )

            if actual_dimensions != self.dimensions:

                raise EmbeddingModelError(
                    f"Expected {self.dimensions} dimensions, "
                    f"received {actual_dimensions}."
                )

            self._model = candidate

            return self._model

        except EmbeddingError:

            raise

        except Exception as exception:

            raise EmbeddingModelError(
                f"Unable to load embedding model: "
                f"{exception}"
            ) from exception

    # =====================================
    # INPUT VALIDATION
    # =====================================

    @staticmethod
    def validate_texts(texts):

        if (
            not isinstance(texts, list)
            or not texts
        ):

            raise EmbeddingValidationError(
                "A non-empty list of texts is required."
            )

        for index, text in enumerate(texts):

            if (
                not isinstance(text, str)
                or not text.strip()
            ):

                raise EmbeddingValidationError(
                    f"Invalid text at index {index}."
                )

            if len(text) > MAX_EMBEDDING_TEXT_LENGTH:

                raise EmbeddingValidationError(
                    f"Text at index {index} exceeds "
                    "the embedding text limit."
                )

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

            raise EmbeddingValidationError(
                "Invalid embedding vector data."
            ) from exception

        expected_shape = (
            expected_count,
            self.dimensions,
        )

        if vectors.shape != expected_shape:

            raise EmbeddingValidationError(
                f"Expected shape {expected_shape}, "
                f"received {vectors.shape}."
            )

        if not np.isfinite(vectors).all():

            raise EmbeddingValidationError(
                "Embeddings contain non-finite values."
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

            raise EmbeddingValidationError(
                "Invalid embedding vector norms."
            )

        vectors = vectors / norms

        return np.ascontiguousarray(
            vectors,
            dtype=np.float32,
        )

    # =====================================
    # BATCH EMBEDDING GENERATION
    # =====================================

    def embed_texts(
        self,
        texts: list[str],
    ) -> tuple[np.ndarray, EmbeddingMetadata]:

        started_at = time.perf_counter()

        self.validate_texts(texts)

        model = self.load_model()

        batches = []

        try:

            for start in range(
                0,
                len(texts),
                self.batch_size,
            ):

                batch = texts[
                    start:start + self.batch_size
                ]

                vectors = model.encode(
                    batch,
                    batch_size=self.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )

                validated = self.validate_vectors(
                    vectors,
                    expected_count=len(batch),
                )

                batches.append(validated)

            combined = np.ascontiguousarray(
                np.concatenate(batches, axis=0),
                dtype=np.float32,
            )

            metadata = EmbeddingMetadata(
                model_name=self.model_name,
                device=self.device,
                dimensions=self.dimensions,
                total_embeddings=len(texts),
                normalised=True,
                duration_seconds=round(
                    time.perf_counter() - started_at,
                    4,
                ),
            )

            return combined, metadata

        except EmbeddingError:

            raise

        except Exception as exception:

            raise EmbeddingError(
                f"Embedding generation failed: "
                f"{exception}"
            ) from exception

    # =====================================
    # SINGLE QUERY EMBEDDING
    # =====================================

    def embed_query(
        self,
        query: str,
    ) -> np.ndarray:

        vectors, _ = self.embed_texts(
            [query]
        )

        return vectors

    # =====================================
    # COSINE SIMILARITY
    # =====================================

    def calculate_similarity(
        self,
        first: np.ndarray,
        second: np.ndarray,
    ) -> float:

        first = self.validate_vectors(
            first,
            expected_count=1,
        )

        second = self.validate_vectors(
            second,
            expected_count=1,
        )

        score = float(
            np.dot(first[0], second[0])
        )

        return float(
            np.clip(score, -1.0, 1.0)
        )
