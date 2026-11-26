
import time

import numpy as np

from evidence.schemas import EvidenceCollection

from retrieval.embeddings import (
    EmbeddingEngine,
    EmbeddingError,
)


MAX_RANKING_RESULTS = 20

MAX_EMBEDDING_TEXT = 1500

DEFAULT_MINIMUM_SCORE = 0.25


class EvidenceRankingError(Exception):
    pass


class EvidenceRanker:

    def __init__(self, embedding_engine=None):

        self.embedding_engine = (
            embedding_engine
            if embedding_engine is not None
            else EmbeddingEngine()
        )

    @staticmethod
    def validate_parameters(
        collection,
        query,
        top_k,
        minimum_score,
    ):

        if not isinstance(
            collection,
            EvidenceCollection,
        ):

            raise EvidenceRankingError(
                "Expected an evidence collection."
            )

        if (
            not isinstance(query, str)
            or not query.strip()
            or len(query) > 4000
        ):

            raise EvidenceRankingError(
                "Invalid ranking query."
            )

        if (
            type(top_k) is not int
            or not 1 <= top_k <= MAX_RANKING_RESULTS
        ):

            raise EvidenceRankingError(
                "Invalid ranking result limit."
            )

        if (
            isinstance(minimum_score, bool)
            or not isinstance(
                minimum_score,
                (int, float),
            )
            or not -1 <= minimum_score <= 1
        ):

            raise EvidenceRankingError(
                "Invalid minimum relevance score."
            )

    @staticmethod
    def build_embedding_text(item):

        if item.content_type == "document_passage":

            return item.text[:MAX_EMBEDDING_TEXT]

        return (
            f"{item.source.title}\n{item.text}"
        )[:MAX_EMBEDDING_TEXT]

    def rank(
        self,
        collection,
        query=None,
        top_k=5,
        minimum_score=DEFAULT_MINIMUM_SCORE,
    ):

        started_at = time.perf_counter()

        if not isinstance(
            collection,
            EvidenceCollection,
        ):

            raise EvidenceRankingError(
                "Expected an evidence collection."
            )

        query = (
            collection.query
            if query is None
            else query
        )

        self.validate_parameters(
            collection,
            query,
            top_k,
            minimum_score,
        )

        warnings = list(collection.warnings)

        # Bibliographic metadata is useful for
        # discovery, but not claim assessment.

        candidates = [
            item
            for item in collection.items
            if item.content_type
            != "bibliographic_metadata"
        ]

        excluded = (
            len(collection.items)
            - len(candidates)
        )

        if excluded:

            warnings.append(
                f"Excluded {excluded} metadata-only "
                "records from claim evidence ranking."
            )

        if not candidates:

            return EvidenceCollection(
                query=query,
                items=[],
                total_evidence=0,
                duration_seconds=round(
                    time.perf_counter() - started_at,
                    4,
                ),
                warnings=warnings[:50],
            )

        texts = [
            self.build_embedding_text(item)
            for item in candidates
        ]

        if any(
            len(item.text) > MAX_EMBEDDING_TEXT
            for item in candidates
        ):

            warnings.append(
                "Long evidence records are ranked "
                "using truncated text."
            )

        try:

            query_vector = (
                self.embedding_engine.embed_query(
                    query
                )
            )

            vectors, _ = (
                self.embedding_engine.embed_texts(
                    texts
                )
            )

            query_vector = np.asarray(
                query_vector,
                dtype=np.float32,
            )

            vectors = np.asarray(
                vectors,
                dtype=np.float32,
            )

            if (
                query_vector.ndim != 2
                or query_vector.shape[0] != 1
                or vectors.ndim != 2
                or vectors.shape[0] != len(candidates)
                or vectors.shape[1]
                != query_vector.shape[1]
            ):

                raise EvidenceRankingError(
                    "Invalid embedding dimensions."
                )

            if (
                not np.isfinite(vectors).all()
                or not np.isfinite(query_vector).all()
            ):

                raise EvidenceRankingError(
                    "Non-finite evidence embeddings."
                )

            query_norm = np.linalg.norm(
                query_vector.astype(np.float64),
                axis=1,
            )

            vector_norms = np.linalg.norm(
                vectors.astype(np.float64),
                axis=1,
            )

            if (
                np.any(query_norm <= 1e-12)
                or np.any(vector_norms <= 1e-12)
            ):

                raise EvidenceRankingError(
                    "Zero-length evidence embedding."
                )

            scores = (
                vectors @ query_vector[0]
            ) / (
                vector_norms * query_norm[0]
            )

            scores = np.clip(
                scores,
                -1.0,
                1.0,
            )

        except (
            EmbeddingError,
            ValueError,
            TypeError,
        ) as exc:

            raise EvidenceRankingError(
                "Unable to rank evidence."
            ) from exc

        ranked = []

        for item, score in zip(
            candidates,
            scores,
        ):

            score = float(score)

            if score < minimum_score:

                continue

            ranked.append(
                item.model_copy(
                    deep=True,
                    update={
                        "relevance_score": score,
                    },
                )
            )

        ranked.sort(
            key=lambda item: (
                -item.relevance_score,
                item.evidence_id,
            )
        )

        ranked = ranked[:top_k]

        return EvidenceCollection(
            query=query,
            items=ranked,
            total_evidence=len(ranked),
            duration_seconds=round(
                time.perf_counter() - started_at,
                4,
            ),
            warnings=warnings[:50],
        )
