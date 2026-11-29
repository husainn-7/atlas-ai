
"""Parameterised research history search for ATLAS AI."""

import time

from memory.repository import (
    ResearchRepository,
    ResearchMemoryError,
)

from memory.schemas import (
    HistorySearchRequest,
    HistorySearchResponse,
    ResearchRecordSummary,
)


class ResearchHistory:

    def __init__(self, repository=None):

        self.repository = (
            repository
            if repository is not None
            else ResearchRepository()
        )

    @staticmethod
    def build_parameters(request):

        return {
            "search_text": request.search_text or None,
            "record_type": request.record_type,
            "tag": request.tag,
            "sort_order": request.sort_order,
            "limit": request.limit,
            "offset": request.offset,
        }

    def search(self, request=None):

        started = time.perf_counter()

        if request is None:

            request = HistorySearchRequest()

        if not isinstance(
            request,
            HistorySearchRequest,
        ):

            raise ResearchMemoryError(
                "Expected a history search request."
            )

        request = HistorySearchRequest.model_validate(
            request.model_dump()
        )

        if request.offset > 2**63 - 1:

            raise ResearchMemoryError(
                "History offset exceeds database limits."
            )

        parameters = self.build_parameters(request)

        with self.repository.database.transaction() as connection:

            total_matches = connection.execute(
                """
                SELECT COUNT(*)
                FROM research_records r

                WHERE
                    (
                        :search_text IS NULL
                        OR instr(
                            lower(r.title),
                            lower(:search_text)
                        ) > 0
                        OR instr(
                            lower(r.query),
                            lower(:search_text)
                        ) > 0
                    )

                    AND
                    (
                        :record_type IS NULL
                        OR r.record_type = :record_type
                    )

                    AND
                    (
                        :tag IS NULL
                        OR EXISTS (
                            SELECT 1
                            FROM research_tags t
                            WHERE t.record_id = r.record_id
                            AND t.tag = :tag
                        )
                    )
                """,
                parameters,
            ).fetchone()[0]

            rows = connection.execute(
                """
                SELECT
                    r.record_id,
                    r.record_type,
                    r.title,
                    r.query,
                    r.model_name,
                    r.application_version,
                    r.created_at,
                    r.updated_at,
                    r.payload_bytes

                FROM research_records r

                WHERE
                    (
                        :search_text IS NULL
                        OR instr(
                            lower(r.title),
                            lower(:search_text)
                        ) > 0
                        OR instr(
                            lower(r.query),
                            lower(:search_text)
                        ) > 0
                    )

                    AND
                    (
                        :record_type IS NULL
                        OR r.record_type = :record_type
                    )

                    AND
                    (
                        :tag IS NULL
                        OR EXISTS (
                            SELECT 1
                            FROM research_tags t
                            WHERE t.record_id = r.record_id
                            AND t.tag = :tag
                        )
                    )

                ORDER BY

                    CASE
                        WHEN :sort_order = 'newest'
                        THEN julianday(r.created_at)
                    END DESC,

                    CASE
                        WHEN :sort_order = 'oldest'
                        THEN julianday(r.created_at)
                    END ASC,

                    r.record_id ASC

                LIMIT :limit OFFSET :offset
                """,
                parameters,
            ).fetchall()

            records = []

            for row in rows:

                summary = ResearchRecordSummary(
                    **dict(row),

                    tags=self.repository.load_tags(
                        connection,
                        row["record_id"],
                    ),
                )

                records.append(summary)

        return HistorySearchResponse(
            records=records,

            total_matches=total_matches,

            returned_count=len(records),

            offset=request.offset,

            limit=request.limit,

            duration_seconds=round(
                time.perf_counter() - started,
                4,
            ),
        )
