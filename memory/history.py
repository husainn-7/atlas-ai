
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
    def build_filters(request):

        conditions = []
        parameters = []

        if request.search_text:

            conditions.append(
                """
                (
                    instr(lower(r.title), lower(?)) > 0
                    OR
                    instr(lower(r.query), lower(?)) > 0
                )
                """
            )

            parameters.extend([
                request.search_text,
                request.search_text,
            ])

        if request.record_type:

            conditions.append(
                "r.record_type = ?"
            )

            parameters.append(
                request.record_type
            )

        if request.tag:

            conditions.append(
                """
                EXISTS (
                    SELECT 1
                    FROM research_tags t
                    WHERE t.record_id = r.record_id
                    AND t.tag = ?
                )
                """
            )

            parameters.append(request.tag)

        where_clause = (
            " WHERE " + " AND ".join(conditions)
            if conditions
            else ""
        )

        return where_clause, parameters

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

        where_clause, parameters = (
            self.build_filters(request)
        )

        direction = (
            "DESC"
            if request.sort_order == "newest"
            else "ASC"
        )

        with self.repository.database.transaction() as connection:

            total_matches = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM research_records r
                {where_clause}
                """,
                parameters,
            ).fetchone()[0]

            rows = connection.execute(
                f"""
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
                {where_clause}
                ORDER BY
                    julianday(r.created_at) {direction},
                    r.record_id ASC
                LIMIT ? OFFSET ?
                """,
                [
                    *parameters,
                    request.limit,
                    request.offset,
                ],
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
