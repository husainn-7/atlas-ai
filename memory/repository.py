
import json
import re
import hashlib

from pydantic import ValidationError

from memory.database import MemoryDatabase

from memory.schemas import (
    ResearchRecord,
    MemoryStatistics,
    utc_timestamp,
)

from memory.config import (
    MAX_RECORD_BYTES,
    SUPPORTED_RECORD_TYPES,
)


class ResearchMemoryError(Exception):
    pass


class DuplicateRecordError(ResearchMemoryError):
    pass


class RecordIntegrityError(ResearchMemoryError):
    pass


class ResearchRepository:

    def __init__(self, database=None):

        self.database = (
            database
            if database is not None
            else MemoryDatabase()
        )

        self.database.initialise()

    # =====================================
    # VALIDATION AND SERIALISATION
    # =====================================

    @staticmethod
    def validate_record_id(record_id):

        if (
            not isinstance(record_id, str)
            or not re.fullmatch(
                r"[a-f0-9]{32}",
                record_id,
            )
        ):

            raise ResearchMemoryError(
                "Invalid research record identifier."
            )

        return record_id

    @staticmethod
    def validate_record(record):

        if not isinstance(record, ResearchRecord):

            raise ResearchMemoryError(
                "Expected a research record."
            )

        try:

            return ResearchRecord.model_validate(
                record.model_dump()
            )

        except ValidationError as exc:

            raise ResearchMemoryError(
                "Invalid research record."
            ) from exc

    @staticmethod
    def serialise_payload(payload):

        try:

            text = json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )

            encoded = text.encode("utf-8")

        except (
            TypeError,
            ValueError,
            OverflowError,
            RecursionError,
        ) as exc:

            raise ResearchMemoryError(
                "Unable to serialise research payload."
            ) from exc

        size = len(encoded)

        if not 1 <= size <= MAX_RECORD_BYTES:

            raise ResearchMemoryError(
                "Research payload exceeds storage limits."
            )

        fingerprint = hashlib.sha256(
            encoded
        ).hexdigest()

        return text, size, fingerprint

    @staticmethod
    def load_tags(connection, record_id):

        rows = connection.execute(
            """
            SELECT tag
            FROM research_tags
            WHERE record_id = ?
            ORDER BY tag ASC
            """,
            (record_id,),
        ).fetchall()

        return [
            row["tag"]
            for row in rows
        ]

    def restore_record(self, connection, row):

        try:

            raw = row["payload_json"]

            encoded = raw.encode("utf-8")

            if len(encoded) > MAX_RECORD_BYTES:

                raise RecordIntegrityError(
                    "Stored payload exceeds size limit."
                )

            if len(encoded) != row["payload_bytes"]:

                raise RecordIntegrityError(
                    "Stored payload size mismatch."
                )

            fingerprint = hashlib.sha256(
                encoded
            ).hexdigest()

            if fingerprint != row["payload_hash"]:

                raise RecordIntegrityError(
                    "Stored payload fingerprint mismatch."
                )

            payload = json.loads(raw)

            if row["independently_verified"] != 0:

                raise RecordIntegrityError(
                    "Invalid verification status."
                )

            return ResearchRecord(
                record_id=row["record_id"],

                record_type=row["record_type"],

                title=row["title"],

                query=row["query"],

                payload=payload,

                tags=self.load_tags(
                    connection,
                    row["record_id"],
                ),

                model_name=row["model_name"],

                application_version=(
                    row["application_version"]
                ),

                created_at=row["created_at"],

                updated_at=row["updated_at"],

                independently_verified=False,
            )

        except (
            ValidationError,
            ValueError,
            TypeError,
            AttributeError,
            RecursionError,
        ) as exc:

            raise RecordIntegrityError(
                "Stored research record is invalid."
            ) from exc

    # =====================================
    # SAVE RESEARCH
    # =====================================

    def save(self, record, *, confirmed=False):

        if confirmed is not True:

            raise ResearchMemoryError(
                "Saving research requires "
                "explicit confirmation."
            )

        record = self.validate_record(record)

        payload, size, fingerprint = (
            self.serialise_payload(
                record.payload
            )
        )

        with self.database.transaction(
            write=True
        ) as connection:

            existing = connection.execute(
                """
                SELECT record_id
                FROM research_records
                WHERE record_id = ?
                """,
                (record.record_id,),
            ).fetchone()

            if existing is not None:

                raise DuplicateRecordError(
                    "Research record already exists."
                )

            connection.execute(
                """
                INSERT INTO research_records (
                    record_id,
                    record_type,
                    title,
                    query,
                    payload_json,
                    payload_bytes,
                    payload_hash,
                    model_name,
                    application_version,
                    created_at,
                    updated_at,
                    independently_verified
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?
                )
                """,
                (
                    record.record_id,
                    record.record_type,
                    record.title,
                    record.query,
                    payload,
                    size,
                    fingerprint,
                    record.model_name,
                    record.application_version,
                    record.created_at,
                    record.updated_at,
                    0,
                ),
            )

            connection.executemany(
                """
                INSERT INTO research_tags (
                    record_id,
                    tag
                )
                VALUES (?, ?)
                """,
                [
                    (record.record_id, tag)
                    for tag in record.tags
                ],
            )

        return record.record_id

    # =====================================
    # RETRIEVE RESEARCH
    # =====================================

    def get(self, record_id):

        record_id = self.validate_record_id(
            record_id
        )

        with self.database.transaction() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM research_records
                WHERE record_id = ?
                """,
                (record_id,),
            ).fetchone()

            if row is None:

                return None

            return self.restore_record(
                connection,
                row,
            )

    def exists(self, record_id):

        record_id = self.validate_record_id(
            record_id
        )

        with self.database.transaction() as connection:

            row = connection.execute(
                """
                SELECT 1
                FROM research_records
                WHERE record_id = ?
                """,
                (record_id,),
            ).fetchone()

            return row is not None

    # =====================================
    # UPDATE RECORD METADATA
    # =====================================

    def update_metadata(
        self,
        record_id,
        *,
        title=None,
        tags=None,
        confirmed=False,
    ):

        if confirmed is not True:

            raise ResearchMemoryError(
                "Updating research requires "
                "explicit confirmation."
            )

        record_id = self.validate_record_id(
            record_id
        )

        with self.database.transaction(
            write=True
        ) as connection:

            row = connection.execute(
                """
                SELECT *
                FROM research_records
                WHERE record_id = ?
                """,
                (record_id,),
            ).fetchone()

            if row is None:

                return None

            record = self.restore_record(
                connection,
                row,
            )

            data = record.model_dump()

            if title is not None:

                data["title"] = title

            if tags is not None:

                data["tags"] = tags

            data["updated_at"] = utc_timestamp()

            try:

                updated = ResearchRecord.model_validate(
                    data
                )

            except ValidationError as exc:

                raise ResearchMemoryError(
                    "Invalid research metadata."
                ) from exc

            connection.execute(
                """
                UPDATE research_records
                SET title = ?,
                    updated_at = ?
                WHERE record_id = ?
                """,
                (
                    updated.title,
                    updated.updated_at,
                    record_id,
                ),
            )

            connection.execute(
                """
                DELETE FROM research_tags
                WHERE record_id = ?
                """,
                (record_id,),
            )

            connection.executemany(
                """
                INSERT INTO research_tags (
                    record_id,
                    tag
                )
                VALUES (?, ?)
                """,
                [
                    (record_id, tag)
                    for tag in updated.tags
                ],
            )

            return updated

    # =====================================
    # DELETE RESEARCH
    # =====================================

    def delete(self, record_id, *, confirmed=False):

        if confirmed is not True:

            raise ResearchMemoryError(
                "Deleting research requires "
                "explicit confirmation."
            )

        record_id = self.validate_record_id(
            record_id
        )

        with self.database.transaction(
            write=True
        ) as connection:

            cursor = connection.execute(
                """
                DELETE FROM research_records
                WHERE record_id = ?
                """,
                (record_id,),
            )

            return cursor.rowcount > 0

    # =====================================
    # MEMORY STATISTICS
    # =====================================

    def statistics(self):

        with self.database.transaction() as connection:

            rows = connection.execute(
                """
                SELECT record_type,
                       COUNT(*) AS count
                FROM research_records
                GROUP BY record_type
                """
            ).fetchall()

            counts = {
                record_type: 0
                for record_type in SUPPORTED_RECORD_TYPES
            }

            for row in rows:

                counts[row["record_type"]] = (
                    row["count"]
                )

            timestamps = connection.execute(
                """
                SELECT
                    MIN(created_at) AS oldest,
                    MAX(created_at) AS newest
                FROM research_records
                """
            ).fetchone()

            schema_version = connection.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

            return MemoryStatistics(
                total_records=sum(counts.values()),

                records_by_type=counts,

                database_size_bytes=(
                    self.database.get_database_size()
                ),

                schema_version=schema_version,

                oldest_record_at=timestamps["oldest"],

                newest_record_at=timestamps["newest"],
            )
