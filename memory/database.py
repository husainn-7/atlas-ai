
import sqlite3

from pathlib import Path
from contextlib import contextmanager

from memory.config import (
    MEMORY_DATABASE_PATH,
    DATABASE_SCHEMA_VERSION,
    DATABASE_TIMEOUT,
    DATABASE_BUSY_TIMEOUT_MS,
    MAX_RECORD_BYTES,
)


class MemoryDatabaseError(Exception):
    pass


class DatabaseVersionError(MemoryDatabaseError):
    pass


class MemoryDatabase:

    def __init__(
        self,
        database_path=MEMORY_DATABASE_PATH,
    ):

        self.database_path = Path(
            database_path
        ).expanduser().resolve()

    # =====================================
    # DATABASE CONNECTION
    # =====================================

    def connect(self):

        connection = None

        try:

            self.database_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            connection = sqlite3.connect(
                str(self.database_path),
                timeout=DATABASE_TIMEOUT,
            )

            connection.row_factory = sqlite3.Row

            connection.execute(
                "PRAGMA foreign_keys = ON"
            )

            connection.execute(
                f"PRAGMA busy_timeout = "
                f"{DATABASE_BUSY_TIMEOUT_MS}"
            )

            connection.execute(
                "PRAGMA secure_delete = ON"
            )

            return connection

        except (sqlite3.Error, OSError) as exc:

            if connection is not None:

                connection.close()

            raise MemoryDatabaseError(
                "Unable to connect to research memory."
            ) from exc

    # =====================================
    # TRANSACTION MANAGEMENT
    # =====================================

    @contextmanager
    def transaction(self, write=False):

        connection = self.connect()

        try:

            connection.execute(
                "BEGIN IMMEDIATE"
                if write
                else "BEGIN"
            )

            yield connection

            connection.commit()

        except sqlite3.Error as exc:

            connection.rollback()

            raise MemoryDatabaseError(
                f"Database operation failed: {exc}"
            ) from exc

        except BaseException:

            connection.rollback()

            raise

        finally:

            connection.close()

    # =====================================
    # SCHEMA INITIALISATION
    # =====================================

    def initialise(self):

        with self.transaction(write=True) as connection:

            version = connection.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

            if version not in {
                0,
                DATABASE_SCHEMA_VERSION,
            }:

                raise DatabaseVersionError(
                    f"Unsupported database schema "
                    f"version: {version}"
                )

            if version == 0:

                existing_tables = connection.execute(
                    """
                    SELECT name
                    FROM sqlite_master
                    WHERE type = 'table'
                    AND name NOT LIKE 'sqlite_%'
                    """
                ).fetchall()

                if existing_tables:

                    raise DatabaseVersionError(
                        "Unrecognised existing database."
                    )

                self.create_schema(connection)

                connection.execute(
                    f"PRAGMA user_version = "
                    f"{DATABASE_SCHEMA_VERSION}"
                )

            else:

                self.validate_schema(connection)

        return DATABASE_SCHEMA_VERSION

    @staticmethod
    def create_schema(connection):

        connection.execute(
            f"""
            CREATE TABLE research_records (

                record_id TEXT PRIMARY KEY,

                record_type TEXT NOT NULL
                    CHECK (
                        record_type IN (
                            'structured_answer',
                            'research_report',
                            'academic_search',
                            'grounded_answer',
                            'evidence_assessment'
                        )
                    ),

                title TEXT NOT NULL,

                query TEXT NOT NULL,

                payload_json TEXT NOT NULL,

                payload_bytes INTEGER NOT NULL
                    CHECK (
                        payload_bytes > 0
                        AND payload_bytes <= {MAX_RECORD_BYTES}
                    ),

                payload_hash TEXT NOT NULL,

                model_name TEXT,

                application_version TEXT NOT NULL,

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL,

                independently_verified INTEGER
                    NOT NULL DEFAULT 0
                    CHECK (
                        independently_verified = 0
                    )
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE research_tags (

                record_id TEXT NOT NULL,

                tag TEXT NOT NULL,

                PRIMARY KEY (record_id, tag),

                FOREIGN KEY (record_id)
                    REFERENCES research_records(record_id)
                    ON DELETE CASCADE
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX idx_research_created
            ON research_records (
                created_at DESC,
                record_id
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX idx_research_type
            ON research_records (
                record_type
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX idx_research_tags
            ON research_tags (
                tag
            )
            """
        )

    @staticmethod
    def validate_schema(connection):

        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchall()

        tables = {
            row["name"]
            for row in rows
        }

        required = {
            "research_records",
            "research_tags",
        }

        if not required.issubset(tables):

            raise DatabaseVersionError(
                "Research memory database is incomplete."
            )

        columns = connection.execute(
            "PRAGMA table_info(research_records)"
        ).fetchall()

        available_columns = {
            row["name"]
            for row in columns
        }

        expected_columns = {
            "record_id",
            "record_type",
            "title",
            "query",
            "payload_json",
            "payload_bytes",
            "payload_hash",
            "model_name",
            "application_version",
            "created_at",
            "updated_at",
            "independently_verified",
        }

        if not expected_columns.issubset(
            available_columns
        ):

            raise DatabaseVersionError(
                "Research record schema is incomplete."
            )

    # =====================================
    # DATABASE DIAGNOSTICS
    # =====================================

    def get_schema_version(self):

        with self.transaction() as connection:

            return connection.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

    def integrity_check(self):

        with self.transaction() as connection:

            rows = connection.execute(
                "PRAGMA quick_check"
            ).fetchall()

            return (
                len(rows) == 1
                and rows[0][0] == "ok"
            )

    def get_database_size(self):

        try:

            if not self.database_path.exists():

                return 0

            return self.database_path.stat().st_size

        except OSError as exc:

            raise MemoryDatabaseError(
                "Unable to inspect database size."
            ) from exc
