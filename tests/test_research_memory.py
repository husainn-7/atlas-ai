
import sqlite3

import pytest

from pydantic import ValidationError

from memory.database import (
    MemoryDatabase,
    MemoryDatabaseError,
    DatabaseVersionError,
)

from memory.repository import (
    ResearchRepository,
    ResearchMemoryError,
    DuplicateRecordError,
    RecordIntegrityError,
)

from memory.schemas import ResearchRecord

from memory.config import SUPPORTED_RECORD_TYPES


# =========================================
# FIXTURES
# =========================================

@pytest.fixture
def database(tmp_path):

    return MemoryDatabase(
        tmp_path / "research.db"
    )


@pytest.fixture
def repository(database):

    return ResearchRepository(database)


def make_record(
    record_type="structured_answer",
    **overrides,
):

    data = {
        "record_type": record_type,

        "title": "Cybersecurity Research",

        "query": "How does AI detect threats?",

        "payload": {
            "summary": "Example research result.",
            "findings": ["Anomaly detection"],
        },

        "application_version": "0.6.0",

        "tags": ["AI", "Cybersecurity"],
    }

    data.update(overrides)

    return ResearchRecord(**data)


# =========================================
# MEMORY SCHEMA TESTS
# =========================================

class TestResearchRecord:

    def test_default_identifier(self):

        record = make_record()

        assert len(record.record_id) == 32

    def test_unique_identifiers(self):

        assert (
            make_record().record_id
            != make_record().record_id
        )

    def test_normalised_tags(self):

        record = make_record(
            tags=[" AI ", "ai", "Security"]
        )

        assert record.tags == [
            "ai",
            "security",
        ]

    def test_empty_payload(self):

        with pytest.raises(ValidationError):

            make_record(payload={})

    def test_non_finite_payload(self):

        with pytest.raises(ValidationError):

            make_record(
                payload={
                    "score": float("nan")
                }
            )

    def test_invalid_timestamp(self):

        with pytest.raises(ValidationError):

            make_record(
                created_at="invalid"
            )

    def test_timestamp_requires_timezone(self):

        with pytest.raises(ValidationError):

            make_record(
                created_at="2026-01-01T10:00:00"
            )

    def test_updated_before_created(self):

        with pytest.raises(ValidationError):

            make_record(
                created_at=(
                    "2026-02-01T00:00:00Z"
                ),

                updated_at=(
                    "2026-01-01T00:00:00Z"
                ),
            )

    def test_verified_record_rejected(self):

        with pytest.raises(ValidationError):

            make_record(
                independently_verified=True
            )

    @pytest.mark.parametrize(
        "record_type",
        SUPPORTED_RECORD_TYPES,
    )
    def test_supported_record_types(
        self,
        record_type,
    ):

        record = make_record(record_type)

        assert record.record_type == record_type


# =========================================
# DATABASE TESTS
# =========================================

class TestMemoryDatabase:

    def test_initialisation(self, database):

        assert database.initialise() == 1

        assert database.database_path.exists()

    def test_schema_version(self, database):

        database.initialise()

        assert database.get_schema_version() == 1

    def test_repeated_initialisation(self, database):

        database.initialise()

        assert database.initialise() == 1

    def test_integrity_check(self, database):

        database.initialise()

        assert database.integrity_check()

    def test_database_size(self, database):

        database.initialise()

        assert database.get_database_size() > 0

    def test_foreign_keys(self, database):

        database.initialise()

        with database.transaction() as connection:

            result = connection.execute(
                "PRAGMA foreign_keys"
            ).fetchone()[0]

        assert result == 1

    def test_secure_delete(self, database):

        database.initialise()

        with database.transaction() as connection:

            result = connection.execute(
                "PRAGMA secure_delete"
            ).fetchone()[0]

        assert result == 1

    def test_unsupported_version(self, database):

        database.initialise()

        with database.transaction(
            write=True
        ) as connection:

            connection.execute(
                "PRAGMA user_version = 999"
            )

        with pytest.raises(DatabaseVersionError):

            database.initialise()

    def test_unrecognised_database(self, database):

        with database.transaction(
            write=True
        ) as connection:

            connection.execute(
                "CREATE TABLE unknown (id INTEGER)"
            )

        with pytest.raises(DatabaseVersionError):

            database.initialise()

    def test_missing_required_table(self, database):

        database.initialise()

        with database.transaction(
            write=True
        ) as connection:

            connection.execute(
                "DROP TABLE research_tags"
            )

        with pytest.raises(DatabaseVersionError):

            database.initialise()

    def test_transaction_rollback(self, database):

        database.initialise()

        with pytest.raises(RuntimeError):

            with database.transaction(
                write=True
            ) as connection:

                connection.execute(
                    "CREATE TABLE rollback_test (id INTEGER)"
                )

                raise RuntimeError(
                    "Rollback test"
                )

        with database.transaction() as connection:

            row = connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE name = 'rollback_test'
                """
            ).fetchone()

        assert row is None

    def test_sql_error_wrapped(self, database):

        database.initialise()

        with pytest.raises(MemoryDatabaseError):

            with database.transaction() as connection:

                connection.execute(
                    "SELECT * FROM nonexistent_table"
                )


# =========================================
# RESEARCH REPOSITORY TESTS
# =========================================

class TestResearchRepository:

    def test_save_record(self, repository):

        record = make_record()

        identifier = repository.save(
            record,
            confirmed=True,
        )

        assert identifier == record.record_id

    def test_restore_record(self, repository):

        record = make_record()

        repository.save(
            record,
            confirmed=True,
        )

        restored = repository.get(
            record.record_id
        )

        assert restored == record

    def test_persistent_restoration(
        self,
        database,
        repository,
    ):

        record = make_record()

        repository.save(
            record,
            confirmed=True,
        )

        reopened = ResearchRepository(
            MemoryDatabase(
                database.database_path
            )
        )

        assert reopened.get(
            record.record_id
        ) == record

    def test_confirmation_required(self, repository):

        with pytest.raises(ResearchMemoryError):

            repository.save(make_record())

    def test_boolean_confirmation(self, repository):

        with pytest.raises(ResearchMemoryError):

            repository.save(
                make_record(),
                confirmed=1,
            )

    def test_duplicate_record(self, repository):

        record = make_record()

        repository.save(
            record,
            confirmed=True,
        )

        with pytest.raises(DuplicateRecordError):

            repository.save(
                record,
                confirmed=True,
            )

    def test_record_exists(self, repository):

        record = make_record()

        assert not repository.exists(
            record.record_id
        )

        repository.save(
            record,
            confirmed=True,
        )

        assert repository.exists(
            record.record_id
        )

    def test_missing_record(self, repository):

        assert repository.get(
            "a" * 32
        ) is None

    @pytest.mark.parametrize(
        "identifier",
        [
            "",
            "invalid",
            None,
            123,
            "a" * 33,
            "' OR 1=1 --",
        ],
    )
    def test_invalid_identifier(
        self,
        repository,
        identifier,
    ):

        with pytest.raises(ResearchMemoryError):

            repository.get(identifier)

    def test_update_title(self, repository):

        record = make_record()

        repository.save(
            record,
            confirmed=True,
        )

        updated = repository.update_metadata(
            record.record_id,

            title="Updated Research",

            confirmed=True,
        )

        assert updated.title == "Updated Research"

        assert repository.get(
            record.record_id
        ).title == "Updated Research"

    def test_update_tags(self, repository):

        record = make_record()

        repository.save(
            record,
            confirmed=True,
        )

        repository.update_metadata(
            record.record_id,

            tags=["Machine Learning", "AI"],

            confirmed=True,
        )

        restored = repository.get(
            record.record_id
        )

        assert restored.tags == [
            "ai",
            "machine learning",
        ]

    def test_update_preserves_payload(self, repository):

        record = make_record()

        repository.save(
            record,
            confirmed=True,
        )

        updated = repository.update_metadata(
            record.record_id,

            title="New title",

            confirmed=True,
        )

        assert updated.payload == record.payload

        assert updated.created_at == record.created_at

    def test_invalid_metadata_update(self, repository):

        record = make_record()

        repository.save(
            record,
            confirmed=True,
        )

        with pytest.raises(ResearchMemoryError):

            repository.update_metadata(
                record.record_id,

                title="",

                confirmed=True,
            )

        assert repository.get(
            record.record_id
        ).title == record.title

    def test_update_confirmation(self, repository):

        with pytest.raises(ResearchMemoryError):

            repository.update_metadata(
                "a" * 32,

                title="Updated",
            )

    def test_update_missing_record(self, repository):

        assert repository.update_metadata(
            "a" * 32,

            title="Updated",

            confirmed=True,
        ) is None

    def test_delete_record(self, repository):

        record = make_record()

        repository.save(
            record,
            confirmed=True,
        )

        assert repository.delete(
            record.record_id,
            confirmed=True,
        )

        assert not repository.exists(
            record.record_id
        )

    def test_delete_confirmation(self, repository):

        record = make_record()

        repository.save(
            record,
            confirmed=True,
        )

        with pytest.raises(ResearchMemoryError):

            repository.delete(
                record.record_id
            )

        assert repository.exists(
            record.record_id
        )

    def test_delete_missing_record(self, repository):

        assert not repository.delete(
            "a" * 32,
            confirmed=True,
        )

    def test_tag_cascade_deletion(
        self,
        repository,
        database,
    ):

        record = make_record()

        repository.save(
            record,
            confirmed=True,
        )

        repository.delete(
            record.record_id,
            confirmed=True,
        )

        with database.transaction() as connection:

            count = connection.execute(
                "SELECT COUNT(*) FROM research_tags"
            ).fetchone()[0]

        assert count == 0

    def test_modified_payload_rejected(
        self,
        repository,
        database,
    ):

        record = make_record()

        repository.save(
            record,
            confirmed=True,
        )

        with database.transaction(
            write=True
        ) as connection:

            connection.execute(
                """
                UPDATE research_records
                SET payload_json = ?
                WHERE record_id = ?
                """,
                (
                    '{"modified": true}',
                    record.record_id,
                ),
            )

        with pytest.raises(RecordIntegrityError):

            repository.get(
                record.record_id
            )

    def test_modified_hash_rejected(
        self,
        repository,
        database,
    ):

        record = make_record()

        repository.save(
            record,
            confirmed=True,
        )

        with database.transaction(
            write=True
        ) as connection:

            connection.execute(
                """
                UPDATE research_records
                SET payload_hash = ?
                WHERE record_id = ?
                """,
                (
                    "0" * 64,
                    record.record_id,
                ),
            )

        with pytest.raises(RecordIntegrityError):

            repository.get(
                record.record_id
            )

    def test_unicode_roundtrip(self, repository):

        record = make_record(
            payload={
                "text": "Research: مرحبا — café"
            }
        )

        repository.save(
            record,
            confirmed=True,
        )

        assert repository.get(
            record.record_id
        ).payload == record.payload

    def test_parameterised_values(self, repository):

        record = make_record(
            title="Research'; DROP TABLE research_records; --"
        )

        repository.save(
            record,
            confirmed=True,
        )

        assert repository.get(
            record.record_id
        ).title == record.title

    def test_empty_statistics(self, repository):

        result = repository.statistics()

        assert result.total_records == 0

        assert result.oldest_record_at is None

    def test_statistics_by_type(self, repository):

        for record_type in SUPPORTED_RECORD_TYPES:

            repository.save(
                make_record(record_type),
                confirmed=True,
            )

        result = repository.statistics()

        assert result.total_records == 5

        assert all(
            count == 1
            for count in result.records_by_type.values()
        )

        assert result.oldest_record_at is not None

        assert result.newest_record_at is not None
