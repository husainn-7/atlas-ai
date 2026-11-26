
from unittest.mock import patch

import pytest

from core.schemas import StructuredAnswer

from memory.database import MemoryDatabase

from memory.repository import (
    ResearchRepository,
    ResearchMemoryError,
)

from memory.session import ResearchSession

from memory.exporter import ResearchExporter

from memory.cli import (
    handle_save,
    handle_history,
    handle_restore,
    handle_export,
    handle_forget,
    handle_memory,
)


QUESTION = "How can AI support cybersecurity?"


@pytest.fixture
def repository(tmp_path):

    return ResearchRepository(
        MemoryDatabase(
            tmp_path / "research.db"
        )
    )


@pytest.fixture
def answer():

    return StructuredAnswer(
        topic="Cybersecurity Research",

        summary=(
            "Artificial intelligence supports "
            "network anomaly detection."
        ),

        key_points=[
            "Detect unusual network activity."
        ],

        limitations=[
            "Independent verification required."
        ],
    )


@pytest.fixture
def session(answer):

    instance = ResearchSession()

    instance.remember(
        answer,
        query=QUESTION,
    )

    return instance


@pytest.fixture
def saved_id(repository, session):

    return repository.save(
        session.prepare_record(),

        confirmed=True,
    )


@pytest.fixture
def exporter(repository, tmp_path):

    return ResearchExporter(
        repository=repository,

        export_directory=tmp_path / "reports",
    )


# =========================================
# RESEARCH SESSION
# =========================================

class TestResearchSession:

    def test_empty_session(self):

        session = ResearchSession()

        assert not session.has_result

        assert session.get_latest() is None

    def test_remember_result(self, session):

        assert session.has_result

        assert (
            session.get_latest().record_type
            == "structured_answer"
        )

    def test_independent_record_copy(self, session):

        latest = session.get_latest()

        latest.title = "Changed title"

        assert (
            session.get_latest().title
            != "Changed title"
        )

    def test_prepare_record(self, session):

        record = session.prepare_record(
            title="Saved Research",

            tags=["AI", "Security"],
        )

        assert record.title == "Saved Research"

        assert record.tags == [
            "ai",
            "security",
        ]

    def test_new_save_identifier(self, session):

        first = session.prepare_record()

        second = session.prepare_record()

        assert first.record_id != second.record_id

    def test_clear_session(self, session):

        session.clear()

        assert not session.has_result

    def test_prepare_empty_session(self):

        with pytest.raises(ResearchMemoryError):

            ResearchSession().prepare_record()


# =========================================
# SAVE COMMAND
# =========================================

class TestSaveCommand:

    def test_successful_save(
        self, session, repository, capsys
    ):

        with patch(
            "builtins.input",

            side_effect=[
                "",
                "AI, cybersecurity",
                "y",
            ],
        ):

            handle_save(session, repository)

        assert repository.statistics().total_records == 1

        assert "saved successfully" in (
            capsys.readouterr().out
        )

    def test_cancelled_save(
        self, session, repository
    ):

        with patch(
            "builtins.input",

            side_effect=["", "", "n"],
        ):

            handle_save(session, repository)

        assert repository.statistics().total_records == 0

    def test_default_confirmation_is_no(
        self, session, repository
    ):

        with patch(
            "builtins.input",

            side_effect=["", "", ""],
        ):

            handle_save(session, repository)

        assert repository.statistics().total_records == 0

    def test_no_latest_result(
        self, repository, capsys
    ):

        handle_save(
            ResearchSession(),
            repository,
        )

        assert "No research result" in (
            capsys.readouterr().out
        )

    def test_invalid_tags(
        self, session, repository
    ):

        with patch(
            "builtins.input",

            side_effect=["", "A" * 51],
        ):

            handle_save(session, repository)

        assert repository.statistics().total_records == 0


# =========================================
# HISTORY COMMAND
# =========================================

class TestHistoryCommand:

    def test_history_display(
        self, repository, saved_id, capsys
    ):

        with patch(
            "builtins.input",

            side_effect=["", "", ""],
        ):

            handle_history(repository)

        output = capsys.readouterr().out

        assert saved_id in output

        assert "Cybersecurity Research" in output

    def test_empty_history(
        self, repository, capsys
    ):

        with patch(
            "builtins.input",

            side_effect=["", "", ""],
        ):

            handle_history(repository)

        assert "No saved research found" in (
            capsys.readouterr().out
        )

    def test_keyword_filter(
        self, repository, saved_id, capsys
    ):

        with patch(
            "builtins.input",

            side_effect=[
                "unrelated keyword",
                "",
                "",
            ],
        ):

            handle_history(repository)

        assert "No saved research found" in (
            capsys.readouterr().out
        )

    def test_invalid_type(
        self, repository, capsys
    ):

        with patch(
            "builtins.input",

            side_effect=["", "99"],
        ):

            handle_history(repository)

        assert "Invalid record type" in (
            capsys.readouterr().out
        )


# =========================================
# RESTORE COMMAND
# =========================================

class TestRestoreCommand:

    def test_successful_restore(
        self, repository, saved_id, capsys
    ):

        with patch(
            "builtins.input",

            return_value=saved_id,
        ):

            handle_restore(repository)

        output = capsys.readouterr().out

        assert "RESTORED RESEARCH" in output

        assert "anomaly detection" in output

        assert "LLM inference: Not required" in output

    def test_missing_record(
        self, repository, capsys
    ):

        with patch(
            "builtins.input",

            return_value="a" * 32,
        ):

            handle_restore(repository)

        assert "Research record not found" in (
            capsys.readouterr().out
        )

    def test_invalid_identifier(
        self, repository, capsys
    ):

        with patch(
            "builtins.input",

            return_value="invalid",
        ):

            handle_restore(repository)

        assert "Invalid research record identifier" in (
            capsys.readouterr().out
        )


# =========================================
# EXPORT COMMAND
# =========================================

class TestExportCommand:

    @pytest.mark.parametrize(
        "choice, extension",
        [
            ("1", "json"),
            ("2", "md"),
        ],
    )
    def test_successful_export(
        self,
        exporter,
        saved_id,
        choice,
        extension,
    ):

        with patch(
            "builtins.input",

            side_effect=[
                saved_id,
                choice,
                "y",
            ],
        ):

            handle_export(
                exporter=exporter
            )

        path = (
            exporter.export_directory
            / f"{saved_id}.{extension}"
        )

        assert path.exists()

    def test_cancelled_export(
        self, exporter, saved_id
    ):

        with patch(
            "builtins.input",

            side_effect=[
                saved_id,
                "1",
                "n",
            ],
        ):

            handle_export(
                exporter=exporter
            )

        assert not exporter.export_directory.exists()


# =========================================
# DELETE COMMAND
# =========================================

class TestForgetCommand:

    def test_successful_deletion(
        self, repository, saved_id
    ):

        with patch(
            "builtins.input",

            side_effect=[
                saved_id,
                "y",
            ],
        ):

            handle_forget(repository)

        assert not repository.exists(saved_id)

    def test_cancelled_deletion(
        self, repository, saved_id
    ):

        with patch(
            "builtins.input",

            side_effect=[
                saved_id,
                "n",
            ],
        ):

            handle_forget(repository)

        assert repository.exists(saved_id)

    def test_missing_record(
        self, repository, capsys
    ):

        with patch(
            "builtins.input",

            return_value="a" * 32,
        ):

            handle_forget(repository)

        assert "Research record not found" in (
            capsys.readouterr().out
        )


# =========================================
# MEMORY STATISTICS
# =========================================

class TestMemoryCommand:

    def test_statistics(
        self, repository, saved_id, capsys
    ):

        handle_memory(repository)

        output = capsys.readouterr().out

        assert "Total saved records: 1" in output

        assert "Database integrity: OK" in output

        assert "Database encryption: Disabled" in output

    def test_empty_database(
        self, repository, capsys
    ):

        handle_memory(repository)

        assert "Total saved records: 0" in (
            capsys.readouterr().out
        )


def test_interrupted_history(repository, capsys):

    with patch(
        "builtins.input",

        side_effect=KeyboardInterrupt,
    ):

        handle_history(repository)

    assert "interrupted" in (
        capsys.readouterr().out
    )
