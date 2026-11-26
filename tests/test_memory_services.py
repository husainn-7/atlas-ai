
import json

import pytest

from core.schemas import StructuredAnswer

from memory.database import MemoryDatabase

from memory.repository import (
    ResearchRepository,
    ResearchMemoryError,
)

from memory.schemas import (
    HistorySearchRequest,
    ResearchRecord,
)

from memory.history import ResearchHistory

from memory.restoration import (
    ResearchRecordCodec,
    ResearchMemoryService,
    RecordRestorationError,
)

from memory.exporter import (
    ResearchExporter,
    ResearchExportError,
)

from tests.test_research_memory import make_record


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
        topic="Artificial Intelligence",

        summary=(
            "AI can support cybersecurity "
            "through anomaly detection."
        ),

        key_points=[
            "Detect unusual network activity."
        ],

        limitations=[
            "Requires independent verification."
        ],
    )


@pytest.fixture
def service(repository):

    return ResearchMemoryService(
        repository
    )


@pytest.fixture
def saved_id(service, answer):

    return service.save_result(
        answer,

        query=QUESTION,

        tags=["ai", "cybersecurity"],

        confirmed=True,
    )


@pytest.fixture
def exporter(repository, tmp_path):

    return ResearchExporter(
        repository=repository,

        export_directory=tmp_path / "reports",
    )


# =========================================
# HISTORY SEARCH
# =========================================

class TestHistorySearch:

    def test_empty_history(self, repository):

        result = ResearchHistory(
            repository
        ).search()

        assert result.total_matches == 0

        assert result.records == []

    def test_list_records(
        self, repository, saved_id
    ):

        result = ResearchHistory(
            repository
        ).search()

        assert result.total_matches == 1

        assert result.records[0].record_id == (
            saved_id
        )

    def test_title_search(
        self, repository, saved_id
    ):

        result = ResearchHistory(
            repository
        ).search(
            HistorySearchRequest(
                search_text="ARTIFICIAL"
            )
        )

        assert result.total_matches == 1

    def test_query_search(
        self, repository, saved_id
    ):

        result = ResearchHistory(
            repository
        ).search(
            HistorySearchRequest(
                search_text="cybersecurity"
            )
        )

        assert result.total_matches == 1

    def test_type_filter(
        self, repository, saved_id
    ):

        repository.save(
            make_record("academic_search"),

            confirmed=True,
        )

        result = ResearchHistory(
            repository
        ).search(
            HistorySearchRequest(
                record_type="academic_search"
            )
        )

        assert result.total_matches == 1

        assert result.records[0].record_type == (
            "academic_search"
        )

    def test_tag_filter(
        self, repository, saved_id
    ):

        result = ResearchHistory(
            repository
        ).search(
            HistorySearchRequest(
                tag="CYBERSECURITY"
            )
        )

        assert result.total_matches == 1

    def test_combined_filters(
        self, repository, saved_id
    ):

        result = ResearchHistory(
            repository
        ).search(
            HistorySearchRequest(
                search_text="AI",

                record_type="structured_answer",

                tag="cybersecurity",
            )
        )

        assert result.total_matches == 1

    def test_no_matching_records(
        self, repository, saved_id
    ):

        result = ResearchHistory(
            repository
        ).search(
            HistorySearchRequest(
                search_text="chocolate cake"
            )
        )

        assert result.total_matches == 0

    def test_pagination(self, repository):

        for index in range(5):

            repository.save(
                make_record(
                    title=f"Research {index}"
                ),

                confirmed=True,
            )

        history = ResearchHistory(repository)

        first = history.search(
            HistorySearchRequest(
                limit=2
            )
        )

        second = history.search(
            HistorySearchRequest(
                limit=2,
                offset=2,
            )
        )

        assert first.total_matches == 5

        assert first.returned_count == 2

        assert first.has_more

        assert {
            item.record_id
            for item in first.records
        }.isdisjoint({
            item.record_id
            for item in second.records
        })

    def test_final_page(self, repository):

        repository.save(
            make_record(),
            confirmed=True,
        )

        result = ResearchHistory(
            repository
        ).search(
            HistorySearchRequest(limit=1)
        )

        assert not result.has_more

    def test_offset_beyond_results(
        self, repository, saved_id
    ):

        result = ResearchHistory(
            repository
        ).search(
            HistorySearchRequest(offset=100)
        )

        assert result.returned_count == 0

        assert not result.has_more

    @pytest.mark.parametrize(
        "order, expected",
        [
            ("newest", "New research"),
            ("oldest", "Old research"),
        ],
    )
    def test_sort_order(
        self, repository, order, expected
    ):

        for title, timestamp in [
            (
                "Old research",
                "2025-01-01T00:00:00Z",
            ),
            (
                "New research",
                "2026-01-01T00:00:00Z",
            ),
        ]:

            repository.save(
                make_record(
                    title=title,

                    created_at=timestamp,

                    updated_at=timestamp,
                ),

                confirmed=True,
            )

        result = ResearchHistory(
            repository
        ).search(
            HistorySearchRequest(
                sort_order=order
            )
        )

        assert result.records[0].title == expected

    def test_literal_search(
        self, repository
    ):

        repository.save(
            make_record(
                title="Research 100%"
            ),

            confirmed=True,
        )

        repository.save(
            make_record(
                title="Other research"
            ),

            confirmed=True,
        )

        result = ResearchHistory(
            repository
        ).search(
            HistorySearchRequest(
                search_text="%"
            )
        )

        assert result.total_matches == 1

    def test_sql_injection_treated_as_text(
        self, repository, saved_id
    ):

        result = ResearchHistory(
            repository
        ).search(
            HistorySearchRequest(
                search_text="' OR 1=1 --"
            )
        )

        assert result.total_matches == 0

        assert repository.exists(saved_id)

    def test_invalid_request(self, repository):

        with pytest.raises(ResearchMemoryError):

            ResearchHistory(
                repository
            ).search({})

    def test_excessive_offset(self, repository):

        with pytest.raises(ResearchMemoryError):

            ResearchHistory(
                repository
            ).search(
                HistorySearchRequest(
                    offset=2**64
                )
            )


# =========================================
# TYPED RESTORATION
# =========================================

class TestResearchRestoration:

    def test_encode_answer(self, answer):

        record = ResearchRecordCodec.encode(
            answer,
            query=QUESTION,
        )

        assert record.record_type == (
            "structured_answer"
        )

        assert record.payload == (
            answer.model_dump(mode="json")
        )

    def test_decode_answer(self, answer):

        record = ResearchRecordCodec.encode(
            answer,
            query=QUESTION,
        )

        restored = ResearchRecordCodec.decode(
            record
        )

        assert restored == answer

        assert isinstance(
            restored,
            StructuredAnswer,
        )

    def test_service_restoration(
        self, service, answer, saved_id
    ):

        assert service.restore(
            saved_id
        ) == answer

    def test_restore_after_reopening(
        self, repository, answer, saved_id
    ):

        reopened = ResearchMemoryService(
            ResearchRepository(
                MemoryDatabase(
                    repository.database.database_path
                )
            )
        )

        assert reopened.restore(
            saved_id
        ) == answer

    def test_save_confirmation(
        self, service, answer
    ):

        with pytest.raises(ResearchMemoryError):

            service.save_result(
                answer,
                query=QUESTION,
            )

    def test_unsupported_result(self):

        with pytest.raises(
            RecordRestorationError
        ):

            ResearchRecordCodec.encode(
                {},
                query=QUESTION,
            )

    def test_invalid_payload(self):

        record = make_record(
            payload={"invalid": True}
        )

        with pytest.raises(
            RecordRestorationError
        ):

            ResearchRecordCodec.decode(
                record
            )

    def test_missing_record(self, service):

        assert service.restore(
            "a" * 32
        ) is None

    def test_all_record_schemas_registered(self):

        for record_type in [
            "structured_answer",
            "research_report",
            "academic_search",
            "grounded_answer",
            "evidence_assessment",
        ]:

            assert ResearchRecordCodec.get_schema(
                record_type
            ) is not None

    def test_custom_title_and_tags(self, answer):

        record = ResearchRecordCodec.encode(
            answer,

            query=QUESTION,

            title="My research",

            tags=["AI"],
        )

        assert record.title == "My research"

        assert record.tags == ["ai"]


# =========================================
# RESEARCH EXPORT
# =========================================

class TestResearchExport:

    def test_json_export(
        self, exporter, saved_id
    ):

        path = exporter.export(
            saved_id,
            confirmed=True,
        )

        assert path.exists()

        assert path.suffix == ".json"

        data = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

        assert data["record_id"] == saved_id

    def test_json_roundtrip(
        self, exporter, saved_id, answer
    ):

        path = exporter.export(
            saved_id,
            confirmed=True,
        )

        record = ResearchRecord.model_validate_json(
            path.read_text(
                encoding="utf-8"
            )
        )

        assert ResearchRecordCodec.decode(
            record
        ) == answer

    def test_markdown_export(
        self, exporter, saved_id
    ):

        path = exporter.export(
            saved_id,

            file_format="markdown",

            confirmed=True,
        )

        assert path.suffix == ".md"

        text = path.read_text(
            encoding="utf-8"
        )

        assert "# Artificial Intelligence" in text

        assert "## Research results" in text

        assert "anomaly detection" in text

        assert "## Verification notice" in text

    def test_export_confirmation(
        self, exporter, saved_id
    ):

        with pytest.raises(
            ResearchExportError
        ):

            exporter.export(saved_id)

    def test_unsupported_format(
        self, exporter, saved_id
    ):

        with pytest.raises(
            ResearchExportError
        ):

            exporter.export(
                saved_id,

                file_format="exe",

                confirmed=True,
            )

    def test_missing_record(self, exporter):

        with pytest.raises(
            ResearchExportError
        ):

            exporter.export(
                "a" * 32,

                confirmed=True,
            )

    def test_no_overwrite(
        self, exporter, saved_id
    ):

        path = exporter.export(
            saved_id,
            confirmed=True,
        )

        original = path.read_bytes()

        with pytest.raises(
            ResearchExportError
        ):

            exporter.export(
                saved_id,
                confirmed=True,
            )

        assert path.read_bytes() == original

    def test_export_formats_coexist(
        self, exporter, saved_id
    ):

        first = exporter.export(
            saved_id,
            confirmed=True,
        )

        second = exporter.export(
            saved_id,

            file_format="markdown",

            confirmed=True,
        )

        assert first.exists()

        assert second.exists()

        assert first != second

    def test_html_escaping(self, exporter):

        text = exporter.safe_markdown(
            "<script>alert(1)</script>"
        )

        assert "<script>" not in text

        assert "&lt;script&gt;" in text

    def test_export_does_not_modify_record(
        self, exporter, repository, saved_id
    ):

        original = repository.get(saved_id)

        exporter.export(
            saved_id,

            file_format="markdown",

            confirmed=True,
        )

        assert repository.get(
            saved_id
        ) == original
