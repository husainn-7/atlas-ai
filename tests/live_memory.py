
import time

from pathlib import Path
from tempfile import TemporaryDirectory

from core.schemas import StructuredAnswer

from memory.database import MemoryDatabase
from memory.repository import ResearchRepository
from memory.session import ResearchSession
from memory.integration import capture_research_result
from memory.history import ResearchHistory
from memory.schemas import HistorySearchRequest
from memory.restoration import ResearchMemoryService
from memory.exporter import ResearchExporter


def main():

    started = time.perf_counter()

    print("=" * 70)
    print("ATLAS AI - LIVE PERSISTENCE VALIDATION")
    print("=" * 70)

    with TemporaryDirectory() as directory:

        root = Path(directory)

        database_path = root / "atlas.db"

        repository = ResearchRepository(
            MemoryDatabase(database_path)
        )

        session = ResearchSession()

        question = (
            "How can artificial intelligence "
            "support cybersecurity?"
        )

        answer = StructuredAnswer(
            topic="AI and Cybersecurity",

            summary=(
                "Artificial intelligence can support "
                "cybersecurity through anomaly detection "
                "and pattern recognition."
            ),

            key_points=[
                "Detect unusual network activity.",
                "Identify suspicious behavioural patterns.",
            ],

            limitations=[
                "Independent verification is required.",
            ],
        )

        # TEST 1 - SESSION CAPTURE

        captured = capture_research_result(
            (answer, question),
            session=session,
        )

        assert captured is not None
        assert session.has_result

        print("\n[PASS] Research session capture")

        # TEST 2 - EXPLICIT SAVE

        record = session.prepare_record(
            tags=["AI", "Cybersecurity"],
        )

        record_id = repository.save(
            record,
            confirmed=True,
        )

        assert repository.exists(record_id)

        print("[PASS] SQLite research storage")
        print(f"Record ID: {record_id}")

        # TEST 3 - REOPEN DATABASE

        session.clear()

        del repository

        repository = ResearchRepository(
            MemoryDatabase(database_path)
        )

        assert repository.exists(record_id)
        assert not session.has_result

        print("[PASS] Persistence after reopening")

        # TEST 4 - HISTORY SEARCH

        history = ResearchHistory(repository)

        matches = history.search(
            HistorySearchRequest(
                search_text="cybersecurity",
                record_type="structured_answer",
                tag="ai",
            )
        )

        assert matches.total_matches == 1
        assert matches.records[0].record_id == record_id

        print("[PASS] Combined history filtering")

        # TEST 5 - TYPED RESTORATION

        service = ResearchMemoryService(
            repository
        )

        restored = service.restore(record_id)

        assert isinstance(
            restored,
            StructuredAnswer,
        )

        assert restored == answer

        print("[PASS] Exact typed research restoration")

        # TEST 6 - JSON EXPORT

        exporter = ResearchExporter(
            repository=repository,
            export_directory=root / "reports",
        )

        json_path = exporter.export(
            record_id,
            file_format="json",
            confirmed=True,
        )

        assert json_path.is_file()

        print("[PASS] JSON research export")

        # TEST 7 - MARKDOWN EXPORT

        markdown_path = exporter.export(
            record_id,
            file_format="markdown",
            confirmed=True,
        )

        assert markdown_path.is_file()

        assert "anomaly detection" in (
            markdown_path.read_text(
                encoding="utf-8"
            )
        )

        print("[PASS] Markdown research export")

        # TEST 8 - DATABASE INTEGRITY

        statistics = repository.statistics()

        assert statistics.total_records == 1

        assert repository.database.integrity_check()

        print("[PASS] Database integrity validation")

        print(
            f"\nDatabase size: "
            f"{statistics.database_size_bytes:,} bytes"
        )

        print(
            f"JSON export size: "
            f"{json_path.stat().st_size:,} bytes"
        )

        print(
            f"Markdown export size: "
            f"{markdown_path.stat().st_size:,} bytes"
        )

        # TEST 9 - RESEARCH DELETION

        assert repository.delete(
            record_id,
            confirmed=True,
        )

        assert repository.get(record_id) is None

        assert (
            repository.statistics().total_records == 0
        )

        assert json_path.exists()
        assert markdown_path.exists()

        print("\n[PASS] Confirmed research deletion")

    print("\n" + "=" * 70)
    print("PERSISTENCE VALIDATION SUMMARY")
    print("=" * 70)

    print("Validation scenarios: 9/9 passed")
    print("LLM inference calls: 0")
    print("External API requests: 0")
    print("Database integrity: OK")
    print("Temporary validation files: Cleaned")

    print(
        f"Total duration: "
        f"{time.perf_counter() - started:.4f}s"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
