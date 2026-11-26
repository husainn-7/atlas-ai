
import json

from pydantic import ValidationError

from memory.database import MemoryDatabaseError

from memory.repository import (
    ResearchRepository,
    ResearchMemoryError,
)

from memory.schemas import HistorySearchRequest

from memory.history import ResearchHistory

from memory.restoration import ResearchRecordCodec

from memory.exporter import (
    ResearchExporter,
    ResearchExportError,
)

from memory.session import research_session

from memory.config import SUPPORTED_RECORD_TYPES

from research.cli import safe_text


_shared_repository = None


MEMORY_ERRORS = (
    MemoryDatabaseError,
    ResearchMemoryError,
    ResearchExportError,
    ValidationError,
    OSError,
)


def get_repository():

    global _shared_repository

    if _shared_repository is None:

        _shared_repository = ResearchRepository()

    return _shared_repository


def print_heading(title):

    print("\n" + "=" * 70)

    print(f"ATLAS AI - {title}")

    print("=" * 70)


def confirm(prompt):

    return input(prompt).strip().lower() in {
        "y",
        "yes",
    }


def display_error(error):

    print(
        f"\nResearch memory error: "
        f"{safe_text(error)}"
    )


# =========================================
# SAVE LATEST RESEARCH
# =========================================

def handle_save(session=None, repository=None):

    print_heading("SAVE RESEARCH")

    session = (
        research_session
        if session is None
        else session
    )

    try:

        latest = session.get_latest()

        if latest is None:

            print("\nNo research result available.")

            return

        print(
            f"\nTitle: {safe_text(latest.title)}"
        )

        print(
            f"Type: {latest.record_type}"
        )

        print(
            f"Query: {safe_text(latest.query)}"
        )

        title = input(
            "\nCustom title "
            "(Enter to keep existing): "
        ).strip()

        raw_tags = input(
            "Tags separated by commas "
            "(optional): "
        ).strip()

        tags = [
            tag.strip()
            for tag in raw_tags.split(",")
            if tag.strip()
        ]

        record = session.prepare_record(
            title=title or None,

            tags=tags or None,
        )

        print(
            "\nResearch data will be stored "
            "in an unencrypted local SQLite database."
        )

        if not confirm(
            "Save this research result? [y/N]: "
        ):

            print("\nSave cancelled.")

            return

        if repository is None:

            repository = get_repository()

        identifier = repository.save(
            record,
            confirmed=True,
        )

        print("\nResearch saved successfully.")

        print(f"Record ID: {identifier}")

    except MEMORY_ERRORS as exc:

        display_error(exc)

    except (KeyboardInterrupt, EOFError):

        print("\nSave interrupted.")


# =========================================
# HISTORY DISPLAY
# =========================================

def display_history(response):

    print(
        f"\nMatching records: "
        f"{response.total_matches}"
    )

    if not response.records:

        print("No saved research found.")

        return

    for index, record in enumerate(
        response.records,
        start=response.offset + 1,
    ):

        print("\n" + "-" * 70)

        print(
            f"{index}. "
            f"{safe_text(record.title)}"
        )

        print(f"ID: {record.record_id}")

        print(f"Type: {record.record_type}")

        print(
            f"Query: "
            f"{safe_text(record.query)[:200]}"
        )

        print(
            f"Created: {safe_text(record.created_at)}"
        )

        print(
            f"Tags: "
            f"{safe_text(', '.join(record.tags)) or 'None'}"
        )

        print(
            f"Payload size: "
            f"{record.payload_bytes:,} bytes"
        )

    print(
        f"\nShowing {response.returned_count} "
        f"of {response.total_matches} matches."
    )


# =========================================
# HISTORY SEARCH
# =========================================

def handle_history(repository=None):

    print_heading("RESEARCH HISTORY")

    try:

        keyword = input(
            "\nSearch title or query "
            "(Enter for all): "
        ).strip()

        print("\nRECORD TYPES")

        print("0. All record types")

        for index, name in enumerate(
            SUPPORTED_RECORD_TYPES,
            start=1,
        ):

            print(
                f"{index}. "
                f"{name.replace('_', ' ').title()}"
            )

        choice = input(
            "\nSelect record type [0]: "
        ).strip() or "0"

        options = {
            str(index): name
            for index, name in enumerate(
                SUPPORTED_RECORD_TYPES,
                start=1,
            )
        }

        if choice != "0" and choice not in options:

            print("\nInvalid record type.")

            return

        tag = input(
            "Filter by tag (optional): "
        ).strip()

        request = HistorySearchRequest(
            search_text=keyword or None,

            record_type=options.get(choice),

            tag=tag or None,

            limit=20,
        )

        if repository is None:

            repository = get_repository()

        history = ResearchHistory(repository)

        while True:

            response = history.search(request)

            display_history(response)

            if not response.has_more:
                break

            if not confirm(
                "\nShow next page? [y/N]: "
            ):
                break

            request = HistorySearchRequest.model_validate(
                {
                    **request.model_dump(),

                    "offset": (
                        request.offset
                        + request.limit
                    ),
                }
            )

    except MEMORY_ERRORS as exc:

        display_error(exc)

    except (KeyboardInterrupt, EOFError):

        print("\nHistory search interrupted.")


# =========================================
# RESTORE RESEARCH
# =========================================

def handle_restore(repository=None):

    print_heading("RESTORE RESEARCH")

    try:

        identifier = input(
            "\nEnter record ID "
            "(Enter to cancel): "
        ).strip()

        if not identifier:
            return

        if repository is None:

            repository = get_repository()

        record = repository.get(identifier)

        if record is None:

            print("\nResearch record not found.")

            return

        result = ResearchRecordCodec.decode(
            record
        )

        print(
            f"\nTitle: "
            f"{safe_text(record.title)}"
        )

        print(
            f"Type: {record.record_type}"
        )

        print(
            f"Original query: "
            f"{safe_text(record.query)}"
        )

        print(
            f"Created: "
            f"{safe_text(record.created_at)}"
        )

        print("\nRESTORED RESEARCH")

        payload = json.dumps(
            result.model_dump(mode="json"),

            ensure_ascii=False,

            indent=4,
        )

        preview_limit = 12000

        print(
            safe_text(
                payload[:preview_limit]
            )
        )

        if len(payload) > preview_limit:

            print(
                "\n[Preview truncated. "
                "Use /export for the complete record.]"
            )

        print("\nResearch restored successfully.")

        print("LLM inference: Not required")

        print("External API requests: 0")

        print("Independent factual verification: No")

    except MEMORY_ERRORS as exc:

        display_error(exc)

    except (KeyboardInterrupt, EOFError):

        print("\nRestoration interrupted.")


# =========================================
# EXPORT RESEARCH
# =========================================

def handle_export(
    repository=None,
    exporter=None,
):

    print_heading("EXPORT RESEARCH")

    try:

        identifier = input(
            "\nEnter record ID "
            "(Enter to cancel): "
        ).strip()

        if not identifier:
            return

        print("\n1. JSON")

        print("2. Markdown")

        choice = input(
            "\nSelect export format [1]: "
        ).strip() or "1"

        formats = {
            "1": "json",
            "2": "markdown",
        }

        if choice not in formats:

            print("\nInvalid export format.")

            return

        print(
            "\nThe export may contain "
            "unencrypted research data."
        )

        if not confirm(
            "Export this research record? [y/N]: "
        ):

            print("\nExport cancelled.")

            return

        if exporter is None:

            if repository is None:

                repository = get_repository()

            exporter = ResearchExporter(
                repository
            )

        destination = exporter.export(
            identifier,

            file_format=formats[choice],

            confirmed=True,
        )

        print("\nResearch exported successfully.")

        print(
            f"File: {safe_text(destination)}"
        )

    except MEMORY_ERRORS as exc:

        display_error(exc)

    except (KeyboardInterrupt, EOFError):

        print("\nExport interrupted.")


# =========================================
# DELETE RESEARCH
# =========================================

def handle_forget(repository=None):

    print_heading("DELETE SAVED RESEARCH")

    try:

        identifier = input(
            "\nEnter record ID "
            "(Enter to cancel): "
        ).strip()

        if not identifier:
            return

        if repository is None:

            repository = get_repository()

        record = repository.get(identifier)

        if record is None:

            print("\nResearch record not found.")

            return

        print(
            f"\nTitle: "
            f"{safe_text(record.title)}"
        )

        print(f"Record ID: {identifier}")

        print(
            "\nThis removes the database record."
        )

        print(
            "Exported files, original documents "
            "and checkpoints are not deleted."
        )

        if not confirm(
            "Delete this research record? [y/N]: "
        ):

            print("\nDeletion cancelled.")

            return

        deleted = repository.delete(
            identifier,
            confirmed=True,
        )

        if deleted:

            print(
                "\nResearch record deleted successfully."
            )

        else:

            print("\nResearch record not found.")

    except MEMORY_ERRORS as exc:

        display_error(exc)

    except (KeyboardInterrupt, EOFError):

        print("\nDeletion interrupted.")


# =========================================
# MEMORY STATISTICS
# =========================================

def handle_memory(repository=None):

    print_heading("RESEARCH MEMORY STATISTICS")

    try:

        if repository is None:

            repository = get_repository()

        statistics = repository.statistics()

        print(
            f"\nTotal saved records: "
            f"{statistics.total_records}"
        )

        print(
            f"Database schema version: "
            f"{statistics.schema_version}"
        )

        print(
            f"Database size: "
            f"{statistics.database_size_bytes:,} bytes"
        )

        print(
            f"Database path: "
            f"{safe_text(repository.database.database_path)}"
        )

        print("\nRECORDS BY TYPE")

        for name, count in (
            statistics.records_by_type.items()
        ):

            print(
                f"- {name.replace('_', ' ').title()}: "
                f"{count}"
            )

        print(
            f"\nOldest record: "
            f"{safe_text(statistics.oldest_record_at)}"
        )

        print(
            f"Newest record: "
            f"{safe_text(statistics.newest_record_at)}"
        )

        integrity = (
            repository.database.integrity_check()
        )

        print(
            f"Database integrity: "
            f"{'OK' if integrity else 'FAILED'}"
        )

        print("Automatic research saving: Disabled")

        print("External memory synchronisation: Disabled")

        print("Database encryption: Disabled")

    except MEMORY_ERRORS as exc:

        display_error(exc)

    except (KeyboardInterrupt, EOFError):

        print("\nMemory inspection interrupted.")
