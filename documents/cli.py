
from pathlib import Path

from documents.registry import (
    DocumentRegistry,
    DuplicateDocumentError,
    DOCUMENT_DIRECTORY,
)

from documents.validator import DocumentError

from documents.chunker import DocumentChunker


# =========================================
# DOCUMENT SUMMARY
# =========================================

def display_document_summary(record):

    document = record.document

    metadata = document.metadata

    statistics = DocumentChunker.calculate_statistics(
        record.chunks
    )

    print("\n" + "=" * 70)
    print("ATLAS AI - DOCUMENT SUMMARY")
    print("=" * 70)

    print(f"\nFilename: {metadata.filename}")

    print(f"Document ID: {metadata.document_id}")

    print(f"Format: {metadata.file_format.upper()}")

    print(f"File size: {metadata.file_size_bytes:,} bytes")

    print(f"Title: {metadata.title or 'Not available'}")

    print(f"Author: {metadata.author or 'Not available'}")

    print(f"Pages: {metadata.page_count}")

    print(f"Words: {document.total_words:,}")

    print(f"Characters: {document.total_characters:,}")

    print(f"Chunks: {len(record.chunks)}")

    print(
        "Average chunk size: "
        f"{statistics['average_chunk_size']} characters"
    )

    print(
        "Extraction method: "
        f"{metadata.extraction_method}"
    )

    print(
        "Extraction duration: "
        f"{document.extraction_duration_seconds:.4f} seconds"
    )

    print(f"Imported at: {metadata.imported_at}")

    if document.warnings:

        print("\nExtraction warnings:")

        for warning in document.warnings:

            print(f"- {warning}")

    print("\n" + "=" * 70)


# =========================================
# DOCUMENT IMPORT
# =========================================

def handle_document_import(registry=None):

    print("\n" + "=" * 70)
    print("ATLAS AI - DOCUMENT IMPORT")
    print("=" * 70)

    print("\nSupported formats: PDF, TXT, Markdown")

    print(
        "Extracted text and chunks will be stored "
        "locally as unencrypted JSON."
    )

    print(f"Default storage location: {DOCUMENT_DIRECTORY}")

    try:

        path_input = input(
            "\nEnter document path (Enter to cancel): "
        ).strip()

        if not path_input:

            print("Document import cancelled.")

            return

        path_input = path_input.strip('"')

        path = Path(path_input).expanduser()

        confirmation = input(
            "\nImport and store this document? [y/N]: "
        ).strip().lower()

        if confirmation not in {"y", "yes"}:

            print("Document import cancelled.")

            return

        if registry is None:

            registry = DocumentRegistry()

        print("\nExtracting document content...")

        record = registry.import_document(path)

        display_document_summary(record)

        print("\nDocument imported successfully.")

        print(
            "Document chunks are ready for "
            "future semantic indexing."
        )

    except DuplicateDocumentError as exception:

        print(f"\nDuplicate document: {exception}")

    except (DocumentError, OSError) as exception:

        print(f"\nDocument import failed: {exception}")

    except (KeyboardInterrupt, EOFError):

        print("\nDocument import interrupted.")


# =========================================
# DOCUMENT LISTING
# =========================================

def display_documents(registry=None):

    print("\n" + "=" * 70)
    print("ATLAS AI - DOCUMENT LIBRARY")
    print("=" * 70)

    try:

        if registry is None:

            registry = DocumentRegistry()

        documents = registry.list_documents()

        if not documents:

            print("\nNo imported documents found.")

            return

        for index, document in enumerate(
            documents,
            start=1,
        ):

            print("\n" + "-" * 70)

            print(
                f"{index}. {document['filename']}"
            )

            print(
                f"ID: {document['document_id']}"
            )

            print(
                f"Format: "
                f"{document['file_format'].upper()}"
            )

            print(
                f"Pages: {document['page_count']}"
            )

            print(
                f"Words: {document['total_words']:,}"
            )

            print(
                f"Chunks: {document['total_chunks']}"
            )

            print(
                f"Imported: {document['imported_at']}"
            )

        print("\n" + "=" * 70)

        print(f"Total documents: {len(documents)}")

        print(
            "Use /document to inspect an imported document."
        )

    except (DocumentError, OSError) as exception:

        print(f"\nDocument library error: {exception}")

    except (KeyboardInterrupt, EOFError):

        print("\nDocument listing interrupted.")


# =========================================
# DOCUMENT SELECTION
# =========================================

def select_document(registry):

    documents = registry.list_documents()

    if not documents:

        print("\nNo imported documents found.")

        return None

    for index, document in enumerate(
        documents,
        start=1,
    ):

        print(
            f"\n{index}. {document['filename']}"
        )

        print(
            f"   ID: {document['document_id']}"
        )

    selection = input(
        "\nEnter document number or ID "
        "(Enter to cancel): "
    ).strip()

    if not selection:

        print("\nSelection cancelled.")

        return None

    document_ids = {
        document["document_id"]
        for document in documents
    }

    if selection in document_ids:

        return selection

    if selection.isdecimal():

        index = int(selection) - 1

        if 0 <= index < len(documents):

            return documents[index]["document_id"]

    print("\nInvalid document selection.")

    return None


# =========================================
# DOCUMENT INSPECTION
# =========================================

def handle_document_inspection(registry=None):

    print("\n" + "=" * 70)
    print("ATLAS AI - DOCUMENT INSPECTION")
    print("=" * 70)

    try:

        if registry is None:

            registry = DocumentRegistry()

        document_id = select_document(registry)

        if document_id is None:

            return

        record = registry.load(document_id)

        display_document_summary(record)

        print("\nAvailable inspection options:")

        print("1. Preview extracted text")

        print("2. Preview document chunks")

        print("3. Return to main menu")

        choice = input(
            "\nSelect option [3]: "
        ).strip()

        if choice == "1":

            print("\n" + "=" * 70)
            print("EXTRACTED TEXT PREVIEW")
            print("=" * 70)

            for page in record.document.pages[:3]:

                print(
                    f"\nPAGE {page.page_number}"
                )

                print("-" * 70)

                if not page.text:

                    print("[No extractable text]")

                    continue

                print(page.text[:1500])

                if len(page.text) > 1500:

                    print("\n[Preview truncated]")

            if len(record.document.pages) > 3:

                print(
                    "\nShowing the first three pages only."
                )

        elif choice == "2":

            print("\n" + "=" * 70)
            print("DOCUMENT CHUNK PREVIEW")
            print("=" * 70)

            for chunk in record.chunks[:5]:

                print(
                    f"\nCHUNK {chunk.chunk_index + 1}"
                )

                print("-" * 70)

                print(f"Chunk ID: {chunk.chunk_id}")

                print(f"Page: {chunk.page_number}")

                print(
                    f"Character offsets: "
                    f"{chunk.start_character}:"
                    f"{chunk.end_character}"
                )

                print(
                    f"Characters: {chunk.character_count}"
                )

                print(f"Words: {chunk.word_count}")

                print(f"\n{chunk.text[:1000]}")

                if len(chunk.text) > 1000:

                    print("[Preview truncated]")

            if len(record.chunks) > 5:

                print(
                    "\nShowing the first five chunks only."
                )

        elif choice not in {"", "3"}:

            print("\nInvalid inspection option.")

    except (DocumentError, OSError) as exception:

        print(f"\nDocument inspection failed: {exception}")

    except (KeyboardInterrupt, EOFError):

        print("\nDocument inspection interrupted.")


# =========================================
# DOCUMENT DELETION
# =========================================

def handle_document_deletion(registry=None):

    print("\n" + "=" * 70)
    print("ATLAS AI - DOCUMENT DELETION")
    print("=" * 70)

    try:

        if registry is None:

            registry = DocumentRegistry()

        document_id = select_document(registry)

        if document_id is None:

            return

        record = registry.load(document_id)

        print(
            f"\nSelected document: "
            f"{record.document.metadata.filename}"
        )

        print(
            "This removes the stored document record "
            "and its extracted chunks."
        )

        print(
            "The original source file will not be deleted."
        )

        confirmation = input(
            "\nDelete registered document? [y/N]: "
        ).strip().lower()

        if confirmation not in {"y", "yes"}:

            print("\nDocument deletion cancelled.")

            return

        deleted = registry.delete(document_id)

        if deleted:

            print("\nDocument deleted successfully.")

        else:

            print("\nDocument was not found.")

    except (DocumentError, OSError) as exception:

        print(f"\nDocument deletion failed: {exception}")

    except (KeyboardInterrupt, EOFError):

        print("\nDocument deletion interrupted.")
