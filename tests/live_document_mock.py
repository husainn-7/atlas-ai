
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from documents.extractor import DocumentExtractor

from documents.validator import (
    DocumentValidationError,
)


def main():

    print("=" * 60)
    print("ATLAS AI - DOCUMENT INTELLIGENCE VALIDATION")
    print("=" * 60)

    extractor = DocumentExtractor()

    sample_text = (
        "Artificial intelligence can assist "
        "cybersecurity threat detection through "
        "pattern recognition and anomaly detection."
    )

    with TemporaryDirectory() as directory:

        root = Path(directory)

        # TXT DOCUMENT

        txt_path = root / "research.txt"

        txt_path.write_text(
            sample_text,
            encoding="utf-8",
        )

        txt_result = extractor.extract(txt_path)

        assert txt_result.metadata.file_format == "txt"

        assert txt_result.pages[0].text == sample_text

        assert txt_result.total_words > 0

        print("\nTXT extraction: PASSED")

        # MARKDOWN DOCUMENT

        md_path = root / "research.md"

        md_path.write_text(
            "# Research Findings\n\n" + sample_text,
            encoding="utf-8",
        )

        md_result = extractor.extract(md_path)

        assert md_result.metadata.file_format == "md"

        assert "# Research Findings" in (
            md_result.pages[0].text
        )

        print("Markdown extraction: PASSED")

        # PDF DOCUMENT

        pdf_path = root / "research.pdf"

        with pymupdf.open() as pdf:

            pdf.set_metadata({
                "title": "AI Cybersecurity Research",
                "author": "ATLAS AI Test",
            })

            page = pdf.new_page()

            page.insert_text(
                (72, 72),
                "Artificial Intelligence Research",
            )

            page = pdf.new_page()

            page.insert_text(
                (72, 72),
                "Cybersecurity Threat Detection",
            )

            pdf.save(pdf_path)

        pdf_result = extractor.extract(pdf_path)

        assert pdf_result.metadata.file_format == "pdf"

        assert pdf_result.metadata.page_count == 2

        assert pdf_result.metadata.title == (
            "AI Cybersecurity Research"
        )

        assert pdf_result.pages[0].page_number == 1

        assert pdf_result.pages[1].page_number == 2

        assert pdf_result.total_words > 0

        print("PDF extraction: PASSED")

        print("PDF metadata extraction: PASSED")

        print("Page-level traceability: PASSED")

        # DOCUMENT FINGERPRINT

        second_result = extractor.extract(txt_path)

        assert (
            txt_result.metadata.document_id
            == second_result.metadata.document_id
        )

        print("SHA-256 fingerprinting: PASSED")

        # INVALID DOCUMENT

        invalid_path = root / "invalid.pdf"

        invalid_path.write_text(
            "This is not a PDF.",
            encoding="utf-8",
        )

        try:

            extractor.extract(invalid_path)

        except DocumentValidationError:

            print("Invalid PDF rejection: PASSED")

        else:

            raise AssertionError(
                "Invalid PDF was accepted."
            )

        print("\nPDF DOCUMENT SUMMARY")

        print(
            pdf_result.metadata.model_dump_json(
                indent=4,
            )
        )

        print(
            "\nTotal extracted words:",
            pdf_result.total_words,
        )

        print(
            "Extraction duration:",
            pdf_result.extraction_duration_seconds,
            "seconds",
        )

    print("\n" + "=" * 60)
    print("DOCUMENT INTELLIGENCE VALIDATION PASSED")
    print("=" * 60)


if __name__ == "__main__":

    main()
