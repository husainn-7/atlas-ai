
from typing import Literal

from pydantic import Field

from evidence.schemas import (
    EvidenceSchema,
    EvidenceItem,
    EvidenceAssessmentReport,
)


class CitationError(Exception):
    pass


class EvidenceCitation(EvidenceSchema):

    number: int = Field(ge=1)

    evidence_id: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )

    origin: Literal[
        "local_document",
        "arxiv",
        "crossref",
    ]

    content_type: str

    reference_text: str = Field(min_length=1)

    url: str | None = None


class CitationBuilder:

    @staticmethod
    def format_local(item):

        return (
            f"{item.source.filename}, "
            f"page {item.page_number}, "
            f"characters {item.start_character}:"
            f"{item.end_character}."
        )

    @staticmethod
    def format_academic(item):

        source = item.source

        if source.authors:

            authors = ", ".join(
                source.authors[:3]
            )

            if len(source.authors) > 3:
                authors += " et al."

        else:

            authors = "Unknown author"

        year = (
            str(source.publication_year)
            if source.publication_year is not None
            else "n.d."
        )

        reference = (
            f"{authors} ({year}). "
            f"{source.title}."
        )

        if source.doi:

            reference += f" DOI: {source.doi}."

        if source.arxiv_id:

            reference += (
                f" arXiv: {source.arxiv_id}."
            )

        reference += (
            f" [{source.origin}; "
            f"{item.content_type}]."
        )

        return reference

    def build_citation(self, item, number):

        if not isinstance(item, EvidenceItem):

            raise CitationError(
                "Expected a validated evidence item."
            )

        if item.content_type == (
            "bibliographic_metadata"
        ):

            raise CitationError(
                "Metadata-only records cannot "
                "be cited as claim evidence."
            )

        if item.source.origin == "local_document":

            reference = self.format_local(item)

        else:

            reference = self.format_academic(item)

        return EvidenceCitation(
            number=number,

            evidence_id=item.evidence_id,

            origin=item.source.origin,

            content_type=item.content_type,

            reference_text=reference,

            url=item.source.url,
        )

    def build(self, report):

        if not isinstance(
            report,
            EvidenceAssessmentReport,
        ):

            raise CitationError(
                "Expected an evidence assessment report."
            )

        available = {
            item.evidence_id: item
            for item in report.evidence.items
        }

        citations = []

        seen = set()

        for assessment in report.assessments:

            references = (
                assessment.supporting_evidence_ids
                + assessment.contradicting_evidence_ids
            )

            for identifier in references:

                if identifier in seen:
                    continue

                if identifier not in available:

                    raise CitationError(
                        "Unknown evidence reference."
                    )

                citation = self.build_citation(
                    available[identifier],
                    len(citations) + 1,
                )

                citations.append(citation)

                seen.add(identifier)

        return citations

    @staticmethod
    def reference_map(citations):

        return {
            citation.evidence_id: citation.number
            for citation in citations
        }

    @staticmethod
    def format_markers(identifiers, references):

        markers = []

        for identifier in identifiers:

            if identifier not in references:

                raise CitationError(
                    "Citation number not available."
                )

            markers.append(
                f"[{references[identifier]}]"
            )

        return " ".join(markers)
