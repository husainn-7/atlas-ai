
import hashlib

from evidence.schemas import (
    EvidenceSource,
    EvidenceItem,
)

from retrieval.schemas import (
    RetrievalResult,
    RetrievalResponse,
)

from research.schemas import (
    ResearchSource,
    ResearchSearchResponse,
)

from research.normalisation import utc_timestamp


class EvidenceAdapterError(Exception):
    pass


def create_evidence_id(*parts):

    identity = "\x1f".join(
        str(part)
        for part in parts
    )

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()


# =========================================
# LOCAL DOCUMENT EVIDENCE
# =========================================

class LocalEvidenceAdapter:

    @staticmethod
    def adapt(result):

        if not isinstance(result, RetrievalResult):

            raise EvidenceAdapterError(
                "Expected a retrieval result."
            )

        reference = result.source

        source = EvidenceSource(
            source_id=reference.document_id,

            origin="local_document",

            title=reference.filename,

            document_id=reference.document_id,

            filename=reference.filename,

            independently_verified=False,
        )

        return EvidenceItem(
            evidence_id=reference.chunk_id,

            source=source,

            content_type="document_passage",

            text=result.text,

            page_number=reference.page_number,

            chunk_id=reference.chunk_id,

            start_character=(
                reference.start_character
            ),

            end_character=(
                reference.end_character
            ),

            relevance_score=(
                result.similarity_score
            ),

            retrieved_at=utc_timestamp(),
        )

    def adapt_response(self, response):

        if not isinstance(
            response,
            RetrievalResponse,
        ):

            raise EvidenceAdapterError(
                "Expected a retrieval response."
            )

        return [
            self.adapt(result)
            for result in response.results
        ]


# =========================================
# ACADEMIC EVIDENCE
# =========================================

class AcademicEvidenceAdapter:

    @staticmethod
    def build_metadata_text(source):

        lines = [
            f"Title: {source.title}",
        ]

        if source.authors:

            authors = ", ".join(
                author.name
                for author in source.authors[:10]
            )

            lines.append(
                f"Authors: {authors}"
            )

        if source.publication_year:

            lines.append(
                f"Year: {source.publication_year}"
            )

        if source.venue:

            lines.append(
                f"Venue: {source.venue}"
            )

        if source.doi:

            lines.append(
                f"DOI: {source.doi}"
            )

        if source.arxiv_id:

            lines.append(
                f"arXiv: {source.arxiv_id}"
            )

        return "\n".join(lines)

    def adapt(self, record):

        if not isinstance(record, ResearchSource):

            raise EvidenceAdapterError(
                "Expected an academic research source."
            )

        source = EvidenceSource(
            source_id=record.source_id,

            origin=record.provider,

            title=record.title,

            authors=[
                author.name
                for author in record.authors
            ],

            publication_year=(
                record.publication_year
            ),

            url=record.url,

            doi=record.doi,

            arxiv_id=record.arxiv_id,

            independently_verified=False,
        )

        if record.abstract:

            content_type = "abstract"

            text = record.abstract

        else:

            content_type = (
                "bibliographic_metadata"
            )

            text = self.build_metadata_text(
                record
            )

        return EvidenceItem(
            evidence_id=create_evidence_id(
                record.source_id,
                content_type,
                text,
            ),

            source=source,

            content_type=content_type,

            text=text,

            relevance_score=None,

            retrieved_at=record.retrieved_at,
        )

    def adapt_response(self, response):

        if not isinstance(
            response,
            ResearchSearchResponse,
        ):

            raise EvidenceAdapterError(
                "Expected an academic search response."
            )

        return [
            self.adapt(source)
            for source in response.sources
        ]
