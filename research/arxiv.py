
import time
from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException

from pydantic import ValidationError

from research.client import (
    ResearchHTTPClient,
    ResearchClientError,
    ResearchResponseError,
    ResearchSecurityError,
)

from research.schemas import (
    ResearchSearchRequest,
    ResearchAuthor,
    ResearchSource,
    ProviderSearchResult,
)

from research.normalisation import (
    clean_text,
    normalise_doi,
    normalise_arxiv_id,
    base_arxiv_id,
    create_source_id,
    parse_iso_date,
    utc_timestamp,
)


ATOM_NAMESPACE = "http://www.w3.org/2005/Atom"

ARXIV_NAMESPACE = "http://arxiv.org/schemas/atom"

NAMESPACES = {
    "atom": ATOM_NAMESPACE,
    "arxiv": ARXIV_NAMESPACE,
}


class ArxivProvider:

    name = "arxiv"

    def __init__(self, client=None):

        self.client = (
            client
            if client is not None
            else ResearchHTTPClient()
        )

    @staticmethod
    def get_text(entry, path, maximum_length=20000):

        element = entry.find(
            path,
            NAMESPACES,
        )

        if element is None:

            return None

        return clean_text(
            "".join(element.itertext()),
            maximum_length,
        )

    @staticmethod
    def build_parameters(request):

        query = request.query.replace(
            '"', " "
        ).replace("\\", " ")

        query = " ".join(query.split())

        if not query:

            raise ResearchResponseError(
                "No usable arXiv query text."
            )

        return {
            "search_query": f'all:"{query}"',
            "start": 0,
            "max_results": request.max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }

    def parse_authors(self, entry):

        authors = []

        for element in entry.findall(
            "atom:author",
            NAMESPACES,
        )[:100]:

            name = self.get_text(
                element,
                "atom:name",
                300,
            )

            if not name:

                continue

            affiliation = self.get_text(
                element,
                "arxiv:affiliation",
                1000,
            )

            authors.append(
                ResearchAuthor(
                    name=name,
                    affiliation=affiliation,
                )
            )

        return authors

    def parse_entry(self, entry):

        raw_identifier = self.get_text(
            entry,
            "atom:id",
            1000,
        )

        identifier = normalise_arxiv_id(
            raw_identifier
        )

        if not identifier:

            raise ResearchResponseError(
                "Invalid arXiv identifier."
            )

        base_identifier = base_arxiv_id(
            identifier
        )

        title = self.get_text(
            entry,
            "atom:title",
            2000,
        )

        if not title:

            raise ResearchResponseError(
                "arXiv entry has no title."
            )

        abstract = self.get_text(
            entry,
            "atom:summary",
        )

        published = self.get_text(
            entry,
            "atom:published",
            100,
        )

        year, publication_date = parse_iso_date(
            published
        )

        doi = normalise_doi(
            self.get_text(
                entry,
                "arxiv:doi",
                1000,
            )
        )

        venue = self.get_text(
            entry,
            "arxiv:journal_ref",
            1000,
        )

        categories = []

        for element in entry.findall(
            "atom:category",
            NAMESPACES,
        )[:50]:

            category = clean_text(
                element.get("term"),
                100,
            )

            if (
                category
                and category not in categories
            ):

                categories.append(category)

        return ResearchSource(
            source_id=create_source_id(
                self.name,
                base_identifier,
            ),

            provider=self.name,

            provider_id=identifier,

            title=title,

            authors=self.parse_authors(entry),

            abstract=abstract,

            publication_year=year,

            publication_date=publication_date,

            source_type="preprint",

            doi=doi,

            arxiv_id=identifier,

            url=f"https://arxiv.org/abs/{identifier}",

            pdf_url=f"https://arxiv.org/pdf/{identifier}",

            venue=venue,

            citation_count=None,

            categories=categories,

            retrieved_at=utc_timestamp(),

            peer_reviewed=None,

            independently_verified=False,
        )

    def parse_response(self, xml_text, maximum_results):

        upper = xml_text.upper()

        if (
            "<!DOCTYPE" in upper
            or "<!ENTITY" in upper
        ):

            raise ResearchSecurityError(
                "Unsafe XML declarations."
            )

        try:

            root = ET.fromstring(xml_text, forbid_dtd=True, forbid_entities=True, forbid_external=True)

        except DefusedXmlException as exc:
            raise ResearchSecurityError(
                "Unsafe XML response rejected."
            ) from exc

        except ET.ParseError as exc:

            raise ResearchResponseError(
                "Invalid arXiv Atom response."
            ) from exc

        if root.tag != f"{{{ATOM_NAMESPACE}}}feed":

            raise ResearchResponseError(
                "Expected an arXiv Atom feed."
            )

        sources = []

        warnings = []

        seen_ids = set()

        entries = root.findall(
            "atom:entry",
            NAMESPACES,
        )

        for index, entry in enumerate(entries):

            if len(sources) >= maximum_results:

                break

            raw_id = self.get_text(
                entry,
                "atom:id",
                1000,
            )

            if raw_id and "/api/errors" in raw_id:

                raise ResearchResponseError(
                    "arXiv returned an API error entry."
                )

            try:

                source = self.parse_entry(entry)

            except (
                ResearchResponseError,
                ValidationError,
                ValueError,
            ) as exc:

                if len(warnings) < 50:

                    warnings.append(
                        f"Skipped arXiv entry {index + 1}: "
                        f"{str(exc)[:300]}"
                    )

                continue

            if source.source_id in seen_ids:

                continue

            seen_ids.add(source.source_id)

            sources.append(source)

        if entries and not sources:

            raise ResearchResponseError(
                "No valid arXiv entries could be parsed."
            )

        return sources, warnings

    def search(self, request):

        if not isinstance(
            request,
            ResearchSearchRequest,
        ):

            raise TypeError(
                "Expected ResearchSearchRequest."
            )

        started = time.perf_counter()

        try:

            xml_text = self.client.get_xml(
                self.name,
                self.build_parameters(request),
            )

            sources, warnings = self.parse_response(
                xml_text,
                request.max_results,
            )

            return ProviderSearchResult(
                provider=self.name,

                query=request.query,

                status="success",

                sources=sources,

                retrieved_count=len(sources),

                duration_seconds=round(
                    time.perf_counter() - started,
                    4,
                ),

                warnings=warnings,
            )

        except ResearchClientError as exc:

            return ProviderSearchResult(
                provider=self.name,

                query=request.query,

                status="failed",

                sources=[],

                retrieved_count=0,

                duration_seconds=round(
                    time.perf_counter() - started,
                    4,
                ),

                error=str(exc)[:2000],
            )
