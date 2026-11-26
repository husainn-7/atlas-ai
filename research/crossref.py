
import time

from urllib.parse import quote

from pydantic import ValidationError

from research.client import (
    ResearchHTTPClient,
    ResearchClientError,
    ResearchResponseError,
)

from research.schemas import (
    ResearchSearchRequest,
    ResearchAuthor,
    ResearchSource,
    ProviderSearchResult,
)

from research.normalisation import (
    clean_text,
    strip_markup,
    first_text,
    normalise_doi,
    normalise_count,
    create_source_id,
    parse_date_parts,
    utc_timestamp,
)


SOURCE_TYPES = {
    "journal-article": "journal_article",
    "proceedings-article": "conference_paper",
    "posted-content": "preprint",
    "book": "book",
    "monograph": "book",
    "book-chapter": "book_chapter",
}


class CrossrefProvider:

    name = "crossref"

    def __init__(self, client=None):

        self.client = (
            client
            if client is not None
            else ResearchHTTPClient()
        )

    @staticmethod
    def build_parameters(request):

        return {
            "query.bibliographic": request.query,
            "rows": request.max_results,
            "sort": "relevance",
            "order": "desc",
        }

    @staticmethod
    def parse_authors(item):

        raw_authors = item.get("author")

        if not isinstance(raw_authors, list):

            return []

        authors = []

        for author in raw_authors[:100]:

            if not isinstance(author, dict):

                continue

            given = clean_text(
                author.get("given"),
                300,
            )

            family = clean_text(
                author.get("family"),
                300,
            )

            name = clean_text(
                " ".join(
                    part
                    for part in (given, family)
                    if part
                ),
                300,
            )

            if not name:

                name = clean_text(
                    author.get("name"),
                    300,
                )

            if not name:

                continue

            affiliations = author.get(
                "affiliation"
            )

            affiliation = None

            if isinstance(affiliations, list):

                for entry in affiliations:

                    if isinstance(entry, dict):

                        affiliation = clean_text(
                            entry.get("name"),
                            1000,
                        )

                        if affiliation:

                            break

            orcid = clean_text(
                author.get("ORCID"),
                100,
            )

            authors.append(
                ResearchAuthor(
                    name=name,
                    affiliation=affiliation,
                    orcid=orcid,
                )
            )

        return authors

    @staticmethod
    def parse_publication_date(item):

        for field in (
            "published",
            "published-print",
            "published-online",
            "issued",
        ):

            year, publication_date = (
                parse_date_parts(
                    item.get(field)
                )
            )

            if year is not None:

                return year, publication_date

        return None, None

    def parse_item(self, item):

        if not isinstance(item, dict):

            raise ResearchResponseError(
                "Invalid Crossref source record."
            )

        doi = normalise_doi(
            item.get("DOI")
        )

        if not doi:

            raise ResearchResponseError(
                "Crossref record has no valid DOI."
            )

        title = first_text(
            item.get("title"),
            2000,
        )

        if not title:

            raise ResearchResponseError(
                "Crossref record has no title."
            )

        title = strip_markup(title, 2000)

        if not title:

            raise ResearchResponseError(
                "Crossref title contains no usable text."
            )

        year, publication_date = (
            self.parse_publication_date(item)
        )

        source_type = SOURCE_TYPES.get(
            item.get("type")
            if isinstance(item.get("type"), str)
            else "",
            "other",
        )

        categories = []

        subjects = item.get("subject")

        if isinstance(subjects, list):

            for subject in subjects[:50]:

                cleaned = clean_text(
                    subject,
                    300,
                )

                if cleaned and cleaned not in categories:

                    categories.append(cleaned)

        return ResearchSource(
            source_id=create_source_id(
                self.name,
                doi,
            ),

            provider=self.name,

            provider_id=doi,

            title=title,

            authors=self.parse_authors(item),

            abstract=strip_markup(
                item.get("abstract")
            ),

            publication_year=year,

            publication_date=publication_date,

            source_type=source_type,

            doi=doi,

            arxiv_id=None,

            url=(
                "https://doi.org/"
                + quote(doi, safe="/")
            ),

            pdf_url=None,

            venue=first_text(
                item.get("container-title"),
                1000,
            ),

            citation_count=normalise_count(
                item.get("is-referenced-by-count")
            ),

            categories=categories,

            retrieved_at=utc_timestamp(),

            peer_reviewed=None,

            independently_verified=False,
        )

    def parse_response(self, payload, maximum_results):

        if not isinstance(payload, dict):

            raise ResearchResponseError(
                "Invalid Crossref response."
            )

        if payload.get("status") != "ok":

            raise ResearchResponseError(
                "Crossref returned an unsuccessful response."
            )

        message = payload.get("message")

        if not isinstance(message, dict):

            raise ResearchResponseError(
                "Crossref response has no message object."
            )

        items = message.get("items")

        if not isinstance(items, list):

            raise ResearchResponseError(
                "Crossref response has no source list."
            )

        sources = []

        warnings = []

        seen_ids = set()

        for index, item in enumerate(items):

            if len(sources) >= maximum_results:

                break

            try:

                source = self.parse_item(item)

            except (
                ResearchResponseError,
                ValidationError,
                ValueError,
            ) as exc:

                if len(warnings) < 50:

                    warnings.append(
                        f"Skipped Crossref entry {index + 1}: "
                        f"{str(exc)[:300]}"
                    )

                continue

            if source.source_id in seen_ids:

                continue

            seen_ids.add(source.source_id)

            sources.append(source)

        if items and not sources:

            raise ResearchResponseError(
                "No valid Crossref records could be parsed."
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

            payload = self.client.get_json(
                self.name,
                self.build_parameters(request),
            )

            sources, warnings = self.parse_response(
                payload,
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
