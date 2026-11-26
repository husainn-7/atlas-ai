
from unittest.mock import Mock

import pytest

from research.arxiv import ArxivProvider

from research.crossref import CrossrefProvider

from research.client import (
    ResearchConnectionError,
    ResearchResponseError,
    ResearchSecurityError,
)

from research.schemas import ResearchSearchRequest

from research.normalisation import (
    normalise_doi,
    normalise_arxiv_id,
    base_arxiv_id,
    create_source_id,
    parse_date_parts,
    normalise_count,
    strip_markup,
)


# =========================================
# SAMPLE PROVIDER RESPONSES
# =========================================

ARXIV_ENTRY = """
<entry>
    <id>http://arxiv.org/abs/2401.12345v2</id>
    <title>Artificial Intelligence in Cybersecurity</title>
    <summary>
        Machine learning supports network
        anomaly detection.
    </summary>
    <published>2024-01-15T00:00:00Z</published>
    <updated>2024-02-01T00:00:00Z</updated>
    <author>
        <name>Example Researcher</name>
        <arxiv:affiliation>
            Example University
        </arxiv:affiliation>
    </author>
    <category term="cs.CR"/>
    <category term="cs.AI"/>
    <arxiv:doi>10.1234/example.2024</arxiv:doi>
    <arxiv:journal_ref>Example Journal</arxiv:journal_ref>
</entry>
"""


def arxiv_feed(entries=""):

    return (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:arxiv="http://arxiv.org/schemas/atom">'
        + entries
        + "</feed>"
    )


def crossref_item():

    return {
        "DOI": "10.1234/Example.2024",

        "title": [
            "Artificial Intelligence in Cybersecurity"
        ],

        "abstract": (
            "<jats:p>Machine learning detects "
            "network anomalies.</jats:p>"
        ),

        "author": [
            {
                "given": "Example",
                "family": "Researcher",
                "affiliation": [
                    {"name": "Example University"}
                ],
            }
        ],

        "published": {
            "date-parts": [[2024, 1, 15]]
        },

        "type": "journal-article",

        "container-title": ["Example Journal"],

        "is-referenced-by-count": 42,

        "subject": ["Computer Science"],
    }


def crossref_payload(items):

    return {
        "status": "ok",
        "message": {
            "items": items,
        },
    }


@pytest.fixture
def request_data():

    return ResearchSearchRequest(
        query="Artificial intelligence cybersecurity",
        max_results=5,
    )


@pytest.fixture
def arxiv_client():

    client = Mock()

    client.get_xml.return_value = (
        arxiv_feed(ARXIV_ENTRY)
    )

    return client


@pytest.fixture
def crossref_client():

    client = Mock()

    client.get_json.return_value = (
        crossref_payload([crossref_item()])
    )

    return client


# =========================================
# NORMALISATION TESTS
# =========================================

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("10.1234/TEST", "10.1234/test"),
        ("https://doi.org/10.1234/test", "10.1234/test"),
        ("doi:10.1234/test", "10.1234/test"),
        ("invalid", None),
        (None, None),
        ("10.1234/", None),
    ],
)
def test_doi_normalisation(raw, expected):

    assert normalise_doi(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2401.12345v2", "2401.12345v2"),
        ("arXiv:2401.12345", "2401.12345"),
        (
            "http://arxiv.org/abs/2401.12345v2",
            "2401.12345v2",
        ),
        ("hep-ex/0307015v1", "hep-ex/0307015v1"),
        ("https://example.com/abs/2401.12345", None),
        ("invalid", None),
        (None, None),
    ],
)
def test_arxiv_normalisation(raw, expected):

    assert normalise_arxiv_id(raw) == expected


def test_base_arxiv_identifier():

    assert base_arxiv_id(
        "2401.12345v3"
    ) == "2401.12345"


def test_source_id_deterministic():

    first = create_source_id(
        "arxiv",
        "2401.12345",
    )

    second = create_source_id(
        "arxiv",
        "2401.12345",
    )

    assert first == second

    assert len(first) == 64


def test_source_id_provider_separation():

    assert create_source_id(
        "arxiv",
        "example",
    ) != create_source_id(
        "crossref",
        "example",
    )


@pytest.mark.parametrize(
    "parts, expected",
    [
        ([[2024]], (2024, "2024")),
        ([[2024, 1]], (2024, "2024-01")),
        (
            [[2024, 1, 15]],
            (2024, "2024-01-15"),
        ),
        (
            [[2024, 2, 31]],
            (2024, "2024-02"),
        ),
        ([], (None, None)),
        ([[True]], (None, None)),
    ],
)
def test_publication_dates(parts, expected):

    assert parse_date_parts({
        "date-parts": parts,
    }) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (42, 42),
        (0, 0),
        (-1, None),
        (True, None),
        ("42", None),
    ],
)
def test_citation_count(value, expected):

    assert normalise_count(value) == expected


def test_markup_removal():

    assert strip_markup(
        "<jats:p>AI &amp; cybersecurity</jats:p>"
    ) == "AI & cybersecurity"


# =========================================
# ARXIV PROVIDER TESTS
# =========================================

class TestArxivProvider:

    def test_success(
        self, arxiv_client, request_data
    ):

        result = ArxivProvider(
            arxiv_client
        ).search(request_data)

        assert result.status == "success"

        assert result.retrieved_count == 1

        assert result.sources[0].provider == "arxiv"

    def test_source_metadata(
        self, arxiv_client, request_data
    ):

        source = ArxivProvider(
            arxiv_client
        ).search(request_data).sources[0]

        assert source.arxiv_id == "2401.12345v2"

        assert source.publication_year == 2024

        assert source.publication_date == "2024-01-15"

        assert source.doi == "10.1234/example.2024"

        assert source.categories == [
            "cs.CR", "cs.AI"
        ]

        assert source.source_type == "preprint"

        assert source.citation_count is None

        assert source.peer_reviewed is None

        assert not source.independently_verified

    def test_authors(
        self, arxiv_client, request_data
    ):

        source = ArxivProvider(
            arxiv_client
        ).search(request_data).sources[0]

        assert source.authors[0].name == (
            "Example Researcher"
        )

        assert source.authors[0].affiliation == (
            "Example University"
        )

    def test_source_links(
        self, arxiv_client, request_data
    ):

        source = ArxivProvider(
            arxiv_client
        ).search(request_data).sources[0]

        assert source.url == (
            "https://arxiv.org/abs/2401.12345v2"
        )

        assert source.pdf_url == (
            "https://arxiv.org/pdf/2401.12345v2"
        )

    def test_search_parameters(
        self, arxiv_client, request_data
    ):

        ArxivProvider(
            arxiv_client
        ).search(request_data)

        provider, params = (
            arxiv_client.get_xml.call_args.args
        )

        assert provider == "arxiv"

        assert params["max_results"] == 5

        assert params["sortBy"] == "relevance"

        assert request_data.query in (
            params["search_query"]
        )

    def test_empty_feed(
        self, arxiv_client, request_data
    ):

        arxiv_client.get_xml.return_value = (
            arxiv_feed()
        )

        result = ArxivProvider(
            arxiv_client
        ).search(request_data)

        assert result.status == "success"

        assert result.sources == []

    def test_invalid_xml(
        self, arxiv_client, request_data
    ):

        arxiv_client.get_xml.return_value = (
            "<invalid"
        )

        result = ArxivProvider(
            arxiv_client
        ).search(request_data)

        assert result.status == "failed"

    def test_invalid_feed_root(
        self, arxiv_client, request_data
    ):

        arxiv_client.get_xml.return_value = (
            "<root/>"
        )

        result = ArxivProvider(
            arxiv_client
        ).search(request_data)

        assert result.status == "failed"

    def test_unsafe_xml(self):

        with pytest.raises(
            ResearchSecurityError
        ):

            ArxivProvider().parse_response(
                "<!DOCTYPE feed><feed/>",
                5,
            )

    def test_duplicate_paper_versions(
        self, arxiv_client, request_data
    ):

        duplicate = ARXIV_ENTRY.replace(
            "2401.12345v2",
            "2401.12345v3",
        )

        arxiv_client.get_xml.return_value = (
            arxiv_feed(
                ARXIV_ENTRY + duplicate
            )
        )

        result = ArxivProvider(
            arxiv_client
        ).search(request_data)

        assert result.retrieved_count == 1

    def test_invalid_entry_skipped(
        self, arxiv_client, request_data
    ):

        arxiv_client.get_xml.return_value = (
            arxiv_feed(
                "<entry><title>Invalid</title></entry>"
                + ARXIV_ENTRY
            )
        )

        result = ArxivProvider(
            arxiv_client
        ).search(request_data)

        assert result.status == "success"

        assert result.retrieved_count == 1

        assert len(result.warnings) == 1

    def test_network_failure(
        self, arxiv_client, request_data
    ):

        arxiv_client.get_xml.side_effect = (
            ResearchConnectionError(
                "Connection unavailable"
            )
        )

        result = ArxivProvider(
            arxiv_client
        ).search(request_data)

        assert result.status == "failed"

        assert result.sources == []

        assert "Connection unavailable" in result.error


# =========================================
# CROSSREF PROVIDER TESTS
# =========================================

class TestCrossrefProvider:

    def test_success(
        self, crossref_client, request_data
    ):

        result = CrossrefProvider(
            crossref_client
        ).search(request_data)

        assert result.status == "success"

        assert result.retrieved_count == 1

    def test_metadata(
        self, crossref_client, request_data
    ):

        source = CrossrefProvider(
            crossref_client
        ).search(request_data).sources[0]

        assert source.doi == "10.1234/example.2024"

        assert source.publication_year == 2024

        assert source.publication_date == "2024-01-15"

        assert source.source_type == "journal_article"

        assert source.citation_count == 42

        assert source.venue == "Example Journal"

        assert source.peer_reviewed is None

        assert not source.independently_verified

    def test_abstract_cleaning(
        self, crossref_client, request_data
    ):

        source = CrossrefProvider(
            crossref_client
        ).search(request_data).sources[0]

        assert source.abstract == (
            "Machine learning detects network anomalies."
        )

    def test_authors(
        self, crossref_client, request_data
    ):

        source = CrossrefProvider(
            crossref_client
        ).search(request_data).sources[0]

        assert source.authors[0].name == (
            "Example Researcher"
        )

        assert source.authors[0].affiliation == (
            "Example University"
        )

    def test_doi_url(
        self, crossref_client, request_data
    ):

        source = CrossrefProvider(
            crossref_client
        ).search(request_data).sources[0]

        assert source.url == (
            "https://doi.org/10.1234/example.2024"
        )

        assert source.pdf_url is None

    def test_missing_optional_metadata(
        self, crossref_client, request_data
    ):

        crossref_client.get_json.return_value = (
            crossref_payload([
                {
                    "DOI": "10.1234/minimal",
                    "title": ["Minimal record"],
                }
            ])
        )

        result = CrossrefProvider(
            crossref_client
        ).search(request_data)

        source = result.sources[0]

        assert result.status == "success"

        assert source.abstract is None

        assert source.authors == []

        assert source.publication_year is None

        assert source.citation_count is None

    def test_search_parameters(
        self, crossref_client, request_data
    ):

        CrossrefProvider(
            crossref_client
        ).search(request_data)

        provider, params = (
            crossref_client.get_json.call_args.args
        )

        assert provider == "crossref"

        assert params["rows"] == 5

        assert params["query.bibliographic"] == (
            request_data.query
        )

    def test_empty_results(
        self, crossref_client, request_data
    ):

        crossref_client.get_json.return_value = (
            crossref_payload([])
        )

        result = CrossrefProvider(
            crossref_client
        ).search(request_data)

        assert result.status == "success"

        assert result.retrieved_count == 0

    def test_invalid_response(
        self, crossref_client, request_data
    ):

        crossref_client.get_json.return_value = {}

        result = CrossrefProvider(
            crossref_client
        ).search(request_data)

        assert result.status == "failed"

    def test_invalid_item_skipped(
        self, crossref_client, request_data
    ):

        crossref_client.get_json.return_value = (
            crossref_payload([
                {"title": ["Missing DOI"]},
                crossref_item(),
            ])
        )

        result = CrossrefProvider(
            crossref_client
        ).search(request_data)

        assert result.status == "success"

        assert result.retrieved_count == 1

        assert len(result.warnings) == 1

    def test_all_items_invalid(
        self, crossref_client, request_data
    ):

        crossref_client.get_json.return_value = (
            crossref_payload([{}])
        )

        result = CrossrefProvider(
            crossref_client
        ).search(request_data)

        assert result.status == "failed"

    def test_duplicate_doi(
        self, crossref_client, request_data
    ):

        crossref_client.get_json.return_value = (
            crossref_payload([
                crossref_item(),
                crossref_item(),
            ])
        )

        result = CrossrefProvider(
            crossref_client
        ).search(request_data)

        assert result.retrieved_count == 1

    def test_network_failure(
        self, crossref_client, request_data
    ):

        crossref_client.get_json.side_effect = (
            ResearchConnectionError(
                "Connection unavailable"
            )
        )

        result = CrossrefProvider(
            crossref_client
        ).search(request_data)

        assert result.status == "failed"

        assert result.sources == []

    @pytest.mark.parametrize(
        "source_type, expected",
        [
            ("journal-article", "journal_article"),
            ("proceedings-article", "conference_paper"),
            ("posted-content", "preprint"),
            ("book", "book"),
            ("book-chapter", "book_chapter"),
            ("unknown", "other"),
        ],
    )
    def test_source_types(
        self, source_type, expected
    ):

        item = crossref_item()

        item["type"] = source_type

        source = CrossrefProvider().parse_item(
            item
        )

        assert source.source_type == expected
