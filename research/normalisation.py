
import re
import hashlib

from html.parser import HTMLParser

from datetime import datetime, timezone, date

from urllib.parse import urlparse


DOI_PATTERN = re.compile(
    r"10\.\d{4,9}/\S+"
)

ARXIV_PATTERN = re.compile(
    r"(?:\d{4}\.\d{4,5}|"
    r"[a-zA-Z][a-zA-Z0-9.\-]*/\d{7})"
    r"(?:v\d+)?"
)


class MetadataHTMLParser(HTMLParser):

    def __init__(self):

        super().__init__(convert_charrefs=True)

        self.parts = []

    def handle_data(self, data):

        self.parts.append(data)

    def handle_starttag(self, tag, attrs):

        if tag in {"p", "br", "div", "jats:p"}:

            self.parts.append(" ")

    def handle_endtag(self, tag):

        if tag in {"p", "div", "jats:p"}:

            self.parts.append(" ")


def utc_timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


def clean_text(value, maximum_length=20000):

    if not isinstance(value, str):

        return None

    cleaned = " ".join(value.split())

    return cleaned[:maximum_length].strip() or None


def strip_markup(value, maximum_length=20000):

    if not isinstance(value, str):

        return None

    parser = MetadataHTMLParser()

    parser.feed(value)

    parser.close()

    return clean_text(
        "".join(parser.parts),
        maximum_length,
    )


def first_text(values, maximum_length=2000):

    if not isinstance(values, list):

        return None

    for value in values:

        cleaned = clean_text(
            value,
            maximum_length,
        )

        if cleaned:

            return cleaned

    return None


def normalise_doi(value):

    value = clean_text(value, 1000)

    if not value:

        return None

    value = value.lower()

    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    ):

        if value.startswith(prefix):

            value = value[len(prefix):].strip()

            break

    if not DOI_PATTERN.fullmatch(value):

        return None

    return value


def normalise_arxiv_id(value):

    value = clean_text(value, 1000)

    if not value:

        return None

    if value.lower().startswith("arxiv:"):

        value = value[6:].strip()

    if value.startswith(("http://", "https://")):

        parsed = urlparse(value)

        if parsed.hostname not in {
            "arxiv.org",
            "www.arxiv.org",
            "export.arxiv.org",
        }:

            return None

        if not parsed.path.startswith("/abs/"):

            return None

        value = parsed.path[5:]

    if not ARXIV_PATTERN.fullmatch(value):

        return None

    return value


def base_arxiv_id(value):

    identifier = normalise_arxiv_id(value)

    if identifier is None:

        return None

    return re.sub(r"v\d+$", "", identifier)


def create_source_id(provider, provider_id):

    identity = f"{provider}:{provider_id}"

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()


def normalise_year(value):

    if type(value) is not int:

        return None

    if not 1000 <= value <= 2100:

        return None

    return value


def parse_date_parts(value):

    if not isinstance(value, dict):

        return None, None

    parts = value.get("date-parts")

    if (
        not isinstance(parts, list)
        or not parts
        or not isinstance(parts[0], list)
        or not parts[0]
    ):

        return None, None

    parts = parts[0]

    year = normalise_year(parts[0])

    if year is None:

        return None, None

    if len(parts) == 1:

        return year, str(year)

    month = parts[1]

    if type(month) is not int or not 1 <= month <= 12:

        return year, str(year)

    if len(parts) == 2:

        return year, f"{year:04d}-{month:02d}"

    day = parts[2]

    if type(day) is not int:

        return year, f"{year:04d}-{month:02d}"

    try:

        published = date(year, month, day)

    except ValueError:

        return year, f"{year:04d}-{month:02d}"

    return year, published.isoformat()


def parse_iso_date(value):

    if not isinstance(value, str):

        return None, None

    try:

        parsed = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    except ValueError:

        return None, None

    year = normalise_year(parsed.year)

    if year is None:

        return None, None

    return year, parsed.date().isoformat()


def normalise_count(value):

    if type(value) is int and value >= 0:

        return value

    return None
