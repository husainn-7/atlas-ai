
# =========================================
# EXTERNAL RESEARCH CONFIGURATION
# =========================================

# Provider endpoints

ARXIV_API_URL = (
    "https://export.arxiv.org/api/query"
)

CROSSREF_API_URL = (
    "https://api.crossref.org/works"
)


# Network configuration

RESEARCH_HTTP_TIMEOUT = 20

RESEARCH_MAX_RETRIES = 2

RESEARCH_RETRY_DELAY = 3.0

RESEARCH_MAX_RESPONSE_BYTES = 5 * 1024 * 1024

RESEARCH_USER_AGENT = "ATLAS-AI/0.8"


# Provider rate limiting

ARXIV_REQUEST_INTERVAL = 3.1

CROSSREF_REQUEST_INTERVAL = 1.1


# Search configuration

DEFAULT_SEARCH_RESULTS = 5

MAX_SEARCH_RESULTS = 20

MAX_RESEARCH_QUERY_LENGTH = 500

MIN_RESEARCH_QUERY_LENGTH = 3

SUPPORTED_PROVIDERS = (
    "arxiv",
    "crossref",
)


# Metadata configuration

MAX_SOURCE_TITLE_LENGTH = 2000

MAX_SOURCE_ABSTRACT_LENGTH = 20000

MAX_SOURCE_AUTHORS = 100

MAX_AUTHOR_NAME_LENGTH = 300


# Security and execution policy

REQUIRE_HTTPS = True

ALLOW_AUTOMATIC_PDF_DOWNLOAD = False

ALLOW_AUTOMATIC_AGENT_SEARCH = False

REQUIRE_EXTERNAL_SEARCH_CONFIRMATION = True
