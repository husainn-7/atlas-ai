
from core.config import DATABASE_PATH


# =========================================
# DATABASE CONFIGURATION
# =========================================

MEMORY_DATABASE_PATH = DATABASE_PATH

DATABASE_SCHEMA_VERSION = 1

DATABASE_TIMEOUT = 10.0

DATABASE_BUSY_TIMEOUT_MS = 5000


# =========================================
# STORAGE LIMITS
# =========================================

MAX_RECORD_BYTES = 10 * 1024 * 1024

MAX_RECORD_TITLE_LENGTH = 250

MAX_RECORD_QUERY_LENGTH = 4000

MAX_RECORD_TAGS = 10

MAX_TAG_LENGTH = 50

MAX_HISTORY_RESULTS = 100

DEFAULT_HISTORY_RESULTS = 20

MAX_HISTORY_SEARCH_LENGTH = 500


# =========================================
# SUPPORTED RESEARCH RECORDS
# =========================================

SUPPORTED_RECORD_TYPES = (
    "structured_answer",
    "research_report",
    "academic_search",
    "grounded_answer",
    "evidence_assessment",
)


# =========================================
# PRIVACY AND STORAGE POLICY
# =========================================

AUTOMATIC_HISTORY_STORAGE = False

REQUIRE_SAVE_CONFIRMATION = True

REQUIRE_DELETE_CONFIRMATION = True

ALLOW_EXTERNAL_MEMORY_SYNC = False
