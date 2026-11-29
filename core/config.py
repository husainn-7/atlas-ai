
from pathlib import Path


# =========================================
# APPLICATION CONFIGURATION
# =========================================

APP_NAME = "ATLAS AI"

APP_VERSION = "0.8.0"

APP_DESCRIPTION = (
    "Autonomous Research Intelligence Platform"
)

DEVELOPMENT_MODE = True


# =========================================
# PROJECT PATHS
# =========================================

BASE_DIR = Path(__file__).resolve().parent.parent

AGENTS_DIR = BASE_DIR / "agents"

PROMPTS_DIR = BASE_DIR / "prompts"

DATA_DIR = BASE_DIR / "data"

REPORTS_DIR = BASE_DIR / "reports"

MEMORY_DIR = BASE_DIR / "memory"

RETRIEVAL_DIR = BASE_DIR / "retrieval"

DATABASE_PATH = MEMORY_DIR / "atlas.db"


# =========================================
# LOCAL LANGUAGE MODEL
# =========================================

OLLAMA_BASE_URL = "http://127.0.0.1:11434"

PRIMARY_MODEL = "llama3.2:latest"

LIGHTWEIGHT_MODEL = "llama3.2:1b"

OLLAMA_TIMEOUT = 300

# Release idle Ollama models after one minute.
OLLAMA_KEEP_ALIVE = "60s"

HEALTH_CHECK_TIMEOUT = 5


# =========================================
# AI GENERATION SETTINGS
# =========================================

DEFAULT_TEMPERATURE = 0.3

REASONING_TEMPERATURE = 0.2

CREATIVE_TEMPERATURE = 0.7

MAX_OUTPUT_TOKENS = 1024

CONTEXT_WINDOW = 4096

MAX_RETRIES = 2

RETRY_DELAY = 2

RANDOM_SEED = 42


# =========================================
# RESEARCH CONFIGURATION
# =========================================

MAX_RESEARCH_OBJECTIVE_LENGTH = 4000

MAX_RESEARCH_TASKS = 5

MAX_RESEARCH_ITERATIONS = 3

MAX_SOURCES_PER_TASK = 5

MAX_AGENT_EXECUTIONS = 20

MAX_WORKFLOW_REVISIONS = 2


# =========================================
# AGENT CONFIGURATION
# =========================================

AGENT_NAMES = (
    "planner",
    "researcher",
    "analyst",
    "critic",
    "verifier",
    "synthesizer",
)

AGENT_EXECUTION_MODE = "sequential"

MAX_CONCURRENT_AGENTS = 1


# =========================================
# DOCUMENT INTELLIGENCE
# =========================================

MAX_DOCUMENT_SIZE_MB = 20

MAX_DOCUMENT_PAGES = 200

CHUNK_SIZE = 500

CHUNK_OVERLAP = 75

SUPPORTED_DOCUMENT_TYPES = (
    ".pdf",
    ".txt",
    ".md",
)


# =========================================
# RETRIEVAL CONFIGURATION
# =========================================

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

EMBEDDING_DEVICE = "cpu"

EMBEDDING_DIMENSION = 384

RETRIEVAL_TOP_K = 5

VECTOR_INDEX_PATH = DATA_DIR / "atlas_vectors.npz"


# =========================================
# PRIVACY AND SECURITY
# =========================================

SAVE_RESEARCH_HISTORY = False

ALLOW_EXTERNAL_SEARCH = False

ALLOW_COMMAND_EXECUTION = False

REQUIRE_SOURCE_CITATIONS = True


# =========================================
# BACKEND CONFIGURATION
# =========================================

API_HOST = "127.0.0.1"

API_PORT = 8001

MAX_REQUEST_BODY_BYTES = 1024 * 1024
