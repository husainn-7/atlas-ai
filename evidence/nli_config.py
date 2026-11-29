
"""Natural language inference configuration for ATLAS AI."""


# =========================================
# MODEL CONFIGURATION
# =========================================

NLI_MODEL_NAME = (
    "cross-encoder/nli-MiniLM2-L6-H768"
)

NLI_DEVICE = "cpu"

NLI_TRUST_REMOTE_CODE = False

NLI_LOCAL_FILES_ONLY = True


# =========================================
# RESOURCE LIMITS
# =========================================

NLI_MAX_SEQUENCE_LENGTH = 512

NLI_DEFAULT_BATCH_SIZE = 4

NLI_MAX_BATCH_SIZE = 16

NLI_MAX_PAIRS = 32

NLI_MAX_PREMISE_CHARACTERS = 2000

NLI_MAX_HYPOTHESIS_CHARACTERS = 1000


# =========================================
# CLASSIFICATION POLICY
# =========================================

NLI_LABELS = (
    "contradiction",
    "entailment",
    "neutral",
)

NLI_MINIMUM_CONFIDENCE = 0.80

NLI_MINIMUM_MARGIN = 0.15


# =========================================
# EXECUTION POLICY
# =========================================

NLI_AUTOMATIC_DOWNLOAD = False

NLI_INDEPENDENT_FACTUAL_VERIFICATION = False

# Pinned local NLI model snapshot.
NLI_MODEL_REVISION = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
