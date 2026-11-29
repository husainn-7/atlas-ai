
"""Approved local NLI model profiles for ATLAS AI."""

from dataclasses import dataclass
from types import MappingProxyType

from evidence.nli_config import (
    NLI_MODEL_NAME,
    NLI_MODEL_REVISION,
    NLI_MAX_SEQUENCE_LENGTH,
)


CITECHECK_MODEL_NAME = (
    "hassanedwan/citecheck-nli-ft-base"
)

CITECHECK_MODEL_REVISION = (
    "cf2566668b5d6535252a6663f0ac0324700c074e"
)


@dataclass(frozen=True, slots=True)
class NLIModelProfile:

    name: str
    revision: str
    profile: str
    description: str
    recommended_batch_size: int
    maximum_sequence_length: int
    labels: tuple[str, ...]
    license: str
    scientific_specialisation: bool

    local_files_only: bool = True
    trust_remote_code: bool = False
    use_safetensors: bool = True


MODEL_REGISTRY = MappingProxyType({

    NLI_MODEL_NAME: NLIModelProfile(
        name=NLI_MODEL_NAME,
        revision=NLI_MODEL_REVISION,
        profile="lightweight",
        description="Lightweight general-purpose NLI.",
        recommended_batch_size=4,
        maximum_sequence_length=NLI_MAX_SEQUENCE_LENGTH,
        labels=(
            "contradiction",
            "entailment",
            "neutral",
        ),
        license="apache-2.0",
        scientific_specialisation=False,
    ),

    CITECHECK_MODEL_NAME: NLIModelProfile(
        name=CITECHECK_MODEL_NAME,
        revision=CITECHECK_MODEL_REVISION,
        profile="scientific",
        description="Scientific-domain evidence classification.",
        recommended_batch_size=1,
        maximum_sequence_length=512,
        labels=(
            "entailment",
            "neutral",
            "contradiction",
        ),
        license="mit",
        scientific_specialisation=True,
    ),

})


class NLIRegistryError(ValueError):
    """Raised when an unapproved model is requested."""


def get_model_profile(model_name):

    if not isinstance(model_name, str):

        raise NLIRegistryError(
            "Invalid NLI model name."
        )

    profile = MODEL_REGISTRY.get(
        model_name.strip()
    )

    if profile is None:

        raise NLIRegistryError(
            "Requested NLI model is not approved."
        )

    return profile


def list_model_profiles():

    return tuple(MODEL_REGISTRY.values())


def is_approved_model(model_name):

    try:

        get_model_profile(model_name)

        return True

    except NLIRegistryError:

        return False


def load_scientific_model(device="cpu"):

    if device != "cpu":

        raise NLIRegistryError(
            "Only CPU inference is supported."
        )

    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        CITECHECK_MODEL_NAME,
        revision="cf2566668b5d6535252a6663f0ac0324700c074e",
        device=device,
        max_length=512,
        trust_remote_code=False,
        local_files_only=True,
        model_kwargs={
            "use_safetensors": True,
            "low_cpu_mem_usage": True,
        },
    )
