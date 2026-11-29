
"""Local NLI model provenance and fingerprinting."""

import hashlib
import json
import re

from pathlib import Path

from huggingface_hub import try_to_load_from_cache

from evidence.nli_config import (
    NLI_MODEL_NAME,
    NLI_MODEL_REVISION,
)


MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
)

CHUNK_SIZE = 1024 * 1024


class ModelProvenanceError(RuntimeError):
    """Raised when model provenance cannot be established."""


def validate_revision(revision):

    if (
        not isinstance(revision, str)
        or re.fullmatch(r"[a-f0-9]{40}", revision) is None
    ):

        raise ModelProvenanceError(
            "Expected a full model commit hash."
        )

    return revision


def fingerprint_file(path):

    path = Path(path)

    if not path.is_file():

        raise ModelProvenanceError(
            f"Missing model asset: {path.name}"
        )

    digest = hashlib.sha256()

    size = 0

    with path.open("rb") as source:

        for chunk in iter(
            lambda: source.read(CHUNK_SIZE),
            b"",
        ):

            digest.update(chunk)

            size += len(chunk)

    if size == 0:

        raise ModelProvenanceError(
            f"Empty model asset: {path.name}"
        )

    return {
        "sha256": digest.hexdigest(),
        "size_bytes": size,
    }


def locate_cached_file(filename):

    revision = validate_revision(
        NLI_MODEL_REVISION
    )

    cached = try_to_load_from_cache(
        repo_id=NLI_MODEL_NAME,
        filename=filename,
        revision=revision,
    )

    if not isinstance(cached, (str, Path)):

        raise ModelProvenanceError(
            f"Required cached file unavailable: {filename}"
        )

    path = Path(cached)

    if (
        path.parent.name != revision
        or path.parent.parent.name != "snapshots"
    ):

        raise ModelProvenanceError(
            "Cached model snapshot mismatch."
        )

    if not path.is_file():

        raise ModelProvenanceError(
            f"Cached file missing: {filename}"
        )

    return path


def collect_model_provenance():

    files = {}

    for filename in MODEL_FILES:

        path = locate_cached_file(filename)

        files[filename] = fingerprint_file(path)

    return {
        "model_name": NLI_MODEL_NAME,

        "revision": NLI_MODEL_REVISION,

        "weight_format": "safetensors",

        "local_cache_only": True,

        "remote_code_trusted": False,

        "files": files,

        "total_fingerprinted_bytes": sum(
            metadata["size_bytes"]
            for metadata in files.values()
        ),
    }


def main():

    provenance = collect_model_provenance()

    print("=" * 75)
    print("ATLAS AI - MODEL PROVENANCE")
    print("=" * 75)

    print(
        json.dumps(
            provenance,
            indent=2,
            allow_nan=False,
        )
    )

    print("\nModel fingerprinting: PASSED")

    print("Model inference performed: False")

    print("Model downloaded: False")

    print("=" * 75)


if __name__ == "__main__":

    main()
