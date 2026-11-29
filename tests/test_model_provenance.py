
"""Regression tests for NLI model provenance."""

import ast
import hashlib

from pathlib import Path

import pytest

from benchmarks.model_provenance import (
    ModelProvenanceError,
    validate_revision,
    fingerprint_file,
    collect_model_provenance,
    MODEL_FILES,
)

from evidence.nli_config import NLI_MODEL_REVISION


ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "revision",
    [
        "a" * 40,
        "0" * 40,
        NLI_MODEL_REVISION,
    ],
)
def test_valid_revision(revision):

    assert validate_revision(revision) == revision


@pytest.mark.parametrize(
    "revision",
    [
        "",
        "main",
        "latest",
        "master",
        "abc123",
        "g" * 40,
        "a" * 39,
        "a" * 41,
        None,
        123,
    ],
)
def test_invalid_revision(revision):

    with pytest.raises(ModelProvenanceError):

        validate_revision(revision)


def test_file_fingerprint(tmp_path):

    path = tmp_path / "asset.json"

    content = b"ATLAS model provenance"

    path.write_bytes(content)

    result = fingerprint_file(path)

    assert result["sha256"] == (
        hashlib.sha256(content).hexdigest()
    )

    assert result["size_bytes"] == len(content)


def test_missing_file(tmp_path):

    with pytest.raises(ModelProvenanceError):

        fingerprint_file(
            tmp_path / "missing.json"
        )


def test_empty_file(tmp_path):

    path = tmp_path / "empty.json"

    path.write_bytes(b"")

    with pytest.raises(ModelProvenanceError):

        fingerprint_file(path)


def test_fingerprint_deterministic(tmp_path):

    path = tmp_path / "asset.json"

    path.write_bytes(b"deterministic")

    first = fingerprint_file(path)

    second = fingerprint_file(path)

    assert first == second


def test_modified_file_changes_fingerprint(
    tmp_path,
):

    path = tmp_path / "asset.json"

    path.write_bytes(b"original")

    first = fingerprint_file(path)

    path.write_bytes(b"modified")

    second = fingerprint_file(path)

    assert first["sha256"] != second["sha256"]


def test_collect_provenance(
    tmp_path,
    monkeypatch,
):

    for filename in MODEL_FILES:

        (tmp_path / filename).write_bytes(
            filename.encode("utf-8")
        )

    monkeypatch.setattr(
        "benchmarks.model_provenance.locate_cached_file",
        lambda filename: tmp_path / filename,
    )

    provenance = collect_model_provenance()

    assert (
        provenance["revision"]
        == NLI_MODEL_REVISION
    )

    assert set(provenance["files"]) == set(
        MODEL_FILES
    )

    assert provenance["local_cache_only"] is True

    assert (
        provenance["remote_code_trusted"]
        is False
    )

    assert provenance["total_fingerprinted_bytes"] == sum(
        len(filename.encode("utf-8"))
        for filename in MODEL_FILES
    )


@pytest.mark.parametrize(
    "relative_path,loader",
    [
        ("evidence/nli.py", "CrossEncoder"),
        (
            "benchmarks/validate_scifact_tokens.py",
            "from_pretrained",
        ),
        (
            "benchmarks/scifact_benchmark.py",
            "from_pretrained",
        ),
    ],
)
def test_revision_consistency(
    relative_path,
    loader,
):

    path = ROOT / relative_path

    tree = ast.parse(
        path.read_text(encoding="utf-8")
    )

    matching_calls = []

    for node in ast.walk(tree):

        if not isinstance(node, ast.Call):

            continue

        name = None

        if isinstance(node.func, ast.Name):

            name = node.func.id

        elif isinstance(node.func, ast.Attribute):

            name = node.func.attr

        if name == loader:

            matching_calls.append(node)

    assert len(matching_calls) == 1

    keywords = {
        keyword.arg: keyword.value
        for keyword in matching_calls[0].keywords
    }

    assert "revision" in keywords

    assert isinstance(
        keywords["revision"],
        ast.Constant,
    )

    assert (
        keywords["revision"].value
        == NLI_MODEL_REVISION
    )

    assert ast.literal_eval(
        keywords["local_files_only"]
    ) is True

    assert ast.literal_eval(
        keywords["trust_remote_code"]
    ) is False
