"""File fingerprints and provenance checks for pinned Pythia token data."""

import json
import pathlib

from befond.data.files import sha256_file as _sha256_file
from experiments.pythia.spec import (
    DATASET_REVISION,
    DATASET_SHARD,
    DATASET_URL,
    CanonicalSAERun,
)


def sha256_file(
    path: str | pathlib.Path,
    show_progress: bool = False,
) -> str:
    return _sha256_file(
        path,
        show_progress=show_progress,
        progress_description="Hashing prepared prefix",
    )


def validate_manifest_fields(actual: dict, expected: dict, label: str) -> None:
    for field, value in expected.items():
        if actual.get(field) != value:
            raise ValueError(f"{label} {field} is {actual.get(field)!r}; expected {value!r}.")


def validate_token_data_file(
    path: str | pathlib.Path,
    run: CanonicalSAERun,
) -> None:
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Token memmap not found: {path}")
    if path.stat().st_size < run.required_data_bytes:
        raise ValueError(
            f"Token memmap has {path.stat().st_size} bytes but this run requires "
            f"{run.required_data_bytes}."
        )
    context_bytes = 2 * run.context_length
    if path.stat().st_size % context_bytes:
        raise ValueError(
            f"Token memmap size must be divisible by {context_bytes} bytes for "
            f"context length {run.context_length}."
        )


def load_token_data_manifest(
    path: str | pathlib.Path,
    run: CanonicalSAERun,
) -> dict:
    path = pathlib.Path(path)
    manifest_path = path.with_name(path.name + ".manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Token provenance manifest not found: {manifest_path}. Prepare the "
            "prefix with `python -m experiments.pythia.prepare`, or "
            "pass --allow_unverified_data explicitly."
        )
    with open(manifest_path) as file:
        manifest = json.load(file)
    expected = {
        "source": DATASET_URL,
        "source_repository_revision": DATASET_REVISION,
        "source_shard": DATASET_SHARD,
        "context_length": run.context_length,
        "max_examples": run.max_examples,
        "size_bytes": run.required_data_bytes,
    }
    validate_manifest_fields(manifest, expected, "Data manifest")
    if not manifest.get("sha256"):
        raise ValueError("Data manifest does not contain a SHA-256 fingerprint.")
    actual_sha256 = sha256_file(path)
    if manifest["sha256"] != actual_sha256:
        raise ValueError(
            f"Token memmap SHA-256 is {actual_sha256}; manifest records {manifest['sha256']!r}."
        )
    return manifest


__all__ = [
    "load_token_data_manifest",
    "sha256_file",
    "validate_manifest_fields",
    "validate_token_data_file",
]
