"""Materialize a byte-range checked prefix or held-out slice of the public token shard."""

import argparse
import datetime
import json
import os
import pathlib
import urllib.request
from tqdm import tqdm
from .provenance import sha256_file, validate_manifest_fields as _validate_metadata
from .spec import CONTEXT_LENGTH, MAX_EXAMPLES, DATASET_URL, DATASET_REVISION, DATASET_SHARD

_COPY_CHUNK_BYTES = 8 * 1024 * 1024


def _write_json_atomic(path: pathlib.Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
    os.replace(temporary, path)


def _copy_bytes(source, target, num_bytes: int, progress=None) -> None:
    remaining = int(num_bytes)
    while remaining:
        chunk = source.read(min(_COPY_CHUNK_BYTES, remaining))
        if not chunk:
            raise EOFError(f"Source ended with {remaining} requested bytes still missing.")
        target.write(chunk)
        remaining -= len(chunk)
        if progress is not None:
            progress.update(len(chunk))


def _open_remote_range(url: str, start: int, stop: int):
    request = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{stop - 1}",
            "User-Agent": "befond-pythia-overlap/1",
        },
    )
    response = urllib.request.urlopen(request)
    if response.status != 206:
        response.close()
        raise RuntimeError(
            f"Server ignored the byte-range request (HTTP {response.status}); "
            "refusing to download the complete 30 GB shard."
        )
    content_range = response.headers.get("Content-Range", "")
    expected_prefix = f"bytes {start}-{stop - 1}/"
    if not content_range.startswith(expected_prefix):
        response.close()
        raise RuntimeError(
            f"Unexpected Content-Range {content_range!r}; expected a prefix of {expected_prefix!r}."
        )
    return response, content_range.rsplit("/", 1)[-1]


def prepare_prefix(
    output: str | pathlib.Path,
    max_examples: int = MAX_EXAMPLES,
    context_length: int = CONTEXT_LENGTH,
    source: str = DATASET_URL,
    start_example: int = 0,
) -> dict:
    """Materialize a contiguous uint16 token slice from the pinned shard."""
    output = pathlib.Path(output).expanduser()
    max_examples = int(max_examples)
    context_length = int(context_length)
    start_example = int(start_example)
    if max_examples <= 0 or context_length <= 0 or start_example < 0:
        raise ValueError(
            "max_examples and context_length must be positive and "
            "start_example must be non-negative."
        )
    required_bytes = 2 * max_examples * context_length
    source_byte_offset = 2 * start_example * context_length
    partial = output.with_name(output.name + ".partial")
    manifest_path = output.with_name(output.name + ".manifest.json")
    partial_manifest_path = partial.with_name(partial.name + ".manifest.json")
    identity = {
        "source": source,
        "source_repository_revision": DATASET_REVISION if source == DATASET_URL else None,
        "source_shard": DATASET_SHARD if source == DATASET_URL else None,
        "context_length": context_length,
        "max_examples": max_examples,
        "size_bytes": required_bytes,
    }
    if start_example:
        identity.update(
            {
                "start_example": start_example,
                "source_byte_offset": source_byte_offset,
            }
        )
    source_size = None
    if output.exists():
        if output.stat().st_size != required_bytes:
            raise FileExistsError(
                f"Existing output has {output.stat().st_size} bytes; expected "
                f"{required_bytes}: {output}"
            )
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Existing output has no provenance manifest: {manifest_path}")
        with open(manifest_path) as file:
            manifest = json.load(file)
        _validate_metadata(manifest, identity, "Existing manifest")
        actual_sha256 = sha256_file(output, show_progress=True)
        if manifest.get("sha256") != actual_sha256:
            raise ValueError(
                f"Existing output SHA-256 is {actual_sha256}; manifest records "
                f"{manifest.get('sha256')!r}."
            )
        resolved_output = str(output.resolve())
        if manifest.get("output") != resolved_output:
            manifest["output"] = resolved_output
            _write_json_atomic(manifest_path, manifest)
        return manifest
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = partial.stat().st_size if partial.exists() else 0
    if partial.exists():
        if not partial_manifest_path.is_file():
            raise FileNotFoundError(
                f"Partial output has no resume manifest: {partial_manifest_path}"
            )
        with open(partial_manifest_path) as file:
            partial_manifest = json.load(file)
        _validate_metadata(partial_manifest, identity, "Partial manifest")
        source_size = partial_manifest.get("source_size_bytes")
    elif partial_manifest_path.exists():
        with open(partial_manifest_path) as file:
            partial_manifest = json.load(file)
        _validate_metadata(partial_manifest, identity, "Partial manifest")
        source_size = partial_manifest.get("source_size_bytes")
    else:
        partial_manifest = dict(identity)
        partial_manifest["source_size_bytes"] = None
        _write_json_atomic(partial_manifest_path, partial_manifest)
    if existing > required_bytes:
        raise ValueError(f"Partial output is larger than requested prefix: {partial}")
    if existing < required_bytes:
        mode = "ab" if existing else "wb"
        with tqdm(
            total=required_bytes,
            initial=existing,
            desc="Preparing Pythia Pile prefix",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            disable=None,
        ) as progress:
            if source.startswith(("http://", "https://")):
                reader, source_size = _open_remote_range(
                    source,
                    source_byte_offset + existing,
                    source_byte_offset + required_bytes,
                )
                partial_manifest["source_size_bytes"] = int(source_size)
                _write_json_atomic(partial_manifest_path, partial_manifest)
                try:
                    with open(partial, mode) as target:
                        _copy_bytes(
                            reader,
                            target,
                            required_bytes - existing,
                            progress,
                        )
                finally:
                    reader.close()
            else:
                source_path = pathlib.Path(source).expanduser()
                if source_path.resolve() in {output.resolve(), partial.resolve()}:
                    raise ValueError("Source and destination must be different files.")
                if source_path.stat().st_size < source_byte_offset + required_bytes:
                    raise ValueError(
                        f"Source has {source_path.stat().st_size} bytes; "
                        f"{source_byte_offset + required_bytes} are required."
                    )
                source_size = str(source_path.stat().st_size)
                partial_manifest["source_size_bytes"] = int(source_size)
                _write_json_atomic(partial_manifest_path, partial_manifest)
                with (
                    open(source_path, "rb") as reader,
                    open(partial, mode) as target,
                ):
                    reader.seek(source_byte_offset + existing)
                    _copy_bytes(
                        reader,
                        target,
                        required_bytes - existing,
                        progress,
                    )
        if partial.stat().st_size != required_bytes:
            raise RuntimeError("Prepared prefix has the wrong byte count.")
    if partial.stat().st_size != required_bytes:
        raise RuntimeError("Prepared prefix has the wrong byte count.")
    manifest = {
        "format": "contiguous uint16 token ids",
        **identity,
        "source_size_bytes": int(source_size) if source_size else None,
        "output": str(output.resolve()),
        "stored_tokens": max_examples * context_length,
        "sha256": sha256_file(partial, show_progress=True),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    manifest_temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    with open(manifest_temporary, "w") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
    os.replace(manifest_temporary, manifest_path)
    os.replace(partial, output)
    os.remove(partial_manifest_path)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--max-examples", type=int, default=MAX_EXAMPLES)
    parser.add_argument("--start-example", type=int, default=0)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_prefix(
                args.output, max_examples=args.max_examples, start_example=args.start_example
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
