"""Fetch a verified reference checkpoint, or archive a local run on Hugging Face."""

import argparse
import hashlib
import json
from importlib.resources import files
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from befond.data.files import sha256_file
from befond.evaluation.protocol import _save_json


def model_index():
    return json.loads(files("experiments.gemma").joinpath("paper_models.json").read_text())


def fetch_reference(width, seed, step, output, *, revision=None):
    """Fetch a verified reference fit and its normalization as a native bundle."""
    from huggingface_hub import hf_hub_download
    from befond.checkpoints import convert_legacy, export_archive_weights
    from befond.config import load_config

    index = model_index()
    try:
        model = next(row for row in index["befond"] if (row["width"], row["seed"]) == (width, seed))
    except StopIteration:
        raise ValueError("No archived Gemma model at the requested width and seed.") from None
    archive = index["checkpoint_archive"].copy()
    if revision is not None:
        if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
            raise ValueError("Use a full dataset commit SHA for --revision.")
        archive["revision"] = revision
    prefix = model["prefix"]
    name = f"checkpoints/step-{step:08d}"
    def download(relative):
        return Path(hf_hub_download(**archive, filename=f"{prefix}/{relative}"))
    record = json.loads(download(name + ".json").read_text())
    if (record["prefix"], record["step"], record["width"], record["seed"]) != (prefix, step, width, seed):
        raise ValueError("Fetched completion record does not match the requested checkpoint.")
    if step == model['checkpoint_updates'] and record["checkpoint_sha256"] != model["checkpoint_sha256"]:
        raise ValueError("Final checkpoint hash differs from the published model index.")
    if output.exists():
        raise FileExistsError(f"Choose a new bundle path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        stage = Path(staging)
        weights = None
        native = any(item["remote"] == "config.json" for item in record["files"])
        config_names = {"config.json"} if native else {"ConfigPoisVAE.json", "ConfigTrain.json"}
        for item in record["files"]:
            relative = item["remote"]
            path = PurePosixPath(relative)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unexpected archive path in checkpoint record.")
            if relative != name + ".pt" and relative not in config_names and path.parts[0] != "normalization":
                continue
            cached = download(relative)
            if cached.stat().st_size != item["size"] or sha256_file(cached) != item["sha256"]:
                raise ValueError(f"Checksum mismatch for {relative}")
            if relative == name + ".pt":
                if item["sha256"] != record["checkpoint_sha256"]:
                    raise ValueError("Checkpoint payload does not match the recorded hash.")
                weights = cached
            else:
                dest = stage / path
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.symlink_to(cached.resolve())
        if weights is None:
            raise ValueError("Checkpoint record has no weights.")
        bundle = stage / "bundle"
        if native:
            recipe = stage / "config.json"
            resolved = load_config(recipe)
            settings = resolved["model"]
            if (settings["num_latents"], settings["seed"]) != (width, seed):
                raise ValueError("Public config width or seed disagrees with the checkpoint receipt.")
            mode = resolved["data"]["normalization"]
            export_archive_weights(weights, settings, bundle,
                                   metadata={"step": step, "config": json.loads(recipe.read_text())},
                                   normalization_mode=mode,
                                   normalization_path=None if mode == "none" else stage / "normalization")
        else:
            convert_legacy(weights, stage / "ConfigPoisVAE.json", bundle,
                           normalization_path=stage / "normalization", training_config=stage / "ConfigTrain.json")
        _save_json(bundle / "source.json", dict(**archive, prefix=prefix, step=step,
                                               checkpoint_sha256=record["checkpoint_sha256"]))
        bundle.rename(output)
    return output


def verify_upload(api, repo, revision, sources):
    """Verify LFS hash or Git blob identifier and size at the committed revision."""
    destinations = list(sources)
    for offset in range(0, len(destinations), 100):
        names = destinations[offset:offset + 100]
        remote = {entry.path: entry for entry in api.get_paths_info(
            repo, paths=names, revision=revision, repo_type="dataset")}
        for name in names:
            path = sources[name]
            entry = remote[name]
            size = path.stat().st_size
            if entry.lfs:
                expected = sha256_file(path)
                actual = entry.lfs.sha256
            else:
                digest = hashlib.sha1(f"blob {size}\0".encode())
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
                        digest.update(chunk)
                expected, actual = digest.hexdigest(), entry.blob_id
            if size != entry.size or actual != expected:
                raise ValueError(f"Remote payload mismatch at {name}")


def upload_run(root, repo, prefix):
    """Archive the native checkpoint series and completed evaluation products."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    if not prefix or PurePosixPath(prefix).is_absolute() or ".." in PurePosixPath(prefix).parts:
        raise ValueError("Provide a relative, run-specific Hub prefix.")
    api = HfApi()
    repo_info = api.repo_info(repo, repo_type="dataset")
    if repo_info.private:
        raise ValueError("Choose a public Hugging Face dataset repository.")
    checkpoints = sorted((root / "checkpoints").glob("checkpoint-*.pt"))
    if not checkpoints:
        raise ValueError("This run has no retained step checkpoints to archive.")
    files_to_upload = [root / "config.json", *checkpoints]
    files_to_upload += [path for path in (root / "pretrained").glob("*")
                        if path.name in ("metadata.json", "config.json", "model.pt", "normalization.pt")]
    for complete in sorted((root / "evaluations").rglob("complete.json")):
        receipt = json.loads(complete.read_text())
        for name, expected in receipt["files"].items():
            product = complete.parent / name
            if not product.resolve().is_relative_to(root.resolve()) or sha256_file(product) != expected:
                raise ValueError(f"Completed evaluation failed integrity check: {name}")
        files_to_upload.extend(f for f in complete.parent.rglob("*") if f.is_file() and
                               (f.suffix in (".json", ".csv") or f.name == "activity.pt"))
    # Each immutable receipt identifies the exact bytes published by this invocation.
    sources = {f"{prefix}/{path.relative_to(root).as_posix()}": path for path in files_to_upload}
    if any(not p.resolve().is_relative_to(root.resolve()) for p in sources.values()):
        raise ValueError("Archive inputs must be files inside the run directory.")
    record = {name: {"size": path.stat().st_size, "sha256": sha256_file(path)}
              for name, path in sources.items()}
    with TemporaryDirectory() as staging:
        manifest = Path(staging) / "manifest.json"
        _save_json(manifest, record)
        sources[f"{prefix}/manifest.json"] = manifest
        operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
                      for name, path in sources.items()]
        revision = repo_info.sha
        # Publish atomically into a new prefix. Retrying an identical publication verifies
        # the current revision again instead of replacing someone else's weights.
        if api.get_paths_info(repo, paths=[prefix], repo_type="dataset", revision=revision):
            remote = Path(hf_hub_download(repo, f"{prefix}/manifest.json", revision=revision,
                                          repo_type="dataset"))
            if json.loads(remote.read_text()) != record:
                raise FileExistsError(f"Archive prefix {prefix} contains different files.")
        else:
            commit = api.create_commit(repo_id=repo, repo_type="dataset", operations=operations,
                                       parent_commit=revision, commit_message=f"Archive BeFOND run {prefix}")
            revision = commit.oid
        verify_upload(api, repo, revision, sources)
    receipt = dict(repo_id=repo, repo_type="dataset", revision=revision,
                   prefix=prefix, files=len(sources))
    _save_json(root / "archive_receipt.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="Verify and convert a reference checkpoint")
    fetch.add_argument("--width", type=int, required=True)
    fetch.add_argument("--seed", type=int, required=True)
    fetch.add_argument("--step", type=int, default=12207)
    fetch.add_argument("--revision", help="Dataset commit SHA (defaults to the pinned release)")
    fetch.add_argument("--output", type=Path, required=True)
    upload = commands.add_parser("upload", help="Publish a native run into your public dataset")
    upload.add_argument("run", type=Path)
    upload.add_argument("--repo", required=True)
    upload.add_argument("--prefix", required=True)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        print(fetch_reference(args.width, args.seed, args.step, args.output, revision=args.revision))
    else:
        print(upload_run(args.run, args.repo, args.prefix))


if __name__ == "__main__":
    main()
