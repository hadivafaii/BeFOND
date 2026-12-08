import argparse
import dataclasses
import datetime
import json
import os
import pathlib
import pickle
import urllib.request
from itertools import combinations
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from befond.data.files import sha256_file
from experiments.pythia.spec import (
    ANALYSIS_COMMIT,
    BASE_SAE_REPOSITORY,
    BASE_SAE_REVISION,
    HOOKPOINT,
    INPUT_DIM,
    K_ACTIVE,
    NUM_LATENTS,
    SEED2_SAE_REPOSITORY,
    SEED2_SAE_REVISION,
)

_sha256 = sha256_file


DEFAULT_ARTIFACT_DIR = pathlib.Path.home() / "Artifacts" / "sae-overlap-paper"
_WEIGHTS_SIZE = 201_461_072
_MULTISEED_CONFIG_SHA256 = "61a8f161aec62721664c8abd522f0c9c41e1d8610c3283782c64cca36a4e4ddd"


@dataclasses.dataclass(frozen=True)
class ReleasedSAESpec:
    seed: int
    repository: str
    revision: str
    prefix: str
    config_size: int
    config_sha256: str
    weights_size: int
    weights_sha256: str

    @property
    def config_source_path(self) -> str:
        return f"{self.prefix}/cfg.json"

    @property
    def weights_source_path(self) -> str:
        return f"{self.prefix}/sae.safetensors"


_WEIGHT_SHA256 = {
    1: "0fa2c11ab3441699ac32ebf5958ee5b0e5b8d07ee05a4e8635dc6a1ffca82792",
    2: "3df961c33d5204c49da822ee5d3283e6f1f577fcba2076666b52d532df732a52",
    3: "be12be66d30b00d93af3725731ba5074db4ed6c53bd8188159cdd2b784596a9f",
    4: "14f6241c1e02e26623b79ed7fde936eb342358dbdc39f68acc54801089f4e62b",
    5: "5ec991f8dc9e6c647e0b9fc90671b71c827b44c75761e34499261d15e0369f90",
    6: "2ec7c8add04286ffe5865c742bc841dac765e946bd55ab465d6bda2beeea3a63",
    7: "91c62cf5c68e3a53325e778df150647d425ca17f275964c69f7a65440ab8b399",
    8: "33280cb3792575c93d5456cd9f1f9e7d7d638e5a1b5712bc26df7dc8a9c04e87",
    9: "cc011515786ecc72b1dc9857835fadb2c8c82647d883b7bbe336222fc709a029",
}


def _release_spec(seed: int) -> ReleasedSAESpec:
    if seed == 1:
        return ReleasedSAESpec(
            seed=seed,
            repository=BASE_SAE_REPOSITORY,
            revision=BASE_SAE_REVISION,
            prefix=HOOKPOINT,
            config_size=112,
            config_sha256=("b902290d0686fe0143c4a4d49b504019648a947d661a51f9933744c12d0389e7"),
            weights_size=_WEIGHTS_SIZE,
            weights_sha256=_WEIGHT_SHA256[seed],
        )
    return ReleasedSAESpec(
        seed=seed,
        repository=SEED2_SAE_REPOSITORY,
        revision=SEED2_SAE_REVISION,
        prefix=f"k32-sae-mlp-32k-seed{seed}/{HOOKPOINT}",
        config_size=142,
        config_sha256=_MULTISEED_CONFIG_SHA256,
        weights_size=_WEIGHTS_SIZE,
        weights_sha256=_WEIGHT_SHA256[seed],
    )


RELEASED_SAE_SPECS = {seed: _release_spec(seed) for seed in range(1, 10)}

TENSOR_SCHEMA = {
    "encoder.weight": {"shape": [NUM_LATENTS, INPUT_DIM], "dtype": "float32"},
    "encoder.bias": {"shape": [NUM_LATENTS], "dtype": "float32"},
    "W_dec": {"shape": [NUM_LATENTS, INPUT_DIM], "dtype": "float32"},
    "b_dec": {"shape": [INPUT_DIM], "dtype": "float32"},
}

_SEED1_SEED2_ALIGNMENT_SHA256 = {
    "encoder": "7b54527e17e06a97c0c925c0abd5caf45e5a8b397d9ab2f9dae798b99bcbbe98",
    "decoder": "6ae3e89881c1163c034dd28cc0aa8f7b6b1db12745310d18547600bd17c0a05d",
}


class ReleasedSAECode(NamedTuple):
    top_acts: torch.Tensor
    top_indices: torch.Tensor


@dataclasses.dataclass(frozen=True)
class ReleasedSAE:
    """One released TopK SAE, represented without its historical dependency."""

    seed: int
    encoder: torch.Tensor
    encoder_bias: torch.Tensor
    decoder: torch.Tensor
    decoder_bias: torch.Tensor
    config: dict
    provenance: dict
    paths: dict[str, pathlib.Path]

    @property
    def device(self) -> torch.device:
        return self.encoder.device

    @property
    def dtype(self) -> torch.dtype:
        return self.encoder.dtype

    @property
    def input_dim(self) -> int:
        return int(self.encoder.shape[1])

    @property
    def num_latents(self) -> int:
        return int(self.encoder.shape[0])

    @property
    def k(self) -> int:
        return int(self.config["k"])

    @property
    def encoder_directions(self) -> torch.Tensor:
        return self.encoder

    @property
    def decoder_directions(self) -> torch.Tensor:
        return self.decoder

    @property
    def W_dec(self) -> torch.Tensor:
        return self.decoder

    @property
    def b_dec(self) -> torch.Tensor:
        return self.decoder_bias

    @property
    def b_enc(self) -> torch.Tensor:
        return self.encoder_bias

    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        """Match the released Sparsify SAE's centered ReLU preactivations."""
        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected inputs with final dimension {self.input_dim}, got {tuple(x.shape)}."
            )
        centered = x.to(device=self.device, dtype=self.dtype) - self.decoder_bias
        return F.relu(F.linear(centered, self.encoder, self.encoder_bias))

    def encode(self, x: torch.Tensor) -> ReleasedSAECode:
        """Return the same unsorted top-k values and indices as the release."""
        return ReleasedSAECode(*self.pre_acts(x).topk(self.k, dim=-1, sorted=False))

    def encode_dense(self, x: torch.Tensor) -> torch.Tensor:
        code = self.encode(x)
        return torch.zeros(
            *code.top_acts.shape[:-1],
            self.num_latents,
            device=self.device,
            dtype=self.dtype,
        ).scatter_(-1, code.top_indices, code.top_acts)

    def decode(
        self,
        top_acts: torch.Tensor | ReleasedSAECode,
        top_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode a sparse top-k code without constructing a dense latent vector."""
        if isinstance(top_acts, ReleasedSAECode):
            if top_indices is not None:
                raise ValueError("top_indices must be omitted when passing ReleasedSAECode.")
            top_acts, top_indices = top_acts
        if top_indices is None:
            raise ValueError("top_indices is required.")
        top_acts = top_acts.to(device=self.device, dtype=self.dtype)
        top_indices = top_indices.to(device=self.device, dtype=torch.long)
        if top_acts.shape != top_indices.shape:
            raise ValueError("top_acts and top_indices must have equal shapes.")
        selected_decoder = self.decoder[top_indices]
        return (top_acts.unsqueeze(-1) * selected_decoder).sum(dim=-2) + self.decoder_bias

    def decode_dense(self, latents: torch.Tensor) -> torch.Tensor:
        if latents.shape[-1] != self.num_latents:
            raise ValueError(f"Expected {self.num_latents} latents, got {tuple(latents.shape)}.")
        latents = latents.to(device=self.device, dtype=self.dtype)
        return F.linear(latents, self.decoder.T, self.decoder_bias)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


def _normalize_artifact_dir(path: str | pathlib.Path) -> pathlib.Path:
    return pathlib.Path(path).expanduser().resolve()


def _validate_seeds(seeds) -> tuple[int, ...]:
    selected = tuple(int(seed) for seed in seeds)
    unknown = sorted(set(selected) - set(RELEASED_SAE_SPECS))
    if unknown:
        raise ValueError(f"Unknown released SAE seeds {unknown}; available seeds are 1 through 9.")
    if len(set(selected)) != len(selected):
        raise ValueError("Released SAE seeds must be unique.")
    return selected


def _validate_file(
    path: pathlib.Path,
    expected_size: int,
    expected_sha256: str | None,
) -> str | None:
    if not path.is_file() or path.stat().st_size != expected_size:
        return None
    actual_sha256 = _sha256(path)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        return None
    return actual_sha256


def _download_huggingface_file(
    spec: ReleasedSAESpec,
    source_path: str,
    target: pathlib.Path,
    local_dir: pathlib.Path,
    expected_size: int,
    expected_sha256: str,
) -> str:
    actual_sha256 = _validate_file(target, expected_size, expected_sha256)
    if actual_sha256 is not None:
        return actual_sha256
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise RuntimeError(
            "Install experiments/pythia/requirements-sparsify.txt before downloading the "
            "released checkpoints."
        ) from error
    target.parent.mkdir(parents=True, exist_ok=True)
    downloaded = pathlib.Path(
        hf_hub_download(
            repo_id=spec.repository,
            revision=spec.revision,
            filename=source_path,
            local_dir=local_dir,
            force_download=target.exists(),
        )
    )
    if downloaded.resolve() != target.resolve():
        raise RuntimeError(f"Hugging Face stored {source_path} at unexpected path {downloaded}.")
    actual_sha256 = _validate_file(target, expected_size, expected_sha256)
    if actual_sha256 is None:
        raise RuntimeError(f"Downloaded file failed size or SHA-256 validation: {target}")
    return actual_sha256


def _alignment_filename(kind: str, left_seed: int, right_seed: int) -> str:
    if kind not in ("encoder", "decoder"):
        raise ValueError("kind must be 'encoder' or 'decoder'.")
    left_seed, right_seed = sorted((int(left_seed), int(right_seed)))
    if left_seed == right_seed:
        raise ValueError("Published alignments require two different seeds.")
    return f"indices_{kind}_k32-sae-mlp-32k-seed{left_seed}-seed{right_seed}.pkl"


def _alignment_size(left_seed: int, right_seed: int) -> int:
    return 6_292_693 if {left_seed, right_seed} == {1, 2} else 524_501


def _download_alignment(
    kind: str,
    left_seed: int,
    right_seed: int,
    artifact_dir: pathlib.Path,
    known_sha256: str | None,
) -> str:
    filename = _alignment_filename(kind, left_seed, right_seed)
    target = artifact_dir / "published-alignments" / filename
    expected_size = _alignment_size(left_seed, right_seed)
    actual_sha256 = _validate_file(target, expected_size, known_sha256)
    if actual_sha256 is not None:
        return actual_sha256
    target.parent.mkdir(parents=True, exist_ok=True)
    url = (
        "https://raw.githubusercontent.com/EleutherAI/sae_overlap/"
        f"{ANALYSIS_COMMIT}/alignment/{filename}"
    )
    partial = target.with_name(target.name + ".partial")
    with urllib.request.urlopen(url) as source, open(partial, "wb") as destination:
        while chunk := source.read(1024 * 1024):
            destination.write(chunk)
    actual_sha256 = _validate_file(partial, expected_size, known_sha256)
    if actual_sha256 is None:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded alignment failed validation: {filename}")
    os.replace(partial, target)
    return actual_sha256


def _read_existing_manifest(artifact_dir: pathlib.Path) -> dict:
    path = artifact_dir / "manifest.json"
    if not path.is_file():
        return {}
    with open(path) as file:
        return json.load(file)


def _checkpoint_manifest_entry(
    spec: ReleasedSAESpec,
    artifact_dir: pathlib.Path,
    verified: set[pathlib.Path],
) -> dict:
    files = {}
    for name, source_path, size, sha256 in (
        ("config", spec.config_source_path, spec.config_size, spec.config_sha256),
        ("weights", spec.weights_source_path, spec.weights_size, spec.weights_sha256),
    ):
        path = artifact_dir / "huggingface" / source_path
        files[name] = {
            "source_path": source_path,
            "path": str(path.relative_to(artifact_dir)),
            "size_bytes": size,
            "sha256": sha256,
            "downloaded": path.is_file() and path.stat().st_size == size,
            "verified": path in verified,
        }
    return {
        "seed": spec.seed,
        "repository": spec.repository,
        "revision": spec.revision,
        "hookpoint": HOOKPOINT,
        "files": files,
    }


def _alignment_manifest_entry(
    kind: str,
    left_seed: int,
    right_seed: int,
    artifact_dir: pathlib.Path,
    sha256: str | None,
) -> dict:
    filename = _alignment_filename(kind, left_seed, right_seed)
    path = artifact_dir / "published-alignments" / filename
    downloaded = path.is_file() and path.stat().st_size == _alignment_size(left_seed, right_seed)
    if downloaded and sha256 is not None:
        downloaded = _sha256(path) == sha256
    return {
        "kind": kind,
        "left_seed": left_seed,
        "right_seed": right_seed,
        "analysis_commit": ANALYSIS_COMMIT,
        "path": str(path.relative_to(artifact_dir)),
        "size_bytes": _alignment_size(left_seed, right_seed),
        "sha256": sha256,
        "downloaded": downloaded,
    }


def _write_manifest(
    artifact_dir: pathlib.Path,
    verified_checkpoints: set[pathlib.Path],
    verified_alignments: dict[tuple[str, int, int], str],
) -> dict:
    previous = _read_existing_manifest(artifact_dir)
    for checkpoint in previous.get("checkpoints", []):
        for item in checkpoint.get("files", {}).values():
            path = artifact_dir / item["path"]
            if (
                item.get("verified")
                and _validate_file(path, item["size_bytes"], item["sha256"]) is not None
            ):
                verified_checkpoints.add(path)
    previous_alignments = {
        (item["kind"], item["left_seed"], item["right_seed"]): item
        for item in previous.get("published_alignments", [])
    }
    alignments = []
    for left_seed, right_seed in combinations(RELEASED_SAE_SPECS, 2):
        for kind in ("encoder", "decoder"):
            key = (kind, left_seed, right_seed)
            sha256 = verified_alignments.get(key)
            if sha256 is None:
                sha256 = previous_alignments.get(key, {}).get("sha256")
            alignments.append(
                _alignment_manifest_entry(kind, left_seed, right_seed, artifact_dir, sha256)
            )
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    manifest = {
        "format_version": 1,
        "artifact": "SAE overlap paper released layer-6 checkpoints",
        "artifact_dir": str(artifact_dir),
        "created_utc": previous.get("created_utc", now),
        "updated_utc": now,
        "checkpoints": [
            _checkpoint_manifest_entry(spec, artifact_dir, verified_checkpoints)
            for spec in RELEASED_SAE_SPECS.values()
        ],
        "published_alignments": alignments,
        "tensor_schema": TENSOR_SCHEMA,
        "selection_note": (
            "Only the nine exact canonical paths listed here are used. The downloader "
            "does not discover or include *_wrong or other experimental variants."
        ),
    }
    path = artifact_dir / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
    os.replace(partial, path)
    return manifest


def download_released_saes(
    seeds=range(1, 10),
    artifact_dir: str | pathlib.Path = DEFAULT_ARTIFACT_DIR,
    include_alignments: bool = True,
) -> dict:
    """Download and validate explicitly selected canonical release artifacts."""
    selected = _validate_seeds(seeds)
    artifact_dir = _normalize_artifact_dir(artifact_dir)
    previous = _read_existing_manifest(artifact_dir)
    previous_alignment_sha256 = {
        (item["kind"], item["left_seed"], item["right_seed"]): item.get("sha256")
        for item in previous.get("published_alignments", [])
    }
    verified_checkpoints = set()
    verified_alignments = {}
    for seed in selected:
        spec = RELEASED_SAE_SPECS[seed]
        for source_path, size, sha256 in (
            (spec.config_source_path, spec.config_size, spec.config_sha256),
            (spec.weights_source_path, spec.weights_size, spec.weights_sha256),
        ):
            target = artifact_dir / "huggingface" / source_path
            _download_huggingface_file(
                spec,
                source_path,
                target,
                artifact_dir / "huggingface",
                size,
                sha256,
            )
            verified_checkpoints.add(target)
    if include_alignments:
        for left_seed, right_seed in combinations(sorted(selected), 2):
            for kind in ("encoder", "decoder"):
                key = (kind, left_seed, right_seed)
                known_sha256 = previous_alignment_sha256.get(key)
                if (left_seed, right_seed) == (1, 2):
                    known_sha256 = _SEED1_SEED2_ALIGNMENT_SHA256[kind]
                verified_alignments[key] = _download_alignment(
                    kind,
                    left_seed,
                    right_seed,
                    artifact_dir,
                    known_sha256,
                )
    return _write_manifest(artifact_dir, verified_checkpoints, verified_alignments)


def _validate_config(config: dict, path: pathlib.Path) -> None:
    expected = {
        "d_in": INPUT_DIM,
        "num_latents": NUM_LATENTS,
        "k": K_ACTIVE,
        "normalize_decoder": True,
    }
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(
                f"Released SAE config {field} is {config.get(field)!r}; "
                f"expected {value!r} in {path}."
            )
    if config.get("multi_topk", False):
        raise ValueError(f"Unexpected multi_topk release config in {path}.")
    if config.get("skip_connection", False):
        raise ValueError(f"Unexpected skip_connection release config in {path}.")


def _load_tensors(
    path: pathlib.Path,
    device: str | torch.device,
    dtype: torch.dtype | None,
) -> dict[str, torch.Tensor]:
    try:
        from safetensors import safe_open
    except ImportError as error:
        raise RuntimeError(
            "Install experiments/pythia/requirements-sparsify.txt before loading the "
            "released checkpoints."
        ) from error
    with safe_open(path, framework="pt", device="cpu") as file:
        keys = set(file.keys())
        if keys != set(TENSOR_SCHEMA):
            raise ValueError(f"Unexpected released SAE tensor keys in {path}: {sorted(keys)}.")
        tensors = {key: file.get_tensor(key) for key in TENSOR_SCHEMA}
    for key, tensor in tensors.items():
        expected_shape = tuple(TENSOR_SCHEMA[key]["shape"])
        if tensor.shape != expected_shape or tensor.dtype != torch.float32:
            raise ValueError(
                f"Unexpected {key} schema {tuple(tensor.shape)}, {tensor.dtype} in {path}."
            )
        tensors[key] = tensor.to(device=device, dtype=dtype or tensor.dtype)
    return tensors


def load_released_sae(
    seed: int,
    artifact_dir: str | pathlib.Path = DEFAULT_ARTIFACT_DIR,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> ReleasedSAE:
    """Load one already-downloaded checkpoint without any network access."""
    seed = _validate_seeds((seed,))[0]
    artifact_dir = _normalize_artifact_dir(artifact_dir)
    spec = RELEASED_SAE_SPECS[seed]
    config_path = artifact_dir / "huggingface" / spec.config_source_path
    weights_path = artifact_dir / "huggingface" / spec.weights_source_path
    missing = [path for path in (config_path, weights_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Released SAE artifacts are missing. Run "
            "`python -m experiments.pythia.released_saes` first. Missing: "
            + ", ".join(str(path) for path in missing)
        )
    for path, size, sha256 in (
        (config_path, spec.config_size, spec.config_sha256),
        (weights_path, spec.weights_size, spec.weights_sha256),
    ):
        if _validate_file(path, size, sha256) is None:
            raise ValueError(f"Released SAE artifact failed size or SHA-256 validation: {path}")
    with open(config_path) as file:
        config = json.load(file)
    _validate_config(config, config_path)
    tensors = _load_tensors(weights_path, device=device, dtype=dtype)
    return ReleasedSAE(
        seed=seed,
        encoder=tensors["encoder.weight"],
        encoder_bias=tensors["encoder.bias"],
        decoder=tensors["W_dec"],
        decoder_bias=tensors["b_dec"],
        config=config,
        provenance={
            "repository": spec.repository,
            "revision": spec.revision,
            "hookpoint": HOOKPOINT,
            "weights_sha256": spec.weights_sha256,
            "config_sha256": spec.config_sha256,
        },
        paths={"config": config_path, "weights": weights_path},
    )


def load_released_saes(
    seeds=range(1, 10),
    artifact_dir: str | pathlib.Path = DEFAULT_ARTIFACT_DIR,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> list[ReleasedSAE]:
    """Load selected checkpoints in the requested seed order, without downloads."""
    return [
        load_released_sae(
            seed,
            artifact_dir=artifact_dir,
            device=device,
            dtype=dtype,
        )
        for seed in _validate_seeds(seeds)
    ]


class _AlignmentReader(pickle.Unpickler):
    """Accept only integer-array reconstruction from the pinned NumPy assignments."""

    def find_class(self, module, name):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return (
                np._core.multiarray._reconstruct
                if hasattr(np, "_core")
                else np.core.multiarray._reconstruct
            )
        if module in ("numpy.core.numeric", "numpy._core.numeric") and name == "_frombuffer":
            return (
                np._core.numeric._frombuffer
                if hasattr(np, "_core")
                else np.core.numeric._frombuffer
            )
        if module == "numpy" and name in ("dtype", "ndarray"):
            return getattr(np, name)
        raise pickle.UnpicklingError(f"Unexpected object in NumPy assignment: {module}.{name}")


def load_published_alignment(
    kind: str,
    left_seed: int,
    right_seed: int,
    artifact_dir: str | pathlib.Path = DEFAULT_ARTIFACT_DIR,
) -> tuple[np.ndarray, np.ndarray]:
    """Load one authors' layer-6 Hungarian assignment without downloading it."""
    left_seed, right_seed = _validate_seeds((left_seed, right_seed))
    if left_seed >= right_seed:
        raise ValueError("Published alignments require left_seed < right_seed.")
    artifact_dir = _normalize_artifact_dir(artifact_dir)
    filename = _alignment_filename(kind, left_seed, right_seed)
    path = artifact_dir / "published-alignments" / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Published alignment is missing: {path}. Run the released SAE "
            "downloader with both seeds and alignments enabled."
        )
    manifest = _read_existing_manifest(artifact_dir)
    entry = next(
        (
            item
            for item in manifest.get("published_alignments", [])
            if (
                item.get("kind") == kind
                and item.get("left_seed") == left_seed
                and item.get("right_seed") == right_seed
            )
        ),
        None,
    )
    expected_sha256 = None if entry is None else entry.get("sha256")
    if expected_sha256 is None:
        raise ValueError(
            f"Published alignment SHA-256 is missing from "
            f"{artifact_dir / 'manifest.json'}; rerun the released SAE downloader."
        )
    if (
        _validate_file(
            path,
            _alignment_size(left_seed, right_seed),
            expected_sha256,
        )
        is None
    ):
        raise ValueError(f"Published alignment failed validation: {path}")
    # Pickle is used only for immutable, revision-pinned authors' files.
    with open(path, "rb") as file:
        payload = _AlignmentReader(file).load()
    if len(payload) > 6 and isinstance(payload[6], dict):
        rows, columns = payload[6][6]
    elif len(payload) == 1 and isinstance(payload[0], dict):
        rows, columns = payload[0][6]
    else:
        raise ValueError(f"Unexpected published alignment payload in {path}.")
    rows = np.asarray(rows, dtype=np.int64)
    columns = np.asarray(columns, dtype=np.int64)
    if rows.shape != (NUM_LATENTS,) or columns.shape != (NUM_LATENTS,):
        raise ValueError(f"Unexpected {kind} alignment shape in {path}.")
    if not np.array_equal(rows, np.arange(NUM_LATENTS)):
        raise ValueError(f"Unexpected {kind} alignment row ordering in {path}.")
    if not np.array_equal(np.sort(columns), np.arange(NUM_LATENTS)):
        raise ValueError(f"Invalid {kind} alignment target permutation in {path}.")
    return rows, columns


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download the nine canonical released SAE checkpoints and alignments."
    )
    parser.add_argument(
        "--artifact_dir",
        default=str(DEFAULT_ARTIFACT_DIR),
        help="Visible third-party artifact directory.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(range(1, 10)),
        help="Subset of canonical seeds to download (default: all nine).",
    )
    parser.add_argument("--no_alignments", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    manifest = download_released_saes(
        seeds=args.seeds,
        artifact_dir=args.artifact_dir,
        include_alignments=not args.no_alignments,
    )
    print(
        json.dumps(
            {
                "artifact_dir": manifest["artifact_dir"],
                "manifest": str(pathlib.Path(manifest["artifact_dir"]) / "manifest.json"),
                "downloaded_seeds": args.seeds,
                "alignments": not args.no_alignments,
            },
            indent=2,
        )
    )
    return manifest


if __name__ == "__main__":
    main()
