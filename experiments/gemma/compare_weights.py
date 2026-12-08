"""Compare a retrained Gemma checkpoint with the same archived width, seed and update."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from befond.data.files import sha256_file
from .archive import fetch_reference


def tensor_errors(actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError("The retrained and reference tensor shapes or dtypes differ.")
    # Both files use public parameter coordinates. Reduce in FP64 in bounded chunks
    # so the comparison also works on the wider Gemma dictionaries.
    exact, maximum, difference_sq, reference_sq = True, 0.0, 0.0, 0.0
    for a, r in zip(actual.split(64), reference.split(64), strict=True):
        exact &= torch.equal(a.contiguous().view(torch.uint8), r.contiguous().view(torch.uint8))
        r = r.double()
        diff = a.double() - r
        if not torch.isfinite(diff).all():
            raise ValueError("A checkpoint contains a nonfinite weight.")
        maximum = max(maximum, diff.abs().max().item())
        difference_sq += diff.square().sum().item()
        reference_sq += r.square().sum().item()
    relative = (difference_sq / reference_sq) ** 0.5 if reference_sq else None
    return dict(bitwise_equal=exact, max_abs_error=maximum, relative_l2=relative)


def compare_checkpoint(path):
    payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    width, seed = (payload["model_config"][key] for key in ("num_latents", "seed"))
    step = payload["step"]
    with TemporaryDirectory() as scratch:
        bundle = fetch_reference(width, seed, step, Path(scratch) / "reference")
        reference = torch.load(bundle / "model.pt", weights_only=True, map_location="cpu", mmap=True)
        source = json.loads((bundle / "source.json").read_text())
        actual = payload["model"]
        if actual.keys() != reference.keys():
            raise ValueError("The retrained and reference parameter names differ.")
        errors = {key: tensor_errors(value, reference[key]) for key, value in actual.items()}
    return dict(width=width, seed=seed, step=step, archive_revision=source["revision"],
                archive_sha256=source["checkpoint_sha256"], replay_sha256=sha256_file(path),
                bitwise_equal=all(row["bitwise_equal"] for row in errors.values()), tensors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="+", help="Native retained checkpoint files")
    args = parser.parse_args()
    print(json.dumps([compare_checkpoint(path) for path in args.checkpoint], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
