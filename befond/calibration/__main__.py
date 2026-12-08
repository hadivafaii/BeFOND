"""Calibrate a fixed SAE dictionary on activation vectors and export the model."""

import argparse
from pathlib import Path

import numpy as np

from befond.checkpoints import save_pretrained
from . import calibrate_dictionary
from .io import load_dictionary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dictionary", type=Path, help="Rows of atoms in a .npy, .npz, or .pt file")
    parser.add_argument("observations", type=Path, help="Training activations in a [samples, dim] .npy file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transpose", action="store_true")
    parser.add_argument("--prior-budget", type=float, required=True)
    parser.add_argument("--prior-floor", type=float, default=0.)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--inference-steps", type=int, default=10)
    parser.add_argument("--prior-steps", type=int, default=100)
    parser.add_argument("--prior-every", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=1.)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose a new or empty output directory.")
    atoms, bias, source = load_dictionary(args.dictionary, transpose=args.transpose)
    observations = np.load(args.observations, mmap_mode="r", allow_pickle=False)
    options = {k: v for k, v in vars(args).items()
               if k not in ("dictionary", "observations", "output", "transpose")}
    model = calibrate_dictionary(atoms, observations, bias=bias, **options)
    save_pretrained(model, args.output, metadata={"method": "fixed_direction_ngd",
                    "dictionary_sha256": source["sha256"], "training": options})


if __name__ == "__main__":
    main()
