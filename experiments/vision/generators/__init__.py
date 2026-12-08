"""Dataset generators for controlled visual experiments."""

import json
from pathlib import Path

import numpy as np


SPLITS = ("trn", "vld", "tst")


def split_indices(
    n_samples: int,
    rng: np.random.Generator,
    vld_fraction: float,
    tst_fraction: float,
) -> dict[str, np.ndarray]:
    if not 0 <= vld_fraction < 1:
        raise ValueError("vld_fraction must be in [0, 1)")
    if not 0 <= tst_fraction < 1:
        raise ValueError("tst_fraction must be in [0, 1)")
    if vld_fraction + tst_fraction >= 1:
        raise ValueError("validation and test fractions leave no training data")

    indices = rng.permutation(n_samples)
    n_tst = int(round(n_samples * tst_fraction))
    n_vld = int(round(n_samples * vld_fraction))
    if n_tst + n_vld >= n_samples:
        raise ValueError("rounded split sizes leave no training examples")
    return {
        "tst": indices[:n_tst],
        "vld": indices[n_tst : n_tst + n_vld],
        "trn": indices[n_tst + n_vld :],
    }


def save_npy(path: Path, value: np.ndarray, dtype=None) -> None:
    if dtype is not None:
        value = value.astype(dtype)
    np.save(path, value)


def write_metadata(path: Path, metadata: dict) -> None:
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)
