import argparse
import json
from pathlib import Path

import numpy as np

from experiments.vision.generators import save_npy, split_indices, write_metadata


DATASET_MODES = {
    "ConvOR16": "or",
    "ConvSUM16": "sum",
    "ConvPOI16": "poi",
}
PREPROCESSING_CODES = ("raw", "max", "std", "pix", "zca")
PREPROCESSING_DESCRIPTIONS = {
    "raw": "Unprocessed generated pixels.",
    "max": "Divide by the training-set maximum.",
    "std": "Subtract the training-set global mean and divide by global std.",
    "pix": "Per-pixel train mean/std normalization.",
    "zca": "ZCA whitening fit on flattened training images.",
}


def generate_dataset(
    output: Path,
    dataset: str = "ConvOR16",
    seed: int = 42,
    n_keep: int = 100,
    n_pool: int = 500,
    vld_fraction: float = 0.1,
    tst_fraction: float = 0.1,
    amp_rate: float = None,
    zca_eps: float = 0.1,
    save_preview: bool = True,
):
    output = Path(output).expanduser()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is in use: {output}")
    if dataset not in DATASET_MODES:
        raise ValueError(f"dataset must be one of {tuple(DATASET_MODES)}")

    if not np.isfinite(zca_eps) or zca_eps <= 0:
        raise ValueError("zca_eps must be positive and finite")
    rng = np.random.default_rng(seed)
    mode = DATASET_MODES[dataset]
    x, s, w = generate(
        seed=seed,
        mode=mode,
        n_keep=n_keep,
        n_pool=n_pool,
        amp_rate=amp_rate,
    )
    latent_prior = _latent_prior_metadata(
        mode=mode,
        s=s,
        amp_rate=amp_rate,
    )
    splits = _split_data(
        x=x,
        s=s,
        rng=rng,
        vld_fraction=vld_fraction,
        tst_fraction=tst_fraction,
    )

    output.mkdir(parents=True, exist_ok=True)
    root_files = {}
    counts = {}
    for split, payload in splits.items():
        x_split, s_split = payload
        root_files[f"s_{split}"] = f"s_{split}.npy"
        save_npy(output / root_files[f"s_{split}"], s_split, dtype=np.float32)
        counts[split] = int(len(x_split))

    root_files["features"] = "features.npy"
    save_npy(output / root_files["features"], w, dtype=np.float32)

    variants = {}
    for code in PREPROCESSING_CODES:
        stats = _fit_preprocessing(
            x_trn=splits["trn"][0],
            code=code,
            zca_eps=zca_eps,
        )
        variant_dir = output / code
        variant_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        for split, payload in splits.items():
            x_split, _ = payload
            x_pre = _apply_preprocessing(x=x_split, code=code, stats=stats)
            files[f"x_{split}"] = f"x_{split}.npy"
            save_npy(variant_dir / files[f"x_{split}"], x_pre, dtype=np.float32)

        stats_file = None
        if stats:
            stats_file = "preprocessing.npz"
            np.savez_compressed(variant_dir / stats_file, **stats)

        variant_metadata = {
            "name": f"{dataset}-{code}",
            "base_dataset": dataset,
            "composition": _composition_mode(mode),
            "latent_prior": latent_prior,
            "preprocessing": code,
            "preprocessing_description": PREPROCESSING_DESCRIPTIONS[code],
            "preprocessing_stats": stats_file,
            "shape": list(x.shape[1:]),
            "latent_shape": list(s.shape[1:]),
            "feature_shape": list(w.shape),
            "dtype": "float32",
            "value_range": _value_range(variant_dir, files),
            "n_keep": int(n_keep),
            "n_pool": int(n_pool),
            "counts": counts,
            "seed": int(seed),
            "location_probability": float(1.0 / (s.shape[-2] * s.shape[-1])),
            "files": files,
            "root_files": root_files,
        }
        write_metadata(variant_dir / "metadata.json", variant_metadata)
        if save_preview:
            _save_preview(output=variant_dir, metadata=variant_metadata)
        variants[code] = {
            "path": code,
            "metadata": f"{code}/metadata.json",
            "value_range": variant_metadata["value_range"],
        }

    metadata = {
        "name": dataset,
        "composition": _composition_mode(mode),
        "latent_prior": latent_prior,
        "default_preprocessing": "raw",
        "preprocessing": variants,
        "shape": list(x.shape[1:]),
        "latent_shape": list(s.shape[1:]),
        "feature_shape": list(w.shape),
        "dtype": "float32",
        "n_keep": int(n_keep),
        "n_pool": int(n_pool),
        "counts": counts,
        "seed": int(seed),
        "location_probability": float(1.0 / (s.shape[-2] * s.shape[-1])),
        "files": root_files,
    }
    write_metadata(output / "metadata.json", metadata)
    return metadata


def _fit_preprocessing(
    x_trn: np.ndarray,
    code: str,
    zca_eps: float,
):
    if code == "raw":
        return {}
    if code == "max":
        scale = float(x_trn.max())
        return {"scale": np.array(scale if scale > 0 else 1.0, dtype=np.float32)}
    if code == "std":
        mean = float(x_trn.mean())
        std = float(x_trn.std())
        return {
            "mean": np.array(mean, dtype=np.float32),
            "std": np.array(std if std > 0 else 1.0, dtype=np.float32),
        }
    if code == "pix":
        mean = x_trn.mean(axis=0, keepdims=True)
        std = x_trn.std(axis=0, keepdims=True)
        std = np.where(std > 0, std, 1.0)
        return {
            "mean": mean.astype(np.float32),
            "std": std.astype(np.float32),
        }
    if code == "zca":
        x_flat = x_trn.reshape(len(x_trn), -1)
        mean = x_flat.mean(axis=0, keepdims=True)
        x_centered = x_flat - mean
        cov = np.einsum("ni,nj->ij", x_centered, x_centered, dtype=np.float64) / len(x_centered)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        whitener = np.einsum("ik,jk,k->ij", eigvecs, eigvecs, 1 / np.sqrt(eigvals + zca_eps))
        return {
            "mean": mean.astype(np.float32),
            "whitener": whitener.astype(np.float32),
            "eps": np.array(zca_eps, dtype=np.float32),
        }
    raise ValueError(f"Unknown preprocessing code: {code}")


def _apply_preprocessing(
    x: np.ndarray,
    code: str,
    stats: dict,
):
    if code == "raw":
        return x
    if code == "max":
        return x / float(stats["scale"])
    if code in {"std", "pix"}:
        return (x - stats["mean"]) / stats["std"]
    if code == "zca":
        x_flat = x.reshape(len(x), stats["mean"].size)
        x_flat = np.einsum("ni,ij->nj", x_flat - stats["mean"], stats["whitener"])
        return x_flat.reshape(x.shape)
    raise ValueError(f"Unknown preprocessing code: {code}")


def _value_range(variant_dir: Path, files: dict):
    vmin, vmax = np.inf, -np.inf
    for split in ("trn", "vld", "tst"):
        x = np.load(variant_dir / files[f"x_{split}"])
        if not x.size:
            continue
        vmin = min(vmin, float(x.min()))
        vmax = max(vmax, float(x.max()))
    return [vmin, vmax]


def generate(
    seed: int = 42,
    mode: str = "or",
    n_keep: int = 100,
    n_pool: int = 500,
    image_size: int = 16,
    min_features: int = 3,
    amp_rate: float = None,
):
    if not 1 <= n_keep <= n_pool:
        raise ValueError("need 1 <= n_keep <= n_pool")
    if mode not in {"or", "sum", "poi"}:
        raise ValueError("mode must be 'or', 'sum', or 'poi'")

    w = make_features()
    _, n_feat, feat_height, feat_width = w.shape
    s_height = image_size - feat_height + 1
    s_width = image_size - feat_width + 1
    if s_height < 1 or s_width < 1:
        raise ValueError("image_size must be at least as large as the features")

    rng = np.random.default_rng(seed)
    location_probability = 1.0 / (s_height * s_width)
    if mode == "poi":
        amp_rate = 5.0 if amp_rate is None else float(amp_rate)
        if amp_rate <= 0:
            raise ValueError("amp_rate must be positive")
        present = rng.binomial(
            n=1,
            p=location_probability,
            size=(n_pool, n_feat, s_height, s_width),
        ).astype(np.float32)
        amplitude = rng.poisson(
            lam=amp_rate,
            size=(n_pool, n_feat, s_height, s_width),
        ).astype(np.float32)
        s = present * amplitude
    else:
        s = rng.binomial(
            n=1,
            p=location_probability,
            size=(n_pool, n_feat, s_height, s_width),
        ).astype(np.float32)

    x = compose_layer(s, w, mode=_composition_mode(mode))
    valid = (s > 0).sum((1, 2, 3)) >= min_features
    if int(valid.sum()) < n_keep:
        raise RuntimeError(f"Only {int(valid.sum())} valid images; increase n_pool.")
    return x[valid][:n_keep], s[valid][:n_keep], w


def _composition_mode(mode: str):
    return "sum" if mode == "poi" else mode


def _latent_prior_metadata(
    mode: str,
    s: np.ndarray,
    amp_rate: float = None,
):
    location_probability = float(1.0 / (s.shape[-2] * s.shape[-1]))
    if mode == "poi":
        rate = 5.0 if amp_rate is None else float(amp_rate)
        return {
            "name": "sparse_poisson",
            "placement": "bernoulli",
            "placement_probability": location_probability,
            "amplitude": "poisson",
            "amplitude_rate": rate,
            "default_amplitude_rate": 5.0,
        }
    return {
        "name": "bernoulli",
        "p": location_probability,
    }


def make_features():
    w = np.zeros((1, 4, 5, 5), dtype=np.float32)
    w[0, 0, 0, :] = 1
    w[0, 0, :, 0] = 1
    w[0, 0, :, 4] = 1
    w[0, 0, 4, :] = 1
    w[0, 1, 2, :] = 1
    w[0, 1, :, 2] = 1
    w[0, 2] = np.array(
        [
            [0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 0, 1, 0],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ],
        dtype=np.float32,
    )
    w[0, 3] = np.array(
        [
            [0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0],
            [1, 0, 0, 0, 1],
            [0, 1, 0, 1, 0],
            [0, 0, 1, 0, 0],
        ],
        dtype=np.float32,
    )
    return w


def compose_layer(
    s: np.ndarray,
    w: np.ndarray,
    mode: str = "or",
):
    n_samples, n_feat, s_height, s_width = s.shape
    n_chan, w_feat, feat_height, feat_width = w.shape
    if n_feat != w_feat:
        raise ValueError("feature dimension mismatch")

    x = np.zeros(
        (n_samples, n_chan, s_height + feat_height - 1, s_width + feat_width - 1),
        dtype=np.float32,
    )
    for row in range(s_height):
        for col in range(s_width):
            active = s[:, :, row, col]
            if not np.any(active):
                continue
            update = np.einsum("nf,cfhw->nchw", active, w)
            x[:, :, row : row + feat_height, col : col + feat_width] += update
    if mode == "or":
        x = (x > 0).astype(np.float32)
    elif mode != "sum":
        raise ValueError("mode must be 'or' or 'sum'")
    return x


def _split_data(
    x: np.ndarray,
    s: np.ndarray,
    rng: np.random.Generator,
    vld_fraction: float,
    tst_fraction: float,
):
    if not 0 <= vld_fraction < 1:
        raise ValueError("vld_fraction must be in [0, 1)")
    if not 0 <= tst_fraction < 1:
        raise ValueError("tst_fraction must be in [0, 1)")
    if vld_fraction + tst_fraction >= 1:
        raise ValueError("validation and test fractions leave no training data")

    split_idxs = split_indices(
        n_samples=len(x),
        rng=rng,
        vld_fraction=vld_fraction,
        tst_fraction=tst_fraction,
    )
    return {split: (x[idx], s[idx]) for split, idx in split_idxs.items()}


def _save_preview(
    output: Path,
    metadata: dict,
    n_examples: int = 16,
):
    from matplotlib import pyplot as plt

    x = np.load(output / metadata["files"]["x_trn"])
    n_examples = min(n_examples, len(x))
    ncols = min(8, n_examples)
    nrows = int(np.ceil(n_examples / ncols))
    fig, axes = plt.subplots(
        squeeze=False,
        nrows=nrows,
        ncols=ncols,
        figsize=(1.15 * ncols, 1.15 * nrows),
        layout="constrained",
    )
    vmin = float(x.min())
    vmax = float(x.max())
    if vmin == vmax:
        vmax = vmin + 1.0
    for i, ax in enumerate(axes.flat):
        if i < n_examples:
            ax.imshow(x[i, 0], cmap="Greys_r", vmin=vmin, vmax=vmax)
        ax.set_axis_off()
    fig.savefig(output / "preview.pdf")
    plt.close(fig)


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate ConvOR16, ConvSUM16, or ConvPOI16 datasets."
    )
    parser.add_argument("--dataset", choices=tuple(DATASET_MODES), default="ConvOR16")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_keep", type=int, default=100)
    parser.add_argument("--n_pool", type=int, default=500)
    parser.add_argument("--vld_fraction", type=float, default=0.1)
    parser.add_argument("--tst_fraction", type=float, default=0.1)
    parser.add_argument("--amp_rate", type=float, default=None)
    parser.add_argument("--zca_eps", type=float, default=0.1)
    parser.add_argument("--no_preview", action="store_true")
    return parser.parse_args()


def main():
    args = _parse_args()
    output = args.output
    if output is None:
        output = Path("data/vision") / args.dataset
    metadata = generate_dataset(
        output=output.expanduser(),
        dataset=args.dataset,
        seed=args.seed,
        n_keep=args.n_keep,
        n_pool=args.n_pool,
        vld_fraction=args.vld_fraction,
        tst_fraction=args.tst_fraction,
        amp_rate=args.amp_rate,
        zca_eps=args.zca_eps,
        save_preview=not args.no_preview,
    )
    print(
        json.dumps(
            {
                "output": str(output.expanduser()),
                "name": metadata["name"],
                "counts": metadata["counts"],
                "preprocessing": metadata["preprocessing"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
