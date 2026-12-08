import argparse
import json
import pathlib

import numpy as np
import torch

from experiments.pythia.spec import (
    ANALYSIS_COMMIT,
    BASE_SAE_REPOSITORY,
    BASE_SAE_REVISION,
    HOOKPOINT,
    INPUT_DIM,
    NUM_LATENTS,
    SEED2_SAE_REPOSITORY,
    SEED2_SAE_REVISION,
)
from experiments.pythia.released_saes import (
    DEFAULT_ARTIFACT_DIR,
    download_released_saes,
    load_published_alignment,
    load_released_sae,
)

PUBLISHED_SHARED_FRACTION = 0.4158935546875
PUBLISHED_ASSIGNMENT_AGREEMENT = 0.792938232421875
PUBLISHED_MEAN_DECODER_COSINE = 0.6770369
PUBLISHED_MEAN_ENCODER_COSINE = 0.59406924


def matched_cosines(
    left: torch.Tensor,
    right: torch.Tensor,
    rows: np.ndarray,
    columns: np.ndarray,
    normalize: bool,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Evaluate already-computed matches without materializing a K-by-K matrix."""
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("left and right must be compatible matrices.")
    if rows.shape != columns.shape:
        raise ValueError("rows and columns must have equal shapes.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    result = torch.empty(len(rows), dtype=torch.float32)
    for start in range(0, len(rows), chunk_size):
        stop = min(start + chunk_size, len(rows))
        row_indices = torch.from_numpy(rows[start:stop])
        column_indices = torch.from_numpy(columns[start:stop])
        left_chunk = left[row_indices].float()
        right_chunk = right[column_indices].float()
        if normalize:
            left_chunk = torch.nn.functional.normalize(left_chunk, dim=1)
            right_chunk = torch.nn.functional.normalize(right_chunk, dim=1)
        result[start:stop] = (left_chunk * right_chunk).sum(dim=1)
    return result.numpy()


def verify_released_checkpoints(
    artifact_dir: str | pathlib.Path,
    threshold: float,
) -> dict:
    artifact_dir = pathlib.Path(artifact_dir).expanduser().resolve()
    download_released_saes(seeds=(1, 2), artifact_dir=artifact_dir, include_alignments=True)
    base = load_released_sae(1, artifact_dir=artifact_dir)
    seed2 = load_released_sae(2, artifact_dir=artifact_dir)
    encoder_rows, encoder_columns = load_published_alignment(
        "encoder", 1, 2, artifact_dir=artifact_dir
    )
    decoder_rows, decoder_columns = load_published_alignment(
        "decoder", 1, 2, artifact_dir=artifact_dir
    )

    encoder_scores = matched_cosines(
        base.encoder,
        seed2.encoder,
        encoder_rows,
        encoder_columns,
        normalize=True,
    )
    base_decoder_norm_error = float((base.decoder.float().norm(dim=1) - 1).abs().max())
    seed2_decoder_norm_error = float((seed2.decoder.float().norm(dim=1) - 1).abs().max())
    # The authors' notebook uses the raw decoder dot product because training
    # projects every decoder row to unit norm.
    decoder_scores = matched_cosines(
        base.decoder,
        seed2.decoder,
        decoder_rows,
        decoder_columns,
        normalize=False,
    )

    assignment_agreement = encoder_columns == decoder_columns
    threshold_mask = (encoder_scores > threshold) & (decoder_scores > threshold)
    metrics = {
        "published_shared_fraction": float(threshold_mask.mean()),
        "decoder_only_shared_fraction": float((decoder_scores > threshold).mean()),
        "assignment_agreement_fraction": float(assignment_agreement.mean()),
        "strict_same_target_shared_fraction": float((threshold_mask & assignment_agreement).mean()),
        "mean_decoder_cosine": float(decoder_scores.mean()),
        "mean_encoder_cosine": float(encoder_scores.mean()),
        "threshold": float(threshold),
    }
    return {
        "provenance": {
            "analysis_commit": ANALYSIS_COMMIT,
            "base_repository": BASE_SAE_REPOSITORY,
            "base_revision": BASE_SAE_REVISION,
            "seed2_repository": SEED2_SAE_REPOSITORY,
            "seed2_revision": SEED2_SAE_REVISION,
            "hookpoint": HOOKPOINT,
        },
        "config": {
            "base": base.config,
            "seed2": seed2.config,
        },
        "checkpoint_validation": {
            "shape": [NUM_LATENTS, INPUT_DIM],
            "base_decoder_max_unit_norm_error": base_decoder_norm_error,
            "seed2_decoder_max_unit_norm_error": seed2_decoder_norm_error,
        },
        "metrics": metrics,
        "published_notebook_targets": {
            "published_shared_fraction": PUBLISHED_SHARED_FRACTION,
            "assignment_agreement_fraction": PUBLISHED_ASSIGNMENT_AGREEMENT,
            "mean_decoder_cosine": PUBLISHED_MEAN_DECODER_COSINE,
            "mean_encoder_cosine": PUBLISHED_MEAN_ENCODER_COSINE,
        },
        "metric_note": (
            "The published notebook's 0.4159 statistic intersects the encoder and "
            "decoder threshold masks from independent Hungarian assignments; it "
            "does not require both assignments to select the same target latent."
        ),
    }


def _check_published_metrics(result: dict, tolerance: float) -> None:
    metrics = result["metrics"]
    targets = result["published_notebook_targets"]
    for name, target in targets.items():
        if abs(metrics[name] - target) > tolerance:
            raise AssertionError(
                f"{name}={metrics[name]} differs from published {target} by more than {tolerance}."
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the paper's full-width layer-6 seed-1/seed-2 overlap "
            "numbers from pinned released checkpoints and alignments."
        )
    )
    parser.add_argument(
        "--artifact_dir",
        "--cache_dir",
        dest="artifact_dir",
        default=str(DEFAULT_ARTIFACT_DIR),
    )
    parser.add_argument("--output")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--verify_published", action="store_true")
    parser.add_argument("--tolerance", type=float, default=5e-6)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    result = verify_released_checkpoints(args.artifact_dir, args.threshold)
    if args.verify_published:
        _check_published_metrics(result, args.tolerance)
    if args.output:
        output = pathlib.Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as file:
            json.dump(result, file, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


if __name__ == "__main__":
    main()
