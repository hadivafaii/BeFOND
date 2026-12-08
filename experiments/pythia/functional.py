"""Activation sampling and functional comparisons of feature runs."""

import hashlib
import json
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from experiments.pythia.spec import (
    CONTEXT_LENGTH,
    DATASET_REVISION,
    DATASET_SHARD,
    DEFAULT_HELDOUT_TOKEN_DATA_PATH,
    HELDOUT_EXAMPLES,
    HELDOUT_START_EXAMPLE,
    K_ACTIVE,
)

from .adapters import FeatureRun
from .geometry import PairwiseFeatureAnalysis, _norms


@dataclass(frozen=True)
class ActivationSample:
    values: torch.Tensor
    token_indices: np.ndarray
    provenance: Mapping


def load_heldout_activations(
    path: str | pathlib.Path = DEFAULT_HELDOUT_TOKEN_DATA_PATH,
    n_samples: int = 512,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> ActivationSample:
    """Extract a deterministic sample after the released SAEs' training prefix."""
    from experiments.pythia.data import PythiaActivationSource
    from experiments.pythia.provenance import sha256_file

    path = pathlib.Path(path).expanduser().resolve()
    manifest_path = path.with_name(path.name + ".manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Held-out token manifest is missing: {manifest_path}")
    with open(manifest_path) as file:
        manifest = json.load(file)
    expected = {
        "context_length": CONTEXT_LENGTH,
        "start_example": HELDOUT_START_EXAMPLE,
        "source_repository_revision": DATASET_REVISION,
        "source_shard": DATASET_SHARD,
    }
    if path == pathlib.Path(DEFAULT_HELDOUT_TOKEN_DATA_PATH).resolve():
        expected["max_examples"] = HELDOUT_EXAMPLES
    max_examples = int(manifest.get("max_examples", 0))
    expected["size_bytes"] = 2 * CONTEXT_LENGTH * max_examples
    mismatches = {
        key: (manifest.get(key), value)
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if max_examples <= 0 or mismatches:
        raise ValueError(f"Held-out manifest fields do not match the pinned corpus: {mismatches}")
    actual_sha256 = sha256_file(path)
    if manifest.get("sha256") != actual_sha256:
        raise ValueError(
            f"Held-out token SHA-256 is {actual_sha256}; manifest records "
            f"{manifest.get('sha256')!r}."
        )
    source = PythiaActivationSource(
        path=path,
        device=device,
        max_examples=max_examples,
    )
    n_samples = int(n_samples)
    if not 0 < n_samples <= source.num_tokens:
        raise ValueError(f"n_samples must be in [1, {source.num_tokens}], got {n_samples}.")
    indices = np.sort(
        np.random.default_rng(seed).choice(source.num_tokens, size=n_samples, replace=False)
    )
    parts = []
    for context_index in np.unique(indices // source.context_length):
        context_start = int(context_index) * source.context_length
        positions = indices[indices // source.context_length == context_index]
        context = source.read(context_start, source.context_length).flatten(start_dim=1)
        local_indices = torch.as_tensor(
            positions - context_start,
            device=context.device,
            dtype=torch.long,
        )
        parts.append(context.index_select(0, local_indices))
    values = torch.cat(parts)
    indices_sha256 = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
    return ActivationSample(
        values=values,
        token_indices=indices,
        provenance={
            "path": str(path),
            "manifest": manifest,
            "sample_seed": int(seed),
            "sample_size": n_samples,
            "token_indices_sha256": indices_sha256,
        },
    )


class _FunctionalAccumulator:
    def __init__(self, n_features):
        self.n_examples = 0
        self.squared_error = 0.0
        self.l0 = 0.0
        self.effective_l0 = 0.0
        self.topk_mass_fraction = 0.0
        self.topk_energy_fraction = 0.0
        self.code_sum = np.zeros(n_features, dtype=np.float64)
        self.code_square_sum = np.zeros(n_features, dtype=np.float64)
        self.active_count = np.zeros(n_features, dtype=np.int64)
        self.posterior_variance_sum = None

    def update(self, x, inference, topk, activation_threshold):
        codes = inference.codes.detach().float()
        reconstruction = inference.reconstruction.detach().float()
        x = x.to(device=reconstruction.device, dtype=reconstruction.dtype)
        if x.ndim > 2:
            x = x.flatten(start_dim=1)
        if reconstruction.shape != x.shape:
            raise ValueError(
                f"Reconstruction shape {tuple(reconstruction.shape)} does not match "
                f"input shape {tuple(x.shape)}."
            )
        if codes.ndim != 2 or codes.shape[0] != len(x):
            raise ValueError("Feature codes must have shape [batch, features].")
        absolute = codes.abs()
        energy = absolute.square()
        selected = absolute.topk(min(topk, codes.shape[1]), dim=1).values
        self.n_examples += len(x)
        self.squared_error += float((x - reconstruction).square().sum().cpu())
        self.l0 += float((absolute > activation_threshold).sum().cpu())
        self.effective_l0 += float(
            (
                absolute.sum(dim=1).square()
                / energy.sum(dim=1).clamp_min(torch.finfo(energy.dtype).eps)
            )
            .sum()
            .cpu()
        )
        self.topk_mass_fraction += float(
            (selected.sum(dim=1) / absolute.sum(dim=1).clamp_min(torch.finfo(absolute.dtype).eps))
            .sum()
            .cpu()
        )
        self.topk_energy_fraction += float(
            (
                selected.square().sum(dim=1)
                / energy.sum(dim=1).clamp_min(torch.finfo(energy.dtype).eps)
            )
            .sum()
            .cpu()
        )
        self.code_sum += codes.sum(dim=0).double().cpu().numpy()
        self.code_square_sum += codes.square().sum(dim=0).double().cpu().numpy()
        self.active_count += (absolute > activation_threshold).sum(dim=0).cpu().numpy()
        if inference.posterior_variance is not None:
            variance = inference.posterior_variance.detach().float()
            if self.posterior_variance_sum is None:
                self.posterior_variance_sum = np.zeros(codes.shape[1], dtype=np.float64)
            self.posterior_variance_sum += variance.sum(dim=0).double().cpu().numpy()


@dataclass(frozen=True)
class FunctionalFeatureAnalysis:
    summary: pd.DataFrame
    feature_tables: Mapping[str, pd.DataFrame]
    activation_provenance: Mapping

    @property
    def final_summary(self):
        indices = self.summary.groupby("run")["inference_step"].idxmax()
        return self.summary.loc[indices].reset_index(drop=True)

    def feature_runs(self, runs: Sequence[FeatureRun]):
        return [
            run.with_feature_statistics(
                activity=self.feature_tables[run.name]["activity"].to_numpy(),
                importance=self.feature_tables[run.name]["importance"].to_numpy(),
            )
            for run in runs
        ]


def _input_total_variance(activations):
    x = torch.as_tensor(activations).detach().double().cpu()
    if x.ndim > 2:
        x = x.flatten(start_dim=1)
    centered = x - x.mean(dim=0, keepdim=True)
    return float(centered.square().sum()), int(x.shape[1])


@torch.no_grad()
def analyze_functional_runs(
    runs: Sequence[FeatureRun],
    activations: ActivationSample | torch.Tensor,
    batch_size: int = 128,
    fond_steps: Sequence[int] = (1, 2, 5, 10, 25, 50, 100),
    topk: int = K_ACTIVE,
    activation_threshold: float = 0.0,
) -> FunctionalFeatureAnalysis:
    """Score all models on exactly the same activation sample, in bounded batches."""
    if isinstance(activations, ActivationSample):
        provenance = activations.provenance
        values = activations.values
    else:
        provenance = {}
        values = torch.as_tensor(activations)
    if values.ndim != 2:
        raise ValueError("activations must have shape [examples, input_dim].")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not runs or any(run.infer is None for run in runs):
        raise ValueError("Every FeatureRun must provide an inference function.")
    total_variance, input_dim = _input_total_variance(values)
    if total_variance <= 0:
        raise ValueError("Functional analysis requires non-constant activations.")
    rows = []
    feature_tables = {}
    for run in runs:
        steps = tuple(int(step) for step in fond_steps) if run.family == "FOND" else None
        accumulators = {}
        for start in range(0, len(values), batch_size):
            batch = values[start : start + batch_size]
            for step, inference in run.infer(batch, steps).items():
                accumulator = accumulators.setdefault(
                    int(step), _FunctionalAccumulator(run.n_features)
                )
                accumulator.update(
                    batch,
                    inference,
                    topk=topk,
                    activation_threshold=activation_threshold,
                )
        decoder_norm_sq = np.square(_norms(run))
        for step, accumulator in sorted(accumulators.items()):
            n = accumulator.n_examples
            fvu = accumulator.squared_error / total_variance
            rows.append(
                {
                    "run": run.name,
                    "family": run.family,
                    "inference_step": step,
                    "n_examples": n,
                    "mse": accumulator.squared_error / (n * input_dim),
                    "fvu": fvu,
                    "r2": 1.0 - fvu,
                    "mean_l0": accumulator.l0 / n,
                    "mean_effective_l0": accumulator.effective_l0 / n,
                    f"top_{topk}_mass_fraction": accumulator.topk_mass_fraction / n,
                    f"top_{topk}_energy_fraction": accumulator.topk_energy_fraction / n,
                    "observed_dead_fraction": float(np.mean(accumulator.active_count == 0)),
                }
            )
        final = accumulators[max(accumulators)]
        mean_code = final.code_sum / final.n_examples
        second_moment = final.code_square_sum / final.n_examples
        feature_table = pd.DataFrame(
            {
                "feature_index": np.arange(run.n_features),
                "activity": final.active_count / final.n_examples,
                "mean_code": mean_code,
                "second_moment": second_moment,
                "decoder_norm": np.sqrt(decoder_norm_sq),
                "importance": second_moment * decoder_norm_sq,
            }
        )
        if final.posterior_variance_sum is not None:
            mean_variance = final.posterior_variance_sum / final.n_examples
            feature_table["posterior_variance"] = mean_variance
            feature_table["posterior_variance_contribution"] = mean_variance * decoder_norm_sq
        feature_tables[run.name] = feature_table
    return FunctionalFeatureAnalysis(
        summary=pd.DataFrame(rows),
        feature_tables=feature_tables,
        activation_provenance=dict(provenance),
    )


def mutual_matches(pair: PairwiseFeatureAnalysis, threshold: float | None = None):
    table = pair.left_to_right
    mask = table["mutual"].to_numpy(copy=True)
    if threshold is not None:
        mask &= table["maximum_cosine"].to_numpy() >= threshold
    return pd.DataFrame(
        {
            "left_index": table.loc[mask, "source_index"].to_numpy(),
            "right_index": table.loc[mask, "target_index"].to_numpy(),
            "decoder_cosine": table.loc[mask, "maximum_cosine"].to_numpy(),
        }
    )


@dataclass(frozen=True)
class MatchedCodeAnalysis:
    summary: pd.Series
    matches: pd.DataFrame


def _final_inference(run, batch, fond_steps):
    results = run.infer(
        batch,
        (fond_steps,) if run.family == "FOND" else None,
    )
    return results[max(results)]


@torch.no_grad()
def analyze_matched_codes(
    left: FeatureRun,
    right: FeatureRun,
    matches: pd.DataFrame,
    activations: ActivationSample | torch.Tensor,
    batch_size: int = 128,
    fond_steps: int = 100,
    min_active_examples: int = 1,
) -> MatchedCodeAnalysis:
    """Compare matched feature codes on common inputs without retaining all K codes."""
    values = (
        activations.values
        if isinstance(activations, ActivationSample)
        else torch.as_tensor(activations)
    )
    left_indices = matches["left_index"].to_numpy(dtype=np.int64, copy=True)
    right_indices = matches["right_index"].to_numpy(dtype=np.int64, copy=True)
    if len(left_indices) == 0 or len(left_indices) != len(right_indices):
        raise ValueError("matches must contain equally sized, non-empty index columns.")
    min_active_examples = int(min_active_examples)
    if min_active_examples < 1:
        raise ValueError("min_active_examples must be positive.")
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    moments = np.zeros((5, len(left_indices)), dtype=np.float64)
    active = np.zeros((2, len(left_indices)), dtype=np.int64)
    n_examples = 0
    for start in range(0, len(values), batch_size):
        batch = values[start : start + batch_size]
        left_output = _final_inference(left, batch, fond_steps)
        right_output = _final_inference(right, batch, fond_steps)
        left_index = torch.as_tensor(
            left_indices, device=left_output.codes.device, dtype=torch.long
        )
        right_index = torch.as_tensor(
            right_indices, device=right_output.codes.device, dtype=torch.long
        )
        statistics_device = left_output.codes.device
        left_code = left_output.codes.index_select(1, left_index).to(dtype=torch.float64)
        right_code = right_output.codes.index_select(1, right_index).to(
            device=statistics_device, dtype=torch.float64
        )
        moments += (
            torch.stack(
                (
                    left_code.sum(dim=0),
                    right_code.sum(dim=0),
                    left_code.square().sum(dim=0),
                    right_code.square().sum(dim=0),
                    (left_code * right_code).sum(dim=0),
                )
            )
            .cpu()
            .numpy()
        )
        active += (
            torch.stack(
                (
                    (left_code != 0).sum(dim=0),
                    (right_code != 0).sum(dim=0),
                )
            )
            .cpu()
            .numpy()
        )
        n_examples += len(batch)
    left_sum, right_sum, left_square, right_square, dot = moments
    norm = np.sqrt(left_square * right_square)
    cosine = np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0)
    cosine = np.clip(cosine, -1.0, 1.0)
    left_centered_square = np.maximum(left_square - np.square(left_sum) / n_examples, 0.0)
    right_centered_square = np.maximum(right_square - np.square(right_sum) / n_examples, 0.0)
    centered_norm = np.sqrt(left_centered_square * right_centered_square)
    centered_dot = dot - left_sum * right_sum / n_examples
    pearson = np.divide(
        centered_dot,
        centered_norm,
        out=np.full_like(centered_dot, np.nan),
        where=centered_norm > 0,
    )
    pearson = np.clip(pearson, -1.0, 1.0)
    left_active, right_active = active
    valid_activity = (left_active >= min_active_examples) & (right_active >= min_active_examples)
    result = matches.reset_index(drop=True).copy()
    result["code_cosine"] = cosine
    result["code_pearson"] = pearson
    result["left_active_examples"] = left_active
    result["right_active_examples"] = right_active
    result["valid_for_correlation"] = valid_activity
    valid_cosine = valid_activity & np.isfinite(result["code_cosine"])
    valid_pearson = valid_activity & np.isfinite(result["code_pearson"])
    summary = pd.Series(
        {
            "left": left.name,
            "right": right.name,
            "n_matches": len(result),
            "n_valid_matches": int(valid_activity.sum()),
            "n_examples": len(values),
            "min_active_examples": min_active_examples,
            "left_inference_steps": int(fond_steps) if left.family == "FOND" else 0,
            "right_inference_steps": int(fond_steps) if right.family == "FOND" else 0,
            "mean_code_cosine": float(result.loc[valid_cosine, "code_cosine"].mean()),
            "median_code_cosine": float(result.loc[valid_cosine, "code_cosine"].median()),
            "mean_code_pearson": float(result.loc[valid_pearson, "code_pearson"].mean()),
            "median_code_pearson": float(result.loc[valid_pearson, "code_pearson"].median()),
        }
    )
    return MatchedCodeAnalysis(summary=summary, matches=result)
