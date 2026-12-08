"""Scalable, model-neutral feature-dictionary geometry analysis.

The published-overlap API here evaluates normalized feature directions.  The
standalone ``verify_published_overlap`` command intentionally remains separate:
it reproduces the authors' raw decoder-dot-product convention and strict
threshold semantics exactly.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from .adapters import ZERO_NORM_EPS, FeatureRun, _feature_matrix

DEFAULT_THRESHOLD = 0.7
REFERENCE_REDUNDANCY_THRESHOLDS = (0.7, 0.9, 0.95, 0.99)
MAX_SIMILARITY_ELEMENTS = 16_777_216


def _analysis_device(device, *matrices):
    if device is not None:
        return torch.device(device)
    for matrix in matrices:
        if matrix.device.type == "cuda":
            return matrix.device
    return torch.device("cpu")


def _normalized(matrix, device):
    matrix = matrix.to(device=device, dtype=torch.float32)
    norms = torch.linalg.vector_norm(matrix, dim=1, keepdim=True)
    return torch.where(norms > ZERO_NORM_EPS, matrix / norms.clamp_min(ZERO_NORM_EPS), 0)


@dataclass(frozen=True)
class NearestNeighbors:
    indices: np.ndarray
    cosines: np.ndarray

    @property
    def best_indices(self):
        return self.indices[:, 0]

    @property
    def best_cosines(self):
        return self.cosines[:, 0]

    @property
    def second_cosines(self):
        return self.cosines[:, 1]

    @property
    def margins(self):
        return self.best_cosines - self.second_cosines


@torch.no_grad()
def chunked_top2_cosine(
    source,
    target,
    chunk_size: int = 512,
    device: str | torch.device | None = None,
    exclude_diagonal: bool = False,
) -> NearestNeighbors:
    """Find exact top-two signed cosines with a roughly 64 MiB score buffer."""
    source = _feature_matrix(source, "source")
    target = _feature_matrix(target, "target")
    if source.shape[1] != target.shape[1]:
        raise ValueError("source and target decoder dimensions must match")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if exclude_diagonal and source.shape[0] != target.shape[0]:
        raise ValueError("exclude_diagonal requires equal dictionary widths")
    available = target.shape[0] - int(exclude_diagonal)
    if available < 2:
        raise ValueError("at least two eligible target features are required")

    device = _analysis_device(device, source, target)
    source = _normalized(source, device)
    target = _normalized(target, device)
    rows_per_chunk = min(
        chunk_size,
        max(1, MAX_SIMILARITY_ELEMENTS // len(target)),
    )
    all_indices = []
    all_cosines = []
    for start in range(0, len(source), rows_per_chunk):
        stop = min(start + rows_per_chunk, len(source))
        cosines = source[start:stop] @ target.T
        if exclude_diagonal:
            rows = torch.arange(stop - start, device=device)
            columns = torch.arange(start, stop, device=device)
            cosines[rows, columns] = -torch.inf
        values, indices = torch.topk(cosines, k=2, dim=1, largest=True, sorted=True)
        all_indices.append(indices.cpu())
        all_cosines.append(values.clamp(-1.0, 1.0).cpu())
    return NearestNeighbors(
        indices=torch.cat(all_indices).numpy().astype(np.int64, copy=False),
        cosines=torch.cat(all_cosines).numpy().astype(np.float64, copy=False),
    )


def _norms(run):
    return (
        torch.linalg.vector_norm(run.decoder.detach().to(dtype=torch.float32), dim=1).cpu().numpy()
    )


def _mutual_mask(forward, reverse):
    return reverse.best_indices[forward.best_indices] == np.arange(len(forward.best_indices))


def _spearman(left, right):
    if left is None or len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return np.nan
    return float(spearmanr(left, right).statistic)


def _weighted_mean(values, weights):
    if weights is None or np.sum(weights) <= 0:
        return np.nan
    return float(np.average(values, weights=weights))


def _direction_table(source, target, nearest, reverse, threshold):
    mutual = _mutual_mask(nearest, reverse)
    source_norms = _norms(source)
    target_norms = _norms(target)
    table = pd.DataFrame(
        {
            "source_index": np.arange(source.n_features),
            "target_index": nearest.best_indices,
            "maximum_cosine": nearest.best_cosines,
            "second_cosine": nearest.second_cosines,
            "margin": nearest.margins,
            "mutual": mutual,
            "above_threshold": nearest.best_cosines >= threshold,
            "source_norm": source_norms,
            "target_norm": target_norms[nearest.best_indices],
        }
    )
    if source.activity is not None:
        table["source_activity"] = source.activity
    if source.importance is not None:
        table["source_importance"] = source.importance
    return table


def _direction_summary(source, target, table, threshold):
    cosines = table["maximum_cosine"].to_numpy()
    mutual = table["mutual"].to_numpy()
    above = cosines >= threshold
    counts = np.bincount(table["target_index"].to_numpy(), minlength=target.n_features)
    selected_counts = counts[counts > 0]
    probabilities = selected_counts / selected_counts.sum()
    effective_targets = float(np.exp(-np.sum(probabilities * np.log(probabilities))))
    importance = source.importance
    summary = {
        "source": source.name,
        "target": target.name,
        "source_family": source.family,
        "target_family": target.family,
        "n_source": source.n_features,
        "n_target": target.n_features,
        "threshold": threshold,
        "mean_maximum_cosine": float(np.mean(cosines)),
        "median_maximum_cosine": float(np.median(cosines)),
        "fraction_above_threshold": float(np.mean(above)),
        "mean_margin": float(table["margin"].mean()),
        "median_margin": float(table["margin"].median()),
        "mutual_nearest_fraction": float(np.mean(mutual)),
        "mutual_above_threshold_fraction": float(np.mean(mutual & above)),
        "mean_cosine_among_mutual": (float(np.mean(cosines[mutual])) if np.any(mutual) else np.nan),
        "unique_target_fraction": float(len(selected_counts) / target.n_features),
        "mean_selected_target_fan_in": float(np.mean(selected_counts)),
        "p95_selected_target_fan_in": float(np.quantile(selected_counts, 0.95)),
        "maximum_target_fan_in": int(np.max(selected_counts)),
        "effective_target_fraction": effective_targets / target.n_features,
        "importance_weighted_mean_cosine": _weighted_mean(cosines, importance),
        "importance_weighted_fraction_above_threshold": _weighted_mean(above, importance),
        "importance_weighted_mutual_fraction": _weighted_mean(mutual, importance),
        "activity_alignment_spearman": _spearman(source.activity, cosines),
        "importance_alignment_spearman": _spearman(importance, cosines),
    }
    for value in REFERENCE_REDUNDANCY_THRESHOLDS:
        summary[f"fraction_above_{value:g}"] = float(np.mean(cosines >= value))
        summary[f"mutual_above_{value:g}_fraction"] = float(np.mean(mutual & (cosines >= value)))
    return pd.Series(summary)


@dataclass(frozen=True)
class PairwiseFeatureAnalysis:
    left: FeatureRun
    right: FeatureRun
    summary: pd.DataFrame
    left_to_right: pd.DataFrame
    right_to_left: pd.DataFrame


def analyze_feature_pair(
    left: FeatureRun,
    right: FeatureRun,
    threshold: float = DEFAULT_THRESHOLD,
    chunk_size: int = 512,
    device: str | torch.device | None = None,
) -> PairwiseFeatureAnalysis:
    """Analyze decoder alignment in both directions for one model pair."""
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [-1, 1]")
    forward = chunked_top2_cosine(left.decoder, right.decoder, chunk_size=chunk_size, device=device)
    reverse = chunked_top2_cosine(right.decoder, left.decoder, chunk_size=chunk_size, device=device)
    left_table = _direction_table(left, right, forward, reverse, threshold)
    right_table = _direction_table(right, left, reverse, forward, threshold)
    summary = pd.DataFrame(
        [
            _direction_summary(left, right, left_table, threshold),
            _direction_summary(right, left, right_table, threshold),
        ]
    )
    return PairwiseFeatureAnalysis(
        left=left,
        right=right,
        summary=summary,
        left_to_right=left_table,
        right_to_left=right_table,
    )


@torch.no_grad()
def _rank_diagnostics(run, device=None):
    device = _analysis_device(device, run.decoder)
    raw = run.decoder.detach().to(device=device, dtype=torch.float32)
    directions = _normalized(run.decoder, device)
    result = {}
    for label, matrix in (("raw", raw), ("direction", directions)):
        gram = matrix.T @ matrix
        eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0)
        total = eigenvalues.sum()
        largest = eigenvalues[-1]
        positive = eigenvalues[eigenvalues > ZERO_NORM_EPS]
        if total <= 0 or len(positive) == 0:
            stable_rank = 0.0
            participation_rank = 0.0
            effective_rank = 0.0
        else:
            stable_rank = float((total / largest).cpu())
            participation_rank = float((total.square() / eigenvalues.square().sum()).cpu())
            singular_values = positive.sqrt()
            probabilities = singular_values / singular_values.sum()
            effective_rank = float(torch.exp(-(probabilities * probabilities.log()).sum()).cpu())
        result[f"{label}_stable_rank"] = stable_rank
        result[f"{label}_participation_rank"] = participation_rank
        result[f"{label}_effective_rank"] = effective_rank
    return result


@dataclass(frozen=True)
class RunFeatureAnalysis:
    run: FeatureRun
    summary: pd.Series
    features: pd.DataFrame


def analyze_redundancy(
    run: FeatureRun,
    threshold: float = DEFAULT_THRESHOLD,
    chunk_size: int = 512,
    device: str | torch.device | None = None,
    compute_rank: bool = True,
) -> RunFeatureAnalysis:
    """Measure within-run decoder redundancy and dictionary geometry."""
    nearest = chunked_top2_cosine(
        run.decoder,
        run.decoder,
        chunk_size=chunk_size,
        device=device,
        exclude_diagonal=True,
    )
    mutual = _mutual_mask(nearest, nearest)
    norms = _norms(run)
    features = pd.DataFrame(
        {
            "feature_index": np.arange(run.n_features),
            "nearest_other_index": nearest.best_indices,
            "nearest_other_cosine": nearest.best_cosines,
            "second_other_cosine": nearest.second_cosines,
            "redundancy_margin": nearest.margins,
            "mutual_nearest_other": mutual,
            "decoder_norm": norms,
        }
    )
    if run.activity is not None:
        features["activity"] = run.activity
    if run.importance is not None:
        features["importance"] = run.importance
    target_counts = np.bincount(nearest.best_indices, minlength=run.n_features)
    selected_counts = target_counts[target_counts > 0]
    probabilities = selected_counts / selected_counts.sum()
    effective_targets = float(np.exp(-np.sum(probabilities * np.log(probabilities))))
    summary = {
        "run": run.name,
        "family": run.family,
        "n_features": run.n_features,
        "input_dim": run.input_dim,
        "mean_decoder_norm": float(np.mean(norms)),
        "median_decoder_norm": float(np.median(norms)),
        "p05_decoder_norm": float(np.quantile(norms, 0.05)),
        "p95_decoder_norm": float(np.quantile(norms, 0.95)),
        "zero_decoder_fraction": float(np.mean(norms <= ZERO_NORM_EPS)),
        "mean_nearest_other_cosine": float(np.mean(nearest.best_cosines)),
        "median_nearest_other_cosine": float(np.median(nearest.best_cosines)),
        "mean_redundancy_margin": float(np.mean(nearest.margins)),
        "mutual_nearest_other_fraction": float(np.mean(mutual)),
        "unique_nearest_other_target_fraction": float(len(selected_counts) / run.n_features),
        "p95_nearest_other_target_fan_in": float(np.quantile(selected_counts, 0.95)),
        "maximum_nearest_other_target_fan_in": int(np.max(selected_counts)),
        "effective_nearest_other_target_fraction": (effective_targets / run.n_features),
        "importance_weighted_mean_nearest_other_cosine": _weighted_mean(
            nearest.best_cosines, run.importance
        ),
        "activity_redundancy_spearman": _spearman(run.activity, nearest.best_cosines),
        "importance_redundancy_spearman": _spearman(run.importance, nearest.best_cosines),
    }
    for value in REFERENCE_REDUNDANCY_THRESHOLDS:
        summary[f"fraction_nearest_other_above_{value:g}"] = float(
            np.mean(nearest.best_cosines >= value)
        )
        summary[f"importance_weighted_fraction_nearest_other_above_{value:g}"] = _weighted_mean(
            nearest.best_cosines >= value, run.importance
        )
    if compute_rank:
        summary.update(_rank_diagnostics(run, device=device))
    return RunFeatureAnalysis(run=run, summary=pd.Series(summary), features=features)


@dataclass(frozen=True)
class DecoderAssignmentAnalysis:
    left: FeatureRun
    right: FeatureRun
    summary: pd.Series
    matches: pd.DataFrame


@torch.no_grad()
def analyze_decoder_assignment(
    left: FeatureRun,
    right: FeatureRun,
    left_indices,
    right_indices,
    label: str = "provided assignment",
    threshold: float = DEFAULT_THRESHOLD,
    chunk_size: int = 4096,
    device: str | torch.device | None = None,
) -> DecoderAssignmentAnalysis:
    """Summarize a provided one-to-one decoder assignment in bounded memory."""
    left_indices = np.asarray(left_indices, dtype=np.int64)
    right_indices = np.asarray(right_indices, dtype=np.int64)
    if (
        left_indices.ndim != 1
        or right_indices.shape != left_indices.shape
        or len(left_indices) == 0
    ):
        raise ValueError("assignment indices must be nonempty one-dimensional arrays")
    if len(np.unique(left_indices)) != len(left_indices):
        raise ValueError("left assignment indices must be unique")
    if len(np.unique(right_indices)) != len(right_indices):
        raise ValueError("right assignment indices must be unique")
    if np.any((left_indices < 0) | (left_indices >= left.n_features)) or np.any(
        (right_indices < 0) | (right_indices >= right.n_features)
    ):
        raise ValueError("assignment index out of range")
    if left.input_dim != right.input_dim:
        raise ValueError("left and right decoder dimensions must match")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    device = _analysis_device(device, left.decoder, right.decoder)
    cosines = []
    for start in range(0, len(left_indices), chunk_size):
        stop = min(start + chunk_size, len(left_indices))
        left_index = torch.as_tensor(left_indices[start:stop], device=left.decoder.device)
        right_index = torch.as_tensor(right_indices[start:stop], device=right.decoder.device)
        left_directions = _normalized(left.decoder[left_index], device)
        right_directions = _normalized(right.decoder[right_index], device)
        cosines.append(torch.sum(left_directions * right_directions, dim=1).cpu())
    cosines = torch.cat(cosines).clamp(-1.0, 1.0).numpy().astype(np.float64, copy=False)
    matches = pd.DataFrame(
        {
            "left_index": left_indices,
            "right_index": right_indices,
            "cosine": cosines,
        }
    )
    summary = {
        "left": left.name,
        "right": right.name,
        "assignment": label,
        "n_matches": len(matches),
        "mean_matched_cosine": float(np.mean(cosines)),
        "median_matched_cosine": float(np.median(cosines)),
        "fraction_above_threshold": float(np.mean(cosines >= threshold)),
        "threshold": threshold,
    }
    for value in REFERENCE_REDUNDANCY_THRESHOLDS:
        summary[f"fraction_above_{value:g}"] = float(np.mean(cosines >= value))
    return DecoderAssignmentAnalysis(
        left=left,
        right=right,
        summary=pd.Series(summary),
        matches=matches,
    )


@dataclass(frozen=True)
class PublishedSAEOverlapAnalysis:
    summary: pd.DataFrame
    decoder_assignments: Mapping[tuple[int, int], DecoderAssignmentAnalysis]


def analyze_published_sae_overlaps(
    runs: Sequence[FeatureRun],
    artifact_dir=None,
    threshold: float = DEFAULT_THRESHOLD,
    chunk_size: int = 4096,
    device: str | torch.device | None = None,
) -> PublishedSAEOverlapAnalysis:
    """Recompute every released SAE pair from the authors' exact assignments."""
    from experiments.pythia.released_saes import (
        DEFAULT_ARTIFACT_DIR,
        RELEASED_SAE_SPECS,
        load_published_alignment,
    )

    artifact_dir = DEFAULT_ARTIFACT_DIR if artifact_dir is None else artifact_dir
    by_seed = {}
    for run in runs:
        seed = run.metadata.get("seed")
        if run.family != "SAE" or seed is None or run.encoder is None:
            raise ValueError(
                "Published overlap requires released SAE FeatureRuns with seeds and encoders."
            )
        seed = int(seed)
        spec = RELEASED_SAE_SPECS.get(seed)
        provenance = run.metadata.get("provenance", {})
        if spec is None or any(
            (
                provenance.get("repository") != spec.repository,
                provenance.get("revision") != spec.revision,
                provenance.get("weights_sha256") != spec.weights_sha256,
                provenance.get("config_sha256") != spec.config_sha256,
            )
        ):
            raise ValueError(
                f"SAE seed {seed} does not carry the pinned released-checkpoint provenance."
            )
        if seed in by_seed:
            raise ValueError(f"Duplicate released SAE seed {seed}.")
        by_seed[seed] = run
    rows = []
    decoder_assignments = {}
    for left_seed, right_seed in combinations(sorted(by_seed), 2):
        left, right = by_seed[left_seed], by_seed[right_seed]
        encoder_rows, encoder_columns = load_published_alignment(
            "encoder", left_seed, right_seed, artifact_dir=artifact_dir
        )
        decoder_rows, decoder_columns = load_published_alignment(
            "decoder", left_seed, right_seed, artifact_dir=artifact_dir
        )
        decoder = analyze_decoder_assignment(
            left,
            right,
            decoder_rows,
            decoder_columns,
            label="authors' full-width decoder Hungarian",
            threshold=threshold,
            chunk_size=chunk_size,
            device=device,
        )
        encoder_left = FeatureRun(
            name=left.name,
            family="SAE encoder",
            decoder=left.encoder,
        )
        encoder_right = FeatureRun(
            name=right.name,
            family="SAE encoder",
            decoder=right.encoder,
        )
        encoder = analyze_decoder_assignment(
            encoder_left,
            encoder_right,
            encoder_rows,
            encoder_columns,
            label="authors' full-width encoder Hungarian",
            threshold=threshold,
            chunk_size=chunk_size,
            device=device,
        )
        encoder_cosine = encoder.matches["cosine"].to_numpy()
        decoder_cosine = decoder.matches["cosine"].to_numpy()
        threshold_mask = (encoder_cosine > threshold) & (decoder_cosine > threshold)
        agreement = encoder_columns == decoder_columns
        rows.append(
            {
                "left_seed": left_seed,
                "right_seed": right_seed,
                "left": left.name,
                "right": right.name,
                "threshold": threshold,
                "paper_shared_fraction": float(threshold_mask.mean()),
                "strict_same_target_shared_fraction": float((threshold_mask & agreement).mean()),
                "decoder_only_shared_fraction": float((decoder_cosine > threshold).mean()),
                "encoder_only_shared_fraction": float((encoder_cosine > threshold).mean()),
                "assignment_agreement_fraction": float(agreement.mean()),
                "mean_decoder_cosine": float(decoder_cosine.mean()),
                "mean_encoder_cosine": float(encoder_cosine.mean()),
            }
        )
        decoder_assignments[left_seed, right_seed] = decoder
    return PublishedSAEOverlapAnalysis(
        summary=pd.DataFrame(rows),
        decoder_assignments=decoder_assignments,
    )


@dataclass(frozen=True)
class SubsetHungarianAnalysis:
    left: FeatureRun
    right: FeatureRun
    summary: pd.Series
    matches: pd.DataFrame


def _subset_indices(run, size, seed, selection):
    if selection == "random":
        return np.sort(np.random.default_rng(seed).choice(run.n_features, size=size, replace=False))
    if selection == "importance":
        if run.importance is None:
            raise ValueError(f"{run.name} has no importance values")
        return np.sort(np.argsort(-run.importance, kind="stable")[:size])
    raise ValueError("selection must be 'random' or 'importance'")


@torch.no_grad()
def exact_subset_hungarian(
    left: FeatureRun,
    right: FeatureRun,
    subset_size: int = 4096,
    seed: int = 0,
    selection: str = "random",
    threshold: float = DEFAULT_THRESHOLD,
    device: str | torch.device | None = None,
) -> SubsetHungarianAnalysis:
    """Run exact one-to-one matching inside deterministic equal-sized subsets.

    This is exact only for the selected subsets; it is not an estimate of the
    full-dictionary Hungarian assignment.
    """
    if subset_size < 1:
        raise ValueError("subset_size must be positive")
    if left.input_dim != right.input_dim:
        raise ValueError("left and right decoder dimensions must match")
    size = min(subset_size, left.n_features, right.n_features)
    left_indices = _subset_indices(left, size, seed, selection)
    right_indices = _subset_indices(right, size, seed + 1, selection)
    device = _analysis_device(device, left.decoder, right.decoder)
    left_index_tensor = torch.as_tensor(left_indices, device=left.decoder.device)
    right_index_tensor = torch.as_tensor(right_indices, device=right.decoder.device)
    left_subset = _normalized(left.decoder[left_index_tensor], device)
    right_subset = _normalized(right.decoder[right_index_tensor], device)
    cosines = (left_subset @ right_subset.T).clamp(-1.0, 1.0).cpu().numpy()
    rows, columns = linear_sum_assignment(-cosines)
    matched = cosines[rows, columns].astype(np.float64, copy=False)
    matches = pd.DataFrame(
        {
            "left_index": left_indices[rows],
            "right_index": right_indices[columns],
            "cosine": matched,
        }
    )
    summary = pd.Series(
        {
            "left": left.name,
            "right": right.name,
            "subset_size": size,
            "selection": selection,
            "scope": "exact within selected subsets",
            "seed": seed,
            "mean_matched_cosine": float(np.mean(matched)),
            "median_matched_cosine": float(np.median(matched)),
            "fraction_above_threshold": float(np.mean(matched >= threshold)),
            "threshold": threshold,
        }
    )
    return SubsetHungarianAnalysis(left, right, summary, matches)


@dataclass(frozen=True)
class FeatureAnalysisReport:
    run_summary: pd.DataFrame
    pairwise_summary: pd.DataFrame
    run_details: Mapping[str, RunFeatureAnalysis]
    pairwise_details: Mapping[tuple[str, str], PairwiseFeatureAnalysis]

    def pair(self, left: str | FeatureRun, right: str | FeatureRun):
        left = left.name if isinstance(left, FeatureRun) else left
        right = right.name if isinstance(right, FeatureRun) else right
        return self.pairwise_details[tuple(sorted((left, right)))]


def analyze_feature_groups(
    groups: Mapping[str, Sequence[FeatureRun]],
    threshold: float = DEFAULT_THRESHOLD,
    chunk_size: int = 512,
    device: str | torch.device | None = None,
    compute_rank: bool = True,
    pairs: Sequence[tuple[str, str]] | None = None,
) -> FeatureAnalysisReport:
    """Analyze run geometry and selected pairwise decoder alignments by group.

    By default every unordered pair is compared.  ``pairs`` can restrict an
    expensive full-width analysis to explicit run-name pairs.
    """
    group_for_run = {}
    runs = []
    for group, group_runs in groups.items():
        for run in group_runs:
            if run.name in group_for_run:
                raise ValueError(f"duplicate FeatureRun name: {run.name}")
            group_for_run[run.name] = group
            runs.append(run)
    if not runs:
        raise ValueError("groups must contain at least one FeatureRun")
    run_by_name = {run.name: run for run in runs}

    run_details = {
        run.name: analyze_redundancy(
            run,
            threshold=threshold,
            chunk_size=chunk_size,
            device=device,
            compute_rank=compute_rank,
        )
        for run in runs
    }
    run_rows = []
    for name, detail in run_details.items():
        row = detail.summary.to_dict()
        row["group"] = group_for_run[name]
        run_rows.append(row)

    if pairs is None:
        selected_pairs = [(left.name, right.name) for left, right in combinations(runs, 2)]
    else:
        selected_pairs = list(pairs)
        unknown = sorted({name for pair in selected_pairs for name in pair} - run_by_name.keys())
        if unknown:
            raise ValueError(f"unknown FeatureRun names in pairs: {unknown}")
    pairwise_details = {}
    pairwise_rows = []
    for left_name, right_name in selected_pairs:
        if left_name == right_name:
            raise ValueError("pair entries must name two different runs")
        key = tuple(sorted((left_name, right_name)))
        if key in pairwise_details:
            continue
        detail = analyze_feature_pair(
            run_by_name[left_name],
            run_by_name[right_name],
            threshold=threshold,
            chunk_size=chunk_size,
            device=device,
        )
        pairwise_details[key] = detail
        for row in detail.summary.to_dict("records"):
            row["source_group"] = group_for_run[row["source"]]
            row["target_group"] = group_for_run[row["target"]]
            pairwise_rows.append(row)
    return FeatureAnalysisReport(
        run_summary=pd.DataFrame(run_rows),
        pairwise_summary=pd.DataFrame(pairwise_rows),
        run_details=run_details,
        pairwise_details=pairwise_details,
    )
