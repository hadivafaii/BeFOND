"""Shared posterior-mean readouts and label-free natural-parameter calibration.

Thresholds change the returned codes only; inference remains untouched. Callers
decide whether to decode these codes or retain posterior-mean reconstruction.
"""

import math
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class NaturalThreshold:
    requested_mean_l0: float
    threshold: float
    calibration_mean_l0: float
    target_active_count: int
    active_count: int
    n_samples: int
    n_latents: int
    boundary_tie_count: int
    uses_ground_truth: bool = False

    def to_dict(self):
        return asdict(self)


def _choose_tie(boundary, included, excluded, target_count):
    """Keep an entire boundary tie, preferring inclusion at equal distance."""
    if abs(included - target_count) <= abs(excluded - target_count):
        return float(boundary.item()), included
    above = torch.nextafter(boundary, boundary.new_tensor(float('inf')))
    return float(above.item()), excluded


def _retain_largest(candidates, values, keep):
    values = values.detach().flatten()
    combined = values if candidates is None else torch.cat((candidates, values))
    if combined.numel() <= keep:
        return combined.clone()
    return torch.topk(combined, k=keep, largest=True, sorted=False).values


@torch.no_grad()
def calibrate_natural_threshold_streaming(
        iter_natural,
        *,
        target_mean_l0,
        num_samples,
        n_latents,
        max_candidates=22_500_001, ):
    """Calibrate a sparse cutoff without materializing all natural parameters.

    ``iter_natural()`` must replay the same finite states as tensors with sample
    and feature axes. Retain the largest requested active count plus one; replay
    the stream only if the rank boundary is tied. The requested rounded active
    count can also select no states or every state; those cases need only an
    extremum and its tie count.
    """
    num_samples, n_latents = int(num_samples), int(n_latents)
    target = float(target_mean_l0)
    if num_samples < 1 or n_latents < 1:
        raise ValueError("sample and latent counts must be positive")
    if not math.isfinite(target) or not 0.0 <= target <= n_latents:
        raise ValueError(f"target_mean_l0 must lie in [0, {n_latents}]")
    target_count = math.floor(target * num_samples + 0.5)
    endpoint = target_count in (0, num_samples * n_latents)
    keep = target_count + 1
    if not endpoint and keep > int(max_candidates):
        raise ValueError(
            f"calibration needs {keep:,} candidates, above the explicit "
            f"limit of {int(max_candidates):,}")

    def checked_states():
        seen = 0
        for natural in iter_natural():
            if natural.ndim < 2 or natural.flatten(start_dim=1).shape[1] != n_latents:
                raise ValueError("calibration stream has the wrong latent dimension")
            if not torch.isfinite(natural).all():
                raise FloatingPointError("FOND produced a nonfinite natural state")
            seen += len(natural)
            yield natural
        if seen != num_samples:
            raise ValueError("calibration stream produced the wrong sample count")
    if endpoint:
        extreme, tie_count = None, 0
        for natural in checked_states():
            value = natural.max() if target_count == 0 else natural.min()
            better = extreme is None or bool(value > extreme if target_count == 0 else value < extreme)
            if better:
                extreme, tie_count = value, 0
            if value == extreme:
                tie_count += int((natural == extreme).sum().item())
        threshold = torch.nextafter(extreme, extreme.new_tensor(float('inf'))) \
            if target_count == 0 else extreme
        return NaturalThreshold(
            requested_mean_l0=target, threshold=float(threshold.item()),
            calibration_mean_l0=target_count / num_samples,
            target_active_count=target_count, active_count=target_count,
            n_samples=num_samples, n_latents=n_latents, boundary_tie_count=tie_count)

    candidates = None
    for natural in checked_states():
        candidates = _retain_largest(candidates, natural, keep)
    next_value, boundary = torch.topk(
        candidates, k=2, largest=False, sorted=True).values
    threshold, active_count, tie_count = float(boundary.item()), target_count, 0
    if boundary == next_value:
        included, excluded = 0, 0
        for natural in checked_states():
            included += int((natural >= boundary).sum().item())
            excluded += int((natural > boundary).sum().item())
        threshold, active_count = _choose_tie(
            boundary, included, excluded, target_count)
        tie_count = included - excluded
    return NaturalThreshold(
        requested_mean_l0=target,
        threshold=threshold,
        calibration_mean_l0=active_count / num_samples,
        target_active_count=target_count,
        active_count=active_count,
        n_samples=num_samples,
        n_latents=n_latents,
        boundary_tie_count=tie_count,
    )
