"""Dataset energy and Bernoulli decoder norms, without training or logging."""

import math
from numbers import Real

import numpy as np
import torch


ACTIVITY_ASSUMPTIONS = (
    'rare_independent', 'uniform_independent', 'capped_independent',
)


@torch.no_grad()
def collect_statistics(batches):
    """Measure training-coordinate observations with population centered variance.

    Accept a tensor/array or an iterable of batches shaped [B,D] or [B,C,H,W].
    Only a vector mean, scalar centered energy, and one norm per sample are kept.
    Norm quantiles/histograms are uncentered; centered RMS uses the final mean.
    """
    if isinstance(batches, (torch.Tensor, np.ndarray)):
        batches = (batches,)
    count, mean, m2, shape = 0, None, 0.0, None
    norms = []
    for batch in batches:
        x = torch.as_tensor(batch).detach()
        if x.ndim not in (2, 4) or not x.is_floating_point():
            raise ValueError('Batches must be floating observations shaped [B,D] or [B,C,H,W].')
        if not all(x.shape[1:]):
            raise ValueError('Observation dimensions must be positive.')
        if shape is None:
            shape = tuple(x.shape[1:])
        elif tuple(x.shape[1:]) != shape:
            raise ValueError('Observation shape must remain constant across batches.')
        if len(x) == 0:
            continue
        x = x.flatten(1).to(dtype=torch.float64)
        if not torch.isfinite(x).all():
            raise ValueError('Observations must be finite.')
        batch_count = len(x)
        batch_mean = x.mean(0)
        batch_m2 = float((x - batch_mean).square().sum())
        batch_mean = batch_mean.cpu()
        if count:
            delta = batch_mean - mean
            m2 += batch_m2 + float(delta.square().sum()) * count * batch_count / (count + batch_count)
            mean += delta * (batch_count / (count + batch_count))
        else:
            mean, m2 = batch_mean, batch_m2
        count += batch_count
        norms.append(torch.linalg.vector_norm(x, dim=1).cpu())
    if count < 2:
        raise ValueError('At least two observations are required to estimate centered variance.')
    variance = m2 / count
    mean_energy = float(mean.square().sum())
    norms = torch.cat(norms).numpy()
    if not math.isfinite(variance + mean_energy) or not np.isfinite(norms).all():
        raise ValueError('Observation moments exceed float64 range.')
    counts, edges = np.histogram(norms, bins=50)
    return {
        'schema_version': 1,
        'sample_count': count,
        'dimension': len(mean),
        'input_shape': list(shape),
        'mean': mean.tolist(),
        'mean_energy': mean_energy,
        'centered_variance': variance,
        'centered_rms_norm': math.sqrt(variance),
        'mean_squared_norm': variance + mean_energy,
        'mean_norm': float(norms.mean()),
        'rms_norm': math.sqrt(variance + mean_energy),
        'max_norm': float(norms.max()),
        'norm_quantiles': {
            f'p{q}': float(np.quantile(norms, q / 100)) for q in (50, 90, 95, 99)
        },
        'norm_histogram': {'counts': counts.tolist(), 'edges': edges.tolist()},
        'variance_estimator': 'population (centered M2 / sample_count)',
        'norm_distribution': 'uncentered training-coordinate Euclidean norms',
    }


def suggest_norms(stats, target_mean_l0, activity_assumption='rare_independent',
        *, num_latents=None, max_activation_probability=None):
    """Return one c per activity budget and independence assumption.

    Rare activity gives an approximate scale sqrt(V/k). Uniform or capped
    activity gives an empirical conditional upper bound, assigning all observed
    variance to signal. These are not confidence bounds or training optima.
    """
    variance = float(stats['centered_variance'])
    if not math.isfinite(variance) or variance < 0:
        raise ValueError('centered_variance must be finite and nonnegative.')
    targets = [target_mean_l0] if isinstance(target_mean_l0, Real) else list(target_mean_l0)
    assumptions = [activity_assumption] if isinstance(activity_assumption, str) else list(activity_assumption)
    if not targets or not assumptions:
        raise ValueError('Provide at least one activity budget and assumption.')
    if any(a not in ACTIVITY_ASSUMPTIONS for a in assumptions):
        raise ValueError(f'activity_assumption must be one of {ACTIVITY_ASSUMPTIONS}.')
    if num_latents is not None and (type(num_latents) is not int or num_latents <= 0):
        raise ValueError('num_latents must be a positive integer.')
    if 'uniform_independent' in assumptions and num_latents is None:
        raise ValueError('uniform_independent requires num_latents.')
    if 'capped_independent' in assumptions and max_activation_probability is None:
        raise ValueError('capped_independent requires max_activation_probability.')
    if max_activation_probability is not None:
        if (isinstance(max_activation_probability, bool)
            or not isinstance(max_activation_probability, Real)
            or not 0 < max_activation_probability < 1):
            raise ValueError('max_activation_probability must lie strictly between zero and one.')
    rows = []
    for target in targets:
        if isinstance(target, bool) or not isinstance(target, Real) or not math.isfinite(target) or target <= 0:
            raise ValueError('target_mean_l0 must contain finite positive numbers.')
        k = float(target)
        if num_latents is not None and k > num_latents:
            raise ValueError('target_mean_l0 exceeds num_latents.')
        for assumption in assumptions:
            denominator = k
            interpretation = 'approximate_energy_scale'
            if assumption == 'uniform_independent':
                if k == num_latents:
                    raise ValueError('uniform_independent requires target_mean_l0 < num_latents; always-on features have zero variance.')
                denominator *= 1 - k / num_latents
                interpretation = 'empirical_conditional_upper_bound'
            elif assumption == 'capped_independent':
                if num_latents is not None and k > num_latents * max_activation_probability:
                    raise ValueError('target_mean_l0 exceeds num_latents * max_activation_probability.')
                denominator *= 1 - max_activation_probability
                interpretation = 'empirical_conditional_upper_bound'
            c = math.sqrt(variance / denominator)
            if not math.isfinite(c):
                raise ValueError('The inferred norm exceeds float64 range.')
            row = {
                'target_mean_l0': k, 'activity_assumption': assumption,
                'c': c, 'interpretation': interpretation,
            }
            if row not in rows:
                rows.append(row)
    return rows
