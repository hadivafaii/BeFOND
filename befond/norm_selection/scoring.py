"""Observation-only hard-support scoring of frozen decoder-norm pilots."""

import math
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class SupportThreshold:

    target_mean_l0: float
    threshold: float
    calibration_mean_l0: float
    n_samples: int
    n_features: int
    target_active_count: int
    active_count: int
    boundary_tie_count: int

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class PilotScore:

    norm: float
    calibration: SupportThreshold
    amplitude: float
    fit_mean_l0: float
    validation_mean_l0: float
    validation_mse: float
    fit_samples: int
    validation_samples: int
    amplitude_denominator: float
    protocol: str = 'hard_support_v1'

    def to_dict(self):
        return asdict(self)


def _finite_tensor(value, name):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise ValueError(f'{name} must be a floating-point tensor')
    if value.numel() == 0 or not torch.isfinite(value).all():
        raise ValueError(f'{name} must be nonempty and finite')


@torch.no_grad()
def unit_directions(weight):
    """Normalize atoms along all axes after the first, in training coordinates.

    Returns a detached tensor of the same shape, leaving ``weight`` untouched.
    Transform these directions into scoring coordinates only after this step.
    """
    _finite_tensor(weight, 'decoder weight')
    if weight.ndim < 2:
        raise ValueError('decoder weight must have atom and observation axes')
    flat = weight.detach().flatten(1)
    norms = torch.linalg.vector_norm(flat.double(), dim=1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError('decoder atoms must have finite positive norms')
    return (flat.double() / norms).to(weight.dtype).reshape_as(weight)


@torch.no_grad()
def calibrate_support(scores, target_mean_l0):
    """Historical pooled cutoff: include the entire tie at the kth value.

    The activity target is a mean per observation, not per-observation TopK.
    Fractional targets round the total count half up. Zero activity uses +inf.
    """
    _finite_tensor(scores, 'support scores')
    if scores.ndim < 2:
        raise ValueError('support scores must have sample and feature axes')
    states = scores.detach().flatten(1).to(device='cpu', dtype=torch.float64)
    n_samples, n_features = states.shape
    target = float(target_mean_l0)
    if not math.isfinite(target) or not 0 <= target <= n_features:
        raise ValueError(f'target_mean_l0 must lie in [0, {n_features}]')
    count = math.floor(target * n_samples + 0.5)
    values = states.flatten()
    threshold, active, ties = math.inf, 0, 0
    if count:
        boundary = torch.kthvalue(values, values.numel() - count + 1).values
        threshold = float(boundary)
        active = int((values >= boundary).sum())
        ties = int((values == boundary).sum())
    return SupportThreshold(
        target, threshold, active / n_samples, n_samples, n_features,
        count, active, ties,
    )


def _residual(observations, template, bias):
    _finite_tensor(observations, 'observations')
    _finite_tensor(template, 'support template')
    if observations.shape != template.shape or observations.ndim < 2:
        raise ValueError('observations and template must have identical batch shapes')
    if observations.device != template.device:
        raise ValueError('observations and template must be on the same device')
    bias = torch.as_tensor(bias, device=observations.device, dtype=torch.float64)
    if not torch.isfinite(bias).all():
        raise ValueError('bias must be finite')
    try:
        shape = torch.broadcast_shapes(observations.shape, bias.shape)
    except RuntimeError as error:
        raise ValueError('bias must broadcast to the observation shape') from error
    if shape != observations.shape:
        raise ValueError('bias must broadcast to the observation shape')
    return observations.double() - bias


def _amplitude(numerator, denominator):
    if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0:
        raise ValueError('amplitude fit requires finite statistics and positive denominator')
    value = max(0.0, numerator / denominator)
    if not math.isfinite(value):
        raise ValueError('fitted amplitude is nonfinite')
    return value


@torch.no_grad()
def fit_amplitude(observations, template, bias=0.0):
    """Fit one nonnegative scalar shared by all samples and selected features."""
    residual = _residual(observations, template, bias)
    return _amplitude(
        float((residual * template.double()).sum()),
        float(template.double().square().sum()),
    )


@torch.no_grad()
def score_pilot(
        *, norm, calibration, amplitude_fit, validation,
        infer, decode_support, target_mean_l0, bias=0.0, ):
    """Score a frozen pilot on three independent iterables of observation batches.

    ``infer(x)`` returns floating support scores shaped [batch, *latent_shape].
    ``decode_support(mask)`` returns the sum of selected unit directions in
    scoring coordinates, without bias. Its input is a binary floating tensor
    of the same shape/device/dtype as the inferred scores.

    Callers own model state, preprocessing, inference depth, split independence,
    and matched training recipes. Only calibration scores are materialized;
    amplitude fitting and validation accumulate statistics batch by batch.
    """
    norm = float(norm)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError('training norm must be finite and positive')
    observation_shape, latent_shape = None, None

    def infer_scores(x):
        nonlocal observation_shape, latent_shape
        _finite_tensor(x, 'observations')
        if x.ndim < 2:
            raise ValueError('observations must have sample and observation axes')
        states = infer(x)
        _finite_tensor(states, 'support scores')
        if states.ndim < 2 or len(states) != len(x):
            raise ValueError('inference must return one feature array per observation')
        if observation_shape is None:
            observation_shape, latent_shape = x.shape[1:], states.shape[1:]
        if x.shape[1:] != observation_shape or states.shape[1:] != latent_shape:
            raise ValueError('observation and latent shapes must agree across batches')
        return states

    calibration_scores = [
        infer_scores(x).detach().to(device='cpu', dtype=torch.float64).clone()
        for x in calibration
    ]
    if not calibration_scores:
        raise ValueError('calibration split must not be empty')
    cutoff = calibrate_support(torch.cat(calibration_scores), target_mean_l0)
    del calibration_scores

    def templates(batches):
        for x in batches:
            states = infer_scores(x)
            support = (states >= cutoff.threshold).to(states.dtype)
            template = decode_support(support)
            residual = _residual(x, template, bias)
            yield residual, template.double(), int(torch.count_nonzero(support)), len(x)

    numerator, denominator = 0.0, 0.0
    fit_samples, fit_active = 0, 0
    for residual, template, active, samples in templates(amplitude_fit):
        numerator += float((residual * template).sum())
        denominator += float(template.square().sum())
        fit_samples += samples
        fit_active += active
    if not fit_samples:
        raise ValueError('amplitude-fitting split must not be empty')
    amplitude = _amplitude(numerator, denominator)
    error = 0.0
    validation_samples, validation_active, coordinates = 0, 0, 0
    for residual, template, active, samples in templates(validation):
        error += float((residual - amplitude * template).square().sum())
        coordinates += residual.numel()
        validation_samples += samples
        validation_active += active
    if not validation_samples or not math.isfinite(error):
        raise ValueError('validation split must be nonempty with finite error')
    return PilotScore(
        norm=norm, calibration=cutoff, amplitude=amplitude,
        fit_mean_l0=fit_active / fit_samples,
        validation_mean_l0=validation_active / validation_samples,
        validation_mse=error / coordinates, fit_samples=fit_samples,
        validation_samples=validation_samples, amplitude_denominator=denominator,
    )
