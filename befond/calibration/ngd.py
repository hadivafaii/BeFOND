"""Joint norm/bias NGD with the decoder directions held fixed."""

import math

import torch

from befond.solvers import _pcg_solve


class _NormFisher:
    """Schur complement after eliminating the freely learned decoder bias."""

    def __init__(self, directions, precision, prior, prior_variance, damping):
        self.directions = directions
        self.precision = precision
        self.w = directions.square() @ precision
        self.mean = prior.mean(0)
        self.shared = torch.equal(prior, prior[:1].expand_as(prior))
        self.centered = None if self.shared else prior - self.mean
        self.diagonal = self.w * (prior_variance.mean(0) + damping)
        self.applications = 0
        preconditioner = self.preconditioner_diagonal()
        if not torch.isfinite(preconditioner).all() or (preconditioner <= 0).any():
            raise ValueError('Singular norm Fisher; use interior prior probabilities '
                'or an explicit positive ngd_fisher_damping.')

    def matmul(self, rhs):
        self.applications += 1
        result = self.diagonal[:, None] * rhs
        if self.centered is not None:
            # The solver has one RHS. No latent-by-latent Gram is materialized.
            decoded = (self.centered * rhs[:, 0]) @ self.directions
            encoded = (decoded * self.precision) @ self.directions.T
            result = result + (self.centered * encoded).mean(0)[:, None]
        return result

    def preconditioner_diagonal(self):
        if self.centered is None:
            return self.diagonal
        return self.diagonal + self.w * self.centered.square().mean(0)


@torch.no_grad()
def joint_norm_bias_direction(*, directions, norms, bias, variance, x,
        rate, posterior_variance, prior, prior_variance, damping=0.0,
        bias_correction=None):
    """Return the unit-speed exact joint NGD direction and its residual.

    All dictionaries use rows [K, M]; posterior/prior moments use [B, K].
    A shared prior gives scalar divisions. Different rolling priors require
    PCG for diag(w E[Var_p z]) + W * Cov_batch(E_p z).
    The optional bias correction adds precision * bias_correction to the
    bias gradient; the norm gradient still freezes posterior moments.
    """
    precision = variance.reciprocal()
    metric = _NormFisher(directions, precision, prior, prior_variance, damping)
    residual = x - bias - (rate * norms) @ directions
    projected = (residual * precision) @ directions.T
    rhs = ((rate - metric.mean) * projected).mean(0)
    rhs = rhs - norms * posterior_variance.mean(0) * metric.w
    bias_drive = residual.mean(0)
    if bias_correction is not None:
        bias_drive = bias_drive - bias_correction
        rhs = rhs + metric.mean * (directions @ (precision * bias_correction))
    if metric.shared:
        norm_velocity = rhs / metric.diagonal
    else:
        # Normalize the RHS so CG's absolute tolerance cannot erase a rare
        # feature's small gradient before its small Fisher is inverted.
        scale = rhs.norm()
        norm_velocity = torch.zeros_like(rhs) if scale == 0 else (
            _pcg_solve(metric, (rhs / scale)[:, None])[:, 0] * scale)
    bias_velocity = bias_drive - (metric.mean * norm_velocity) @ directions
    if not torch.isfinite(norm_velocity).all() or not torch.isfinite(bias_velocity).all():
        raise RuntimeError('Joint norm/bias NGD produced a nonfinite direction.')
    return norm_velocity, bias_velocity, residual, metric.applications


@torch.no_grad()
def joint_norm_bias_update(*, directions, norms, bias, variance, x, rate,
        posterior_variance, prior, prior_variance, eta, delta_t=1.0, damping=0.0,
        bias_correction=None, bias_lr_mult=1.0):
    """Safeguarded Euler step along NGD, with an exact quadratic step bound.

    The quadratic surrogate freezes posterior moments and the linear bias
    correction. The step cannot pass its line minimum or the positive-norm
    boundary. This is not an exact ODE time integral.
    """
    if not math.isfinite(eta * delta_t) or eta < 0 or delta_t <= 0:
        raise ValueError('Joint NGD requires a finite nonnegative step.')
    da, db, residual, applications = joint_norm_bias_direction(
        directions=directions, norms=norms, bias=bias, variance=variance, x=x,
        rate=rate, posterior_variance=posterior_variance,
        prior=prior, prior_variance=prior_variance, damping=damping,
        bias_correction=bias_correction)
    db = db * bias_lr_mult
    shift = db + (rate * da) @ directions
    w = directions.square() @ variance.reciprocal()
    c = posterior_variance.mean(0)
    descent = ((residual * shift) / variance).sum(1).mean().double()
    descent -= (norms * da * c * w).sum().double()
    if bias_correction is not None:
        descent -= (bias_correction * db / variance).sum().double()
    curvature = (shift.square() / variance).sum(1).mean().double()
    curvature += (da.square() * c * w).sum().double()
    step = norms.new_tensor(eta * delta_t, dtype=torch.float64)
    if curvature > 0:
        step = torch.minimum(step, (descent / curvature).clamp_min(0))
    if (da < 0).any():
        step = torch.minimum(step, 0.99 * (-norms[da < 0] / da[da < 0]).double().min())
    step = step.to(norms.dtype)
    new_norms = norms + step * da
    new_bias = bias + step * db
    new_residual = residual - step * shift
    variance_target = new_residual.square().mean(0)
    variance_target += (new_norms.square() * c) @ directions.square()
    if (new_norms <= 0).any() or not torch.isfinite(variance_target).all():
        raise RuntimeError('Joint NGD produced invalid norms or residual variance.')
    return new_norms, new_bias, variance_target, {
        'calibration/accepted_step': step.item(),
        'calibration/fisher_applications': applications,
        'calibration/norm_delta': (new_norms - norms).norm().item(),
        'calibration/bias_delta': (new_bias - bias).norm().item(),
    }
