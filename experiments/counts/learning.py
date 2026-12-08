"""Natural-gradient learning for dense count dictionaries."""

import math

import torch

from befond.inference import inference_gain
from befond.learning import exponential_relaxation, project_prior_mean
from befond.solvers import decoder_update

from .model import CountPosterior


@torch.no_grad()
def fit_prior_(model, target, rate, *, beta=1.0, budget=None):
    """Relax the prior mean, project its budget, and invert the count mean map."""
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise ValueError("budget must be positive and finite")
    target = target.reshape_as(model.prior)
    ceiling = model.ceiling
    mean = exponential_relaxation(CountPosterior(model.prior, ceiling).mean, target, rate * beta)
    if not torch.isfinite(mean).all() or (mean < 0).any():
        raise ValueError("invalid prior mean")
    if ceiling == 1:
        natural = project_prior_mean(mean, budget).logit()
    else:
        mean = mean.clamp_min(1e-12)
        if budget is not None:
            mean = mean * (budget / mean.mean()).clamp_max(1)
        if ceiling is None:
            natural = mean.log()
        else:
            target64 = mean.double().clamp(max=math.nextafter(float(ceiling), 0))
            lo = torch.full_like(target64, -64)
            hi = torch.full_like(target64, math.log(ceiling) + 48)
            for _ in range(60):
                mid = (lo + hi) * 0.5
                lower = CountPosterior(mid, ceiling).mean < target64
                lo, hi = torch.where(lower, mid, lo), torch.where(lower, hi, mid)
            natural = (lo + hi) * 0.5
    model.prior.copy_(natural)


@torch.no_grad()
def train_ngd(model, x, *, steps, learning_rate, h=0.1, beta=1.0, solver="dense"):
    """Update the dense decoder, bias and variance using frozen final moments."""
    if steps < 1:
        raise ValueError("steps must be positive")
    precision, gram = model._terms(x)
    if gram.shape[-2:] != (1, 1):
        raise ValueError(
            "count NGD requires one latent spatial position; use TBPTT for shared kernels"
        )
    u = None
    for _ in range(steps):
        q, reference = model.frame(x, u, beta=beta, h=h)
        u = q.u
    loss = model.free_energy(x, q, reference, beta).mean()
    weights = model.decoder.weight.flatten(1).T
    centered = (x - model.decoder.bias.view(1, -1, 1, 1)).flatten(1)
    prior = CountPosterior(model.prior, model.ceiling)
    mean, variance = q.mean.flatten(1), q.variance.flatten(1)
    residual = centered - mean @ weights.T
    precision = precision.expand_as(x[:1]).flatten()
    gain = inference_gain("etd1", h, beta)
    direction = (residual * precision) @ weights - 0.5 * (q.rho * gram).flatten(1)
    direction -= beta * (u - reference).flatten(1)
    response = gain
    if model.ceiling is None:
        initial = reference.exp().flatten(1)
        initial_drive = (
            (centered - initial @ weights.T) * precision
        ) @ weights - 0.5 * gram.flatten(1)
        preclamp = reference.flatten(1) + gain * initial_drive
        response = (
            gain
            * (6 - preclamp).sigmoid()
            * (6 - torch.nn.functional.softplus(6 - preclamp) >= -30)
        )
    bias_target = x.flatten(1) - (mean + response * variance * direction) @ weights.T
    bias_target = bias_target.reshape_as(x).mean((0, 2, 3))
    variance_target = (
        (residual.square() + variance @ weights.T.square()).reshape_as(x).mean(0, keepdim=True)
    )
    if model.log_variance.shape[-2:] == (1, 1):
        variance_target = variance_target.mean((-1, -2), keepdim=True)
    new_weights, _ = decoder_update(
        phi=weights,
        x=centered,
        mean=mean,
        variance=variance,
        prior_mean=prior.mean.flatten(1),
        prior_variance=prior.variance.flatten(1),
        learning_rate=learning_rate,
        observation_precision=precision,
        decoder_solver=solver,
    )
    new_bias = exponential_relaxation(model.decoder.bias, bias_target, learning_rate)
    new_var = exponential_relaxation(
        model.log_variance.exp(), variance_target.reshape_as(model.log_variance), learning_rate
    )
    if (
        not all(t.isfinite().all() for t in (loss, new_weights, new_bias, new_var))
        or (new_var <= 0).any()
    ):
        raise FloatingPointError("nonfinite count-model update or nonpositive observation variance")
    model.decoder.weight.copy_(new_weights.T.reshape_as(model.decoder.weight))
    model.decoder.bias.copy_(new_bias)
    if model.log_variance.requires_grad:
        model.log_variance.copy_(new_var.log())
    return loss.item()
