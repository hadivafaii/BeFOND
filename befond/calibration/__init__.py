"""Fit a Bernoulli decoder on fixed directions from a pretrained SAE."""

import math

import numpy as np
import torch

from befond.inference import inference_direction
from befond.learning import exponential_relaxation, project_prior_mean, update_prior_
from befond.model import BeFOND, ModelConfig
from .ngd import joint_norm_bias_update


@torch.no_grad()
def calibrate_dictionary(dictionary, observations, *, prior_budget, prior_floor=0.,
                         bias=None, steps=1000, batch_size=256, inference_steps=10,
                         learning_rate=0.01, beta=1., prior_every=10, prior_steps=100,
                         seed=0, device="cpu"):
    """Fit positive atom lengths, bias, diagonal noise, and initial probabilities.

    Dictionary rows and observation rows use the same coordinates. A separate
    batch and inference horizon are used for every initial-prior update. Returns
    an ordinary BeFOND model that can be exported with save_pretrained.
    """
    atoms = torch.as_tensor(dictionary, dtype=torch.float32, device=device)
    if atoms.ndim != 2 or not atoms.numel() or not torch.isfinite(atoms).all():
        raise ValueError("Expected a finite dictionary shaped [num_latents, input_dim].")
    width, dim = atoms.shape
    norms = atoms.norm(dim=1)
    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Every dictionary direction needs a finite, positive norm.")
    if observations.ndim != 2 or observations.shape[1] != dim or len(observations) == 0:
        raise ValueError("Expected observations shaped [samples, input_dim].")
    if not 0 < prior_budget < 1 or not 0 <= prior_floor <= prior_budget:
        raise ValueError("Require 0 <= prior_floor <= prior_budget < 1 and a positive budget.")
    if any(type(n) is not int or n < 1 for n in (steps, batch_size, inference_steps, prior_every, prior_steps)):
        raise ValueError("Step counts and batch size must be positive integers.")
    if not all(math.isfinite(v) and v > 0 for v in (learning_rate, beta)):
        raise ValueError("Learning rate and beta must be finite and positive.")
    directions = atoms / norms[:, None]
    model = BeFOND(ModelConfig(input_dim=dim, num_latents=width, t_outer=inference_steps,
                               inference_integrator="etd1", fit_dec_bias=True, seed=seed)).to(device)
    model.decoder.copy_(atoms.T)
    if bias is not None:
        bias = torch.as_tensor(bias, device=device, dtype=atoms.dtype)
        if bias.shape != (dim,) or not torch.isfinite(bias).all():
            raise ValueError("Expected a finite decoder bias vector of length input_dim.")
        model.bias.copy_(bias)
    probabilities = project_prior_mean(torch.full_like(model.prior, prior_budget),
                                       prior_budget, prior_floor)
    model.prior_logits.copy_(torch.logit(probabilities))
    train_rng, prior_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))

    def sample(rng):
        indices = rng.integers(len(observations), size=batch_size)
        x = torch.as_tensor(observations[indices], dtype=atoms.dtype, device=device)
        if not torch.isfinite(x).all():
            raise ValueError("Calibration observations must be finite.")
        return x

    for step in range(steps):
        x = sample(train_rng)
        q = model.infer(x, beta=beta)
        direction = inference_direction(model, x, q.logits, q.reference_logits, beta)
        correction = (q.inference_gain * q.variance * direction).mean(0) @ model.decoder.T
        norms, new_bias, target, _ = joint_norm_bias_update(
            directions=directions, norms=norms, bias=model.bias, variance=model.variance,
            x=x, rate=q.mean, posterior_variance=q.variance, prior=q.reference_mean,
            prior_variance=q.reference_variance, eta=learning_rate, bias_correction=correction)
        variance = exponential_relaxation(model.variance, target, learning_rate)
        if not torch.isfinite(variance).all() or (variance <= 0).any():
            raise ValueError("Calibration produced invalid observation variance.")
        model.decoder.copy_((directions * norms[:, None]).T)
        model.bias.copy_(new_bias)
        model.log_variance.copy_(variance.log())
        if (step + 1) % prior_every == 0:
            prior = model.infer(sample(prior_rng), steps=prior_steps, beta=beta)
            update_prior_(model, prior.mean.mean(0), learning_rate, beta,
                          budget=prior_budget, floor=prior_floor)
    return model
