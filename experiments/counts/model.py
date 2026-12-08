"""Poisson exponential-family inference and truncated backpropagation through time."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from befond.inference import bernoulli_kl, bernoulli_moments, inference_gain


class CountPosterior:
    """Factorized Poisson law, optionally conditioned on counts at most ceiling."""

    def __init__(self, u, ceiling=None):
        if ceiling is not None and (type(ceiling) is not int or ceiling < 1):
            raise ValueError("ceiling must be a positive integer or None (full Poisson)")
        self.u = u
        self.ceiling = ceiling
        if ceiling is None:
            self.mean = self.variance = u.exp()
            self.rho = torch.ones_like(u)
        elif ceiling == 1:
            self.mean, self.variance = bernoulli_moments(u)
            self.rho = (-u).sigmoid() - self.mean
        else:
            support = torch.arange(ceiling + 1, dtype=u.dtype, device=u.device)
            # Center at the mode before scaling by u, including at saturation.
            mode = u.clamp(0, math.log(ceiling)).exp().floor().clamp_max(ceiling)
            mode = torch.where(u < 0, 0.0, mode)
            logits = (support - mode[..., None]) * u[..., None] - (support + 1).lgamma()
            self.log_probs = logits.log_softmax(-1)
            p = self.log_probs.exp()
            self.mean = (p * support).sum(-1)
            deviation = support - self.mean[..., None]
            weighted = p * deviation.square()
            self.variance = weighted.sum(-1)
            safe = torch.where(self.variance > 0, self.variance, 1.0)
            self.rho = torch.where(
                self.variance > 0,
                (weighted * deviation).sum(-1) / safe,
                torch.where(self.mean < ceiling / 2, 1.0, -1.0),
            )

    def sample(self):
        if self.ceiling is None:
            return torch.poisson(self.mean)
        if self.ceiling == 1:
            return torch.bernoulli(self.mean)
        return torch.distributions.Categorical(logits=self.log_probs).sample().to(self.u.dtype)

    def kl(self, reference):
        if self.ceiling is None:
            # exp(u) (u-v) - exp(u) + exp(v), evaluated without subtracting two rates.
            delta = reference - self.u
            near = delta.abs() < 0.5
            bounded = torch.where(near, delta, 0.0)
            small = self.mean * (bounded.expm1() - bounded)
            return torch.where(near, small, reference.exp() - self.mean * (1 + delta))
        if self.ceiling == 1:
            return bernoulli_kl(self.u, reference)
        other = CountPosterior(reference, self.ceiling)
        return (self.log_probs.exp() * (self.log_probs - other.log_probs)).sum(-1)


class _CountDictionary(nn.ConvTranspose2d):
    def reset_parameters(self):
        # Draw only the Gaussian weights so released initialization seeds retain their meaning.
        with torch.no_grad():
            self.weight.copy_(torch.randn_like(self.weight) * 0.1)
            nn.init.zeros_(self.bias)


class CountModel(nn.Module):
    """A Gaussian observation model with independent count latents.

    Inputs have shape [B,C,H,W]. A kernel covering the image gives a dense
    dictionary. Smaller kernels share atom weights across spatial locations.
    """

    def __init__(
        self,
        channels,
        latents,
        kernel_size,
        *,
        stride=1,
        ceiling=None,
        prior_log_rate=-2.0,
        fit_variance=True,
        image_shape=None,
    ):
        super().__init__()
        self.decoder = _CountDictionary(latents, channels, kernel_size, stride=stride)
        self.prior = nn.Parameter(torch.full((1, latents, 1, 1), float(prior_log_rate)))
        self.log_variance = nn.Parameter(
            torch.zeros(1, channels, *(image_shape or (1, 1))), requires_grad=fit_variance
        )
        CountPosterior(self.prior.detach(), ceiling)
        self.ceiling = ceiling

    def _terms(self, x):
        precision = (-self.log_variance).exp()
        ones = torch.ones_like(x[:1])
        gram = F.conv2d(ones * precision, self.decoder.weight.square(), stride=self.decoder.stride)
        # Reject a stride that leaves unmodeled edge pixels.
        shape = tuple(
            (n - 1) * s + k
            for n, s, k in zip(gram.shape[-2:], self.decoder.stride, self.decoder.kernel_size)
        )
        if shape != x.shape[-2:]:
            raise ValueError("kernel and stride must cover the entire observation")
        return precision, gram

    def frame(
        self,
        x,
        u,
        *,
        inner=1,
        beta=1.0,
        h=0.1,
        integrator="etd1",
        retention=1.0,
        sampled=False,
        temperature=0.0,
    ):
        """Update one outer frame with a fixed reference across its inner steps."""
        if inner < 1 or not 0 <= retention <= 1 or temperature < 0:
            raise ValueError(
                "inner must be positive, retention in [0,1] and temperature nonnegative"
            )
        if integrator not in ("etd1", "euler"):
            raise ValueError("count inference supports euler and etd1")
        if sampled and (self.ceiling is not None or integrator != "euler"):
            raise ValueError("sampled inference requires full Poisson and Euler integration")
        gain = inference_gain(integrator, h, beta)
        precision, gram = self._terms(x)
        if u is None:
            u = self.prior.expand(len(x), -1, *gram.shape[-2:])
        reference = retention * u + (1 - retention) * self.prior
        for _ in range(inner):
            q = CountPosterior(u, self.ceiling)
            if sampled and temperature:
                # Relax the Poisson process count by smoothing the arrival-time indicator.
                from scipy.stats import poisson

                events = max(1, int(poisson.ppf(0.999, q.mean.detach().max().item())))
                arrivals = torch.distributions.Exponential(q.mean).rsample((events,)).cumsum(0)
                activity = ((1 - arrivals) / temperature).sigmoid().sum(0)
            else:
                activity = q.sample() if sampled else q.mean
            residual = (x - self.decoder(activity)) * precision
            direction = F.conv2d(residual, self.decoder.weight, stride=self.decoder.stride)
            if not sampled:
                direction = direction - 0.5 * gram * q.rho
            u = u + gain * (direction - beta * (u - reference))
            if self.ceiling is None:
                # Research-model soft upper bound on the log rate.
                u = (6.0 - F.softplus(6.0 - u)).clamp_min(-30.0)
        return CountPosterior(u, self.ceiling), reference

    def forward(self, x, steps=1, **inference):
        if steps < 1:
            raise ValueError("steps must be positive")
        u = None
        for _ in range(steps):
            q, _ = self.frame(x, u, **inference)
            u = q.u
        return q

    def free_energy(self, x, q, reference, beta=1.0):
        """Exact expected Gaussian negative log-likelihood plus KL, per input."""
        precision, gram = self._terms(x)
        residual = x - self.decoder(q.mean)
        nll = 0.5 * (math.log(2 * math.pi) + self.log_variance + precision * residual.square())
        return nll.flatten(1).sum(1) + (0.5 * gram * q.variance + beta * q.kl(reference)).flatten(
            1
        ).sum(1)


def train_tbptt(model, x, optimizer, *, steps, truncation, beta=1.0, **inference):
    """Average frame free energies and update the model once per truncation window."""
    if min(steps, truncation) < 1:
        raise ValueError("steps and truncation must be positive")
    u, losses, total = None, [], 0.0
    for frame in range(1, steps + 1):
        q, ref = model.frame(x, u, beta=beta, **inference)
        losses.append(model.free_energy(x, q, ref, beta).mean())
        u = q.u
        if frame % truncation == 0 or frame == steps:
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite count-model free energy")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(losses)
            # Keep the learned baseline trainable across truncated windows.
            u = (u - model.prior).detach() + model.prior
            losses.clear()
    return total / steps
