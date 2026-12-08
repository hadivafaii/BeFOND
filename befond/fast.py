"""Single-device Bernoulli NGD with residual-based inference and updates.

The matrix-free flow integrates the change in decoder weights. Its initial
direction uses the reconstruction residual directly. BF16 products retain FP32
accumulators and split the decoder into high and low parts for that residual.
"""
import math
import warnings
from typing import NamedTuple

import torch
import torch.nn.functional as F

from . import solvers
from .inference import bernoulli_kl, bernoulli_moments, inference_gain
from .learning import exponential_relaxation


class _FastPosterior(NamedTuple):
    """Only the final-frame quantities consumed by the prior-metric update."""
    logits: torch.Tensor
    reference_logits: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor
    inference_gain: float


def _step(logits, data, gram_diagonal, prior, retention, beta, gain, mm_dtype, final):
    if retention == 1:
        reference = logits
    elif retention == 0:
        reference = prior.expand_as(logits)
    else:
        reference = retention * logits + (1.0 - retention) * prior
    mean = torch.exp(-F.softplus(-logits))
    complement = torch.exp(-F.softplus(logits))
    direction = data - 0.5 * gram_diagonal * (complement - mean) - beta * (logits - reference)
    new = logits + gain * direction
    if final:
        return new, reference, None
    return new, None, torch.exp(-F.softplus(-new)).to(mm_dtype)


def _movement(logits, previous):
    return bernoulli_kl(logits, previous).sum(-1).mean()


def _bf16_mm(left, right):
    return torch.mm(left.bfloat16(), right.bfloat16(), out_dtype=torch.float32)


def _portable_bf16_mm(left, right):
    # Older torch.mm versions cannot return FP32 from a BF16 multiplication.
    # The operands retain BF16 values and the reduction takes place in FP32.
    return left.bfloat16().float() @ right.bfloat16().float()


class _PosteriorMoment:
    """diag(mean Var z) + F^T F / B, with the attributes the spectral bound reads."""
    def __init__(self, mean, variance, mm_dtype, mm):
        self.diagonal = variance.mean(dim=0)
        self.factor_rows = mean
        self.factor_scale = 1.0 / math.sqrt(mean.shape[0])
        self.rank = mean.shape[0]
        self.mm = mm
        self.factor = mean.to(mm_dtype)
        self.factor_t = self.factor.T.contiguous() if mm_dtype != mean.dtype else mean.T

    def matmul(self, rhs):
        projected = self.mm(self.factor, rhs)
        output = self.mm(self.factor_t, projected)
        output.mul_(self.factor_scale ** 2)
        return output.addcmul_(self.diagonal[:, None], rhs)


class _PriorMoment:
    """diag(prior variance + damping) + p p^T for the one shared prior row p."""
    def __init__(self, mean, variance, damping):
        self.diagonal = variance.reshape(-1) + solvers._validate_fisher_damping(damping)
        if not torch.all(self.diagonal > 0.0):
            raise ValueError("Moment diagonal must be strictly positive.")
        self.factor_rows = mean.reshape(1, -1)
        self.factor_scale = 1.0
        self.rank = 1
        inverse = self.diagonal.to(torch.float64).reciprocal()
        scaled = inverse * mean.reshape(-1).to(torch.float64)
        self.denominator = 1.0 + (mean.reshape(-1).to(torch.float64) * scaled).sum().item()
        self.inverse = inverse.to(self.diagonal.dtype)
        self.scaled = scaled.to(self.diagonal.dtype)

    def solve_(self, rhs):
        """In place: rhs <- E_prior^-1 rhs (Sherman-Morrison)."""
        projected = self.scaled @ rhs
        rhs.mul_(self.inverse[:, None])
        return rhs.addr_(self.scaled, projected, alpha=-1.0 / self.denominator)


def _count_application(diagnostics):
    diagnostics['decoder_operator_applications'] += 1
    diagnostics['decoder_action_operator_applications'] += 1


def _taylor_delta(linear_map, base, r0, scale, diagnostics, radius):
    """solvers._taylor_affine_flow_action on Delta = y - base, from Delta = 0.

    The stopping rule measures terms against |base + Delta|, as the reference does.
    """
    n_steps = max(1, math.ceil(abs(scale) * radius / 0.5))
    diagnostics['decoder_scaling_steps'] = n_steps
    step_scale = scale / n_steps
    step_rtol = max(
        10.0 * torch.finfo(r0.dtype).eps,
        solvers._matrix_free_rtol(r0.dtype) / n_steps,
    )
    output = torch.zeros_like(r0)
    for index in range(n_steps):
        residual = r0  # A 0 = 0 needs no application
        if index:
            residual = r0 - linear_map(output)
            _count_application(diagnostics)
        term = residual * step_scale
        step_output = output + term
        converged = False
        for degree in range(1, solvers._MATRIX_FREE_TAYLOR_MAX_TERMS + 1):
            term = linear_map(term).mul_(-step_scale / (degree + 1))
            diagnostics['decoder_taylor_terms'] += 1
            _count_application(diagnostics)
            step_output = step_output + term
            if torch.linalg.vector_norm(term) <= step_rtol * torch.clamp(
                    torch.linalg.vector_norm(base + step_output),
                    min=torch.finfo(r0.dtype).tiny):
                converged = True
                break
        if not converged:
            solvers._raise_solver_error(
                "Matrix-free phi_1 action did not converge within "
                f"{solvers._MATRIX_FREE_TAYLOR_MAX_TERMS} Taylor terms.",
                diagnostics,
            )
        output = step_output
    return output


def _chebyshev_delta(linear_map, r0, scale, coefficients, spectral_bound, diagnostics):
    """solvers._chebyshev_affine_flow_action on Delta from zero, with an in-place recurrence."""
    degree = len(coefficients) - 1
    diagnostics['decoder_chebyshev_degree'] = degree
    diagnostics['decoder_chebyshev_spectral_bound'] = spectral_bound
    diagnostics['decoder_chebyshev_interval_max'] = scale * spectral_bound
    diagnostics['decoder_chebyshev_coefficient_tail'] = (
        coefficients[max(0, degree - 3):].abs().sum()
        / torch.clamp(coefficients.abs().sum(), min=torch.finfo(coefficients.dtype).tiny)
    ).item()
    coefficients = coefficients.tolist()
    previous = r0  # drive - A 0
    output = previous * coefficients[0]
    if degree >= 1:
        current = linear_map(previous).mul_(2.0 / spectral_bound).sub_(previous)
        _count_application(diagnostics)
        output.add_(current, alpha=coefficients[1])
        for index in range(2, degree + 1):
            following = linear_map(current).mul_(4.0 / spectral_bound)
            following.sub_(current, alpha=2.0).sub_(previous)
            _count_application(diagnostics)
            output.add_(following, alpha=coefficients[index])
            previous, current = current, following
    return output.mul_(scale)


class FastNGD:
    """Fast ETD1 rollouts and parameter updates bound to one BeFOND model."""

    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg
        options = model.config
        if (options.inference_integrator != 'etd1' or options.t_inner != 1
                or (options.inference_prior_mix != 'logit' and options.inference_prior_retention not in (0, 1))
                or cfg.ngd_decoder_solver != 'matrix_free_phi1_auto' or cfg.ngd_decoder_metric != 'prior'):
            raise ValueError("Fast NGD requires etd1, t_inner=1, logit prior mixing (or retention 0/1), "
                             "the prior metric and the matrix_free_phi1_auto solver.")
        weight = model.decoder
        self.mm_dtype = weight.dtype
        self.mm = torch.mm
        if cfg.ngd_fast_mm_dtype == 'bf16':
            if weight.device.type != "cuda" or weight.dtype != torch.float32 or not torch.cuda.is_bf16_supported():
                raise ValueError("Fast BF16 products require BF16-capable CUDA and FP32 weights. "
                                 "Set train.ngd_fast_mm_dtype=fp32 for CPU.")
            self.mm_dtype = torch.bfloat16
            probe = weight.new_zeros((1, 1))
            try:
                _bf16_mm(probe, probe)
                self.mm = _bf16_mm
            except TypeError:
                warnings.warn("This PyTorch version uses a slower FP32 accumulation fallback for "
                              "BF16 operands. Upgrade PyTorch for native torch.mm(out_dtype=...).",
                              RuntimeWarning, stacklevel=2)
                self.mm = _portable_bf16_mm
        self.step = torch.compile(_step, dynamic=True) if weight.is_cuda else _step
        self.movement = torch.compile(_movement, dynamic=True) if weight.is_cuda else _movement
        self._cache_key = None

    def constants(self):
        weight, logvar = self.model.decoder, self.model.log_variance
        key = (weight._version, weight.data_ptr(), logvar._version, logvar.data_ptr())
        if key != self._cache_key:
            self._constants = None  # Release the previous decoder before allocating its replacement.
            phi = weight.to(self.mm_dtype)
            phi_t = phi.T.contiguous()
            low_t = None if self.mm_dtype == weight.dtype else (weight.T - phi_t.float()).to(self.mm_dtype)
            precision = self.model.variance.reciprocal()
            diagonal = (weight.square() * precision[:, None]).sum(0)
            self._constants = phi, phi_t, low_t, precision, diagonal
            self._cache_key = key
        return self._constants

    def frames(self, x, beta, steps=None):
        """Yield every frame for adaptive stopping, or only the requested final frame."""
        model = self.model
        phi, phi_t, _, precision, diagonal = self.constants()
        centered = x if model.bias is None else x - model.bias
        logits = model.initial_logits(len(x))
        gain = inference_gain("etd1", model.config.inference_h, beta)
        mean = torch.exp(-F.softplus(-logits)).to(self.mm_dtype)
        depth = 0
        while steps is None or depth < steps:
            depth += 1
            data = self.mm((centered - self.mm(mean, phi_t)) * precision, phi)
            logits, reference, mean = self.step(
                logits, data, diagonal, model.prior_logits,
                model.config.inference_prior_retention, beta, gain, self.mm_dtype, depth == steps)
            if steps is None or depth == steps:
                yield logits, reference, gain

    def infer(self, x, *, steps, beta):
        if steps < 1:
            raise ValueError("steps must be positive")
        logits, reference, gain = next(self.frames(x, beta, steps))
        if not torch.isfinite(logits).all():
            raise ValueError("Fast inference produced nonfinite logits.")
        mean, variance = bernoulli_moments(logits)
        return _FastPosterior(logits, reference, mean, variance, gain)

    def _decoder_delta(
            self, weight_t, mean, variance, residual, prior_mean, prior_variance,
            scale, fisher_damping, taylor_max_applications,
            chebyshev_tolerance, chebyshev_max_degree, ):
        """Delta = Phi_new^T - Phi^T of solvers._batch_decoder_ngd_update_matrix_free_phi1_auto."""
        diagnostics = solvers._new_decoder_solver_diagnostics()
        if scale == 0.0:
            return torch.zeros_like(weight_t), diagnostics
        if scale < 0.0:
            raise ValueError("Automatic phi_1 action requires a non-negative scale.")
        posterior = _PosteriorMoment(mean, variance, self.mm_dtype, self.mm)
        prior = _PriorMoment(prior_mean, prior_variance, fisher_damping)
        # r0 = drive - A Phi^T = E_prior^-1 (E[z R^T] - diag(mean Var z) Phi^T)
        r0 = self.mm(posterior.factor_t, residual).mul_(1.0 / mean.shape[0])
        prior.solve_(r0.addcmul_(posterior.diagonal[:, None], weight_t, value=-1.0))

        def linear_map(rhs):
            return prior.solve_(posterior.matmul(rhs))

        radius = solvers._bound_decoder_operator_radius(posterior, prior, diagnostics)
        diagnostics['decoder_operator_radius'] = radius
        n_steps, predicted = solvers._predict_taylor_affine_work(
            radius=radius, scale=scale, dtype=r0.dtype)
        diagnostics['decoder_auto_predicted_taylor_steps'] = n_steps
        diagnostics['decoder_auto_predicted_taylor_applications'] = predicted
        if (n_steps <= solvers._MATRIX_FREE_MAX_SCALING_STEPS
                and predicted <= taylor_max_applications):
            delta = _taylor_delta(linear_map, weight_t, r0, scale, diagnostics, radius)
        else:
            diagnostics['decoder_auto_used_chebyshev'] = 1
            if radius == 0.0:
                delta = r0.mul_(scale)
            else:
                spectral_bound = solvers._MATRIX_FREE_CHEBYSHEV_SAFETY_FACTOR * radius
                coefficients, _ = solvers._adaptive_chebyshev_phi1_coefficients(
                    interval_max=scale * spectral_bound,
                    tolerance=chebyshev_tolerance,
                    max_degree=chebyshev_max_degree,
                    dtype=r0.dtype,
                    device=r0.device,
                    diagnostics=diagnostics,
                )
                delta = _chebyshev_delta(
                    linear_map, r0, scale, coefficients, spectral_bound, diagnostics)
        if not torch.isfinite(delta).all():
            solvers._raise_solver_error(
                "Matrix-free phi_1 action is not finite.", diagnostics)
        return delta, diagnostics

    @torch.no_grad()
    def update(self, x, result, rate, *, variance_rate, bias_rate, report):
        model, cfg = self.model, self.cfg
        phi, phi_t, low_t, precision, diagonal = self.constants()
        mean, variance = result.mean, result.variance
        centered = x if model.bias is None else x - model.bias
        prediction = self.mm(mean, phi_t)
        if low_t is not None:
            prediction += self.mm(mean, low_t)
        residual = centered - prediction
        del prediction
        fit_variance = model.config.fit_dec_var and variance_rate != 0
        if fit_variance or report:
            var_target = (residual.square() + self.mm(variance, model.decoder.T.square())).mean(0)
        p, v = bernoulli_moments(model.prior_logits)
        delta, stats = self._decoder_delta(
            model.decoder.T, mean, variance, residual, p, v, rate * cfg.ngd_delta_t,
            cfg.ngd_fisher_damping, cfg.ngd_phi1_auto_taylor_max_applications,
            cfg.ngd_phi1_auto_chebyshev_tolerance, cfg.ngd_phi1_auto_chebyshev_max_degree)
        new_bias = None
        if model.bias is not None:
            direction = self.mm(residual * precision, phi)
            direction -= 0.5 * diagonal * ((-result.logits).sigmoid() - mean)
            direction -= cfg.kl_beta * (result.logits - result.reference_logits)
            target = model.bias + residual.mean(0) - result.inference_gain * self.mm(
                variance * direction, phi_t).mean(0)
            if model.bias.numel() == 1:
                target = (target * precision).sum() / precision.expand_as(target).sum()
            new_bias = exponential_relaxation(model.bias, target, bias_rate, cfg.ngd_delta_t)
        new_variance = None
        if fit_variance:
            target = var_target if model.log_variance.numel() > 1 else var_target.mean()
            new_variance = exponential_relaxation(model.variance, target, variance_rate, cfg.ngd_delta_t)
            if not torch.isfinite(new_variance).all() or (new_variance <= 0).any():
                raise ValueError("Observation variance must stay finite and positive.")
        if report:
            change = delta.new_zeros(()) if new_bias is None else (new_bias - model.bias).norm()
            scalars = torch.stack([delta.norm(), change, var_target.mean(), var_target.max()]).tolist()
            stats.update(zip(("phi_delta_norm", "bias_delta_norm", "var_target_mean", "var_target_max"), scalars))
        model.decoder.add_(delta.T)
        if new_bias is not None:
            model.bias.copy_(new_bias)
        if new_variance is not None:
            model.log_variance.copy_(new_variance.log())
        return stats
