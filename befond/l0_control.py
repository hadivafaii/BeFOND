"""Opt-in L0 target for Bernoulli NGD training (``l0_target``).

A Bernoulli latent's magnitude is its decoder-column norm. At a converged
posterior it fires roughly when the projection of the data on its direction
exceeds half that norm, so the norms set the sparsity; the prior mostly sets
where each rollout starts. The trainer therefore steers L0 with one global
gauge on the decoder norms, in two steps:

* ``step_gauge``: at each prior-update event, one slow integral step on the
  log gauge from the evaluation readout L0 of the incoming batch. The trainer
  rescales every atom by the change and scales the soft norm target with it.
* ``calibrate``: after training, with the dictionary frozen, bisect one offset
  added to all prior logits until the readout L0 is within tolerance of the
  target; if no offset reaches it, one global rescaling of the decoder.
"""
import math

import torch


def step_gauge(gauge, l0, target, gain, max_step, bounds):
    """One integral step on the log gauge (larger gauge, larger norms, lower L0)."""
    error = math.log(max(float(l0), 0.5)) - math.log(target)
    move = max(-max_step, min(max_step, gain * error))
    return min(bounds[1], max(bounds[0], gauge * math.exp(move)))


def _bisect(measure_at, target, step, limit, tol, iters, increasing):
    """Solve measure_at(x) == target for monotone measure_at: bracket by doubling from 0, then bisect."""
    trials = []

    def at(x):
        trials.append([x, float(measure_at(x))])
        return trials[-1][1]

    def below(value):  # on the side of the target that a larger x leaves
        return value < target if increasing else value > target

    def reached():
        return abs(trials[-1][1] / target - 1.0) <= tol

    lo, hi = (0.0, None) if below(at(0.0)) else (None, 0.0)
    direction = 1.0 if hi is None else -1.0
    while not reached() and (lo is None or hi is None) and step <= limit:
        x = direction * step
        if below(at(x)):
            lo = x
        else:
            hi = x
        step *= 2.0
    for _ in range(iters):
        if reached() or lo is None or hi is None:
            break
        x = 0.5 * (lo + hi)
        if below(at(x)):
            lo = x
        else:
            hi = x
    best = min(trials, key=lambda trial: abs(trial[1] / target - 1.0))
    return best[0], best[1], trials


@torch.no_grad()
def calibrate(
        measure, prior_logits, decoder, target,
        tol=0.003, max_offset=40.0, max_log_scale=0.2, iters=20):
    """Move the readout L0 onto ``target`` with the dictionary frozen.

    ``measure()`` returns the readout L0 of the current model on fixed samples.
    ``prior_logits`` and ``decoder`` are changed in place and left at the best
    setting found. Returns a record of the search.
    """
    base_logits = prior_logits.detach().clone()

    def with_offset(offset):
        prior_logits.copy_(base_logits + offset)
        return measure()

    try:
        offset, l0, trials = _bisect(
            with_offset, target, 1.0, max_offset, tol, iters, increasing=True)
    except Exception:
        prior_logits.copy_(base_logits)
        raise
    prior_logits.copy_(base_logits + offset)
    record = {
        'target': target, 'prior_logit_offset': offset, 'decoder_log_scale': 0.0,
        'l0': l0, 'trials': trials,
    }
    if abs(l0 / target - 1.0) > tol:
        # Larger norms lower L0. The best prior offset is kept.
        base_decoder = decoder.detach().clone()

        def with_scale(log_scale):
            decoder.copy_(base_decoder * math.exp(log_scale))
            return measure()

        try:
            log_scale, l0, trials = _bisect(
                with_scale, target, 0.01, max_log_scale, tol, iters, increasing=False)
        except Exception:
            prior_logits.copy_(base_logits)
            decoder.copy_(base_decoder)
            raise
        decoder.copy_(base_decoder * math.exp(log_scale))
        record.update(decoder_log_scale=log_scale, l0=l0, decoder_trials=trials)
    record['within_tol'] = abs(l0 / target - 1.0) <= tol
    return record


class L0Controller:
    """Maintain the shared norm scale and its checkpointed calibration record."""

    def __init__(self, cfg, evaluation, model, fast, state, start):
        self.cfg = cfg
        self.model = model
        self.infer = fast.infer if fast else model.infer
        self.steps = evaluation.get("steps", model.config.t_outer)
        self.state = state or {"gauge": 1.0, "updates": 0, "l0": None, "calibration": None}
        if self.state["updates"] != start // cfg.ngd_prior_update_every:
            raise ValueError("Checkpoint L0 controller state does not match its update count")

    def advance(self, step, x, rate):
        cfg = self.cfg
        event, remainder = divmod(step + 1, cfg.ngd_prior_update_every)
        if remainder:
            return {}
        result = self.infer(x[:cfg.l0_control_n_samples], steps=self.steps, beta=cfg.kl_beta)
        l0 = (result.mean > 0.5).sum(-1).float().mean().item()
        gain = cfg.l0_control_gain
        if cfg.l0_control_lr_scaled:
            gain *= rate / cfg.lr
        previous = self.state["gauge"]
        gauge = step_gauge(previous, l0, cfg.l0_target, gain, cfg.l0_control_max_step, cfg.l0_control_bounds)
        self.model.decoder.mul_(gauge / previous)
        self.state.update(gauge=gauge, updates=event, l0=l0)
        return {"l0_control/l0": l0, "l0_control/gauge": gauge}

    def finish(self, source):
        cfg = self.cfg
        count = cfg.l0_calibration_n_samples
        size = min(cfg.eval_batch_size, count)
        # Request full-sized blocks so that sources using step * batch_size
        # address the last partial block correctly. Trials see identical inputs.
        batches = [source.sample(size, index, stream="validation")[:count - offset].detach().cpu()
                   for index, offset in enumerate(range(0, count, size))]
        observed = sum(len(batch) for batch in batches)
        if not observed:
            raise ValueError("Final L0 calibration needs a nonempty validation split")

        def measure():
            active = 0
            for batch in batches:
                result = self.model.infer(batch.to(self.model.decoder.device),
                                          steps=self.steps, beta=cfg.kl_beta)
                active += int((result.mean > 0.5).sum())
            return active / observed

        record = calibrate(measure, self.model.prior_logits, self.model.decoder, cfg.l0_target)
        record.update(split="validation", n_samples=observed, steps=self.steps)
        self.state["gauge"] *= math.exp(record["decoder_log_scale"])
        self.state["calibration"] = record
        return {f"l0_control/calibration_{key}": record[key]
                for key in ("l0", "prior_logit_offset", "decoder_log_scale", "within_tol")}
