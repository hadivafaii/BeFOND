"""NGD learning: infer a minibatch, update the model once, then fit the prior.

Training never differentiates through inference. The baseline prior has its own
data stream and longer rollouts; it is distinct from the rolling reference used
inside each input's inference trajectory.
"""

import argparse
import json
import math
from collections import deque
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch

from .checkpoints import load_checkpoint, save_checkpoint, save_pretrained
from .config import (LOGGING_DEFAULTS, TrainConfig, compact_settings, json_ready,
                     load_config, resolve_config, write_config)
from .horizon import horizon_probabilities
from .inference import bernoulli_kl
from .learning import prior_logits_from_mean, project_prior_mean, update_prior_
from .distributed import (all_accept, barrier, cleanup_distributed, init_distributed,
                          infer_distributed, is_distributed, is_main_process, sample_partitioned,
                          reduce_sum_and_count, update_parameters_distributed_, weighted_mean)
from .model import BeFOND, ModelConfig
from .schedules import LRSchedule


@torch.no_grad()
def regularize_decoder_(model, cfg, step, step_size, gauge=1.0):
    """Integrate the original radial norm penalty after the NGD update."""
    if cfg.decoder_norm_method == "none":
        return
    norms = model.decoder.T.contiguous().norm(dim=1)
    safe = norms.clamp_min(1e-12)
    target = cfg.decoder_norm_target
    if cfg.decoder_norm_method == "clip":
        lower, upper = target if isinstance(target, (list, tuple)) else (target, target)
        factor = safe.clamp(lower, upper) / safe
    else:
        target *= gauge
        anneal_steps = math.ceil(cfg.train_steps * cfg.decoder_norm_lamb_anneal_portion)
        fraction = min(step / max(anneal_steps - 1, 1), 1) if anneal_steps else 1
        strength = cfg.decoder_norm_lamb_start + fraction * (
            cfg.decoder_norm_lamb_end - cfg.decoder_norm_lamb_start)
        exponent = step_size * strength
        deviation = (norms - target).abs()
        radius = 2.0
        quartic_time = (0.5 * (1 - (radius / deviation.clamp_min(radius)).square())).clamp_max(exponent)
        log_retention = (-0.5 * torch.log1p(2 * quartic_time * (deviation / radius).square())
                         - (exponent - quartic_time))
        factor = log_retention.exp() - log_retention.expm1() * target / safe
    model.decoder.mul_(factor.unsqueeze(0))


@torch.no_grad()
def prior_target(model, source, cfg, step, *, fast=None):
    """Infer the baseline-prior target; reject unchecked or unstable rollouts."""
    auto = cfg.ngd_prior_t_outer == "auto"
    maximum = cfg.ngd_prior_t_outer_max if auto else int(cfg.ngd_prior_t_outer)
    threshold = cfg.ngd_prior_kl_threshold
    if isinstance(threshold, (tuple, list)):
        stage = min(step * len(threshold) // cfg.train_steps, len(threshold) - 1)
        threshold = threshold[stage]
    window_size = cfg.ngd_prior_kl_window
    event = step // cfg.ngd_prior_update_every
    rate_sum, count, rejected, depths = None, 0, False, []
    accept_step = all_accept if is_distributed() else None
    for index in range(cfg.ngd_prior_n_batches):
        x = sample_partitioned(source, cfg.ngd_prior_batch_size or cfg.batch_size,
                               event * cfg.ngd_prior_n_batches + index, stream="prior")
        logits = model.initial_logits(len(x))
        if fast is None:
            drive, diagonal = model.inference_terms(x)
        else:
            frames = fast.frames(x, cfg.kl_beta)
        window, passing = deque(maxlen=window_size), 0
        for depth in range(1, maximum + 1):
            previous = logits
            if fast is None:
                result = model.inference_step(x, previous, beta=cfg.kl_beta,
                                              drive=drive, gram_diagonal=diagonal,
                                              accept_step=accept_step)
                logits = result.logits
            else:
                logits, _, _ = next(frames)
            if auto and depth > window_size:
                movement = (bernoulli_kl(logits, previous).sum(-1).mean() if fast is None
                            else fast.movement(logits, previous))
                window.append(weighted_mean(movement, len(x)).item())
                if len(window) == window_size:
                    average = sum(window) / window_size
                    passing = passing + 1 if math.isfinite(average) and average <= threshold else 0
                    if passing >= 3:
                        break
        if auto:
            checked = len(window) == window_size
            final = window[-1] if checked else math.nan
            average = sum(window) / window_size if checked else math.nan
            rejected |= any(not math.isfinite(value) or
                            value / model.config.num_latents >= cfg.ngd_prior_kl_reject_threshold
                            for value in (final, average))
        current = (result.mean if fast is None else logits.sigmoid()).sum(0)
        rate_sum = current if rate_sum is None else rate_sum + current
        count += len(x)
        depths.append(depth)
    if is_distributed():
        rate_sum, global_count = reduce_sum_and_count(rate_sum, count)
        count = int(global_count.item())
    return rate_sum / count, {"prior_rejected": int(rejected),
                              "prior_inference_steps": sum(depths) / len(depths),
                              "prior_examples": count}


@torch.no_grad()
def evaluate(model, source, cfg, evaluation, sample_count=None):
    totals = {}
    count = 0
    steps = evaluation.get("steps", model.config.t_outer)
    if sample_count is None:
        steps = evaluation.get("validation_steps", steps)
    sample_count = sample_count or cfg.eval_batch_size * cfg.eval_n_batches
    for index, offset in enumerate(range(0, sample_count, cfg.eval_batch_size)):
        x = source.sample(min(cfg.eval_batch_size, sample_count - offset), index, stream="validation")
        result = model.infer(x, steps=steps, beta=cfg.kl_beta)
        metrics = model.loss(x, result, cfg.kl_beta)
        metrics["l0"] = (result.mean > 0.5).sum(-1).to(x.dtype)
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + value.sum().item()
        count += len(x)
    return {f"eval/{name}": value / count for name, value in totals.items()}


def wandb_project_dir(project):
    """Each project owns its runtime logs outside the checkout and checkpoints."""
    return Path.home() / "Projects" / project / "wandb"


def _open_wandb(config):
    options = config.get("logging", {})
    if not options.get("wandb", False):
        return None
    import wandb
    project = options.get("project", "BeFOND")
    directory = wandb_project_dir(project)
    directory.mkdir(parents=True, exist_ok=True)
    return wandb.init(project=project, entity=options.get("entity"), dir=str(directory),
                      config=json_ready(config), name=options.get("name"))


@contextmanager
def _gemma_reference_precision(device):
    """Use the rebuttal's FP32 reference arithmetic for the duration of the fit."""
    precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        with torch.autocast(torch.device(device).type, enabled=False):
            yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.set_float32_matmul_precision(precision)


@torch.no_grad()
def train(config, output_dir, device="cpu", resume=None, *, source=None):
    """Run one experiment and return the trained model.

    Data sources expose sample(batch_size, step, stream), making training/prior/
    validation streams explicit. An optional source state is saved on resume.
    ``stop_after_updates`` stops at an absolute update count without shortening
    the learning-rate schedule, so staged runs match uninterrupted training.
    """
    config = resolve_config(config)
    reference_gemma = (config.get("data", {}).get("kind") == "gemma" and
                       config["train"]["ngd_backend"] == "reference")
    with _gemma_reference_precision(device) if reference_gemma else nullcontext():
        return _train(config, output_dir, device, resume, source)


def _train(config, output_dir, device, resume, source):
    cfg = TrainConfig(**config["train"])
    device = init_distributed(device)
    main_process = is_main_process()
    torch.manual_seed(config["model"]["seed"])
    model = BeFOND(ModelConfig(**config["model"])).to(device)
    start = 0
    state = {}
    if resume is not None:
        model, state = load_checkpoint(resume, device)
        # Fill newly introduced options with their defaults on older checkpoints.
        saved_config = resolve_config(state["config"])
        for section in ("model", "train", "data"):
            expected, actual = dict(json_ready(config[section])), dict(json_ready(saved_config[section]))
            if section == "train":
                for key in ("stop_after_updates", "eval_freq", "chkpt_freq", "log_freq", "keep_step_checkpoints"):
                    expected.pop(key, None)
                    actual.pop(key, None)
            if expected != actual:
                raise ValueError(f"Resume {section} configuration differs from the checkpoint")
        start = state["step"]
        torch.set_rng_state(state["torch_rng_state"])
        if device.type == "cuda" and "cuda_rng_state" in state:
            torch.cuda.set_rng_state(state["cuda_rng_state"], device)
    fast = None
    if cfg.ngd_backend == "fast":
        if is_distributed():
            raise ValueError("Fast NGD requires single-device training")
        from .fast import FastNGD
        fast = FastNGD(model, cfg)
    control = None
    if cfg.l0_target is not None:
        if cfg.l0_target >= model.config.num_latents or is_distributed():
            raise ValueError("L0 control requires one device and a target below num_latents")
        from .l0_control import L0Controller
        control = L0Controller(cfg, config.get("evaluation", {}), model, fast, state.get("l0_control"), start)
    if source is None:
        from .data import make_source
        source = make_source(config, device=device, planned_tokens=cfg.train_steps * cfg.batch_size)
    if state.get("source_state") is not None:
        source.load_state_dict(state["source_state"])
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not resume and (output_dir / "checkpoint.pt").exists():
        raise FileExistsError("Output contains a checkpoint; use --resume or a new output directory")
    if cfg.keep_step_checkpoints and any(
            int(file.stem.split("-")[-1]) > start for file in
            (output_dir / "checkpoints").glob("checkpoint-[0-9]*.pt")):
        raise FileExistsError("Output contains later step checkpoints; resume into a new output directory")

    def checkpoint(step, *, retain=True):
        save_checkpoint(model, output_dir / "checkpoint.pt", config=config, step=step,
                        source_state=source.state_dict() if hasattr(source, "state_dict") else None,
                        l0_control=control.state if control else None,
                        keep_step_checkpoint=cfg.keep_step_checkpoints and retain)
    if main_process:
        recipe = {**config, "model": compact_settings(model.config, keep=("seed", "inference_integrator")),
                  "train": compact_settings(cfg, keep=("train_steps",))}
        logging = {k: v for k, v in config["logging"].items()
                   if k not in LOGGING_DEFAULTS or v != LOGGING_DEFAULTS[k]}
        if logging:
            recipe["logging"] = logging
        else:
            del recipe["logging"]
        write_config(output_dir / "config.json", recipe)
    probabilities = horizon_probabilities(model.config.t_outer, cfg.horizon_dist)
    schedule = LRSchedule(cfg.scheduler_type, cfg.lr, cfg.lr_min, cfg.train_steps,
                          cfg.warmup_portion, cfg.warm_restart, cfg.warm_restart_peak_mult)
    if start == 0:
        if cfg.initial_decoder_norm is not None:
            model.decoder.mul_(cfg.initial_decoder_norm / model.decoder.norm(dim=0).clamp_min(1e-12))
        elif cfg.decoder_norm_method == "soft" and model.config.init_scale is None:
            # The research decoder stored atoms in contiguous rows.
            norms = model.decoder.T.contiguous().norm(dim=1)
            zero = norms == 0
            model.decoder[0, zero] = 1.0
            norms[zero] = 1.0
            model.decoder.div_(norms).mul_(cfg.decoder_norm_target)
        prior = model.prior
        projected = project_prior_mean(prior, cfg.r0_budget, cfg.r0_floor)
        if not torch.equal(projected, prior):
            model.prior_logits.copy_(prior_logits_from_mean(projected))
    run = _open_wandb(config) if main_process else None
    stop = min(cfg.train_steps, cfg.stop_after_updates or cfg.train_steps)
    completed = start
    try:
        with ((output_dir / "metrics.jsonl").open("a") if main_process else nullcontext()) as log:
            if (start == cfg.train_steps and control and cfg.l0_calibration_n_samples
                    and control.state["calibration"] is None):
                # A prior attempt completed the NGD updates and stopped during calibration.
                metrics = {"step": start, **control.finish(source)}
                log.write(json.dumps(metrics) + "\n")
                if run is not None:
                    run.log(metrics, step=start)
            for step in range(start, stop):
                x = sample_partitioned(source, cfg.batch_size, step, stream="train")
                rng = np.random.default_rng([model.config.seed, step])
                depth = int(rng.choice(model.config.t_outer, p=probabilities)) + 1
                rate = schedule(step)
                control_metrics = control.advance(step, x, rate) if control else {}
                report = bool(control_metrics or (step + 1) % cfg.log_freq == 0 or step + 1 == stop)
                result = (infer_distributed(model, x, steps=depth, beta=cfg.kl_beta)
                          if fast is None else fast.infer(x, steps=depth, beta=cfg.kl_beta))
                metrics = {}
                if fast is None or report:
                    losses = model.loss(x, result, cfg.kl_beta)
                    averages = weighted_mean(torch.stack([value.mean() for value in losses.values()]), len(x))
                    metrics = dict(zip(losses, averages.tolist()))
                frozen = (cfg.ngd_freeze_variance_after is not None and
                          step >= cfg.ngd_freeze_variance_after and
                          (cfg.ngd_freeze_variance_scope == "all" or depth > 1))
                variance_rate = 0.0 if frozen else rate * cfg.ngd_lr_sigma_mult
                bias_rate = rate * cfg.ngd_lr_bias_mult
                if fast is None:
                    update = update_parameters_distributed_(
                        model, x, result, rate, beta=cfg.kl_beta, variance_rate=variance_rate,
                        bias_rate=bias_rate, delta_t=cfg.ngd_delta_t,
                        decoder_metric=cfg.ngd_decoder_metric, decoder_solver=cfg.ngd_decoder_solver,
                        fisher_damping=cfg.ngd_fisher_damping, chebyshev_degree=cfg.ngd_chebyshev_degree,
                        phi1_auto_taylor_max_applications=cfg.ngd_phi1_auto_taylor_max_applications,
                        phi1_auto_chebyshev_tolerance=cfg.ngd_phi1_auto_chebyshev_tolerance,
                        phi1_auto_chebyshev_max_degree=cfg.ngd_phi1_auto_chebyshev_max_degree)
                else:
                    update = fast.update(x, result, rate, variance_rate=variance_rate,
                                         bias_rate=bias_rate, report=report)
                del result  # Release the training posterior before the independent prior rollouts.
                regularize_decoder_(model, cfg, step, rate * cfg.ngd_delta_t,
                                    gauge=control.state["gauge"] if control else 1.0)
                if (model.config.fit_prior and rate * cfg.ngd_lr_prior_mult > 0 and
                        cfg.kl_beta > 0 and (step + 1) % cfg.ngd_prior_update_every == 0):
                    target, prior_stats = prior_target(model, source, cfg, step, fast=fast)
                    if not prior_stats["prior_rejected"]:
                        prior_stats.update(update_prior_(model, target,
                            rate * cfg.ngd_lr_prior_mult, cfg.kl_beta, cfg.ngd_delta_t,
                            budget=cfg.r0_budget, floor=cfg.r0_floor))
                    metrics.update(prior_stats)
                completed = step + 1
                if control and completed == cfg.train_steps and cfg.l0_calibration_n_samples:
                    # Persist the final optimizer state before a potentially long search.
                    # Only the calibrated weights become the retained final checkpoint.
                    checkpoint(completed, retain=False)
                    control_metrics.update(control.finish(source))
                metrics.update(control_metrics)
                metrics.update(step=completed, lr=rate, inference_steps=depth)
                metrics.update({key: float(value) for key, value in update.items()
                                if isinstance(value, (int, float)) or torch.is_tensor(value) and value.numel() == 1})
                if main_process and cfg.eval_freq and completed % cfg.eval_freq == 0:
                    metrics.update(evaluate(model, source, cfg, config.get("evaluation", {})))
                if main_process and report:
                    log.write(json.dumps(metrics) + "\n")
                    log.flush()
                    print(f"step={completed} free_energy={metrics['free_energy']:.5g} lr={rate:.4g}", flush=True)
                    if run is not None:
                        run.log(metrics, step=completed)
                if main_process and cfg.chkpt_freq and completed % cfg.chkpt_freq == 0 and completed < stop:
                    checkpoint(completed)
                barrier()
        if main_process:
            if completed == cfg.train_steps and cfg.eval_final_n_samples is not None:
                final_metrics = evaluate(model, source, cfg, config.get("evaluation", {}),
                                         sample_count=cfg.eval_final_n_samples)
                write_config(output_dir / "final_metrics.json", final_metrics)
            checkpoint(completed)
            normalization = None
            if hasattr(source, "normalizer"):
                normalization = output_dir / "normalization.pt"
                torch.save(source.normalizer.state_dict(), normalization)
            save_pretrained(model, output_dir / "pretrained", normalization_path=normalization,
                             metadata={"step": completed, "config": recipe})
        barrier()
    finally:
        if run is not None:
            run.finish()
    return model


def main(default_config=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=default_config, required=default_config is None)
    parser.add_argument("--output", default="outputs/befond")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--show-config", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    if args.show_config:
        print(json.dumps(json_ready(config), indent=2, allow_nan=False))
        return
    try:
        train(config, args.output, args.device, args.resume)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
