"""Evaluate a frozen BeFOND checkpoint on the layer-12 Gemma benchmarks."""

import argparse
from filelock import FileLock
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import torch

from befond.checkpoints import load_checkpoint
from befond.config import load_config, json_ready
from befond.data.files import sha256_file
from befond.data.gemma import load_gemma
from befond.data.gemma_spec import MODEL_REVISION, SAEBENCH_COMMIT
from befond.evaluation.adapter import BeFONDAdapter, checkpoint_normalizer
from befond.evaluation.protocol import _save_json, _seed, identity


FAMILIES = ("diagnostics", "core", "probe", "sae_probes", "ravel", "absorption", "scr", "tpp")


def configure_inference(model, evaluation):
    """Apply recorded evaluation overrides without changing training settings."""
    fields = ("t_inner", "inference_h", "inference_prior_retention")
    overrides = {key: evaluation[key] for key in fields if key in evaluation}
    model.config = replace(model.config, **overrides)


def run_family(family, settings, adapter, output, cache, variant, checkpoint_hash, force):
    # Key raw inputs/probes independently of SAE weights, which differ across runs.
    protocol_key = identity(dict(model=MODEL_REVISION, upstream=SAEBENCH_COMMIT,
                                 seed=settings.seed, llm_batch_size=settings.llm_batch_size))
    cache = cache / family / protocol_key
    directory = output / family
    directory.mkdir(parents=True, exist_ok=True)
    _seed(settings.seed)
    if family == "sae_probes":
        from befond.evaluation.sae_probes import sae_probes_config, run_sae_probes
        models = []
        def get_model():
            if not models:
                models.append(load_gemma(adapter.device))
            return models[0]
        return run_sae_probes(sae_probes_config(settings), adapter, get_model, cache,
                              directory, variant, force=force)
    if family == "ravel":
        from befond.evaluation.ravel import (
            ravel_config, ravel_tasks, run_ravel, merge_ravel, load_ravel_model)
        protocol = ravel_config(settings)
        llm = load_ravel_model(adapter.device)
        results = {}
        for entity, task in ravel_tasks(protocol).items():
            path = directory / f"{entity}.json"
            if path.exists() and not force:
                results[entity] = json.loads(path.read_text())
            else:
                results[entity] = run_ravel(task, adapter, llm, cache, variant)
                _save_json(path, results[entity])
        return merge_ravel(protocol, results)
    if family == "diagnostics":
        from befond.evaluation.diagnostics import DiagnosticConfig, run_diagnostics
        config = DiagnosticConfig(prompts=settings.diagnostic_prompts,
                                  batch_size=settings.llm_batch_size, random_seed=settings.seed)
        return run_diagnostics(config, adapter, lambda: load_gemma(adapter.device),
                               cache / identity(asdict(config)), directory,
                               checkpoint_sha256=checkpoint_hash)
    llm = load_gemma(adapter.device)
    if family == "core":
        from befond.evaluation.core import core_config, run_core
        return run_core(core_config(settings), adapter, llm, decoder_cosines=False)
    if family == "probe":
        from befond.evaluation.sparse_probe import run_sparse_probe
        return run_sparse_probe(settings, adapter, llm, cache / str(adapter.device), variant)
    from befond.evaluation.benchmarks import benchmark_configs, prepare_benchmark_cache, run_benchmark
    protocol = benchmark_configs(settings)[family]
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / "prepare.lock"):
        prepare_benchmark_cache(family, protocol, llm, str(adapter.device), cache)
    return run_benchmark(family, protocol, adapter, llm, cache, directory, variant, force)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/gemma/evaluation"))
    parser.add_argument("--evals", nargs="+", choices=FAMILIES)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--microbatch-size", type=int)
    parser.add_argument("--llm-batch-size", type=int, default=32)
    parser.add_argument("--diagnostic-prompts", type=int, default=512)
    parser.add_argument("--target-l0", type=float, help="Calibrate a frozen logit threshold on reserved tokens.")
    parser.add_argument("--calibration-tokens", type=int, default=8192)
    parser.add_argument("--data-dir", type=Path, help="Prepared calibration activation cache.")
    parser.add_argument("--sae-probes-datasets", nargs="+")
    parser.add_argument("--wandb-source", help="Publish summary to the Explorer for entity/project/training_run_id.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if min(args.llm_batch_size, args.diagnostic_prompts, args.calibration_tokens) < 1:
        parser.error("Batch size, prompt count and calibration token count must be positive.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, metadata = load_checkpoint(args.checkpoint, args.device)
    config = load_config(args.config) if args.config else metadata.get("config")
    if config is None:
        parser.error("This checkpoint needs an explicit --config with normalization/evaluation settings.")
    evaluation, data = config["evaluation"], config["data"]
    configure_inference(model, evaluation)
    normalizer = checkpoint_normalizer(args.checkpoint, model, data)
    adapter = BeFONDAdapter(model, normalizer,
                            steps=evaluation["steps"] if args.steps is None else args.steps,
                            beta=config["train"]["kl_beta"],
                            microbatch_size=evaluation.get("microbatch_size", 256)
                                if args.microbatch_size is None else args.microbatch_size,
                            readout=evaluation.get("readout", "posterior_threshold"),
                            input_scale=data.get("input_scale", 1.0))
    settings = SimpleNamespace(seed=evaluation.get("seed", 42),
                               ravel_batch_size=evaluation.get("ravel_batch_size", 32),
                               llm_batch_size=args.llm_batch_size, diagnostic_prompts=args.diagnostic_prompts,
                               sae_probes_datasets=args.sae_probes_datasets)
    families = args.evals or evaluation.get("evals", ["sae_probes", "ravel"])
    if not set(families) <= set(FAMILIES):
        parser.error("Unknown evaluation family in config.")
    weight_path = args.checkpoint / "model.pt" if args.checkpoint.is_dir() else args.checkpoint
    checkpoint_hash = sha256_file(weight_path)
    # Including the weight digest prevents accidental reuse when checkpoint.pt is overwritten.
    manifest = dict(checkpoint_sha256=checkpoint_hash, config=config, steps=adapter.steps,
                    microbatch_size=adapter.microbatch_size, model_config=asdict(model.config),
                    normalization=normalizer.manifest, readout=adapter.readout,
                    dtype=str(adapter.dtype), settings=vars(settings))
    if args.target_l0 is not None:
        from befond.data.activation_cache import CachedGemmaActivationSource
        from befond.evaluation.readout import calibrate_natural_threshold_streaming
        data_dir = Path(args.data_dir or data["path"]).expanduser()
        expected = data.get("prepared_manifest_sha256")
        if expected and sha256_file(data_dir / "prepared_data_manifest.json") != expected:
            raise ValueError("Calibration data differ from the pinned reference split.")
        source = CachedGemmaActivationSource(data_dir, 'calibration', args.device)
        def states():
            for batch in source.iter_activations(adapter.microbatch_size, args.calibration_tokens):
                yield adapter.infer_batch(batch).logits
        threshold = calibrate_natural_threshold_streaming(states, target_mean_l0=args.target_l0,
                        num_samples=args.calibration_tokens, n_latents=adapter.cfg.d_sae)
        adapter.threshold, adapter.readout = threshold.threshold, "natural_threshold"
        manifest.update(readout=adapter.readout, calibration=threshold.to_dict(),
                        calibration_split=source.split_manifest)
    manifest = json_ready(manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / "evaluation.lock"):
        manifest_path = args.output / "evaluation_config.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Output directory belongs to a different checkpoint or evaluation configuration.")
        _save_json(manifest_path, manifest)
        variant = "befond-" + identity(manifest)[:20]
        for family in families:
            result_path = args.output / f"{family}.json"
            if result_path.exists() and not args.force:
                print(f"Reusing {result_path}")
                continue
            result = run_family(family, settings, adapter, args.output, args.cache, variant,
                                checkpoint_hash, args.force)
            _save_json(result_path, result)
            print(f"Saved {result_path}")
        if args.wandb_source:
            from befond.evaluation.reporting import publish_summary
            step = metadata.get("step", metadata.get("research_metadata", {}).get("global_step"))
            publish_summary(args.wandb_source, args.output, manifest, step, families)


if __name__ == "__main__":
    main()
