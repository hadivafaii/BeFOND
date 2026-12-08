"""Publish compact, source-linked evaluation summaries for the run explorer."""

import json
import math
from numbers import Real
import re

from befond.training import wandb_project_dir
from befond.data.gemma_spec import HOOK_NAME, MODEL_NAME, MODEL_REVISION, SAEBENCH_COMMIT
from .protocol import identity

CORE_NAMES = {
    "ce_loss_score": "loss_recovered", "ce_loss_without_sae": "ce_raw",
    "ce_loss_with_sae": "ce_sae", "ce_loss_with_ablation": "ce_zero",
    "kl_div_score": "kl_score", "kl_div_with_sae": "kl_sae",
    "kl_div_with_ablation": "kl_zero", "explained_variance": "ev_native",
    "explained_variance_legacy": "ev_legacy", "mse": "mse_native",
    "cossim": "cosine", "l2_norm_in": "l2_in", "l2_norm_out": "l2_out",
    "relative_reconstruction_bias": "relative_bias", "frac_alive": "alive_frac",
    "num_alive": "alive_count", "num_dead": "dead_count", "frac_dead": "dead_frac",
    "freq_over_1_percent": "freq_gt1pct", "freq_over_10_percent": "freq_gt10pct",
    "normalized_freq_over_1_percent": "freq_mass_gt1pct",
    "normalized_freq_over_10_percent": "freq_mass_gt10pct",
    "average_max_decoder_cosine_sim": "decoder_max_cosine",
    "total_tokens_eval_reconstruction": "recon_tokens",
    "total_tokens_eval_sparsity_variance": "sparsity_tokens",
}
ABSORPTION_NAMES = {
    "mean_absorption_fraction_score": "fraction", "mean_full_absorption_score": "full",
    "mean_num_split_features": "split_features",
    "std_dev_absorption_fraction_score": "fraction_std",
    "std_dev_full_absorption_score": "full_std",
    "std_dev_num_split_features": "split_features_std",
    "mean_absorption_fraction": "fraction", "full_absorption_rate": "full",
    "num_full_absorption": "full_count", "num_probe_true_positives": "probe_tp",
    "num_split_features": "split_features",
}
def metric_name(name, key):
    if name == "core":
        return CORE_NAMES.get(key, key)
    if name == "absorption":
        return ABSORPTION_NAMES.get(key, key)
    if name == "probe":
        return key.removesuffix("_test_accuracy").replace("_top_", "_top") + (
            "_all" if key in ("sae_test_accuracy", "llm_test_accuracy") else "")
    if name == "sae_probes":
        return key.replace("_top_", "_top").replace("_test_accuracy", "_acc").replace(
            "_test_auc", "_auc").replace("_test_f1", "_f1")
    if name == "scr":
        return key.removeprefix("scr_").replace("metric_threshold_", "top").replace(
            "_threshold_", "_top")
    if name == "tpp":
        match = re.fullmatch(r"tpp_threshold_(\d+)_(total_metric|intended_diff_only|unintended_diff_only)", key)
        if match:
            kind = {"total_metric": "", "intended_diff_only": "intended_",
                "unintended_diff_only": "unintended_"}[match[2]]
            return f"{kind}top{match[1]}"
    return key


def _leaves(values, prefix=""):
    for key, value in values.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from _leaves(value, path)
        elif isinstance(value, Real) and not isinstance(value, bool):
            yield path, value


def publish_summary(source, output, manifest, checkpoint_step, families):
    import wandb

    if len(source.split("/")) != 3 or any(part in ("", ".", "..") for part in source.split("/")):
        raise ValueError("Use the W&B training run path entity/project/run_id.")
    if checkpoint_step is None:
        raise ValueError("The checkpoint must record its training step for Explorer logging.")
    entity, project, _ = source.split("/")
    eval_project = project + "_eval"
    config = manifest["config"]
    protocols, metrics = {}, {}
    for family in sorted(families):
        payload = json.loads((output / f"{family}.json").read_text())
        protocols[family] = payload.get("eval_config", {})
        for path, value in _leaves(payload["eval_result_metrics"]):
            if math.isfinite(value):
                alias = metric_name(family, path.rsplit(".", 1)[-1])
                key = f"{family}/{alias}"
                if key in metrics:
                    raise ValueError(f"Duplicate scalar evaluation metric {key}")
                metrics[key] = value
        metrics[f"{family}/status"] = "done"
    params = dict(source_run=source, checkpoint_metadata={"global_step": checkpoint_step},
                  checkpoint_sha256=manifest["checkpoint_sha256"], inference_steps=manifest["steps"],
                  model_config=manifest["model_config"], readout=manifest["readout"],
                  inference_dtype=manifest["dtype"], kl_beta=config["train"]["kl_beta"],
                  evals=protocols, calibration=manifest.get("calibration"),
                  seed=manifest["settings"]["seed"], runtime={"saebench_commit": SAEBENCH_COMMIT},
                  source_training_run={"model_name": MODEL_NAME, "model_revision": MODEL_REVISION,
                                       "hook_name": HOOK_NAME, "normalization": config["data"]["normalization"],
                                       "normalization_artifact": manifest["normalization"]})
    batch_size = config["train"].get("batch_size")
    if batch_size:
        metrics["eval/train_tokens_seen"] = checkpoint_step * batch_size
    directory = wandb_project_dir(eval_project)
    directory.mkdir(parents=True, exist_ok=True)
    run_id = identity(dict(source=source, step=checkpoint_step, manifest=manifest, families=sorted(families)))[:32]
    with wandb.init(entity=entity, project=eval_project, id=run_id, resume="allow",
                    dir=str(directory), config=params, name=f"{source.rsplit('/', 1)[-1]}-s{checkpoint_step}-T{manifest['steps']}") as run:
        run.summary.update(metrics)
