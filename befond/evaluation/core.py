"""Native core evaluation with density and decoder diagnostics for FOND."""

from dataclasses import asdict
from filelock import FileLock
import math

from befond.data.gemma_spec import LLM_DTYPE, MODEL_NAME

CORE_DEFAULTS = {
    "reconstruction_prompts": 3200,
    "sparsity_prompts": 32000,
    "dataset": "Skylion007/openwebtext",
    "context_size": 128,
    "dataset_shuffle_seed": 42,
}


def core_config(args):
    from sae_bench.evals.core.eval_config import CoreEvalConfig

    # Keep the published prompt budgets exact for every requested batch size.
    reconstruction_prompts = CORE_DEFAULTS["reconstruction_prompts"]
    sparsity_prompts = CORE_DEFAULTS["sparsity_prompts"]
    batch_size = math.gcd(args.llm_batch_size, reconstruction_prompts, sparsity_prompts)
    return CoreEvalConfig(
        model_name=MODEL_NAME, llm_dtype=LLM_DTYPE, batch_size_prompts=batch_size,
        n_eval_reconstruction_batches=reconstruction_prompts // batch_size,
        n_eval_sparsity_variance_batches=sparsity_prompts // batch_size,
        dataset=CORE_DEFAULTS["dataset"], context_size=CORE_DEFAULTS["context_size"],
        compute_kl=True, compute_ce_loss=True, compute_l2_norms=True,
        compute_sparsity_metrics=True, compute_variance_metrics=True,
        compute_featurewise_density_statistics=True,
        compute_featurewise_weight_based_metrics=False,
        exclude_special_tokens_from_reconstruction=True,
    )


def _finite_json(value):
    """Dead-feature ratios and other undefined metrics remain absent values."""
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _decoder_cosines(adapter, path=None):
    import torch
    from sae_bench.evals.core import main as core

    if path is None:
        with torch.no_grad():
            return core.calculate_max_cosine_sim(adapter.W_dec.T).cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_suffix(".lock")):
        if path.exists():
            return torch.load(path, map_location="cpu", weights_only=True)
        value = _decoder_cosines(adapter)
        temporary = path.with_suffix(".tmp")
        torch.save(value, temporary)
        temporary.replace(path)
        return value


def run_core(config, adapter, llm, *, decoder_cache=None, decoder_cosines=True):
    """Preserve upstream scores and omit diagnostics of the placeholder encoder.

    At the pinned commit, upstream's explained_variance accumulation and mse
    denominator differ from conventional definitions. Keep their original keys
    and values for benchmark comparisons; record this caveat in the payload.
    """
    import torch
    from sae_bench.evals.core import main as core
    from sae_bench.sae_bench_utils.general_utils import load_and_format_sae
    from sae_lens.training.activations_store import ActivationsStore

    # Standardize SAELens metadata, without converting FOND to the LLM dtype.
    load_and_format_sae("befond", adapter, str(adapter.device))
    store = ActivationsStore.from_sae(
        llm, adapter, context_size=config.context_size, dataset=config.dataset,
        dataset_trust_remote_code=True,
    )
    store.shuffle_input_dataset(seed=CORE_DEFAULTS["dataset_shuffle_seed"])
    ignore_tokens = {token for token in (
        llm.tokenizer.pad_token_id, llm.tokenizer.eos_token_id,
        llm.tokenizer.bos_token_id) if token is not None}
    metrics, features = core.run_evals(
        sae=adapter, activation_store=store, model=llm, eval_config=config,
        ignore_tokens=ignore_tokens,
    )
    decoder_cosine = _decoder_cosines(adapter, decoder_cache) if decoder_cosines else None
    if decoder_cosine is not None:
        features["max_decoder_cosine_sim"] = decoder_cosine.tolist()
    density = torch.tensor(features["feature_density"], dtype=torch.float64)
    alive = int((density > 0).sum().item())
    misc = {
        "num_alive": alive, "num_dead": len(density) - alive,
        "frac_alive": alive / len(density), "frac_dead": 1 - alive / len(density),
        "average_max_decoder_cosine_sim": decoder_cosine.mean().item() if decoder_cosine is not None else None,
    }
    for percent in (1, 10):
        frequent = density > percent / 100
        misc[f"freq_over_{percent}_percent"] = frequent.double().mean().item()
        misc[f"normalized_freq_over_{percent}_percent"] = (
            (density[frequent].sum() / density.sum()).item()
            if density.sum() > 0 else None)
    metrics["misc_metrics"] = misc
    return _finite_json({
        "eval_type_id": "core", "eval_config": asdict(config),
        "eval_result_metrics": metrics,
        "eval_result_details": [
            {"index": index, **{key: values[index] for key, values in features.items()}}
            for index in range(adapter.cfg.d_sae)],
        "eval_result_unstructured": {"metric_notes": {
            "encoder_metrics": "Unavailable: FOND has no fixed encoder matrix or bias.",
            "explained_variance": "Native upstream value; the pinned implementation's "
                "second-moment accumulation differs from conventional centered variance.",
            "mse": "Native upstream value; per-token squared error is divided by the "
                "batch's valid-token count, not the activation dimension, before averaging.",
            "undefined_values": "Nonfinite results are null, including ratios for dead features.",
            "dataset_shuffle_seed": CORE_DEFAULTS["dataset_shuffle_seed"],
        }},
    })
