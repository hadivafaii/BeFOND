"""Official SCR, TPP, and absorption scoring with a shared frozen LLM."""

from dataclasses import asdict
from contextlib import ExitStack
from functools import partial
import io
import json
import pathlib
import pickle
import statistics
from unittest.mock import patch

import torch

from befond.data.gemma_spec import HOOK_LAYER, HOOK_NAME, LLM_DTYPE, MODEL_NAME
from .protocol import _output_fields, _seed


def benchmark_configs(args):
    from sae_bench.evals.absorption.eval_config import AbsorptionEvalConfig
    from sae_bench.evals.scr_and_tpp.eval_config import ScrAndTppEvalConfig

    common = dict(model_name=MODEL_NAME, random_seed=args.seed,
        llm_batch_size=args.llm_batch_size, llm_dtype=LLM_DTYPE)
    return {
        "scr": ScrAndTppEvalConfig(perform_scr=True, **common),
        "tpp": ScrAndTppEvalConfig(perform_scr=False, **common),
        "absorption": AbsorptionEvalConfig(**common),
    }


def _probe_input_dtype(probe, inputs):
    """Keep the trained probe precision when FOND interventions return FP32."""
    return (inputs[0].to(dtype=probe.net.weight.dtype),)


class _CacheLoader:
    """Override the pinned benchmark's load without patching global modules."""
    def __init__(self, module, load):
        self._module = module
        self.load = load

    def __getattr__(self, name):
        return getattr(self._module, name)


class _ProbeCacheUnpickler(pickle.Unpickler):
    def __init__(self, stream, *, device):
        super().__init__(stream)
        self.device = device

    def find_class(self, module, name):
        if (module, name) == ('torch.storage', '_load_from_bytes'):
            return self.load_storage
        return super().find_class(module, name)

    def load_storage(self, data):
        # Probe pickles embed tensor storages independently of the activation cache.
        return torch.load(io.BytesIO(data), map_location=self.device, weights_only=False)


def prepare_benchmark_cache(name, config, llm, device, cache):
    """Prepare model-only probes before scoring any SAE variant.

    The caller keys ``cache`` by model revision, hook, protocol, and runtime.
    Each missing dataset/pair is seeded independently, including partial resumes.
    """
    cache = pathlib.Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    if name == "absorption":
        from sae_bench.evals.absorption.common import load_or_train_probe

        _seed(config.random_seed)
        with torch.enable_grad():
            load_or_train_probe(llm, base_template=config.prompt_template,
                pos_idx=config.prompt_token_pos, layer=HOOK_LAYER,
                probes_dir=cache / "probes", device=device)
        return
    if name not in ("scr", "tpp"):
        raise ValueError(f"Unknown benchmark: {name!r}")
    from sae_bench.evals.scr_and_tpp import main as upstream
    from sae_bench.sae_bench_utils.activation_collection import create_meaned_model_activations

    for dataset in config.dataset_names:
        pairs = config.column1_vals_lookup[dataset] if config.perform_scr else [None]
        for pair in pairs:
            stem = dataset if pair is None else f"{dataset}_{pair[0]}_{pair[1]}"
            stem = stem.replace("/", "_")
            acts_path, probes_path = cache / f"{stem}_activations.pt", cache / f"{stem}_probes.pkl"
            if acts_path.exists() and probes_path.exists():
                continue
            _seed(config.random_seed)
            classes = list(upstream.dataset_info.PAIRED_CLASS_KEYS) if config.perform_scr \
                else upstream.dataset_info.chosen_classes_per_dataset[dataset]
            train, test = upstream.get_dataset_activations(
                dataset, config, llm, config.llm_batch_size, HOOK_LAYER, HOOK_NAME,
                device, classes, pair, upstream.COLUMN2_VALS_LOOKUP[dataset])
            mean_train = create_meaned_model_activations(train)
            mean_test = create_meaned_model_activations(test)
            with torch.enable_grad():
                probes, _ = upstream.probe_training.train_probe_on_activations(
                    mean_train, mean_test, select_top_k=None, use_sklearn=False,
                    batch_size=config.probe_train_batch_size, epochs=config.probe_epochs,
                    lr=config.probe_lr, perform_scr=config.perform_scr,
                    early_stopping_patience=config.early_stopping_patience,
                    l1_penalty=config.probe_l1_penalty)
            for probe in probes.values():
                probe.register_forward_pre_hook(_probe_input_dtype)
            accuracy = upstream.get_probe_test_accuracy(
                probes, classes, mean_test, config.probe_test_batch_size, config.perform_scr)
            # Publish the pair only after both files have been serialized.
            try:
                with probes_path.with_suffix(".tmp").open("wb") as file:
                    pickle.dump({"llm_probes": probes, "llm_test_accuracies": accuracy}, file)
                torch.save({"train": train, "test": test}, acts_path.with_suffix(".tmp"))
                probes_path.with_suffix(".tmp").replace(probes_path)
                acts_path.with_suffix(".tmp").replace(acts_path)
            finally:
                probes_path.with_suffix(".tmp").unlink(missing_ok=True)
                acts_path.with_suffix(".tmp").unlink(missing_ok=True)


class _FP32ActivationView:
    """Promote cached activations at absorption's mixed-dtype projection boundary."""

    def __init__(self, model):
        self.model = model

    def __getattr__(self, key):
        return getattr(self.model, key)

    def run_with_cache(self, *args, **kwargs):
        output, cache = self.model.run_with_cache(*args, **kwargs)
        return output, {key: value.float() for key, value in cache.items()}


def _run_absorption(config, adapter, llm, cache, output, variant_id, force):
    import pandas as pd
    from sae_bench.evals.absorption import k_sparse_probing as probing
    from sae_bench.evals.absorption.eval_output import (
        AbsorptionEvalOutput, AbsorptionMeanMetrics, AbsorptionMetricCategories,
        AbsorptionResultDetail,
    )
    from sae_bench.evals.absorption.feature_absorption import run_feature_absortion_experiment
    from sae_bench.evals.absorption.main import _aggregate_results_df

    common = dict(model=llm, sae=adapter, layer=HOOK_LAYER, sae_name=variant_id,
        force=force, max_k_value=config.max_k_value, prompt_template=config.prompt_template,
        prompt_token_pos=config.prompt_token_pos, device=str(adapter.device),
        probes_dir=cache / "probes")
    _seed(config.random_seed)
    from .feature_cache import cached_encode
    get_acts = probing._get_sae_acts
    # The L1 training loader shuffles batches. Cache only the repeated fixed-batch
    # feature-selection passes, preserving the original training arithmetic.
    # Install the cache around _get_sae_acts only, using one store across K/letters.
    with ExitStack() as stack, torch.enable_grad():
        original_encode = adapter.encode
        stack.enter_context(cached_encode(adapter))
        memoized_encode = adapter.encode
        stack.enter_context(patch.object(adapter, "encode", original_encode))
        def cached_acts(*args, **kwargs):
            with patch.object(adapter, "encode", memoized_encode):
                return get_acts(*args, **kwargs)
        stack.enter_context(patch.object(probing, "_get_sae_acts", cached_acts))
        metrics = probing.run_k_sparse_probing_experiment(
            **common, experiment_dir=cache / "k_sparse_probing",
            f1_jump_threshold=config.f1_jump_threshold,
            k_sparse_probe_l1_decay=config.k_sparse_probe_l1_decay,
            k_sparse_probe_batch_size=config.k_sparse_probe_batch_size,
            k_sparse_probe_num_epochs=config.k_sparse_probe_num_epochs,
            eval_batch_size=config.eval_k_sparse_probe_batch_size,
            precalc_k_sparse_probe_sae_acts=config.precalc_k_sparse_probe_sae_acts)
    # Encoder weights do not exist in FOND. Keep null cache columns required by
    # upstream's partial-cache reconstruction, and omit them from published tables.
    task_dir = cache / "k_sparse_probing" / variant_id
    for filename in (probing.get_sparse_probing_metadata_filename,
            probing.get_sparse_probing_metrics_filename):
        path = task_dir / filename(variant_id, HOOK_LAYER)
        if path.exists():
            frame = pd.read_parquet(path)
            for key in frame.columns:
                if key.startswith("cos_probe_sae_enc"):
                    frame[key] = None
            frame.to_parquet(path, index=False)
    metrics = metrics.drop(columns=[key for key in metrics if key.startswith("cos_probe_sae_enc")])
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_json(output / "absorption_k_sparse_probing.json", orient="records", indent=2)
    valid_letters = metrics.loc[metrics.f1_probe > config.min_GT_probe_f1, "letter"]
    if len(valid_letters) < config.min_feats_for_eval:
        raise RuntimeError(f"Absorption needs {config.min_feats_for_eval} first-letter features "
            f"with ground-truth probe F1 > {config.min_GT_probe_f1}; found {len(valid_letters)}.")
    # A warm sparse-probe cache must not change the random ICL prompts.
    _seed(config.random_seed)
    common["model"] = _FP32ActivationView(llm)
    raw = run_feature_absortion_experiment(
        **common, experiment_dir=cache / "feature_absorption",
        sparse_probing_experiment_dir=cache / "k_sparse_probing",
        feature_split_f1_jump_threshold=config.f1_jump_threshold,
        batch_size=config.llm_batch_size)
    aggregate = _aggregate_results_df(raw)
    aggregate = aggregate[aggregate.letter.isin(valid_letters)]
    details = [AbsorptionResultDetail(first_letter=row.letter,
        mean_absorption_fraction=row.mean_absorption_fraction,
        full_absorption_rate=row.full_absorption_rate,
        num_full_absorption=int(row.num_full_absorption),
        num_probe_true_positives=int(row.num_probe_true_positives),
        num_split_features=int(row.num_split_feats)) for row in aggregate.itertuples()]
    scores = {}
    for column, suffix in (("mean_absorption_fraction", "absorption_fraction_score"),
            ("full_absorption_rate", "full_absorption_score"), ("num_split_feats", "num_split_features")):
        values = aggregate[column].tolist()
        scores[f"mean_{suffix}"] = statistics.mean(values)
        scores[f"std_dev_{suffix}"] = statistics.stdev(values)
    return asdict(AbsorptionEvalOutput(
        **_output_fields(config, adapter, variant_id),
        eval_result_metrics=AbsorptionMetricCategories(mean=AbsorptionMeanMetrics(**scores)),
        eval_result_details=details,
        eval_result_unstructured={"k_sparse_probing": json.loads(metrics.to_json(orient="records")),
            "encoder_weight_diagnostics": "unavailable: FOND has no fixed encoder matrix"}))


def run_benchmark(name, config, adapter, llm, cache, output, variant_id, force=False):
    """Score a variant using the prepared model cache; keep SAE caches variant-specific."""
    cache, output = pathlib.Path(cache), pathlib.Path(output)
    if name == "absorption":
        return _run_absorption(config, adapter, llm, cache, output, variant_id, force)
    if name not in ("scr", "tpp"):
        raise ValueError(f"Unknown benchmark: {name!r}")
    from sae_bench.evals.scr_and_tpp import main as upstream
    from sae_bench.evals.scr_and_tpp import eval_output as schema
    from .feature_cache import cached_encode
    ablations = upstream.perform_feature_ablations
    def cached_ablations(*args, **kwargs):
        compact = adapter.cfg.d_sae >= 524288 and adapter.readout == "posterior_threshold" and adapter.dtype == torch.float32
        with cached_encode(adapter, compact=compact):
            return ablations(*args, **kwargs)

    device = str(adapter.device)
    activations = _CacheLoader(torch, partial(torch.load, map_location=device))
    probes = _CacheLoader(pickle, lambda stream: _ProbeCacheUnpickler(stream, device=device).load())
    # Upstream changes global grad mode; contain that change to this call.
    with torch.no_grad(), patch.object(upstream, "perform_feature_ablations", cached_ablations), \
            patch.object(upstream, "torch", activations), patch.object(upstream, "pickle", probes):
        results, per_class = upstream.run_eval_single_sae(
            config, adapter, llm, device, str(cache), save_activations=True)
    metric_class, detail_class, category_class, output_class = (
        (schema.ScrMetrics, schema.ScrResultDetail, schema.ScrMetricCategories, schema.ScrEvalOutput)
        if name == "scr" else
        (schema.TppMetrics, schema.TppResultDetail, schema.TppMetricCategories, schema.TppEvalOutput))
    return asdict(output_class(
        **_output_fields(config, adapter, variant_id),
        eval_result_metrics=category_class(**{f"{name}_metrics": metric_class(**{
            key: value for key, value in results.items() if not isinstance(value, dict)})}),
        eval_result_details=[detail_class(dataset_name=key, **value)
            for key, value in results.items() if isinstance(value, dict)],
        eval_result_unstructured=per_class))
