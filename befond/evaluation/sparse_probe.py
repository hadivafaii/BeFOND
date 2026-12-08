"""Original SAEBench sparse probes with reproducible model-only baselines."""
from filelock import FileLock
import pathlib
import random
import tempfile
from dataclasses import asdict

from befond.data.gemma_spec import HOOK_LAYER, HOOK_NAME, MODEL_NAME, LLM_DTYPE
from .protocol import _seed, _output_fields


def prepare_activation_cache(config, model, device, cache):
    """Prepare upstream raw activations and LLM baselines before SAE scoring.

    Reset Python/torch to the evaluation seed for each missing dataset, so a
    partial-cache resume produces the same baselines as a fresh preparation.
    Reported SAE runs then all follow upstream's warm-cache RNG sequence.
    """
    import torch
    from sae_bench.evals.sparse_probing import main as sparse_probing
    from sae_bench.sae_bench_utils.activation_collection import create_meaned_model_activations
    from sae_bench.evals.sparse_probing.probe_training import train_probe_on_activations

    cache = pathlib.Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for index, dataset in enumerate(config.dataset_names, 1):
        path = cache / f"{dataset}_activations.pt".replace("/", "_")
        progress = f"probe cache [{index}/{len(config.dataset_names)}] {dataset}"
        if path.exists():
            print(f"{progress}: using cached activations and LLM baselines", flush=True)
            continue
        print(f"{progress}: collecting activations and fitting LLM baselines", flush=True)
        random.seed(config.random_seed)
        torch.manual_seed(config.random_seed)
        train_acts, test_acts = sparse_probing.get_dataset_activations(
            dataset, config, model, config.llm_batch_size, HOOK_LAYER, HOOK_NAME, device)
        mean_train = create_meaned_model_activations(train_acts)
        mean_test = create_meaned_model_activations(test_acts)
        _, accuracy = train_probe_on_activations(
            mean_train, mean_test, select_top_k=None, use_sklearn=False,
            batch_size=250, epochs=100, lr=1e-2)
        llm_results = {"llm_test_accuracy": accuracy}
        for k in config.k_values:
            _, accuracy = train_probe_on_activations(mean_train, mean_test, select_top_k=k)
            llm_results[f"llm_top_{k}_test_accuracy"] = accuracy
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as temporary:
            temporary_path = pathlib.Path(temporary.name)
            try:
                torch.save({"train": train_acts, "test": test_acts,
                    "llm_results": llm_results}, temporary)
                temporary.flush()
                temporary_path.replace(path)
            finally:
                temporary_path.unlink(missing_ok=True)
        del train_acts, test_acts, mean_train, mean_test
        print(f"{progress}: done", flush=True)



def run_sparse_probe(settings, adapter, llm, cache, variant):
    from sae_bench.evals.sparse_probing.eval_config import SparseProbingEvalConfig
    from sae_bench.evals.sparse_probing.main import run_eval_single_sae
    from sae_bench.evals.sparse_probing.eval_output import (
        SparseProbingEvalOutput, SparseProbingLlmMetrics, SparseProbingSaeMetrics,
        SparseProbingMetricCategories, SparseProbingResultDetail,
    )
    config = SparseProbingEvalConfig(model_name=MODEL_NAME, random_seed=settings.seed,
                                     llm_batch_size=settings.llm_batch_size, llm_dtype=LLM_DTYPE)
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / "prepare.lock"):
        prepare_activation_cache(config, llm, str(adapter.device), cache)
    _seed(settings.seed)
    scores, details = run_eval_single_sae(config, adapter, llm if config.lower_vram_usage else None,
                                           str(adapter.device), str(cache), save_activations=True)
    scalars = {k: v for k, v in scores.items() if not isinstance(v, dict)}
    return asdict(SparseProbingEvalOutput(
        **_output_fields(config, adapter, variant),
        eval_result_metrics=SparseProbingMetricCategories(
            llm=SparseProbingLlmMetrics(**{k: v for k, v in scalars.items() if k.startswith("llm_")}),
            sae=SparseProbingSaeMetrics(**{k: v for k, v in scalars.items() if k.startswith("sae_")})),
        eval_result_details=[SparseProbingResultDetail(dataset_name=k, **v)
                             for k, v in scores.items() if isinstance(v, dict)],
        eval_result_unstructured=details))
