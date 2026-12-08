"""Conventional reconstruction, observed activity, and frozen-inference timing."""

from dataclasses import asdict, dataclass
from filelock import FileLock
import time

import torch

from befond.data.files import sha256_file as file_hash
from .protocol import _save_json as write_json
from befond.data.gemma_spec import HOOK_NAME, HOOK_LAYER
from .core import CORE_DEFAULTS


@dataclass
class DiagnosticConfig:
    prompts: int = 512
    context_size: int = 128
    batch_size: int = 32
    random_seed: int = 42
    dataset: str = CORE_DEFAULTS['dataset']


class ReconstructionStats:
    """Token-weighted sufficient statistics; independent of batch boundaries."""
    def __init__(self):
        self.count = 0
        self.sum_x = None
        self.squared_x = 0.0
        self.squared_error = 0.0

    def update(self, x, reconstructed):
        x, reconstructed = x.double(), reconstructed.double()
        self.count += len(x)
        value = x.sum(0).cpu()
        self.sum_x = value if self.sum_x is None else self.sum_x + value
        self.squared_x += x.square().sum().item()
        self.squared_error += (x - reconstructed).square().sum().item()

    def result(self):
        if not self.count:
            raise ValueError('No valid diagnostic tokens.')
        centered = max(0.0, self.squared_x - self.sum_x.square().sum().item() / self.count)
        return dict(tokens=self.count, mse_per_coordinate=self.squared_error / (self.count * len(self.sum_x)),
            squared_error_per_token=self.squared_error / self.count,
            explained_variance=1 - self.squared_error / centered if centered > 0 else None,
            fraction_variance_unexplained=self.squared_error / centered if centered > 0 else None,
            uncentered_energy_recovered=1 - self.squared_error / self.squared_x if self.squared_x > 0 else None)


def prepare_inputs(config, adapter, llm, cache):
    from sae_lens.training.activations_store import ActivationsStore
    from sae_bench.sae_bench_utils.general_utils import load_and_format_sae
    load_and_format_sae('befond', adapter, str(adapter.device))
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / 'inputs.json'
    with FileLock(cache / 'inputs.lock'):
        if manifest.exists():
            return
        store = ActivationsStore.from_sae(llm, adapter, context_size=config.context_size,
            dataset=config.dataset, dataset_trust_remote_code=True)
        store.shuffle_input_dataset(seed=config.random_seed)
        ignore = {t for t in (llm.tokenizer.pad_token_id, llm.tokenizer.eos_token_id,
            llm.tokenizer.bos_token_id) if t is not None}
        files = []
        for start in range(0, config.prompts, config.batch_size):
            tokens = store.get_batch_tokens(min(config.batch_size, config.prompts - start))
            mask = torch.ones_like(tokens, dtype=torch.bool)
            for token in ignore:
                mask &= tokens != token
            with torch.no_grad():
                _, acts = llm.run_with_cache(tokens, prepend_bos=False,
                    names_filter=[HOOK_NAME], stop_at_layer=HOOK_LAYER + 1)
            path = cache / f'batch-{start:06d}.pt'
            temporary = path.with_suffix('.tmp')
            torch.save(dict(tokens=tokens.cpu(), valid=mask.cpu(), activations=acts[HOOK_NAME].cpu()), temporary)
            temporary.replace(path)
            files.append(dict(file=path.name, sha256=file_hash(path)))
        write_json(manifest, dict(config=asdict(config), files=files,
            selection='Fixed shuffled OpenWebText prompts, exclude BOS/EOS/padding positions'))


def run_diagnostics(config, adapter, get_llm, cache, directory, *, checkpoint_sha256=None):
    import json
    if not (cache / 'inputs.json').exists():
        prepare_inputs(config, adapter, get_llm(), cache)
    inputs = json.loads((cache / 'inputs.json').read_text())
    raw, whitened = ReconstructionStats(), ReconstructionStats()
    counts = torch.zeros(adapter.cfg.d_sae, dtype=torch.int64, device=adapter.device)
    seconds, warmed = 0.0, False
    def sync():
        if adapter.device.type == 'cuda':
            torch.cuda.synchronize(adapter.device)
    for item in inputs['files']:
        path = cache / item['file']
        if file_hash(path) != item['sha256']:
            raise ValueError(f'Corrupt diagnostic input cache: {path}')
        batch = torch.load(path, map_location='cpu', weights_only=True)
        x = batch['activations'][batch['valid']]
        for offset in range(0, len(x), adapter.microbatch_size):
            part = x[offset:offset + adapter.microbatch_size].to(adapter.device, dtype=adapter.dtype)
            with torch.no_grad():
                if not warmed:
                    adapter.encode(part)
                    warmed = True
                sync()
                start = time.perf_counter()
                codes = adapter.encode(part)
                sync()
                seconds += time.perf_counter() - start
                reconstruction = adapter.decode(codes)
                counts += (codes != 0).sum(0)
                raw.update(part, reconstruction)
                whitened.update(adapter.normalizer.transform(part), adapter.normalizer.transform(reconstruction))
    directory.mkdir(parents=True, exist_ok=True)
    activity = directory / 'activity.pt'
    torch.save(dict(counts=counts.cpu(), tokens=raw.count,
        input_manifest_sha256=file_hash(cache / 'inputs.json'), readout=adapter.readout,
        T=adapter.steps, threshold=adapter.threshold, checkpoint_sha256=checkpoint_sha256), activity)
    values = {f'{coordinate}_{name}': value for coordinate, stats in [('raw', raw), ('whitened', whitened)]
        for name, value in stats.result().items() if name != 'tokens'}
    values.update(tokens=raw.count, mean_l0=counts.sum().item() / raw.count,
        observed_active_atoms=(counts > 0).sum().item(), unobserved_atoms=(counts == 0).sum().item(),
        inference_seconds=seconds, inference_seconds_per_token=seconds / raw.count)
    return dict(eval_type_id='diagnostics', eval_config=asdict(config), eval_result_metrics=values,
        eval_result_details=[], eval_result_unstructured=dict(activity_file='activity.pt',
        input_manifest_sha256=file_hash(cache / 'inputs.json'),
        hardware=torch.cuda.get_device_name(adapter.device) if adapter.device.type == 'cuda' else 'CPU',
        inference_timing='Warmed encode only; includes normalization and readout, excludes LLM, decoding, transfers and metrics.',
        definitions='EV = 1 - total squared error / total centered input sum of squares. '
            'Unobserved means zero activity on this finite diagnostic sample, not permanently dead.'))
