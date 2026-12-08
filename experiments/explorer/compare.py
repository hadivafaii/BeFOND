"""Pure, type-preserving comparisons of scientific run settings.

The complete source configs remain in the snapshot for provenance inspection.
This view omits operational fields rather than maintaining a scientific allowlist:
new model or training options therefore remain visible without a schema update.
"""

import re


_GROUPS = ('Model', 'Inference', 'Learning', 'Prior', 'Data', 'Validation', 'Other settings')
_BENCHMARKS = {'diagnostics', 'core', 'probe', 'sae_probes', 'scr', 'tpp', 'absorption', 'ravel'}
_IGNORED_BRANCHES = {
	'_wandb', 'wandb', 'runtime', 'dependency_versions', 'source_training_metrics',
	'checkpoint_metadata', 'evaluation_args', 'files', 'execution',
}
_IGNORED_FIELDS = {
	# Run identity and execution bookkeeping are available in raw provenance.
	'run_name', 'run_id', 'source_run', 'source_run_id', 'source_run_path',
	'wandb_entity', 'wandb_project', 'no_wandb', 'log_dictionary_artifact',
	'tag', 'tags', 'job_type', 'sweep_id', 'sweep_name', 'sweep_key',
	'sweep_trial_index', 'sweep_trial_name', 'trial_name', 'trial_index',
	'created_at', 'updated_at', 'created_utc', 'timestamp', 'schema_version',
	'created_timestamp', 'updated_timestamp',
	'device', 'devices', 'distributed_devices', 'rank', 'local_rank', 'host', 'hostname',
	'pid', 'verbose', 'dry_run', 'show_config', 'force_rerun', 'resume', 'overwrite',
	'min_free_mem_mb', 'max_gpu_utilization', 'num_workers', 'pin_memory',
	'prefetch_factor', 'persistent_workers', 'track_stats',
	# Logging, figures, and checkpoint saving do not change the fitted model.
	'chkpt_freq', 'checkpoint_freq', 'checkpoint_interval', 'checkpoint',
	'log_freq', 'log_interval', 'fig_interval', 'figure_interval', 'eval_freq',
	'fig_freq', 'save_freq', 'save_every', 'checkpoint_every',
	# Storage locations and cache controls; data identity is retained in manifests.
	'save_dir', 'output_dir', 'data_dir', 'cache_dir', 'checkpoint_dir',
	'checkpoint_path', 'log_dir', 'log_file', 'fig_dir', 'figure_dir',
	'activation_cache', 'feature_cache', 'cache_policy', 'task_policy', 'scheduling_policy',
	'force_cache', 'use_cache', 'save_activations', 'sae_probes_shared_trajectory',
	'path', 'directory', 'file', 'filename', 'tokens_file', 'lengths_file',
	'normalization_path', 'normalization_dir', 'artifact_path', 'artifact_dir',
	'results_path', 'model_cache_path', 'wandb_run_path', 'run_path',
	'hash', 'sha256', 'sha1', 'md5',
}
_MODEL_FIELDS = {
	'seed', 'model_type', 'init_dist', 'init_scale', 'stochastic',
	'fit_dec_bias', 'fit_dec_var', 'dec_bias_pixelwise', 'dec_var_pixelwise',
	'clamp_dec', 'truncation_ceiling', 'indicator_approx', 'input_sz', 'latent_sz',
	'num_latents', 'd_sae', 'd_in', 'initial_norm', 'initial_variance',
}
_LEARNING_FIELDS = {
	'learning_mode', 'lr', 'lr_min', 'batch_size', 'global_batch_size', 'world_size',
	'train_steps', 'training_tokens', 'target_training_tokens', 'stop_after_updates',
	'grad_clip', 'use_amp', 'amp_dtype', 'cudnn_bench', 'kl_beta', 'horizon_dist',
	'optimizer', 'scheduler_type', 'weight_decay', 'momentum',
	'train_cycles', 'steps_per_cycle',
}
_INFERENCE_FIELDS = {
	't_outer', 't_inner', 'inference_steps', 'clamp_u', 'clamp_du', 'readout',
	'target_l0', 'threshold', 'microbatch_size',
}
_DATA_FIELDS = {
	'dataset', 'dataset_name', 'dataset_revision', 'model_name', 'model_revision',
	'hf_model_name', 'hook_name', 'hook_layer', 'input_dim', 'feeder', 'data_seed',
	'llm_dtype', 'llm_batch_size', 'context_length', 'context_size',
	'normalization', 'normalization_mode', 'shuffle', 'drop_last', 'split',
}
_LABELS = {
	'lr': 'Learning rate', 'lr_min': 'Minimum learning rate',
	'kl_beta': 'KL weight (beta)', 't_outer': 'Training inference steps',
	't_inner': 'Inner inference steps', 't_eval': 'Validation inference steps',
	'latent_channels': 'Latent width', 'r0_budget': 'Prior mean-rate budget',
	'r0_floor': 'Prior rate floor', 'use_amp': 'Automatic mixed precision',
	'inference_h': 'Inference step size', 'ngd_delta_t': 'NGD time step',
	'fit_dec_var': 'Fit decoder variance', 'fit_dec_bias': 'Fit decoder bias',
	'activation_buffer_tokens': 'Activation shuffle buffer (tokens)',
	'horizon_dist': 'Training inference horizon distribution',
	'eval_batch_size': 'Validation batch size', 'eval_n_batches': 'Validation batches',
	'eval_final_n_samples': 'Final validation samples', 'validation_temp': 'Validation temperature',
	'num_tokens': 'Token count', 'num_contexts': 'Context count',
	'content_sha256': 'Content fingerprint (SHA-256)',
	'tokens_sha256': 'Token content fingerprint (SHA-256)',
	'lengths_sha256': 'Document-length fingerprint (SHA-256)',
}


def _leaves(config, prefix=''):
	"""Flatten objects, keeping arrays and empty objects as typed values."""
	for key, value in config.items():
		path = f'{prefix}/{key}' if prefix else str(key)
		if isinstance(value, dict) and value:
			yield from _leaves(value, path)
		else:
			yield path, value


def _parts(path):
	return re.split(r'[/.]', path)


def _ignored(path):
	parts = _parts(path)
	# Equal modes/counts do not imply the same whitening arrays or token data.
	# Their content hashes identify scientific inputs; manifest hashes also change
	# with creation times and execution metadata and remain in raw provenance.
	scientific_digest = (
		parts[-2:] == ['normalization_artifact', 'content_sha256']
		or ('prepared_data_manifest' in parts and parts[-1] in {'tokens_sha256', 'lengths_sha256'})
	)
	return (
		any(part in _IGNORED_BRANCHES for part in parts)
		or parts[-1] in _IGNORED_FIELDS
		or (len(parts) == 1 and parts[-1] in {'name', 'group'})
		or path == 'saebench/phase'
		or parts[-1].startswith(('wandb_', 'sweep_'))
		or (not scientific_digest and parts[-1].endswith(('_sha256', '_sha1', '_md5', '_hash')))
	)


def _group(path):
	parts = _parts(path)
	key = parts[-1]
	if parts[0] == 'settings':
		return 'Inference'
	if key in {'t_eval', 'validation_temp', 'saebench_commit'} or key.startswith((
			'eval_', 'validation_', 'probe_', 'sae_probes_', 'ravel_', 'scr_', 'tpp_', 'absorption_')):
		return 'Validation'
	if 'evals' in parts or any(part in _BENCHMARKS for part in parts[:-1]):
		return 'Validation'
	if key in {'fit_prior', 'ngd_lr_prior_mult'} or key.startswith(('ngd_prior_', 'prior_', 'r0_')):
		return 'Prior'
	if key in _INFERENCE_FIELDS or key.startswith('inference_'):
		return 'Inference'
	if 'feeder_cfg' in parts:
		return 'Data'
	if key in _LEARNING_FIELDS or key.startswith(('ngd_', 'decoder_norm_', 'warmup_', 'warm_restart', 'temp_')):
		return 'Learning'
	if key in _DATA_FIELDS or key.startswith(('activation_', 'dataset_', 'tokenizer_', 'calibration_')) or any(part in {
			'feeder_cfg', 'prepared_data_manifest', 'normalization_artifact', 'data', 'data_config',
			'normalization', 'calibration_split', 'splits',
			} for part in parts):
		return 'Data'
	if key in _MODEL_FIELDS or key.startswith('latent_') or any(part in {'model', 'model_config'} for part in parts):
		return 'Model'
	if any(part in {'train', 'train_config'} for part in parts):
		return 'Learning'
	return 'Other settings'


def _label(path):
	parts = _parts(path)
	key = parts[-1]
	if path == 'settings/kl_beta':
		return 'Inference KL weight (beta)'
	if path == 'batch_size':
		return 'Training batch size'
	words = key.replace('_', ' ').split()
	acronyms = {'ngd', 'kl', 'lr', 'llm', 'sae', 'rms', 'amp', 'auc', 'f1'}
	label = _LABELS.get(key) or ' '.join(
		word.upper() if word in acronyms else word.capitalize() if i == 0 else word
		for i, word in enumerate(words))
	if 'splits' in parts and parts.index('splits') + 1 < len(parts) - 1:
		return f'{parts[parts.index("splits") + 1].capitalize()} split · {label}'
	if 'normalization_artifact' in parts:
		return f'Normalization · {label}'
	for part in parts[:-1]:
		if part in _BENCHMARKS:
			return f'{part.replace("_", " ").upper()} · {label}'
	if 'feeder_cfg' in parts:
		return f'Feeder · {label}'
	return label


def _equal(left, right):
	"""Compare JSON types: booleans differ from numbers, including in arrays."""
	if type(left) in (int, float) and type(right) in (int, float):
		return left == right
	if type(left) is not type(right):
		return False
	if isinstance(left, dict):
		return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
	if isinstance(left, list):
		return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
	return left == right


def _duplicate(path, configs):
	"""Hide only known aliases with an equivalent primary value in every run."""
	candidate = None
	if path == 'distributed/global_batch_size':
		candidate = 'batch_size'
	for prefix in ('model_config/', 'train_config/', 'model/', 'train/',
			'saebench/manifest/', 'saebench_manifest/', 'source_training_run/'):
		if path.startswith(prefix):
			key = path[len(prefix):]
			candidate = {'num_latents': 'latent_channels', 'global_batch_size': 'batch_size',
				'world_size': 'distributed/world_size'}.get(key, key)
	if path.endswith('/normalization_artifact/mode'):
		candidate = path.removesuffix('/normalization_artifact/mode') + '/normalization'
	if path.split('/', 1)[0] in _BENCHMARKS:
		candidate = f'evals/{path}'
	return candidate is not None and candidate != path and all(
		candidate in config and (path not in config or _equal(config[path], config[candidate]))
		for config in configs)


def compare_runs(runs):
	"""Compare raw training configs; counts describe distinct flattened paths.

	Values are aligned with ``run_paths``. Missing values have ``present=False``;
	JSON null remains ``present=True, value=None``. Inputs are never modified.
	"""
	configs = [dict(_leaves(run.get('config') or {})) for run in runs]
	keys = sorted({key for config in configs for key in config})
	groups = {name: {'name': name, 'differences': [], 'shared': []} for name in _GROUPS}
	ignored_count = 0
	for key in keys:
		if _ignored(key) or _duplicate(key, configs):
			ignored_count += 1
			continue
		values = [{'present': key in config, 'value': config.get(key)} for config in configs]
		row = {'key': key, 'label': _label(key), 'values': values}
		shared = all(_equal(values[0], value) for value in values[1:])
		groups[_group(key)]['shared' if shared else 'differences'].append(row)
	groups = [group for group in groups.values() if group['differences'] or group['shared']]
	return {
		'run_paths': [run.get('path', run.get('id', '')) for run in runs],
		'runs': [{key: run.get(key, '') for key in ('path', 'id', 'name')} for run in runs],
		'groups': groups,
		'difference_count': sum(len(group['differences']) for group in groups),
		'shared_count': sum(len(group['shared']) for group in groups),
		'ignored_count': ignored_count,
	}


def compare_evaluations(evaluations):
	"""Compare effective inference settings and recorded benchmark protocols.

	``settings`` is resolved by the source adapter. Its fields supersede the
	training model and CLI aliases, whose optional defaults may be null. Raw
	configs and protocol signatures remain available on the original records.
	"""
	runs = []
	for evaluation in evaluations:
		config = dict(_leaves(evaluation.get('config') or {}))
		settings = evaluation.get('settings') or {}
		superseded = set(settings)
		if 'inference_steps' in settings:
			superseded.update(('t_eval', 't_outer'))
		if 'kl_beta' in settings:
			superseded.add('inference_beta')
		for key in list(config):
			parts = _parts(key)
			if parts[-1] in superseded and (len(parts) == 1 or parts[0] == 'model_config'):
				del config[key]
		config.update({f'settings/{key}': value for key, value in settings.items()})
		runs.append({**evaluation, 'config': config})
	return compare_runs(runs)
