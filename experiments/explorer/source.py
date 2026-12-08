"""Read-only W&B access and a disk cache for the experiment explorer.

No training modules are imported here. W&B credentials stay in the Python
process; snapshots contain only the runs, configurations and requested results.
"""

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import unquote, urlsplit


DEFAULT_PROJECT = os.getenv("BEFOND_WANDB_PROJECT", "")
FAMILIES = ("diagnostics", "core", "probe", "sae_probes", "scr", "tpp", "absorption", "ravel")


class SourceError(RuntimeError):
	"""A W&B request could not supply the requested explorer data."""


def _now():
	return datetime.now(timezone.utc).isoformat()


def _parts(value):
	value = str(value).strip()
	if "://" in value:
		url = urlsplit(value)
		if url.scheme not in ("https", "http") or url.hostname not in ("wandb.ai", "www.wandb.ai"):
			raise ValueError("Use a wandb.ai URL or an entity/project/run_id path.")
		value = unquote(url.path)
	parts = value.strip("/").split("/")
	if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", part) for part in parts):
		raise ValueError("Invalid W&B path; use entity/project/run_id.")
	return parts


def normalize_run_path(value, default_project=DEFAULT_PROJECT):
	parts = _parts(value)
	if len(parts) == 1:
		if not default_project:
			raise ValueError("Supply an entity/project/run_id path or set BEFOND_WANDB_PROJECT.")
		parts = _parts(default_project) + parts
	if len(parts) == 4 and parts[2] == "runs":
		parts.pop(2)
	if len(parts) != 3:
		raise ValueError("Use a W&B run URL, entity/project/run_id, or a bare run ID.")
	return "/".join(parts)


def _project(value):
	parts = _parts(value)
	if len(parts) != 2:
		raise ValueError("Use an entity/project W&B project path.")
	return "/".join(parts)


def _json_value(value):
	if isinstance(value, Mapping):
		return {str(key): _json_value(item) for key, item in value.items()}
	if isinstance(value, (tuple, list)):
		return [_json_value(item) for item in value]
	if isinstance(value, float) and not math.isfinite(value):
		return None
	if value is None or isinstance(value, (str, bool, int, float)):
		return value
	if isinstance(value, datetime):
		return value.isoformat()
	raise TypeError(f"Unexpected W&B JSON value: {type(value).__name__}")


def _hash(value):
	return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
		allow_nan=False).encode()).hexdigest()


def _record(run, path=None):
	if path is None:
		path = run.path
		path = path if isinstance(path, str) else "/".join(path)
	# Public Summary wraps nested dictionaries and may lazily download large
	# values. Keep its original JSON (including media references) without reads.
	summary = run.summary
	summary = getattr(summary, "_json_dict", summary)
	return _json_value({"path": path, "id": run.id, "name": run.name,
		"state": run.state, "tags": list(run.tags or []), "created_at": run.created_at,
		"config": dict(run.config), "summary": dict(summary)})


def _number(value):
	return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _display_color(value):
	"""Accept W&B's literal colors without accepting arbitrary CSS values."""
	if not isinstance(value, str):
		return None
	if re.fullmatch(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?", value):
		return value
	match = re.fullmatch(r"(rgb|rgba)\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})(?:\s*,\s*(0(?:\.\d+)?|1(?:\.0+)?|\.\d+))?\s*\)", value)
	if match and all(int(match[i]) <= 255 for i in (2, 3, 4)) \
			and (match[1] == "rgba") == (match[5] is not None):
		return value
	return None


def _source_path(record):
	config = record["config"]
	linked = config.get("source_run")
	if linked and len(_parts(linked)) > 1:
		# An explicit but invalid link must not silently become a different source.
		return normalize_run_path(linked)
	if not linked and (not config.get("run_id") or not any(key in config for key in (
			"checkpoint_sha256", "evals", "readout", "evaluation_args"))):
		return None
	manifest = config.get("source_training_run") or {}
	entity, project, _ = record["path"].split("/")
	if manifest.get("wandb_project"):
		project = manifest["wandb_project"]
		entity = manifest.get("wandb_entity", entity)
	elif project.endswith("_eval"):
		project = project.removesuffix("_eval")
	else:
		if linked:
			raise ValueError(f"Source run {linked!r} in {record['path']} has no recorded source project.")
		return None  # A bare source ID is not globally unique across projects.
	return normalize_run_path(f"{entity}/{project}/{linked or config['run_id']}")


def _effective_settings(config, summary):
	model = config.get("model_config") or {}
	args = config.get("evaluation_args") or {}
	settings = {}
	for key in ("inference_steps", "t_inner", "readout", "inference_h", "inference_integrator",
			"inference_dtype", "kl_beta", "inference_prior_mix", "inference_prior_retention"):
		value = config.get(key)
		if key == "kl_beta" and value is None:
			value = config.get("inference_beta")
		if key == "inference_steps":
			value = value if value is not None else config.get("t_eval")
			value = value if value is not None else summary.get("eval/steps")
		if value is None:
			value = args.get("inference_beta" if key == "kl_beta" else key)
		if value is None:
			value = model.get(key)
		if key in ("readout", "inference_steps") and isinstance(value, list):
			value = value[0] if len(value) == 1 else None
		settings[key] = value
	return settings


def _protocol_context(config, settings, family):
	training = config.get("source_training_run") or {}
	runtime = config.get("runtime") or {}
	families = config.get("evals") or {}
	family_config = families.get(family, {}) if isinstance(families, dict) else {}
	if not family_config:
		family_config = {key.split("/", 1)[1]: value for key, value in config.items()
			if key.startswith(family + "/")}
	# Runtime paths are incidental; retain dataset identities and scientific settings.
	family_config = {key: value for key, value in family_config.items()
		if key not in ("results_path", "model_cache_path", "llm_batch_size", "device")}
	normalization = training.get("normalization_artifact") or {}
	return {"family": family, "family_config": family_config, "settings": settings,
		"seed": config.get("seed"),
		"split": config.get("sae_probes_split", "test") if family == "sae_probes" else None,
		"calibration": config.get("calibration"), "temperature": config.get("temperature"),
		"model": {key: training.get(key) for key in (
			"model_name", "model_revision", "hook_name", "normalization")},
		"normalization_artifact": {key: value for key, value in normalization.items() if key != "path"},
		"data": training.get("prepared_data_manifest"),
		"runtime": {key: runtime.get(key) for key in (
			"evaluation_source_sha256" if runtime.get("evaluation_source_sha256") else "fond_source_sha256",
			"saebench_commit", "packages")},
		"task_policy": config.get("task_policy")}


def _evaluation(record, source_run):
	config, summary = record["config"], record["summary"]
	metadata = config.get("checkpoint_metadata") or {}
	step = metadata.get("global_step")
	if not _number(step) or step < 0 or step % 1:
		step = None
	requested = config.get("checkpoint")
	# SAEBench's integer selector resolves an exact filename step, never an index.
	if step is None and _number(requested) and requested >= 0 and requested % 1 == 0:
		step = int(requested)
	tokens = summary.get("eval/train_tokens_seen", summary.get("eval/train_tokens"))
	if not _number(tokens) or tokens < 0:
		tokens = None
	settings = _effective_settings(config, summary)
	metrics = {key: value for key, value in summary.items()
		if not key.startswith(("_", "eval/")) and _number(value)}
	statuses = {family: summary[family + "/status"] for family in FAMILIES
		if family + "/status" in summary}
	families = set(statuses)
	families.update(key.split("/", 1)[0].removesuffix("_detailed") for key in metrics
		if "/" in key and key.split("/", 1)[0].removesuffix("_detailed") in FAMILIES)
	configured = config.get("evals")
	if isinstance(configured, (dict, list)):
		families.update(family for family in configured if family in FAMILIES)
	contexts = {family: _protocol_context(config, settings, family) for family in sorted(families)}
	return {"path": record["path"], "id": record["id"], "name": record["name"],
		"state": record["state"], "source_run": source_run,
		"checkpoint": {"step": step, "tokens": tokens, "sha256": config.get("checkpoint_sha256")},
		"config": config, "settings": settings,
		"protocols": {family: _hash(context)[:20] for family, context in contexts.items()},
		"protocol_contexts": contexts,
		"metrics": metrics, "statuses": statuses}


class ExplorerSource:
	"""Fetch only requested runs; reuse cached JSON until explicitly refreshed."""

	def __init__(self, cache_dir=None):
		self.cache_dir = Path(cache_dir or Path.home() / ".cache/befond/explorer").expanduser()
		self._api = None

	@property
	def api(self):
		if self._api is None:
			try:
				import wandb
				self._api = wandb.Api(timeout=60)
			except Exception as error:
				raise SourceError(f"Cannot connect to W&B. Check your local W&B login: {error}") from error
		return self._api

	def _cached(self, key, fetch, refresh):
		path = self.cache_dir / (_hash(key) + ".json")
		if not refresh and path.is_file():
			try:
				cached = json.loads(path.read_text())
				if cached.get("schema_version") == 1 and "data" in cached and "fetched_at" in cached:
					return cached
			except (OSError, ValueError):
				pass
		data = _json_value(fetch())
		cached = {"schema_version": 1, "fetched_at": _now(), "data": data}
		self.cache_dir.mkdir(parents=True, exist_ok=True)
		with tempfile.NamedTemporaryFile(mode="w", dir=self.cache_dir, suffix=".tmp", delete=False) as file:
			temporary = Path(file.name)
			try:
				json.dump(cached, file, allow_nan=False, separators=(",", ":"))
				file.flush()
				os.fsync(file.fileno())
				os.replace(temporary, path)
			finally:
				temporary.unlink(missing_ok=True)
		return cached

	def _run_colors(self, project, run_ids, refresh):
		def fetch():
			entity, name = project.split("/")
			# The official Workspaces SDK uses project.allViews and reads
			# spec.section.customRunColors. Colors belong to a workspace, not a run.
			query = """query ExplorerColors($entity: String!, $project: String!, $filters: JSONString, $limit: Int!) {
				viewer { username }
				project(name: $project, entityName: $entity) {
					allViews(viewType: "project-view") { edges { node { name spec } } }
					runs(filters: $filters, first: $limit) { edges { node { name defaultColorIndex } } }
				}
			}"""
			variables = {"entity": entity, "project": name, "limit": len(run_ids),
				"filters": json.dumps({"name": {"$in": run_ids}})}
			service = getattr(self.api, "_service_api", None)
			if service is not None:
				result = service.execute_graphql(query, variables=variables)
			else:
				from wandb_gql import gql
				result = self.api.client.execute(gql(query), variable_values=variables)
			workspace = "nw-nwuser" + result["viewer"]["username"] + "-w"
			indices = {edge["node"]["name"]: edge["node"]["defaultColorIndex"]
				for edge in result["project"]["runs"]["edges"]
				if isinstance(edge["node"].get("defaultColorIndex"), int)
				and not isinstance(edge["node"]["defaultColorIndex"], bool)
				and edge["node"]["defaultColorIndex"] >= 0}
			for edge in result["project"]["allViews"]["edges"]:
				view = edge["node"]
				if view["name"] == workspace:
					colors = json.loads(view["spec"]).get("section", {}).get("customRunColors", {})
					return {"workspace": workspace, "indices": indices,
						"colors": {key: color for key, value in colors.items()
							if (color := _display_color(value)) is not None}}
			return {"workspace": workspace, "indices": indices, "colors": {}}
		return self._cached(["run_colors", project, run_ids], fetch, refresh)

	def _color_records(self, records, refresh, warnings):
		for project in sorted({record["path"].rsplit("/", 1)[0] for record in records}):
			try:
				members = [record for record in records if record["path"].rsplit("/", 1)[0] == project]
				cached = self._run_colors(project, sorted({record["id"] for record in members}), refresh)
				data = cached["data"]
				for record in members:
					if record["id"] in data["indices"]:
						record["display_color_index"] = data["indices"][record["id"]]
					if record["id"] in data["colors"]:
						record["display_color"] = data["colors"][record["id"]]
						record["display_color_source"] = "wandb_workspace"
						record["display_color_workspace"] = data["workspace"]
			except Exception as error:
				warnings.append(f"Could not read personal W&B workspace colors for {project}: {error}")

	def list_runs(self, project=DEFAULT_PROJECT, limit=50, offset=0, refresh=False):
		if refresh and self._api is not None:
			self._api.flush()
		project = _project(project)
		if not isinstance(limit, int) or not 1 <= limit <= 500 or not isinstance(offset, int) or offset < 0:
			raise ValueError("limit must be 1–500 and offset must be nonnegative.")
		def fetch():
			try:
				query = self.api.runs(project, order="-created_at", per_page=min(limit + 1, 100),
					lazy=False, include_sweeps=False)
				return [_record(run) for run in itertools.islice(query, offset, offset + limit + 1)]
			except Exception as error:
				raise SourceError(f"Cannot list W&B project {project}: {error}") from error
		cached = self._cached(["runs", project, limit, offset], fetch, refresh)
		records, warnings = cached["data"][:limit], []
		self._color_records(records, refresh, warnings)
		return {"runs": records, "has_more": len(cached["data"]) > limit,
			"project": project, "fetched_at": cached["fetched_at"], "warnings": warnings}

	def load(self, run_paths, eval_projects=None, refresh=False):
		if refresh and self._api is not None:
			self._api.flush()
		if isinstance(run_paths, str):
			run_paths = [run_paths]
		paths = list(dict.fromkeys(normalize_run_path(path) for path in run_paths))
		if not paths:
			raise ValueError("Select at least one training or evaluation run.")
		remote, records, record_times, stamps, warnings = {}, {}, {}, [], []
		def get_remote(path):
			if path not in remote:
				remote[path] = self.api.run(path)
			return remote[path]
		def get_record(path):
			if path not in records:
				try:
					cached = self._cached(["run", path], lambda: _record(get_remote(path), path), refresh)
				except Exception as error:
					raise SourceError(f"Cannot read W&B run {path}: {error}") from error
				stamps.append(cached["fetched_at"])
				records[path] = cached["data"]
				record_times[path] = cached["fetched_at"]
			return records[path]
		training, evaluations, evaluation_times = {}, {}, {}
		for path in paths:
			try:
				record = get_record(path)
				source = _source_path(record)
				if source:
					training[source] = get_record(source)
					evaluations[path] = _evaluation(record, source)
					evaluation_times[path] = record_times[path]
				else:
					training[path] = record
			except (SourceError, ValueError) as error:
				warnings.append(f"Skipped {path}: {error}")
		if not training:
			raise SourceError("\n".join(warnings))
		if isinstance(eval_projects, str):
			eval_projects = [eval_projects]
		projects = list(dict.fromkeys(_project(project) for project in eval_projects)) \
			if eval_projects is not None else sorted({path.rsplit("/", 1)[0] + "_eval" for path in training})
		filters = {"$or": [{"config.source_run": {"$in": sorted(training)}},
			{"config.run_id": {"$in": sorted({path.rsplit("/", 1)[1] for path in training})}}]}
		for project in projects:
			try:
				cached = self._cached(["evaluations", project, sorted(training)],
					lambda: [_record(run) for run in self.api.runs(project, filters=filters,
						order="-created_at", per_page=100, lazy=False, include_sweeps=False)], refresh)
				stamps.append(cached["fetched_at"])
				for record in cached["data"]:
					try:
						source = _source_path(record)
					except ValueError as error:
						warnings.append(f"Cannot identify source of {record['path']}: {error}")
						continue
					if source in training and cached["fetched_at"] > evaluation_times.get(record["path"], ""):
						evaluations[record["path"]] = _evaluation(record, source)
						evaluation_times[record["path"]] = cached["fetched_at"]
			except Exception as error:
				warnings.append(f"Could not load evaluations from {project}: {error}")
		histories = {}
		for path, record in training.items():
			manifest = record["config"].get("saebench/manifest") or {}
			batch = record["config"].get("distributed/global_batch_size",
				manifest.get("global_batch_size", record["config"].get("batch_size", record["config"].get("train", {}).get("batch_size"))))
			try:
				# No keys or samples argument: preserve sparse rows and every logged point.
				cached = self._cached(["history", path],
					lambda: list(get_remote(path).scan_history(page_size=10000)), refresh)
				stamps.append(cached["fetched_at"])
				rows = cached["data"]
				if _number(batch) and batch > 0:
					rows = [dict(row, tokens=row["_step"] * batch) if _number(row.get("_step"))
						and "tokens" not in row else row for row in rows]
				histories[path] = rows
			except Exception as error:
				warnings.append(f"Could not load training history for {path}: {error}")
				histories[path] = []
			for evaluation in evaluations.values():
				checkpoint = evaluation["checkpoint"]
				if evaluation["source_run"] == path and checkpoint["tokens"] is None \
						and _number(batch) and batch > 0 and _number(checkpoint["step"]):
					checkpoint["tokens"] = checkpoint["step"] * batch
		self._color_records(list(training.values()), refresh, warnings)
		return {"schema_version": 1, "fetched_at": min(stamps) if stamps else _now(),
			"projects": sorted(set(projects) | {path.rsplit("/", 1)[0] for path in records}),
			"runs": list(training.values()), "evaluations": list(evaluations.values()),
			"histories": histories, "warnings": warnings}

	def details(self, eval_path, family, refresh=False):
		if refresh and self._api is not None:
			self._api.flush()
		eval_path = normalize_run_path(eval_path)
		if family not in FAMILIES:
			raise ValueError(f"Unknown evaluation family: {family}")
		def fetch():
			try:
				run = self.api.run(eval_path)
				artifacts = list(run.logged_artifacts())
				artifacts.sort(key=lambda artifact: str(getattr(artifact, "created_at", "")), reverse=True)
				for artifact in artifacts:
					if getattr(artifact, "type", None) != "evaluation":
						continue
					filename = family + ".json"
					if filename not in artifact.manifest.entries:
						continue
					self.cache_dir.mkdir(parents=True, exist_ok=True)
					with tempfile.TemporaryDirectory(dir=self.cache_dir) as directory:
						file = artifact.get_entry(filename).download(root=directory)
						return json.loads(Path(file).read_text())
				raise SourceError(f"No {family}.json evaluation artifact is available for {eval_path}.")
			except SourceError:
				raise
			except Exception as error:
				raise SourceError(f"Cannot read {family} details for {eval_path}: {error}") from error
		return self._cached(["details", eval_path, family], fetch, refresh)["data"]
