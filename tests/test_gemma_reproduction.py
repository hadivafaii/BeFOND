"""Offline checks for Gemma paper recipes, held-out readouts, and dictionary matching."""

from contextlib import nullcontext
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from befond.checkpoints import save_checkpoint
from befond.config import load_config
from befond.data.files import sha256_file
from befond.evaluation.consistency import compare, load_bundle
from befond.evaluation.adapter import BeFONDAdapter
from befond.evaluation.protocol import _save_json
from befond.model import BeFOND, ModelConfig
from experiments.gemma import archive, compare_weights, evaluate, reproduce


def test_reference_index_and_evaluation_schedule():
    index = archive.model_index()
    keys = {(row["width"], row["seed"]) for row in index["befond"]}
    assert keys == {(width, seed) for width in (16384, 65536, 131072, 524288) for seed in range(5)}
    root = Path(__file__).resolve().parents[1]
    for row in index["befond"]:
        config = load_config(root / row["config"])
        model, training = config["model"], config["train"]
        assert (model["num_latents"], model["seed"]) == (row["width"], row["seed"])
        assert model["inference_integrator"] == "etd1"
        assert training["train_steps"] == 12207 and training["keep_step_checkpoints"]
        assert config["provenance"]["training_run_id"] == row["training_run_id"]
        assert len(bytes.fromhex(row["checkpoint_sha256"])) == 32
    jobs = list(reproduce.evaluation_jobs(final=True))
    assert len(list(reproduce.evaluation_jobs(final=False))) == 1
    assert {j[2] for j in jobs if j[2]} == {200, 400, 600, 800}
    assert {j[1] for j in jobs} == {1, 2, 5, 10, 20, 50, 100}


def test_frozen_evaluation_matched_l0_and_consistency(tmp_path, monkeypatch):
    # Fixed held-out calibration and diagnostic samples exercise the public CLI offline.
    from befond.data import activation_cache
    from befond.evaluation import diagnostics

    model = BeFOND(ModelConfig(input_dim=3, num_latents=4, inference_integrator="etd1", seed=3))
    x = torch.randn(12, 3, generator=torch.Generator().manual_seed(730))
    config = {"train": {"kl_beta": 1}, "data": {"normalization": "none", "path": "unused"},
              "evaluation": {"steps": 3}}
    ckpt = tmp_path / "checkpoint.pt"
    save_checkpoint(model, ckpt, config=config, step=5)
    def adapter(model, normalizer, **kwargs):
        cfg = SimpleNamespace(d_sae=4, d_in=3)
        return BeFONDAdapter(model, normalizer, cfg=cfg, **kwargs)
    monkeypatch.setattr(evaluate, "BeFONDAdapter", adapter)
    monkeypatch.setattr(evaluate, "load_gemma", lambda *a: object())
    class Source:
        split_manifest = {"tokens_sha256": "test"}
        def __init__(self, path, split, device):
            assert split == "calibration"
        def iter_activations(self, batch_size, tokens):
            assert tokens == len(x)
            return iter(x.split(batch_size))
    monkeypatch.setattr(activation_cache, "CachedGemmaActivationSource", Source)
    def prepare(config, adapter, llm, cache):
        cache.mkdir(parents=True, exist_ok=True)
        p = cache / "batch.pt"
        torch.save({"activations": x.unsqueeze(0), "valid": torch.ones(1, len(x), dtype=torch.bool)}, p)
        _save_json(cache / "inputs.json", {"files": [{"file": p.name, "sha256": sha256_file(p)}]})
    monkeypatch.setattr(diagnostics, "prepare_inputs", prepare)
    output = tmp_path / "evaluation"
    args = [str(ckpt), "--evals", "diagnostics", "--target-l0", "2", "--calibration-tokens", "12",
            "--device", "cpu", "--microbatch-size", "4", "--output", str(output), "--cache", str(tmp_path / "inputs")]
    evaluate.main(args)
    stats = json.loads((output / "diagnostics.json").read_text())
    assert stats["eval_result_metrics"]["mean_l0"] == 2
    manifest = json.loads((output / "evaluation_config.json").read_text())
    assert manifest["calibration"]["calibration_mean_l0"] == 2
    bundle = load_bundle(ckpt, output / "diagnostics/activity.pt")
    match = compare(bundle, bundle, query_atoms=3, sampling_seeds=[10])
    for result in match["results"].values():
        assert result["exact_one_to_one"]["mean_matched_absolute_cosine"] == pytest.approx(1)
    from befond.evaluation import reporting
    calls, summary = [], {}
    def init(**kwargs):
        calls.append(kwargs)
        return nullcontext(SimpleNamespace(summary=summary))
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init))
    monkeypatch.setattr(reporting, "wandb_project_dir", lambda project: tmp_path / project / "wandb")
    for _ in range(2):
        evaluate.main([*args, "--wandb-source", "test/BeFOND/fit1"])
    assert calls[0]["id"] == calls[1]["id"] and calls[0]["resume"] == "allow"
    assert calls[0]["project"] == "BeFOND_eval" and Path(calls[0]["dir"]).is_dir()
    assert calls[0]["config"]["checkpoint_metadata"]["global_step"] == 5
    assert calls[0]["config"]["inference_steps"] == 3 and summary["diagnostics/mean_l0"] == 2
    with pytest.raises(ValueError, match="different checkpoint or evaluation"):
        evaluate.main([*args, "--steps", "2"])


def test_paper_mcc_pair_and_cohort(tmp_path):
    from befond.data.normalization import ActivationNormalizer
    from befond.evaluation import consistency

    # The original rebuttal's two-atom validation case has matched cosines 1 and 0.6.
    a = torch.tensor([[1., 0.], [.8, .6]])
    b = torch.tensor([[0., -1.], [1., 0.]])
    dewhitener = torch.diag(torch.tensor([4., 1.]))
    normalizer = ActivationNormalizer("whiten", mean=torch.tensor([50., -12.]),
                                     whitener=dewhitener.inverse(), dewhitener=dewhitener)
    norm_path = tmp_path / "normalization.pt"
    torch.save(normalizer.state_dict(), norm_path)
    runs, checkpoints = [], []
    for seed, raw in ((0, a), (1, b), (2, a), (0, a[:1])):
        run = tmp_path / f"width-{len(raw)}-seed-{seed}"
        config = {"model": {"input_dim": 2, "num_latents": len(raw), "seed": seed, "fit_dec_bias": True},
                  "train": {"train_steps": 12207},
                  "data": {"normalization": "whiten", "normalization_path": str(norm_path)}}
        _save_json(run / "config.json", config)
        model = BeFOND(ModelConfig(**config["model"]))
        with torch.no_grad():
            model.decoder.copy_((raw @ dewhitener.inverse()).T)
            model.bias.fill_(10 * seed)
            model.prior_logits.fill_(-100)
        checkpoint = run / "checkpoints" / "checkpoint-00012207.pt"
        save_checkpoint(model, checkpoint, config=config, step=12207)
        runs.append(str(run))
        checkpoints.append(str(checkpoint))

    path = tmp_path / "pair.json"
    consistency.main(["--metric", "pw-mcc", *checkpoints[:2], "--output", str(path)])
    pair = json.loads(path.read_text())
    assert pair["method"] == "hungarian" and pair["n_matched"] == 2
    assert pair["mcc"] == pytest.approx(.8)
    assert (pair["left"]["seed"], pair["right"]["seed"]) == (0, 1)

    output = tmp_path / "cohort"
    consistency.main(["--metric", "pw-mcc", "--runs", *runs, "--output", str(output)])
    widths = json.loads((output / "summary.json").read_text())["widths"]
    assert [(group["width"], group["n_pairs"]) for group in widths] == [(2, 3)]
    assert widths[0]["mean_mcc"] == pytest.approx((1 + .8 + .8) / 3)


def test_paper_mcc_sparse_assignment():
    from befond.evaluation.matching import match_dictionary_atoms
    from befond.evaluation.rebuttal_matching import match_rebuttal_atoms

    # The dense optimum needs edge (0, 1). More than 256 edges outrank it
    # in both directions, so the historical candidate graph excludes it.
    width = 270
    similarities = torch.eye(width)
    similarities[0, 0] = similarities[1, 1] = .15
    similarities[0, 1], similarities[1, 0] = .4, 1.
    similarities[0, 2:] = torch.linspace(.51, .52, width - 2)
    similarities[2:, 1] = torch.linspace(.51, .53, width - 2)
    # Embed the desired similarities as cross-dictionary cosines of unit rows.
    columns = similarities.T / 16
    left = torch.nn.functional.pad(torch.eye(width), (0, 1))
    right = torch.cat((columns, (1 - columns.square().sum(1, keepdim=True)).sqrt()), dim=1)
    rows, cols, scores = match_rebuttal_atoms(left, right, "top256")
    expected = match_dictionary_atoms(left, right, "top256", absolute=True)
    for result, reference in zip((rows, cols, scores), expected):
        torch.testing.assert_close(result, reference, check_dtype=False)
    assert cols[0] == width - 1
    dense = match_dictionary_atoms(left, right, "hungarian", absolute=True)
    assert dense[1][0] == 1 and dense[2].mean() > scores.mean()
    # Relabel the same target atoms: the missed edge is now a required diagonal
    # candidate, and the sparse score should recover the dense optimum.
    relabeled = right.clone()
    relabeled[[0, 1]] = right[[1, 0]]
    _, cols, scores = match_rebuttal_atoms(left, relabeled, "top256")
    assert cols[0] == 0
    torch.testing.assert_close(scores.mean(), dense[2].mean())
    # Lower its competitors in the target column. The reverse top-256 search
    # must now recover (0, 1), even though it still misses the forward cut.
    right[1, 2:width] = .3 / 16
    right[1, -1] = (1 - right[1, :width].square().sum()).sqrt()
    _, cols, _ = match_rebuttal_atoms(left, right, "top256")
    assert cols[0] == 1


@pytest.mark.parametrize("native_config", [True, False])
def test_reference_archive_conversion_and_integrity(tmp_path, monkeypatch, native_config):
    hub = pytest.importorskip("huggingface_hub")
    from befond.checkpoints import load_checkpoint
    from befond.data.normalization import StreamingCovariance

    remote = tmp_path / "upstream"
    weights = remote / "checkpoints" / "step-00012207.pt"
    weights.parent.mkdir(parents=True)
    model = BeFOND(ModelConfig(input_dim=3, num_latents=4, inference_integrator="etd1", seed=0))
    torch.save({"metadata": {"seed": 0, "global_step": 12207},
                "model": {"dec.weight": model.decoder.T[:, :, None, None],
                          "dec_log_sigma": model.log_variance / 2,
                          "u_init.0": model.prior_logits, "dec.bias": model.bias}}, weights)
    if native_config:
        recipe = {"model": {"input_dim": 3, "num_latents": 4, "inference_integrator": "etd1"},
                  "train": {"train_steps": 12207}, "data": {"normalization": "whiten"},
                  "evaluation": {"steps": 10}}
        _save_json(remote / "config.json", recipe)
    else:
        _save_json(remote / "ConfigPoisVAE.json", {"truncation_ceiling": 1, "seed": 0,
                   "fit_dec_bias": model.bias is not None, "inference_integrator": "etd1"})
        _save_json(remote / "ConfigTrain.json", {"kl_beta": 1})
    transform = StreamingCovariance(3)
    transform.update(torch.randn(10, 3))
    transform.save(remote / "normalization")
    payloads = [path for path in remote.rglob("*") if path.is_file()]
    digest = sha256_file(weights)
    def update_receipt():
        _save_json(weights.with_suffix(".json"), dict(width=4, seed=0, prefix="run-test", step=12207,
                   checkpoint_sha256=digest, files=[dict(remote=p.relative_to(remote).as_posix(),
                   size=p.stat().st_size, sha256=sha256_file(p)) for p in payloads]))
    update_receipt()
    monkeypatch.setattr(archive, "model_index", lambda: {"checkpoint_archive": {"revision": "a" * 40}, "befond": [
        dict(width=4, seed=0, prefix="run-test", checkpoint_updates=12207, checkpoint_sha256=digest)]})
    monkeypatch.setattr(hub, "hf_hub_download", lambda *, filename, **kw: remote / filename.removeprefix("run-test/"))
    bundle = archive.fetch_reference(4, 0, 12207, tmp_path / "bundle")
    restored, metadata = load_checkpoint(bundle)
    torch.testing.assert_close(restored.decoder, model.decoder)
    assert restored.normalization_path.is_file()
    assert json.loads((bundle / "config.json").read_text()) == {
        "input_dim": 3, "num_latents": 4, "inference_integrator": "etd1"}
    assert restored.config == model.config
    if native_config:
        assert json.loads((bundle / "metadata.json").read_text())["config"] == recipe
        assert metadata["config"]["train"]["kl_beta"] == 1 and metadata["step"] == 12207
        replay = tmp_path / "checkpoint.pt"
        save_checkpoint(model, replay, config=recipe, step=12207)
        assert compare_weights.compare_checkpoint(replay)["bitwise_equal"]
        model.prior_logits[0] += 1
        save_checkpoint(model, replay, config=recipe, step=12207)
        compared = compare_weights.compare_checkpoint(replay)
        assert not compared["bitwise_equal"] and compared["tensors"]["decoder"]["bitwise_equal"]
        assert compared["tensors"]["prior_logits"]["max_abs_error"] == 1
        for key, value, message in (("seed", 2, "seed"), ("input_dim", 5, "dimensions")):
            _save_json(remote / "config.json", {**recipe, "model": {**recipe["model"], key: value}})
            update_receipt()
            with pytest.raises(ValueError, match=message):
                archive.fetch_reference(4, 0, 12207, tmp_path / "mismatched")
            assert not (tmp_path / "mismatched").exists()
        _save_json(remote / "config.json", recipe)
        update_receipt()
    weights.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        archive.fetch_reference(4, 0, 12207, tmp_path / "corrupt")
    assert not (tmp_path / "corrupt").exists()


def test_public_cli_dispatches_all_gemma_families(tmp_path, monkeypatch):
    from befond.evaluation import benchmarks, core, diagnostics, ravel, sae_probes, sparse_probe

    calls = []
    model = BeFOND(ModelConfig(input_dim=3, num_latents=4, inference_integrator="etd1"))
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(model, checkpoint, step=7, config={
        "train": {"kl_beta": 1}, "data": {"normalization": "none"}, "evaluation": {"steps": 1}})
    def adapter(model, normalizer, **kwargs):
        return BeFONDAdapter(model, normalizer, cfg=SimpleNamespace(d_sae=4, d_in=3), **kwargs)
    def score(name):
        def run(*args, **kwargs):
            calls.append(name)
            return {"eval_config": {}, "eval_result_metrics": {"score": 1}}
        return run
    monkeypatch.setattr(evaluate, "BeFONDAdapter", adapter)
    monkeypatch.setattr(evaluate, "load_gemma", lambda device: object())
    monkeypatch.setattr(diagnostics, "run_diagnostics", score("diagnostics"))
    monkeypatch.setattr(core, "core_config", lambda _: object())
    monkeypatch.setattr(core, "run_core", score("core"))
    monkeypatch.setattr(sparse_probe, "run_sparse_probe", score("probe"))
    monkeypatch.setattr(sae_probes, "sae_probes_config", lambda _: object())
    monkeypatch.setattr(sae_probes, "run_sae_probes", score("sae_probes"))
    monkeypatch.setattr(ravel, "ravel_config", lambda _: object())
    monkeypatch.setattr(ravel, "ravel_tasks", lambda _: {"city": object()})
    monkeypatch.setattr(ravel, "load_ravel_model", lambda _: object())
    monkeypatch.setattr(ravel, "run_ravel", score("ravel"))
    monkeypatch.setattr(ravel, "merge_ravel", lambda config, results: results["city"])
    monkeypatch.setattr(benchmarks, "benchmark_configs",
                        lambda _: {name: object() for name in ("absorption", "scr", "tpp")})
    monkeypatch.setattr(benchmarks, "prepare_benchmark_cache", lambda *args: None)
    monkeypatch.setattr(benchmarks, "run_benchmark", lambda name, *args: score(name)())
    output = tmp_path / "full"
    args = [str(checkpoint), "--device", "cpu", "--output", str(output),
            "--cache", str(tmp_path / "cache"), "--evals", *evaluate.FAMILIES]
    evaluate.main(args)
    evaluate.main(args)
    assert calls == list(evaluate.FAMILIES)
    assert all(json.loads((output / f"{name}.json").read_text())["eval_result_metrics"]["score"] == 1
               for name in evaluate.FAMILIES)


def test_archive_upload_verifies_remote_bytes_before_receipt(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    import hashlib

    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "checkpoint-00000001.pt").write_bytes(b"immutable weights")
    _save_json(run / "config.json", {"train": {"train_steps": 1}})
    remote = {}
    class API:
        def repo_info(self, *args, **kwargs):
            return SimpleNamespace(private=False, sha="previous")
        def create_commit(self, *, operations, parent_commit, **kwargs):
            assert parent_commit == "previous"
            for op in operations:
                remote[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()
            return SimpleNamespace(oid="verified")
        def get_paths_info(self, repo, *, paths, revision, repo_type):
            assert repo_type == "dataset"
            if revision == "previous":
                return []
            assert revision == "verified"
            entries = []
            for name in paths:
                data = remote[name]
                git = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if name.endswith(".pt") else None
                entries.append(SimpleNamespace(path=name, size=len(data), lfs=lfs, blob_id=git))
            return entries
    api = API()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    receipt = archive.upload_run(run, "example/checkpoints", "cohort/seed-1")
    assert receipt["revision"] == "verified" and (run / "archive_receipt.json").exists()
    weights = run / "checkpoints/checkpoint-00000001.pt"
    remote["cohort/seed-1/weights.pt"] = b"modified"
    with pytest.raises(ValueError, match="Remote payload mismatch"):
        archive.verify_upload(api, "example/checkpoints", "verified", {"cohort/seed-1/weights.pt": weights})
