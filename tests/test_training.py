"""Training continuation and public artifact contracts, without external data."""

import json

import pytest
import torch

from befond.checkpoints import (convert_legacy, from_pretrained, load_checkpoint,
                                save_checkpoint, save_pretrained)
from befond.config import json_ready, load_config, resolve_config
from befond.data import make_source
from befond.data.normalization import ActivationNormalizer
from befond.training import train


def configuration():
    return resolve_config({
        "model": {"input_dim": 5, "num_latents": 7, "seed": 2,
                  "fit_dec_var": True, "fit_dec_bias": True,
                  "t_outer": 3, "inference_h": 0.5},
        "train": {"train_steps": 6, "batch_size": 9, "lr": 0.01,
                  "lr_min": 0.001, "horizon_dist": "uniform",
                  "ngd_prior_update_every": 2, "ngd_prior_t_outer": 4,
                  "ngd_freeze_variance_after": 3, "r0_budget": 0.1,
                  "r0_floor": 1e-5, "eval_freq": 2, "eval_batch_size": 7,
                  "chkpt_freq": 2, "log_freq": 2},
        "data": {"kind": "toy", "seed": 3, "activity": 0.1, "noise": 0.05},
        "evaluation": {"steps": 4},
    })


def test_gemma_reference_training_scopes_precision(tmp_path, monkeypatch):
    import befond.training as training

    config = configuration()
    config["data"]["kind"] = "gemma"
    original = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    seen = []

    def observe(*args):
        seen.append((torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
                     torch.backends.cudnn.allow_tf32, torch.is_autocast_enabled("cpu")))
        raise InterruptedError

    monkeypatch.setattr(training, "_train", observe)
    try:
        torch.set_float32_matmul_precision("medium")
        torch.backends.cudnn.allow_tf32 = True
        with torch.autocast("cpu"):
            with pytest.raises(InterruptedError):
                train(config, tmp_path)
            config["data"]["kind"] = "toy"
            with pytest.raises(InterruptedError):
                train(config, tmp_path)
        assert seen == [("highest", False, False, False), ("medium", True, True, True)]
    finally:
        torch.set_float32_matmul_precision(original[0])
        torch.backends.cudnn.allow_tf32 = original[1]


def test_training_resume_and_portable_bundle(tmp_path):
    config = configuration()
    uninterrupted = train(config, tmp_path / "continuous")
    config["train"]["stop_after_updates"] = 3
    train(config, tmp_path / "resumed")
    # Older public checkpoints stored the previously fixed moment setting.
    checkpoint = tmp_path / "resumed/checkpoint.pt"
    saved = torch.load(checkpoint, weights_only=True)
    saved["config"]["train"]["ngd_moment_mode"] = "current"
    torch.save(saved, checkpoint)
    config["train"]["stop_after_updates"] = None
    resumed = train(config, tmp_path / "resumed", resume=checkpoint)
    assert "ngd_moment_mode" not in torch.load(checkpoint, weights_only=True)["config"]["train"]
    saved["config"]["train"]["ngd_moment_mode"] = "running_average"
    with pytest.raises(ValueError, match="current Bernoulli posterior moments"):
        resolve_config(saved["config"])
    for name, tensor in uninterrupted.state_dict().items():
        torch.testing.assert_close(tensor, resumed.state_dict()[name], atol=0, rtol=0)
    loaded = from_pretrained(tmp_path / "resumed/pretrained")
    x = make_source(config).sample(11, 0, "test")
    torch.testing.assert_close(loaded.infer(x).logits, resumed.infer(x).logits, atol=0, rtol=0)
    normalizer = ActivationNormalizer.from_state_dict(torch.load(
        loaded.normalization_path, weights_only=True))
    torch.testing.assert_close(normalizer.transform(x), x)
    assert loaded.pretrained_metadata["step"] == 6
    recipe_path = tmp_path / "resumed/config.json"
    recipe = json.loads(recipe_path.read_text())
    assert recipe["model"]["inference_integrator"] == config["model"]["inference_integrator"]
    assert "l0_target" not in recipe["train"] and "logging" not in recipe
    assert recipe == json.loads((tmp_path / "resumed/pretrained/metadata.json").read_text())["config"]
    assert json_ready(load_config(recipe_path)) == loaded.pretrained_metadata["config"] == json_ready(config)


@pytest.mark.parametrize("integrator", [None, "etd1_guarded"])
def test_legacy_conversion_preserves_width_precision_and_inference(tmp_path, integrator):
    from befond import BeFOND, ModelConfig

    model = BeFOND(ModelConfig(input_dim=5, num_latents=9, fit_dec_bias=True,
                               inference_h=0.5,
                               inference_integrator=integrator or "etd1")).double()
    original = {"truncation_ceiling": 1, "learning_mode": "ngd", "latent_pixels": 1,
                "fit_dec_bias": True, "inference_h": 0.5}
    if integrator is not None:
        original["inference_integrator"] = integrator
    config_path = tmp_path / "ConfigPoisVAE.json"
    config_path.write_text(json.dumps(original))
    torch.save({"model": {"dec.weight": model.decoder.T[:, :, None, None],
                          "dec.bias": model.bias,
                          "dec_log_sigma": model.log_variance.reshape(5, 1, 1) / 2,
                          "u_init.0": model.prior_logits.reshape(1, 9, 1, 1)},
                "metadata": {"global_step": 5}}, tmp_path / "research.pt")
    convert_legacy(tmp_path / "research.pt", config_path, tmp_path / "bundle")
    loaded = from_pretrained(tmp_path / "bundle")
    x = torch.randn(4, 5, dtype=torch.float64)
    torch.testing.assert_close(loaded.infer(x).logits, model.infer(x).logits, atol=0, rtol=0)
    assert loaded.config.num_latents == 9
    assert loaded.decoder.dtype == torch.float64
    assert loaded.config.inference_integrator == (integrator or "etd1")


def test_native_checkpoint_without_integrator_keeps_original_etd1(tmp_path):
    from befond import BeFOND, ModelConfig

    model = BeFOND(ModelConfig(input_dim=2, num_latents=3, inference_integrator="etd1"))
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(model, path, config={}, step=1)
    saved = torch.load(path, weights_only=True)
    del saved["model_config"]["inference_integrator"]
    torch.save(saved, path)
    restored, _ = load_checkpoint(path)
    assert restored.config.inference_integrator == "etd1"
    x = torch.tensor([[0.7, -0.8]])
    torch.testing.assert_close(restored.infer(x, steps=2).logits,
                               model.infer(x, steps=2).logits, rtol=0, atol=0)


def test_portable_bundle_without_integrator_keeps_original_etd1(tmp_path):
    from befond import BeFOND, ModelConfig

    model = BeFOND(ModelConfig(input_dim=2, num_latents=3,
                               inference_integrator="etd1", inference_h=0.5))
    save_pretrained(model, tmp_path)
    path = tmp_path / "config.json"
    saved = json.loads(path.read_text())
    del saved["inference_integrator"]
    path.write_text(json.dumps(saved))
    restored = from_pretrained(tmp_path)
    assert restored.config.inference_integrator == "etd1"
    x = torch.tensor([[0.7, -0.8]])
    torch.testing.assert_close(restored.infer(x, steps=2).logits,
                               model.infer(x, steps=2).logits, rtol=0, atol=0)


@pytest.mark.parametrize("taylor_budget", [0, 32])
def test_fast_fp32_matches_reference_training(tmp_path, taylor_budget):
    config = configuration()
    config["model"].update(inference_integrator="etd1", inference_prior_retention=0.8)
    config["train"].update(ngd_decoder_solver="matrix_free_phi1_auto",
                           ngd_phi1_auto_taylor_max_applications=taylor_budget)
    reference = train(config, tmp_path / "reference")
    config["train"].update(ngd_backend="fast", ngd_fast_mm_dtype="fp32")
    fast = train(config, tmp_path / "fast")
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(fast.state_dict()[name], value, rtol=5e-5, atol=2e-6)


def test_target_sparsity_and_step_checkpoints_survive_resume(tmp_path, monkeypatch):
    from befond.l0_control import L0Controller

    config = configuration()
    config["train"].update(l0_target=2, decoder_norm_method="soft",
                           l0_calibration_n_samples=21, keep_step_checkpoints=True)
    uninterrupted = train(config, tmp_path / "full")
    folder = tmp_path / "resume"
    config["train"]["stop_after_updates"] = 3
    train(config, folder)
    mid = torch.load(folder / "checkpoints/checkpoint-00000002.pt", weights_only=True)
    assert mid["l0_control"]["updates"] == 1
    assert mid["l0_control"]["calibration"] is None
    config["train"]["stop_after_updates"] = None
    def interrupt(*args):
        raise InterruptedError("preempted during final calibration")

    with monkeypatch.context() as patch:
        patch.setattr(L0Controller, "finish", interrupt)
        with pytest.raises(InterruptedError, match="final calibration"):
            train(config, folder, resume=folder / "checkpoint.pt")
    _, pending = load_checkpoint(folder / "checkpoint.pt")
    assert pending["step"] == config["train"]["train_steps"]
    assert pending["l0_control"]["calibration"] is None
    assert not (folder / "checkpoints/checkpoint-00000006.pt").exists()
    resumed = train(config, folder, resume=folder / "checkpoint.pt")
    for name, tensor in uninterrupted.state_dict().items():
        torch.testing.assert_close(tensor, resumed.state_dict()[name], atol=0, rtol=0)
    _, state = load_checkpoint(folder / "checkpoints/checkpoint-00000006.pt")
    control = state["l0_control"]
    assert control["updates"] == 3
    assert control["calibration"]["n_samples"] == 21
    source = make_source(config)
    active = sum((resumed.infer(source.sample(7, i, "validation"), steps=4).mean > 0.5).sum()
                 for i in range(3))
    assert control["calibration"]["l0"] == pytest.approx(active.item() / 21)
    assert control["calibration"]["within_tol"] == (abs(active.item() / 42 - 1) <= 0.003)
