"""Check the public calibration bundle and observation-only norm scores together."""

import torch

from befond.calibration import calibrate_dictionary
from befond.checkpoints import from_pretrained, save_pretrained
from befond.norm_selection import score_pilot, select_norm, unit_directions
from befond.norm_selection.bounds import collect_statistics, suggest_norms


def test_fixed_direction_fit_and_held_out_pilot(tmp_path):
    rng = torch.Generator().manual_seed(12)
    dictionary = torch.randn(6, 4, generator=rng)
    x = torch.randn(96, 4, generator=rng) + 0.5
    model = calibrate_dictionary(dictionary, x[:48], bias=torch.zeros(4), prior_budget=0.1,
                                 steps=3, batch_size=8, prior_every=1, prior_steps=4,
                                 inference_steps=3, learning_rate=0.02)
    save_pretrained(model, tmp_path)
    recovered = from_pretrained(tmp_path)
    directions = unit_directions(recovered.decoder.T)
    torch.testing.assert_close(directions, unit_directions(dictionary))
    assert not torch.allclose(model.decoder.T.norm(dim=1), dictionary.norm(dim=1))
    assert (model.variance > 0).all() and not torch.allclose(model.bias, torch.zeros(4))
    assert 0 < model.prior.mean() <= 0.100001
    bounds = suggest_norms(collect_statistics(x[:48].split(10)), 2)
    torch.testing.assert_close(torch.tensor(bounds[0]["c"]), (x[:48].var(0, unbiased=False).sum()/2).sqrt())
    score = score_pilot(norm=1., calibration=[x[48:64]], amplitude_fit=[x[64:80]],
                        validation=[x[80:]], infer=lambda batch: recovered.infer(batch, steps=3).logits,
                        decode_support=lambda mask: mask @ directions, target_mean_l0=2., bias=model.bias)
    assert score.fit_samples == score.validation_samples == 16
    assert score.validation_mse >= 0 and score.calibration.calibration_mean_l0 == 2
    assert select_norm([1., 2., 3.], [3., score.validation_mse, 3.]).best_pilot_norm == 2.
