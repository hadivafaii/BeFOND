import numpy as np
import pytest
import torch

from experiments.counts.learning import fit_prior_, train_ngd
from experiments.counts.model import CountModel, CountPosterior, train_tbptt
from experiments.vision.responses import evaluate_gratings


def test_count_free_energy_flow_and_spatial_training():
    torch.manual_seed(4)
    weights = torch.randn(3, 1, 3, 3) * 0.1
    torch.manual_seed(4)
    torch.testing.assert_close(CountModel(1, 3, 3).decoder.weight, weights, rtol=0, atol=0)
    x = torch.randn(4, 1, 4, 4, dtype=torch.float64)
    for ceiling in (1, 3, None):
        model = CountModel(1, 3, 3, ceiling=ceiling).double()
        u = torch.randn(4, 3, 2, 2, dtype=x.dtype, requires_grad=True)
        q = CountPosterior(u, ceiling)
        reference = model.prior.expand_as(u)
        energy = model.free_energy(x, q, reference, beta=0.9)
        grad = torch.autograd.grad(energy.sum(), u)[0] / q.variance
        proposed, _ = model.frame(x, u, h=0.15, beta=0.9, retention=0, integrator="euler")
        expected = u - 0.15 * grad
        if ceiling is None:
            expected = (6 - torch.nn.functional.softplus(6 - expected)).clamp_min(-30)
        torch.testing.assert_close(proposed.u, expected)
    optimizer = torch.optim.Adam(model.parameters())
    original = model.decoder.weight.detach().clone()
    loss = train_tbptt(
        model,
        x,
        optimizer,
        steps=3,
        truncation=2,
        sampled=True,
        integrator="euler",
        temperature=0.1,
    )
    assert np.isfinite(loss) and not torch.equal(model.decoder.weight, original)
    measured = evaluate_gratings(
        model, (4, 4), frequencies=[1], angles=[0, 90], frames_per_cycle=4, cycles=2
    )
    assert measured["latency_shift_frames"].shape == (3, 3, 2, 2)


def test_dense_count_ngd_and_budgeted_prior():
    x = torch.randn(8, 4, 1, 1)
    for ceiling in (1, 3, None):
        model = CountModel(4, 6, 1, ceiling=ceiling)
        loss = train_ngd(model, x, steps=2, learning_rate=0.03)
        assert np.isfinite(loss)
        fit_prior_(model, torch.full_like(model.prior, 0.6), 0.2, budget=0.1)
        assert CountPosterior(model.prior, ceiling).mean.mean().item() == pytest.approx(
            0.1, abs=1e-6
        )


def test_pythia_hook_stream_and_shared_overlap_metrics(tmp_path):
    pytest.importorskip("pandas")
    from experiments.pythia.compare import feature_run_from_count
    from experiments.pythia.data import ActivationBatches, PythiaActivationSource
    from experiments.pythia.geometry import analyze_feature_pair
    from experiments.pythia.functional import (
        analyze_functional_runs,
        analyze_matched_codes,
        mutual_matches,
    )

    class FakePythia(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Embedding(12, 4)

        def forward(self, input_ids):
            return self.mlp(input_ids)

    path = tmp_path / "tokens.bin"
    np.arange(12, dtype=np.uint16).tofile(path)
    source = PythiaActivationSource(
        path, "cpu", 3, context_length=4, input_dim=4, hookpoint="mlp", model=FakePythia()
    )
    batches = ActivationBatches(source, 1)
    torch.testing.assert_close(batches.sample(4, 0), batches.sample(4, 2))
    heldout = source.read(8, 4)
    assert not (batches.sample(4, 0)[:, None] == heldout).all(-1).any()
    model = CountModel(4, 5, 1, ceiling=3)
    runs = [feature_run_from_count(model, name, h=0.1, beta=0.9) for name in ("first", "second")]
    stats = analyze_functional_runs(runs, heldout, fond_steps=[1, 3], topk=2)
    pair = analyze_feature_pair(*stats.feature_runs(runs))
    matched = analyze_matched_codes(*runs, mutual_matches(pair), heldout, fond_steps=3)
    assert len(stats.summary) == 4
    assert len(matched.matches) == model.prior.numel()
