# Experiment configuration

This folder makes the current experiment hyperparameters visible in one place.
Edit a JSON file or override a setting on the command line; each run saves its
fully resolved configuration with the results.

Each experiment JSON groups its main settings into four parts:

- `model`: dictionary size, initialization, Bernoulli inference, learned prior/bias/variance.
- `train`: update counts, learning-rate schedule, inference-horizon sampling, NGD solvers, prior fits, and decoder constraints.
- `data`: benchmark identity, preparation paths, preprocessing, and training stream.
- `evaluation`: held-out sample counts, inference depth, and readout.

The development presets use guarded ETD1. The Gemma width/seed configurations
use the plain ETD1 integrator from the five-seed reference cohort. Synthetic
and superposition base files are development presets and use unwhitened inputs.
The [algorithm guide](../docs/algorithm.md#inference) explains the integrators.

| Configuration | Input dimension | Dictionary width | Main updates | Preprocessing |
| --- | ---: | ---: | ---: | --- |
| [`synthetic.json`](synthetic.json) | 768 | 16,384 | 250,000 | None |
| [`gemma.json`](gemma.json) | 2,304 | 16,384 | 12,207 | Whitening fitted on 500M tokens |
| [`superposition.json`](superposition.json) | 768 | 4,096 | 8,000 of a 100,000-step schedule | None |

`gemma-{16,64,128,512}k-seed{0,1,2,3,4}.json` gives the 20 reference
recipes. Training validation uses 100 steps and final evaluation uses 10. The
reference fits retain checkpoints every 1,000 updates and at update 12,207.
The [paper model index](../experiments/gemma/PAPER_MODELS.md) identifies each
released fit by its archive path and final weight hash.

The selected synthetic seed-0 parameters are in
[`synthetic-paper-seed0.json`](synthetic-paper-seed0.json) (seven full-width
recovery methods) and [`superposition-paper-seed0.json`](superposition-paper-seed0.json)
(seven methods at each of six input dimensions, with 4,096 learned latents).
These parameter records retain native configuration names and identify the
figure, table, source run, evaluation settings, and seed-0 values. They contain
only plotted configurations, not search grids, and are reference records rather
than inputs to `befond-train`. The main-text figures aggregate three seeds;
these files document the seed-0 runs only. Their BeFOND entries retain the
original `etd1` integrator because these files record historical runs.

Preparation and evaluation commands are documented under
[`experiments/`](../experiments/README.md).

## Inspect and check a configuration

From the repository root, print the resolved settings without training or
downloading data. These commands only need the core installation:

```bash
pip install -e .
python -m experiments.synthetic.train --show-config
python -m experiments.gemma.train --show-config
python -m experiments.superposition.train --show-config
```

Try an override and inspect the resulting settings:

```bash
python -m experiments.synthetic.train --show-config \
  --set model.num_latents=32768 --set train.lr=0.02
```

Unknown fields and invalid model/training values raise an error. Setting
`train_steps: null` resolves it from the token budget divided by the batch size.
Selected Gemma recipes explicitly record 12,207 updates.

Training overrides use `--set section.key=JSON`. For example, `--set model.num_latents=65536` changes dictionary width. Changing width alone does not retune the initialization, norm target, sparsity budget, or other settings. Keep every chosen setting with the resulting checkpoint.

The development recipes accept `--set model.inference_integrator='"etd1"'` to
select plain ETD1. Saved checkpoints retain their recorded integrator.
