# Experiment configuration

The training recipes specify the dimensions, seed, integrator and settings that
differ from the public defaults. Use `--show-config` to see every setting, including
the defaults supplied by [ModelConfig](../befond/model.py) and
[TrainConfig](../befond/config.py). Each run writes a compact recipe to
`config.json` and saves the full resolved settings in its training checkpoint.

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
These records identify the figure, table, source run, evaluation settings and
seed-0 values. BeFOND settings use the public model and training field names.
The baseline settings use their original trainers’ names. The figures aggregate
three seeds. These two files document the seed-0 runs and their original
evaluation protocols.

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
