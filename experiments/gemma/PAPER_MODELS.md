# Selected Gemma paper models

[`paper_models.json`](paper_models.json) maps the selected Gemma comparison to
model configurations and source run/checkpoint identities. It contains the
models selected for sparse probing and RAVEL, without the pilot search results.
When probing and RAVEL select different sparsities, both models are identified.

## BeFOND

The reference cohort contains five seeds at each width. All 20 recipes use plain
ETD1, 12,207 decoder updates, global batch size 4,096 and whitening fitted on
500M tokens. The five 524,288-latent recipes use the replacement cohort’s
initialization and prior retention. Final benchmark evaluation uses 10 inference
steps and training validation uses 100.

| Width | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| ---: | --- | --- | --- | --- | --- |
| 16,384 | [config](../../configs/gemma-16k-seed0.json) | [config](../../configs/gemma-16k-seed1.json) | [config](../../configs/gemma-16k-seed2.json) | [config](../../configs/gemma-16k-seed3.json) | [config](../../configs/gemma-16k-seed4.json) |
| 65,536 | [config](../../configs/gemma-64k-seed0.json) | [config](../../configs/gemma-64k-seed1.json) | [config](../../configs/gemma-64k-seed2.json) | [config](../../configs/gemma-64k-seed3.json) | [config](../../configs/gemma-64k-seed4.json) |
| 131,072 | [config](../../configs/gemma-128k-seed0.json) | [config](../../configs/gemma-128k-seed1.json) | [config](../../configs/gemma-128k-seed2.json) | [config](../../configs/gemma-128k-seed3.json) | [config](../../configs/gemma-128k-seed4.json) |
| 524,288 | [config](../../configs/gemma-512k-seed0.json) | [config](../../configs/gemma-512k-seed1.json) | [config](../../configs/gemma-512k-seed2.json) | [config](../../configs/gemma-512k-seed3.json) | [config](../../configs/gemma-512k-seed4.json) |

Each entry in [paper_models.json](paper_models.json) gives the run ID, archive
prefix and SHA-256 of its final checkpoint. The public archive contains all 13
checkpoint steps per run and their benchmark results at a [fixed Hugging Face
revision](https://huggingface.co/datasets/principled-adaptation-lab/befond-checkpoints/tree/a4e553b471d6a5c5afc11e62ad520ba3b3eff885/gemma-2-2b/layer-12).
Fetch a released fit or train a fresh fit with its recorded hyperparameters.

```bash
python -m experiments.gemma.archive fetch --width 65536 --seed 4 --output outputs/gemma-64k-s4
python -m experiments.gemma.evaluate outputs/gemma-64k-s4 --config configs/gemma-64k-seed4.json \
  --device cuda:0 --output outputs/eval-64k-s4
python -m experiments.gemma.train --config configs/gemma-64k-seed4.json --show-config
```

The fetch command checks each file’s SHA-256 and exports a native inference
bundle. A full retraining of width 16,384, seed 3 reproduced every learned
tensor bit for bit at updates 1,000, 12,000 and 12,207. The
[comparison report](../../results/gemma_16k_seed3_replay.json) records the
environment and results for this seed. The [reproduction workflow](README.md#reference-cohort)
gives the training and weight-comparison commands.

## BatchTopK and Matryoshka BatchTopK

The index records the exported SAE parameters and training settings for each
selected configuration, plus the five source checkpoints (seeds 1–5). Each
source `training_config.json` is identified by an immutable Hugging Face revision
and SHA-256 hash. The original Gemma MultiSAETrainer code and its full optimizer
configuration are still needed for exact retraining; the exports do not record
optimizer betas or epsilon. The compact models under `baselines/sae` are not
substitutes for that trainer.

| Width | BatchTopK L0: probing / RAVEL | Matryoshka L0: probing / RAVEL |
| ---: | ---: | ---: |
| 16,384 | 400 / 400 | 200 / 400 |
| 65,536 | 400 / 800 | 400 / 400 |
| 131,072 | 600 / 600 | 200 / 400 |
| 524,288 | 800 / 800 | 200 / 400 |

Both use 49,999,872 training tokens, batch 4,096, constant learning rate 0.0003,
FP32 SAEs and SAELens 6.51.1. Model and data revisions, whitening provenance,
initialization and auxiliary-loss settings are in the index. Released inference
weights incorporate whitening and accept raw activations; do not whiten them
again. See the [checkpoint release](https://huggingface.co/chanind-goodfire/baseline-saes)
for loading instructions.

## Mean-field + Adam

The selected whitened recipe is implemented in
[`selected_config`](../../baselines/miguel/config.py), for all four widths and
seeds 0–4. The index records its complete configuration at each width. It uses
20 inference steps, 49,999,872 tokens, dictionary LR 0.0005 and norm cap 1.58.

```bash
python -m baselines.miguel.mf config --width 65536 --seed 1 --whiten \
  --output mf-gemma-64k-seed1.json
```

Follow the [mean-field instructions](../../baselines/miguel/README.md) for its
separate environment and training command.

## Gemma Scope

The index identifies the released checkpoints selected at the four shared
widths in the paper's Gemma Scope table. These keep their original preprocessing
and training budgets. They are evaluated checkpoints, not newly trained models.
