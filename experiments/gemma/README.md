# Gemma activations and SAEBench

This path learns a BeFOND dictionary on the layer-12 post-residual activations of Gemma-2-2B. [`configs/gemma.json`](../../configs/gemma.json) holds the 16K development preset. [Paper models](PAPER_MODELS.md) lists the configurations across 16K–524K and the corresponding baselines. The model, tokenizer, corpus, and benchmark revisions are pinned in [`befond/data/gemma_spec.py`](../../befond/data/gemma_spec.py).

The development preset uses guarded ETD1. Each of the twenty reference recipes uses plain ETD1, as in the archived fits. The [algorithm guide](../../docs/algorithm.md#inference) describes both updates.

For a quick check, use the base installation and run these commands **from the repository root**:

```bash
python -m experiments.gemma.train --show-config
python -m experiments.gemma.evaluate --help
```

These print settings and options without loading Gemma, downloading data, or training. Start reading with [`prepare.py`](prepare.py) for token splits, [`extract.py`](extract.py) for activations, and [`evaluate.py`](evaluate.py) for benchmark orchestration. [`train.py`](train.py) delegates to the shared BeFOND trainer.

Use the separate optional `gemma` environment from the [root README](../../README.md). Obtain access to `google/gemma-2-2b` and authenticate Hugging Face in your own environment, then run **from the repository root**:

```bash
python -m experiments.gemma.prepare --data-dir data/gemma
python -m experiments.gemma.extract --device cuda:0 --data-dir data/gemma
python -m experiments.gemma.normalize --device cuda:0 --data-dir data/gemma
python -m experiments.gemma.train --device cuda:0 --output outputs/gemma
python -m experiments.gemma.evaluate CHECKPOINT --device cuda:0 --output outputs/gemma/evaluation
```

`CHECKPOINT` is a checkpoint file or exported model directory. Saved training metadata supplies evaluation and normalization settings. Use `--config configs/gemma.json` for a converted bundle that lacks these settings.

Preparation reserves disjoint document ranges for 65,536 validation tokens, 65,536 calibration tokens, and 500 million training tokens from Pile Uncopyrighted. It tokenizes each document separately with BOS and at most 1,024 tokens, without packing; BOS and padding activations are excluded. Extraction stores native BF16 activations in verified, resumable shards.

The full training activation cache occupies about **2.30 TB**, before model weights, token files, evaluation caches, and checkpoints. Whitening uses all 500 million prepared training tokens. Normalization accumulation can resume from its saved progress. The default recipe uses 16,384 dictionary atoms and a maximum training inference horizon of 100. Its 50 million-token budget allows 12,207 complete batches of 4,096 tokens. The feeder shuffles the first 49,999,872 tokens in blocks, then each worker whitens its share of each batch. Final evaluation uses 10 inference steps; training validation uses 100. Recorded evaluation overrides are applied separately from the training inference settings. For an older checkpoint whose saved config uses 100 evaluation steps, pass `--steps 10` explicitly, or supply the matching selected paper config.

For a bounded preparation check, `prepare` accepts `--training-tokens`, `--validation-tokens`, and `--calibration-tokens`. Use a separate data directory and update the configuration's data paths and token budget. Reduced preparation changes the fitted normalization and is not the full default experiment.

The default evaluation runs SAE Probes and RAVEL. To run one family or a small probe subset:

```bash
python -m experiments.gemma.evaluate CHECKPOINT --device cuda:0 \
  --output outputs/gemma/probes --evals sae_probes
python -m experiments.gemma.evaluate CHECKPOINT --device cuda:0 \
  --output outputs/gemma/short --evals sae_probes --sae-probes-datasets DATASET_NAME
```

Upstream SAE Probes defines valid dataset names and feature selection, probe fitting, and scoring. Raw language-model activations are cached under `data/gemma/evaluation`. RAVEL uses the pinned Hugging Face model and dataset, keeps gradients through the intervention mask and linear decoder, and aggregates only after every configured entity completes. Reusing an output directory resumes its completed evaluations; changing inference settings requires another output directory.

Guarded ETD1 shares one accepted gain across each inference microbatch, so changing microbatch composition or size can change results. `--microbatch-size` overrides `evaluation.microbatch_size`; its effective value is recorded in `evaluation_config.json` with the outputs. Keep it fixed for comparisons and use a separate output directory when changing it.

[`befond/evaluation/adapter.py`](../../befond/evaluation/adapter.py) is the central interface: it whitens raw activations, performs Bernoulli inference, applies `p * (p > 0.5)`, and rescales codes by raw decoder norms. Its decoder maps back into the language model's original activation coordinates. The adapter freezes BeFOND parameters but preserves decoder gradients needed by RAVEL.

## Reference cohort

The [model index](PAPER_MODELS.md) covers seeds 0–4 at widths 16K, 64K,
128K and 512K. The example below replays the **16K seed-3 fit**. The ordered
tokens and original whitening transform are public. To extract the activations,
use a Hugging Face account with approved access to `google/gemma-2-2b` and
authenticate with `hf auth login`.

Use the pinned Gemma extra in Python 3.11. The original extraction ran on one
H100 80GB HBM3 with four prompts per forward pass. Training used eight H200s.
Both used PyTorch `2.7.1+cu126` (CUDA 12.6). Extraction used the `highest`
FP32 matmul precision with TF32 disabled for matmul.

```bash
hf download principled-adaptation-lab/gemma-2-2b-l12-reproduction --repo-type dataset \
  --revision 81d7a6384c09229b09941f298ea3c8834702d29d \
  --include 'Datasets/saebench/gemma2-2b-l12-500m/*' --local-dir inputs
DATA=inputs/Datasets/saebench/gemma2-2b-l12-500m
python -m experiments.gemma.extract --data-dir "$DATA" --device cuda:0 --llm-batch-size 4 --max-train-shards 48
(
  set -o pipefail
  cd "$DATA/activations" &&
  jq -r '.splits | (.validation.shards + .calibration.shards + .train.shards[:48])[] |
    "\(.sha256)  \(.file)"' ../normalization/source_activation_manifest.json |
    sha256sum -c -
) &&
torchrun --standalone --nproc_per_node=8 -m experiments.gemma.train \
  --config configs/gemma-16k-seed3.json --device cuda --output outputs/gemma-16k-s3 \
  --set "data.path=$DATA" --set "data.normalization_path=$DATA/normalization"
```

Extraction verifies the pinned token files. Before training, `jq` and
`sha256sum` check the regenerated BF16 shards against the published SHA-256
hashes. The 48 training shards and two held-out splits require approximately
233 GB. The recipe verifies the prepared-data and whitening manifests. Keep
the original whitener fitted on 500M tokens for the 50M-token training prefix.
The model index also gives the command to fetch a trained checkpoint directly.

To compare a fresh run's weights with the published fit, pass its retained
checkpoints to the comparison command. It reads the width, seed and update
from each file and verifies the matching Hugging Face checkpoint by SHA-256.
For each parameter it reports bitwise equality, maximum absolute error and
the L2 norm of the difference divided by the reference L2 norm.

```bash
python -m experiments.gemma.compare_weights \
  outputs/gemma-16k-s3/checkpoints/checkpoint-00001000.pt \
  outputs/gemma-16k-s3/checkpoints/checkpoint-00012000.pt \
  outputs/gemma-16k-s3/checkpoints/checkpoint-00012207.pt
```

Training from the seed-3 initialization on eight H200s with the original
activation shards reproduced the decoder, bias, log variance and prior logits
bit for bit at all three updates. The [comparison report](../../results/gemma_16k_seed3_replay.json)
records the software versions, checkpoint hashes and errors for each tensor.

### Evaluation and dictionary comparisons

Use `--evals` to select native SAEBench core metrics, conventional reconstruction
and activity diagnostics, feature absorption, spurious correlation removal (SCR),
targeted probe perturbation (TPP), original sparse probes, SAE Probes or RAVEL.
The conventional diagnostics report token-weighted reconstruction in raw and
whitened coordinates. Their activity file identifies the checkpoint and prompt
sample used for each feature count.

```bash
python -m experiments.gemma.evaluate CHECKPOINT --config configs/gemma-16k-seed3.json \
  --output outputs/full-suite --evals diagnostics core absorption scr tpp probe
python -m experiments.gemma.reproduce outputs/gemma-16k-s3 --plan
python -m experiments.gemma.reproduce outputs/gemma-16k-s3 --device cuda:0
python -m befond.evaluation.consistency --runs outputs/gemma-16k-s3 outputs/gemma-16k-s1 \
  --output outputs/consistency --device cuda:0
```

The reproduction command scores the 13 retained checkpoints at T=10. The final
checkpoint also gets the full core suite, a depth sweep over T=1, 2, 5, 20, 50
and 100, and matched-L0 evaluations at 200, 400, 600 and 800 active features.
Each matched-L0 run fits its logit cutoff on 8,192 reserved calibration tokens
and keeps the posterior amplitude of selected features. Use `--steps 12207` for
the final checkpoint alone. Separate workers can run the same command on a
shared filesystem. File locks assign jobs and completed jobs have SHA-256
receipts. Set `TMPDIR` on a filesystem with space for the feature caches when
evaluating wide dictionaries.

Dictionary comparisons use absolute cosine in raw and whitened coordinates for
both all and observed-active atoms. Same-width seed pairs and same-seed width
pairs use bidirectional sampled nearest neighbors (8,192 queries, five sampling
seeds). Up to 16,384 atoms the command also computes exact one-to-one matching.

### Reproduce cross-seed PW-MCC

The rebuttal compared the final step 12,207 dictionaries for seeds 0–2 at
16K, 65K and 131K. The post-rebuttal figure used seeds 0–4 and added 524K.
The 65K seed 0–1 pair can be replayed directly from the pinned checkpoint archive.

```bash
python -m experiments.gemma.archive fetch --width 65536 --seed 0 --output outputs/mcc/65k-s0
python -m experiments.gemma.archive fetch --width 65536 --seed 1 --output outputs/mcc/65k-s1
python -m befond.evaluation.consistency --metric pw-mcc outputs/mcc/65k-s0 outputs/mcc/65k-s1 \
  --output outputs/mcc/pair.json --device cuda:0
```

The archived score for this pair is **0.5556640473**. PW-MCC applies the fitted
inverse whitening to every decoder direction, including inactive atoms, and
uses FP32 absolute cosine in raw Gemma residual coordinates. The reported MCC
is the mean score of a full one-to-one assignment. At 16K the assignment is
dense Hungarian. At 65K, 131K and 524K, the solver maximizes the sum on the
union of both directions’ top-256 candidates and all diagonal edges. The dense
optimum can be higher. Wide comparisons tile the matrix products on the
requested device and solve the sparse graph exactly on the CPU.

For the five-seed figure, pass all 20 final bundles or training run directories
to `--metric pw-mcc --runs ... --output outputs/mcc/cohort`. Each width in
`summary.json` averages its ten distinct seed pairs. Each pair file records
its score, matching method, atom count and checkpoint identities. PW-MCC
requires only the checkpoints and their fitted normalization.

To archive a completed native run, choose a new prefix in your public Hugging
Face dataset. The uploader includes retained checkpoints, the final inference
bundle and completed evaluation products. It verifies file sizes and SHA-256
or Git blob identities at the new revision before writing a local receipt.

```bash
python -m experiments.gemma.archive upload outputs/gemma-16k-s3 \
  --repo YOUR_ACCOUNT/YOUR_DATASET --prefix gemma-16k-s3
```

For W&B curves in the run explorer, pass `--wandb-source ENTITY/PROJECT/RUN_ID`
to `evaluate` or `reproduce`. Each checkpoint and evaluation variant updates a
deterministic summary in `ENTITY/PROJECT_eval`. Rerunning the command can publish
existing local scores. Install the `logging` extra to enable this option.
