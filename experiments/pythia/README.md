# Pythia SAE overlap

Compare iterative FOND inference with released TopK SAEs on Pythia-160M layer-six MLP activations. The [specification](spec.py) pins the Pythia model, the preshuffled Pile shard, released weights and alignment revisions. The public model has 768 input coordinates. The reference dictionaries have 32,768 features and the released TopK SAEs select 32.

Install `pip install -e '.[pythia]'`. Prepare training and held-out token slices. The full training prefix is 4,000,000 contexts of 2,049 uint16 tokens, about 16.4 GB. A smaller prefix can exercise the training command. Keep the held-out offset at 4,000,000 when comparing with released SAEs.

```bash
python -m experiments.pythia.prepare data/pythia/first_4m_ctx2049.bin
python -m experiments.pythia.prepare data/pythia/heldout_after_4m_64_ctx2049.bin \
    --start-example 4000000 --max-examples 64
python -m experiments.pythia.train --device cuda --seed 0 --output outputs/pythia/seed0
```

The FOND trainer extracts raw activations on demand with a bounded context shuffle buffer. It uses a truncated-Poisson ceiling of 3, a linear Gaussian decoder, beta 0.9, prior mean budget 0.04 and NGD. The last context in the training slice is reserved for validation. A completed checkpoint records the seed, token digest, settings and validation MSE. Use `--resume` with the same arguments to continue an interrupted fit from its latest checkpoint.

The authors' alignment verifier recomputes their published encoder and decoder overlap, including the distinct same-target statistic. Fetch only the selected seed pairs:

```bash
python -m experiments.pythia.released_saes --seeds 1 2
python -m experiments.pythia.verify_published_overlap --verify_published
python -m experiments.pythia.compare --fond outputs/pythia/seed0/checkpoint.pt \
    --sae-seeds 1 2 --steps 1 10 100 --device cuda --output outputs/pythia/comparison
```

Each comparison measures decoder cosine alignment in both directions, feature activity, explained variance and the functional agreement of mutually matched codes on the same inputs. Use `--activations` to score an existing matrix of raw held-out layer-six activations.

## Historical TopK trainer

The released seed-2 checkpoint is consistent with a global batch of 64, while the accepted paper reports 32. The launcher exposes both protocols and records the choice. Exact original training provenance is incomplete. The reproduction pins the closest released Sparsify commit and uses the recovered settings.

Use a separate CUDA environment for the historical trainer and its dependency pins:

```bash
pip install -r experiments/pythia/requirements-sparsify.txt
pip install --no-deps -e .
python -m experiments.pythia.train_sae --output_dir outputs/pythia/topk --dry_run
torchrun --standalone --nproc_per_node 8 -m experiments.pythia.train_sae \
    --output_dir outputs/pythia/topk --protocol released_seed2
```

W&B logging is opt-in with `--wandb`. A dry run reads no token data and downloads no models.
