# Model bundles and checkpoint releases

## Published Gemma checkpoints

Each run in the Gemma dataset archive has a public training recipe,
`config.json`, and 13 checkpoint steps. Fetch a checkpoint as a portable
inference bundle using the width, seed and optional update number.

```bash
python -m experiments.gemma.archive fetch --width 524288 --seed 4 --output outputs/gemma-524k-s4
```

The default step is the final update, 12,207. The command verifies file hashes,
maps the original weight tensors to BeFOND parameters, and packages the fitted
normalization. Load the result with
`from_pretrained("outputs/gemma-524k-s4")`. The Gemma evaluator reads the
saved recipe from the bundle. Pass `--revision` to the fetch command to use an
earlier dataset commit. [Gemma model index](../experiments/gemma/PAPER_MODELS.md)

For the final SafeTensors weights, paper inference settings, and a raw-activation
encoder and decoder for SAE Lens, see the [SAE Lens inference guide](sae-lens-inference.md).

## Portable inference bundles

Each width has its own bundle directory.

```text
config.json          # Input dimension, width, integrator and model overrides
model.pt             # Tensor-only model state; loaded with weights_only=True
metadata.json        # Schema, model identity, training/evaluation provenance
normalization.pt     # Optional frozen transform from raw to training coordinates
```

`save_pretrained(model, directory, metadata=..., normalization_path=...)` creates
a bundle. `from_pretrained(path_or_repo, subfolder=..., revision=...)` loads one.
Only the requested width's files are downloaded. Use a fixed Hub commit for
reproducible evaluation. No token, W&B access, source checkout, or remote Python
code is needed to load a public bundle.

Bundles and native checkpoints save `inference_integrator` with the model
configuration. Loading preserves that choice, including historical `etd1`
models. If an older checkpoint, bundle, or converted research configuration
omits the field, loading or conversion uses the original `etd1` default.
New models default to `etd1_guarded`. Gemma reference recipes select `etd1`.
Both integrators, as well as `euler`, can be saved and loaded. See the
[algorithm guide](algorithm.md#inference) for the guarded update's constraints.

The model's `infer` method takes observations in training coordinates. A loaded
model exposes `normalization_path` and `pretrained_metadata`. The benchmark
adapter applies that saved transform to raw activations and maps decoder atoms
and reconstructions back to raw coordinates. Direct users can load it with:

```python
import torch
from befond.data.normalization import ActivationNormalizer

normalizer = ActivationNormalizer.from_state_dict(
    torch.load(model.normalization_path, map_location="cpu", weights_only=True))
posterior = model.infer(normalizer.transform(raw_x), steps=100)
raw_reconstruction = normalizer.inverse(model.reconstruct(posterior.mean))
```

For models trained without normalization use `ActivationNormalizer.none()`.

## Convert existing research fits

Run conversion where the trusted fit files are available. It does not import
the research package and accepts only the Bernoulli NGD case:

```bash
befond-convert /path/to/ckpt_latest.pt \
  --model-config "$ORIGINAL_MODEL_CONFIG" \
  --training-config "$ORIGINAL_TRAIN_CONFIG" \
  --normalization /path/to/normalization.pt \
  --output outputs/converted-width
```

Older private fits may contain Python objects requiring `--trusted`. Only use
that option for your own trusted files. Converted/public model weights use the
restricted tensor loader. Conversion transposes decoder atoms into `[D,K]` and
converts stored log standard deviation into log variance. Width and input
dimension are inferred from the actual weight tensor.

`--normalization` also accepts the original normalization directory. Select its
mode with `--normalization-mode whiten` (the default) or the matching scalar
normalization mode. Conversion saves a portable tensor transform inside the
bundle. Clamped, stochastic, and non-Bernoulli research configurations are
rejected rather than silently changing inference.

Verify a converted model against its original inference outputs and include its
normalization before publication. Publishing the files is a separate action;
the loader does not upload or create Hub repositories.

## Training continuation

`checkpoint.pt` stores the completed step count, model and training settings,
random state, and any data-source state. Continuation checks model, data, and
training-critical settings. Width cannot change during resume. A pretrained
inference bundle is not a replacement for a training checkpoint.

Miguel, David, and the compact SAE family retain their own model formats and
loaders under `baselines/`, because their parameters and optimizers differ.
