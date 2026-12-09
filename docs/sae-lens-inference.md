# BeFOND inference in SAE Lens

Expose the final Gemma-2-2B layer-12 BeFOND fits through `SAE.from_pretrained`.
Give each registered width/seed pair its own SAE ID. The converter loads the
tensors into an inference-only architecture whose encoder runs the recurrence below.
The SAE accepts raw `blocks.12.hook_resid_post` activations of shape `[..., 2304]`,
returns feature magnitudes of shape `[..., K]`, and decodes them back to raw
activations. Each token starts from the same learned prior. The fits use
`google/gemma-2-2b` at revision `c5ebcd40d208330abc697524c919956e692655cf`,
loaded in BF16 with TransformerLens `from_pretrained_no_processing`. The cached
training and validation splits exclude BOS and padding rows. Run the SAE in
FP32 with autocast and TF32 disabled. [Gemma model revision and hook](../befond/data/gemma_spec.py)

## Load a fit

The release is a Hugging Face **dataset**. All four widths have seeds 0–4.
This example loads width 131,072, seed 0. The release index identifies each
export, its SHA-256 digest and the SHA-256 of its source checkpoint.

```python
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

release = "principled-adaptation-lab/befond-checkpoints"
revision = "9270f51172030d031e644109d0d55445f3de76ef"
width, seed = 131072, 0

def download(path):
    return hf_hub_download(release, path, repo_type="dataset", revision=revision)

fits = json.loads(Path(download("final-safetensors.json")).read_text())["models"]
fit = next(f for f in fits if (f["width"], f["seed"]) == (width, seed))
prefix = fit["prefix"]
weights_path = download(fit["path"])
with open(weights_path, "rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == fit["export_sha256"]
weights = load_file(weights_path)
recipe = json.loads(Path(download(f"{prefix}/config.json")).read_text())

def zca_array(key):
    path = download(f"{prefix}/normalization/{key}.npy")
    return torch.from_numpy(np.load(path, allow_pickle=False)).float()

mean, W, U = (zca_array(key) for key in ("mean", "whitener", "dewhitener"))
```

The weights use BeFOND's native parameter names. `decoder` is the whitened
dictionary $\Phi$ of shape `[2304, K]`. Each **column** is one feature.
`prior_logits` has shape `[K]`. `log_variance` is already the log **variance**.
The effective evaluation settings below apply to all five seeds at each width.

| Width $K$ | `bias` | `log_variance` | $\beta$ | Step $h$ | Prior retention $\rho$ |
| --- | --- | --- | ---: | ---: | ---: |
| 16,384 / 65,536 / 131,072 | `[2304]` | `[2304]` | 1 | 1.5 | 0.999 |
| 524,288 | absent (use zero) | `[1]` | 1.5 | $\infty$ | 1 |

All use **10 plain ETD1 outer steps**, one inner update per step and logit prior
mixing. Read `evaluation.steps`, `evaluation.t_inner`, `evaluation.inference_h`,
`evaluation.inference_prior_retention` and `train.kl_beta` (default 1).
The 512K recipe stores infinity as the JSON string `"inf"`.

## Encode and decode

The released ZCA transform applies to new text for the same model and hook.
Fit fresh ZCA statistics when training a new dictionary. The public normalizer
accepts batches of raw training activations.
[Whitening implementation](../befond/data/normalization.py) · [Gemma normalization command](../experiments/gemma/README.md)

The following CPU FP32 reference runs with the tensors loaded above. For a GPU
port, move all tensors to the same device, disable TF32 for matmul and cuDNN,
and cache the Gram diagonal and raw decoder once per fit. A dense Gram matrix
would require $K^2$ entries. Batch large inputs by token (the evaluator uses
256 rows per batch).

```python
phi = weights["decoder"].T.contiguous().T  # each feature contiguous, shape [D, K]
u0 = weights["prior_logits"]
b = weights.get("bias", torch.zeros_like(mean))
precision = torch.exp(-weights["log_variance"])
beta = recipe["train"].get("kl_beta", 1.0)
h = float(recipe["evaluation"]["inference_h"])
rho = recipe["evaluation"]["inference_prior_retention"]
gain = 1 / beta if math.isinf(h) else -math.expm1(-beta * h) / beta

def backproject(y):
    if precision.numel() == 1:
        return (y @ phi) * precision
    return (y * precision) @ phi

squares = phi.T.square()
if precision.numel() == 1:
    g = precision * squares.sum(dim=1)
else:
    g = F.conv2d(precision.reshape(1, -1, 1, 1), squares[:, :, None, None]).flatten()
del squares

W_dec = (U.T @ phi).T                       # SAE Lens shape [K, D]
norms = W_dec.norm(dim=1)
W_dec.div_(norms[:, None])
b_dec = b @ U + mean

@torch.no_grad()
def encode(raw):
    x = (raw.reshape(-1, mean.numel()).float() - mean) @ W
    drive = backproject(x - b)
    u = u0.expand(len(x), -1)
    for _ in range(10):
        ref = u if rho == 1 else rho * u + (1 - rho) * u0
        p, q = torch.exp(-F.softplus(-u)), torch.exp(-F.softplus(u))
        direction = drive - backproject(p @ phi.T) - beta * (u - ref)
        u = u + gain * (direction - 0.5 * g * (q - p))
    p = torch.exp(-F.softplus(-u))
    return (p * (p > 0.5) * norms).reshape(*raw.shape[:-1], u0.numel())

def decode(codes):
    return codes @ W_dec + b_dec
```

Set SAE Lens activation normalization to `"none"` and implement the forward
pass as `decode(encode(raw))`. The encoder whitens the input, and its sparse
readout keeps each selected probability multiplied by the raw atom norm. The
decoder returns `b_dec` for an all-zero code. At 512K this equals the training mean.
[Inference update](../befond/inference.py) · [Reference model](../befond/model.py)

The SAE Lens loader needs the SafeTensors file, the run's `config.json` and
the three ZCA arrays above. Store fixed tensors as module buffers so they
follow device moves. Allow gradients through `decode(codes)` for feature
interventions. At 512K each full FP32 dictionary occupies 4.5 GiB. A port can
build the raw decoder and its norms in feature blocks to limit temporary memory.

## Check the port against the original weights

Fetch the same fit from the original archive for an independent reference.

```bash
python -m experiments.gemma.archive fetch --width 131072 --seed 0 \
  --revision a4e553b471d6a5c5afc11e62ad520ba3b3eff885 --output reference-128k-s0
```

With the BeFOND Gemma extra installed, compare both SAEs on the same FP32
device and the same batch of raw hook activations. In this example, `raw` is
a few saved token rows and `encode` and `decode` are the functions under test.

```python
from befond.checkpoints import from_pretrained
from befond.data.normalization import ActivationNormalizer
from befond.evaluation.adapter import BeFONDAdapter
from experiments.gemma.evaluate import configure_inference

model = from_pretrained("reference-128k-s0")
configure_inference(model, recipe["evaluation"])
normalizer = ActivationNormalizer.from_artifact("whiten", model.normalization_path)
reference = BeFONDAdapter(model, normalizer, steps=10, beta=beta)
actual, expected = encode(raw), reference.encode(raw)
assert torch.equal(actual != 0, expected != 0)
torch.testing.assert_close(actual, expected)
torch.testing.assert_close(decode(actual), reference.decode(expected))
```

Repeat on a 512K fit to exercise shared variance, zero bias and the infinite-step
gain. Include a sequence-shaped input and check zero-code decoding. If support
differs, compare the final logits before the strict threshold at 0.5 probability.
[Gemma evaluator](../experiments/gemma/evaluate.py) · [Reference encoder and decoder](../befond/evaluation/adapter.py)

We checked the encoder and decoder above on seed 0 at all four widths using
held-out Gemma activation rows. Feature support, code magnitudes and raw
reconstructions matched the original checkpoint adapter exactly on CPU in FP32.
