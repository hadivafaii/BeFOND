# Experiments

This package contains benchmark recipes, research models and tools for comparing fits. The Bernoulli model and its training loop live in [befond](../befond/README.md).

With the base package installed, run **from the repository root**:

```bash
python -m experiments.synthetic.train --show-config
python -m experiments.gemma.train --show-config
python -m experiments.superposition.train --show-config
```

These commands print resolved settings without downloading data or running training. Add `--help` to an entrypoint to inspect its options.

| Directory | What it contains |
| --- | --- |
| [synthetic](synthetic/README.md) | Dictionary and feature recovery on the public SynthSAEBench generator. |
| [superposition](superposition/README.md) | Dimension-specific generators and a grid comparing inference horizons as feature overlap changes. |
| [gemma](gemma/README.md) | Gemma activation preparation, reference training, full SAEBench evaluation and checkpoint consistency. |
| [pythia](pythia/README.md) | Pythia-160M activation preparation, SAE training and feature-overlap analysis. |
| [counts](counts/README.md) | Poisson and truncated-Poisson inference, sampled inference and TBPTT. |
| [vision](vision/README.md) | Natural images, synthetic image generators, and visual-response analyses. |
| [sweep](../docs/experiments.md) and [explorer](explorer/README.md) | GPU-aware trial scheduling, recovery, and interactive W&B comparisons. |

Start with the JSON files in [`configs/`](../configs/README.md), then read the experiment's `train.py`, `prepare.py`, and `evaluate.py`. The synthetic, superposition and Gemma training entrypoints delegate to [`befond/training.py`](../befond/training.py); data sources and metrics live in [`befond/data`](../befond/data/README.md) and [`befond/evaluation`](../befond/evaluation/README.md).

Full synthetic/superposition runs need the optional `synthetic` environment. Gemma uses the separate optional `gemma` environment and Hugging Face model access. Follow each experiment's README before launching its preparation or training recipe; the default budgets are substantial. For a small training example without downloaded data, use [`examples/`](../examples/README.md).
