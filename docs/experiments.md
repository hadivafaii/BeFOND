# Experiment tools

## Schedule a grid of fits

From the repository root, inspect the toy grid, then run it on CPU:

```bash
python -m experiments.sweep examples/sweep.json --list
python -m experiments.sweep examples/sweep.json --output outputs/toy-grid
```

A grid points to a training JSON relative to the grid file and lists values for each `section.key`. The scheduler assigns one fit per specified device. For example, `--devices cuda:0 cuda:1 --min-free-gib 16` waits for 16 GiB of free memory before starting another fit. The launcher uses POSIX locks and treats CUDA indices as relative to the visible devices.

Rerun the same command to recover. Each resolved recipe has its own directory, training log and checkpoint. The scheduler skips verified completed exports, resumes an interrupted trial from its last checkpoint, and reruns a trial from the start if it never checkpointed. With W&B logging enabled each trial retains its run ID. Use the [Explorer](../experiments/explorer/README.md) to compare the results.

## Calibrate an existing SAE

Supply decoder atoms as rows in `dictionary.npy`, and a training matrix in the same coordinates. The joint natural-gradient update fits positive atom lengths, decoder bias and diagonal noise. Separate prior rollouts fit initial feature probabilities. The required prior budget caps the mean of those probabilities.

```bash
python -m befond.calibration dictionary.npy train.npy --prior-budget 0.01 --output outputs/calibrated
```

The command also accepts a Gemma Scope `params.npz` with `w_dec` and optional `b_dec`. Load the result with `befond.checkpoints.from_pretrained("outputs/calibrated")` and evaluate on held-out activations using the same preprocessing.

## Select a decoder norm

Estimate a common atom length from centered training variance and an activity budget, or score matched frozen pilots using observations alone:

```bash
python -m befond.norm_selection bounds train.npy --target-l0 40
python -m befond.norm_selection pilots --pilot 2 outputs/norm2/pretrained \
  --pilot 3 outputs/norm3/pretrained --pilot 4 outputs/norm4/pretrained \
  --calibration calibration.npy --amplitude-fit fit.npy --validation validation.npy --target-l0 40
```

The first command uses the rare-independent-feature approximation by default. The second calibrates a support threshold, fits one amplitude and scores reconstruction on three separate observation splits. All inputs must be in the model's training coordinates. Three equally spaced pilot norms allow interpolation around a validation-error minimum.
