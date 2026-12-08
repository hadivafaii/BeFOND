# Poisson and spatial iP-VAE experiments

`CountModel` accepts image tensors of shape `[batch, channels, height, width]`. A kernel covering the whole observation gives a dense dictionary. Smaller transposed-convolution kernels share atoms across locations. A stride must tile the observation exactly.

`ceiling=None` selects full Poisson. An integer N conditions the Poisson on counts from zero through N, with N=1 recovering Bernoulli. Exact inference uses the posterior means and the ratio of the third cumulant to the variance. The frame reference interpolates the incoming and baseline natural parameters. Euler and ETD1 are available. For full Poisson, sampled Euler inference draws a count for the recurrent drive. A positive temperature smooths the arrival-time indicator for differentiable samples.

Train on any numeric NumPy array of vectors or images. The following uses generated shapes from the [vision experiments](../vision/README.md).

```bash
python -m experiments.counts.train data/vision/shapes/raw/x_trn.npy \
    --ceiling 3 --kernel 5 --latents 4 --steps 8 --truncation 4 \
    --output outputs/counts/shapes.pt
```

The default trainer averages exact free energy over the inference trajectory and updates Adamax once per minibatch using a cosine learning-rate schedule. Setting a shorter truncation window updates Adamax and detaches the recurrent state at each window boundary. For full-Poisson sampled inference, omit `--ceiling` and pass `--sampled`. For dense count NGD, omit `--kernel` and select `--learning ngd`. Dense NGD reuses BeFOND's decoder solver with count-family moments, fits the Gaussian variance and bias, and fits the prior on a separate minibatch. The vector representation is `[B,D,1,1]`. The optimized Bernoulli trainer and the research count trainer have separate checkpoint formats.

```python
from experiments.counts.train import load_model
model = load_model("outputs/counts/shapes.pt")
posterior = model(images, steps=8)
reconstruction = model.decoder(posterior.mean)
```
