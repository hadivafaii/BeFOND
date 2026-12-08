"""Measure orientation tuning and contrast-dependent phase lag with drifting gratings."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from experiments.counts.train import load_model
from .contrast import summarize_contrast_latency
from .param_grid import ParamGrid


@torch.no_grad()
def evaluate_gratings(
    model,
    shape,
    contrasts=(0.25, 0.5, 1),
    frequencies=(1, 2, 4),
    angles=(0, 45, 90, 135),
    frames_per_cycle=12,
    cycles=4,
    burn_in=1,
    chunk=16,
    **inference,
):
    if frames_per_cycle < 2 or not 0 <= burn_in < cycles or chunk < 1:
        raise ValueError("need at least one complete response cycle and a positive chunk size")
    height, width = shape
    grid = ParamGrid(dict(contrast=contrasts, s_freq=frequencies, theta=angles))
    w = model.decoder.weight
    ys = (torch.arange(height, device=w.device, dtype=w.dtype) - (height - 1) / 2) / height
    xs = (torch.arange(width, device=w.device, dtype=w.dtype) - (width - 1) / 2) / width
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    parameters = grid.get_param_vectors()
    all_mean, all_f1 = [], []
    for offset in range(0, len(grid), chunk):
        contrast, freq, theta = [
            torch.as_tensor(
                parameters[key][offset : offset + chunk], device=w.device, dtype=w.dtype
            )[:, None, None]
            for key in ("contrast", "s_freq", "theta")
        ]
        theta = torch.deg2rad(theta)
        spatial = freq * (xx * theta.cos() + yy * theta.sin())
        state, mean, real, imag = None, 0.0, 0.0, 0.0
        for t in range(cycles * frames_per_cycle):
            phase = 2 * math.pi * t / frames_per_cycle
            frame = (contrast * (2 * math.pi * spatial - phase).sin())[:, None]
            frame = frame.expand(-1, model.decoder.out_channels, -1, -1)
            q, _ = model.frame(frame, state, **inference)
            state = q.u
            if t >= burn_in * frames_per_cycle:
                mean = mean + q.mean
                real = real + math.cos(phase) * q.mean
                imag = imag - math.sin(phase) * q.mean
        count = (cycles - burn_in) * frames_per_cycle
        all_mean.append((mean / count).cpu().numpy())
        all_f1.append(torch.complex(real / count, imag / count).cpu().numpy())
    f1, mean = np.concatenate(all_f1), np.concatenate(all_mean)
    return dict(
        **parameters,
        mean_response=mean,
        f1_coefficient=f1,
        **summarize_contrast_latency(f1, mean, grid, frames_per_cycle),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--shape", type=int, nargs=2, required=True, metavar=("H", "W"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_gratings(load_model(args.model, args.device), args.shape)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **result)


if __name__ == "__main__":
    main()
