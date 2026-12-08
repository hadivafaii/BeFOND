"""Measure reconstruction, activity and free energy by inference depth on held-out images."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from experiments.counts.train import load_model


@torch.no_grad()
def score(model, images, *, steps=20, batch_size=32, beta=1.0, h=0.1):
    if min(len(images), steps, batch_size) <= 0:
        raise ValueError("images, steps and batch size must be nonempty or positive")
    totals = torch.zeros((steps, 4), dtype=torch.float64)
    for start in range(0, len(images), batch_size):
        x = torch.as_tensor(np.array(images[start : start + batch_size], copy=True)).to(model.prior)
        u = None
        for depth in range(steps):
            q, reference = model.frame(x, u, beta=beta, h=h)
            reconstruction = model.decoder(q.mean)
            metrics = (
                (x - reconstruction).square().flatten(1).mean(1),
                q.mean.flatten(1).mean(1),
                q.kl(reference).flatten(1).sum(1),
                model.free_energy(x, q, reference, beta),
            )
            totals[depth] += torch.stack([m.sum() for m in metrics]).double().cpu()
            u = q.u
    fields = ("mse_per_pixel", "mean_count", "kl", "free_energy")
    return [
        dict(depth=i + 1, **dict(zip(fields, values.tolist())))
        for i, values in enumerate(totals / len(images))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("images", help="held-out [N,C,H,W] .npy image file")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = score(
        load_model(args.model, args.device),
        np.load(args.images, mmap_mode="r"),
        steps=args.steps,
        batch_size=args.batch,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
