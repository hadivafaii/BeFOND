"""Fit an image or dense count model to a prepared NumPy array."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .model import CountModel, train_tbptt
from .learning import fit_prior_, train_ngd


def load_model(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = CountModel(**saved["model"]).to(device)
    model.load_state_dict(saved["state"])
    return model.eval()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help=".npy with shape [N,D], [N,H,W], or [N,C,H,W]")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ceiling", type=int, help="finite support upper bound; omit for full Poisson"
    )
    parser.add_argument("--learning", choices=("tbptt", "ngd"), default="tbptt")
    parser.add_argument("--sampled", action="store_true", help="Poisson samples and Euler dynamics")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument(
        "--kernel", type=int, help="spatial kernel width (default covers full image)"
    )
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--latents", type=int, default=32)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument(
        "--truncation", type=int, help="TBPTT window (default: all inference steps)"
    )
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--h", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if min(args.updates, args.batch, args.steps) < 1:
        parser.error("updates, batch and steps must be positive")
    if args.sampled and (args.ceiling is not None or args.learning != "tbptt"):
        parser.error("sampled inference requires full Poisson TBPTT")
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(args.seed)
    x = np.load(Path(args.data), mmap_mode="r", allow_pickle=False)
    if x.ndim == 2:
        x = x[:, :, None, None]
    if x.ndim == 3:
        x = x[:, None]
    if x.ndim != 4 or len(x) == 0:
        parser.error("expected a nonempty array of vectors or images")
    config = dict(
        channels=x.shape[1],
        image_shape=list(x.shape[-2:]),
        latents=args.latents,
        ceiling=args.ceiling,
        stride=args.stride,
        kernel_size=args.kernel or list(x.shape[-2:]),
    )
    model = CountModel(**config).to(args.device)
    with torch.no_grad():
        initial = np.random.default_rng(args.seed).uniform(-4, -3, size=args.latents)
        model.prior.copy_(torch.as_tensor(initial).reshape_as(model.prior))
    optimizer = (
        torch.optim.Adamax(model.parameters(), lr=args.lr) if args.learning == "tbptt" else None
    )
    schedule = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.updates, eta_min=min(args.lr, 1e-5)
        )
        if optimizer is not None
        else None
    )
    rng = np.random.default_rng(args.seed)

    def batch():
        return torch.as_tensor(
            x[rng.integers(len(x), size=args.batch)], dtype=torch.float32, device=args.device
        )

    for _ in range(args.updates):
        if optimizer is not None:
            loss = train_tbptt(
                model,
                batch(),
                optimizer,
                steps=args.steps,
                truncation=args.steps if args.truncation is None else args.truncation,
                h=args.h,
                sampled=args.sampled,
                temperature=args.temperature,
                integrator="euler" if args.sampled else "etd1",
            )
            schedule.step()
        else:
            loss = train_ngd(model, batch(), learning_rate=args.lr, steps=args.steps, h=args.h)
            with torch.no_grad():
                posterior = model(batch(), steps=args.steps, h=args.h)
                fit_prior_(model, posterior.mean.mean(0), args.lr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=config, state=model.state_dict(), loss=loss), args.output)
    print(f"Final training free energy: {loss:.6g}")


if __name__ == "__main__":
    main()
