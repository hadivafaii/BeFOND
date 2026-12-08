"""Estimate decoder norms from observations, or compare frozen BeFOND pilots."""

import argparse
import json

import numpy as np
import torch

from befond.checkpoints import load_checkpoint
from .bounds import ACTIVITY_ASSUMPTIONS, collect_statistics, suggest_norms
from .scoring import score_pilot, unit_directions
from .selection import select_norm


def batches(path, size, device):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    for start in range(0, len(data), size):
        yield torch.tensor(data[start:start + size], dtype=torch.float32, device=device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bounds = commands.add_parser("bounds", help="Use total centered observation variance")
    bounds.add_argument("observations", help="Training-coordinate .npy array")
    bounds.add_argument("--assumption", choices=ACTIVITY_ASSUMPTIONS, default="rare_independent")
    bounds.add_argument("--num-latents", type=int)
    bounds.add_argument("--max-activation-probability", type=float)
    pilots = commands.add_parser("pilots", help="Compare matched frozen checkpoints")
    pilots.add_argument("--pilot", action="append", nargs=2, required=True, metavar=("NORM", "CHECKPOINT"))
    for name in ("calibration", "amplitude-fit", "validation"):
        pilots.add_argument("--" + name, required=True, help="Independent .npy split in training coordinates")
    pilots.add_argument("--steps", type=int, default=10)
    pilots.add_argument("--beta", type=float, default=1.)
    for cmd in (bounds, pilots):
        cmd.add_argument("--target-l0", type=float, required=True)
        cmd.add_argument("--batch-size", type=int, default=256)
        cmd.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if args.command == "bounds":
        stats = collect_statistics(batches(args.observations, args.batch_size, args.device))
        result = suggest_norms(stats, args.target_l0, args.assumption, num_latents=args.num_latents,
                               max_activation_probability=args.max_activation_probability)
    else:
        scores = []
        for norm, checkpoint in args.pilot:
            model, _ = load_checkpoint(checkpoint, device=args.device)
            directions = unit_directions(model.decoder.T)
            splits = {s: batches(getattr(args, s), args.batch_size, args.device)
                      for s in ("calibration", "amplitude_fit", "validation")}
            scores.append(score_pilot(norm=float(norm), infer=lambda x: model.infer(
                x, steps=args.steps, beta=args.beta).logits, decode_support=lambda mask: mask @ directions,
                target_mean_l0=args.target_l0, bias=0. if model.bias is None else model.bias, **splits))
        selected = select_norm([s.norm for s in scores], [s.validation_mse for s in scores])
        result = {"selection": selected.to_dict(), "pilots": [s.to_dict() for s in scores]}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
