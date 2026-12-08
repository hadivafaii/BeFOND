"""Fit a count-latent FOND model to Pythia layer-six MLP activations."""

import argparse
from collections import deque
import json
import math
from pathlib import Path

import numpy as np
import torch

from befond.horizon import horizon_probabilities
from befond.schedules import LRSchedule
from experiments.counts.learning import fit_prior_, train_ngd
from experiments.counts.model import CountModel, CountPosterior
from .data import ActivationBatches, PythiaActivationSource
from .provenance import validate_manifest_fields, sha256_file
from .spec import (
    CONTEXT_LENGTH,
    DATASET_REVISION,
    DATASET_SHARD,
    DATASET_URL,
    DEFAULT_TOKEN_DATA_PATH,
    INPUT_DIM,
    NUM_LATENTS,
)


@torch.no_grad()
def prior_target(model, x, beta, h, maximum=1000, window_size=10):
    history = deque(maxlen=window_size)
    passing, u = 0, None
    for depth in range(1, maximum + 1):
        q, ref = model.frame(x, u, beta=beta, h=h)
        u = q.u
        if depth > window_size:
            movement = q.kl(ref).flatten(1).sum(1).mean().item()
            history.append(movement)
            if len(history) == window_size:
                passing = passing + 1 if np.mean(history) <= 0.01 else 0
                if passing == 3:
                    break
    if len(history) != window_size or not np.isfinite(history).all():
        return None
    if max(history[-1], np.mean(history)) / q.mean.shape[1] >= 0.1:
        return None
    return q.mean.mean(0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(DEFAULT_TOKEN_DATA_PATH))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--latents", type=int, default=NUM_LATENTS)
    parser.add_argument("--ceiling", type=int, default=3)
    parser.add_argument("--buffer-contexts", type=int, default=64)
    parser.add_argument("--batch", type=int, default=5000)
    parser.add_argument("--updates", type=int, default=12000)
    parser.add_argument("--prior-every", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--h", type=float, default=math.inf)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if min(args.batch, args.updates, args.latents, args.prior_every) < 1:
        parser.error("batch, updates, latents and prior-every must be positive")
    manifest = json.loads(args.data.with_name(args.data.name + ".manifest.json").read_text())
    validate_manifest_fields(
        manifest,
        {
            "source": DATASET_URL,
            "source_repository_revision": DATASET_REVISION,
            "source_shard": DATASET_SHARD,
            "context_length": CONTEXT_LENGTH,
            "size_bytes": args.data.stat().st_size,
            "sha256": sha256_file(args.data),
        },
        "training tokens",
    )
    if 2 * CONTEXT_LENGTH * manifest["max_examples"] != manifest["size_bytes"]:
        parser.error("training manifest context count differs from token file length")
    if manifest.get("start_example", 0) != 0:
        parser.error("training requires a prefix starting at context zero")
    source = PythiaActivationSource(
        path=args.data, device=args.device, max_examples=manifest["max_examples"]
    )
    stream = ActivationBatches(source, args.buffer_contexts)
    torch.manual_seed(args.seed)
    architecture = dict(
        channels=INPUT_DIM, latents=args.latents, kernel_size=1, ceiling=args.ceiling
    )
    model = CountModel(**architecture).to(args.device)
    with torch.no_grad():
        initial = np.random.default_rng(args.seed).uniform(-4, -3, size=args.latents)
        model.prior.copy_(torch.as_tensor(initial).reshape_as(model.prior))
        fit_prior_(model, CountPosterior(model.prior, model.ceiling).mean, 0, budget=0.04)
    args.output.mkdir(exist_ok=True, parents=True)
    checkpoint = args.output / "checkpoint.pt"
    recipe = {
        k: v for k, v in vars(args).items() if k not in ("data", "output", "resume", "device")
    }
    recipe["token_sha256"] = manifest["sha256"]
    start = 0
    if args.resume:
        saved = torch.load(checkpoint, weights_only=True, map_location=args.device)
        if saved["recipe"] != recipe:
            raise ValueError("checkpoint recipe differs from the requested training run")
        start = saved["step"]
        model.load_state_dict(saved["state"])
    elif checkpoint.exists():
        raise FileExistsError(f"{checkpoint} exists; use --resume or a new output")
    schedule = LRSchedule("cos", args.lr, min(args.lr, 1e-5), args.updates)
    probabilities = horizon_probabilities(100, "exp-10")
    for step in range(start, args.updates):
        depth = np.random.default_rng([args.seed, step]).choice(100, p=probabilities) + 1
        batch = stream.sample(args.batch, step)[:, :, None, None]
        loss = train_ngd(
            model,
            batch,
            steps=depth,
            h=args.h,
            beta=args.beta,
            learning_rate=schedule(step),
            solver="matrix_free_phi1_auto",
        )
        if (step + 1) % args.prior_every == 0:
            prior_batch = stream.sample(args.batch, (step + 1) // args.prior_every - 1)[
                :, :, None, None
            ]
            target = prior_target(model, prior_batch, args.beta, args.h)
            if target is not None:
                fit_prior_(model, target, schedule(step), beta=args.beta, budget=0.04)
        if (step + 1) % 1000 == 0 or step + 1 == args.updates:
            with torch.no_grad():
                validation = source.read(stream.count, min(8, source.context_length))[
                    :, :, None, None
                ]
                q = model(validation, steps=100, h=args.h, beta=args.beta)
                mse = (validation - model.decoder(q.mean)).square().mean().item()
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(
                dict(
                    model=architecture,
                    recipe=recipe,
                    state=model.state_dict(),
                    step=step + 1,
                    training_free_energy=loss,
                    validation_mse=mse,
                ),
                tmp,
            )
            tmp.replace(checkpoint)
            print(json.dumps(dict(step=step + 1, training_free_energy=loss, validation_mse=mse)))


if __name__ == "__main__":
    main()
