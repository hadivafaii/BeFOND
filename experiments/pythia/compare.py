"""Compare fitted FOND dictionaries and released TopK SAEs on the same activations."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from experiments.counts.train import load_model
from .adapters import FeatureRun, FeatureInference, feature_run_from_sae
from .functional import (
    analyze_functional_runs,
    analyze_matched_codes,
    mutual_matches,
    load_heldout_activations,
)
from .geometry import analyze_feature_pair
from .released_saes import DEFAULT_ARTIFACT_DIR, load_released_sae
from .spec import DEFAULT_HELDOUT_TOKEN_DATA_PATH


def feature_run_from_count(model, name, *, h, beta):
    if model.decoder.kernel_size != (1, 1):
        raise ValueError("Pythia comparison expects a vector-input model")
    decoder = model.decoder.weight.flatten(1)
    precision = (-model.log_variance).exp().flatten()

    @torch.no_grad()
    def infer(batch, steps):
        depths = sorted(set(steps))
        if not depths or depths[0] < 1:
            raise ValueError("inference depths must be positive")
        x = batch.to(decoder)[:, :, None, None]
        state, result = None, {}
        for step in range(1, depths[-1] + 1):
            q, _ = model.frame(x, state, beta=beta, h=h)
            state = q.u
            if step in depths:
                result[step] = FeatureInference(
                    q.mean.flatten(1), model.decoder(q.mean).flatten(1), q.variance.flatten(1)
                )
        return result

    return FeatureRun(
        name=name,
        family="FOND",
        decoder=decoder,
        encoder=decoder * precision,
        encoder_kind="precision-weighted input drive",
        infer=infer,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fond", nargs="+", type=Path, default=[])
    parser.add_argument("--sae-seeds", nargs="+", type=int, default=[])
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--heldout", default=DEFAULT_HELDOUT_TOKEN_DATA_PATH)
    parser.add_argument(
        "--activations", type=Path, help="existing raw held-out [N,D] .npy activations"
    )
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 10, 100])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if len({path.resolve() for path in args.fond}) != len(args.fond):
        parser.error("each FOND checkpoint must appear only once")
    if len(args.fond) + len(args.sae_seeds) < 2:
        parser.error("select at least two runs")
    runs = []
    for index, ckpt in enumerate(args.fond):
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        recipe = saved["recipe"]
        model = load_model(ckpt, args.device)
        name = f"FOND-{index}-seed{recipe['seed']}"
        runs.append(feature_run_from_count(model, name, h=recipe["h"], beta=recipe["beta"]))
    for seed in args.sae_seeds:
        sae = load_released_sae(seed, artifact_dir=args.artifacts, device=args.device)
        runs.append(feature_run_from_sae(sae))
    if len({run.name for run in runs}) != len(runs):
        parser.error("select distinct runs")
    if args.activations:
        activations = torch.from_numpy(
            np.load(args.activations, allow_pickle=False)[: args.samples]
        )
    else:
        activations = load_heldout_activations(
            args.heldout, n_samples=args.samples, device=args.device
        )
    report = analyze_functional_runs(
        runs, activations, fond_steps=args.steps, topk=min(32, *(r.n_features for r in runs))
    )
    args.output.mkdir(parents=True, exist_ok=False)
    report.summary.to_csv(args.output / "functional.csv", index=False)
    for i, (left, right) in enumerate(combinations(report.feature_runs(runs), 2)):
        pair = analyze_feature_pair(left, right, device=args.device)
        pair.summary.to_csv(args.output / f"pair-{i}-geometry.csv", index=False)
        matches = mutual_matches(pair)
        matches.to_csv(args.output / f"pair-{i}-matches.csv", index=False)
        if not matches.empty:
            matched = analyze_matched_codes(
                left, right, matches, activations, fond_steps=max(args.steps)
            )
            matched.summary.to_frame().T.to_csv(args.output / f"pair-{i}-codes.csv", index=False)


if __name__ == "__main__":
    main()
