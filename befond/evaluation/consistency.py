"""Final dictionary consistency in raw and whitened coordinates.

At 16K compute exact absolute-cosine one-to-one matching. At every width also
sample query atoms and search the full eligible target dictionary, in both
directions. The latter is nearest-neighbor consistency, not PW-MCC.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from befond.checkpoints import load_checkpoint
from befond.config import load_config
from .adapter import checkpoint_normalizer
from befond.data.files import sha256_file
from .protocol import _save_json, identity


def unit_rows(matrix):
    matrix = matrix.float()
    norm = matrix.norm(dim=1, keepdim=True)
    if not torch.isfinite(matrix).all() or (norm == 0).any():
        raise ValueError('Dictionary contains a nonfinite or zero direction.')
    return matrix / norm


@torch.no_grad()
def nearest_direction(source, target, queries, *, device='cpu', block=2048):
    """Search every target atom with bounded query/target score blocks."""
    if not len(queries) or not len(target):
        return dict(query_count=len(queries), target_count=len(target), mean_absolute_cosine=None)
    values, indices = [], []
    target = unit_rows(target).to(device)
    for start in range(0, len(queries), 256):
        q = unit_rows(source[queries[start:start + 256]]).to(device)
        best = torch.full((len(q),), -1.0, device=device)
        best_index = torch.zeros(len(q), device=device, dtype=torch.long)
        for offset in range(0, len(target), block):
            v, i = (q @ target[offset:offset + block].T).abs().max(1)
            changed = v > best
            best_index = torch.where(changed, i + offset, best_index)
            best = torch.maximum(best, v)
        values.append(best.clamp(0, 1).cpu())
        indices.append(best_index.cpu())
    v = torch.cat(values)
    return dict(query_count=len(queries), target_count=len(target), mean_absolute_cosine=v.mean().item(),
        query_indices=queries.tolist(), target_indices=torch.cat(indices).tolist(),
        absolute_cosines=v.tolist(),
        **{f'fraction_ge_{threshold:g}': (v >= threshold).float().mean().item() for threshold in (.7, .9, .95, .99)})


@torch.no_grad()
def exact_matching(source, target, *, device='cpu', max_width=16384):
    if max(len(source), len(target)) > max_width:
        raise ValueError('Exact matching is restricted to at most 16K atoms.')
    if min(len(source), len(target)) == 0:
        return dict(matched_pairs=0, mean_matched_absolute_cosine=None, zero_padded_score=None)
    left, right = unit_rows(source).to(device), unit_rows(target).to(device)
    scores = np.empty((len(left), len(right)), dtype=np.float32)
    for start in range(0, len(left), 256):
        scores[start:start + 256] = (left[start:start + 256] @ right.T).abs().clamp(0, 1).cpu().numpy()
    rows, cols = linear_sum_assignment(scores, maximize=True)
    matched = scores[rows, cols]
    return dict(matched_pairs=len(rows), source_count=len(source), target_count=len(target),
        mean_matched_absolute_cosine=float(matched.mean()),
        zero_padded_score=float(matched.sum(dtype=np.float64) / max(len(source), len(target))),
        source_coverage=len(rows) / len(source), target_coverage=len(cols) / len(target))


def compare(left, right, *, device='cpu', query_atoms=8192, sampling_seeds=(0, 1, 2, 3, 4)):
    """Bundles contain raw/whitened decoder rows and fixed-sample activity counts."""
    if left['activity_protocol'] != right['activity_protocol']:
        raise ValueError('Observed-active comparisons require identical diagnostic inputs, T and readout.')
    if left['whitening_identity'] != right['whitening_identity']:
        raise ValueError('Whitened comparisons require the same coordinate transform.')
    output = dict(definition='Absolute cosine; sampled queries search the full eligible target dictionary.',
        left=left['identity'], right=right['identity'], activity_protocol=left['activity_protocol'], results={})
    for population in ('all', 'observed_active'):
        masks = [torch.arange(len(b['raw'])) if population == 'all' else torch.where(b['counts'] > 0)[0]
            for b in (left, right)]
        # Fixed global identities shared by raw/whitened comparisons.
        queries = {seed: [torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))[:query_atoms]
            for ids in masks] for seed in sampling_seeds}
        for coordinate in ('raw', 'whitened'):
            a, b = left[coordinate][masks[0]], right[coordinate][masks[1]]
            result = dict(source_atoms=len(a), target_atoms=len(b), sampled_nearest_neighbor=[])
            for seed in sampling_seeds:
                forward = nearest_direction(a, b, queries[seed][0], device=device)
                reverse = nearest_direction(b, a, queries[seed][1], device=device)
                for data, source_ids, target_ids in ((forward, masks[0], masks[1]), (reverse, masks[1], masks[0])):
                    if 'query_indices' in data:
                        data['query_indices'] = source_ids[data['query_indices']].tolist()
                        data['target_indices'] = target_ids[data['target_indices']].tolist()
                result['sampled_nearest_neighbor'].append(dict(sampling_seed=seed, forward=forward, reverse=reverse))
            if max(len(left['raw']), len(right['raw'])) <= 16384:
                result['exact_one_to_one'] = exact_matching(a, b, device=device)
            output['results'][f'{coordinate}/{population}'] = result
    return output


def load_bundle(checkpoint, activity_file, config_path=None):
    """Load and verify the exact checkpoint and fixed diagnostic sample."""
    checkpoint = Path(checkpoint)
    model, state = load_checkpoint(checkpoint)
    config = load_config(config_path) if config_path else state.get('config')
    if config is None:
        raise ValueError("Provide the matching --config for a converted bundle.")
    weight_path = checkpoint / 'model.pt' if checkpoint.is_dir() else checkpoint
    checkpoint_hash = sha256_file(weight_path)
    activity = torch.load(activity_file, weights_only=True, map_location='cpu')
    if activity['checkpoint_sha256'] != checkpoint_hash:
        raise ValueError("Activity was measured on a different checkpoint.")
    normalization = checkpoint_normalizer(checkpoint, model, config["data"])
    white = model.decoder.detach()
    counts = activity['counts']
    if counts.shape != (white.shape[1],) or torch.any(counts < 0):
        raise ValueError("Invalid activity counts for this dictionary.")
    return dict(raw=normalization.decoder_to_raw(white).T, whitened=white.T,
                counts=counts, whitening_identity=identity(normalization.manifest),
                activity_protocol={key: activity.get(key) for key in
                    ('tokens', 'input_manifest_sha256', 'readout', 'T', 'threshold')},
                identity=dict(checkpoint_sha256=checkpoint_hash, seed=model.config.seed,
                              width=white.shape[1], activity_sha256=sha256_file(activity_file)))


def compare_cohort(runs, output, device):
    """Compare every same-width seed pair and same-seed width pair once."""
    cohort = {}
    for root in runs:
        config = load_config(root / "config.json")
        settings = config["model"]
        key = settings["num_latents"], settings["seed"]
        if key in cohort:
            raise ValueError(f"Multiple runs for width and seed {key}")
        step = config["train"]["train_steps"]
        checkpoint = root / "checkpoints" / f"checkpoint-{step:08d}.pt"
        activity = root / "evaluations" / f"step-{step:08d}" / "trajectory" / "diagnostics" / "activity.pt"
        cohort[key] = checkpoint, activity, root / "config.json"
    for (a, left), (b, right) in combinations(sorted(cohort.items()), 2):
        if a[0] == b[0] or a[1] == b[1]:
            path = output / f"w{a[0]}-s{a[1]}_w{b[0]}-s{b[1]}.json"
            _save_json(path, compare(load_bundle(*left), load_bundle(*right), device=device))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path, nargs='?')
    parser.add_argument('right', type=Path, nargs='?')
    parser.add_argument('--runs', nargs='+', type=Path, help='Run directories for an entire cohort')
    parser.add_argument('--left-activity', type=Path)
    parser.add_argument('--right-activity', type=Path)
    parser.add_argument('--left-config', type=Path)
    parser.add_argument('--right-config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args(argv)
    if args.runs:
        if args.left or args.right or len(args.runs) < 2:
            parser.error("Provide at least two --runs, or a single pair of checkpoints.")
        compare_cohort(args.runs, args.output, args.device)
        return
    if not all((args.left, args.right, args.left_activity, args.right_activity)):
        parser.error("Pair mode requires two checkpoints and their diagnostic activity files.")
    left = load_bundle(args.left, args.left_activity, args.left_config)
    right = load_bundle(args.right, args.right_activity, args.right_config)
    _save_json(args.output, compare(left, right, device=args.device))


if __name__ == '__main__':
    main()
