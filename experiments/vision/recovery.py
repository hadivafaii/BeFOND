import numpy as np
from scipy.optimize import linear_sum_assignment

import torch


def tonp(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def atom_recovery_hungarian(
    learned_atoms,
    true_atoms,
    learned_atom_axis: int = 0,
    true_atom_axis: int = 1,
    recall_threshold: float = 0.8,
):
    """
    Match learned ConvBoolean atoms to ground-truth atoms with Hungarian
    assignment, then score the matched pairs by cosine similarity.

    `features.npy` from the ConvBoolean generator has shape (C, K, H, W), so
    the default `true_atom_axis=1` treats its second axis as the atom axis.
    Learned decoder weights usually have shape (K, C, H, W).
    """
    learned_atoms = _as_atom_tensor(
        atoms=learned_atoms,
        atom_axis=learned_atom_axis,
        name="learned_atoms",
    )
    true_atoms = _as_atom_tensor(
        atoms=true_atoms,
        atom_axis=true_atom_axis,
        name="true_atoms",
    )
    if learned_atoms.shape[1:] == true_atoms.shape[1:]:
        cosine = atom_cosine_similarity(
            learned_atoms=learned_atoms,
            true_atoms=true_atoms,
        )
        spatial_offsets = np.zeros((*cosine.shape, 2), dtype=np.int64)
    elif learned_atoms.ndim == 4 and true_atoms.ndim == 4:
        cosine, spatial_offsets = spatial_atom_cosine_similarity(
            learned_atoms=learned_atoms,
            true_atoms=true_atoms,
        )
    else:
        raise ValueError(
            "learned and true atoms must have matching non-atom dimensions: "
            f"{learned_atoms.shape[1:]} != {true_atoms.shape[1:]}"
        )

    learned_indices, true_indices = linear_sum_assignment(-cosine)

    n_true = true_atoms.shape[0]
    matched_scores = np.zeros(n_true, dtype=np.float64)
    matched_learned_indices = np.full(n_true, -1, dtype=np.int64)
    matched_spatial_offsets = np.full((n_true, 2), -1, dtype=np.int64)
    for learned_idx, true_idx in zip(learned_indices, true_indices):
        matched_scores[true_idx] = cosine[learned_idx, true_idx]
        matched_learned_indices[true_idx] = learned_idx
        matched_spatial_offsets[true_idx] = spatial_offsets[learned_idx, true_idx]

    return {
        "cosine_similarity": cosine,
        "spatial_offsets": spatial_offsets,
        "learned_indices": learned_indices,
        "true_indices": true_indices,
        "matched_learned_indices": matched_learned_indices,
        "matched_spatial_offsets": matched_spatial_offsets,
        "matched_scores": matched_scores,
        "gt_discovery": float(matched_scores.mean()),
        "recall_threshold": float(recall_threshold),
        "recall": float(np.mean(matched_scores >= recall_threshold)),
    }


def atom_recovery_log_metrics(
    result: dict,
    prefix: str = "ground_truth",
):
    threshold = result["recall_threshold"]
    return {
        f"{prefix}/atom_mean_cosine": result["gt_discovery"],
        f"{prefix}/atom_recall@{threshold:g}": result["recall"],
    }


def latent_code_recovery(
    inferred_codes,
    true_codes,
    matched_learned_indices,
    matched_spatial_offsets=None,
):
    """
    Score whether final inferred rates activate the correct ground-truth atom
    at the correct spatial location, after atom-level Hungarian alignment.
    """
    inferred_codes = np.asarray(tonp(inferred_codes), dtype=np.float64)
    true_codes = np.asarray(tonp(true_codes), dtype=np.float64)
    matched_learned_indices = np.asarray(matched_learned_indices, dtype=np.int64)
    if inferred_codes.ndim != 4:
        raise ValueError("inferred_codes must have shape (N, K, H, W)")
    if true_codes.ndim != 4:
        raise ValueError("true_codes must have shape (N, K_true, H, W)")
    if inferred_codes.shape[0] != true_codes.shape[0]:
        raise ValueError(
            f"batch dimension mismatch: {inferred_codes.shape[0]} != {true_codes.shape[0]}"
        )
    if matched_learned_indices.shape[0] != true_codes.shape[1]:
        raise ValueError("matched_learned_indices must have one entry per true atom")
    if matched_spatial_offsets is None:
        if inferred_codes.shape[2:] != true_codes.shape[2:]:
            raise ValueError(
                f"spatial dimension mismatch: {inferred_codes.shape[2:]} != {true_codes.shape[2:]}"
            )
        matched_spatial_offsets = np.zeros((true_codes.shape[1], 2), dtype=np.int64)
    else:
        matched_spatial_offsets = np.asarray(matched_spatial_offsets, dtype=np.int64)
        if matched_spatial_offsets.shape != (true_codes.shape[1], 2):
            raise ValueError("matched_spatial_offsets must have shape (n_true_atoms, 2)")

    aligned = np.zeros_like(true_codes, dtype=np.float64)
    for true_idx, learned_idx in enumerate(matched_learned_indices):
        if 0 <= learned_idx < inferred_codes.shape[1]:
            row_offset, col_offset = matched_spatial_offsets[true_idx]
            if row_offset < 0 or col_offset < 0:
                raise ValueError("matched_spatial_offsets must be nonnegative for matched atoms")
            row_end = row_offset + inferred_codes.shape[2]
            col_end = col_offset + inferred_codes.shape[3]
            if row_end > true_codes.shape[2] or col_end > true_codes.shape[3]:
                raise ValueError("spatial offset places inferred_codes outside true_codes")
            aligned[
                :,
                true_idx,
                row_offset:row_end,
                col_offset:col_end,
            ] = inferred_codes[:, learned_idx]

    target = (true_codes > 0).reshape(-1)
    score = aligned.reshape(-1)
    return {
        "code_support_auprc": _average_precision(target, score),
        "code_topk_f1": _topk_f1(target, score),
    }


def latent_code_log_metrics(
    result: dict,
    prefix: str = "ground_truth",
):
    return {
        f"{prefix}/code_support_auprc": result["code_support_auprc"],
        f"{prefix}/code_topk_f1": result["code_topk_f1"],
    }


def atom_cosine_similarity(
    learned_atoms,
    true_atoms,
):
    learned_matrix = _flatten_atoms(learned_atoms, name="learned_atoms")
    true_matrix = _flatten_atoms(true_atoms, name="true_atoms")

    learned_norm = np.linalg.norm(learned_matrix, axis=1)
    true_norm = np.linalg.norm(true_matrix, axis=1)
    if np.any(learned_norm == 0):
        raise ValueError("learned_atoms contains a zero-norm atom")
    if np.any(true_norm == 0):
        raise ValueError("true_atoms contains a zero-norm atom")

    return learned_matrix @ true_matrix.T / np.outer(learned_norm, true_norm)


def spatial_atom_cosine_similarity(
    learned_atoms,
    true_atoms,
):
    """
    Compare larger learned convolutional atoms to smaller true atom patches.

    Returns the best cosine score over all valid true-sized spatial windows
    inside each learned atom, plus the winning (row, col) offset for every
    learned/true pair.
    """
    learned_atoms = np.asarray(tonp(learned_atoms), dtype=np.float64)
    true_atoms = np.asarray(tonp(true_atoms), dtype=np.float64)
    if learned_atoms.ndim != 4:
        raise ValueError("learned_atoms must have shape (K, C, H, W)")
    if true_atoms.ndim != 4:
        raise ValueError("true_atoms must have shape (K, C, H, W)")
    if learned_atoms.shape[1] != true_atoms.shape[1]:
        raise ValueError(
            "learned and true atoms must have matching channels: "
            f"{learned_atoms.shape[1]} != {true_atoms.shape[1]}"
        )

    learned_height, learned_width = learned_atoms.shape[-2:]
    true_height, true_width = true_atoms.shape[-2:]
    if learned_height < true_height or learned_width < true_width:
        raise ValueError(
            "spatial atom matching requires learned atoms to be at least "
            "as large as true atoms: "
            f"{learned_atoms.shape[1:]} != {true_atoms.shape[1:]}"
        )

    windows = np.lib.stride_tricks.sliding_window_view(
        learned_atoms,
        window_shape=(true_height, true_width),
        axis=(-2, -1),
    )
    windows = windows.transpose(0, 2, 3, 1, 4, 5)
    n_learned, n_rows, n_cols = windows.shape[:3]
    window_matrix = windows.reshape(n_learned, n_rows * n_cols, -1)
    learned_matrix = _flatten_atoms(learned_atoms, name="learned_atoms")
    true_matrix = _flatten_atoms(true_atoms, name="true_atoms")

    window_norm = np.linalg.norm(window_matrix, axis=-1)
    true_norm = np.linalg.norm(true_matrix, axis=1)
    if np.any(np.linalg.norm(learned_matrix, axis=1) == 0):
        raise ValueError("learned_atoms contains a zero-norm atom")
    if np.any(true_norm == 0):
        raise ValueError("true_atoms contains a zero-norm atom")

    dot = np.einsum("lpd,td->lpt", window_matrix, true_matrix)
    denom = window_norm[:, :, None] * true_norm[None, None, :]
    cosine_by_offset = np.full(dot.shape, -np.inf, dtype=np.float64)
    valid = denom > 0
    cosine_by_offset[valid] = dot[valid] / denom[valid]

    best_flat = np.argmax(cosine_by_offset, axis=1)
    cosine = np.take_along_axis(
        cosine_by_offset,
        best_flat[:, None, :],
        axis=1,
    )[:, 0, :]
    best_rows, best_cols = np.unravel_index(best_flat, (n_rows, n_cols))
    spatial_offsets = np.stack([best_rows, best_cols], axis=-1).astype(np.int64)
    return cosine, spatial_offsets


def _as_atom_tensor(
    atoms,
    atom_axis: int,
    name: str,
):
    atoms = np.asarray(tonp(atoms), dtype=np.float64)
    if atoms.ndim < 2:
        raise ValueError(f"{name} must have at least 2 dimensions")
    return np.moveaxis(atoms, atom_axis, 0)


def _flatten_atoms(
    atoms,
    name: str,
):
    atoms = np.asarray(tonp(atoms), dtype=np.float64)
    if atoms.ndim < 2:
        raise ValueError(f"{name} must have at least 2 dimensions")
    return atoms.reshape(atoms.shape[0], -1)


def _average_precision(
    target: np.ndarray,
    score: np.ndarray,
):
    target = np.asarray(target, dtype=bool).reshape(-1)
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    n_pos = int(target.sum())
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-score, kind="mergesort")
    target_sorted = target[order]
    score_sorted = score[order]
    distinct = np.where(np.diff(score_sorted))[0]
    threshold_idxs = np.r_[distinct, len(score_sorted) - 1]

    tp = np.cumsum(target_sorted)[threshold_idxs]
    precision = tp / (threshold_idxs + 1)
    recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _topk_f1(
    target: np.ndarray,
    score: np.ndarray,
):
    target = np.asarray(target, dtype=bool).reshape(-1)
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    n_pos = int(target.sum())
    if n_pos == 0:
        return float("nan")

    k = min(n_pos, score.size)
    if k == score.size:
        top = np.arange(score.size)
    else:
        top = np.argpartition(score, -k)[-k:]
    true_positive = int(target[top].sum())
    precision = true_positive / k
    recall = true_positive / n_pos
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))
