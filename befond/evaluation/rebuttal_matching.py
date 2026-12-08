"""One-to-one assignment of same-width Gemma dictionaries for rebuttal PW-MCC."""

import numpy as np
import torch
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from torch.nn.functional import normalize

from .matching import match_dictionary_atoms


def _directional_candidates(source, target):
    """Store each atom's highest absolute cosines as one CPU sparse row."""
    width = len(target)
    k = min(256, width)
    indices = np.empty((len(source), k), dtype=np.int32)
    values = np.empty((len(source), k), dtype=np.float32)
    # Same matrix-product shapes as the archived FP32 candidate computation.
    tile = min(1024, max(1, 268435456 // width))
    for start in range(0, len(source), tile):
        stop = min(start + tile, len(source))
        scores = (source[start:stop] @ target.T).abs_()
        best, columns = scores.topk(k, dim=1)
        indices[start:stop] = columns.cpu().numpy()
        values[start:stop] = best.cpu().numpy()
        del scores
    indptr = np.arange(len(source) + 1, dtype=np.int64) * k
    return csr_matrix((values.ravel(), indices.ravel(), indptr), shape=(len(source), width))


def _candidate_graph(left, right):
    width = len(left)
    forward = _directional_candidates(left, right)
    reverse = _directional_candidates(right, left).T.tocsr()
    blocks = []
    for start in range(0, width, 1024):
        stop = min(start + 1024, width)
        rows = np.arange(stop - start, dtype=np.int64)
        a = forward[start:stop].tocoo()
        b = reverse[start:stop].tocoo()
        diagonal = (left[start:stop] * right[start:stop]).sum(1).abs().cpu().numpy()
        # A product can round differently in reverse. Keep its forward value
        # first, then reverse, then diagonal, as in the archived assignment.
        keys = np.concatenate((a.row.astype(np.int64) * width + a.col,
                               b.row.astype(np.int64) * width + b.col,
                               rows * width + (rows + start)))
        keys, first = np.unique(keys, return_index=True)
        scores = np.concatenate((a.data, b.data, diagonal))[first]
        costs = 2.0 - scores.astype(np.float64)
        # Keys are sorted by row and column. Merge only this block's edges so
        # 524K dictionaries never require a global COO sort.
        indptr = np.empty(len(rows) + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(np.bincount(keys // width, minlength=len(rows)), out=indptr[1:])
        blocks.append(csr_matrix((costs, (keys % width).astype(np.int32), indptr),
                                 shape=(len(rows), width)))
    del forward, reverse
    return vstack(blocks, format="csr")


@torch.no_grad()
def match_rebuttal_atoms(left, right, method):
    """Return CPU atom indices and FP64 absolute cosines for a full bijection.

    Inputs are FP32 decoder rows in raw coordinates with TF32 disabled. The
    caller selects the published dense or top-256 protocol for its width.
    """
    if left.ndim != 2 or left.shape != right.shape or not left.numel():
        raise ValueError("Expected two nonempty decoder matrices of the same shape.")
    if left.dtype != torch.float32 or right.dtype != torch.float32 or left.device != right.device:
        raise ValueError("Expected FP32 decoder rows on the same device.")
    if method == "hungarian":
        return match_dictionary_atoms(left, right, method, absolute=True)
    if method != "top256":
        raise ValueError(f"Unknown rebuttal assignment method {method!r}.")
    graph = _candidate_graph(normalize(left, dim=1), normalize(right, dim=1))
    rows, columns = min_weight_full_bipartite_matching(graph)
    scores = 2.0 - np.asarray(graph[rows, columns]).ravel()
    return torch.from_numpy(rows), torch.from_numpy(columns), torch.from_numpy(scores)
