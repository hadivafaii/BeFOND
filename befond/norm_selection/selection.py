"""Select matched pilots by held-out error, with three-point interpolation."""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class NormSelection:

    norms: tuple[float, ...]
    scores: tuple[float, ...]
    selected_norm: float
    best_pilot_norm: float
    interpolated: bool
    fallback_reason: str | None

    def to_dict(self):
        return asdict(self)


def select_norm(norms, scores):
    """Select the best pilot, interpolating three equally spaced positive norms.

    Wrong/zero curvature or a vertex outside the open bracket retains the
    lowest-error measured pilot. Exact error ties prefer the lower norm.
    An interior result proposes a new training constraint, not a fitted amplitude.
    """
    if getattr(norms, 'ndim', 1) != 1 or getattr(scores, 'ndim', 1) != 1:
        raise ValueError('norms and scores must be one-dimensional numeric sequences')
    if len(norms) == 0 or len(norms) != len(scores):
        raise ValueError('require a nonempty norm list and one score per norm')
    try:
        pairs = sorted((float(x), float(y)) for x, y in zip(norms, scores))
    except (TypeError, ValueError) as error:
        raise ValueError('norms and scores must be one-dimensional numeric sequences') from error
    x, y = zip(*pairs)
    if not all(math.isfinite(v) for v in (*x, *y)) or x[0] <= 0:
        raise ValueError('require finite positive norms and finite scores')
    if len(set(x)) != len(x):
        raise ValueError('pilot norms must be distinct')
    best = min(range(len(x)), key=lambda index: y[index])
    if len(x) != 3 or not math.isclose(x[1] - x[0], x[2] - x[1], rel_tol=1e-7, abs_tol=0):
        return NormSelection(x, y, x[best], x[best], False,
            'Interpolation requires three equally spaced norms; retain the best measured pilot.')
    left, right = x[1] - x[0], x[2] - x[1]
    # Positive scaling preserves the vertex and avoids overflow in differences.
    scale = max(abs(value) for value in y) or 1.0
    u, v, w = (value / scale for value in y)
    curvature = (u - v) + (w - v)
    selected, interpolated = x[best], False
    reason = 'Nonpositive curvature; retain the best measured pilot.'
    if curvature > 0:
        offset = ((u - w) / curvature) / 2
        proposed = x[1] + (left / 2 + right / 2) * offset
        if -1 < offset < 1 and x[0] < proposed < x[2]:
            selected, interpolated, reason = proposed, True, None
        else:
            reason = 'Vertex outside the open bracket; retain the best measured pilot.'
    return NormSelection(x, y, selected, x[best], interpolated, reason)
