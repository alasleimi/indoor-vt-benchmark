"""A partial isometry-distance constraint between two AP image sets.

For paired images of the same planar-reflection sequence, image separation
equals physical-AP separation. Unpaired images are allowed. No walls, shape,
true image identities or counts are arguments to this function.

C(A,B) = weight * min_L [sum_(k,l in L) ((||A_k-B_l||-d)/scale)^2
                         + |A| + |B| - 2|L|].
L is a partial one-to-one image pairing. This is a model term, not an
observation matcher or a metric assignment across APs. Its empirical scale
and weight must be calibrated before use in any reconstruction.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def coupling(a, b, separation, scale, weight=1.0):
    a = np.asarray(a, float).reshape(-1, 3)
    b = np.asarray(b, float).reshape(-1, 3)
    assert separation >= 0 and scale > 0 and weight >= 0
    ga = np.zeros_like(a)
    gb = np.zeros_like(b)
    n, m = len(a), len(b)
    if not n or not m or weight == 0:
        return float(weight * (n + m)), ga, gb, np.empty((0, 2), dtype=np.int64)
    delta = a[:, None] - b[None]
    distance = np.linalg.norm(delta, axis=2)
    residual = (distance - separation) / scale
    costs = residual**2 - 2.0
    # Unpaired A's choose independent dummies. The n+m constant charges both
    # sides; a real pair removes two charges and inserts its squared residual.
    rows, cols = linear_sum_assignment(np.concatenate((costs, np.zeros((n, n))), axis=1))
    real = cols < m
    real[real] &= costs[rows[real], cols[real]] < 0
    rows, cols = rows[real], cols[real]
    value = weight * (n + m + float(costs[rows, cols].sum()))
    factors = np.divide(
        2 * weight * residual[rows, cols],
        scale * distance[rows, cols],
        out=np.zeros(len(rows)),
        where=distance[rows, cols] > 0,
    )
    gradients = factors[:, None] * delta[rows, cols]
    ga[rows] = gradients
    gb[cols] = -gradients
    return float(value), ga, gb, np.column_stack((rows, cols))


def insertion_costs(candidates, a, b, separation, scale, weight=1.0):
    """Exact marginal C(A+{v},B)-C(A,B) for every proposed v.

    A new row augments the old optimal partial matching. Releasing an occupied
    B column may require a chain of reassignments. Shortest alternating-path
    costs from each B to an unmatched endpoint are shared by all candidates.
    This is an optimization of the same Hungarian objective, not a new term.
    Swap A/B to score insertions on the other side.
    """
    candidates = np.asarray(candidates, float).reshape(-1, 3)
    a = np.asarray(a, float).reshape(-1, 3)
    b = np.asarray(b, float).reshape(-1, 3)
    assert separation >= 0 and scale > 0 and weight >= 0
    if weight == 0:
        return np.zeros(len(candidates))
    if not len(b):
        return np.full(len(candidates), float(weight))
    _, _, _, pairs = coupling(a, b, separation, scale, 1.0)
    costs = ((np.linalg.norm(a[:, None] - b[None], axis=2) - separation) / scale) ** 2 - 2.0
    # Free columns terminate at zero cost. Occupied columns may terminate by
    # making their current A partner unmatched, or by displacing another B.
    release = np.zeros(len(b))
    edges = np.full((len(b), len(b)), np.inf)
    for row, col in pairs:
        release[col] = -costs[row, col]
        edges[col] = costs[row] - costs[row, col]
    for _ in range(len(b)):
        updated = np.minimum(release, np.min(edges + release[None, :], axis=1))
        if np.array_equal(updated, release):
            break
        release = updated
    distances = np.linalg.norm(candidates[:, None] - b[None], axis=2)
    new_cost = ((distances - separation) / scale) ** 2 - 2.0
    benefit = np.minimum(0.0, np.min(new_cost + release[None, :], axis=1))
    return weight * (1.0 + benefit)
