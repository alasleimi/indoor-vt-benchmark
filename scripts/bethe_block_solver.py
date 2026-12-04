"""Decompose the same numerically extended Bethe objective, with full-gap check.

For a zero edge, its objective derivative is at least log(eta)-1-w because
row and column slacks are <=1. Thus w<=log(eta)-1 forces that edge to zero in
the extended convex problem: nonnegative capacity multipliers cannot make it
beneficial. This cutoff follows from the existing entropy approximation error
bound, not from a scientific match threshold. Remaining disconnected blocks
can be optimized separately instead of forcing a common Frank-Wolfe step.
The final certificate is always recomputed over the complete original matrix.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from bethe_variational_solver import solve as primal, value_gradient


def solve(w, initial=None, tolerance=1e-10, max_iterations=10000):
    n, k = w.shape
    if not n or not k:
        return np.zeros_like(w), 0.0, dict(converged=True, gap=0.0, iterations=0)
    eta = 1e-12 / (2 * n * k + n + k)
    active = w > np.log(eta) - 1
    rows, cols = np.nonzero(active)
    graph = coo_matrix((np.ones(len(rows)), (rows, n + cols)), shape=(n + k, n + k))
    count, labels = connected_components(graph, directed=False)
    blocks = []
    for label in range(count):
        rr = np.flatnonzero(labels[:n] == label)
        cc = np.flatnonzero(labels[n:] == label)
        if len(rr) and len(cc):
            blocks.append((rr, cc))
    plan = np.zeros_like(w)
    audits = []
    for rr, cc in blocks:
        indices = np.ix_(rr, cc)
        p, z, audit = primal(
            w[indices],
            None if initial is None else initial[indices],
            tolerance=tolerance / max(1, len(blocks)),
            max_iterations=max_iterations,
            eta=eta,
        )
        plan[indices] = p
        audits.append(dict(rows=len(rr), columns=len(cc), **audit))
    value, g = value_gradient(plan, w, eta)
    a, b = linear_sum_assignment(np.column_stack((g, np.zeros((n, n)))))
    vertex = np.zeros_like(w)
    use = b < k
    vertex[a[use], b[use]] = 1.0
    gap = float(np.sum(g * (plan - vertex)))
    return (
        plan,
        -value,
        dict(
            converged=gap <= tolerance,
            gap=gap,
            iterations=sum(a["iterations"] for a in audits),
            blocks=audits,
            numerically_zero_edges=int((~active).sum()),
            entropy_error_bound=5e-13,
            solver="certified_block_frank_wolfe",
        ),
    )
