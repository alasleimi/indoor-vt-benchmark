"""Direct minimization of the same partial-matching Bethe free energy.

F(P)=sum[p log p -(1-p)log(1-p)-p*w]
     +sum[row_slack log row_slack]+sum[col_slack log col_slack].
P>=0, row/column sums<=1. Convexity for general matchings and the numerical
entropy extension are discussed in Tang et al., AISTATS 2016, supplement C/B:
https://proceedings.mlr.press/v51/tang16a-supp.pdf

This is a numerical alternative to messages, not a different range model.
The entropy extension's total objective error is bounded by 5e-13 per matrix.
Frank-Wolfe uses an exact partial-matching linear oracle and a convex line
search. Its reported dual gap is a convergence certificate for this subproblem.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def value_gradient(p, w, eta):
    def term(x):
        x = np.maximum(x, 0.0)
        near = x < eta
        safe = np.maximum(x, eta)
        v = x * np.log(safe)
        g = np.log(safe) + 1
        v[near] = (
            eta * np.log(eta)
            + (np.log(eta) + 1) * (x[near] - eta)
            + (x[near] - eta) ** 2 / (2 * eta)
        )
        g[near] = np.log(eta) + 1 + (x[near] - eta) / eta
        return v, g

    a, ag = term(p)
    b, bg = term(1 - p)
    r, rg = term(1 - p.sum(1))
    c, cg = term(1 - p.sum(0))
    return float(np.sum(a - b - p * w) + r.sum() + c.sum()), ag + bg - w - rg[:, None] - cg[None, :]


def solve(w, initial=None, tolerance=1e-10, max_iterations=10000, eta=None):
    n, k = w.shape
    if not n or not k:
        return np.zeros_like(w), 0.0, dict(converged=True, gap=0.0, iterations=0)
    eta = 1e-12 / (2 * n * k + n + k) if eta is None else eta
    if initial is None:
        p = np.full_like(w, 0.5 / max(n, k))
    else:
        p = np.maximum(np.asarray(initial, dtype=float), 0.0).copy()
        p /= max(1.0, p.sum(0).max(), p.sum(1).max()) / (1 - 4 * np.finfo(float).eps)
    for iteration in range(max_iterations):
        value, g = value_gradient(p, w, eta)
        cost = np.column_stack((g, np.zeros((n, n))))
        a, b = linear_sum_assignment(cost)
        vertex = np.zeros_like(w)
        use = b < k
        vertex[a[use], b[use]] = 1.0
        direction = vertex - p
        gap = float(-np.sum(g * direction))
        if gap <= tolerance:
            return (
                p,
                -value,
                dict(converged=True, gap=gap, iterations=iteration, entropy_error_bound=5e-13),
            )
        if np.sum(value_gradient(vertex, w, eta)[1] * direction) <= 0:
            step = 1.0
        else:
            left, right = 0.0, 1.0
            for _ in range(48):
                middle = (left + right) / 2
                derivative = float(
                    np.sum(value_gradient(p + middle * direction, w, eta)[1] * direction)
                )
                if derivative < 0:
                    left = middle
                else:
                    right = middle
            step = (left + right) / 2
        trial = p + step * direction
        other = value_gradient(trial, w, eta)[0]
        if other > value + 1e-10:
            raise AssertionError(("Bethe line search increased objective", value, other))
        p = trial
    return (
        p,
        -value_gradient(p, w, eta)[0],
        dict(converged=False, gap=gap, iterations=max_iterations, entropy_error_bound=5e-13),
    )
