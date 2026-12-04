"""Numerical Newton solver for the existing convex Bethe free energy.

No change to the matching objective or its feasible set. The same entropy
extension and full partial-Hungarian dual-gap certificate as the reference
Frank-Wolfe solver determine success. Newton is only a proposed direction;
feasibility and objective descent are checked before accepting it.
"""

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from bethe_variational_solver import value_gradient
from bethe_matching_inference import logsum_excluding_rows, consistent_log_beliefs


def certificate(p, w, eta):
    value, g = value_gradient(p, w, eta)
    n, k = w.shape
    a, b = linear_sum_assignment(np.column_stack((g, np.zeros((n, n)))))
    vertex = np.zeros_like(w)
    use = b < k
    vertex[a[use], b[use]] = 1.0
    return value, g, float(np.sum(g * (p - vertex)))


def solve(w, initial=None, tolerance=1e-10, max_iterations=400, eta=None):
    w = np.asarray(w, dtype=float)
    n, k = w.shape
    if not n or not k:
        return np.zeros_like(w), 0.0, dict(converged=True, gap=0.0, iterations=0)
    if not np.all(np.isfinite(w)):
        raise ValueError("Finite log weights required")
    eta = 1e-12 / (2 * n * k + n + k) if eta is None else eta
    # The same analytically justified zero-edge rule as bethe_block_solver.
    active = w > np.log(eta) - 1.0
    if initial is None:
        p = active.astype(float) * (0.5 / max(n, k))
    else:
        p = np.maximum(np.asarray(initial, dtype=float), 0.0).copy() * active
    p /= max(1.0, p.sum(0).max(), p.sum(1).max()) / (1 - 32 * np.finfo(float).eps)
    reason = "iteration_limit"
    for iteration in range(max_iterations):
        value, g, gap = certificate(p, w, eta)
        if gap <= tolerance:
            return (
                p,
                -value,
                dict(
                    converged=True,
                    gap=gap,
                    iterations=iteration,
                    solver="certified_primal_newton",
                    entropy_error_bound=5e-13,
                ),
            )
        # Nonnegative coordinates at their bound with outward gradient stay
        # fixed. An inactive positive coordinate is never silently discarded.
        free = active & ((p > 0) | (g < 0))
        direction = np.zeros_like(p)
        for _ in range(int(free.sum()) + 1):
            row, col = np.nonzero(free)
            if not len(row):
                break
            q = p[row, col]
            scale = np.sqrt(np.maximum(q, eta) * np.maximum(1 - q, eta))
            diagonal = 1 / np.maximum(q, eta) - 1 / np.maximum(1 - q, eta)
            h = np.diag(diagonal * scale * scale)
            outer = scale[:, None] * scale[None, :]
            h += (row[:, None] == row[None, :]) * outer / np.maximum(1 - p.sum(1), eta)[row, None]
            h += (col[:, None] == col[None, :]) * outer / np.maximum(1 - p.sum(0), eta)[col, None]
            rhs = -g[row, col] * scale
            try:
                delta = np.linalg.solve(h, rhs) * scale
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(h, rhs, rcond=None)[0] * scale
            outward = (q == 0) & (delta < 0)
            if not np.any(outward):
                direction[row, col] = delta
                break
            free[row[outward], col[outward]] = False
        derivative = float(np.sum(g * direction))
        if not np.isfinite(derivative) or derivative >= 0:
            reason = "non_descent_direction"
            break
        limit = 1.0
        edge_limit = np.full_like(p, np.inf)
        negative = direction < 0
        if np.any(negative):
            edge_limit[negative] = -p[negative] / direction[negative]
            limit = min(limit, float(np.min(edge_limit)))
        for mass, change in [(p.sum(1), direction.sum(1)), (p.sum(0), direction.sum(0))]:
            positive = change > 0
            if np.any(positive):
                limit = min(limit, 0.99 * float(np.min((1 - mass[positive]) / change[positive])))
        # The entropy extension has a finite derivative at p=0. Allow a true
        # bound hit there, otherwise vanishing edges can throttle every step.
        # Capacity slacks remain interior, avoiding cancellation at sum(p)=1.
        step = limit
        accepted = False
        for _ in range(50):
            trial = p + step * direction
            trial[edge_limit == step] = 0.0
            if trial.min() < 0 or trial.sum(1).max() > 1 or trial.sum(0).max() > 1:
                step *= 0.5
                continue
            other, _, other_gap = certificate(trial, w, eta)
            resolution = 32 * np.finfo(float).eps * max(1.0, abs(value))
            if other <= value + 1e-4 * step * derivative or (
                abs(other - value) <= resolution and other_gap < gap
            ):
                p = trial
                accepted = True
                break
            step *= 0.5
        if not accepted:
            reason = "line_search_stopped"
            break
    value, g, gap = certificate(p, w, eta)
    return (
        p,
        -value,
        dict(
            converged=gap <= tolerance,
            gap=gap,
            iterations=iteration + 1,
            solver="certified_primal_newton",
            entropy_error_bound=5e-13,
            stop=reason,
        ),
    )


@njit(cache=True)
def polish_messages(w, initial, max_iterations=10000):
    """Use Newton only to initialize the original message fixed point.

    Success requires the original 1e-11 node/edge belief criterion, without
    accepting a loose Newton gap as convergence. Return the message partition
    and beliefs, rather than an unnormalized Newton plan.
    """
    n, k = w.shape
    if not n or not k:
        return np.zeros_like(w), np.zeros(n), 0.0, True, 0
    slack = 1 - initial.sum(0)
    if np.any(slack <= 0) or np.any(initial >= 1):
        return initial, np.zeros(n), 0.0, False, 0
    b = np.log(slack)[None, :] - np.log1p(-initial)
    a = np.zeros_like(w)
    ok = False
    for iteration in range(max_iterations):
        a = -logsum_excluding_rows(w + b)
        b = -logsum_excluding_rows((w + a).T).T
        if consistent_log_beliefs(w, a, b):
            ok = True
            break
    row = np.zeros(n)
    col = np.zeros(k)
    p = np.empty_like(w)
    z = 0.0
    for i in range(n):
        for j in range(k):
            row[i] = np.logaddexp(row[i], w[i, j] + b[i, j])
        z += row[i]
    for j in range(k):
        for i in range(n):
            col[j] = np.logaddexp(col[j], w[i, j] + a[i, j])
        z += col[j]
    for i in range(n):
        for j in range(k):
            logit = w[i, j] + a[i, j] + b[i, j]
            normalizer = np.logaddexp(0.0, logit)
            p[i, j] = np.exp(logit - normalizer)
            z -= normalizer
    return p, -row, z, ok, iteration + 1


def solve_polished(w, initial=None):
    # This inner tolerance only decides when to switch numerical solvers.
    # It never certifies an accepted matching; the original strict belief
    # check below does that, and persistent failures remain failures.
    p, z, audit = solve(w, initial, tolerance=1e-7)
    plan, duals, partition, ok, iterations = polish_messages(np.asarray(w, dtype=float), p)
    return (
        plan,
        duals,
        partition,
        dict(
            converged=bool(ok),
            solver="newton_initialized_messages",
            belief_tolerance=1e-11,
            newton=audit,
            message_iterations=int(iterations),
        ),
    )
