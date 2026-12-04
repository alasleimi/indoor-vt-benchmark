"""Batched Gaussian-range matching inference with checked numerical fallback.

Both numerical solvers minimize the same Bethe objective. Direct variational
optimization is used only if messages fail their convergence check. No truth,
noise-label or room-condition branch is involved.
"""

import os
import numpy as np
from numba import njit, prange
from bethe_matching_inference import solve_bethe
from bethe_variational_solver import solve as solve_primal


@njit(cache=True, parallel=True)
def messages(points, xyz, values, offsets, sigma, log_activity):
    n = len(xyz)
    k = len(points)
    maximum = np.max(np.diff(offsets))
    plans = np.zeros((n, maximum, k))
    partition = np.zeros(n)
    duals = np.zeros(len(values))
    ok = np.ones(n, np.int64)
    for i in prange(n):
        m = offsets[i + 1] - offsets[i]
        d = np.sqrt(np.sum((points - xyz[i]) ** 2, axis=1))
        w = np.empty((m, k))
        for a in range(m):
            for j in range(k):
                w[a, j] = log_activity[j] - (d[j] - values[offsets[i] + a]) ** 2 / (
                    2 * sigma * sigma
                )
        p, u, z, converged = solve_bethe(w)
        plans[i, :m, :] = p
        partition[i] = z
        duals[offsets[i] : offsets[i + 1]] = u
        if not converged:
            ok[i] = 0
    return plans, partition, duals, ok


def infer(points, xyz, values, offsets, sigma, log_activity, *, backend=None, include_plans=False):
    assert sigma > 0
    if backend is None:
        backend = os.environ.get("VT_MATCHING_BACKEND", "cpu")
    if backend == "cuda":
        from bethe_matching_cuda import messages as gpu_messages

        plans, partition, duals, ok = gpu_messages(
            points, xyz, values, offsets, sigma, log_activity
        )
    elif backend == "cpu":
        plans, partition, duals, ok = messages(points, xyz, values, offsets, sigma, log_activity)
    else:
        raise ValueError(("Unknown numerical matching backend", backend))
    delta = points[None, :, :] - xyz[:, None, :]
    distance = np.linalg.norm(delta, axis=-1)
    audits = []
    for i in np.flatnonzero(~ok.astype(bool)):
        row = values[offsets[i] : offsets[i + 1]]
        w = log_activity[None, :] - (distance[i][None, :] - row[:, None]) ** 2 / (2 * sigma * sigma)
        if backend == "cuda":
            p, u, z, converged = solve_bethe(w)
            if converged:
                plans[i, : len(row), :] = p
                partition[i] = z
                duals[offsets[i] : offsets[i + 1]] = u
                audits.append(dict(receiver=int(i), backend="cpu_messages", converged=True))
                continue
        if os.environ.get("VT_MATCHING_DUMP"):
            from pathlib import Path

            root = Path(os.environ["VT_MATCHING_DUMP"])
            root.mkdir(parents=True, exist_ok=True)
            np.savez(
                root / f"bethe-fallback-{os.getpid()}-{i}.npz", w=w, initial=plans[i, : len(row), :]
            )
        primal_backend = os.environ.get("VT_BETHE_PRIMAL", "standard")
        if primal_backend == "newton_messages":
            from bethe_newton_solver import solve_polished

            p, u, z, audit = solve_polished(w, plans[i, : len(row), :])
            if not audit["converged"]:
                raise RuntimeError(
                    ("Newton-initialized matching messages unconverged", int(i), audit)
                )
            plans[i, : len(row), :] = p
            partition[i] = z
            duals[offsets[i] : offsets[i + 1]] = u
            audits.append(dict(receiver=int(i), **audit))
            continue
        elif primal_backend == "blocks":
            from bethe_block_solver import solve as solve_blocks

            p, z, audit = solve_blocks(w, plans[i, : len(row), :])
        elif primal_backend == "standard":
            p, z, audit = solve_primal(w, plans[i, : len(row), :])
        else:
            raise ValueError(("Unknown Bethe primal backend", primal_backend))
        if not audit["converged"]:
            raise RuntimeError(("Matching variational solve unconverged", int(i), audit))
        plans[i, : len(row), :] = p
        partition[i] = z
        # Only proposal ordering uses these cavity weights. The final objective
        # and coordinate derivatives use the converged variational solution.
        duals[offsets[i] : offsets[i + 1]] = np.log(np.maximum(1 - p.sum(1), np.finfo(float).eps))
        audits.append(dict(receiver=int(i), **audit))
    mass = plans.sum(axis=1)
    range_error = np.zeros_like(mass)
    for i in range(len(xyz)):
        row = values[offsets[i] : offsets[i + 1]]
        # Sum residuals directly. Subtracting two large range sums loses the
        # tiny residuals in numerically noiseless observations.
        range_error[i] = np.sum(
            (distance[i][None, :] - row[:, None]) * plans[i, : len(row)], axis=0
        )
    radial = np.divide(
        range_error, sigma * sigma * distance, out=np.zeros_like(distance), where=distance > 0
    )
    gradient = np.sum(radial[:, :, None] * delta, axis=0)
    result = dict(
        log_partition=partition,
        range_gradient=gradient,
        mass=mass,
        row_duals=duals,
        numerical_fallbacks=audits,
    )
    if include_plans:
        result["edge_probabilities"] = plans
    return result
