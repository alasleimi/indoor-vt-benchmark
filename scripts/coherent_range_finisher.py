"""One objective for admitting, assigning, moving, and deleting range sources.

J(V) = min_M sum_(i,a,k in M) ((||v_k-x_i||-r_ia)/tau)^2
       + #unmatched observations + opening_fraction * N * |V|.

M is a partial one-to-one assignment at each receiver. All operations retain
the same objective. There is no consumption mask, duplicate radius, support
filter, later mixture objective, truth count, noise label, or room geometry.
"""

from dataclasses import dataclass, asdict
import time
import numpy as np
from localization_finisher_ablation_core import assignment_tables, refit_one
from numba import njit, prange
from scipy.optimize import least_squares, minimize
from scipy.special import ndtri


@dataclass(frozen=True)
class Settings:
    gate_floor_m: float = 0.18
    noise_multiplier: float = 2.0
    opening_fraction: float = 0.08
    proposal_refinements: int = 4
    assignment_iterations: int = 40
    coordinate_evaluations: int = 100
    operation_budget: int = 300


def first_return_noise(xyz, rows, candidates):
    """MAD of a robust first-return range fit; no known source or sigma input.

    This estimator's selection bias/occlusion sensitivity must be measured on
    calibration. The normal consistency constant is mathematical, not tuned.
    """
    ids = np.flatnonzero(np.diff(rows.offsets) > 0)
    x = xyz[ids]
    y = np.array([np.min(rows[i]) for i in ids])
    if len(ids) <= 3 or not len(candidates):
        return dict(sigma_m=0.0, status="insufficient_data")
    d = np.linalg.norm(candidates[:, None] - x[None], axis=-1) - y
    start = candidates[np.argmin(np.median(abs(d), axis=1))].copy()
    resolution = np.sqrt(np.finfo(float).eps) * max(1.0, float(np.max(abs(x))), float(np.max(y)))

    def residual(v):
        return np.linalg.norm(v - x, axis=1) - y

    def jac(v):
        z = v - x
        r = np.linalg.norm(z, axis=1)
        return np.divide(z, r[:, None], out=np.zeros_like(z), where=r[:, None] > 0)

    history = []
    for _ in range(10):
        e = residual(start)
        s = max(float(np.median(abs(e - np.median(e))) / ndtri(0.75)), resolution)
        fit = least_squares(residual, start, jac=jac, loss="soft_l1", f_scale=s, max_nfev=100)
        movement = np.linalg.norm(fit.x - start)
        start = fit.x
        history.append(s)
        if movement <= resolution:
            break
    e = residual(start)
    sigma = float(
        np.median(abs(e - np.median(e))) / ndtri(0.75) * np.sqrt(len(ids) / (len(ids) - 3))
    )
    return dict(sigma_m=sigma, point=start, history=history, status="ok", receivers=len(ids))


@njit(cache=True, parallel=True)
def insertion_tables(xyz, values, offsets, sources, tau):
    n = len(xyz)
    k = len(sources)
    mmax = np.max(np.diff(offsets))
    forward = np.zeros((n, mmax + 1, k + 1))
    suffix = np.zeros_like(forward)
    observed = np.zeros((n, mmax))
    predicted = np.zeros((n, k))
    base = np.zeros(n)
    for t in prange(n):
        m = offsets[t + 1] - offsets[t]
        observed[t, :m] = np.sort(values[offsets[t] : offsets[t + 1]])
        predicted[t] = np.sort(np.sqrt(np.sum((sources - xyz[t]) ** 2, axis=1)))
        for i in range(1, m + 1):
            forward[t, i, 0] = i
            for j in range(1, k + 1):
                e = (observed[t, i - 1] - predicted[t, j - 1]) / tau
                forward[t, i, j] = min(
                    forward[t, i, j - 1],
                    forward[t, i - 1, j] + 1.0,
                    forward[t, i - 1, j - 1] + e * e,
                )
        base[t] = forward[t, m, k]
        for i in range(m - 1, -1, -1):
            suffix[t, i, k] = m - i
            for j in range(k - 1, -1, -1):
                e = (observed[t, i] - predicted[t, j]) / tau
                suffix[t, i, j] = min(
                    suffix[t, i, j + 1], suffix[t, i + 1, j] + 1.0, suffix[t, i + 1, j + 1] + e * e
                )
    return observed, predicted, forward, suffix, base


@njit(cache=True)
def insertion_cost(point, xyz, offsets, observed, predicted, forward, suffix, base, tau):
    """Exact fixed-map cost change and derivative when one column is inserted."""
    change = 0.0
    gradient = np.zeros(3)
    for t in range(len(xyz)):
        delta = point - xyz[t]
        d = np.sqrt(np.sum(delta * delta))
        j = np.searchsorted(predicted[t], d)
        best = base[t]
        err = 0.0
        used = False
        m = offsets[t + 1] - offsets[t]
        first = np.searchsorted(observed[t, :m], d - tau, side="left")
        last = np.searchsorted(observed[t, :m], d + tau, side="right")
        for i in range(first, last):
            e = (d - observed[t, i]) / tau
            cost = forward[t, i, j] + e * e + suffix[t, i + 1, j]
            if cost < best:
                best = cost
                err = e
                used = True
        change += best - base[t]
        if used and d > 0:
            gradient += 2 * err / (tau * d) * delta
    return change, gradient


@njit(cache=True, parallel=True)
def insertion_pool(points, xyz, offsets, observed, predicted, forward, suffix, base, tau):
    """Exact insertion costs, skipping edges which cannot improve the cost.

    A new source matched at squared normalized error >=1 cannot improve an
    assignment: omitting that source and leaving its peak unmatched costs 1.
    Thus only observed ranges in [d-tau,d+tau] need to be scanned. This changes
    neither the objective nor its optimal insertion; no scientific cutoff is
    added beyond the existing unmatched-observation cost.
    """
    result = np.zeros(len(points))
    for candidate in prange(len(points)):
        change = 0.0
        for t in range(len(xyz)):
            dx = points[candidate, 0] - xyz[t, 0]
            dy = points[candidate, 1] - xyz[t, 1]
            dz = points[candidate, 2] - xyz[t, 2]
            d = np.sqrt(dx * dx + dy * dy + dz * dz)
            j = np.searchsorted(predicted[t], d)
            best = base[t]
            m = offsets[t + 1] - offsets[t]
            first = np.searchsorted(observed[t, :m], d - tau, side="left")
            last = np.searchsorted(observed[t, :m], d + tau, side="right")
            for i in range(first, last):
                e = (d - observed[t, i]) / tau
                cost = forward[t, i, j] + e * e + suffix[t, i + 1, j]
                if cost < best:
                    best = cost
            change += best - base[t]
        result[candidate] = change
    return result


def fit(xyz, rows, candidates, settings=Settings(), *, progress=None):
    from indoor_vt.science.models import Survey

    started = time.perf_counter()
    assert settings.gate_floor_m > 0 and settings.opening_fraction > 0
    assert settings.noise_multiplier >= 0 and settings.proposal_refinements >= 1
    survey = Survey(xyz, {"channel": rows}, np.arange(len(xyz)))
    noise = first_return_noise(xyz, rows, candidates)
    tau = float(np.hypot(settings.gate_floor_m, settings.noise_multiplier * noise["sigma_m"]))
    penalty = settings.opening_fraction * len(xyz)
    points = np.empty((0, 3))
    cost = float(len(rows.values))
    objective = cost
    history = []
    tolerance = 1e-8 * max(1.0, objective)
    converged = False
    for step in range(settings.operation_budget):
        tables = insertion_tables(xyz, rows.values, rows.offsets, points, tau)
        args = (xyz, rows.offsets, *tables, tau)
        changes = insertion_pool(candidates, *args)
        order = np.argsort(changes, kind="stable")[: settings.proposal_refinements]
        winner = None
        winner_cost = np.inf
        for k in order:
            optimized = minimize(
                insertion_cost,
                candidates[k],
                args=args,
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=settings.coordinate_evaluations, ftol=1e-12, gtol=1e-8),
            )
            if optimized.fun < winner_cost:
                winner = optimized.x
                winner_cost = float(optimized.fun)
        operation = "add"
        if winner is None or winner_cost + penalty >= -tolerance:
            alternative = None
            if getattr(settings, "relocation", False):
                from coherent_exchange_finisher import best_relocation

                alternative, change = best_relocation(
                    xyz, rows, points, candidates, tau, cost, settings, tolerance
                )
            if alternative is None:
                converged = True
                break
            index, point = alternative
            trial = points.copy()
            trial[index] = point
            operation = "relocate"
            winner_cost = change
        else:
            trial = np.vstack([points, winner])
        trial, trial_cost, assigned, refit_history = refit_one(
            survey, "channel", trial, tau, gate=1.0, iterations=settings.assignment_iterations
        )
        trial_objective = trial_cost + penalty * len(trial)
        if trial_objective > objective + tolerance:
            raise AssertionError(("insertion increased objective", objective, trial_objective))
        points, cost, objective = trial, trial_cost, trial_objective
        history.append(
            dict(
                operation=operation,
                count=len(points),
                cost=cost,
                objective=objective,
                assignment_iterations=len(refit_history),
                candidate_change=winner_cost,
            )
        )
        # A new source may replace an earlier one. Exact deletion gains and the
        # same coordinate updates make acceptance reversible, without another
        # finisher or another loss function.
        while len(points):
            costs, _, increases = assignment_tables(
                xyz, rows.values, rows.offsets, points, tau, 1.0, True
            )
            gains = increases.sum(0) - penalty
            k = int(np.argmin(gains))
            if gains[k] >= -tolerance:
                break
            points, cost, assigned, h = refit_one(
                survey,
                "channel",
                np.delete(points, k, 0),
                tau,
                gate=1.0,
                iterations=settings.assignment_iterations,
            )
            new = cost + penalty * len(points)
            if new > objective + tolerance:
                raise AssertionError(("deletion increased objective", objective, new))
            objective = new
            history.append(
                dict(
                    operation="delete",
                    count=len(points),
                    cost=cost,
                    objective=objective,
                    assignment_iterations=len(h),
                )
            )
        if progress:
            progress(
                dict(
                    step=step,
                    count=len(points),
                    objective=objective,
                    seconds=time.perf_counter() - started,
                )
            )
    return dict(
        xyz=points,
        noise=noise,
        tau_m=tau,
        objective=objective,
        history=history,
        converged=converged,
        seconds=time.perf_counter() - started,
        settings=asdict(settings),
    )
