# ruff: noqa: E402 -- thread/runtime setup must precede numerical imports
"""Exact ordered squared-range assignment and simultaneous deletion costs.

For each receiver, prefix/suffix dynamic programs evaluate deletion of every
candidate in O(peaks * candidates), avoiding one Hungarian solve per deletion.
No candidate screening, true count or source labels are used.
"""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
import time
import heapq
import numpy as np
from numba import njit, prange
from scipy.optimize import least_squares
from localization_goal_algorithms import assignment


@njit(cache=True, parallel=True)
def assignment_tables(xyz, values, offsets, sources, sigma, gate, deletions):
    n = len(xyz)
    k = len(sources)
    mmax = np.max(np.diff(offsets))
    assignments = np.full((n, mmax), -1, np.int64)
    costs = np.empty(n)
    increases = np.zeros((n, k)) if deletions else np.empty((0, 0))
    for receiver in prange(n):
        measured = values[offsets[receiver] : offsets[receiver + 1]]
        obs_order = np.argsort(measured)
        measured = measured[obs_order]
        m = len(measured)
        predicted = np.sqrt(np.sum((sources - xyz[receiver]) ** 2, axis=1))
        order = np.argsort(predicted)
        predicted = predicted[order]
        forward = np.zeros((m + 1, k + 1))
        penalty = gate * gate
        for i in range(1, m + 1):
            forward[i, 0] = i * penalty
            for j in range(1, k + 1):
                error = (measured[i - 1] - predicted[j - 1]) / sigma
                forward[i, j] = min(
                    forward[i, j - 1],
                    forward[i - 1, j] + penalty,
                    forward[i - 1, j - 1] + error * error,
                )
        costs[receiver] = forward[m, k]
        i, j = m, k
        while i and j:
            error = (measured[i - 1] - predicted[j - 1]) / sigma
            diagonal = forward[i - 1, j - 1] + error * error
            if diagonal <= forward[i, j - 1] and diagonal <= forward[i - 1, j] + penalty:
                assignments[receiver, obs_order[i - 1]] = order[j - 1]
                i -= 1
                j -= 1
            elif forward[i, j - 1] <= forward[i - 1, j] + penalty:
                j -= 1
            else:
                i -= 1
        if not deletions:
            continue
        suffix = np.arange(m, -1, -1, dtype=np.float64) * penalty
        updated = np.empty(m + 1)
        for j in range(k - 1, -1, -1):
            best = np.inf
            for i in range(m + 1):
                best = min(best, forward[i, j] + suffix[i])
            increases[receiver, order[j]] = best - costs[receiver]
            updated[m] = 0.0
            for i in range(m - 1, -1, -1):
                error = (measured[i] - predicted[j]) / sigma
                updated[i] = min(suffix[i], updated[i + 1] + penalty, suffix[i + 1] + error * error)
            suffix, updated = updated, suffix
    return costs, assignments, increases


def refit_one(survey, ap, points, sigma, gate=3.0, iterations=100, fit_cache=None):
    """The existing alternating assignment/LM objective, with ordered assignment."""
    points = points.copy()
    rows = survey.channels[ap]
    history = []
    if fit_cache is None:
        fit_cache = set()
    for iteration in range(iterations):
        costs, assigned, _ = assignment_tables(
            survey.xyz, rows.values, rows.offsets, points, sigma, gate, False
        )
        total = float(costs.sum())
        history.append(total)
        if len(history) > 1 and history[-2] - total < 1e-7:
            break
        owner, slot = np.nonzero(assigned >= 0)
        source = assigned[owner, slot]
        order = np.argsort(source, kind="stable")
        owner, slot, source = owner[order], slot[order], source[order]
        boundaries = np.r_[0, np.flatnonzero(np.diff(source)) + 1, len(source)]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if end - start < 4:
                continue
            index = int(source[start])
            x = survey.xyz[owner[start:end]]
            r = rows.values[rows.offsets[owner[start:end]] + slot[start:end]]
            data_key = (owner[start:end].tobytes(), slot[start:end].tobytes())
            if (*data_key, points[index].tobytes()) in fit_cache:
                continue

            def fun(p):
                return np.linalg.norm(p - x, axis=1) - r

            def jac(p):
                delta = p - x
                distance = np.linalg.norm(delta, axis=1)
                return np.divide(
                    delta, distance[:, None], out=np.zeros_like(delta), where=distance[:, None] > 0
                )

            fit = least_squares(fun, points[index], jac=jac, method="lm", max_nfev=50)
            if np.isfinite(fit.x).all():
                points[index] = fit.x
                if fit.success:
                    fit_cache.add((*data_key, fit.x.tobytes()))
    # Compute the cost for the returned coordinates, including at the iteration cap.
    costs, assigned, _ = assignment_tables(
        survey.xyz, rows.values, rows.offsets, points, sigma, gate, False
    )
    return points, float(costs.sum()), assigned, history


def prune_one(
    survey, ap, initial, sigma, penalties, save=None, resume=None, verify_deletions=False
):
    """Same greedy single deletion/refit path; retain only penalty-optimal snapshots."""
    assert np.isfinite(sigma) and sigma > 0
    assert penalties and all(np.isfinite(p) and p > 0 for p in penalties)
    started = time.perf_counter()
    rows = survey.channels[ap]
    n = len(survey.xyz)
    top = max(penalties)
    fit_cache = set()
    if resume is None:
        points, cost, assigned, hist = refit_one(survey, ap, initial, sigma, fit_cache=fit_cache)
        used = np.unique(assigned[assigned >= 0])
        if len(used) and len(used) < len(points):
            # These columns are unused by a current optimal assignment at EVERY
            # receiver. Removing all of them preserves that assignment and its
            # minimum cost exactly, while reducing every positive opening cost.
            # No support threshold or candidate-quality cutoff is introduced.
            points = points[used]
        best = {
            str(p): dict(sources=points.copy(), cost=cost, objective=cost + p * n * len(points))
            for p in penalties
        }
        audit = [dict(count=len(points), cost=cost, increase=0.0, refit_iterations=len(hist))]
        iteration = 0
    else:
        points = resume["points"].copy()
        best = resume["best"]
        audit = list(resume["audit"])
        iteration = resume["iteration"]
        cost = resume["cost"]
    last = time.perf_counter()
    heap = None
    epoch = 0
    while len(points) > 0:
        if heap is None:
            costs, assigned, increases = assignment_tables(
                survey.xyz, rows.values, rows.offsets, points, sigma, 3.0, True
            )
            cost = float(costs.sum())
            stable = np.arange(len(points))
            epoch = 0
            heap = [(float(g), int(i), epoch) for i, g in enumerate(increases.sum(axis=0))]
            heapq.heapify(heap)
            predicted = np.linalg.norm(survey.xyz[:, None] - points[None], axis=-1)

        # At fixed coordinates, maximum-weight bipartite assignment is a
        # submodular valuation of available source columns. Its deletion costs
        # can only increase as columns disappear. Thus stale heap values are
        # lower bounds; refresh until the smallest value is current. Any
        # coordinate movement invalidates ALL bounds and rebuilds the table.
        def deletion(index):
            affected = np.flatnonzero(np.any(assigned == index, axis=1))
            updates = {}
            for receiver in affected:
                ai, bi, total = assignment(
                    rows[receiver], np.delete(predicted[receiver], index), 3 * sigma
                )
                labels = np.full(assigned.shape[1], -1, np.int64)
                labels[ai] = bi
                updates[int(receiver)] = (labels, total / sigma**2)
            return sum(value[1] - costs[i] for i, value in updates.items()), updates

        while True:
            gain, identifier, stamp = heapq.heappop(heap)
            index = int(np.searchsorted(stable, identifier))
            actual, updates = deletion(index)
            if stamp == epoch:
                break
            heapq.heappush(heap, (max(0.0, float(actual)), identifier, epoch))
        if verify_deletions:
            _, _, full = assignment_tables(
                survey.xyz, rows.values, rows.offsets, points, sigma, 3.0, True
            )
            np.testing.assert_allclose(actual, full.sum(axis=0).min(), atol=1e-8, rtol=1e-8)
        updated = np.delete(points, index, axis=0)
        next_assigned = assigned.copy()
        next_assigned[next_assigned > index] -= 1
        next_assigned[assigned == index] = -1
        next_costs = costs.copy()
        changed = set()
        for receiver, (labels, value) in updates.items():
            changed.update(int(k) for k in next_assigned[receiver] if k >= 0)
            changed.update(int(k) for k in labels if k >= 0)
            next_assigned[receiver] = labels
            next_costs[receiver] = value
        moved = False
        for k in changed:
            receivers, slots = np.nonzero(next_assigned == k)
            if len(receivers) < 4:
                continue
            data_key = (receivers.astype(np.int64).tobytes(), slots.astype(np.int64).tobytes())
            if (*data_key, updated[k].tobytes()) in fit_cache:
                continue
            x = survey.xyz[receivers]
            r = rows.values[rows.offsets[receivers] + slots]

            def fun(p):
                return np.linalg.norm(p - x, axis=1) - r

            def jac(p):
                delta = p - x
                distance = np.linalg.norm(delta, axis=1)
                return np.divide(
                    delta, distance[:, None], out=np.zeros_like(delta), where=distance[:, None] > 0
                )

            fit = least_squares(fun, updated[k], jac=jac, method="lm", max_nfev=50)
            if np.isfinite(fit.x).all():
                moved |= not np.array_equal(updated[k], fit.x)
                updated[k] = fit.x
                if fit.success:
                    fit_cache.add((*data_key, fit.x.tobytes()))
        if moved:
            updated, next_cost, assigned, hist = refit_one(
                survey, ap, updated, sigma, fit_cache=fit_cache
            )
            heap = None
        else:
            assigned = next_assigned
            costs = next_costs
            next_cost = float(costs.sum())
            hist = [next_cost]
            predicted = np.delete(predicted, index, axis=1)
            stable = np.delete(stable, index)
            epoch += 1
        increase = (next_cost - cost) / n
        if increase > top:
            break
        used = np.unique(assigned[assigned >= 0])
        unused_removed = 0
        if len(used) and len(used) < len(updated):
            unused_removed = len(updated) - len(used)
            updated = updated[used]
            heap = None
        points, cost = updated, next_cost
        iteration += 1
        audit.append(
            dict(
                count=len(points),
                cost=cost,
                increase=increase,
                refit_iterations=len(hist),
                unused_removed=unused_removed,
            )
        )
        for p in penalties:
            objective = cost + p * n * len(points)
            if objective < best[str(p)]["objective"]:
                best[str(p)] = dict(sources=points.copy(), cost=cost, objective=objective)
        if time.perf_counter() - last > 25:
            state = dict(points=points, cost=cost, best=best, audit=audit, iteration=iteration)
            if save:
                save(state)
            print(
                "PRUNE",
                sigma,
                ap,
                "remaining",
                len(points),
                "deleted",
                iteration,
                "seconds",
                round(time.perf_counter() - started, 1),
                flush=True,
            )
            last = time.perf_counter()
    return dict(
        best=best,
        audit=audit,
        initial_count=len(initial),
        final_count=len(points),
        iterations=iteration,
        seconds=time.perf_counter() - started,
    )
