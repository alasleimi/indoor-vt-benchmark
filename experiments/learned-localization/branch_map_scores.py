"""Exact scalar MPUrge-MAP dissimilarities for the calibration search."""

import numpy as np
from numba import njit

from indoor_vt.science.matching import _merge_purge_urge, _subset, _windows


@njit(cache=True)
def _pattern(wa, wb, scratch):
    width = len(wa)
    for k in range(width):
        value = wa[k] - wb[k]
        slot = k
        while slot and scratch[slot - 1] > value:
            scratch[slot] = scratch[slot - 1]
            slot -= 1
        scratch[slot] = value
    pattern = 0.0
    for k in range(1, width):
        pattern += k * (width - k) * (scratch[k] - scratch[k - 1])
    return pattern


@njit(cache=True)
def _minima(a, b, p, alpha, left, right, row_cost, col_cost, normalize=True):
    n = len(a)
    if alpha == 1.0:
        # Sorted ranges allow linear nearest-neighbor scans. Strict comparison
        # alone would get stuck on duplicate peaks. Run a lower-bound search
        # and use the first occurrence of the chosen value on ties.
        for i in range(n):
            left[i] = _nearest(b, a[i])
            row_cost[i] = abs(a[i] - b[left[i]])
            right[i] = _nearest(a, b[i])
        return
    wa, wb = _windows(a, p), _windows(b, p)
    width = 2 * p + 1
    divisor = width * (width - 1) / 2 if normalize else 1.0
    scratch = np.empty(width)
    proj_a, proj_b = np.zeros(n), np.zeros(n)
    scale = 1.0
    for i in range(n):
        left[i] = right[i] = i
        cost = alpha * abs(a[i] - b[i]) + (1 - alpha) * _pattern(wa[i], wb[i], scratch) / divisor
        row_cost[i] = col_cost[i] = cost
        for k in range(width):
            weight = 2 * k - width + 1
            proj_a[i] += weight * wa[i, k]
            proj_b[i] += weight * wb[i, k]
            scale = max(scale, abs(wa[i, k]), abs(wb[i, k]))
    # For d = wa - wb, |sum_{l<r}(d[r]-d[l])| <= sum_{l<r}|d[r]-d[l]|.
    # The signed sum separates by fingerprint. Allow for floating-point error
    # in the projections and never prune a tie for either endpoint.
    roundoff = 32 * np.finfo(np.float64).eps * width**3 * scale
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            base = alpha * abs(a[i] - b[j])
            limit = max(row_cost[i], col_cost[j])
            if base > limit:
                continue
            lower = max(0.0, abs(proj_a[i] - proj_b[j]) - roundoff)
            if base + (1 - alpha) * lower / divisor > limit:
                continue
            cost = base + (1 - alpha) * _pattern(wa[i], wb[j], scratch) / divisor
            if cost < row_cost[i] or (cost == row_cost[i] and j < left[i]):
                row_cost[i], left[i] = cost, j
            if cost < col_cost[j] or (cost == col_cost[j] and i < right[j]):
                col_cost[j], right[j] = cost, i


@njit(cache=True)
def _nearest(values, target):
    upper = np.searchsorted(values, target)
    if upper == 0:
        return 0
    if upper < len(values) and values[upper] - target < target - values[upper - 1]:
        return upper
    # Binary search by distance also covers ties caused by floating rounding.
    distance = target - values[upper - 1]
    lo, hi = 0, upper - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if target - values[mid] > distance:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _sorted_score(a, b, p, alpha, original_count):
    a, b = a.copy(), b.copy()
    n = len(a)
    left, right, order = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.int64)
    row_cost, col_cost = np.empty(n), np.empty(n)
    used_a, used_b = np.empty(n, np.bool_), np.empty(n, np.bool_)
    accepted_a, accepted_b = np.empty(n), np.empty(n)
    accepted, total = 0, 0.0
    while n:
        _minima(a[:n], b[:n], p, alpha, left, right, row_cost, col_cost)
        used_a[:n], used_b[:n] = False, False
        count = 0
        for i in range(n):
            j = left[i]
            if right[j] != i:
                continue
            used_a[i], used_b[j] = True, True
            # Stable cost ordering matches the dense matcher's original-index
            # tie break because input order is preserved after every deletion.
            slot = count
            while slot and row_cost[order[slot - 1]] > row_cost[i]:
                order[slot] = order[slot - 1]
                slot -= 1
            order[slot] = i
            count += 1
        if count == 0:
            break
        for k in range(count):
            i = order[k]
            j = left[i]
            crosses = False
            for h in range(accepted):
                if (a[i] - accepted_a[h]) * (b[j] - accepted_b[h]) < 0:
                    crosses = True
                    break
            if not crosses:
                accepted_a[accepted], accepted_b[accepted] = a[i], b[j]
                total += row_cost[i]
                accepted += 1
        na, nb = 0, 0
        for i in range(n):
            if not used_a[i]:
                a[na] = a[i]
                na += 1
            if not used_b[i]:
                b[nb] = b[i]
                nb += 1
        n = na
    return total / accepted * original_count / accepted if accepted else np.inf


@njit(cache=True)
def map_scores(query, refvalues, offsets, window, alpha):
    scores = np.full(len(offsets) - 1, np.inf)
    for k in range(len(scores)):
        a = query
        b = refvalues[offsets[k] : offsets[k + 1]]
        original_count = max(len(a), len(b))
        if not len(a) or not len(b):
            continue
        if len(a) > len(b):
            a = a[_subset(np.abs(b[:, None] - a[None, :]))]
        elif len(b) > len(a):
            b = b[_subset(np.abs(a[:, None] - b[None, :]))]
        if (
            1 <= window <= 7
            and 0 <= alpha <= 1
            and np.isfinite(a).all()
            and np.isfinite(b).all()
            and np.all(a[:-1] <= a[1:])
            and np.all(b[:-1] <= b[1:])
        ):
            scores[k] = _sorted_score(a, b, window, alpha, original_count)
        else:
            matches, _ = _merge_purge_urge(a, b, window, alpha, True, -1.0, 0.0)
            if len(matches):
                scores[k] = np.mean(matches[:, 2]) * original_count / len(matches)
    return scores
