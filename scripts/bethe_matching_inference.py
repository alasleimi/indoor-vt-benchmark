"""All-crossing partial-assignment partition, Bethe approximation.

This marginalizes association uncertainty rather than choosing the minimum-cost
matching. Sum-product messages give a Bethe partition approximation on the
bipartite monomer/dimer graph. It is exact on acyclic graphs, not on dense loops.
Objective n - T log Z_B + rho*N*K; gradients use the same partition marginals.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def logsum_excluding_rows(a):
    n, m = a.shape
    out = np.empty((n, m))
    for i in range(n):
        prefix = np.zeros(m + 1)
        suffix = np.full(m + 1, -np.inf)
        for j in range(m):
            prefix[j + 1] = np.logaddexp(prefix[j], a[i, j])
        for j in range(m - 1, -1, -1):
            suffix[j] = np.logaddexp(suffix[j + 1], a[i, j])
        for j in range(m):
            out[i, j] = np.logaddexp(prefix[j], suffix[j + 1])
    return out


@njit(cache=True)
def solve_bethe_log(w):
    n, m = w.shape
    aa = np.zeros((n, m))
    bb = np.zeros((n, m))
    ok = False
    if not n or not m:
        return np.zeros((n, m)), np.zeros(n), 0.0, True
    for step in range(10000):
        new_a = -logsum_excluding_rows(w + bb)
        new_b = -logsum_excluding_rows((w + new_a).T).T
        change = max(np.max(np.abs(new_a - aa)), np.max(np.abs(new_b - bb)))
        aa = (aa + new_a) / 2
        bb = (bb + new_b) / 2
        if change < 1e-11:
            ok = True
            break
        if step % 16 == 15 and consistent_log_beliefs(w, aa, bb):
            ok = True
            break
    logz = 0.0
    duals = np.zeros(n)
    for i in range(n):
        total = 0.0
        for j in range(m):
            total = np.logaddexp(total, w[i, j] + bb[i, j])
        duals[i] = -total
        logz += total
    for j in range(m):
        total = 0.0
        for i in range(n):
            total = np.logaddexp(total, w[i, j] + aa[i, j])
        logz += total
    p = np.empty((n, m))
    for i in range(n):
        for j in range(m):
            column_index = w[i, j] + aa[i, j] + bb[i, j]
            softplus = np.logaddexp(0.0, column_index)
            logz -= softplus
            p[i, j] = np.exp(column_index - softplus)
    return p, duals, logz, ok


@njit(cache=True)
def consistent_log_beliefs(w, aa, bb):
    """Stationary node/edge beliefs, invariant to irrelevant message gauges."""
    n, m = w.shape
    row = np.zeros(n)
    col = np.zeros(m)
    for i in range(n):
        for j in range(m):
            row[i] = np.logaddexp(row[i], w[i, j] + bb[i, j])
    for j in range(m):
        for i in range(n):
            col[j] = np.logaddexp(col[j], w[i, j] + aa[i, j])
    error = 0.0
    for i in range(n):
        for j in range(m):
            column_index = w[i, j] + aa[i, j] + bb[i, j]
            p = np.exp(column_index - np.logaddexp(0.0, column_index))
            error = max(
                error,
                abs(p - np.exp(w[i, j] + bb[i, j] - row[i])),
                abs(p - np.exp(w[i, j] + aa[i, j] - col[j])),
            )
    return error < 1e-11


@njit(cache=True)
def solve_bethe_linear(w, max_iterations=10000):
    """Same sum-product equations in ordinary space when numerically safe.

    Prefix/suffix sums keep the unmatched-state constant even when a row has
    one dominant edge. No threshold removes edges. This only changes arithmetic.
    """
    n, m = w.shape
    weights = np.exp(w)
    aa = np.ones((n, m))
    bb = np.ones((n, m))
    ok = False
    if not n or not m:
        return np.zeros((n, m)), np.zeros(n), 0.0, True
    # Reuse work buffers: allocating two arrays per node per message update
    # dominated runtime on hundreds of receivers. Arithmetic is unchanged.
    prefix = np.empty(max(n, m) + 1)
    suffix = np.empty(max(n, m) + 1)
    new_a = np.empty_like(aa)
    new_b = np.empty_like(bb)
    rownorm = np.empty(n)
    colnorm = np.empty(m)
    for step in range(max_iterations):
        for i in range(n):
            prefix[0] = 1.0
            suffix[m] = 0.0
            for j in range(m):
                prefix[j + 1] = prefix[j] + weights[i, j] * bb[i, j]
            for j in range(m - 1, -1, -1):
                suffix[j] = suffix[j + 1] + weights[i, j] * bb[i, j]
            for j in range(m):
                new_a[i, j] = 1 / (prefix[j] + suffix[j + 1])
        for j in range(m):
            prefix[0] = 1.0
            suffix[n] = 0.0
            for i in range(n):
                prefix[i + 1] = prefix[i] + weights[i, j] * new_a[i, j]
            for i in range(n - 1, -1, -1):
                suffix[i] = suffix[i + 1] + weights[i, j] * new_a[i, j]
            for i in range(n):
                new_b[i, j] = 1 / (prefix[i] + suffix[i + 1])
        change = 0.0
        # Equivalent to the log solver's half damping. Separate square roots
        # avoid underflow of products at strong but representable activities.
        for i in range(n):
            for j in range(m):
                change = max(
                    change,
                    abs(new_a[i, j] - aa[i, j]) / aa[i, j],
                    abs(new_b[i, j] - bb[i, j]) / bb[i, j],
                )
                aa[i, j] = np.sqrt(aa[i, j]) * np.sqrt(new_a[i, j])
                bb[i, j] = np.sqrt(bb[i, j]) * np.sqrt(new_b[i, j])
        if change < 1e-11:
            ok = True
            break
        if step % 16 == 15:
            for i in range(n):
                rownorm[i] = 1.0
                for j in range(m):
                    rownorm[i] += weights[i, j] * bb[i, j]
            for j in range(m):
                colnorm[j] = 1.0
                for i in range(n):
                    colnorm[j] += weights[i, j] * aa[i, j]
            error = 0.0
            for i in range(n):
                for j in range(m):
                    product = weights[i, j] * aa[i, j] * bb[i, j]
                    p = product / (1 + product)
                    error = max(
                        error,
                        abs(p - weights[i, j] * bb[i, j] / rownorm[i]),
                        abs(p - weights[i, j] * aa[i, j] / colnorm[j]),
                    )
            if error < 1e-11:
                ok = True
                break
    logz = 0.0
    duals = np.zeros(n)
    for i in range(n):
        total = np.log1p(np.sum(weights[i] * bb[i]))
        duals[i] = -total
        logz += total
    for j in range(m):
        logz += np.log1p(np.sum(weights[:, j] * aa[:, j]))
    product = weights * aa * bb
    logz -= np.log1p(product).sum()
    return product / (1 + product), duals, logz, ok


@njit(cache=True)
def solve_bethe_anderson(w):
    """Accelerate the same message fixed point; no change to the model.

    A short residual subspace proposes a Newton-like update, accepted only
    when its fixed-point residual improves on the ordinary message update.
    """
    n, m = w.shape
    if not n or not m:
        return np.zeros((n, m)), np.zeros(n), 0.0, True
    # A balanced initial message scale avoids a long, irrelevant gauge drift
    # when both sides are nearly fully matched. Fixed-point checks are unchanged.
    b = np.full((n, m), -max(0.0, np.max(w)) / 2)
    memory = 6
    xs = np.zeros((memory, n * m))
    fs = np.zeros_like(xs)
    used = 0
    ok = False
    for step in range(2000):
        a = -logsum_excluding_rows(w + b)
        g = np.ascontiguousarray(-logsum_excluding_rows((w + a).T).T)
        residual = (g - b).ravel()
        norm = np.max(np.abs(residual))
        if norm < 1e-10 or consistent_log_beliefs(w, a, b):
            ok = True
            break
        if used == memory:
            xs[:-1] = xs[1:].copy()
            fs[:-1] = fs[1:].copy()
            used -= 1
        xs[used] = b.ravel()
        fs[used] = residual
        used += 1
        other = g
        if used > 1:
            df = (fs[1:used] - fs[: used - 1]).T.copy()
            dx = (xs[1:used] - xs[: used - 1]).T.copy()
            gamma = np.linalg.lstsq(df, residual, rcond=1e-10)[0]
            trial = np.minimum((g.ravel() - (dx + df) @ gamma).reshape((n, m)), 0.0)
            ta = -logsum_excluding_rows(w + trial)
            tg = -logsum_excluding_rows((w + ta).T).T
            ga = -logsum_excluding_rows(w + g)
            gg = -logsum_excluding_rows((w + ga).T).T
            if np.max(np.abs(tg - trial)) < np.max(np.abs(gg - g)):
                other = trial
        b = other
    a = -logsum_excluding_rows(w + b)
    logz = 0.0
    duals = np.zeros(n)
    for i in range(n):
        total = 0.0
        for j in range(m):
            total = np.logaddexp(total, w[i, j] + b[i, j])
        duals[i] = -total
        logz += total
    for j in range(m):
        total = 0.0
        for i in range(n):
            total = np.logaddexp(total, w[i, j] + a[i, j])
        logz += total
    p = np.empty((n, m))
    for i in range(n):
        for j in range(m):
            column_index = w[i, j] + a[i, j] + b[i, j]
            sp = np.logaddexp(0.0, column_index)
            logz -= sp
            p[i, j] = np.exp(column_index - sp)
    return p, duals, logz, ok


@njit(cache=True)
def solve_bethe(w):
    # exp(600) and its small matrix row/column sums remain far below the
    # float64 overflow limit. Message factors are <=1, so products stay safe.
    if w.size == 0 or np.max(w) < 600.0:
        result = solve_bethe_linear(w, 512)
        if result[-1]:
            return result
    result = solve_bethe_anderson(w)
    if result[-1]:
        return result
    return solve_bethe_log(w)
