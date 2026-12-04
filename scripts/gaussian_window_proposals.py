"""Numerical Gaussian-tail pruning for insertion proposals on sorted ranges.

The cutoff follows double-precision epsilon, not a tuned range gate. Each
discarded assignment activity is at most eps/M, with M the total peak count;
the combined insertion log-likelihood omission is therefore at most eps in
exact arithmetic. The radius also exceeds sigma so the omitted derivative
tail is monotone. Full source-set acceptance is unchanged and unpruned.
"""

import numpy as np
from numba import njit, prange


@njit(cache=True)
def proposal(point, theta, xyz, values, offsets, duals, sigma, background):
    lognormal = np.log(sigma * np.sqrt(2 * np.pi) * background)
    radius = sigma * np.sqrt(
        max(
            1.0,
            2
            * (theta - lognormal + np.log(max(1, len(values))) - np.log(np.finfo(np.float64).eps)),
        )
    )
    absence = np.logaddexp(0.0, theta)
    pi = np.exp(theta - absence)
    value = 0.0
    gradient = np.zeros(4)
    for i in range(len(xyz)):
        dx = point[0] - xyz[i, 0]
        dy = point[1] - xyz[i, 1]
        dz = point[2] - xyz[i, 2]
        distance = np.sqrt(dx * dx + dy * dy + dz * dz)
        row = values[offsets[i] : offsets[i + 1]]
        first = offsets[i] + np.searchsorted(row, distance - radius)
        last = offsets[i] + np.searchsorted(row, distance + radius, side="right")
        value += absence
        gradient[3] += pi
        if first == last:
            continue
        maximum = -np.inf
        for a in range(first, last):
            e = distance - values[a]
            maximum = max(maximum, theta + duals[a] - lognormal - e * e / (2 * sigma * sigma))
        total = error = 0.0
        for a in range(first, last):
            e = distance - values[a]
            weight = np.exp(theta + duals[a] - lognormal - e * e / (2 * sigma * sigma) - maximum)
            total += weight
            error += weight * e
        logsum = maximum + np.log(total)
        normalizer = np.logaddexp(0.0, logsum)
        gamma = np.exp(logsum - normalizer)
        value -= normalizer
        gradient[3] -= gamma
        if distance > 0:
            factor = gamma * error / (total * sigma * sigma * distance)
            gradient[0] += factor * dx
            gradient[1] += factor * dy
            gradient[2] += factor * dz
    return value, gradient


@njit(cache=True, parallel=True)
def rank_pool(points, xyz, values, offsets, duals, sigma, background):
    out = np.empty(len(points))
    for j in prange(len(points)):
        out[j] = proposal(points[j], 0.0, xyz, values, offsets, duals, sigma, background)[0]
    return out
