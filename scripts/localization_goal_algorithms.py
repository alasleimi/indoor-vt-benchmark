"""One-to-one range likelihood localization and survey-only source-map refinement."""

import numpy as np
from scipy.optimize import linear_sum_assignment, least_squares, minimize
from scipy.special import logsumexp


def assignment(ranges, predicted, gate=np.inf):
    cost = (ranges[:, None] - predicted[None, :]) ** 2
    if np.isfinite(gate):
        # One dummy per observation; unused sources have no cost.
        matrix = np.concatenate([cost, np.full((len(ranges), len(ranges)), gate**2)], axis=1)
    else:
        matrix = cost
    i, j = linear_sum_assignment(matrix)
    valid = j < len(predicted)
    total = float(matrix[i, j].sum())
    return i[valid], j[valid], total


def range_energy(point, query, sources, sigma, gate, prior):
    value = 0.0
    gradient = np.zeros(3)
    for ap, r in query.items():
        delta = point - sources[ap]
        d = np.linalg.norm(delta, axis=1)
        i, j, cost = assignment(r, d, gate * sigma)
        value += cost / sigma**2
        unit = np.divide(delta[j], d[j, None], out=np.zeros((len(j), 3)), where=d[j, None] > 0)
        gradient += 2 * np.sum((d[j] - r[i])[:, None] * unit, axis=0) / sigma**2
    mean, precision = prior
    value += np.sum(precision * (point - mean) ** 2)
    gradient += 2 * precision * (point - mean)
    return value, gradient


def mixture_energy(point, query, sources, sigma, background, prior):
    value = 0.0
    gradient = np.zeros(3)
    for ap, r in query.items():
        delta = point - sources[ap]
        d = np.linalg.norm(delta, axis=1)
        error = d[None, :] - r[:, None]
        logits = -0.5 * (error / sigma) ** 2
        # Background odds relative to one exact source; calibrated, not a truth gate.
        extended = np.c_[logits, np.full(len(r), np.log(background))]
        norm = logsumexp(extended, axis=1)
        membership = np.exp(logits - norm[:, None])
        value -= 2 * norm.sum()
        unit = np.divide(delta, d[:, None], out=np.zeros_like(delta), where=d[:, None] > 0)
        gradient += 2 * ((membership * error).sum(axis=0) @ unit) / sigma**2
    mean, precision = prior
    value += np.sum(precision * (point - mean) ** 2)
    gradient += 2 * precision * (point - mean)
    return value, gradient


def localize(
    query,
    initial,
    sources,
    sigma,
    *,
    gate=np.inf,
    height_mean=None,
    height_var=None,
    height_weight=0.0,
    initial_weight=0.0,
    mode="assignment",
    background=0.01,
    starts=1,
    grid=None,
    posterior_temperature=0.0,
    height_bound=False,
    **unused,
):
    mean = initial.copy()
    precision = np.full(3, initial_weight / sigma**2)
    if height_weight:
        p = height_weight / height_var
        mean[2] = (precision[2] * mean[2] + p * height_mean) / (precision[2] + p)
        precision[2] += p
    prior = (mean, precision)
    objective = (
        (lambda p: range_energy(p, query, sources, sigma, gate, prior))
        if mode == "assignment"
        else (lambda p: mixture_energy(p, query, sources, sigma, background, prior))
    )
    points = [initial]
    bounds = None
    if height_bound:
        width = np.sqrt(3 * height_var)
        bounds = [(None, None), (None, None), (height_mean - width, height_mean + width)]
        points[0] = np.array([initial[0], initial[1], np.clip(initial[2], *bounds[2])])
    if grid is not None:
        costs = np.array([objective(p)[0] for p in grid])
        points.extend(grid[np.argsort(costs)[:starts]])
    if starts > 1:
        # Dimensionless offsets measured in the noise scale, not room-specific coordinates.
        points.extend(initial + sigma * np.eye(3)[i] * sign for i in range(2) for sign in [-1, 1])
    best = points[0].copy()
    best_loss = objective(best)[0]
    solutions = []
    for point in points:
        result = minimize(
            objective,
            point,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 100, "ftol": 1e-10, "gtol": 1e-6},
        )
        if np.isfinite(result.fun):
            if result.fun < best_loss:
                best, best_loss = result.x, result.fun
            if not any(np.linalg.norm(result.x - x) < 1e-5 for x, c in solutions):
                solutions.append((result.x, result.fun))
    if posterior_temperature > 0 and solutions:
        c = np.array([c for x, c in solutions])
        w = np.exp(-(c - c.min()) / (2 * posterior_temperature))
        w /= w.sum()
        best = w @ np.array([x for x, c in solutions])
    return best, best_loss


def refit_sources(survey, sources, iterations=30):
    """Coordinate descent on squared ranges, one observation per source per receiver."""
    output = {}
    history = {}
    for ap, original in sources.items():
        xyz = original.copy()
        rows = survey.channels[ap]
        previous = np.inf
        hist = []
        for step in range(iterations + 1):
            assignment_rows = [[] for _ in xyz]
            assignment_ranges = [[] for _ in xyz]
            cost = 0.0
            for i in range(len(survey.xyz)):
                a, b, c = assignment(rows[i], np.linalg.norm(xyz - survey.xyz[i], axis=1))
                cost += c
                for aa, bb in zip(a, b):
                    assignment_rows[bb].append(i)
                    assignment_ranges[bb].append(rows[i][aa])
            hist.append(cost)
            if (
                step == iterations
                or previous - cost <= 1e-9 * max(1.0, previous)
                and np.isfinite(previous)
            ):
                break
            previous = cost
            for k, point in enumerate(xyz):
                if len(assignment_rows[k]) < 4:
                    continue
                x = survey.xyz[assignment_rows[k]]
                r = np.array(assignment_ranges[k])

                def residual(v):
                    return np.linalg.norm(v - x, axis=1) - r

                def jac(v):
                    d = v - x
                    length = np.linalg.norm(d, axis=1)
                    return np.divide(
                        d, length[:, None], out=np.zeros_like(d), where=length[:, None] > 0
                    )

                result = least_squares(residual, point, jac=jac, method="lm", max_nfev=100)
                if np.isfinite(result.x).all():
                    xyz[k] = result.x
        output[ap] = xyz
        history[ap] = hist
    return output, history


def measured_count_map(survey, sources):
    """Infer cardinality from empty-survey peak counts, then prune by measured range likelihood.

    This assumption is tested as a variant. No latent source labels or counts are read.
    """
    result = {}
    audit = {}
    for ap, original in sources.items():
        rows = survey.channels[ap]
        counts, frequency = np.unique(np.diff(rows.offsets), return_counts=True)
        target = int(counts[frequency.argmax()])
        xyz = original.copy()
        steps = []
        while len(xyz) > target:
            predicted = np.linalg.norm(survey.xyz[:, None] - xyz[None, :, :], axis=-1)
            totals = []
            for drop in range(len(xyz)):
                total = sum(
                    assignment(rows[i], np.delete(predicted[i], drop))[2] for i in range(len(rows))
                )
                totals.append(total)
            chosen = int(np.argmin(totals))
            xyz = np.delete(xyz, chosen, axis=0)
            xyz = refit_sources(survey, {ap: xyz}, iterations=20)[0][ap]
            steps.append({"removed_index": chosen, "range_sse_before_refit": totals[chosen]})
        xyz, hist = refit_sources(survey, {ap: xyz}, iterations=100)
        result[ap] = xyz[ap]
        audit[ap] = {
            "observed_modal_peak_count": target,
            "initial_count": len(original),
            "steps": steps,
            "refit_history": hist[ap],
        }
    return result, audit
