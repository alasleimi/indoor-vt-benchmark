"""Assignment-only SMART-LEA controls on frozen VT maps and initial positions.

Experimental code: no production matcher, viewer or cached result is changed.
"""

import time
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize, least_squares
from indoor_vt.science.estimation import Multilateration3D
from indoor_vt.execution.presets import smart_lea


def assign(query, sources, point, cutoff_m=None, matcher=None):
    """Exact squared-range assignment within each AP, or the original matcher.

    cutoff_m=None forces maximum cardinality. Otherwise every observed peak can
    choose a dummy with cost cutoff_m**2; unused sources cost zero.
    """
    anchors, measured, identifiers = [], [], []
    loss, count = 0.0, 0
    for ap, vt in sources.items():
        q = np.asarray(query.get(ap, []), dtype=float)
        predicted = np.linalg.norm(vt - point, axis=1)
        count += len(q)
        if matcher is not None:
            pairs = matcher.match_array(q, predicted)[:, :2].astype(int)
        elif not len(q) or not len(vt):
            pairs = np.empty((0, 2), dtype=int)
        else:
            cost = (q[:, None] - predicted[None]) ** 2
            if cutoff_m is not None:
                assert cutoff_m > 0
                cost = np.column_stack((cost, np.full((len(q), len(q)), cutoff_m**2)))
            a, b = linear_sum_assignment(cost)
            pairs = np.column_stack((a[b < len(vt)], b[b < len(vt)]))
        for a, k in pairs:
            anchors.append(vt[k])
            measured.append(q[a])
            identifiers.append((ap, int(a), int(k)))
            loss += (q[a] - predicted[k]) ** 2
        if cutoff_m is not None:
            loss += cutoff_m**2 * (len(q) - len(pairs))
    return (
        np.asarray(anchors, float).reshape(-1, 3),
        np.asarray(measured),
        tuple(identifiers),
        float(loss),
        count,
    )


def geometry_ok(anchors):
    return len(anchors) >= 4 and np.linalg.matrix_rank(anchors - anchors.mean(0)) >= 3


def profiled_objective(point, query, sources, cutoff_m, *, initial=None, displacement_penalty=0.0):
    """min_M E(point,M), with its gradient away from assignment-change ties."""
    anchors, measured, ids, total, count = assign(query, sources, point, cutoff_m)
    delta = point - anchors
    length = np.linalg.norm(delta, axis=1)
    direction = np.divide(
        delta, length[:, None], out=np.zeros_like(delta), where=length[:, None] > 0
    )
    grad = 2 * np.sum((length - measured)[:, None] * direction, axis=0)
    if displacement_penalty:
        assert initial is not None and displacement_penalty > 0
        movement = point - initial
        total += displacement_penalty * float(movement @ movement)
        grad += 2 * displacement_penalty * movement
    # Constant division by observed peak count changes neither assignments nor
    # the minimizer; it makes the numerical gradient tolerance count-independent.
    denominator = max(count, 1)
    return total / denominator, grad / denominator


def fixed_assignment_residual(point, anchors, measured, initial, mu):
    """Range residuals plus sqrt(mu)*(point-original_start), with exact Jacobian.

    Squaring and summing these residuals gives the raw summed range objective
    plus mu*||point-original_start||^2, without multiplying the prior by count.
    """
    delta = point - anchors
    length = np.linalg.norm(delta, axis=1)
    direction = np.divide(
        delta, length[:, None], out=np.zeros_like(delta), where=length[:, None] > 0
    )
    root = np.sqrt(mu)
    return (
        np.concatenate((length - measured, root * (point - initial))),
        np.vstack((direction, root * np.eye(3))),
    )


def penalized_position_update(anchors, measured, point, original, mu):
    if not geometry_ok(anchors):
        return None, dict(status="insufficient_3d_geometry")

    def fun(x):
        return fixed_assignment_residual(x, anchors, measured, original, mu)

    result = least_squares(
        lambda x: fun(x)[0],
        point,
        jac=lambda x: fun(x)[1],
        method="lm",
        loss="linear",
        max_nfev=100,
    )
    valid = bool(result.success and np.isfinite(result.x).all())
    return (
        result.x if valid else None,
        dict(status="ok" if valid else "solver_failure", evaluations=result.nfev),
    )


def predict(query, sources, initial, spec):
    begin = time.perf_counter()
    initial = np.asarray(initial, float)
    point = initial.copy()
    cutoff = spec.get("cutoff_m")
    mu = float(spec.get("displacement_penalty", 0.0))
    assert np.isfinite(mu) and mu >= 0
    assert not mu or spec["mode"] in ("joint_position", "alternating")
    matcher = (
        smart_lea(spec["mpurge"], unify=spec["mpurge"]["unify"]).matcher
        if spec["mode"] == "mpurge"
        else None
    )
    anchors, measured, ids, before, count = assign(query, sources, point, cutoff, matcher)
    history, assignments = [before], [ids]
    status, solver_success, iterations, evaluations = "ok", True, 0, 0

    if spec["mode"] == "joint_position":
        # x=initial+delta: a single three-dimensional displacement shared by all
        # peaks/APs. Optional mu penalizes squared displacement from this fixed
        # initial position; it is not recentered during optimization.
        if not geometry_ok(anchors):
            status, solver_success = "fallback_insufficient_3d_geometry", False
        else:

            def fun(delta):
                return profiled_objective(
                    initial + delta,
                    query,
                    sources,
                    cutoff,
                    initial=initial,
                    displacement_penalty=mu,
                )

            result = minimize(
                fun, np.zeros(3), jac=True, method="BFGS", options=dict(gtol=1e-7, maxiter=100)
            )
            candidate = initial + result.x
            after = assign(query, sources, candidate, cutoff)
            after_total = after[3] + mu * float(result.x @ result.x)
            solver_success = bool(result.success)
            iterations, evaluations = int(result.nit), int(result.nfev)
            # A nonsmooth assignment boundary can report precision loss even
            # after a valid decrease. Keep such points and record the status.
            if (
                np.isfinite(candidate).all()
                and geometry_ok(after[0])
                and after_total <= before + 1e-10 * max(1.0, before)
            ):
                point = candidate
                status = "ok" if result.success else "objective_decreased_solver_warning"
            else:
                status = "fallback_invalid_or_nonimproving"
            movement = point - initial
            history.append(
                assign(query, sources, point, cutoff)[3] + mu * float(movement @ movement)
            )
            assignments.append(assign(query, sources, point, cutoff)[2])
    else:
        estimator = Multilateration3D()
        for i in range(spec["iterations"]):
            anchors, measured, ids, total, _ = assign(query, sources, point, cutoff, matcher)
            total += mu * float(np.sum((point - initial) ** 2))
            if mu:
                updated, detail = penalized_position_update(anchors, measured, point, initial, mu)
            else:
                updated, detail = estimator.fit(anchors, measured, initial=point)
            iterations += 1
            evaluations += int(detail.get("evaluations", 0))
            if updated is None:
                point = initial.copy()  # Exact production SMART-LEA fallback.
                status, solver_success = "fallback_" + detail["status"], False
                break
            point = updated
            after = assign(query, sources, point, cutoff, matcher)
            after_total = after[3] + mu * float(np.sum((point - initial) ** 2))
            history.append(after_total)
            assignments.append(after[2])
            if matcher is None:
                assert after_total <= total + 1e-8 * max(1.0, total), (
                    "Assignment objective increased"
                )
            if spec.get("until_stable") and after[2] == ids:
                break

    final = assign(query, sources, point, cutoff, matcher)
    squared_movement = float(np.sum((point - initial) ** 2))
    return dict(
        xyz=point,
        status=status,
        solver_success=solver_success,
        iterations=iterations,
        evaluations=evaluations,
        matches=len(final[2]),
        observed=count,
        objective=final[3] + mu * squared_movement,
        assignment_objective=final[3],
        displacement_cost=mu * squared_movement,
        squared_displacement_m2=squared_movement,
        initial_objective=before,
        history=history,
        assignment_changes=sum(a != b for a, b in zip(assignments, assignments[1:])),
        seconds=time.perf_counter() - begin,
    )
