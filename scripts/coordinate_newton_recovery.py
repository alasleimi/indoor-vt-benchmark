"""One numerical correction for a line search stalled at floating-point precision.

The objective, bounds and requested gradient tolerance remain unchanged.
Only a positive-curvature Newton step that satisfies the ORIGINAL gradient
criterion and does not increase the objective can replace a failed result.
No source/room/noise label or statistical selection criterion is consulted.
"""

from copy import copy
import numpy as np


def recover(function, result, sigma, theta_bound, gradient_tolerance=1e-7):
    audit = dict(attempted=False, accepted=False)
    if result.success or result.status != 2:
        audit["reason"] = "not_an_abnormal_line_search"
        return result, audit
    point = np.asarray(result.x, dtype=float).ravel().copy()
    assert len(point) % 4 == 0 and sigma > 0 and theta_bound > 0 and gradient_tolerance > 0
    audit["attempted"] = True
    value, gradient = function(point)
    gradient = np.asarray(gradient).ravel().copy()
    scale = np.tile([sigma, sigma, sigma, 1.0], len(point) // 4)
    audit.update(
        original_objective=float(value),
        original_scaled_gradient=float(np.max(abs(gradient * scale))),
    )
    steps = np.cbrt(np.finfo(float).eps) * np.maximum(1.0, abs(point))
    hessian = np.empty((len(point), len(point)))
    for j, step in enumerate(steps):
        plus = point.copy()
        minus = point.copy()
        plus[j] += step
        minus[j] -= step
        _, gp = function(plus)
        _, gm = function(minus)
        hessian[:, j] = (np.asarray(gp).ravel() - np.asarray(gm).ravel()) / (2 * step)
    hessian = (hessian + hessian.T) / 2
    if not np.isfinite(hessian).all():
        audit["reason"] = "nonfinite_curvature"
        function(point)
        return result, audit
    eigenvalues = np.linalg.eigvalsh(hessian)
    audit.update(minimum_curvature=float(eigenvalues[0]), maximum_curvature=float(eigenvalues[-1]))
    if eigenvalues[0] <= 0:
        audit["reason"] = "curvature_not_positive"
        function(point)
        return result, audit
    displacement = -np.linalg.solve(hessian, gradient)
    candidate = point + displacement
    if not np.isfinite(candidate).all() or np.max(abs(candidate[3::4])) > theta_bound:
        audit["reason"] = "correction_outside_bounds"
        function(point)
        return result, audit
    proposed, proposed_gradient = function(candidate)
    proposed_gradient = np.asarray(proposed_gradient).ravel().copy()
    scaled = proposed_gradient * scale
    audit.update(
        proposed_objective=float(proposed),
        proposed_scaled_gradient=float(np.max(abs(scaled))),
        maximum_displacement=float(np.max(abs(displacement))),
        predicted_decrease=float(-0.5 * gradient @ displacement),
    )
    if (
        not np.isfinite(proposed)
        or not np.isfinite(scaled).all()
        or proposed > min(float(value), float(result.fun))
        or np.max(abs(scaled)) > gradient_tolerance
    ):
        audit["reason"] = "original_objective_or_stationarity_check_failed"
        function(point)
        return result, audit
    corrected = copy(result)
    corrected.x = candidate
    corrected.fun = float(proposed)
    corrected.jac = proposed_gradient
    corrected.scaled_jac = scaled
    corrected.success = True
    corrected.status = 0
    corrected.message = "Numerical Newton correction satisfied the original gradient criterion"
    corrected.nfev = int(getattr(result, "nfev", 0)) + 2 * len(point) + 2
    corrected.njev = int(getattr(result, "njev", 0)) + 2 * len(point) + 2
    corrected.nit = int(getattr(result, "nit", 0)) + 1
    audit.update(accepted=True, reason="original_checks_satisfied")
    return corrected, audit
