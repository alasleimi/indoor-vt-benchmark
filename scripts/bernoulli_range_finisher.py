"""Select and locate sources using one normalized range-set likelihood.

Unknowns are source positions v_k, scalar detection fractions pi_k, and count K.
J = negative_log_likelihood + complexity_multiplier*log(M+1)*K.
M is the observed peak count. At most one peak per receiver per source, and
at most one source per observed peak. Assignment uncertainty is integrated
using the Bethe variational approximation, not followed by a second finisher.

The opening proposal uses current unmatched-peak probabilities. Every accepted
addition, removal and coordinate/detection-rate update is checked against J.
Intermediate numerical coordinate work is interleaved with source proposals;
the returned solution must pass the terminal coordinate/source checks.
"""

from dataclasses import dataclass, asdict
import time
import numpy as np
from numba import njit, prange
from scipy.optimize import minimize
from scipy.special import betaln
from coherent_range_finisher import first_return_noise
from matching_likelihood_batch import infer


@dataclass(frozen=True)
class BernoulliSettings:
    noise_multiplier: float = 1.0
    background_fraction: float = 0.05
    complexity_multiplier: float = 2.0
    proposal_refinements: int = 4
    coordinate_evaluations: int = 100
    operation_budget: int = 300


@dataclass(frozen=True)
class RelocationSettings(BernoulliSettings):
    relocation: bool = True


@dataclass(frozen=True)
class SourceSearchSettings(BernoulliSettings):
    relocation: bool = False
    exact_proposals: bool = True


@dataclass(frozen=True)
class ConvergedSearchSettings(SourceSearchSettings):
    fully_relaxed: bool = True


@dataclass(frozen=True)
class DetectionPriorSettings(ConvergedSearchSettings):
    detection_pseudocount: float = 1.0


@dataclass(frozen=True)
class CalibratedBandwidthSettings(DetectionPriorSettings):
    # Explicit scientific calibration parameter, not a numerical safeguard.
    # It changes the residual model at every condition and must be frozen
    # before evaluation. Zero recovers the existing model exactly.
    residual_floor_m: float = 0.0


@dataclass(frozen=True)
class BoundedRelocationSettings(CalibratedBandwidthSettings):
    # Explicit search hyperparameter. Calibration compares several budgets;
    # existing configurations without this field still examine all sources.
    relocation: bool = True
    relocation_trials: int = 1


def detection_prior(theta, pseudocount):
    """Negative log Beta(1+kappa,1+kappa) density, parameterized by logits.

    kappa is an explicit calibration parameter. With known assignments, a
    source seen n times in N receivers has MAP pi=(n+kappa)/(N+2*kappa).
    This is a prior on pi, not on its arbitrary logit parameterization.
    """
    theta = np.asarray(theta)
    value = pseudocount * (2 * np.logaddexp(0.0, theta) - theta) + betaln(
        1 + pseudocount, 1 + pseudocount
    )
    gradient = pseudocount * (2 * np.exp(-np.logaddexp(0.0, -theta)) - 1.0)
    return value, gradient


@njit(cache=True)
def proposal(point, theta, xyz, values, offsets, duals, sigma, background):
    """Conditional insertion likelihood; used to PROPOSE, not accept a source.

    S_i(v)=sum_a q_ia * Normal(r_ia;||v-x_i||,sigma^2)/b,
    where q_ia is the current probability that peak a is unmatched.
    The conditional log likelihood change is
    -sum_i log[(1-pi)+pi*S_i(v)], pi=sigmoid(theta).
    It is exact with exact old matching marginals; Bethe cavity probabilities
    make it a proposal approximation. Acceptance recomputes the full objective.
    """
    value = 0.0
    gradient = np.zeros(4)
    pi = np.exp(-np.logaddexp(0.0, -theta))
    absence = np.logaddexp(0.0, theta)
    lognormal = np.log(sigma * np.sqrt(2 * np.pi) * background)
    for i in range(len(xyz)):
        dx = point[0] - xyz[i, 0]
        dy = point[1] - xyz[i, 1]
        dz = point[2] - xyz[i, 2]
        distance = np.sqrt(dx * dx + dy * dy + dz * dz)
        if offsets[i] == offsets[i + 1]:
            value += absence
            gradient[3] += pi
            continue
        maximum = -np.inf
        for a in range(offsets[i], offsets[i + 1]):
            e = distance - values[a]
            maximum = max(maximum, duals[a] - e * e / (2 * sigma * sigma) - lognormal)
        total = 0.0
        error = 0.0
        for a in range(offsets[i], offsets[i + 1]):
            e = distance - values[a]
            weight = np.exp(duals[a] - e * e / (2 * sigma * sigma) - lognormal - maximum)
            total += weight
            error += weight * e
        logsum = maximum + np.log(total)
        gamma = np.exp(-np.logaddexp(0.0, -theta - logsum))
        value += absence - np.logaddexp(0.0, theta + logsum)
        gradient[3] += pi - gamma
        if distance > 0:
            factor = gamma * error / (total * sigma * sigma * distance)
            gradient[0] += factor * dx
            gradient[1] += factor * dy
            gradient[2] += factor * dz
    return value, gradient


@njit(cache=True, parallel=True)
def rank_pool(points, xyz, values, offsets, duals, sigma, background):
    result = np.empty(len(points))
    for j in prange(len(points)):
        result[j] = proposal(points[j], 0.0, xyz, values, offsets, duals, sigma, background)[0]
    return result


def minimize_scaled(function, start, sigma, *, maxiter, maxcor=100, theta_bound=None):
    """Optimize coordinate displacements in noise units; detection logits in 1.

    This invertible change of variables leaves the likelihood unchanged and
    prevents near-zero range noise from producing a badly scaled line search.
    The origin is the current position, so small displacements are represented
    without subtracting two large standardized coordinates.
    """
    shape = np.asarray(start).shape
    origin = np.asarray(start, dtype=float).reshape(-1, 4).copy()
    initial = origin.copy()
    initial[:, :3] = 0.0
    origin[:, 3] = 0.0
    scale = np.tile([sigma, sigma, sigma, 1.0], len(origin))

    def transformed(z):
        value, gradient = function((origin.ravel() + z * scale).reshape(shape))
        return value, np.asarray(gradient).ravel() * scale

    bounds = (
        None
        if theta_bound is None
        else [(None, None), (None, None), (None, None), (-theta_bound, theta_bound)] * len(origin)
    )
    result = minimize(
        transformed,
        initial.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(maxiter=maxiter, maxcor=maxcor, ftol=1e-11, gtol=1e-7, maxls=40),
    )
    result.scaled_jac = result.jac.copy()
    result.x = origin.ravel() + result.x * scale
    result.jac = result.jac / scale
    return result


def fit(
    xyz,
    rows,
    candidates,
    settings=BernoulliSettings(),
    *,
    progress=None,
    initial_state=None,
    checkpoint=None,
    inference_function=None,
    coordinate_scaling="isotropic",
    proposal_backend="dense",
):
    begin = time.perf_counter()
    p = settings
    M = len(rows.values)
    assert p.noise_multiplier > 0 and p.background_fraction > 0 and p.complexity_multiplier > 0
    assert p.proposal_refinements >= 1 and p.coordinate_evaluations >= 1
    if hasattr(p, "relocation_trials"):
        assert p.relocation and isinstance(p.relocation_trials, int) and p.relocation_trials >= 1
    residual_floor = float(getattr(p, "residual_floor_m", 0.0))
    assert np.isfinite(residual_floor) and residual_floor >= 0
    assert coordinate_scaling in ("isotropic", "geometry")
    assert proposal_backend in ("dense", "gaussian_window", "gpu_window")
    proposal_function, rank_function = proposal, rank_pool
    proposal_order = np.arange(M)
    if proposal_backend in ("gaussian_window", "gpu_window"):
        from gaussian_window_proposals import (
            proposal as proposal_function,
            rank_pool as rank_function,
        )

        if proposal_backend == "gpu_window":
            from gaussian_window_proposals_cuda import GPURank

            rank_function = GPURank()
        for i in range(len(xyz)):
            first, last = rows.offsets[i : i + 2]
            proposal_order[first:last] = first + np.argsort(rows.values[first:last])
    proposal_values = (
        rows.values[proposal_order]
        if proposal_backend in ("gaussian_window", "gpu_window")
        else rows.values
    )
    pseudocount = getattr(p, "detection_pseudocount", 0.0)
    assert pseudocount >= 0
    if not M or not len(candidates):
        return dict(
            xyz=np.empty((0, 3)),
            visibility=np.empty(0),
            converged=True,
            seconds=time.perf_counter() - begin,
            settings=asdict(p),
            history=[],
            objective=0.0,
            status="no_observations_or_candidates",
        )
    noise = first_return_noise(xyz, rows, candidates)
    resolution = np.sqrt(np.finfo(float).eps) * max(
        1.0, float(np.max(abs(xyz))), float(np.max(rows.values))
    )
    sigma = float(
        np.hypot(np.hypot(p.noise_multiplier * noise["sigma_m"], residual_floor), resolution)
    )
    span = max(float(rows.values.max()), sigma)
    background = p.background_fraction * M / (len(xyz) * span)
    opening = p.complexity_multiplier * np.log(M + 1.0)
    tolerance = 1e-8 * max(1, M)
    params = np.empty((0, 4))
    current = 0.0
    history = []
    numerics = []
    converged = False
    completed = 0
    previous_seconds = 0.0
    # For every source, assignment mass lies in [0,N]. Its logit derivative is
    # (N+2*kappa)*sigmoid(theta)-mass-kappa. Consequently all minima are inside
    # +/-log((N+kappa)/kappa). This objective-implied bound is not a clipped
    # probability model or an empirical numerical threshold.
    theta_bound = np.log1p(len(xyz) / pseudocount) if pseudocount else None
    if initial_state is not None:
        assert initial_state["settings"] == asdict(p)
        params = np.asarray(initial_state["parameters"]).copy()
        current = float(initial_state["objective"])
        history = list(initial_state["history"])
        numerics = list(initial_state["numerical_audit"])
        completed = int(initial_state["completed_steps"])
        previous_seconds = float(initial_state["seconds"])
    cache = {}
    evaluate = infer if inference_function is None else inference_function

    def model(flat):
        if "flat" in cache and np.array_equal(flat, cache["flat"]):
            return cache["value"], cache["gradient"]
        par = flat.reshape((-1, 4))
        theta = par[:, 3]
        activity = theta - np.log(sigma * np.sqrt(2 * np.pi) * background)
        result = evaluate(
            np.ascontiguousarray(par[:, :3]), xyz, rows.values, rows.offsets, sigma, activity
        )
        value = len(xyz) * np.logaddexp(0.0, theta).sum() - result["log_partition"].sum()
        g = np.empty_like(par)
        g[:, :3] = result["range_gradient"]
        g[:, 3] = len(xyz) * np.exp(-np.logaddexp(0.0, -theta)) - result["mass"].sum(0)
        if pseudocount:
            prior, prior_gradient = detection_prior(theta, pseudocount)
            value += prior.sum()
            g[:, 3] += prior_gradient
        cache.update(flat=flat.copy(), value=float(value), gradient=g.ravel(), details=result)
        return float(value), g.ravel()

    def conditional(flat, *args):
        value, gradient = proposal_function(flat[:3], flat[3], *args)
        if pseudocount:
            prior, prior_gradient = detection_prior(flat[3], pseudocount)
            value += prior
            gradient[3] += prior_gradient
        return value, gradient

    def propose(existing, step):
        value, _ = model(existing.ravel())
        duals = cache["details"]["row_duals"]
        arguments = (xyz, proposal_values, rows.offsets, duals[proposal_order], sigma, background)
        priority = rank_function(candidates, *arguments)
        winner = None
        winner_value = np.inf

        def exact_conditional(z):
            value, gradient = model(np.vstack((existing, z)).ravel())
            return value, gradient[-4:]

        local_objective = (
            exact_conditional
            if getattr(p, "exact_proposals", False)
            else lambda z: conditional(z, *arguments)
        )
        for j in np.argsort(priority, kind="stable")[: p.proposal_refinements]:
            start = np.r_[candidates[j], 0.0]
            limit = p.coordinate_evaluations
            for attempt in range(6):
                result = minimize_scaled(
                    local_objective, start, sigma, maxiter=limit, maxcor=20, theta_bound=theta_bound
                )
                if result.status != 1:
                    break
                start = result.x
                limit *= 2
            if result.status == 1:
                raise RuntimeError("Insertion proposal exceeded numerical limit")
            if not result.success:
                numerics.append(dict(step=step, kind="proposal_stop", message=str(result.message)))
            trial = np.vstack((existing, result.x))
            proposed = model(trial.ravel())[0] + opening * len(trial)
            if proposed < winner_value:
                winner_value = proposed
                winner = trial
        return winner, winner_value

    for step in range(completed, p.operation_budget):
        coordinate_complete = True
        if len(params):
            coordinate_transform = None
            if coordinate_scaling == "geometry":
                from likelihood_coordinate_scaling import (
                    geometry_transform,
                    minimize_preconditioned,
                )

                model(params.ravel())
                coordinate_transform = geometry_transform(
                    params, xyz, cache["details"]["mass"], sigma, pseudocount
                )

            def solve_coordinates(start, limit):
                if coordinate_transform is not None:
                    return minimize_preconditioned(
                        model, start, coordinate_transform, sigma, theta_bound, limit
                    )
                return minimize_scaled(model, start, sigma, maxiter=limit, theta_bound=theta_bound)

            optimized = solve_coordinates(params.ravel(), p.coordinate_evaluations)
            if getattr(p, "fully_relaxed", False):
                # A source-count decision must not depend on an arbitrary
                # coordinate block length. Converge the current source set
                # before testing a different set. Maxiter is now a numerical
                # work chunk, with an explicit failure if retries are spent.
                limit = p.coordinate_evaluations
                for attempt in range(6):
                    if optimized.status != 1:
                        break
                    numerics.append(dict(step=step, kind="coordinate_retry", limit=limit))
                    limit *= 2
                    optimized = solve_coordinates(optimized.x, limit)
                if optimized.status == 1:
                    raise RuntimeError(
                        "Current source set did not converge before source-count decision"
                    )
            if (
                coordinate_transform is None
                and not optimized.success
                and optimized.status != 1
                and np.max(abs(optimized.scaled_jac)) >= 1e-7
            ):
                # This branch previously rejected the fit. Retry that same
                # objective in information-scaled coordinates; do not change
                # any already-successful solve or relax convergence checks.
                from likelihood_coordinate_scaling import (
                    geometry_transform,
                    minimize_preconditioned,
                )

                retry_start = optimized.x.copy()
                prior_stop = dict(
                    step=step,
                    kind="coordinate_scaling_retry",
                    status=int(optimized.status),
                    message=str(optimized.message),
                    objective=float(optimized.fun),
                    scaled_gradient=float(np.max(abs(optimized.scaled_jac))),
                )
                model(retry_start)
                coordinate_transform = geometry_transform(
                    retry_start.reshape(-1, 4), xyz, cache["details"]["mass"], sigma, pseudocount
                )
                limit = p.coordinate_evaluations
                optimized = solve_coordinates(retry_start, limit)
                for attempt in range(6):
                    if optimized.status != 1:
                        break
                    limit *= 2
                    optimized = solve_coordinates(optimized.x, limit)
                prior_stop.update(
                    retry_success=bool(optimized.success),
                    retry_status=int(optimized.status),
                    retry_objective=float(optimized.fun),
                    retry_scaled_gradient=float(np.max(abs(optimized.scaled_jac))),
                )
                numerics.append(prior_stop)
                if optimized.status == 1:
                    raise RuntimeError("Rescaled coordinate solve exceeded numerical limit")
            elif (
                coordinate_transform is not None
                and not optimized.success
                and optimized.status != 1
                and np.max(abs(optimized.scaled_jac)) >= 1e-7
            ):
                # The information scaling can itself be numerically awkward
                # near exact ranges. Retry the very same objective in the
                # original noise-scaled coordinates, with unchanged tolerances.
                # This handles failure only; successful solves are untouched.
                retry_start = optimized.x.copy()
                prior_stop = dict(
                    step=step,
                    kind="coordinate_scaling_retry",
                    from_scaling="geometry",
                    to_scaling="isotropic",
                    status=int(optimized.status),
                    message=str(optimized.message),
                    objective=float(optimized.fun),
                    scaled_gradient=float(np.max(abs(optimized.scaled_jac))),
                )
                coordinate_transform = None
                limit = p.coordinate_evaluations
                optimized = solve_coordinates(retry_start, limit)
                for attempt in range(6):
                    if optimized.status != 1:
                        break
                    limit *= 2
                    optimized = solve_coordinates(optimized.x, limit)
                prior_stop.update(
                    retry_success=bool(optimized.success),
                    retry_status=int(optimized.status),
                    retry_objective=float(optimized.fun),
                    retry_scaled_gradient=float(np.max(abs(optimized.scaled_jac))),
                )
                numerics.append(prior_stop)
                if optimized.status == 1:
                    raise RuntimeError("Noise-scaled coordinate solve exceeded numerical limit")
            if (
                not optimized.success
                and optimized.status != 1
                and np.max(abs(optimized.scaled_jac)) >= 1e-7
                and callable(getattr(evaluate, "reference", None))
            ):
                # Near a coordinate minimum, different floating-point reduction
                # orders can make a line search fail even with strict beliefs.
                # Retry the identical objective with checked CPU reductions.
                # Successful fits never enter this branch; no convergence
                # tolerance is weakened and persistent failures remain errors.
                accelerated = evaluate
                retry_start = optimized.x.copy()
                prior_stop = dict(
                    step=step,
                    kind="coordinate_reference_retry",
                    backend="cpu",
                    status=int(optimized.status),
                    message=str(optimized.message),
                    objective=float(optimized.fun),
                    scaled_gradient=float(np.max(abs(optimized.scaled_jac))),
                )
                try:
                    evaluate = accelerated.reference
                    cache.clear()
                    limit = p.coordinate_evaluations
                    optimized = solve_coordinates(retry_start, limit)
                    for attempt in range(6):
                        if optimized.status != 1:
                            break
                        limit *= 2
                        optimized = solve_coordinates(optimized.x, limit)
                    prior_stop.update(
                        retry_success=bool(optimized.success),
                        retry_status=int(optimized.status),
                        retry_objective=float(optimized.fun),
                        retry_scaled_gradient=float(np.max(abs(optimized.scaled_jac))),
                    )
                finally:
                    evaluate = accelerated
                    cache.clear()
                # Count decisions use the requested backend, recomputed after
                # the retry. Never reuse a CPU gradient cached under GPU state.
                reference_value = float(optimized.fun)
                optimized.fun, optimized.jac = model(optimized.x)
                optimized.scaled_jac = optimized.jac * np.tile(
                    [sigma, sigma, sigma, 1.0], len(params)
                )
                prior_stop["backend_objective_difference"] = float(optimized.fun - reference_value)
                numerics.append(prior_stop)
                if abs(optimized.fun - reference_value) > tolerance:
                    raise RuntimeError("CPU/GPU objective disagreement after coordinate retry")
                if optimized.status == 1:
                    raise RuntimeError("Reference coordinate solve exceeded numerical limit")
                if not prior_stop["retry_success"] and prior_stop["retry_scaled_gradient"] >= 1e-7:
                    error = RuntimeError(("Coordinate solve failed", optimized.message))
                    error.parameters = optimized.x.reshape(-1, 4).copy()
                    error.optimization = optimized
                    raise error
            new = float(optimized.fun) + opening * len(params)
            if new > current + tolerance:
                raise AssertionError(
                    ("Coordinate update increased likelihood objective", current, new)
                )
            params = optimized.x.reshape((-1, 4))
            current = new
            coordinate_complete = (
                bool(optimized.success) or np.max(abs(optimized.scaled_jac)) < 1e-7
            )
            if not optimized.success:
                numerics.append(
                    dict(
                        step=step,
                        kind="coordinate_block_stop",
                        status=int(optimized.status),
                        message=str(optimized.message),
                    )
                )
                if optimized.status != 1 and not coordinate_complete:
                    error = RuntimeError(("Coordinate solve failed", optimized.message))
                    error.parameters = params.copy()
                    error.optimization = optimized
                    raise error
        winner, winner_value = propose(params, step)
        if winner is not None and winner_value < current - tolerance:
            params = winner
            current = winner_value
            history.append(dict(operation="add", count=len(params), objective=current))
        elif not coordinate_complete:
            # Continue the same numerical coordinate solve; it was deliberately
            # interleaved with proposals, not silently accepted at its limit.
            history.append(dict(operation="coordinate", count=len(params), objective=current))
        else:
            best = current
            remove = None
            deletion_costs = []
            for j in range(len(params)):
                trial = np.delete(params, j, axis=0)
                value = model(trial.ravel())[0] + opening * len(trial)
                deletion_costs.append(value)
                if value < best - tolerance:
                    best = value
                    remove = j
            if remove is not None:
                params = np.delete(params, remove, axis=0)
                current = best
                history.append(dict(operation="delete", count=len(params), objective=current))
            else:
                relocated = False
                if getattr(p, "relocation", False):
                    # A coordinate restart can cross an association barrier
                    # without temporarily charging for an additional source.
                    # Try the least costly removals first; every replacement
                    # is accepted by exactly the same J as all other moves.
                    exchange_order = np.argsort(deletion_costs, kind="stable")
                    if hasattr(p, "relocation_trials"):
                        exchange_order = exchange_order[: p.relocation_trials]
                    for j in exchange_order:
                        winner, winner_value = propose(np.delete(params, int(j), axis=0), step)
                        numerics.append(
                            dict(
                                step=step,
                                kind="source_exchange_trial",
                                source=int(j),
                                objective=float(winner_value),
                                current_objective=float(current),
                            )
                        )
                        if winner is not None and winner_value < current - tolerance:
                            assert len(winner) == len(params)
                            params = winner
                            current = winner_value
                            relocated = True
                            history.append(
                                dict(
                                    operation="relocate",
                                    source=int(j),
                                    count=len(params),
                                    objective=current,
                                )
                            )
                            break
                if not relocated:
                    converged = True
                    break
        if progress:
            progress(
                dict(
                    step=step,
                    count=len(params),
                    objective=current,
                    seconds=time.perf_counter() - begin,
                )
            )
        if checkpoint:
            checkpoint(
                dict(
                    parameters=params,
                    objective=current,
                    history=history,
                    numerical_audit=numerics,
                    completed_steps=step + 1,
                    seconds=previous_seconds + time.perf_counter() - begin,
                    settings=asdict(p),
                )
            )
    return dict(
        xyz=params[:, :3],
        visibility=np.exp(-np.logaddexp(0.0, -params[:, 3])),
        parameters=params,
        objective=current,
        noise=noise,
        sigma_m=sigma,
        background_intensity=background,
        opening_penalty=opening,
        converged=converged,
        seconds=previous_seconds + time.perf_counter() - begin,
        history=history,
        numerical_audit=numerics,
        detection_logit_bound=theta_bound,
        coordinate_scaling=coordinate_scaling,
        proposal_backend=proposal_backend,
        settings=asdict(p),
    )
