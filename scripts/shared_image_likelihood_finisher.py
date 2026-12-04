"""Joint two-AP source selection under one range and image-separation objective.

Start empty. Add, relocate coordinates, and remove sources only under the same
J = J_A + J_B + partial shared-image distance cost. Per-AP range assignments
remain separate. No old finisher, post-fit repair, truth count, wall geometry,
physical AP coordinates or known noise level is supplied.
"""

from dataclasses import dataclass, asdict
import time
import numpy as np
from bernoulli_range_finisher import CalibratedBandwidthSettings, detection_prior, minimize_scaled
from coherent_range_finisher import first_return_noise
from gaussian_window_proposals import rank_pool
from likelihood_coordinate_scaling import geometry_transform, minimize_preconditioned
from matching_likelihood_batch import infer
from shared_image_range_constraint import coupling, insertion_costs
from shared_image_coordinate_scaling import information_transform, minimize_joint_scaled
from shared_image_precision import recover_terminal_precision


@dataclass(frozen=True)
class SharedImageSettings:
    model: CalibratedBandwidthSettings
    image_weight: float
    image_scale_multiplier: float


@dataclass(frozen=True)
class SharedImageReplacementSettings(SharedImageSettings):
    # Scientific search budget: calibrated, fixed across conditions. Zero
    # executes exactly the existing source-set moves with no replacement work.
    replacement_evaluations: int


@dataclass(frozen=True)
class SharedImagePrescreenSettings(SharedImageReplacementSettings):
    # Explicit scientific alternative, calibrated against the original search.
    # Its existing total budget also bounds continuous pair optimizations.
    prescreen_before_refinement: bool


class RangeModel:
    def __init__(self, xyz, rows, pool, settings, engine, ranker):
        self.xyz = xyz
        self.rows = rows
        self.pool = pool
        self.p = settings
        self.engine = engine
        self.ranker = ranker
        self.cache = {}
        self.noise = first_return_noise(xyz, rows, pool)
        resolution = np.sqrt(np.finfo(float).eps) * max(
            1.0, float(np.max(abs(xyz))), float(np.max(rows.values))
        )
        self.sigma = float(
            np.hypot(
                np.hypot(
                    settings.noise_multiplier * self.noise["sigma_m"], settings.residual_floor_m
                ),
                resolution,
            )
        )
        self.background = (
            settings.background_fraction
            * len(rows.values)
            / (len(xyz) * max(float(rows.values.max()), self.sigma))
        )
        self.opening = settings.complexity_multiplier * np.log(len(rows.values) + 1.0)
        self.bound = float(np.log1p(len(xyz) / settings.detection_pseudocount))
        self.order = np.arange(len(rows.values))
        for i in range(len(xyz)):
            lo, hi = rows.offsets[i : i + 2]
            self.order[lo:hi] = lo + np.argsort(rows.values[lo:hi])
        self.sorted_values = rows.values[self.order]

    def objective(self, parameters):
        if "parameters" in self.cache and np.array_equal(parameters, self.cache["parameters"]):
            return self.cache["value"], self.cache["gradient"]
        theta = parameters[:, 3]
        sigma = self.sigma
        activity = theta - np.log(sigma * np.sqrt(2 * np.pi) * self.background)
        details = self.engine(
            np.ascontiguousarray(parameters[:, :3]),
            self.xyz,
            self.rows.values,
            self.rows.offsets,
            sigma,
            activity,
        )
        prior, gprior = detection_prior(theta, self.p.detection_pseudocount)
        value = (
            len(self.xyz) * np.logaddexp(0.0, theta).sum()
            - details["log_partition"].sum()
            + prior.sum()
            + self.opening * len(parameters)
        )
        gradient = np.empty_like(parameters)
        gradient[:, :3] = details["range_gradient"]
        gradient[:, 3] = (
            len(self.xyz) * np.exp(-np.logaddexp(0.0, -theta)) - details["mass"].sum(0) + gprior
        )
        self.cache = dict(
            parameters=parameters.copy(), value=float(value), gradient=gradient, details=details
        )
        return float(value), gradient

    def ranking(self, parameters):
        self.objective(parameters)
        duals = self.cache["details"]["row_duals"][self.order]
        return self.ranker(
            self.pool,
            self.xyz,
            self.sorted_values,
            self.rows.offsets,
            duals,
            self.sigma,
            self.background,
        )

    def transform(self, parameters):
        self.objective(parameters)
        return geometry_transform(
            parameters,
            self.xyz,
            self.cache["details"]["mass"],
            self.sigma,
            self.p.detection_pseudocount,
        )


@recover_terminal_precision
def fit(
    xyz,
    channels,
    pools,
    settings,
    *,
    engines=None,
    proposal_backend="cpu",
    coordinate_scaling="independent",
    image_aware_ranking=False,
    progress=None,
    checkpoint=None,
    initial_state=None,
    image_constraint=None,
    reuse_deletion_terms=False,
):
    started = time.perf_counter()
    aps = tuple(sorted(channels))
    p = settings.model
    assert len(aps) == 2 and set(pools) == set(aps)
    assert settings.image_weight >= 0 and settings.image_scale_multiplier > 0
    assert p.detection_pseudocount > 0 and p.noise_multiplier > 0 and p.background_fraction > 0
    assert p.complexity_multiplier > 0 and p.proposal_refinements >= 1 and p.residual_floor_m >= 0
    assert not p.relocation and p.exact_proposals and p.fully_relaxed
    assert coordinate_scaling in ("independent", "shared_information")
    assert isinstance(reuse_deletion_terms, bool)
    records_replacements = hasattr(settings, "replacement_evaluations")
    replacement_budget = getattr(settings, "replacement_evaluations", 0)
    prescreen = getattr(settings, "prescreen_before_refinement", False)
    assert isinstance(prescreen, bool)
    assert (
        isinstance(replacement_budget, int)
        and not isinstance(replacement_budget, bool)
        and replacement_budget >= 0
    )
    assert not replacement_budget or image_constraint is None
    replacement_search = dict(budget=replacement_budget, evaluated=0, scans=[])
    # An experimental image likelihood may replace the image term, without
    # adding a reconstruction stage. Its scientific settings must be present
    # in the settings dataclass so checkpoints cannot cross objectives.
    image_coupling = coupling if image_constraint is None else image_constraint.coupling
    if image_constraint is not None:
        assert not image_aware_ranking
        image_constraint.validate_settings(settings)
    engines = engines or {ap: (lambda *args: infer(*args, backend="cpu")) for ap in aps}
    if proposal_backend == "gpu":
        from gaussian_window_proposals_cuda import GPURank

        rankers = {ap: GPURank() for ap in aps}
    elif proposal_backend == "cpu":
        rankers = {ap: rank_pool for ap in aps}
    else:
        raise ValueError(proposal_backend)
    models = {
        ap: RangeModel(xyz, channels[ap], pools[ap], p, engines[ap], rankers[ap]) for ap in aps
    }
    separation = float(
        np.linalg.norm(models[aps[0]].noise["point"] - models[aps[1]].noise["point"])
    )
    sigma_ref = float(np.hypot(*(models[ap].sigma for ap in aps)))
    image_scale = settings.image_scale_multiplier * sigma_ref
    bound = max(m.bound for m in models.values())
    tolerance = 1e-8 * max(1, sum(len(r.values) for r in channels.values()))
    params = {ap: np.empty((0, 4)) for ap in aps}
    history = []
    audit = []
    completed = 0
    previous_seconds = 0.0
    if initial_state is not None:
        assert initial_state["settings"] == asdict(settings)
        assert initial_state.get("coordinate_scaling", "independent") == coordinate_scaling
        assert initial_state.get("image_aware_ranking", False) == image_aware_ranking
        assert initial_state.get("reuse_deletion_terms", False) == reuse_deletion_terms
        params = {ap: np.asarray(initial_state["parameters"][ap]).copy() for ap in aps}
        history = list(initial_state["history"])
        audit = list(initial_state["numerical_audit"])
        completed = int(initial_state["completed_steps"])
        previous_seconds = float(initial_state["seconds"])
        if records_replacements:
            saved_search = initial_state["replacement_search"]
            assert saved_search["budget"] == replacement_budget
            assert 0 <= saved_search["evaluated"] <= replacement_budget
            replacement_search = dict(saved_search, scans=list(saved_search["scans"]))

    def image(state):
        return image_coupling(
            state[aps[0]][:, :3],
            state[aps[1]][:, :3],
            separation,
            image_scale,
            settings.image_weight,
        )

    def objective(state):
        values = {}
        gradient = {}
        for ap in aps:
            values[ap], g = models[ap].objective(state[ap])
            gradient[ap] = g.copy()
        term, ga, gb, pairs = image(state)
        gradient[aps[0]][:, :3] += ga
        gradient[aps[1]][:, :3] += gb
        return sum(values.values()) + term, gradient, pairs

    def solve(fun, start, sigma, transform=None):
        initial = np.asarray(start).copy()
        result = None
        for scaling in [transform, None] if transform is not None else [None]:
            current = initial
            limit = p.coordinate_evaluations
            for attempt in range(7):
                if scaling is None:
                    result = minimize_scaled(fun, current, sigma, maxiter=limit, theta_bound=bound)
                elif scaling.ndim == 2:
                    result = minimize_joint_scaled(fun, current, scaling, sigma, bound, limit)
                else:
                    result = minimize_preconditioned(fun, current, scaling, sigma, bound, limit)
                if result.status != 1:
                    break
                current = result.x
                limit *= 2
            if result.success or np.max(abs(result.scaled_jac), initial=0) < 1e-7:
                return result
            if result.status == 2:
                from coordinate_newton_recovery import recover

                corrected, details = recover(fun, result, sigma, bound)
                audit.append(dict(kind="newton_stationarity", **details))
                if corrected.success:
                    return corrected
            audit.append(
                dict(kind="coordinate_stop", message=str(result.message), status=int(result.status))
            )
            initial = result.x
        raise RuntimeError(("Joint source coordinate solve did not converge", result.message))

    current = objective(params)[0]
    converged = False
    for step in range(completed, p.operation_budget):
        sizes = [len(params[ap]) for ap in aps]
        split = sizes[0]
        if sum(sizes):

            def joint(flat):
                z = flat.reshape(-1, 4)
                state = {aps[0]: z[:split], aps[1]: z[split:]}
                value, g, _ = objective(state)
                return value, np.concatenate([g[ap] for ap in aps]).ravel()

            if coordinate_scaling == "shared_information":
                for ap in aps:
                    models[ap].objective(params[ap])
                transform_function = (
                    information_transform
                    if image_constraint is None
                    else image_constraint.information_transform
                )
                transform, _ = transform_function(
                    params,
                    xyz,
                    {ap: models[ap].cache["details"]["mass"] for ap in aps},
                    {ap: models[ap].sigma for ap in aps},
                    p.detection_pseudocount,
                    separation,
                    image_scale,
                    settings.image_weight,
                )
            else:
                transform = np.concatenate([models[ap].transform(params[ap]) for ap in aps])
            optimized = solve(
                joint, np.concatenate([params[ap] for ap in aps]), sigma_ref, transform
            )
            if optimized.fun > current + tolerance:
                raise AssertionError("Joint coordinate move increased J")
            z = optimized.x.reshape(-1, 4)
            params = {aps[0]: z[:split].copy(), aps[1]: z[split:].copy()}
            current = float(optimized.fun)
        # One proposal per AP after calibrated multistart. Also consider the
        # simultaneous pair as a source-set move, using exactly the same J.
        proposals = {}
        for ap in aps:
            if not len(pools[ap]):
                continue
            priority = models[ap].ranking(params[ap])
            best = np.inf
            winner = None
            if image_aware_ranking:
                other = aps[1] if ap == aps[0] else aps[0]
                priority = priority + insertion_costs(
                    pools[ap],
                    params[ap][:, :3],
                    params[other][:, :3],
                    separation,
                    image_scale,
                    settings.image_weight,
                )

            def insertion(z):
                state = dict(params)
                state[ap] = np.vstack((params[ap], z.reshape(1, 4)))
                value, g, _ = objective(state)
                return value, g[ap][-1]

            for j in np.argsort(priority, kind="stable")[: p.proposal_refinements]:
                optimized = solve(insertion, np.r_[pools[ap][j], 0.0], models[ap].sigma)
                if optimized.fun < best:
                    best = float(optimized.fun)
                    winner = optimized.x.reshape(1, 4)
            if winner is not None:
                proposals[ap] = winner
        alternatives = []
        for ap, v in proposals.items():
            trial = dict(params)
            trial[ap] = np.vstack((params[ap], v))
            alternatives.append(("add", [ap], trial))
        if len(proposals) == 2:
            alternatives.append(
                ("add_pair", list(aps), {ap: np.vstack((params[ap], proposals[ap])) for ap in aps})
            )
        best = current
        chosen = None
        for operation, detail, trial in alternatives:
            value = objective(trial)[0]
            if value < best - tolerance:
                best = value
                chosen = (operation, detail, trial)
        if chosen is None:
            # Reversibility includes removing a currently paired image pair;
            # a paired removal can help even if neither singleton removal does.
            paired = objective(params)[2]
            removals = [{ap: [k]} for ap in aps for k in range(len(params[ap]))]
            removals += [{aps[0]: [int(a)], aps[1]: [int(b)]} for a, b in paired]
            deletion_cache = None
            if reuse_deletion_terms:
                from shared_image_deletion_cache import DeletionCache

                deletion_cache = DeletionCache(models, params, aps, image)
            for removed in removals:
                if deletion_cache is None:
                    trial = {ap: np.delete(params[ap], removed.get(ap, []), axis=0) for ap in aps}
                    value = objective(trial)[0]
                else:
                    value, trial = deletion_cache(removed)
                if value < best - tolerance:
                    best = value
                    chosen = ("delete", removed, trial)
        if chosen is None and replacement_search["evaluated"] < replacement_budget:
            from shared_image_pair_moves import ranked_replacements

            search_options = (
                dict(prescreen_limit=replacement_budget - replacement_search["evaluated"])
                if prescreen
                else {}
            )
            moves, scan = ranked_replacements(
                models,
                params,
                aps,
                image,
                sigma_ref,
                solve,
                "cuda" if proposal_backend == "gpu" else "cpu",
                **search_options,
            )
            scan.update(evaluations=[], chosen_pair=None)
            for rank, move in enumerate(moves, 1):
                if replacement_search["evaluated"] >= replacement_budget:
                    break
                value = objective(move["parameters"])[0]
                replacement_search["evaluated"] += 1
                scan["evaluations"].append(
                    dict(
                        rank=rank,
                        pair=move["pair"],
                        approximate_change=move["approximate_change"],
                        objective_change=float(value - current),
                    )
                )
                if value < best - tolerance:
                    best = value
                    scan["chosen_pair"] = move["pair"]
                    chosen = (
                        "replace_pair",
                        dict(pair=move["pair"], approximate_change=move["approximate_change"]),
                        move["parameters"],
                    )
            replacement_search["scans"].append(scan)
        if chosen is None:
            converged = True
            break
        operation, detail, params = chosen
        current = float(best)
        history.append(
            dict(
                operation=operation,
                detail=detail,
                counts={ap: len(params[ap]) for ap in aps},
                objective=current,
            )
        )
        elapsed = previous_seconds + time.perf_counter() - started
        if progress:
            progress(dict(step=step, **history[-1], seconds=elapsed))
        if checkpoint:
            state = dict(
                parameters=params,
                settings=asdict(settings),
                history=history,
                numerical_audit=audit,
                completed_steps=step + 1,
                seconds=elapsed,
                coordinate_scaling=coordinate_scaling,
                image_aware_ranking=image_aware_ranking,
            )
            if records_replacements:
                state["replacement_search"] = replacement_search
            if reuse_deletion_terms:
                state["reuse_deletion_terms"] = True
            checkpoint(state)
    checked = objective(params)[0]
    if abs(checked - current) > tolerance:
        raise AssertionError("Joint terminal objective differs")
    result = dict(
        xyz={ap: params[ap][:, :3] for ap in aps},
        parameters=params,
        settings=asdict(settings),
        objective=checked,
        converged=converged,
        history=history,
        numerical_audit=audit,
        noise={ap: models[ap].noise for ap in aps},
        sigma_m={ap: models[ap].sigma for ap in aps},
        background_intensity={ap: models[ap].background for ap in aps},
        opening_penalty={ap: models[ap].opening for ap in aps},
        separation_m=separation,
        image_scale_m=image_scale,
        seconds=previous_seconds + time.perf_counter() - started,
        proposal_backend=proposal_backend,
        coordinate_scaling=coordinate_scaling,
        image_aware_ranking=image_aware_ranking,
    )
    if records_replacements:
        result["replacement_search"] = dict(
            replacement_search,
            remaining=replacement_budget - replacement_search["evaluated"],
            budget_exhausted=replacement_search["evaluated"] == replacement_budget,
        )
    if reuse_deletion_terms:
        result["reuse_deletion_terms"] = True
    return result
