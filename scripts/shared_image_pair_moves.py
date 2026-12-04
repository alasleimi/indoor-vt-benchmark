"""Rank paired replacement moves for the existing source-set optimizer.

No source set is accepted here. The caller retains the single authoritative
objective and its full-evaluation budget. One source per AP is replaced, with
the same capacity-constrained matching model used to obtain cavity beliefs.
"""

from itertools import product
import time
import numpy as np
from bernoulli_range_finisher import detection_prior
from gaussian_window_proposals import proposal
from matching_deletion_cavity import row_duals_without_source
from matching_likelihood_batch import infer


def ranked_replacements(
    models, parameters, aps, image, sigma, solve, belief_backend, *, prescreen_limit=None
):
    if prescreen_limit is not None:
        assert (
            isinstance(prescreen_limit, int)
            and not isinstance(prescreen_limit, bool)
            and prescreen_limit > 0
        )
    began = time.perf_counter()
    pairs = image(parameters)[3]
    audit = dict(
        paired_sources=len(pairs),
        surrogate_solves=0,
        clipped_beliefs=0,
        matching_fallbacks={ap: [] for ap in aps},
        belief_seconds=0.0,
        cavity_and_seed_seconds=0.0,
        raw_evaluation_seconds=0.0,
        continuous_search_seconds=0.0,
    )
    if not len(pairs) or any(not len(models[ap].pool) for ap in aps):
        audit["seconds"] = time.perf_counter() - began
        return [], audit
    beliefs = {}
    belief_started = time.perf_counter()
    for ap in aps:
        model = models[ap]
        z = parameters[ap]
        activity = z[:, 3] - np.log(model.sigma * np.sqrt(2 * np.pi) * model.background)
        details = infer(
            np.ascontiguousarray(z[:, :3]),
            model.xyz,
            model.rows.values,
            model.rows.offsets,
            model.sigma,
            activity,
            backend=belief_backend,
            include_plans=True,
        )
        beliefs[ap] = (details["edge_probabilities"], details["row_duals"])
        audit["matching_fallbacks"][ap] = details["numerical_fallbacks"]
    audit["belief_seconds"] = time.perf_counter() - belief_started

    # A factory gives each deferred proposal its own cavity/removed-state
    # closure. Reusing loop-variable cells would mix different replacements.
    def pair_problem(pair):
        pair_started = time.perf_counter()
        removed = {ap: np.delete(parameters[ap], int(pair[i]), axis=0) for i, ap in enumerate(aps)}
        removed_image = image(removed)[0]
        duals = {}
        seeds = {}
        for i, ap in enumerate(aps):
            model = models[ap]
            plans, row_duals = beliefs[ap]
            edge = np.concatenate(
                [
                    plans[j, : model.rows.offsets[j + 1] - model.rows.offsets[j], int(pair[i])]
                    for j in range(len(model.xyz))
                ]
            )
            local, clipped = row_duals_without_source(row_duals, edge)
            audit["clipped_beliefs"] += clipped
            duals[ap] = local[model.order]
            priority = model.ranker(
                model.pool,
                model.xyz,
                model.sorted_values,
                model.rows.offsets,
                duals[ap],
                model.sigma,
                model.background,
            )
            seeds[ap] = np.argsort(priority, kind="stable")[: model.p.proposal_refinements]

        def proposed(z):
            z = np.asarray(z).reshape(2, 4)
            return {ap: np.vstack((removed[ap], z[i])) for i, ap in enumerate(aps)}

        def surrogate(z):
            z = np.asarray(z).reshape(2, 4)
            value = 0.0
            gradient = np.empty_like(z)
            for i, ap in enumerate(aps):
                model = models[ap]
                v, g = proposal(
                    z[i, :3],
                    z[i, 3],
                    model.xyz,
                    model.sorted_values,
                    model.rows.offsets,
                    duals[ap],
                    model.sigma,
                    model.background,
                )
                prior, gprior = detection_prior(np.array([z[i, 3]]), model.p.detection_pseudocount)
                value += v + prior[0] + model.opening
                gradient[i] = g
                gradient[i, 3] += gprior[0]
            cost, ga, gb, _ = image(proposed(z))
            gradient[0, :3] += ga[-1]
            gradient[1, :3] += gb[-1]
            return value + cost - removed_image, gradient

        old = np.vstack([parameters[ap][int(pair[i])] for i, ap in enumerate(aps)])
        starts = [
            np.vstack([np.r_[models[ap].pool[index], 0.0] for ap, index in zip(aps, indices)])
            for indices in product(*(seeds[ap] for ap in aps))
        ]
        result = dict(
            pair=[int(k) for k in pair],
            surrogate=surrogate,
            proposed=proposed,
            original=float(surrogate(old)[0]),
            starts=starts,
        )
        audit["cavity_and_seed_seconds"] += time.perf_counter() - pair_started
        return result

    def optimize(problem):
        optimization_started = time.perf_counter()
        best = None
        for start in problem["starts"]:
            result = solve(problem["surrogate"], start, sigma)
            audit["surrogate_solves"] += 1
            if best is None or result.fun < best.fun:
                best = result
        assert best is not None
        move = dict(
            pair=problem["pair"],
            parameters=problem["proposed"](best.x),
            approximate_change=float(best.fun - problem["original"]),
            original_surrogate=problem["original"],
            proposed_surrogate=float(best.fun),
        )
        if "raw_change" in problem:
            move["raw_change"] = problem["raw_change"]
        audit["continuous_search_seconds"] += time.perf_counter() - optimization_started
        return move

    if prescreen_limit is None:
        moves = [optimize(pair_problem(pair)) for pair in pairs]
    else:
        # The SAME objective approximation, evaluated at the SAME raw starts,
        # orders the expensive continuous searches. No new numerical cutoff.
        problems = []
        for pair in pairs:
            problem = pair_problem(pair)
            raw_started = time.perf_counter()
            problem["raw_change"] = (
                min(float(problem["surrogate"](start)[0]) for start in problem["starts"])
                - problem["original"]
            )
            audit["raw_evaluation_seconds"] += time.perf_counter() - raw_started
            problems.append(problem)
        problems.sort(key=lambda problem: (problem["raw_change"], problem["pair"]))
        audit["raw_order"] = [
            dict(pair=problem["pair"], raw_change=problem["raw_change"]) for problem in problems
        ]
        audit["prescreen_limit"] = prescreen_limit
        moves = [optimize(problem) for problem in problems[:prescreen_limit]]
    moves.sort(key=lambda move: (move["approximate_change"], move["pair"]))
    audit["seconds"] = time.perf_counter() - began
    return moves, audit
