"""Alternative-position moves for the same penalized assignment objective.

Continuous least squares cannot cross every assignment barrier. A relocation
temporarily removes one selected source and optimizes an alternative raw
proposal against the remaining sources. Its count is unchanged. It is accepted
only when the original objective decreases. This changes the optimizer, not
the observation model and not the downstream pipeline.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from coherent_range_finisher import Settings, insertion_tables, insertion_pool, insertion_cost


@dataclass(frozen=True)
class ExchangeSettings(Settings):
    relocation: bool = True


def best_relocation(xyz, rows, points, candidates, tau, current_cost, settings, tolerance):
    winner = None
    best_change = -tolerance
    for source in range(len(points)):
        remaining = np.delete(points, source, 0)
        tables = insertion_tables(xyz, rows.values, rows.offsets, remaining, tau)
        args = (xyz, rows.offsets, *tables, tau)
        scores = insertion_pool(candidates, *args)
        base = float(tables[-1].sum())
        for k in np.argsort(scores, kind="stable")[: settings.proposal_refinements]:
            optimized = minimize(
                insertion_cost,
                candidates[k],
                args=args,
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=settings.coordinate_evaluations, ftol=1e-12, gtol=1e-8),
            )
            change = base + optimized.fun - current_cost
            if change < best_change:
                winner = (source, optimized.x)
                best_change = float(change)
    return winner, best_change
