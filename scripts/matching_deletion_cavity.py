"""One-hop deletion proposal from converged matching beliefs.

Hold the other incoming messages fixed. This is a proposal approximation,
not a replacement for recomputing the full source-set objective.
"""

import numpy as np


def row_duals_without_source(row_duals, edge_probability):
    duals = np.asarray(row_duals, dtype=float)
    probability = np.asarray(edge_probability, dtype=float)
    if duals.shape != probability.shape:
        raise ValueError("One marginal per observation is required")
    if not np.all(np.isfinite(duals)) or not np.all(np.isfinite(probability)):
        raise ValueError("Non-finite matching beliefs")
    if np.any(probability < 0) or np.any(probability > 1):
        raise ValueError("Edge marginals must be probabilities")
    clipped = np.minimum(probability, 1 - np.finfo(float).eps)
    # A log unmatched probability cannot be positive. Roundoff can make the
    # subtraction slightly positive when deleting the only source.
    result = np.minimum(0.0, duals - np.log1p(-clipped))
    return result, int(np.count_nonzero(probability != clipped))
