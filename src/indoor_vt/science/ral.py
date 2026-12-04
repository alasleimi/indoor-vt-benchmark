"""Range-assignment localisation, with no visibility prior or known noise input.

At a receiver position x, minimise squared normalised range errors over partial
one-to-one assignments, charging gate**2 for each unmatched observed peak.
AP assignments are independent. The position decoder integrates exp(-E/2T)
on a survey-supported grid; the geometric median minimises posterior distance.
"""

from dataclasses import dataclass
import numpy as np
from numba import njit, prange
from scipy.spatial import ConvexHull, cKDTree


@njit(cache=True, parallel=True)
def range_assignment_costs(observed, lengths, predicted, scale, gate):
    """Sorted 1D squared distances admit a non-crossing optimal assignment."""
    out = np.empty((len(observed), len(predicted)))
    m = predicted.shape[1]
    penalty = gate * gate
    for q in prange(len(observed)):
        for k in range(len(predicted)):
            previous = np.zeros(m + 1)
            current = np.empty(m + 1)
            for i in range(lengths[q]):
                current[0] = (i + 1) * penalty
                for j in range(m):
                    residual = (observed[q, i] - predicted[k, j]) / scale
                    current[j + 1] = min(
                        previous[j] + residual * residual, current[j], previous[j + 1] + penalty
                    )
                previous, current = current, previous
            out[q, k] = previous[-1]
    return out


def padded_ranges(queries, ap):
    lengths = np.array([len(q.get(ap, [])) for q in queries], dtype=np.int64)
    out = np.zeros((len(queries), int(lengths.max(initial=0))))
    for i, q in enumerate(queries):
        out[i, : lengths[i]] = np.sort(q.get(ap, []))
    return out, lengths


def position_grid(survey_xyz, calibration_xyz, step, padding, height_nodes):
    """Support from measured survey coordinates and labelled calibration heights."""
    xy = np.unique(survey_xyz[:, :2], axis=0)
    spacing = float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]))
    margin = padding * spacing
    lo, hi = xy.min(0) - margin, xy.max(0) + margin
    axes = [np.linspace(lo[i], hi[i], int(np.ceil((hi[i] - lo[i]) / step)) + 1) for i in range(2)]
    xx, yy = np.meshgrid(*axes, indexing="ij")
    points = np.c_[xx.ravel(), yy.ravel()]
    hull = ConvexHull(xy)
    points = points[
        np.all(points @ hull.equations[:, :2].T + hull.equations[:, 2] <= margin + 1e-12, axis=1)
    ]
    mean = float(np.mean(calibration_xyz[:, 2]))
    variance = float(np.var(calibration_xyz[:, 2]))
    nodes, weights = np.polynomial.legendre.leggauss(height_nodes)
    heights = mean + np.sqrt(3 * variance) * nodes
    grid = np.c_[np.repeat(points, len(heights), axis=0), np.tile(heights, len(points))]
    return grid, np.tile(weights, len(points)), mean, variance


def decode(cost, grid, weights, temperature, estimator, height_mean, height_var, height_weight):
    energy = cost / (2 * temperature)
    if height_weight and height_var > 0:
        energy = energy + height_weight * (grid[:, 2] - height_mean) ** 2 / (2 * height_var)
    mass = weights * np.exp(-(energy - energy.min()))
    mass /= mass.sum()
    point = mass @ grid
    if estimator == "mean":
        return point
    if estimator != "geometric_median":
        raise ValueError(estimator)
    # Numerical truncation/convergence tolerances, not empirical model priors.
    keep = mass > mass.max() * 1e-12
    xyz, mass = grid[keep], mass[keep]
    for _ in range(100):
        inverse = mass / np.maximum(np.linalg.norm(xyz - point, axis=1), np.finfo(float).eps)
        updated = inverse @ xyz / inverse.sum()
        if np.linalg.norm(updated - point) < 1e-6:
            return updated
        point = updated
    return point


@dataclass(frozen=True)
class ConstantScaleRangeAssignmentLocalizer:
    """Original minimum-assignment RAL with a calibrated constant scale/grid.

    This is the recorded noise-input ablation, not the marginalized-assignment
    experiment. Neither a survey-noise estimate nor a query sigma is an input.
    """

    effective_scale_m: float
    horizontal_step_m: float
    gate: float
    temperature: float
    padding: float
    height_weight: float
    estimator: str
    height_nodes: int = 9
    alpha: float = 0.0

    def __post_init__(self):
        if self.alpha != 0:
            raise ValueError("Constant-scale RAL has no visibility preference")
        positive = [self.effective_scale_m, self.horizontal_step_m, self.gate, self.temperature]
        if not np.isfinite(positive).all() or min(positive) <= 0:
            raise ValueError("Positive finite scale, grid spacing, gate and temperature required")

    def predict(self, queries, *, survey_xyz, sources, calibration_xyz):
        grid, weights, mean, variance = position_grid(
            survey_xyz, calibration_xyz, self.horizontal_step_m, self.padding, self.height_nodes
        )
        costs = np.zeros((len(queries), len(grid)))
        for ap, vertices in sources.items():
            observed, lengths = padded_ranges(queries, ap)
            for start in range(0, len(grid), 2048):
                points = grid[start : start + 2048]
                predicted = np.sort(
                    np.linalg.norm(points[:, None] - vertices[None], axis=-1), axis=1
                )
                costs[:, start : start + len(points)] += range_assignment_costs(
                    observed, lengths, predicted, self.effective_scale_m, self.gate
                )
        predictions = np.array(
            [
                decode(
                    cost,
                    grid,
                    weights,
                    self.temperature,
                    self.estimator,
                    mean,
                    variance,
                    self.height_weight,
                )
                for cost in costs
            ]
        )
        return predictions, dict(
            alpha=0.0,
            effective_scale_m=self.effective_scale_m,
            horizontal_step_m=self.horizontal_step_m,
            grid_points=len(grid),
            height_nodes=self.height_nodes,
            association="minimum_partial_assignment",
            noise_input="none; one calibration-selected constant",
        )


@dataclass(frozen=True)
class RangeAssignmentLocalizer:
    gate: float
    noise_multiplier: float
    residual_floor_m: float
    temperature: float
    padding: float
    height_weight: float
    estimator: str
    grid_resolution: float = 1.0
    height_nodes: int = 9
    alpha: float = 0.0

    def __post_init__(self):
        if self.alpha != 0:
            raise ValueError("This experiment fixes RAL visibility alpha to zero")
        if (
            min(
                self.gate,
                self.noise_multiplier,
                self.residual_floor_m,
                self.temperature,
                self.grid_resolution,
            )
            <= 0
        ):
            raise ValueError("Positive range, decoder and grid scales required")

    def predict(self, queries, *, survey_xyz, sources, estimated_noise, calibration_xyz):
        """Queries contain only AP -> ranges. No truth, sigma label or obstacles."""
        scales = {
            ap: float(np.hypot(self.noise_multiplier * estimated_noise[ap], self.residual_floor_m))
            for ap in sources
        }
        grid, weights, mean, variance = position_grid(
            survey_xyz,
            calibration_xyz,
            min(scales.values()) / self.grid_resolution,
            self.padding,
            self.height_nodes,
        )
        costs = np.zeros((len(queries), len(grid)))
        for ap, vertices in sources.items():
            observed, lengths = padded_ranges(queries, ap)
            for start in range(0, len(grid), 2048):
                points = grid[start : start + 2048]
                predicted = np.sort(
                    np.linalg.norm(points[:, None] - vertices[None], axis=-1), axis=1
                )
                costs[:, start : start + len(points)] += range_assignment_costs(
                    observed, lengths, predicted, scales[ap], self.gate
                )
        predictions = np.array(
            [
                decode(
                    cost,
                    grid,
                    weights,
                    self.temperature,
                    self.estimator,
                    mean,
                    variance,
                    self.height_weight,
                )
                for cost in costs
            ]
        )
        return predictions, dict(
            alpha=0.0,
            estimated_noise=estimated_noise,
            range_scales=scales,
            grid_points=len(grid),
            grid_resolution=self.grid_resolution,
            height_nodes=self.height_nodes,
            association="minimum_partial_assignment",
        )
