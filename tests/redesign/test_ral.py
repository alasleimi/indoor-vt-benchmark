import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from indoor_vt.science.ral import range_assignment_costs, RangeAssignmentLocalizer


def test_ordered_range_objective_equals_unrestricted_partial_hungarian():
    rng = np.random.default_rng(12)
    for n, m in [(0, 4), (4, 0), (3, 5), (5, 3), (7, 7)]:
        observed = np.sort(rng.uniform(0, 10, n))
        predicted = np.sort(rng.uniform(0, 10, (6, m)), axis=1)
        scale, gate = 0.37, 2.7
        expected = []
        for row in predicted:
            cost = ((observed[:, None] - row[None]) / scale) ** 2
            augmented = np.c_[cost, np.full((n, n), gate**2)]
            i, j = linear_sum_assignment(augmented)
            expected.append(augmented[i, j].sum())
        actual = range_assignment_costs(observed[None], np.array([n]), predicted, scale, gate)[0]
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_visibility_cannot_be_enabled_in_this_registered_method():
    with pytest.raises(ValueError, match="alpha to zero"):
        RangeAssignmentLocalizer(
            gate=4,
            noise_multiplier=1,
            residual_floor_m=0.1,
            temperature=1,
            padding=1,
            height_weight=0,
            estimator="mean",
            alpha=1,
        )


def test_constructor_preserves_nonunified_star_proposals():
    from star_ral_pipeline import star_likelihood_reconstructor

    r = star_likelihood_reconstructor(dict(neighbors=5, half_window=2, alpha=0.7), {})
    assert r.proposer.matcher.size_unification_norm is None
