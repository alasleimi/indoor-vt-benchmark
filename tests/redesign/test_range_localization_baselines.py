"""Parity checks for the dependency-injected forms of the saved ablations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import numpy as np
from indoor_vt.science.matching import FullRangeHungarianMatcher
from indoor_vt.science.localization import SmartLEA
from indoor_vt.science.estimation import Multilateration3D
from indoor_vt.science.models import SourceMap, Prediction
from indoor_vt.science.ral import ConstantScaleRangeAssignmentLocalizer, RangeAssignmentLocalizer
from smart_lea_assignment_comparison import predict


def test_full_hungarian_smartlea_reproduces_recorded_control_and_fallback():
    rng = np.random.default_rng(20261201)
    sources = {a: rng.normal(size=(8, 3)) * 4 for a in ("A", "B")}
    truth = np.array([0.7, 0.8, 0.9])
    initial = truth + [0.2, -0.1, 0.3]
    query = {
        a: np.linalg.norm(v - truth, axis=1) + rng.normal(0, 0.2, len(v))
        for a, v in sources.items()
    }
    query["A"] = np.r_[query["A"][:-2], 12.0]
    method = SmartLEA(FullRangeHungarianMatcher(), Multilateration3D(), iterations=4)
    spec = dict(mode="alternating", iterations=4, cutoff_m=None)
    for q in (query, {"A": np.array([]), "B": np.array([])}):
        expected = predict(q, sources, initial, spec)
        actual = method.predict(q, Prediction(initial), SourceMap(sources))
        np.testing.assert_array_equal(actual.xyz, expected["xyz"])
    trace = method.predict(query, Prediction(initial), SourceMap(sources)).evidence["iterations"]
    for step in trace:
        assert len(step["associations"]) == sum(
            min(len(query[a]), len(sources[a])) for a in sources
        )


def test_constant_ral_equals_original_objective_at_same_fixed_scale_and_grid():
    survey = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
    calibration = np.array([[0.2, 0.3, 0.2], [0.4, 0.5, 0.4], [0.6, 0.7, 0.6]])
    sources = {
        "A": np.array([[-2, 0, 1], [3, 1, 1], [0, 3, 2], [0, 0, 4]], float),
        "B": np.array([[2, -2, 1], [-1, 3, 2], [0, 0, -2]], float),
    }
    query = [{a: np.linalg.norm(v - [0.3, 0.4, 0.5], axis=1) for a, v in sources.items()}]
    query[0]["A"] = np.r_[query[0]["A"][1:], 12.0]
    common = dict(
        gate=4.0,
        temperature=0.5,
        padding=0.5,
        height_weight=0.0,
        estimator="geometric_median",
        height_nodes=3,
        alpha=0.0,
    )
    constant = ConstantScaleRangeAssignmentLocalizer(
        effective_scale_m=0.2, horizontal_step_m=0.2, **common
    )
    original = RangeAssignmentLocalizer(
        noise_multiplier=1.0, residual_floor_m=0.2, grid_resolution=1.0, **common
    )
    inputs = dict(survey_xyz=survey, sources=sources, calibration_xyz=calibration)
    actual, audit = constant.predict(query, **inputs)
    expected, _ = original.predict(query, estimated_noise={"A": 0.0, "B": 0.0}, **inputs)
    np.testing.assert_array_equal(actual, expected)
    assert (
        audit["effective_scale_m"] == 0.2 and audit["association"] == "minimum_partial_assignment"
    )
