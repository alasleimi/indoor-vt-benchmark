import numpy as np
import pytest
from indoor_vt.science.models import SourceMap
from indoor_vt.execution.lea_fields import update_evidence, lea_parameters
from indoor_vt.execution.presets import smart_lea


def test_field_gradient_matches_finite_difference_with_fixed_assignments():
    sources = SourceMap({"A": np.array([[0.0, 0, 0], [3, 0, 0], [0, 4, 0], [0, 0, 5], [3, 4, 5]])})
    truth = np.array([1.0, 1.2, 0.7])
    query = {"A": np.linalg.norm(sources.by_ap["A"] - truth, axis=1)}
    order = np.argsort(query["A"])
    query["A"] = query["A"][order]
    lea = smart_lea(dict(alpha=1.0, half_window=1, iterations=2), unify=False)
    start = truth + np.array([0.02, -0.03, 0.01])
    e = update_evidence(lea, query, start, sources)
    assert e["status"] == "ok"
    associations = e["associations"]
    assert len(associations) >= 4

    def objective(x):
        return (
            np.mean(
                [
                    (np.linalg.norm(x - sources.by_ap[a][b]) - query[a][i]) ** 2
                    for a, i, b, c in associations
                ]
            )
            / 2
        )

    h = 1e-6
    gradient = np.array(
        [
            (objective(start + np.eye(3)[j] * h) - objective(start - np.eye(3)[j] * h)) / (2 * h)
            for j in range(3)
        ]
    )
    np.testing.assert_allclose(e["negative_gradient"], -gradient, atol=1e-9)
    assert objective(e["updated"]) < objective(start)
    np.testing.assert_allclose(e["displacement"], e["updated"] - start)


def test_field_failure_has_zero_update_and_parameters_route_correctly():
    lea = smart_lea(dict(alpha=1.0, half_window=1, iterations=2), unify=False)
    e = update_evidence(lea, {"A": np.array([])}, [1, 2, 3], SourceMap({"A": np.empty((0, 3))}))
    assert e["status"] != "ok"
    np.testing.assert_array_equal(e["displacement"], [0, 0, 0])
    params = {"alpha": 1, "half_window": 1, "iterations": 2}
    assert lea_parameters({"method": "smart_lea", "parameters": params}) == params
    assert (
        lea_parameters({"method": "chamfer_mpurge_joint", "parameters": {"lea": params}}) == params
    )
    with pytest.raises(ValueError):
        lea_parameters({"method": "mpurge", "parameters": {}})
