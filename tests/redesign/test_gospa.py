import itertools
import numpy as np
import pytest
from indoor_vt.metrics import gospa_metrics, ap_source_metrics


def test_gospa_empty_exact_cutoff_and_additive_parts():
    empty = np.empty((0, 3))
    assert gospa_metrics(empty, empty)['gospa'] == 0
    p = np.array([[0., 0, 0], [9, 0, 0]])
    t = np.array([[.2, 0, 0], [4, 0, 0], [5, 0, 0]])
    m = gospa_metrics(p, t)
    assert m['gospa'] == pytest.approx(1.7)
    assert m['gospa_localization_cost'] == pytest.approx(.2)
    assert m['gospa_missed_cost'] == 1
    assert m['gospa_false_cost'] == .5
    assert gospa_metrics(empty, t)['gospa'] == 1.5
    assert gospa_metrics([[0, 0, 0]], [[1, 0, 0]])['gospa'] == 1


def test_gospa_matches_exhaustive_partial_assignments():
    rng = np.random.default_rng(18)
    for order in [1, 2]:
        for _ in range(12):
            p, t = rng.normal(size=(3, 3)), rng.normal(size=(4, 3))
            costs = []
            for k in range(4):
                for a in itertools.combinations(range(3), k):
                    for b in itertools.permutations(range(4), k):
                        costs.append(sum(np.linalg.norm(p[i]-t[j])**order for i,j in zip(a,b)) + (7-2*k)/2)
            assert gospa_metrics(p, t, order=order)['gospa'] == pytest.approx(min(costs)**(1/order))


def test_gospa_does_not_match_across_aps_or_normalize_cardinality():
    p = {'A': np.array([[8., 0, 0]]), 'B': np.array([[0., 0, 0]])}
    t = {'A': p['B'], 'B': p['A']}
    assert ap_source_metrics(p, t)['gospa'] == 2
    assert ap_source_metrics(p, t, ['A'])['gospa'] == 1
    assert gospa_metrics(np.repeat([[0.,0,0]], 11, axis=0), [[0.,0,0]])['gospa'] == 5


def test_gospa_rejects_invalid_inputs():
    for cutoff, order in [(0,1), (1,0), (float('nan'),1)]:
        with pytest.raises(ValueError):
            gospa_metrics([], [], cutoff, order)
