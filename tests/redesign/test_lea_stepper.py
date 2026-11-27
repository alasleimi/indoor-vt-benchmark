import numpy as np
import pytest

from indoor_vt.execution.lea_stepper import LEAStepper, advance, coordinate
from indoor_vt.execution.presets import mpurge_map, smart_lea
from indoor_vt.science.models import Prediction, Ragged, SourceMap, Survey


def scene():
    anchors = np.array([[0., 0, 0], [3, 0, 0], [0, 4, 0], [0, 0, 5], [3, 4, 5]])
    sources = SourceMap({'A': anchors, 'B': anchors + [1, -.2, .4]})
    truth = np.array([1., 1.2, .7])
    measured = {ap: np.sort(np.linalg.norm(xyz-truth, axis=1))
                for ap, xyz in sources.by_ap.items()}
    return sources, truth, measured


def test_step_prefixes_equal_scientific_predict_and_continue_past_saved_limit():
    sources, truth, measured = scene()
    start = truth + [.02, -.03, .01]
    lea = smart_lea(dict(alpha=1., half_window=1, iterations=2), unify=False)
    current = start.copy()
    # Continue well beyond the selected two-step budget, without resetting it.
    for i in range(1, 26):
        result = advance(lea, measured, sources, current, start)
        reference = smart_lea(dict(alpha=1., half_window=1, iterations=i), unify=False)
        expected = reference.predict(measured, Prediction(start), sources)
        np.testing.assert_allclose(result['updated'], expected.xyz, atol=1e-12)
        assert result['status'] == expected.status == 'ok'
        assert {a['ap'] for a in result['associations']} == {'A', 'B'}
        for a in result['associations']:
            np.testing.assert_array_equal(a['anchor'], sources.by_ap[a['ap']][a['vt']])
            assert a['measured'] == measured[a['ap']][a['peak']]
        assert result['fit']['status'] == 'ok'
        current = result['updated']


def test_failure_returns_original_start_and_stays_terminal():
    sources, truth, _ = scene()
    lea = smart_lea(dict(alpha=1., half_window=1, iterations=2), unify=False)
    start = truth + 1
    result = advance(lea, {'A': [], 'B': []}, sources, truth, start)
    assert result['status'] == 'fallback_no_matches'
    assert result['terminal']
    np.testing.assert_array_equal(result['updated'], start)
    # A later request cannot resurrect a failed prefix by finding new matches.
    _, _, measured = scene()
    later = advance(lea, measured, sources, start, start, result['status'])
    assert later['status'] == result['status']
    np.testing.assert_array_equal(later['updated'], start)
    assert later['fit']['status'] == 'previous_iteration_failed'


@pytest.mark.parametrize('value', ['1,2', '1,2,3,4', 'nan,0,1', '0,inf,1', 'a,2,3'])
def test_coordinate_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        coordinate(value)


def test_initialization_weights_and_api_use_the_selected_query_not_truth():
    sources, truth, measured = scene()
    xyz = np.array([[1., 1, 1], [2., 1, 1], [1., 2, 1], [1., 1, 2]])
    channels = {ap: Ragged.pack([np.sort(np.linalg.norm(v-p, axis=1)) for p in xyz])
                for ap, v in sources.by_ap.items()}
    survey = Survey(xyz, channels, np.arange(4))
    queries = Survey(np.array([truth, truth+100]),
                    {ap: Ragged.pack([row, row]) for ap, row in measured.items()}, np.array([40, 41]))
    params = {'map': dict(alpha=1., half_window=1, neighbors=3, power=1.),
              'lea': dict(alpha=1., half_window=1, iterations=1), 'mpurge': {}}
    expected = mpurge_map(params['map'], unify=False).fit(survey).predict(measured)
    record = dict(initial_xyz=np.array([expected.xyz, expected.xyz]), xyz=np.array([truth, truth]),
                  status=['ok', 'ok'])
    stepper = LEAStepper(None)
    stepper.context = lambda trial, ci: (None, {'method': 'smart_lea', 'unify': False}, None,
        record, None, None, queries, survey, {'by_ap': sources.by_ap}, params)
    init = stepper.initialization('test', 0, 1)
    np.testing.assert_allclose(init['xyz'], expected.xyz)
    assert sum(n['weight'] for n in init['neighbors']) == pytest.approx(1)
    assert init['saved_difference_m'] == pytest.approx(0)
    kwargs = dict(trial='test', action='step', point=','.join(map(str,expected.xyz)))
    a = stepper.request(query='0', **kwargs)
    b = stepper.request(query='1', **kwargs)
    np.testing.assert_array_equal(a['updated'], b['updated'])
    assert a['position_error_m'] != b['position_error_m']
    with pytest.raises(ValueError):
        stepper.request(query='-1', **kwargs)
    with pytest.raises(ValueError):
        stepper.request(ap='C', **kwargs)
