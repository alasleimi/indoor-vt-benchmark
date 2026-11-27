"""On-demand inspection of the standard saved MPUrge/MAP/SMART-LEA pipeline.

No iteration budget or trajectory is stored on the server. Each request performs
one real scientific update; saved outcomes and benchmark settings stay untouched.
"""
from functools import lru_cache
import threading

import numpy as np

from .lea_fields import LEAFields, update_evidence
from .presets import mpurge_map, smart_lea
from ..science.models import SourceMap
from ..acquisition.records import read_json


def coordinate(value):
    point = np.asarray([float(x) for x in value.split(',')], dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError('Position must contain three finite coordinates: x,y,z')
    return point


def advance(lea, measured, sources, point, initial, previous_status='ok'):
    """One prefix of SmartLEA.predict, including its absorbing fallback rule."""
    if previous_status not in ('ok', 'fallback_no_matches', 'fallback_fit_failed'):
        raise ValueError('Unknown preceding refinement status')
    if previous_status != 'ok':
        return dict(point=point, updated=initial.copy(), displacement=initial-point,
                    status=previous_status, terminal=True, matches=0, associations=[],
                    range_rmse_before=None, range_rmse_after=None, attempted_xyz=None,
                    fit={'status': 'previous_iteration_failed'})
    evidence = update_evidence(lea, measured, point, sources)
    evidence['attempted_xyz'] = evidence['updated'].copy()
    evidence['terminal'] = evidence['status'] != 'ok'
    if evidence['terminal']:
        evidence['updated'] = initial.copy()
        evidence['displacement'] = initial-point
        # The solver residual describes its attempted update, not the fallback.
        evidence['range_rmse_after'] = None
    rows = []
    for ap, peak, vt, cost in evidence['associations']:
        anchor = sources.by_ap[ap][vt]
        observed = float(measured[ap][peak])
        before = float(np.linalg.norm(point-anchor))
        after = float(np.linalg.norm(evidence['updated']-anchor))
        rows.append(dict(ap=ap, peak=peak, vt=vt, anchor=anchor, cost=cost,
                         measured=observed, predicted_before=before, predicted_after=after,
                         residual_before=before-observed, residual_after=after-observed))
    evidence['associations'] = rows
    return evidence


class LEAStepper:
    def __init__(self, studies):
        self.studies = studies
        self.fields = LEAFields(self)
        self.lock = threading.RLock()

    def owner(self, trial):
        # Standard pipelines live in the base study. Do not load every unrelated
        # experiment (or recompute leaderboard metrics) just to step one query.
        base = self.studies.base
        base.receipt(trial)
        return base

    def catalog(self):
        rows = [r for r in read_json(self.studies.base.run_root / 'results.json')
                if r['method'] in ('smart_lea', 'joint')
                and r['split'] == 'evaluation' and r.get('outcome')]
        methods = {}
        for row in rows:
            selection = 'Stagewise calibration' if row['method'] == 'smart_lea' else 'Joint calibration'
            unification = 'peak unification on' if row['unify'] else 'peak unification off'
            methods[row['label']] = dict(label=row['label'], group='pipeline',
                                         title=f'{selection} · {unification}')
        return dict(evaluation=rows, methods=list(methods.values()))

    @lru_cache(maxsize=4)
    def context(self, trial, ci):
        owner, receipt, detail = self.fields.saved(trial)
        if receipt['method'] not in ('smart_lea', 'joint'):
            raise ValueError('Choose standard MPUrge + MPUrge-MAP + SMART-LEA')
        if not 0 <= ci < len(detail['queries']):
            raise ValueError('Unknown saved query case')
        record = detail['queries'][ci]
        room = owner.rooms[record['room']]
        layout = next(x for x in room['layouts'] if x['id'] == record['layout'])
        queries = owner.observations.queries(room, layout, receipt['level'],
                                            record['repetition'], receipt['split'])
        if not np.array_equal(queries.position_ids, record['query_ids']):
            raise ValueError('Saved query identities differ from the observation inputs')
        survey = owner.observations.survey(room, receipt['level'], record['repetition'])
        source = next(x for x in detail['sources'] if x['room'] == record['room']
                      and x['repetition'] == record['repetition'])
        parameters = (receipt['parameters'] if receipt['method'] == 'joint' else
                      {**receipt['frozen'], 'lea': receipt['parameters']})
        return owner, receipt, detail, record, room, layout, queries, survey, source, parameters

    @lru_cache(maxsize=64)
    def initialization(self, trial, ci, qi):
        _, receipt, _, record, _, _, queries, survey, _, parameters = self.context(trial, ci)
        model = mpurge_map(parameters['map'], unify=receipt['unify'])
        per_ap = {ap: np.array([model.scorer(rows[qi], reference)
                               for reference in survey.channels[ap]])
                  for ap, rows in queries.channels.items()}
        dissimilarities = np.mean(list(per_ap.values()), axis=0)
        prediction = model.estimator.estimate(survey.xyz, dissimilarities)
        neighbors = prediction.evidence.get('neighbors', [])
        weights = prediction.evidence.get('weights', [])
        difference = float(np.linalg.norm(prediction.xyz-record['initial_xyz'][qi]))
        return dict(xyz=prediction.xyz, status=prediction.status,
                    saved_difference_m=difference,
                    neighbors=[dict(index=int(i), id=int(survey.position_ids[i]),
                                    xyz=survey.xyz[i], weight=float(w),
                                    dissimilarity=float(dissimilarities[i]),
                                    per_ap={a: float(v[i]) for a, v in per_ap.items()})
                               for i, w in zip(neighbors, weights)])

    def request(self, trial='', action='init', case='0', query='0', ap='A+B',
                point='', initial='', previous_status='ok', **kwargs):
        with self.lock:
            if action == 'catalog':
                return self.catalog()
            return self._request(trial, action, int(case), int(query), ap,
                                 point, initial, previous_status)

    def _request(self, trial, action, ci, qi, ap, point, initial, previous_status):
        if action not in ('init', 'step') or ap not in ('A', 'B', 'A+B'):
            raise ValueError('Unknown action or AP selection')
        owner, receipt, detail, record, room, layout, queries, survey, source, params = self.context(trial, ci)
        if not 0 <= qi < len(queries.xyz):
            raise ValueError('Unknown query index')
        sources = SourceMap({a: np.asarray(source['by_ap'][a]) for a in ap.split('+')})
        measured = {a: queries.channels[a][qi] for a in sources.by_ap}
        if action == 'step':
            start = coordinate(initial) if initial else np.asarray(record['initial_xyz'][qi])
            value = advance(smart_lea(params['lea'], unify=receipt['unify']), measured,
                            sources, coordinate(point), start, previous_status)
            value['position_error_m'] = float(np.linalg.norm(value['updated']-queries.xyz[qi]))
            return value
        cases = [dict(index=i, room=r['room'], layout=r['layout'],
                      realization=owner.config['observations'][receipt['split']+'_repetitions'].index(r['repetition'])+1,
                      obstacles=next(candidate['box_count'] for candidate in owner.rooms[r['room']]['layouts']
                                     if candidate['id'] == r['layout']))
                 for i, r in enumerate(detail['queries'])]
        return dict(trial=trial, label=receipt['label'], case=ci, query=qi, ap=ap,
                    sigma=receipt['level'], unify=receipt['unify'], parameters=params,
                    cases=cases, query_ids=queries.position_ids, query_xyz=queries.xyz,
                    truth=queries.xyz[qi], measured=measured,
                    initial=np.asarray(record['initial_xyz'][qi]),
                    initializer=self.initialization(trial, ci, qi),
                    saved_final=record['xyz'][qi], saved_status=record['status'][qi],
                    saved_iterations=params['lea']['iterations'], sources=sources.by_ap,
                    scene=dict(polygon_xy=room['polygon_xy'], ceiling_m=room['ceiling_m'],
                               obstacles=layout.get('boxes', []), survey_xyz=survey.xyz))
