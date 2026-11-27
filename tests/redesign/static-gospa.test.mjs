import test from 'node:test';
import assert from 'node:assert/strict';
import {applyGospaMetrics} from '../../src/indoor_vt/execution/web/static-gospa.mjs';

test('GOSPA adds map and receipt metrics without replacing saved F1, coordinates or objective', () => {
  const result = {receipt: {loss: 0.2, source_metrics_by_ap: {'A+B': {f1: 0.8}}},
    cases: [{kind: 'localization', predicted: [[1,2,3]]},
      {kind: 'sources', predicted: {A: [[1,2,3]], B: []}, maps: {'A+B': {metrics: {f1: 0.8}}}}]};
  const original = structuredClone(result);
  const metrics = {gospa: 2, gospa_missed_cost: 0.5, gospa_false_cost: 0.5, gospa_localization_cost: 1};
  applyGospaMetrics(result, {cases: [{index: 1, by_ap: {'A+B': metrics}}],
    source_metrics_by_ap: {'A+B': metrics}});
  assert.deepEqual(result.cases[0], original.cases[0]);
  assert.deepEqual(result.cases[1].predicted, original.cases[1].predicted);
  assert.deepEqual(result.cases[1].maps['A+B'].metrics, {f1: 0.8, ...metrics});
  assert.deepEqual(result.receipt.source_metrics_by_ap['A+B'], {f1: 0.8, ...metrics});
  assert.equal(result.receipt.loss, original.receipt.loss);
  assert.equal(applyGospaMetrics(result, undefined), result);
});

test('mismatched saved case is rejected rather than assigning a source metric to a receiver', () => {
  assert.throws(() => applyGospaMetrics({cases: [{kind: 'localization'}]},
    {cases: [{index: 0, by_ap: {}}]}), /case differs/);
});
