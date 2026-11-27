"""Add GOSPA to a saved publication using only its existing VT coordinates.

Keep large outcome assets immutable: a small sidecar supplies per-case metrics
to the static viewer. No simulator, reconstruction or calibration is invoked.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from indoor_vt.metrics import gospa_metrics


def read(root, name):
    value = json.loads(gzip.decompress((root / name).read_bytes()))
    if 'gzip_parts' in value:
        compressed = b''.join((root / part).read_bytes() for part in value['gzip_parts'])
        return json.loads(gzip.decompress(compressed))
    return value


def write(path, value):
    encoded = json.dumps(value, separators=(',', ':'), allow_nan=False).encode()
    path.write_bytes(gzip.compress(encoded, compresslevel=6, mtime=0))


def refresh(root):
    overview = read(root, 'overview.json.gz')
    manifest = read(root, 'manifest.json.gz')
    cache, results = {}, {}

    def measure(predicted, truth):
        p = np.asarray(predicted, dtype='<f8').reshape(-1, 3)
        t = np.asarray(truth, dtype='<f8').reshape(-1, 3)
        key = (len(p), len(t), hashlib.sha256(p.tobytes()+t.tobytes()).digest())
        if key not in cache:
            cache[key] = gospa_metrics(p, t)
        return cache[key]

    parts = ('gospa_localization_cost', 'gospa_missed_cost', 'gospa_false_cost')
    summary_keys = ('gospa', *parts)
    for index, receipt in enumerate(manifest['results'], 1):
        result = read(root, f'results/{receipt}.json.gz')
        cases = []
        for ci, case in enumerate(result.get('cases', [])):
            if case['kind'] != 'sources':
                continue
            by_ap = {ap: measure(case['predicted'][ap], case['truth'][ap]) for ap in ('A', 'B')}
            combined = {key: by_ap['A'][key] + by_ap['B'][key] for key in ('gospa', 'gospa_cost', *parts)}
            by_ap['A+B'] = {**combined, 'gospa_p': 1, 'gospa_c_m': 1., 'gospa_alpha': 2}
            cases.append(dict(index=ci, by_ap=by_ap))
        if cases:
            summary = {ap: {key: float(np.mean([c['by_ap'][ap][key] for c in cases]))
                            for key in summary_keys} for ap in ('A', 'B', 'A+B')}
            results[receipt] = dict(cases=cases, source_metrics_by_ap=summary)
        if index % 100 == 0:
            print(f'{index}/{len(manifest["results"])} saved outcomes inspected', flush=True)
    updates = 0
    for field in ('conditions', 'trials', 'calibration', 'evaluation'):
        for row in overview[field]:
            metrics = results.get(row.get('receipt_id', row.get('id')))
            if metrics is None:
                continue
            for ap, values in metrics['source_metrics_by_ap'].items():
                row.setdefault('source_metrics_by_ap', {}).setdefault(ap, {}).update(values)
            updates += 1
    now = datetime.now(timezone.utc).isoformat()
    protocol = dict(p=1, c_m=1., alpha=2, matching_scope='within_ap',
                    aggregation='sum AP costs, then mean over saved realizations',
                    input='unchanged published source predictions and truth coordinates')
    manifest['gospa_metrics'] = 'gospa-metrics'
    overview['publication']['gospa'] = {**protocol, 'updated_utc': now}
    write(root/'gospa-metrics.json.gz', dict(protocol=protocol, results=results))
    write(root/'overview.json.gz', overview)
    write(root/'manifest.json.gz', manifest)
    sources = read(root, 'sources.json.gz')
    for relative in ('metrics.py', 'execution/explorer.py', 'execution/viewer.py',
                     'execution/lea_fields.py', 'execution/lea_stepper.py'):
        sources[relative] = (Path('src/indoor_vt')/relative).read_text(encoding='utf-8')
    write(root/'sources.json.gz', sources)
    print(f'Updated {updates} catalog rows, {len(results)} result summaries, '
          f'{sum(len(r["cases"]) for r in results.values())} source cases; '
          f'{len(cache)} unique AP coordinate pairs. No experiments rerun.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=Path('published/redesign'))
    refresh(parser.parse_args().snapshot)
