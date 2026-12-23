"""Classical controls on the same starts, survey draws and peak observations."""

import numpy as np
from archive_cases import score_matrix
from recurrent_archive_data import Measurements, draw_block

from indoor_vt.execution.presets import mpurge_map, smart_lea, standard_mpurge
from indoor_vt.science.models import Prediction, SourceMap

STANDARD = dict(alpha=0.75, half_window=7, neighbors=5, radius_m=1.0, beta=1.0)
RECT_MAP = dict(alpha=0.7, half_window=6, neighbors=7, power=3.0)


def unpack(points, mask):
    return {ap: points[i, mask[i]].numpy().astype(float) for i, ap in enumerate("AB")}


class Classical:
    def __init__(self, known):
        self.known = known
        self.lea = smart_lea(
            dict(alpha=0.7 if known else 1.0, half_window=1, iterations=4 if known else 2)
        )
        self.standard = {}
        if known:
            self.samples = {r["seed"]: r for r in draw_block(Measurements(), -1)}

    def archive_case(self, batch, extra):
        r, s, row, cases, idx, t, tm = extra
        original = self.samples[int(row["seed"])]
        np.testing.assert_array_equal(original["ids"], row["ids"])
        np.testing.assert_allclose(original["initial"], row["initial"], rtol=0, atol=1e-7)
        a, ma, v, vm, x, y = batch
        if (r, s) not in self.standard:
            self.standard[r, s] = (
                standard_mpurge(STANDARD, unify=True).fit(cases.survey(r, s)).by_ap
            )
        truth = unpack(t, tm)
        maps = [unpack(v, vm), self.standard[r, s], truth]
        obs = [unpack(q, m) for q, m in zip(a, ma)]
        matches = []
        for i, by_ap in enumerate(idx):
            pairs = [(truth[ap][k], obs[i][ap][p]) for ap, ids in zip("AB", by_ap) for k, p in ids]
            matches.append(
                (np.array([v for v, d in pairs]).reshape(-1, 3), np.array([d for v, d in pairs]))
            )
        return obs, x.numpy().astype(float), y.numpy().astype(float), maps, matches

    def rectangle_case(self, extra):
        q, refs, starts, maps, matches = extra
        scores = score_matrix(q, refs, RECT_MAP)
        estimator = mpurge_map(RECT_MAP).estimator
        computed = np.array([estimator.estimate(refs.xyz, row).xyz for row in scores])
        np.testing.assert_allclose(computed, starts, rtol=0, atol=1e-7)
        obs = [{ap: q.channels[ap][i] for ap in "AB"} for i in range(len(starts))]
        return obs, starts, q.xyz, maps, matches

    def score(self, batch, extra):
        obs, x, y, maps, matches = (
            self.archive_case(batch, extra) if self.known else self.rectangle_case(extra)
        )
        result = {}
        for name, points in zip(("smart", "smart_noise", "oracle_vt"), maps, strict=True):
            source = SourceMap(points)
            estimated = [
                self.lea.predict(row, Prediction(start), source).xyz for row, start in zip(obs, x)
            ]
            result[name] = np.linalg.norm(estimated - y, axis=1) * 100
        positions = []
        for initial, (anchors, measured) in zip(x, matches, strict=True):
            pos = initial.copy()
            for _ in range(self.lea.iterations):
                pos, _ = self.lea.estimator.fit(anchors, measured, initial=pos)
                if pos is None:
                    pos = initial
                    break
            positions.append(pos)
        result["oracle_match"] = np.linalg.norm(positions - y, axis=1) * 100
        return result
