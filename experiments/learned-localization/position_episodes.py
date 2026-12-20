"""Prepare measured archive queries and frozen initial estimates independently of any VT map."""

import json
import os
import numpy as np
from scipy.spatial.distance import cdist
from archive_cases import Cases, MAP_PARAMETERS, mpurge_map, score_matrix
from archive_paths import ARCH, HERE, TRAIN_MAP_NOISE, VALIDATION_MAP_NOISE

FOLDER = HERE / "lea-direct-position" / "episodes"
FIXED = [(0, 116713, 2, 0, 0, 0.0), (0, 116723, 2, 1, 5, 0.46)]


class Measurements:
    def __init__(self, *, independent=False):
        self.independent = independent
        self.cases = Cases()
        groups = json.loads((ARCH / "groups.json").read_text())
        self.queries = {}
        self.gids = {}
        for split in (0, 1):
            for room in range(3):
                for obstacles in (0, 1, 3, 5):
                    available = []
                    for group in range(room * 20, (room + 1) * 20, 2):
                        layout = groups[group]["layout_index"]
                        if groups[group]["obstacles"] != obstacles or (
                            layout and (layout % 3 == 0) != (split == 1)
                        ):
                            continue
                        q = self.cases.joint_ids(group, 1, split)
                        if len(q):
                            self.queries[split, group] = q
                            available.append(group)
                    self.gids[split, room, obstacles] = available
        data = self.cases.data
        training = (data["split"] == 0) & np.isin(
            data["group"], [g["id"] for g in groups if g["layout_index"] not in (3, 6, 9)]
        )
        self.scale = float(data["ranges"][training[:, None] & data["mask"]].std())
        self.params = MAP_PARAMETERS
        self.estimator = mpurge_map(self.params, unify=self.params["unify"]).estimator
        self.surveys = {}

    def draw(self, split, seed, n, room=None, obs=None, sigma=None):
        rng = np.random.default_rng(seed)
        if room is None:
            room = int(rng.integers(3))
        if obs is None:
            obs = int(rng.choice((0, 1, 3, 5)))
        if sigma is None:
            sigma = float(
                rng.choice((0.0, *TRAIN_MAP_NOISE) if split == 0 else VALIDATION_MAP_NOISE)
            )
        group = int(rng.choice(self.gids[split, room, obs]))
        pool = self.queries[split, group]
        ids = pool[rng.choice(len(pool), n, replace=False)]
        survey_sigma = sigma
        training_survey = split == 0
        if self.independent:
            survey_rng = np.random.default_rng(np.random.SeedSequence([seed, 87191]))
            survey_sigma = float(survey_rng.choice(TRAIN_MAP_NOISE))
            training_survey = True
        key = (training_survey, room, survey_sigma)
        if key not in self.surveys:
            self.surveys[key] = self.cases.survey(room, survey_sigma, training=training_survey)
        refs = self.surveys[key]
        query = self.cases.measure(ids, sigma, seed + 519743)
        costs = score_matrix(query, refs, self.params, bound_minima=True)
        eligible = cdist(query.xyz[:, :2], refs.xyz[:, :2]) > 1e-6
        initial = np.asarray(
            [self.estimator.estimate(refs.xyz[ok], row[ok]).xyz for row, ok in zip(costs, eligible)]
        )
        result = dict(
            split=split,
            seed=seed,
            room=room,
            obstacles=obs,
            group=group,
            sigma=sigma,
            survey_sigma=survey_sigma,
            training_survey=training_survey,
            initial=initial,
            target=(query.xyz - initial).astype(np.float32),
            ids=query.position_ids,
            scale=self.scale,
        )
        for ap in "AB":
            rows = query.channels[ap]
            count = np.diff(rows.offsets)
            ranges = np.zeros((n, max(1, int(count.max()))), dtype=np.float32)
            for i in range(n):
                ranges[i, : count[i]] = rows[i]
            result["ranges" + ap] = ranges
            result["count" + ap] = count
        return result


def save(path, rows):
    # One compressed file per hundred training batches; individual padded shapes are preserved.
    arrays = {f"{i}_{key}": v for i, row in enumerate(rows) for key, v in row.items()}
    tmp = path.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(tmp, length=len(rows), **arrays)
    tmp.replace(path)
