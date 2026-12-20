"""Reproduce the recurrent archive query stream directly from measurements, without computing starts."""

import json
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation
from archive_paths import ARCH, HERE
from recurrent_archive_maps import LEVELS

ROOMS = ("rectangle_test_00", "rectangle_test_01", "L_test_00")
OBSTACLES = (0, 1, 3, 5)
CELLS = list(product(range(3), LEVELS, OBSTACLES))
SEED = 20261209
N = 8
PASS = len(CELLS)
FRESH = PASS * 4
EPISODES = HERE / "lea-recurrent-rotated" / "episodes"


class Data:
    def __init__(self):
        with np.load(ARCH / "fingerprints.npz") as f:
            self.data = d = {
                k: f[k] for k in ("ranges", "mask", "xyz", "group", "split", "position", "kind")
            }
        meta = json.loads((ARCH / "groups.json").read_text())
        assert all(g["room"] == ROOMS[g["id"] // 20] for g in meta)
        self.groups, self.ids = {}, {}
        for split, room, obs in product((0, 1), range(3), OBSTACLES):
            groups = []
            for group in range(room * 20, room * 20 + 20, 2):
                layout = meta[group]["layout_index"]
                if meta[group]["obstacles"] != obs or (layout and (layout % 3 == 0) != bool(split)):
                    continue
                ids = []
                for i in (0, 1):
                    rows = np.flatnonzero(
                        (d["kind"] == 1) & (d["group"] == group + i) & (d["split"] == split)
                    )
                    ids.append({int(d["position"][j]): j for j in rows})
                keys = sorted(ids[0].keys() & ids[1].keys())
                if keys:
                    groups.append(group)
                    self.ids[split, group] = np.array([[a[k] for a in ids] for k in keys])
            assert groups
            self.groups[split, room, obs] = groups
        spans = []
        for room in range(3):
            use = d["group"] // 20 == room
            xy = [
                set(map(tuple, np.round(d["xyz"][use & (d["split"] == s), :2], 6))) for s in (0, 1)
            ]
            assert xy[0].isdisjoint(xy[1])
            survey = (d["group"] == room * 20) & (d["kind"] == 0) & (d["split"] == 0)
            spans.append(np.ptp(d["xyz"][survey], axis=0).max())
        # One global translation scale from training surveys. Independent of receiver and map type.
        self.extent = float(max(spans) / 2)
        with np.load(EPISODES / "truth.npz") as f:
            truth = dict(f)
        self.maps = {}
        for split, room, sigma in product((0, 1), range(3), LEVELS):
            prefix = "training-" if not split and sigma else ""
            with np.load(HERE / "archive-supplier" / f"{prefix}r{room}_s{sigma:g}.npz") as f:
                self.maps[split, room, sigma] = [
                    [truth[f"{room}{ap}"] for ap in "AB"],
                    [f[ap] for ap in "AB"],
                ]
        self.vmax = max(len(x) for pair in self.maps.values() for m in pair for x in m)
        self.pmax = d["ranges"].shape[1]

    def draw(self, block, index):
        split = int(block < 0)
        room, sigma, obs = CELLS[index]
        seed = 120900000 + (block + 1) * 1000 + index
        rng = np.random.default_rng(seed)
        group = int(rng.choice(self.groups[split, room, obs]))
        pool = self.ids[split, group]
        ids = pool[rng.choice(len(pool), N, replace=False)]
        d = self.data
        y = d["xyz"][ids[:, 0]]
        assert np.array_equal(y, d["xyz"][ids[:, 1]])
        rng = np.random.default_rng(seed + 519743)
        r = np.zeros((N, 2, self.pmax), np.float32)
        rm = np.zeros_like(r, dtype=bool)
        for ap in range(2):
            for i, j in enumerate(ids[:, ap]):
                a = d["ranges"][j, d["mask"][j]]
                a = a + rng.normal(0, sigma, len(a))
                a = np.sort(a[a >= 0])
                r[i, ap, : len(a)] = a
                rm[i, ap, : len(a)] = True
        v = np.zeros((2, 2, self.vmax, 3), np.float32)
        vm = np.zeros(v.shape[:-1], bool)
        for mi, m in enumerate(self.maps[split, room, sigma]):
            for ap, points in enumerate(m):
                v[mi, ap, : len(points)] = points
                vm[mi, ap, : len(points)] = True
        return (v, vm, r, rm, y), d["position"][ids[:, 0]], group

    def audit(self):
        for block, file in [(-1, "validation.npz"), (0, "training-000000.npz")]:
            with np.load(EPISODES / file) as saved:
                assert int(saved["length"]) == PASS
                for i in range(PASS):
                    k = f"{i}_"
                    index = CELLS.index(
                        (
                            int(saved[k + "room"]),
                            float(saved[k + "sigma"]),
                            int(saved[k + "obstacles"]),
                        )
                    )
                    (_, _, r, rm, _), ids, group = self.draw(block, index)
                    assert int(saved[k + "group"]) == group and np.array_equal(
                        saved[k + "ids"], ids
                    )
                    for j, ap in enumerate("AB"):
                        stored = saved[k + "ranges" + ap]
                        assert np.array_equal(stored, r[:, j, : stored.shape[-1]])
                        assert np.array_equal(saved[k + "count" + ap], rm[:, j].sum(-1))
        return {"identical_query_draws": 2 * PASS * N, "training_and_validation_xy_disjoint": True}

    def frames(self, row, rng=None, shared=False):
        v, vm, r, rm, y = row
        if rng is None:
            rot, shift = np.eye(3)[None], np.zeros((1, 3))
        else:
            count = 1 if shared else N
            rot = Rotation.random(count, random_state=rng).as_matrix()
            shift = rng.uniform(-self.extent, self.extent, (count, 3))
        # One common physical frame for both APs, both map choices and the target.
        verts = v[:, None] @ rot[None, :, None] + shift[None, :, None, None, :]
        verts = np.broadcast_to(verts, (2, N, 2, self.vmax, 3)).reshape(2 * N, 2, self.vmax, 3)
        mask = np.repeat(vm, N, axis=0)
        target = (y[:, None] @ rot).squeeze(1) + shift
        return (
            np.where(mask[..., None], verts, 0).astype(np.float32),
            mask,
            np.tile(r, (2, 1, 1)),
            np.tile(rm, (2, 1, 1)),
            np.tile(target, (2, 1)).astype(np.float32),
        )

    def batches(self, start):
        assert start % PASS == 0
        block, phase = divmod(start, FRESH)
        order = np.random.default_rng(120900000 + (block + 1) * 1000).permutation(PASS)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, block, phase]))
        for i in rng.permutation(order):
            yield self.frames(self.draw(block, int(i))[0], rng)

    def panel(self, block, seed):
        rng = None if seed is None else np.random.default_rng(seed)
        return [self.frames(self.draw(block, i)[0], rng) for i in range(PASS)]

    def tiny(self):
        row = self.draw(0, CELLS.index((0, 0.1, 1)))[0]
        return self.frames(row, np.random.default_rng(1412), shared=True)


if __name__ == "__main__":
    d = Data()
    print(d.audit(), d.extent)
    for x in (d.tiny(), next(d.batches(0)), d.panel(-1, None)[0]):
        print([i.shape for i in x], x[-1][:N].std(0), x[3].sum(-1)[:N].tolist())
        assert np.array_equal(x[-1][:N], x[-1][N:])
    row = d.draw(0, 0)[0]
    original, changed = d.frames(row), d.frames(row, np.random.default_rng(42))

    def distances(b):
        return np.linalg.norm(b[0] - b[-1][:, None, None, :], axis=-1)[b[1]]

    np.testing.assert_allclose(distances(original), distances(changed), atol=1e-5)
    assert np.array_equal(original[2], changed[2])
