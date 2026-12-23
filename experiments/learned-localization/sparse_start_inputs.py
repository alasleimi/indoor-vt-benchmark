"""Reproduce the W24x3 exposure stream, pairing survey starts with each reconstructed VT map."""

import hashlib
import json
import time

import numpy as np
from archive_paths import HERE
from recurrent_archive_data import CELLS, LEVELS, Measurements, draw_block

ROOT = HERE / "sparsemax-start-loss-20261223"
BANK = HERE / "archive-joint-xyz-sparsemax/survey-draws"
FORK = 425664
PASS = len(CELLS)
FRESH = PASS * 4
SEED = 2026121805
ROOMS = ("rectangle_test_00", "rectangle_test_01", "L_test_00")
assert PASS == 72 and FORK % FRESH == 0


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def choices(block, phase):
    # Match the frozen twins' full-bank shuffling, indexed by absolute block.
    return {
        (r, level): int(np.random.default_rng([SEED, r, level, block, 617]).permutation(4)[phase])
        for r in range(3)
        for level in range(1, len(LEVELS))
    }


class Draws:
    def __init__(self):
        sample = self.m = Measurements()
        c = sample.cases
        events = json.loads((BANK / "activation.json").read_text())
        self.surveys = [{} for _ in range(4)]
        self.maps = {}
        self.fingerprints = {}
        for room in range(3):
            ids = c.joint_ids(room * 20, 0, 0)
            for level, sigma in enumerate(LEVELS):
                original = c.survey(room, sigma, training=True)
                self.surveys[0][True, room, sigma] = original
                if not level:
                    for alt in self.surveys[1:]:
                        alt[True, room, sigma] = original
                    continue
                for draw in range(1, 4):
                    name = f"r{room}-s{level}-draw{draw}"
                    path = BANK / (name + ".npz")
                    sha = digest(path)
                    assert sha == events[name]["sha256"]
                    self.fingerprints[name] = sha
                    with np.load(path) as f:
                        rec = json.loads(f["record"].item())
                        assert (
                            rec["seed"] == [SEED, room, level, draw] and rec["room"] == ROOMS[room]
                        )
                        assert rec["sigma"] == sigma and rec["copy"] == draw
                        self.maps[room, level, draw] = tuple(f[ap].astype("f") for ap in "AB")
                    ref = c.measure(ids, sigma, rec["seed"])
                    assert hashlib.sha256(ref.xyz.tobytes()).hexdigest() == rec["xyz_sha256"]
                    np.testing.assert_array_equal(original.xyz, ref.xyz)
                    assert all(
                        not np.array_equal(ref.channels[a].values, original.channels[a].values)
                        for a in "AB"
                    )
                    self.surveys[draw][True, room, sigma] = ref
        assert len(self.maps) == 45
        assert all(
            sorted(choices(FORK // FRESH, p)[r, level] for p in range(4)) == [0, 1, 2, 3]
            for r in range(3)
            for level in range(1, 6)
        )

    def block(self, block):
        assert block >= FORK // FRESH
        self.m.surveys = self.surveys[0]
        rows = draw_block(self.m, block)
        assert len(rows) == PASS and all(r["split"] == 0 and r["training_survey"] for r in rows)
        starts = np.stack([r["initial"] for r in rows]).astype("f")
        xs = [starts]
        for draw in range(1, 4):
            self.m.surveys = self.surveys[draw]
            new = starts.copy()
            for i, r in enumerate(rows):
                if not r["sigma"]:
                    continue
                q = self.m.draw(
                    0, r["seed"], 8, room=r["room"], obs=r["obstacles"], sigma=r["sigma"]
                )
                assert all(
                    np.array_equal(q[k], r[k])
                    for k in ("group", "ids", "rangesA", "rangesB", "countA", "countB")
                )
                np.testing.assert_allclose(
                    q["initial"] + q["target"], r["initial"] + r["target"], atol=2e-6
                )
                new[i] = q["initial"]
            xs.append(new)
        self.m.surveys = self.surveys[0]
        return rows, np.stack(xs)

    def read(self, block):
        if block == FORK // FRESH and (ROOT / "first-block.npz").exists():
            with np.load(ROOT / "first-block.npz") as data:
                assert data["block"].item() == block
                assert json.loads(data["maps"].item()) == self.fingerprints
                rows = [{} for _ in range(PASS)]
                for field in data.files:
                    if "_" in field:
                        i, k = field.split("_", 1)
                        rows[int(i)][k] = data[field]
                return rows, data["starts"]
        return self.block(block)


if __name__ == "__main__":
    tic = time.perf_counter()
    a = Draws()
    print("Verified", len(a.maps), "draws", time.perf_counter() - tic, flush=True)
    b = FORK // FRESH
    rows, x = a.block(b)
    print(
        "first training block",
        b,
        "elapsed",
        time.perf_counter() - tic,
        "changed starts",
        np.count_nonzero(np.any(x[1:] != x[0], axis=-1)),
    )
    np.savez_compressed(
        ROOT / "first-block.npz",
        starts=x,
        block=b,
        maps=json.dumps(a.fingerprints),
        **{f"{i}_{k}": v for i, r in enumerate(rows) for k, v in r.items()},
    )
    restored, y = a.read(b)
    assert np.array_equal(x, y) and all(
        np.array_equal(r[k], v) for r, row in zip(restored, rows) for k, v in row.items()
    )
    print("Round trip OK")
