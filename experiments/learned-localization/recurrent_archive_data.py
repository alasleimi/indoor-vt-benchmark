"""Archived-room query episodes and empty-survey maps for recurrent localization."""

import json
import os

import numpy as np

from archive_paths import ARCH, HERE
from position_episodes import Measurements, save
from recurrent_archive_maps import LEVELS


ROOT = HERE / "lea-recurrent-rotated"
DATA = ROOT / "episodes"
OBSTACLES = (0, 1, 3, 5)
CELLS = [(room, sigma, obs) for room in range(3) for sigma in LEVELS for obs in OBSTACLES]


def sources_path(room, sigma, train):
    return (
        HERE
        / "archive-supplier"
        / (("training-" if train and sigma else "") + f"r{room}_s{sigma:g}.npz")
    )


def block_path(block):
    return DATA / ("validation.npz" if block < 0 else f"training-{block:06}.npz")


def draw_block(measurements, block):
    split = int(block < 0)
    seed = 120900000 + (0 if split else (block + 1) * 1000)
    order = np.random.default_rng(seed).permutation(len(CELLS))
    rows = []
    for i in order:
        room, sigma, obstacles = CELLS[i]
        rows.append(
            measurements.draw(split, seed + int(i), 8, room=room, obs=obstacles, sigma=sigma)
        )
    assert all(float(r["survey_sigma"]) == float(r["sigma"]) for r in rows)
    return rows


class Writer:
    def __init__(self):
        self.data = Measurements()
        DATA.mkdir(parents=True, exist_ok=True)
        catalogue = {}
        d = self.data.cases.data
        groups = json.loads((ARCH / "groups.json").read_text())
        assert {g["room"] for g in groups} == {
            "rectangle_test_00",
            "rectangle_test_01",
            "L_test_00",
        }
        for room in range(3):
            ids = self.data.cases.joint_ids(room * 20, 0, 0)
            for j, ap in enumerate("AB"):
                observable = np.unique(d["source_ids"][ids[:, j]][d["mask"][ids[:, j]]])
                catalogue[f"{room}{ap}"] = np.asarray(
                    self.data.cases.catalog[str(room * 20 + j)]["xyz"]
                )[observable]
            which = d["group"] // 20 == room
            coords = [
                set(map(tuple, np.round(d["xyz"][which & (d["split"] == s), :2], 6)))
                for s in (0, 1)
            ]
            assert coords[0].isdisjoint(coords[1])
        temp = DATA / f"truth-{os.getpid()}.npz"
        np.savez(temp, **catalogue)
        temp.replace(DATA / "truth.npz")

    def make(self, block):
        path = block_path(block)
        if path.exists():
            return
        save(path, draw_block(self.data, block))
        print("prepared", path.name, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prefill", type=int, default=5)
    args = parser.parse_args()
    writer = Writer()
    for block in range(-1, args.prefill):
        writer.make(block)
