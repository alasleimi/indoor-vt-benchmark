# Imports follow the experiment path or thread setup.
# ruff: noqa: E402
"""Paired CPU validation at the saved best checkpoints. Run with the CPU benchmark environment."""

import csv
import json
import sys
import os
import hashlib
import io
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parent
os.chdir(root.parents[1])
sys.path.insert(0, str(root))
from archive_paths import HERE as root

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.spatial.transform import Rotation
import torch

torch.set_num_threads(1)
from archive_xyz_data import Data, CELLS, N, EPISODES
from archive_xyz_model import DirectXYZ
from recurrent_geometry_models import Config, Updater

arms = root / "lea-geometry-ablations" / "overnight-architecture-search" / "arms"
branch = root / "archive-frozen-xyz-sparsemax"
files = {}


def load(f):
    b = f.read_bytes()
    ck = torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
    files[str(f.relative_to(root))] = {
        "sha256": hashlib.sha256(b).hexdigest(),
        "updates": ck["updates"] if "updates" in ck else ck["state"]["updates"],
    }
    return ck


def updater(cfg, weights):
    m = Updater(Config(**cfg)).eval()
    m.load_state_dict(weights)
    assert m.cfg.steps == 5
    return m


def trace(m, starts, v, vm, r, rm, y):
    # Same 5-step rollout as the frozen-XYZ trainer, without exact starts.
    k = len(starts)
    x = torch.cat(starts)
    a = r.repeat(k, 1, 1).flatten(0, 1)
    ma = rm.repeat(k, 1, 1).flatten(0, 1)
    mb = vm.repeat(k, 1, 1).flatten(0, 1)
    active = ma.any(1) & mb.any(1)
    keep = mb & active[:, None]
    mb[:, 0] |= ~active
    ma[:, 0] |= ~active
    fixed = a, ma, v.repeat(k, 1, 1, 1), mb, keep
    cache = m.query_once(a, ma)
    locations = [x]
    for _ in range(5):
        x = x + m.move(x, fixed, cache)
        locations.append(x)
    return (
        (torch.stack(locations, dim=-2).view(k, 2 * N, 6, 3) - y[None, :, None, :])
        .norm(dim=-1)
        .reshape(k, 2, N, 6)
        .numpy()
    )


@torch.inference_mode()
def run():
    c = load(arms / "depth3-random-cube" / "best.pt")
    s = load(branch / "parents" / "sparsemax-425664.pt")
    z = load(branch / "best.pt")
    assert not z["config"]["refiner_frozen"] and z["config"]["xyz_parent"] == 194112
    cube = updater(c["config"], c["model"])
    sp = updater(s["config"], s["model"])

    def part(p):
        return {k[len(p) :]: val for k, val in z["model"].items() if k.startswith(p)}

    xyz = DirectXYZ(**z["config"]["xyz"]).eval()
    xyz.load_state_dict(part("xyz."))
    ft = updater(z["config"]["refiner"], part("refiner."))
    assert (
        cube.cfg.solver == "radial" and sp.cfg.solver == ft.cfg.solver == "transfer-sparse-radial"
    )
    print(files, flush=True)
    data = Data()
    print(data.audit(), flush=True)
    random = np.load(arms / "depth3-random-cube" / "fixed-random-starts.npy")
    rows = {}
    with np.load(EPISODES / "validation.npz") as f:
        for i in range(len(CELLS)):
            p = f"{i}_"
            cell = int(f[p + "room"]), float(f[p + "sigma"]), int(f[p + "obstacles"])
            raw, ids, grp = data.draw(-1, CELLS.index(cell))
            assert grp == int(f[p + "group"]) and np.array_equal(ids, f[p + "ids"])
            np.testing.assert_allclose(f[p + "initial"] + f[p + "target"], raw[-1], atol=2e-6)
            rows[cell] = raw, ids, random[i], f[p + "initial"]
    assert len(rows) == len(CELLS) == 72
    data.extent = 5.0
    seed = z["config"]["validation_seed"]
    rng = np.random.default_rng(seed)
    same = np.random.default_rng(seed)
    methods = [
        "Random + uniform",
        "MPUrge-MAP + sparsemax",
        "Frozen DirectXYZ + trained sparsemax",
        "Frozen DirectXYZ + original sparsemax",
        "Random + original sparsemax",
    ]
    E = []
    for j, key in enumerate(CELLS):
        raw, ids, rand, mp = rows[key]
        batch = [torch.as_tensor(t) for t in data.frames(raw, rng)]
        rot = Rotation.random(N, random_state=same).as_matrix()
        shift = same.uniform(-data.extent, data.extent, (N, 3))

        def trans(x):
            return torch.as_tensor(
                np.tile((x[:, None] @ rot).squeeze(1) + shift, (2, 1)), dtype=torch.float32
            )

        torch.testing.assert_close(batch[-1], trans(raw[-1]))
        start = xyz(*batch[:-1])
        a = trace(cube, [trans(rand)], *batch)
        b = trace(sp, [trans(mp), start, trans(rand)], *batch)
        d = trace(ft, [start], *batch)
        E.append(np.concatenate([a, b[:1], d, b[1:]], axis=0))
    E = np.array(E, dtype=np.float64) * 100  # cm, cells x method x map x query x step
    assert np.isfinite(E).all()
    print("means", E.mean((0, 3))[:, :, -1], flush=True)
    for i, expected in enumerate(
        [
            c["state"]["history"][-1]["reconstructed_random_start_m"],
            s["state"]["history"][-1]["reconstructed_map_start_m"],
            z["best"]["reconstructed_m"],
        ]
    ):
        np.testing.assert_allclose(E[:, i, 1, :, -1].mean(), 100 * expected, atol=0.005)
    np.testing.assert_allclose(E[:, 2, 0, :, -1].mean(), 100 * z["best"]["true_m"], atol=0.005)
    np.savez_compressed(
        out / "paired.npz",
        errors_cm=E,
        cells=CELLS,
        methods=methods,
        query_ids=[rows[k][1] for k in CELLS],
    )
    (out / "checkpoints.json").write_text(json.dumps(files, indent=2))
    with (out / "comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["VT map", "Group", "Value", "Query draws", "Step", *methods])
        for mi, name in [(1, "Reconstructed"), (0, "True"), (None, "Mean of both")]:
            e = E[:, :, mi] if mi is not None else E.mean(2)
            for dim, label in [(None, "All"), (1, "Noise (m)"), (2, "Obstacles"), (0, "Room")]:
                for val in ["All"] if dim is None else sorted(set(x[dim] for x in CELLS)):
                    idx = np.array([dim is None or x[dim] == val for x in CELLS])
                    avg = e[idx].mean((0, 2))
                    value = ["R1", "R2", "L"][val] if dim == 0 else val
                    for t in range(6):
                        row = [name, label, value, int(idx.sum()) * N, t, *np.round(avg[:, t], 5)]
                        w.writerow(row)
                        if (mi == 1 and (t == 5 or dim is None)) or (
                            mi != 1 and dim is None and t == 5
                        ):
                            print(row)
    print(
        "paired wins, ties",
        int((E[:, 2, 1, :, -1] < E[:, 1, 1, :, -1]).sum()),
        int((E[:, 2, 1, :, -1] == E[:, 1, 1, :, -1]).sum()),
    )


if __name__ == "__main__":
    run()
