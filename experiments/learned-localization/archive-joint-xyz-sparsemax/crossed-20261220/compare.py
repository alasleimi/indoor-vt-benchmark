# Imports follow the experiment path or thread setup.
# ruff: noqa: E402
"""Cross frozen initializers and sparsemax refiners on matched archive validation draws.
Run from the repository root with CUDA-enabled PyTorch.
Only writes alongside this file. No training or updates to checkpoint files.
"""

import io
import sys
import hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
from archive_paths import HERE as BASE
import train_joint_xyz_sparse as t
from archive_xyz_data import Data, CELLS, PASS, N, EPISODES
from archive_xyz_model import DirectXYZ
from recurrent_geometry_models import Config, Updater


def read(path):
    raw = path.read_bytes()
    print(path.name, hashlib.sha256(raw).hexdigest(), flush=True)
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)


def make_data():
    data = Data()
    assert data.audit()["training_and_validation_xy_disjoint"]
    with np.load(EPISODES / "validation.npz") as f:
        rows = {}
        for i in range(PASS):
            k = str(i) + "_"
            cell = int(f[k + "room"]), float(f[k + "sigma"]), int(f[k + "obstacles"])
            raw, ids, grp = data.draw(-1, CELLS.index(cell))
            x = f[k + "initial"]
            assert grp == int(f[k + "group"]) and np.array_equal(ids, f[k + "ids"])
            np.testing.assert_allclose(x + f[k + "target"], raw[-1], atol=2e-6)
            rows[cell] = raw, ids, x
    assert len(rows) == len(CELLS)
    return data, [rows[c] for c in CELLS]


def inputs(data, rows, seed, extent):
    rng = None if seed is None else np.random.default_rng(seed)
    same = None if seed is None else np.random.default_rng(seed)
    data.extent = extent
    for raw, ids, x in rows:
        v, vm, r, rm, y = data.frames(raw, rng)
        if same is not None:
            rot = Rotation.random(N, random_state=same).as_matrix()
            shift = same.uniform(-extent, extent, (N, 3))

            def trans(z):
                return (z[:, None] @ rot).squeeze(1) + shift

            np.testing.assert_allclose(trans(raw[-1]), y[:N], atol=2e-6)
            x = trans(x)
        yield v, vm, r, rm, y, np.tile(x, (2, 1)).astype(np.float32)


def evaluate(batch, initializers, refiners):
    v, vm, r, rm, y, map_x = batch
    starts = torch.stack([map_x] + [m(v, vm, r, rm) for m in initializers])
    # order = start, paired map, query. The target is used only for the error.
    mult = len(starts)
    a = r.repeat(mult, 1, 1).flatten(0, 1)
    ma = rm.repeat(mult, 1, 1).flatten(0, 1)
    points = v.repeat(mult, 1, 1, 1)
    safe = vm.repeat(mult, 1, 1).flatten(0, 1)
    active = ma.any(1) & safe.any(1)
    keep = safe & active[:, None]
    safe[:, 0] |= ~active
    ma[:, 0] |= ~active
    fixed = (a, ma, points, safe, keep)
    ans = []
    for updater in refiners:
        x = starts.flatten(0, 1)
        cache = updater.query_once(a, ma)
        for _ in range(5):
            x = x + updater.move(x, fixed, cache)
        ans.append(x.reshape_as(starts))
    loc = torch.stack([starts] + ans, dim=1)
    return (loc - y).norm(dim=-1).view(mult, len(refiners) + 1, 2, N) * 100


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.047)
    torch.manual_seed(t.SEED)
    data, rows = make_data()
    specs = [
        ("joint", t.VAL_SEED, 5.0),
        ("native", None, 0.0),
        ("original", t.VAL_SEED, data.extent),
    ]
    specs += [("fresh" + str(i), 2026122000 + i, 5.0) for i in range(8)]
    parent = t.pinned("xyz-755712.pt")
    orig = DirectXYZ()
    orig.load_state_dict(parent["model"])
    assert orig.directions and parent["updates"] == 755712
    initializers = [orig.cuda().eval()]
    frozen, cfg = t.from_parents()
    sp = read(
        BASE
        / "lea-geometry-ablations"
        / "overnight-architecture-search"
        / "arms"
        / "depth3-transfer-sparse"
        / "best.pt"
    )
    rec = Updater(Config(**sp["config"]))
    rec.load_state_dict(sp["model"])
    refiners = [frozen.refiner.eval(), rec.eval().cuda()]
    stamps = [parent["updates"], 392832, sp["state"]["updates"]]
    jstates = []
    for label in ("best", "latest"):
        ck = read(t.HOME / (label + ".pt"))
        joint = t.Joint(DirectXYZ(**t.XYZ_CONFIG), Updater(Config(**cfg)))
        joint.load_state_dict(ck["model"])
        joint.cuda().eval()
        assert not joint.xyz.directions
        initializers.append(joint.xyz)
        refiners.append(joint.refiner)
        stamps.append(ck["updates"])
        jstates.append(ck)
    print("original, fork sparse, best sparse, joint best, joint latest", stamps, flush=True)
    assert all((m.cfg.solver, m.cfg.steps) == ("transfer-sparse-radial", 5) for m in refiners)
    arr = next(inputs(data, rows, *specs[0][1:]))
    static = tuple(torch.as_tensor(z, device="cuda") for z in arr)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            warm = evaluate(static, initializers, refiners)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = evaluate(static, initializers, refiners)
        graph.replay()
        torch.testing.assert_close(out, warm, rtol=2e-4, atol=0.002)
        all_err = []
        for tag, seed, extent in specs:
            batches = t.gpu(list(inputs(data, rows, seed, extent)))
            results = torch.empty((PASS, *out.shape), device="cuda")
            for i in range(PASS):
                for dest, src in zip(static, batches):
                    dest.copy_(src[i])
                graph.replay()
                results[i].copy_(out)
            a = results.cpu().numpy().astype(float)
            assert np.isfinite(a).all()
            mean = a.mean((0, 3, 4))
            print(
                tag,
                "all",
                mean.round(3),
                "reconstructed",
                a[:, :, :, 1].mean((0, 3)).round(3),
                flush=True,
            )
            if tag == "joint":
                ref = jstates[0]["best"]
                np.testing.assert_allclose(
                    mean[2, [0, 3]],
                    np.array([ref["xyz_error_m"], ref["final_m"]]) * 100,
                    atol=0.003,
                )
            if tag == "native":
                np.testing.assert_allclose(
                    mean[1, 0], 100 * parent["last"]["native"]["loss_m"], atol=0.002
                )
                np.testing.assert_allclose(
                    a[:, 0, 2, 1].mean(),
                    100 * sp["state"]["history"][-1]["reconstructed_map_start_m"],
                    atol=0.004,
                )
            if tag == "original":
                np.testing.assert_allclose(
                    mean[1, 0], 100 * parent["last"]["validation"]["loss_m"], atol=0.002
                )
            all_err.append(a)
            np.savez_compressed(
                OUT / "paired.npz",
                errors_cm=np.array(all_err),
                panels=[x[0] for x in specs[: len(all_err)]],
                initializers=["mpurge_map", "original", "joint_best", "joint_latest"],
                refiners=["none", "sparse_parent", "sparse_best", "joint_best", "joint_latest"],
                updates=stamps,
                cells=np.array(CELLS),
                ids=np.stack([z[1] for z in rows]),
            )
        print("reserved MiB", torch.cuda.max_memory_reserved() / 2**20)


if __name__ == "__main__":
    run()
