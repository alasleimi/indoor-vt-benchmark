# Imports follow the experiment path or thread setup.
# ruff: noqa: E402
"""Warm single-thread inference timings with measured data ready, no sparsemax refinement."""

import os
import sys
import time
import hashlib
import io
import gc
import csv
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parent
os.chdir(root.parents[1])
sys.path.insert(0, str(root))
from archive_paths import HERE as root

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from archive_cases import score_matrix
from archive_xyz_data import EPISODES
from archive_xyz_model import DirectXYZ
from position_episodes import Measurements


def load_xyz():
    ckdir = root / "archive-frozen-xyz-sparsemax"
    blob = (ckdir / "parents" / "joint-194112.pt").read_bytes()
    assert (
        hashlib.sha256(blob).hexdigest()
        == "f3a72c10ac2ca9c0832b9f497f68061c8bff779235148cc05f86b270d44ef961"
    )
    weights = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)["model"]
    xyz = DirectXYZ(width=64, heads=4, depth=3, directions=False)
    xyz.load_state_dict({k[4:]: v for k, v in weights.items() if k.startswith("xyz.")})
    return xyz.eval()


def prep(m):
    items = {1: [], 8: []}
    surveys = {}
    with np.load(EPISODES / "validation.npz") as f:
        for i in range(int(f["length"])):
            key = str(i) + "_"
            room, sigma, obs, seed = (
                int(f[key + "room"]),
                float(f[key + "sigma"]),
                int(f[key + "obstacles"]),
                int(f[key + "seed"]),
            )
            rng = np.random.default_rng(seed)
            g = int(rng.choice(m.gids[1, room, obs]))
            pool = m.queries[1, g]
            q = m.cases.measure(pool[rng.choice(len(pool), 8, replace=False)], sigma, seed + 519743)
            np.testing.assert_array_equal(q.position_ids, f[key + "ids"])
            assert g == int(f[key + "group"])
            if (room, sigma) not in surveys:
                ref = m.cases.survey(room, sigma)
                with np.load(root / "archive-supplier" / f"r{room}_s{sigma:g}.npz") as vt:
                    aps = [vt[ap] for ap in "AB"]
                surveys[room, sigma] = ref, aps
            ref, aps = surveys[room, sigma]
            assert not set(map(tuple, q.xyz[:, :2])) & set(map(tuple, ref.xyz[:, :2]))
            nv = max(map(len, aps))
            v = torch.zeros(1, 2, nv, 3)
            mask = torch.zeros(1, 2, nv, dtype=torch.bool)
            for ap, z in enumerate(aps):
                v[0, ap, : len(z)] = torch.as_tensor(z)
                mask[0, ap, : len(z)] = True
            for b in items:
                for j in range(0, 8, b):
                    sub = q if b == 8 else q.select([j])
                    n = max(max(np.diff(ch.offsets)) for ch in sub.channels.values())
                    r = torch.zeros(b, 2, n)
                    rm = torch.zeros_like(r, dtype=torch.bool)
                    for a, ap in enumerate("AB"):
                        for k in range(b):
                            peaks = sub.channels[ap][k]
                            r[k, a, : len(peaks)] = torch.as_tensor(peaks)
                            rm[k, a, : len(peaks)] = True
                    inputs = (v.expand(b, -1, -1, -1), mask.expand(b, -1, -1), r, rm)
                    items[b].append(
                        (room, sigma, obs, i, j, sub, ref, inputs, f[key + "initial"][j : j + b])
                    )
    print(
        "survey sizes/VT counts",
        [(k, len(ref.xyz), list(map(len, aps))) for k, (ref, aps) in surveys.items()],
        flush=True,
    )
    return items


@torch.inference_mode()
def run():
    model = load_xyz()
    m = Measurements()
    print(
        "torch",
        torch.__version__,
        "parameters",
        sum(p.numel() for p in model.parameters()),
        "MPUrge-MAP",
        m.params,
        flush=True,
    )
    trials = prep(m)
    rng = np.random.default_rng(20261220)
    clock = time.perf_counter_ns
    results = []

    def measure(case, reverse):
        room, sigma, obs, i, j, q, ref, inputs, init = case
        b = len(q.xyz)
        if reverse:
            t = clock()
            pred = model(*inputs)
            dx = clock() - t
        t = clock()
        scores = score_matrix(q, ref, m.params, bound_minima=True)
        mid = clock()
        pos = np.asarray([m.estimator.estimate(ref.xyz, row).xyz for row in scores])
        end = clock()
        if not reverse:
            a = clock()
            pred = model(*inputs)
            dx = clock() - a
        if not np.allclose(init, pos, atol=2e-6, rtol=0):
            raise RuntimeError(("MPUrge-MAP mismatch", np.max(abs(init - pos))))
        dist = np.linalg.norm(q.xyz - pred.numpy(), axis=1).mean() * 100
        return [
            room,
            sigma,
            obs,
            i,
            j,
            b,
            len(ref.xyz),
            int(inputs[1][0].sum()),
            int(inputs[3].sum()) / b,
            dist,
            dx / 1e6 / b,
            (end - t) / 1e6 / b,
            (mid - t) / 1e6 / b,
            (end - mid) / 1e6 / b,
        ]

    for b in (1, 8):
        for i in range(12 if b == 1 else 4):
            measure(trials[b][i * 3], i % 2)
    print("warmed", flush=True)
    gc.collect()
    gc.disable()
    for rep, b in [(0, 1), (0, 8), (1, 1), (2, 1)]:
        rows = []
        for k in rng.permutation(len(trials[b])):
            rows.append(measure(trials[b][k], (int(k) + rep) % 2))
        results.extend([[rep, *row] for row in rows])
        a = np.array(rows)
        print(
            "batch",
            b,
            "rep",
            rep,
            "error_cm",
            a[:, 9].mean(),
            "mean",
            a[:, 10:].mean(0),
            "median",
            np.median(a[:, 10:], axis=0),
            "p90",
            np.percentile(a[:, 10:], 90, axis=0),
            flush=True,
        )
        with (out / "time_cpu.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                "pass room sigma obstacles cell index batch refs vts query_peaks xyz_error_cm xyz_ms mpurge_map_ms matching_ms knn_ms".split()
            )
            w.writerows(results)
    gc.enable()


if __name__ == "__main__":
    run()
