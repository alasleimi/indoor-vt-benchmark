# Imports follow the experiment path or thread setup.
# ruff: noqa: E402
import numpy as np
from pathlib import Path
import sys

path = Path(__file__).resolve().parent
sys.path.insert(0, str(path.parent))
from archive_paths import HERE, ARCH

a = np.load(path / "paired.npz")
y = a["errors_cm"][:, :, 1, :, -1]
with np.load(ARCH / "fingerprints.npz") as data:
    coords = {
        (int(group), int(key)): p
        for group, key, p, kind, split in zip(
            data["group"], data["position"], data["xyz"], data["kind"], data["split"]
        )
        if kind == 1 and split == 1
    }
cells = {}
with np.load(HERE / "lea-recurrent-rotated" / "episodes" / "validation.npz") as f:
    for i in range(int(f["length"])):
        p = str(i) + "_"
        key = int(f[p + "room"]), float(f[p + "sigma"]), int(f[p + "obstacles"])
        ids = f[p + "ids"]
        points = np.array([coords[int(f[p + "group"]), int(i)] for i in ids])
        np.testing.assert_allclose(points, f[p + "initial"] + f[p + "target"], atol=2e-6)
        cells[key] = (ids, points)
xyz = []
for cell, keys in zip(a["cells"], a["query_ids"]):
    orig, points = cells[tuple(cell)]
    np.testing.assert_array_equal(orig, keys)
    xyz.append(points)
xyz = np.array(xyz)
rooms = a["cells"][:, 0].astype(int)
rng = np.random.default_rng(20261220)
n = 10000
num = np.zeros((n, 3))
den = np.zeros(n)
unique = 0
for room in np.unique(rooms):
    ix = rooms == room
    d = (y[ix, 2, None, :] - y[ix][:, [1, 3, 0], :]).transpose(0, 2, 1).reshape(-1, 3)
    keys, idx = np.unique(xyz[ix].reshape(-1, 3), axis=0, return_inverse=True)
    idx = idx.flatten()
    unique += len(keys)
    counts = np.bincount(idx)
    sums = np.stack([np.bincount(idx, weights=k) for k in d.T], axis=-1)
    sample = rng.integers(len(keys), size=(n, len(keys)))
    num += sums[sample].sum(axis=1)
    den += counts[sample].sum(axis=1)
print(
    "distinct receivers",
    unique,
    "stratified paired bootstrap within each room. Frozen DirectXYZ + trained sparsemax minus MAP + sparsemax, XYZ + original, random + uniform, in cm.",
)
print(np.percentile(num / den[:, None], [2.5, 50, 97.5], axis=0))
print("combined by noise, true-only and reconstructed-only means")
for sigma in np.unique(a["cells"][:, 1]):
    b = a["errors_cm"][a["cells"][:, 1] == sigma, :3, :, :, -1].mean((0, 3))
    print(sigma, b.mean(1).round(2), b[:, 0].round(2), b[:, 1].round(2))
