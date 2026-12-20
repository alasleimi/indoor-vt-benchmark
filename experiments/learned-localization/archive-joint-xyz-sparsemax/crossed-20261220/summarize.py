"""Aggregate paired mean Euclidean errors, in centimetres."""

import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
with np.load(root / "paired.npz") as f:
    a = f["errors_cm"]
    cells = f["cells"]
    starts = f["initializers"]
    finish = f["refiners"]
    names = list(f["panels"])
    upd = f["updates"]
assert len(names) == 11 and np.isfinite(a).all()
extra = a[3:]
print("stamps", upd)
print("extra XYZ gain over original, cm, paired by coordinate frames")
print((extra[:, :, 1, 0] - extra[:, :, 2, 0]).mean((1, 3)).round(2))
print("Difference in XYZ across 8 frames in each room by map")
for i in range(3):
    X = extra[:, cells[:, 0] == i]
    print(i, (X[:, :, 1, 0] - X[:, :, 2, 0]).mean((0, 1, 3)).round(3))
summary = [
    ("joint_validation", a[0]),
    ("native", a[1]),
    ("standalone_validation", a[2]),
    ("eight_extra_frames", extra.mean(0)),
]
groups = [("all", "all", np.ones(len(cells), bool))]
for k, col in enumerate(("room", "sigma_m", "obstacles")):
    for v in sorted(set(cells[:, k])):
        name = ["R1", "R2", "L"][int(v)] if k == 0 else "%g" % v
        groups.append((col, name, cells[:, k] == v))
with (root / "crossed-errors-cm.csv").open("w", newline="") as file:
    w = csv.writer(file)
    w.writerow(
        [
            "frame_set",
            "map",
            "group_by",
            "value",
            "queries",
            "initializer",
            "initializer_update",
            "none_cm",
            "sparse_parent_%d_cm" % upd[1],
            "sparse_standalone_best_%d_cm" % upd[2],
            "sparse_joint_best_%d_cm" % upd[3],
            "sparse_joint_latest_%d_cm" % upd[4],
        ]
    )
    for tag, panel in summary:
        for map_name, x in [
            ("combined", panel.mean(3)),
            ("true", panel[:, :, :, 0]),
            ("reconstructed", panel[:, :, :, 1]),
        ]:
            for col, val, mask in groups:
                m = x[mask].mean((0, 3))
                for init, stamp, res in zip(starts, ["", upd[0], upd[3], upd[4]], m):
                    w.writerow(
                        [tag, map_name, col, val, int(mask.sum()) * x.shape[-1], init, stamp]
                        + [f"{z:.5f}" for z in res]
                    )
                if tag == "eight_extra_frames" and col == "all":
                    print(map_name, m.round(3))
                if (
                    tag == "eight_extra_frames"
                    and map_name == "reconstructed"
                    and col in ("room", "sigma_m", "obstacles")
                ):
                    print(
                        col,
                        val,
                        "map original joint before and after best sparse",
                        m[:3, [0, 2]].T.round(3).flatten(),
                    )
print("reconstructed map condition means, across rooms")
for X in [a[0], extra.mean(0)]:
    reco = X[:, :, :, 1, :].reshape(3, 6, 4, 4, 5, 8).mean((0, 5))
    print(
        "joint beats original raw",
        np.sum(reco[:, :, 2, 0] < reco[:, :, 1, 0]),
        "of 24. With best sparse, joint beats MAP",
        np.sum(reco[:, :, 2, 2] < reco[:, :, 0, 2]),
        "of 24",
    )
