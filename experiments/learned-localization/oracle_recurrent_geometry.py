"""True peak identities on the same archived episodes as the learned rollout."""

import csv
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from archive_cases import Cases
from train_recurrent_archive import Episodes, ROOT, block_path

OUT = ROOT.parent / "lea-geometry-ablations"


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def correspondences(cases, data, row, *, return_indices=False):
    room, group, split = (int(row[k]) for k in ("room", "group", "split"))
    sigma = float(row["sigma"])
    maps = data.maps(room, sigma, split == 0)
    ids = cases.joint_ids(group, 1, split)
    d = cases.data
    by_id = {int(d["position"][ia]): (ia, ib) for ia, ib in ids}
    pairs = [by_id[int(i)] for i in row["ids"]]
    np.testing.assert_allclose(
        d["xyz"][[i for i, j in pairs]], row["initial"] + row["target"], atol=2e-6
    )
    rng = np.random.default_rng(int(row["seed"]) + 519743)
    matched = [[([], []) for _ in pairs] for _ in maps]
    indices = [[([], []) for _ in pairs] for _ in maps] if return_indices else None
    supplied = np.zeros((len(maps), len(pairs)), dtype=int)
    for ap, name in enumerate("AB"):
        true = maps[0][ap]
        labels = {tuple(x.round(6)): i for i, x in enumerate(true)}
        assert len(labels) == len(true)
        catalogue = np.asarray(cases.catalog[str(group + ap)]["xyz"])
        physical = [labels.get(tuple(x.round(6)), -1) for x in catalogue]
        distance = cdist(maps[1][ap], true)
        ii, jj = linear_sum_assignment(
            np.where(distance <= 0.5, distance**2, 1.0 + max(distance.shape))
        )
        recovered = {j: i for i, j in zip(ii, jj) if distance[i, j] <= 0.5}
        for qi, pair in enumerate(pairs):
            idx = pair[ap]
            mask = d["mask"][idx]
            clean = d["ranges"][idx, mask]
            raw = clean + rng.normal(0, sigma, len(clean))
            order = np.flatnonzero(raw >= 0)
            order = order[np.argsort(raw[order], kind="stable")]
            a = raw[order]
            assert len(a) == int(row["count" + name][qi])
            np.testing.assert_array_equal(a.astype(np.float32), row["ranges" + name][qi, : len(a)])
            truth_ids = [physical[j] for j in d["source_ids"][idx, mask][order]]
            valid = [j for j in truth_ids if j >= 0]
            assert len(valid) == len(set(valid))
            for m in range(2):
                supplied[m, qi] += len(maps[m][ap]) if len(a) else 0
                v, r = matched[m][qi]
                for j, source in enumerate(truth_ids):
                    k = source if m == 0 else recovered.get(source, -1)
                    if k >= 0:
                        v.append(maps[m][ap][k])
                        r.append(a[j])
                        if return_indices:
                            indices[m][qi][ap].append((int(k), int(j)))
    if return_indices:
        return matched, supplied, indices
    return matched, supplied


def collect(block, data, cases):
    result = []
    for row in data.store.batches(block_path(block).stem):
        matched, supplied = correspondences(cases, data, row)
        for m, name in enumerate(("true", "reconstructed")):
            for i, (v, r) in enumerate(matched[m]):
                initial = row["initial"][i]
                truth = initial + row["target"][i]
                for start, x in (("MPUrge-MAP", initial), ("exact", truth)):
                    result.append(
                        (
                            dict(
                                room=int(row["room"]),
                                sigma=float(row["sigma"]),
                                obstacles=int(row["obstacles"]),
                                query=int(row["ids"][i]),
                                map=name,
                                start=start,
                                matched=len(r),
                                supplied=int(supplied[m, i]),
                            ),
                            np.asarray(x),
                            truth,
                            np.asarray(v).reshape(-1, 3),
                            np.asarray(r),
                        )
                    )
    return result


def arrays(cases):
    n = len(cases)
    k = max(len(c[-1]) for c in cases)
    v = np.zeros((n, k, 3))
    r = np.zeros((n, k))
    mask = np.zeros((n, k))
    for i, (_, _, _, sources, measured) in enumerate(cases):
        v[i, : len(measured)] = sources
        r[i, : len(measured)] = measured
        mask[i, : len(measured)] = 1
    return (
        np.stack([c[1] for c in cases]),
        np.stack([c[2] for c in cases]),
        v,
        r,
        mask,
        np.array([c[0]["supplied"] for c in cases]),
    )


def solve(arr, method, parameter=1.0, steps=10):
    x, y, v, r, mask, supplied = arr
    count = mask.sum(1).clip(1)
    errors = [np.linalg.norm(x - y, axis=1)]
    for t in range(steps):
        vec = x[:, None, :] - v
        dist = np.linalg.norm(vec, axis=-1)
        u = mask[:, :, None] * vec / dist.clip(1e-12)[:, :, None]
        gram = u.transpose(0, 2, 1) @ u / count[:, None, None]
        if t == 0:
            eig = np.linalg.eigvalsh(gram)
            ratio = eig[:, 0].clip(0) / eig[:, -1].clip(1e-12)
        b = (u * (r - dist)[:, :, None]).sum(1)
        if method == "gn":
            rhs = b / count[:, None]
            h = gram + parameter * np.eye(3)[None]
            step = (
                (np.linalg.pinv(h, hermitian=True) @ rhs[:, :, None])[:, :, 0]
                if parameter == 0
                else np.linalg.solve(h, rhs[:, :, None])[:, :, 0]
            )
        else:
            denominator = supplied.clip(1) if method == "radial" else count
            step = parameter * b / denominator[:, None]
        x = x + step
        errors.append(np.linalg.norm(x - y, axis=1))
    return np.stack(errors, axis=1), ratio


def main():
    OUT.mkdir(exist_ok=True)
    data = Episodes()
    archive = Cases()
    calibration = collect(0, data, archive)
    ca = arrays(calibration)
    knobs = {}
    trials = []
    scalar_grid = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    for method, grid in (
        ("radial_gain", scalar_grid),
        ("matched_gain", scalar_grid),
        ("gn", [0.0, 0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]),
    ):
        for p in grid:
            e, _ = solve(
                ca, {"radial_gain": "radial", "matched_gain": "matched", "gn": "gn"}[method], p, 5
            )
            loss = (e[:, 1:] + np.maximum(0, np.diff(e, axis=1))).mean()
            ordinary = [i for i, c in enumerate(calibration) if c[0]["start"] == "MPUrge-MAP"]
            trials.append(
                dict(method=method, value=p, loss_m=loss, map_start_step5_m=e[ordinary, 5].mean())
            )
        knobs[method] = min(
            (t for t in trials if t["method"] == method), key=lambda t: t["loss_m"]
        )["value"]
        knobs[method + "_position"] = min(
            (t for t in trials if t["method"] == method), key=lambda t: t["map_start_step5_m"]
        )["value"]
    cases = collect(-1, data, archive)
    arr = arrays(cases)
    _, cal_condition = solve(ca, "radial", steps=1)
    ordinary = [i for i, c in enumerate(calibration) if c[0]["start"] == "MPUrge-MAP"]
    thresholds = {
        k: np.quantile(v, [1 / 3, 2 / 3]).tolist()
        for k, v in (
            ("conditioning", cal_condition[ordinary]),
            ("matched", [calibration[i][0]["matched"] for i in ordinary]),
            ("supplied", [calibration[i][0]["supplied"] for i in ordinary]),
        )
    }

    def band(x, key):
        lo, hi = thresholds[key]
        return "low" if x <= lo else "middle" if x <= hi else "high"

    records = []
    for name, method, p in (
        ("radial", "radial", 1.0),
        ("matched_mean", "matched", 1.0),
        ("matched_gain", "matched", knobs["matched_gain"]),
        ("matched_position", "matched", knobs["matched_gain_position"]),
        ("calibrated_radial", "radial", knobs["radial_gain"]),
        ("GN", "gn", knobs["gn"]),
        ("radial_position", "radial", knobs["radial_gain_position"]),
        ("GN_position", "gn", knobs["gn_position"]),
        ("GN_undamped", "gn", 0.0),
    ):
        e, ratio = solve(arr, method, p)
        for i, (info, *_) in enumerate(cases):
            x = e[i, 0]
            init = (
                "exact"
                if info["start"] == "exact"
                else "<=0.1"
                if x <= 0.1
                else "0.1-0.3"
                if x <= 0.3
                else "0.3-0.5"
                if x <= 0.5
                else ">0.5"
            )
            records.append(
                dict(
                    **info,
                    method=name,
                    parameter=p,
                    conditioning=ratio[i],
                    initial_bin=init,
                    condition_bin=band(ratio[i], "conditioning"),
                    matched_bin=band(info["matched"], "matched"),
                    supplied_bin=band(info["supplied"], "supplied"),
                    **{f"e{t}": z for t, z in enumerate(e[i])},
                )
            )
    write_rows(OUT / "oracle-queries.csv", records)
    write_rows(OUT / "oracle-calibration.csv", trials)
    groups = {}
    for rec in records:
        for field in (
            "all",
            "sigma",
            "obstacles",
            "initial_bin",
            "condition_bin",
            "matched_bin",
            "supplied_bin",
        ):
            key = (rec["method"], rec["map"], rec["start"], field, str(rec.get(field, "all")))
            groups.setdefault(key, []).append(rec)
    summary = []
    for (m, mp, s, f, b), rs in groups.items():
        summary.append(
            dict(
                method=m,
                map=mp,
                start=s,
                stratum=f,
                bin=b,
                n=len(rs),
                **{f"step{t}_cm": 100 * np.mean([row[f"e{t}"] for row in rs]) for t in range(11)},
            )
        )
    write_rows(OUT / "oracle-summary.csv", summary)
    (OUT / "oracle-protocol.json").write_text(
        json.dumps(
            dict(
                knobs=knobs,
                tertiles=thresholds,
                query_count=len(cases) // 4,
                conditioning="smallest / largest eigenvalue of mean matched u u^T at initial position",
                mapping="by AP; reconstructed VT to true coordinate maximum cardinality at 0.5 m, squared-distance tiebreak",
                true_ids="archived simulator identities; noise, removal and sorting replayed and checked against every stored peak",
            ),
            indent=2,
        )
    )
    print(
        knobs,
        [
            (r["method"], r["map"], round(r["step5_cm"], 2))
            for r in summary
            if r["start"] == "MPUrge-MAP" and r["stratum"] == "all"
        ],
    )


if __name__ == "__main__":
    main()
