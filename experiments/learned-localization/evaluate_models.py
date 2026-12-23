"""Replay the released models, with optional classical and oracle checks, in centimetres."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from localization_bundle import ARMS, CACHE, REFERENCE, model, prepare


def rectangle():
    from indoor_vt.science.models import Ragged, Survey

    def survey(f, key):
        return Survey(
            f[key + "xyz"],
            {a: Ragged(f[key + a + "values"], f[key + a + "offsets"]) for a in "AB"},
            f[key + "ids"],
        )

    for path in sorted((CACHE / "rectangle").glob("case-*.npz")):
        with np.load(path) as f:
            obs = survey(f, "q")
            panel, sigma, mask, rep = [f[k].item() for k in ("track", "sigma", "mask", "draw")]
            starts = f["mapx"]
            rng = np.random.default_rng([20261215, int(panel == "objects")])
            cube = (f["center"] + rng.uniform(-5, 5, starts.shape)).astype("f")
            off = f["offsets"]
            matches = [(f["anchors"][i:j], f["distances"][i:j]) for i, j in zip(off, off[1:])]
        with np.load(path.parent / f"s{sigma:g}-r{rep}.npz") as f:
            refs = survey(f, "ref")
            sources = [{a: f[p + a] for a in "AB"} for p in ("star", "mp", "oracle")]
        # Keep the original variable widths and float32 roundoff for the networks.
        n = len(starts)
        ranges = torch.zeros(
            n, 2, max(int(np.diff(c.offsets).max()) for c in obs.channels.values())
        )
        valid = torch.zeros_like(ranges, dtype=torch.bool)
        pts = torch.zeros(2, max(map(len, sources[0].values())), 3)
        mask_v = torch.zeros(pts.shape[:-1], dtype=torch.bool)
        for j, ap in enumerate("AB"):
            v = sources[0][ap]
            pts[j, : len(v)] = torch.as_tensor(v)
            mask_v[j, : len(v)] = True
            for i in range(n):
                vals = obs.channels[ap][i]
                ranges[i, j, : len(vals)] = torch.as_tensor(vals)
                valid[i, j, : len(vals)] = True
        batch = (ranges, valid, pts, mask_v, torch.Tensor(starts), torch.Tensor(obs.xyz))
        meta = [
            dict(
                track=panel,
                sigma_m=sigma,
                obstacles=mask.bit_count(),
                obstacle_mask=mask,
                draw=rep,
                query_id=int(i),
            )
            for i in obs.position_ids
        ]
        yield meta, batch, cube, None, (obs, refs, starts, sources, matches)


def validation(classical):
    from archive_cases import Cases
    from archive_xyz_data import CELLS, Data
    from cube_start_arm import starts
    from oracle_recurrent_geometry import correspondences
    from train_recurrent_archive import Episodes

    episodes = Episodes()
    rows = episodes.store.batches("validation")
    cubes = starts(np.array([int(r["room"]) for r in rows]), -1, 0)
    np.testing.assert_array_equal(
        cubes,
        np.load(
            CACHE
            / "lea-geometry-ablations/overnight-architecture-search/arms/depth3-random-cube/fixed-random-starts.npy"
        ),
    )
    data = Data()
    data.extent = 5.0
    panel = data.panel(-1, 14122026)
    cases = Cases() if classical else None
    for row, cube in zip(rows, cubes, strict=True):
        r, s, o = int(row["room"]), float(row["sigma"]), int(row["obstacles"])
        a, ma, v, vm, x, y = episodes.pack(row, "cpu")
        batch = a, ma, v[1], vm[1], x, y
        idx = CELLS.index((r, s, o))
        np.testing.assert_array_equal(row["ids"], data.draw(-1, idx)[1])
        xyz = tuple(torch.as_tensor(z[len(x) :]) for z in panel[idx])
        meta = [
            dict(room=("R1", "R2", "L")[r], sigma_m=s, obstacles=o, query_id=int(i))
            for i in row["ids"]
        ]
        extra = None
        if classical:
            _, _, indices = correspondences(cases, episodes, row, return_indices=True)
            extra = (r, s, row, cases, indices[0], v[0], vm[0])
        yield meta, batch, cube, xyz, extra


def refine(net, x, v, vm, a, ma):
    a = a.flatten(0, 1)
    ma = ma.flatten(0, 1).clone()
    mb = vm.flatten(0, 1).clone()
    active = ma.any(1) & mb.any(1)
    keep = mb & active[:, None]
    ma[:, 0] |= ~active
    mb[:, 0] |= ~active
    fixed = (a, ma, v, mb, keep)
    cache = net.query_once(a, ma)
    for _ in range(net.cfg.steps):
        x = x + net.move(x, fixed, cache)
    return x


@torch.inference_mode()
def predict(nets, batch, cube, xyz, device):
    a, ma, v, vm, x, y = [z.to(device) for z in batch]
    inputs = v.expand(len(x), -1, -1, -1), vm.expand(len(x), -1, -1), a, ma
    # True starts are an independent diagnostic and never enter the ordinary rollout.
    out = {"map": (x - y).norm(dim=-1)}
    for name in ("uniform", "random", "sparse", *ARMS):
        start = torch.as_tensor(cube, device=device) if name == "random" else x
        pred = refine(nets[name], start, *inputs)
        out[name] = (pred - y).norm(dim=-1)
        if name in ARMS or name == "sparse":
            out[name + "_drift"] = (refine(nets[name], y, *inputs) - y).norm(dim=-1)
    if xyz is not None:
        *inputs, y = [z.to(device) for z in xyz]
    start = nets["joint"].xyz(*inputs)
    out["xyz"] = (start - y).norm(dim=-1)
    for name in ("joint", "frozen"):
        out[name] = (refine(nets[name].refiner, start, *inputs) - y).norm(dim=-1)
    values = torch.stack(list(out.values())).double().cpu().numpy() * 100
    if not np.isfinite(values).all():
        raise ValueError("Non-finite distances")
    return dict(zip(out, values))


def rows(file):
    with (REFERENCE / file).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def stats(values):
    return np.mean(values), np.percentile(values, 90)


def report(observed, known, tol):
    ref = rows("validation-queries.csv" if known else "rectangle-queries.csv")
    assert len(observed) == len(ref) == (576 if known else 1800)
    for r, original in zip(observed, ref, strict=True):
        for k in (
            "query_id",
            "obstacles",
            "sigma_m",
            *(("room",) if known else ("track", "obstacle_mask", "draw")),
        ):
            if str(r[k]) != original[k]:
                raise ValueError((k, r[k], original[k]))
    if not known:
        extra = rows("sparsemax-rectangle.csv")
        keys = ("track", "sigma_m", "obstacle_mask", "draw", "query_id")
        index = {tuple(r[k] for k in keys): r for r in extra}
        for row in ref:
            ab = index[tuple(row[k] for k in keys)]
            row.update(
                {
                    k.replace("parent", "sparse"): v
                    for k, v in ab.items()
                    if k.endswith("_cm") and k not in ("map_cm", "smart_cm")
                }
            )
    print("Mean / P90 (cm)", "known rooms" if known else "noise, obstacles", flush=True)
    summary = {r["model"].replace("parent", "sparse"): r for r in rows("sparsemax-validation.csv")}
    diffs = []
    for col in observed[0]:
        if not col.endswith("_cm"):
            continue
        estimates = np.array([r[col] for r in observed])
        if col in ref[0]:
            diff = abs(estimates - np.array([float(r[col]) for r in ref]))
            diffs.append((diff.mean(), col, diff.max()))
        name = col[:-3]
        if known and name in summary:
            m, p = stats(estimates)
            d = np.mean([r[name + "_drift_cm"] for r in observed])
            for val, k in ((m, "mean_cm"), (p, "p90_cm"), (d, "drift_cm")):
                diffs.append((abs(val - float(summary[name][k])), name + " " + k, 0.0))
        if "_drift" not in name:
            groups = [estimates] if known else [estimates[:520], estimates[520:]]
            print(f"{name:16}", "   ".join("%.4f / %.4f" % stats(g) for g in groups))
    print("Largest mean absolute deviation from published errors (cm)", max(diffs), flush=True)
    bad = [x for x in diffs if x[0] > tol]
    if bad:
        raise ValueError(f"Outside the {tol} cm mean absolute tolerance: {bad}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--panel", choices=["all", "validation", "rectangle"], default="all")
    parser.add_argument(
        "--classical", action="store_true", help="Recompute MAP, SMART-LEA and oracle rows too."
    )
    parser.add_argument("--output", type=Path, default=CACHE / "scores")
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(rectangle=args.panel != "validation")
    from replay_classical import Classical

    nets = {
        name: model(name).to(args.device)
        for name in ("uniform", "sparse", "random", "joint", "frozen", *ARMS)
    }
    for a, b in zip(nets["joint"].xyz.parameters(), nets["frozen"].xyz.parameters(), strict=True):
        assert torch.equal(a, b)
    args.output.mkdir(parents=True, exist_ok=True)
    for key in ("validation", "rectangle"):
        if args.panel not in ("all", key):
            continue
        known = key == "validation"
        stream = validation(args.classical) if known else rectangle()
        suite = Classical(known) if args.classical else None
        records = []
        print(f"Scoring {key} on {args.device}", flush=True)
        for batch_no, (meta, batch, cube, xyz, extra) in enumerate(stream, 1):
            errors = predict(nets, batch, cube, xyz, args.device)
            if suite:
                errors.update(suite.score(batch, extra))
            for i, r in enumerate(meta):
                r.update({k + "_cm": v[i] for k, v in errors.items()})
                records.append(r)
            if batch_no % 10 == 0:
                print(key, len(records), "queries", flush=True)
        with (args.output / (key + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
        report(records, known, 0.01)


if __name__ == "__main__":
    main()
