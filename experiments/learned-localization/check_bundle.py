"""Quick, offline validation of the release and the first batch of both panels."""

import csv

import numpy as np
import torch
from localization_bundle import ARMS, INDEX, REFERENCE, load, model, prepare


def main():
    torch.set_num_threads(1)
    prepare(rectangle=True)
    from archive_xyz_data import Data
    from evaluate_models import predict, rectangle, rows, validation
    from sparse_start_study import spec

    data = Data()
    print(data.audit())
    del data
    for name in INDEX["checkpoints"]:
        ck = load(name)
        assert bool(ck.get("optimizer")) == INDEX["checkpoints"][name]["optimizer"]
        model(name)
    with (REFERENCE / "selection.csv").open(newline="") as f:
        curve = list(csv.DictReader(f))
    for name, run in ARMS.items():
        history = [r for r in curve if r["model"] == name]
        assert [int(r["update"]) for r in history] == list(range(425664, 432577, 288))
        best = min(history, key=lambda r: float(r["map_cm"]))
        ck = load(name)
        assert ck["settings"] == spec(run)
        assert ck["state"]["parent_sha256"] == INDEX["checkpoints"]["sparse"]["sha256"]
        assert ck["state"]["updates"] == int(best["update"])
        assert [r for r in history if r["selected"] == "1"] == [best]
    print("All checkpoint hashes, model shapes, ablation settings and selection records OK")

    nets = {k: model(k) for k in ("uniform", "sparse", "random", "frozen", "joint", *ARMS)}
    for label, stream in (("validation", validation(False)), ("rectangle", rectangle())):
        meta, batch, cube, xyz, _ = next(stream)
        out = predict(nets, batch, cube, xyz, "cpu")
        ref = rows(label + "-queries.csv")[: len(meta)]
        assert [r["query_id"] for r in meta] == [int(r["query_id"]) for r in ref]
        if label == "rectangle":
            for r, ab in zip(ref, rows("sparsemax-rectangle.csv")):
                assert r["query_id"] == ab["query_id"]
                r.update(ab)
        for k, values in out.items():
            col = k + "_cm"
            if col in ref[0]:
                # The reference was scored on CUDA. Check the same per-column mean
                # absolute tolerance as the full replay, plus a 1 mm pointwise bound.
                delta = np.abs(values - [float(r[col]) for r in ref])
                assert delta.mean() <= 0.01 and delta.max() <= 0.1, (col, delta.mean(), delta.max())
        print(label, "first batch OK")


if __name__ == "__main__":
    main()
