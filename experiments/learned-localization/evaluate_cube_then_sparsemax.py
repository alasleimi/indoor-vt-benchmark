"""Evaluate the frozen random-cube initializer followed by sparsemax, paired with MAP."""

import numpy as np
import torch
from train_recurrent_archive import Episodes, expand
from recurrent_geometry_models import Config, Updater
from overnight_architectures import DEST, original as geo
from cube_start_arm import HOME, starts

torch.set_num_threads(1)


def model(path):
    ck = torch.load(path, weights_only=False, map_location="cpu")
    m = Updater(Config(**ck["config"]))
    m.load_state_dict(ck["model"])
    assert m.cfg.steps == 5 and m.cfg.depth == 3
    return m.eval().to("cuda"), ck["state"]["updates"], ck["state"]["history"][-1]


@torch.inference_mode()
def run():
    panel, rows = geo.val_panel(Episodes(), "cpu")
    init = np.load(HOME / "fixed-random-starts.npy")
    np.testing.assert_array_equal(init, starts(np.array([int(r["room"]) for r in rows]), -1, 0))
    assert init.shape == (72, 8, 3)
    print("GPU:", torch.cuda.get_device_name(), torch.cuda.mem_get_info(), flush=True)
    torch.cuda.set_per_process_memory_fraction(0.03)
    sp, spu, spv = model(DEST / "arms" / "depth3-transfer-sparse" / "best.pt")
    rb, rbu, rbv = model(HOME / "best.pt")
    rl, rlu, rlv = model(HOME / "latest.pt")
    print("Sparsemax", spu, "Cube best", rbu, "Cube latest", rlu, flush=True)
    assert spu == spv["updates"] and rbu == rbv["updates"]
    er = []
    for i, raw in enumerate(panel):
        b = tuple(z.to("cuda") for z in raw)
        _, y, fixed = expand(b)
        x0 = torch.as_tensor(init[i], device="cuda").repeat(4, 1)
        mapx = b[4].repeat(4, 1)

        def advance(m, x):
            cache = m.query_once(*fixed[:2])
            positions = [x]
            for j in range(5):
                x = x + m.move(x, fixed, cache)
                positions.append(x)
            return positions

        def combine(a, b):
            return torch.stack(
                (a.reshape(2, 2, 8, 3)[:, 0], b.reshape(2, 2, 8, 3)[:, 1]), dim=1
            ).reshape(-1, 3)

        # Within each VT source use the two lanes for the two checkpoint versions.
        best = advance(rb, x0)
        latest = advance(rl, x0)
        chain = advance(sp, combine(best[-1], latest[-1]))
        # Baseline on the original MAP predictions, plus the same initializer for five more steps.
        ref = advance(sp, mapx)
        more = advance(rb, best[-1])

        def errors(xs):
            return (torch.stack(xs) - y).norm(dim=-1).reshape(len(xs), 2, 2, 8)

        er.append(
            torch.stack(
                [
                    errors([combine(x, z) for x, z in zip(best, latest)]),
                    errors(chain),
                    errors(ref),
                    errors(more),
                ]
            )
            .cpu()
            .numpy()
        )
    err = np.stack(er).astype(float) * 100  # cm, [cell, model, iter, source, version, query]
    assert np.isfinite(err).all()
    np.testing.assert_allclose(err[:, 0, -1], err[:, 1, 0], atol=0.0002)
    np.testing.assert_allclose(
        err[:, 0, -1, :, 0].mean((0, 2)),
        [rbv["error_trajectories_m"][k]["random"][-1] * 100 for k in ["true", "reconstructed"]],
        atol=0.003,
    )
    np.testing.assert_allclose(
        err[:, 2, -1, 1, 0].mean(), spv["reconstructed_map_start_m"] * 100, atol=0.003
    )
    print("GPU peak allocated MiB", round(torch.cuda.max_memory_allocated() / 2**20, 2))
    print("mean errors cm per step [true reconstructed pooled]")
    for who, j in [("random-best", 0), ("random-latest", 1)]:
        for idx, label in [
            (0, "initialization"),
            (1, "chain"),
            (2, "MAP + sparsemax"),
            (3, "5 more cube steps"),
        ]:
            if j and idx > 1:
                continue
            a = err[:, idx, :, :, j].mean(axis=(0, 3))
            print(who, label, np.column_stack([a, a.mean(1)]).round(3))
        print("improved", (err[:, 1, -1, :, j] < err[:, 1, 0, :, j]).mean((0, 2)).round(3))
        for sig in sorted(set(round(float(r["sigma"]), 3) for r in rows)):
            v = err[[round(float(r["sigma"]), 3) == sig for r in rows], 1, :, :, j].mean((0, 3))
            print(sig, v[[0, 5]].round(2).tolist())
    out = DEST / "cube-sparsemax-eval"
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / f"paired-{rbu}-{rlu}-{spu}.npz",
        errors_cm=err,
        rooms=[int(r["room"]) for r in rows],
        sigmas=[float(r["sigma"]) for r in rows],
        versions=[rbu, rlu, spu],
    )


if __name__ == "__main__":
    run()
