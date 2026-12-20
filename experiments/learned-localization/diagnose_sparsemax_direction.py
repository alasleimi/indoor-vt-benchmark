"""Evaluate the frozen random-cube initializer followed by sparsemax, paired with MAP."""

import numpy as np
import torch
from train_recurrent_archive import Episodes, expand
import recurrent_geometry_models as gm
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


out = DEST / "cube-sparsemax-eval"


@torch.inference_mode()
def run():
    panel, rows = geo.val_panel(Episodes(), "cpu")
    init = np.load(HOME / "fixed-random-starts.npy")
    np.testing.assert_array_equal(init, starts(np.array([int(r["room"]) for r in rows]), -1, 0))
    torch.cuda.set_per_process_memory_fraction(0.03)
    sp, spu, spv = model(out / "sparse355392.pt")
    rl, rlu, rlv = model(out / "cube423360.pt")
    assert spu == 355392 and rlu == 423360
    print("CUDA", torch.cuda.get_device_name(), spu, rlu, flush=True)
    old = gm.masked_sparsemax
    weights = []

    def capture(logits, valid):
        w = old(logits, valid)
        weights.append(w)
        return w

    gm.masked_sparsemax = capture
    saved = []
    logs = []
    for i, raw in enumerate(panel):
        b = tuple(z.to("cuda") for z in raw)
        _, y, fixed = expand(b)
        x0 = torch.as_tensor(init[i], device="cuda").repeat(4, 1)

        def advance(m, x, fixed):
            cache = m.query_once(*fixed[:2])
            positions = [x]
            for j in range(5):
                x = x + m.move(x, fixed, cache)
                positions.append(x)
            return torch.stack(positions)

        rand = advance(rl, x0, fixed)[-1, 16:24]
        # All probe lanes use the same reconstructed map and query.
        q, mask, points, valid, keep = fixed
        fixed = (
            q,
            mask,
            points[16:24].repeat(4, 1, 1, 1),
            valid[32:48].repeat(4, 1),
            keep[32:48].repeat(4, 1),
        )
        m = b[4]
        truth = b[5]
        re, me = rand - truth, m - truth
        rn, mn = re.norm(dim=1, keepdim=True), me.norm(dim=1, keepdim=True)
        cross_a = re / rn.clamp_min(1e-8) * mn
        cross_b = me / mn.clamp_min(1e-8) * rn
        # The second set flips each error vector across the true position.
        plus = torch.cat([re, me, cross_a, cross_b])
        probes = []
        diags = []
        for sign in [1, -1]:
            weights.clear()
            x = torch.cat([rand, m, truth + cross_a, truth + cross_b]) if sign == 1 else y - plus
            xx = advance(sp, x, fixed)
            probes.append((xx - y).reshape(6, 4, 8, 3))
            w = weights[0]
            vt = fixed[2].flatten(1, 2)
            v = x[:, None, :] - vt
            direction = v / v.norm(dim=2, keepdim=True).clamp_min(1e-8)
            uu = (x - y) / (x - y).norm(dim=1, keepdim=True).clamp_min(1e-8)
            proj = (direction * uu[:, None, :]).sum(2).square()
            a = fixed[-1].reshape(len(x), -1)
            diags.append(
                torch.stack(
                    [
                        (w > 0).sum(1),
                        1 / w.square().sum(1),
                        w.max(1).values,
                        (w * proj).sum(1),
                        (a * proj).sum(1) / a.sum(1),
                    ],
                    dim=-1,
                ).reshape(4, 8, -1)
            )
        saved.append(torch.cat(probes, dim=1).cpu().numpy())
        logs.append(torch.cat(diags, dim=0).cpu().numpy())
        if (i + 1) % 18 == 0:
            print("cells complete", i + 1, flush=True)
    errvec = np.stack(saved).astype(float) * 100.0
    assert np.isfinite(errvec).all()
    ref = np.load(out / "paired-419616-423360-355392.npz")["errors_cm"]
    for k, j in [(0, 1), (1, 2)]:
        print(
            "max deviation cm",
            np.abs(np.linalg.norm(errvec[:, :, k], axis=-1) - ref[:, j, :, 1, 1 - k]).max(),
        )
    np.savez_compressed(
        out / "direction-423360-355392.npz",
        vectors_cm=errvec,
        stats=np.stack(logs),
        lanes=[
            "random",
            "map",
            "randomDirMapRadius",
            "mapDirRandomRadius",
            "-random",
            "-map",
            "-randomDirMapRadius",
            "-mapDirRandomRadius",
        ],
        stats_keys=["support", "effective", "peak_weight", "weighted_proj2", "mean_proj2"],
    )
    print(
        "start, first, final cm", np.linalg.norm(errvec, axis=-1).mean((0, 3))[[0, 1, 5]].round(3)
    )


if __name__ == "__main__":
    run()
