"""Evaluate the frozen random-cube initializer followed by sparsemax, paired with MAP."""

import numpy as np
import torch
from train_recurrent_archive import Episodes, expand
from recurrent_geometry_models import Config, Updater
from overnight_architectures import DEST, original as geo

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
    from archive_cases import Cases

    source = Cases()
    data = Episodes()
    torch.cuda.set_per_process_memory_fraction(0.03)
    sp, spu, spv = model(out / "sparse355392.pt")
    assert spu == 355392
    print("CUDA", torch.cuda.get_device_name(), spu, flush=True)
    s = np.load(out / "direction-423360-355392.npz")["vectors_cm"]
    result = []
    for i, (raw, row) in enumerate(zip(panel, rows)):
        start = s[i, 0, :2] / 100.0
        a, b = start
        true = raw[5].numpy().astype(float)
        np.testing.assert_allclose(true + b, raw[4].numpy(), atol=2.0e-6)
        ids_pool = source.joint_ids(int(row["group"]), 1, 1)
        lookup = {int(source.data["position"][r[0]]): r for r in ids_pool}
        ids = np.array([lookup[int(k)] for k in row["ids"]])
        np.testing.assert_allclose(source.data["xyz"][ids[:, 0]], true, atol=2.0e-6)
        sigma = float(row["sigma"])
        origseed = int(row["seed"]) + 519743

        def make_batch(seed):
            q = source.measure(ids, sigma, seed)
            newrow = dict(row)
            for ap in "AB":
                count = np.diff(q.channels[ap].offsets)
                rr = np.zeros((8, max(1, int(count.max()))), dtype=np.float32)
                for k, ct in enumerate(count):
                    rr[k, :ct] = q.channels[ap][k]
                newrow["ranges" + ap] = rr
                newrow["count" + ap] = count
                if seed == origseed:
                    np.testing.assert_array_equal(rr, row["ranges" + ap])
                    np.testing.assert_array_equal(count, row["count" + ap])
            return data.pack(newrow, "cpu")

        def recon(b):
            q, mask, points, valid, keep = expand(b)[2]
            return q, mask, points[16:24], valid[32:48], keep[32:48]

        def eval4(xs, bs):
            qs = [recon(batch) for batch in bs]
            pad = max(e[0].shape[-1] for e in qs)

            def stacked(j):
                z = [e[j][:16] if j < 2 else e[j] for e in qs]
                if j < 2:
                    z = [torch.nn.functional.pad(w, (0, pad - w.shape[1])) for w in z]
                return torch.cat(z).to("cuda")

            fixed = tuple(stacked(j) for j in range(5))
            y = torch.as_tensor(true, device="cuda", dtype=torch.float32).repeat(4, 1)
            x = torch.as_tensor(
                np.concatenate([true + e for e in xs]), device="cuda", dtype=torch.float32
            )
            cache = sp.query_once(*fixed[:2])
            positions = [x]
            for j in range(5):
                x = x + sp.move(x, fixed, cache)
                positions.append(x)
            return (torch.stack(positions) - y).reshape(6, 4, 8, 3).cpu().numpy()

        orig = make_batch(origseed)
        hybrid1 = np.column_stack((a[:, :2], b[:, 2]))
        hybrid2 = np.column_stack((b[:, :2], a[:, 2]))
        same = eval4([a, b, hybrid1, hybrid2], [orig] * 4)
        checks = [same]
        if sigma > 0:
            for j in range(2):
                new1 = make_batch(origseed + 10000000 * (2 * j + 1))
                new2 = make_batch(origseed + 10000000 * (2 * j + 2))
                checks.append(eval4([a, b, a, b], [new1, new1, new2, new2]))
        else:
            checks.extend([same[:, [0, 1, 0, 1]]] * 2)
        result.append(np.concatenate(checks, 1))
        if (i + 1) % 18 == 0:
            print("cells complete", i + 1, flush=True)
    res = np.stack(result).astype(float) * 100.0
    assert np.isfinite(res).all()
    print("max deviation cm", abs(res[:, :, :2] - s[:, :, :2]).max())
    np.savez_compressed(out / "reobserve-423360-355392.npz", vectors_cm=res)
    print(
        "original and hybrids then four fresh observations error",
        np.linalg.norm(res, axis=-1).mean((0, 3))[[0, 1, 5]].round(3),
    )


if __name__ == "__main__":
    run()
