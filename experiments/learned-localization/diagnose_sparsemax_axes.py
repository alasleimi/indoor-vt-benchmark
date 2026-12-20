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
    torch.cuda.set_per_process_memory_fraction(0.03)
    sp, spu, spv = model(out / "sparse355392.pt")
    assert spu == 355392
    s = np.load(out / "direction-423360-355392.npz")["vectors_cm"]
    lengths = 0.01 * np.linalg.norm(s[:, 0, :2], axis=-1).mean(1)
    print("GPU:", torch.cuda.get_device_name(), spu, "radius", lengths.mean(), flush=True)
    records = []
    for i, raw in enumerate(panel):
        b = tuple(z.to("cuda") for z in raw)
        _, y, fixed = expand(b)
        q, mask, points, valid, keep = fixed
        # six matched starts for each query, use two batches of four paired lanes
        fixed = (
            q,
            mask,
            points[16:24].repeat(4, 1, 1, 1),
            valid[32:48].repeat(4, 1),
            keep[32:48].repeat(4, 1),
        )
        cache = sp.query_once(*fixed[:2])
        deltas = torch.as_tensor(lengths[i], device="cuda", dtype=torch.float32)
        traces = []
        for sign in [1, -1]:
            e = (
                torch.cat([torch.eye(3, device="cuda"), torch.zeros((1, 3), device="cuda")])[
                    :, None, :
                ]
                * deltas[None, :, None]
            )
            x = y + sign * e.flatten(0, 1)
            steps = [x]
            for j in range(5):
                x = x + sp.move(x, fixed, cache)
                steps.append(x)
            traces.append((torch.stack(steps) - y).reshape(6, 4, 8, 3))
        records.append(torch.cat(traces, dim=1).cpu().numpy())
    res = np.stack(records).astype(float) * 100.0
    assert np.isfinite(res).all()
    np.savez_compressed(out / "axes-423360-355392.npz", vectors_cm=res)
    print("mean cm", np.linalg.norm(res, axis=-1).mean((0, 3))[[0, 1, 5]].round(3))


if __name__ == "__main__":
    run()
