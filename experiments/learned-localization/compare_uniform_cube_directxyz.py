import torch
import numpy as np
from train_recurrent_archive import Episodes
from recurrent_geometry_models import Config, Updater
from overnight_architectures import DEST, original as geo
from archive_paths import HERE
from archive_xyz_data import Data, CELLS
from archive_xyz_model import DirectXYZ

torch.set_num_threads(1)


def model(name):
    ck = torch.load(DEST / "arms" / name / "best.pt", map_location="cpu", weights_only=False)
    m = Updater(Config(**ck["config"]))
    m.load_state_dict(ck["model"])
    assert m.cfg.steps == 5 and m.cfg.depth == 3 and m.cfg.width == 24
    return m.eval().to("cuda"), ck["state"]["updates"], ck["state"]["history"][-1]


@torch.inference_mode()
def run():
    panel, rows = geo.val_panel(Episodes(), "cpu")
    print("GPU:", torch.cuda.get_device_name(), torch.cuda.mem_get_info(), flush=True)
    torch.cuda.set_per_process_memory_fraction(0.045)
    models = [model(n) for n in ("depth3", "depth3-random-cube")]
    ck = torch.load(HERE / "archive-direct-xyz" / "best.pt", map_location="cpu", weights_only=False)
    xyz = DirectXYZ(width=64, heads=4, depth=3)
    xyz.load_state_dict(ck["model"])
    xyz = xyz.eval().cuda()
    xyzdata = Data()
    print("ckpt updates", [r[1] for r in models], ck["updates"], flush=True)
    err = []
    ls = []
    pos = []
    sigmas = []
    obs = []
    for j, (raw, row) in enumerate(zip(panel, rows)):
        cell = (int(row["room"]), float(row["sigma"]), int(row["obstacles"]))
        i = CELLS.index(cell)
        sigmas.append(cell[1])
        obs.append(cell[2])
        ds, ids, grp = xyzdata.draw(-1, i)
        assert grp == int(row["group"]) and np.array_equal(ids, row["ids"])
        v, vm, r, rm, y = ds
        np.testing.assert_allclose(y, raw[5].numpy(), atol=2e-6)
        np.testing.assert_array_equal(r[rm], raw[0].numpy()[raw[1].numpy()])
        np.testing.assert_array_equal(v[vm], raw[2].numpy()[raw[3].numpy()])
        z = tuple(torch.as_tensor(a, device="cuda") for a in xyzdata.frames(ds, None))
        pe = (xyz(*z[:-1]) - z[-1]).norm(dim=-1).reshape(2, 8)
        b = tuple(u.cuda() for u in raw)
        t = [m.trace(b, 5) for m, _, _ in models]
        err.append(
            torch.stack([t[0][0][0, :, 0], t[0][0][-1, :, 0], t[1][0][-1, :, 0], pe]).cpu().numpy()
        )
        ls.append(torch.stack([u[1].mean() for u in t]).cpu().numpy())
        pos.append(torch.stack([u[0][:, :, 0] for u in t]).cpu().numpy())
        if j % 24 == 23:
            print("cells done", j + 1, flush=True)
    err = np.asarray(err, dtype=float) * 100
    ls = np.mean(ls, axis=0) * 100
    traj = np.asarray(pos, dtype=float).mean((0, 4)) * 100
    print(
        "MAP-initial,uniform,cube,DirectXYZ native",
        err.mean((0, 3)),
        err.mean((0, 2, 3)),
        "losses",
        ls,
    )
    print("5-step trajectories", traj.round(3))
    for k, (_, u, row) in enumerate(models):
        np.testing.assert_allclose(
            err[:, 1 + k, 1].mean(), 100 * row["reconstructed_map_start_m"], atol=0.002
        )
        np.testing.assert_allclose(
            ls[k], 100 * row[["five_m", "map_control_loss_m"][k]], atol=0.003
        )
    print("direct ref", ck["last"]["native"])
    np.testing.assert_allclose(err[:, 3].mean(), 100 * ck["last"]["native"]["loss_m"], atol=0.003)
    print(
        "rand model wins out of 576 by map, vs start,original,xyz",
        [(err[:, 2] < err[:, k]).sum((0, 2)) for k in [0, 1, 3]],
    )
    for s in sorted(set(sigmas)):
        print(s, "recon", err[np.array(sigmas) == s, :, 1].mean((0, 2)).round(2))
    np.savez_compressed(
        DEST / "paired-map-cube-directxyz-20261218.npz",
        errors_cm=err,
        models=["map", "depth3", "depth3-random-cube", "directxyz"],
        steps=[u for _, u, _ in models] + [ck["updates"]],
        sigmas=sigmas,
        obs=obs,
        trajectory_cm=traj,
    )


if __name__ == "__main__":
    run()
