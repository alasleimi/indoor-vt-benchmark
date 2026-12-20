"""Random and exact starts for the W24 x3 radial fork, on the shared CUDA worker."""

from dataclasses import asdict
from functools import lru_cache
import hashlib
import json

import numpy as np
import torch

from archive_paths import SCENARIOS
from archive_xyz_data import Data, CELLS, N, ROOMS
from overnight_architectures import CONFIGS, DEST, original as geo
from overnight_gpu_steps import UpdateLane, pad_batches

NAME = "depth3-random-cube"
HOME = DEST / "arms" / NAME
CFG = CONFIGS["depth3"]
FORK = 351648
SHA = "3ff40906ebfc7cd11380f537322fe7205c22fbece9f2568619b4adf3d38b3ad5"
SOURCE = DEST / "initializations" / f"depth3-validation-best-{FORK}.pt"
SEED = 20261215
HALF = 5.0
PASS = len(CELLS)


@lru_cache(maxsize=1)
def centers():
    out = []
    for room in ROOMS:
        path = SCENARIOS / room / "A/layout_00/surface_manifest.json"
        vertices = np.asarray(
            [v for face in json.loads(path.read_text()) for v in face["vertices"]]
        )
        assert np.all(np.ptp(vertices, axis=0) < 2 * HALF)
        out.append((vertices.max(axis=0) + vertices.min(axis=0)) / 2)
    return np.array(out)


def starts(rooms, block, phase):
    # Independent stream with a separate validation namespace. No query coordinates.
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(block < 0), block + 1, phase]))
    offset = rng.uniform(-HALF, HALF, (len(rooms), N, 3))
    return (centers()[rooms, None, :] + offset).astype(np.float32)


@lru_cache(maxsize=1)
def archive():
    return Data()


def raw_block(block, phase, device):
    # Match the original episode order. Skip the MAP estimator entirely.
    assert block >= 0
    order = np.random.default_rng(120900000 + (block + 1) * 1000).permutation(PASS)
    rooms = np.array([CELLS[i][0] for i in order])
    initial = starts(rooms, block, phase)
    raw = []
    for j, i in enumerate(order):
        (v, vm, r, rm, y), _, _ = archive().draw(block, int(i))
        q = int(rm.sum(-1).max())
        k = int(vm.sum(-1).max())
        batch = (
            r[:, :, :q],
            rm[:, :, :q],
            v[:, :, :k],
            vm[:, :, :k],
            initial[j],
            y.astype(np.float32),
        )
        raw.append(tuple(torch.as_tensor(t, device=device) for t in batch))
    return rooms, raw


class CubeLane(UpdateLane):
    def __init__(self, model, opt, batches, padded, block, which, verify=True, *, eager=False):
        self.rooms, raw = raw_block(block, which, "cuda")
        self.block = block
        super().__init__(model, opt, raw, pad_batches(raw), block, which, verify, eager=eager)

    def next_pass(self, block, which):
        assert self.block == block
        new = torch.as_tensor(starts(self.rooms, block, which), device="cuda")
        for i, batch in enumerate(self.raw):
            # Padding changes only the range and VT axes, not receiver positions.
            assert batch[4] is self.padded[i][4]
            batch[4].copy_(new[i])
        super().next_pass(block, which)


def initialize(state):
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SHA
    ck = torch.load(SOURCE, map_location="cpu", weights_only=False)
    assert ck["config"] == asdict(CFG)
    old = ck["state"]
    assert old["updates"] == FORK and old["history"][-1]["five_m"] == old["best"]
    assert FORK % geo.VALID_EVERY == 0
    assert ck["optimizer"]["state"] and all(
        int(s["step"]) == FORK for s in ck["optimizer"]["state"].values()
    )
    state.update(
        updates=FORK,
        fork_update=FORK,
        parent_sha256=SHA,
        source="Uniform W24 x3 validation best at 351648, full AdamW state",
        parent_map_loss_m=old["best"],
    )
    return ck


def protocol():
    return dict(
        name=NAME,
        config=asdict(CFG),
        parent=str(SOURCE),
        parent_sha256=SHA,
        fork_update=FORK,
        train_starts=["independent uniform random cube", "exact"],
        paired_across_maps=True,
        center_m=dict(zip(ROOMS, centers().tolist())),
        half_side_m=HALF,
        seed=SEED,
        rotation="Shared SO(3) after drawing in room frame, resampled per batch and pass",
        queries_per_update=N,
        maps=geo.PROTOCOL["maps"],
        rooms=ROOMS,
        sigmas=geo.PROTOCOL["sigmas"],
        obstacles=geo.PROTOCOL["obstacles"],
        train_draws="Same archive queries, noise, maps, order and rotations as original at each absolute update",
        validation="Fixed cube, exact and original MPUrge-MAP starts on the same 576 archive queries",
        selection="Mean five-step conservative loss on random and exact starts with both maps. MAP diagnostic only.",
        error_axes=[
            "true or reconstructed VT map",
            "random or exact or MAP start",
            "step 0 through 5",
        ],
        optimizer="Inherited AdamW, constant 0.001, weight decay 0.0001, clip norm 2",
        schedule="GPU, no decay or early stopping",
        update_limit=None,
    )


def setup(panel, rows):
    assert len(panel) == len(rows) == PASS and all(len(b[4]) == N for b in panel)
    room_ids = np.array([int(r["room"]) for r in rows])
    x = starts(room_ids, -1, 0)
    fixed = torch.as_tensor(x, device=panel[0][0].device)
    geo.writejson(HOME / "protocol.json", protocol())
    datafile = HOME / "fixed-random-starts.npy"
    if datafile.exists():
        np.testing.assert_array_equal(x, np.load(datafile))
    else:
        np.save(datafile, x)
    return [(*b[:4], fixed[i], b[5]) for i, b in enumerate(panel)]


def record_norms(state, stats):
    norms = stats[:, 1]
    state.setdefault("block_norms", []).extend(norms.tolist())
    state["last_pass"] = dict(
        updates=state["updates"],
        median_gradient=float(np.median(norms)),
        clipped_fraction=float((norms > 2.0).mean()),
    )


@torch.no_grad()
def validate(model, panel, random_panel, state):
    # 'panel' contains the independent MAP diagnostic. Only 'random_panel' selects the best.
    assert len(random_panel) == len(panel) == PASS
    model.eval()
    es = []
    losses = []
    map_losses = []
    for cube_batch, ordinary in zip(random_panel, panel):
        ec, lc, _ = model.trace(cube_batch, 5)
        em, lm, _ = model.trace(ordinary, 5)
        es.append(torch.cat((ec, em[:, :, 0:1]), dim=2))
        losses.append(lc)
        map_losses.append(lm)
    model.train()
    e = torch.stack(es).cpu().numpy()  # cell,step,map,start,query
    loss = torch.stack(losses).cpu().numpy()
    control = torch.stack(map_losses).cpu().numpy()
    assert np.isfinite(e).all() and np.isfinite(loss).all()
    np.testing.assert_allclose(loss[:, :, :, 1], control[:, :, :, 1], rtol=1.0e-4, atol=1.0e-5)
    err = e.mean(axis=(0, 4))
    info = dict(
        updates=state["updates"],
        since_fork=state["updates"] - FORK,
        five_m=float(loss.mean()),
        native_m=float(loss.mean()),
        map_control_loss_m=float(control.mean()),
        reconstructed_random_start_m=float(err[5, 1, 0]),
        reconstructed_exact_drift_m=float(err[5, 1, 1]),
        reconstructed_map_start_m=float(err[5, 1, 2]),
        error_trajectories_m={
            name: {
                key: err[:, mi, si].tolist() for si, key in enumerate(("random", "exact", "map"))
            }
            for mi, name in enumerate(("true", "reconstructed"))
        },
    )
    if not state["history"]:
        assert abs(state["parent_map_loss_m"] - info["map_control_loss_m"]) < 5.0e-5, info
    if state["phase_stats"]:
        norms = np.asarray(state.pop("block_norms"))
        assert len(norms) == geo.VALID_EVERY
        info.update(
            online_train_m=float(np.mean(state["phase_stats"])),
            median_gradient=float(np.median(norms)),
            clipped_fraction=float((norms > 2.0).mean()),
        )
    state["history"].append(info)
    state["phase_stats"] = []
    geo.writejson(
        HOME / "progress.json",
        dict(
            updates=state["updates"],
            current=info,
            best=min(state["history"], key=lambda r: r["five_m"]),
        ),
    )
    return info
