"""Paired, resumable archive-only experiment matrix, one GPU arm at a time."""

import argparse
import json
import math
import time
from dataclasses import asdict

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from archive_worker_lock import worker_lock
from oracle_recurrent_geometry import OUT
from recurrent_geometry_models import ARMS, Config, Updater
from train_recurrent_archive import (
    CELLS,
    Episodes,
    PROTOCOL,
    ROOT,
    Writer,
    block_path,
    create_model,
    rollout,
    writejson,
    writept,
)

SEED = 20261209
ARMS = {**ARMS, "prior-control": Config(), "prior-gn": Config(solver="gn")}
VALID_EVERY = len(CELLS) * PROTOCOL["passes_per_fresh_block"]
KEYS = ("room", "sigma", "obstacles", "group", "seed")


def build(name, device, *, warm=True):
    torch.manual_seed(SEED)
    m = Updater(ARMS[name])
    if name.startswith("prior-"):
        base = torch.load(ROOT / "best.pt", map_location="cpu", weights_only=False)["model"]
        if name == "prior-control":
            m.load_state_dict(base)
        else:
            target = m.state_dict()
            for key, src in base.items():
                if key in ("radial.3.weight", "radial.3.bias"):
                    target[key][:1].copy_(src)
                else:
                    target[key].copy_(src)
            m.load_state_dict(target)
    elif warm:
        ck = torch.load(pretrain_home(name) / "selected.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model"])
    return m.to(device)


def pretrain_home(name):
    p = ARMS[name]
    key = f"w{p.width}-h{p.heads}-d{p.depth}-{p.solver}-signed{int(p.signed)}-null{int(p.null)}-angle{int(p.angular)}"
    path = OUT / "archive-pretraining" / key
    path.mkdir(parents=True, exist_ok=True)
    return path


def protocol():
    return dict(
        training=PROTOCOL,
        arms={k: asdict(v) for k, v in ARMS.items()},
        batch="8 distinct queries per update, each on both maps and both starts; all rollout steps supervised",
        initialization="Common archive-only one-step pretraining for all fresh architectures, shared weights across LR/horizon variants. 3,200 AdamW updates at 0.0003 on ordinary MPUrge-MAP starts, both maps, 8 queries per update, checkpoint chosen on archive validation. Zero displacement initialization before pretraining. The prior-control/GN pair alone starts at the previously selected 21,312-update archived checkpoint.",
        common_seed=SEED,
        noise_levels=[0, 0.1, 0.2, 0.3, 0.4, 0.5],
        optimizer="AdamW: betas=(.9,.999), eps=1e-8, weight_decay=.0001, clip=2",
        selection="validation conservative loss averaged over the configured training horizon; all frozen best models also audited at steps 1 through 10; compare different horizons at common step as well",
        learning_rate="Starting LR per arm, three 2x reductions after 8 non-improving checks, stop after 12 at final LR; delta 0.0002 m; one check per 288 updates",
        gn="positive sigmoid confidence, normalized weighted Gram and RHS; learnable softplus damping initialized at 1/3; one joint 3 by 3 solve over both APs",
        prior_gn="transfers learned radial scalar as residual; new confidence output initially 0.5",
        evaluation="archived validation in R1, R2 and L; repeated positions under different noise are paired; rectangle untouched",
    )


def val_panel(data, device):
    rows = data.store.batches("validation")
    return [data.pack(r, device) for r in rows], rows


@torch.no_grad()
def evaluate(m, panel, steps):
    m.eval()
    errs = []
    loss = []
    turns = []
    for batch in panel:
        e, loss_value, xyz = m.trace(batch, steps)
        err = e.cpu().numpy()
        errs.append(err)
        loss.append(loss_value.mean(dim=(1, 2, 3)).cpu().numpy())
        dx = torch.diff(torch.stack(xyz), dim=0)
        reversal = (
            ((dx[:-1] * dx[1:]).sum(-1) < 0)
            & (dx[:-1].norm(dim=-1) > 1e-5)
            & (dx[1:].norm(dim=-1) > 1e-5)
        )
        turns.append(reversal.reshape(steps - 1, 2, 2, -1).cpu().numpy())
    m.train()
    errors = np.stack(errs)
    return errors, np.stack(loss), np.stack(turns)


def write_detail(path, errors, loss, turns, rows):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        errors=errors,
        loss=loss,
        reversed=turns,
        ids=np.stack([r["ids"] for r in rows]),
        **{k: np.asarray([r[k] for r in rows]) for k in KEYS},
    )
    tmp.replace(path)


def sanity(device):
    data = Episodes()
    row = next(
        r
        for r in data.store.batches(block_path(0).stem)
        if float(r["sigma"]) == 0 and int(r["obstacles"]) == 0
    )
    b = data.pack(row, device)
    a, ma, v, mb, x, y = b
    j = (x - y).norm(dim=1).argmax().item()
    tiny = (a[j : j + 1], ma[j : j + 1], v, mb, x[j : j + 1], y[j : j + 1])
    rot = torch.tensor(Rotation.random(random_state=129).as_matrix(), device=device, dtype=x.dtype)
    _, ref = create_model(device)
    candidate = build("control", device, warm=False)
    candidate.load_state_dict(ref.state_dict())
    e0, l0 = rollout(ref, b)
    e1, l1, _ = candidate.trace(b)
    torch.testing.assert_close(e0, e1, atol=5e-5, rtol=3e-5)
    l0.mean().backward()
    l1.mean().backward()
    for (n, p), (n1, q) in zip(ref.named_parameters(), candidate.named_parameters()):
        assert n == n1
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=5e-5, rtol=5e-4)
    records = {}
    for name in ARMS:
        m = build(name, device, warm=False)
        opt = torch.optim.AdamW(m.parameters(), lr=0.0005, weight_decay=0.0001)
        start = float(m.ordinary_step_error(tiny).mean().detach())
        for _ in range(120):
            ordinary = m.ordinary_step_error(tiny).mean()
            if ordinary.item() < 0.6 * start:
                break
            opt.zero_grad(set_to_none=True)
            ordinary.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
        if ordinary.item() >= 0.9 * start:
            raise ValueError((name, "ordinary-start overfit", start, ordinary.item()))
        before = float(m.trace(tiny)[1].mean().detach())
        best = before
        for i in range(60):
            loss_value = m.trace(tiny)[1].mean()
            opt.zero_grad(set_to_none=True)
            loss_value.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            best = min(float(loss_value.detach()), best)
            if i >= 3 and best < 0.75 * before:
                break
        with torch.no_grad():
            e, _, _ = m.trace(tiny)
            turned, _, _ = m.trace(tiny, rotation=rot)
            diff = float((e - turned).abs().max())
        if best >= before or diff > 0.0005:
            raise ValueError((name, "sanity failed", before, best, diff))
        records[name] = dict(
            ordinary_start_m=start,
            overfit_ordinary_m=ordinary.item(),
            before_m=before,
            best_m=best,
            steps=i + 1,
            rotation_difference_m=diff,
            params=sum(p.numel() for p in m.parameters()),
        )
        writejson(OUT / "sanity.json", records)
    print("All sanity tests passed including baseline forward and gradient parity.", flush=True)


def archive():
    (OUT / "historical").mkdir(exist_ok=True)
    data = Episodes()
    panel, rows = val_panel(data, "cpu")
    ck = torch.load(ROOT / "best.pt", map_location="cpu", weights_only=False)
    model = Updater(Config())
    model.load_state_dict(ck["model"])
    errors, loss, rev = evaluate(model, panel, 10)
    np.testing.assert_allclose(errors.mean(axis=(0, 4))[:6], ck["val"]["errors_m"], atol=5e-5)
    write_detail(OUT / "historical" / "best-validation.npz", errors, loss, rev, rows)
    writejson(
        OUT / "historical" / "summary.json",
        dict(
            updates=ck["updates"],
            source=str(ROOT / "best.pt"),
            training_steps=5,
            loss_m=float(loss[:, :5].mean()),
            params=sum(p.numel() for p in model.parameters()),
        ),
    )


def arm_home(name):
    folder = OUT / "arms" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def prepare_weights(data, panel, device, *, names=None, chunks=None):
    # All LR and unroll-length comparisons start from bit-identical weights.
    representatives = {}
    for arm in ARMS if names is None else names:
        if not arm.startswith("prior-"):
            representatives.setdefault(pretrain_home(arm), arm)
    for chunk in range(45) if chunks is None else chunks:
        batches = [
            data.pack(row, device) for row in data.store.batches(block_path(32 + chunk).stem)
        ]
        for folder, name in representatives.items():
            path = folder / "progress.pt"
            done = folder / "complete.json"
            if done.exists():
                continue
            m = build(name, device, warm=False)
            opt = torch.optim.AdamW(m.parameters(), lr=0.0003, weight_decay=0.0001)
            history = []
            updates = 0
            best = math.inf
            if path.exists():
                ck = torch.load(path, map_location="cpu", weights_only=False)
                updates, best, history = ck["updates"], ck["best"], ck["history"]
                if updates > (chunk * len(CELLS)):
                    continue
                assert updates == chunk * len(CELLS)
                m.load_state_dict(ck["model"])
                opt.load_state_dict(ck["optimizer"])
            rng = np.random.default_rng(SEED + 981 + chunk)
            train_losses = []
            for idx in rng.permutation(len(batches)):
                rot = torch.as_tensor(
                    Rotation.random(random_state=rng).as_matrix(),
                    device=device,
                    dtype=torch.float32,
                )
                opt.zero_grad(set_to_none=True)
                loss_value = m.ordinary_step_error(batches[idx], rot).mean()
                loss_value.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0, error_if_nonfinite=True)
                opt.step()
                train_losses.append(loss_value.detach())
                updates += 1
                if updates == 3200:
                    break
            if updates % VALID_EVERY == 0 or updates == 3200 or chunk == 0:
                with torch.no_grad():
                    val = float(torch.cat([m.ordinary_step_error(b) for b in panel]).mean())
                history.append(
                    dict(
                        updates=updates,
                        train_m=float(torch.stack(train_losses).mean()),
                        validation_m=val,
                    )
                )
                if val < best:
                    best = val
                    writept(
                        folder / "selected.pt", dict(updates=updates, model=m.state_dict(), val=val)
                    )
                writejson(folder / "history.json", history)
            writept(
                path,
                dict(
                    model=m.state_dict(),
                    optimizer=opt.state_dict(),
                    updates=updates,
                    best=best,
                    history=history,
                ),
            )
            if updates == 3200:
                writejson(done, dict(updates=updates, validation_m=best))
        if chunk % 4 == 0:
            print(
                "one-step archive pretraining, updates",
                min(3200, (chunk + 1) * len(CELLS)),
                flush=True,
            )


def run_slice(name, block, which, batches, panel, rows, device):
    cfg = ARMS[name]
    folder = arm_home(name)
    last = folder / "latest.pt"
    m = build(name, device)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr, weight_decay=0.0001)
    state = dict(
        updates=0,
        phase=0,
        stale=0,
        reference=math.inf,
        best=math.inf,
        history=[],
        phase_stats=[],
        complete=False,
    )
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        assert ck["config"] == asdict(cfg)
        opt.load_state_dict(ck["optimizer"])
        m.load_state_dict(ck["model"])
        state = ck["state"]
    expected = block * VALID_EVERY + which * len(CELLS)
    if state["complete"] or state["updates"] > expected:
        return
    if state["updates"] != expected:
        raise ValueError((name, state["updates"], expected))

    def save():
        writept(
            last,
            dict(config=asdict(cfg), model=m.state_dict(), optimizer=opt.state_dict(), state=state),
        )
        writejson(
            folder / "status.json",
            {k: v for k, v in state.items() if k not in ("history", "phase_stats")},
        )
        writejson(folder / "history.json", state["history"])

    def validate():
        err, loss, rev = evaluate(m, panel, 10)
        score = float(loss[:, : cfg.steps].mean())
        v = dict(
            updates=state["updates"],
            lr=opt.param_groups[0]["lr"],
            validation_loss_m=score,
            common_five_loss_m=float(loss[:, :5].mean()),
            mean_error_m=err.mean(axis=(0, 4)).tolist(),
            parameters=sum(p.numel() for p in m.parameters()),
        )
        if state["phase_stats"]:
            raw = np.asarray(state["phase_stats"])
            v.update(
                train_loss_m=float(raw[:, 0].mean()),
                median_grad=float(np.median(raw[:, 1])),
                clipped_fraction=float((raw[:, 1] > 2).mean()),
                train_seconds=float(raw[:, 2].sum()),
            )
            state["phase_stats"] = []
        state["history"].append(v)
        if score < state["best"]:
            state["best"] = score
            state["best_updates"] = state["updates"]
            writept(
                folder / "best.pt",
                dict(model=m.state_dict(), config=asdict(cfg), updates=state["updates"]),
            )
            write_detail(folder / "best-validation.npz", err, loss, rev, rows)
        if score < state["reference"] - PROTOCOL["material_gain_m"]:
            state["reference"] = score
            state["stale"] = 0
        else:
            state["stale"] += 1
        if state["stale"] >= 8 and state["phase"] < 3:
            state["phase"] += 1
            state["stale"] = 0
            state["reference"] = state["best"]
        elif state["phase"] == 3 and state["stale"] >= 12:
            state["complete"] = True
        if cfg.solver == "gn":
            v["damping"] = float(torch.nn.functional.softplus(m.raw_damping).detach())

    if not state["history"]:
        validate()
    rng = np.random.default_rng(SEED + block)
    for pass_idx in range(which + 1):
        order = rng.permutation(len(batches))
        rotations = Rotation.random(len(batches), random_state=rng).as_matrix()
    stats = []
    begin = time.monotonic()
    for i, rot in zip(order, rotations):
        state["updates"] += 1
        lr = cfg.lr * 2 ** (-state["phase"]) * min(1.0, state["updates"] / max(cfg.warmup, 1))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = m.trace(batches[i], rotation=torch.tensor(rot, device=device, dtype=torch.float32))[
            1
        ].mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        stats.append(torch.stack((loss.detach(), norm.detach())))
    values = torch.stack(stats).cpu().numpy()
    seconds = (time.monotonic() - begin) / len(values)
    state["phase_stats"].extend(
        [[float(loss_value), float(g), seconds] for loss_value, g in values]
    )
    if state["updates"] % VALID_EVERY == 0:
        validate()
    elif state["updates"] == len(CELLS):
        # A diagnostic only; keep checkpoint selection on the common schedule.
        err, loss, _ = evaluate(m, panel, cfg.steps)
        writejson(
            folder / "first-pass.json",
            dict(
                updates=state["updates"],
                train_m=float(values[:, 0].mean()),
                validation_m=float(loss.mean()),
                mean_error_m=err.mean(axis=(0, 4)).tolist(),
            ),
        )
    save()
    print(
        name, state["updates"], "best", round(state["best"], 5), "phase", state["phase"], flush=True
    )


def train(device):
    data = Episodes()
    panel, rows = val_panel(data, device)
    writer = None
    prepare_weights(data, panel, device)

    def statuses():
        return {
            name: json.loads((arm_home(name) / "status.json").read_text())
            if (arm_home(name) / "status.json").exists()
            else dict(updates=0, complete=False)
            for name in ARMS
        }

    while True:
        status = statuses()
        active = [v["updates"] for v in status.values() if not v["complete"]]
        if not active:
            break
        first = min(active)
        block = first // VALID_EVERY
        if not block_path(block).exists():
            if writer is None:
                writer = Writer()
            writer.make(block)
        batches = [data.pack(r, device) for r in data.store.batches(block_path(block).stem)]
        for which in range((first % VALID_EVERY) // len(CELLS), PROTOCOL["passes_per_fresh_block"]):
            for name in ARMS:
                if status[name]["complete"] or status[name][
                    "updates"
                ] > block * VALID_EVERY + which * len(CELLS):
                    continue
                run_slice(name, block, which, batches, panel, rows, device)
        writejson(OUT / "status.json", statuses())
        from report_geometry_ablations import render

        render(OUT)
    writejson(OUT / "status.json", statuses())
    print("All paired arms reached their stopping criterion.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["sanity", "historical", "train", "all"])
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    if a.phase in ("historical", "all"):
        archive()
    if a.phase in ("sanity", "all"):
        sanity(a.device)
    if a.phase in ("train", "all"):
        with worker_lock(OUT / "campaign.lock"):
            writejson(OUT / "protocol.json", protocol())
            train(a.device)
