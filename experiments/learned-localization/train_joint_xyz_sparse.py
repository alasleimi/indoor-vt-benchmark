"""End-to-end DirectXYZ (XYZ only) and W24 x3 sparsemax on archived rooms."""

import hashlib
import json
import os
import time

import numpy as np
import torch
from torch import nn
from archive_paths import HERE
from archive_worker_lock import worker_lock
from archive_xyz_data import CELLS, SEED, ROOMS, LEVELS, OBSTACLES, FRESH, PASS, N
from joint_survey_maps import SurveyData, Producer, COPIES, SEED as SURVEY_SEED
from archive_xyz_model import DirectXYZ
from recurrent_geometry_models import Config, Updater
from train_archive_xyz import write, gpu, item

HOME = HERE / "archive-joint-xyz-sparsemax"
PARENTS = HOME / "parents"
LR = 0.00025
CLIP = 2.0
STEPS = 5
TRANSLATION_M = 5.0
DEVICE = "cuda"
VAL_SEED = 14122026
FIXED_TRAIN_SEED = 14122027
XYZ_CONFIG = dict(width=64, heads=4, depth=3, directions=False)
PINS = {
    "xyz-755712.pt": "0f48645555fd6a10e04001a44e77f7e106a3bb85a12322e828c9f4f8b37a2ec1",
    "sparsemax-392832.pt": "38780d3573cac13ba873ccbfc83bc0b5df4e8fa206f5242f04d2013492311335",
}


def pinned(name):
    path = PARENTS / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PINS[name]
    return torch.load(path, weights_only=False, map_location="cpu")


def from_parents():
    dx = pinned("xyz-755712.pt")
    sp = pinned("sparsemax-392832.pt")
    assert dx["updates"] == 755712 and sp["state"]["updates"] == 392832
    cfg = Config(**sp["config"])
    assert (cfg.width, cfg.depth, cfg.steps, cfg.solver) == (24, 3, 5, "transfer-sparse-radial")
    xyz = DirectXYZ(**XYZ_CONFIG)
    weights = dict(dx["model"])
    assert tuple(weights["vt.0.weight"].shape) == (64, 6)
    weights["vt.0.weight"] = weights["vt.0.weight"][:, :3].clone()
    xyz.load_state_dict(weights, strict=True)
    refiner = Updater(cfg)
    refiner.load_state_dict(sp["model"], strict=True)
    return Joint(xyz, refiner).to(DEVICE), sp["config"]


class Joint(nn.Module):
    def __init__(self, xyz, refiner):
        super().__init__()
        self.xyz = xyz
        self.refiner = refiner

    def forward(self, v, vm, r, rm, truth):
        # The sampled frame is already shared across target and both maps.
        # Only the refiner sees the exact start, in a separate batch lane.
        start = self.xyz(v, vm, r, rm)
        x = torch.cat((start, truth), dim=0)
        y = truth.repeat(2, 1)
        points = v.repeat(2, 1, 1, 1)
        vmask = vm.repeat(2, 1, 1)
        a = r.repeat(2, 1, 1).flatten(0, 1)
        ma = rm.repeat(2, 1, 1).flatten(0, 1)
        active = ma.any(1) & vmask.flatten(0, 1).any(1)
        ma[:, 0] |= ~active
        keep = vmask.flatten(0, 1) & active[:, None]
        safe = vmask.flatten(0, 1).clone()
        safe[:, 0] |= ~active
        fixed = (a, ma, points, safe, keep)
        cache = self.refiner.query_once(a, ma)
        distances = [(x - y).norm(dim=-1)]
        for _ in range(STEPS):
            x = x + self.refiner.move(x, fixed, cache)
            distances.append((x - y).norm(dim=-1))
        # [step, start type (XYZ/exact), map (truth/reconstructed), query]
        e = torch.stack(distances).view(STEPS + 1, 2, 2, N)
        # Detach only the comparator, never the positions.
        penalty = (e[1:] - e[:-1].detach()).relu()
        refined = (e[1:] + penalty).mean(dim=0)
        # Exact-start e0 is zero. Both start types have equal weight.
        loss = (e[0] + refined).mean()
        return loss, e, refined, start


def new_opt(model):
    return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0001, fused=True)


def gradient_vector(model):
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


def graph_check(model, inputs, *, resumed=False):
    # At transfer compare against the original checkpoint. After any optimizer
    # steps the equivalent 6-column network must use the current weights.
    original = DirectXYZ().cuda()
    if resumed:
        weights = model.xyz.state_dict()
        weights["vt.0.weight"] = torch.nn.functional.pad(weights["vt.0.weight"], (0, 3))
    else:
        weights = pinned("xyz-755712.pt")["model"]
    original.load_state_dict(weights)
    with torch.no_grad():
        original.vt[0].weight[:, 3:].zero_()
        expected = original(*inputs[:-1])
    _, e, refined, start = model(*inputs)
    torch.testing.assert_close(start, expected, rtol=2e-5, atol=2e-5)
    assert e[0, 1].count_nonzero().item() == 0
    (exact_grad,) = torch.autograd.grad(refined[1].mean(), start, retain_graph=True)
    assert exact_grad.count_nonzero().item() == 0
    # This excludes the direct XYZ term and all intermediate supervision.
    (g,) = torch.autograd.grad(e[-1, 0].mean(), model.xyz.vt[0].weight)
    assert torch.isfinite(g).all() and g.norm() > 0
    return dict(
        resumed=resumed,
        xyz_equivalence_max_error_m=float((start.detach() - expected).abs().max()),
        exact_lane_to_xyz_gradient_norm=float(exact_grad.norm()),
        step5_to_xyz_input_layer_gradient_norm=float(g.norm()),
    )


class Engine:
    """Static buffers with fresh model gradients on each training replay."""

    def __init__(self, model, opt, sample):
        self.model, self.opt = model, opt
        self.inputs = tuple(t.clone() for t in sample)
        self.checks = graph_check(model, self.inputs, resumed=bool(opt.state))
        self.train_graph = torch.cuda.CUDAGraph()
        self.eval_graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.current_stream()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            stats = self.backward()
            val = self.measure()
        grad = gradient_vector(model).clone()
        opt.zero_grad(set_to_none=True)
        stream.synchronize()
        with torch.cuda.graph(self.train_graph, stream=stream):
            self.stat = self.backward()
        with torch.cuda.graph(self.eval_graph, stream=stream):
            self.output = self.measure()
        # Check repeated replays too, in case gradients accumulate.
        for _ in range(2):
            self.train_graph.replay()
            self.eval_graph.replay()
            torch.testing.assert_close(self.stat, stats, rtol=5e-4, atol=2e-5)
            torch.testing.assert_close(self.output, val, rtol=5e-4, atol=2e-5)
            diff = (gradient_vector(model) - grad).norm() / grad.norm()
            assert float(diff) < 5e-4
        self.checks.update(
            graph_gradient_relative_error=float(diff),
            xyz_grad_norm=float(stats[4]),
            sparsemax_grad_norm=float(stats[5]),
        )
        assert min(self.checks["xyz_grad_norm"], self.checks["sparsemax_grad_norm"]) > 0
        print("GPU checks", self.checks, flush=True)

    def backward(self):
        loss, e, ref, _ = self.model(*self.inputs)
        loss.backward()

        def gradnorm(part):
            return torch.linalg.vector_norm(
                torch.stack([p.grad.norm() for p in part.parameters() if p.grad is not None])
            )

        gx, gr = gradnorm(self.model.xyz), gradnorm(self.model.refiner)
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), CLIP)
        return torch.stack(
            [
                loss.detach(),
                e[0, 0].detach().mean(),
                e[-1, 0].detach().mean(),
                e[-1, 1].detach().mean(),
                gx,
                gr,
                norm,
                ref.detach().mean(),
            ]
        )

    @torch.no_grad()
    def measure(self):
        _, e, ref, _ = self.model(*self.inputs)
        return torch.cat((e, ref.unsqueeze(0)), dim=0).mean(-1)

    def feed(self, row):
        for dest, src in zip(self.inputs, row, strict=True):
            dest.copy_(src)

    def step(self, row):
        self.feed(row)
        self.train_graph.replay()
        self.opt.step()
        return self.stat

    def evaluate(self, rows):
        out = torch.empty((PASS, STEPS + 2, 2, 2), device=DEVICE)
        for i in range(PASS):
            self.feed(item(rows, i))
            self.eval_graph.replay()
            out[i].copy_(self.output)
        return out.cpu().numpy().astype(float)


def summarize(a):
    assert np.isfinite(a).all() and (a[:, 0, 1] == 0).all()
    e = a.mean(0)
    return dict(
        loss_m=float((e[0] + e[-1]).mean()),
        refinement_loss_m=float(e[-1].mean()),
        xyz_error_m=float(e[0, 0].mean()),
        final_m=float(e[STEPS, 0].mean()),
        exact_drift_m=float(e[STEPS, 1].mean()),
        trajectories_m={
            name: dict(xyz=e[: STEPS + 1, 0, i].tolist(), exact=e[: STEPS + 1, 1, i].tolist())
            for i, name in enumerate(("true", "reconstructed"))
        },
    )


def online(a):
    m = a.mean(0)
    return dict(
        loss_m=float(m[0]),
        xyz_error_m=float(m[1]),
        final_m=float(m[2]),
        exact_drift_m=float(m[3]),
        refinement_loss_m=float(m[7]),
        median_xyz_gradient=float(np.median(a[:, 4])),
        median_sparse_gradient=float(np.median(a[:, 5])),
        median_gradient=float(np.median(a[:, 6])),
        clipped_fraction=float((a[:, 6] > CLIP).mean()),
    )


def append_history(row):
    # A previous interruption can leave an incomplete tail. Retain all complete records.
    path = HOME / "history.jsonl"
    if path.exists():
        with path.open("rb+") as f:
            f.seek(max(0, path.stat().st_size - 65536))
            offset = f.tell()
            tail = f.read()
            if tail and not tail.endswith(b"\n"):
                assert b"\n" in tail or offset == 0
                tail = tail[: tail.rfind(b"\n") + 1]
                f.truncate(offset + len(tail))
            if tail:
                last = json.loads(tail.splitlines()[-1])
                if last["updates"] == row["updates"]:
                    return
                assert last["updates"] < row["updates"]
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)


def main():
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(0.10)
    torch.manual_seed(SEED)
    trainer = Trainer()
    while trainer.active:
        trainer.launch()
        trainer.finish()


class Trainer:
    """Share the overnight CUDA context, with a stream and full checkpoints of our own."""

    def __init__(self):
        self.active = True
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.worker = train()
        with (
            torch.random.fork_rng(devices=[torch.cuda.current_device()]),
            torch.cuda.stream(self.stream),
        ):
            self.active = next(self.worker, False)
        self.stream.synchronize()
        self.producer = Producer()

    def launch(self):
        if self.active:
            with torch.cuda.stream(self.stream):
                self.active = next(self.worker, False)
            if self.active:
                self.producer.launch()

    def finish(self):
        self.producer.pause()
        if self.active:
            with torch.cuda.stream(self.stream):
                self.active = next(self.worker, False)
            self.stream.synchronize()
        if not self.active:
            self.producer.close()

    def __del__(self):
        if hasattr(self, "producer"):
            self.producer.close()


def train():
    data = SurveyData()
    # Override only this experiment. Data.frames samples each axis independently,
    # reusing each query's pose across the two maps and both start conditions.
    data.extent = TRANSLATION_M
    audit = data.audit()
    model, ref_config = from_parents()
    model.train()
    opt = new_opt(model)
    config = dict(
        parents_sha256=PINS,
        xyz=XYZ_CONFIG,
        refiner=ref_config,
        xyz_parent=755712,
        sparsemax_parent=392832,
        input="VT XYZ, peak ranges and masks only",
        optimizer="fresh fused AdamW for both networks",
        lr=LR,
        weight_decay=0.0001,
        lr_schedule="constant",
        gradient_clip_global=CLIP,
        early_stopping=False,
        update_limit=None,
        loss="Mean over both starts and both maps of e0 + mean_t(e_t + relu(e_t - stopgrad(e_previous)))",
        gradient_path="Both models through all five steps on XYZ start. Exact start trains refiner only.",
        starts=["XYZ prediction", "true query position"],
        steps=STEPS,
        queries=N,
        rooms=list(ROOMS),
        sigma_m=list(LEVELS),
        obstacles=list(OBSTACLES),
        maps=["true VTs", "MPUrge-star + image-source from empty survey"],
        seed=SEED,
        validation_seed=VAL_SEED,
        fixed_train_seed=FIXED_TRAIN_SEED,
        sampling="DirectXYZ data.batches. Four passes per fresh block with independent frames.",
        augmentation="Haar SO(3) and translation per query, common to both maps, both starts and target",
        translation_uniform_per_axis_m=[-data.extent, data.extent],
        validation_every=FRESH,
        save_every=PASS,
        selection="minimum joint loss on fixed augmented validation panel",
        trainable_parameters={
            k: sum(p.numel() for p in m.parameters()) for k, m in model.named_children()
        },
        **audit,
    )
    latest = HOME / "latest.pt"
    survey_spec = dict(
        seed=SURVEY_SEED,
        draws_per_positive_noise=COPIES,
        draws_at_zero=1,
        selection="one survey per room/noise per pass, shuffled across four passes after generation",
        activation="survey-draws/activation.json",
        fixed_panels="unchanged",
    )
    u = 0
    best, last = None, None
    saved_draws = None
    pending = []
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        prior = dict(saved["config"])
        if "survey_augmentation" in prior:
            assert prior.pop("survey_augmentation") == survey_spec
        assert prior == config
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        u, pending = saved["updates"], saved["phase_stats"]
        last, best = saved["last"], saved["best"]
        saved_draws = saved.get("last_surveys")
        assert u % PASS == 0 and len(pending) == u % FRESH
        assert all(int(s["step"]) == u for s in opt.state.values())
        assert all(g["lr"] == LR for g in opt.param_groups)
        append_history(last)
        del saved
    assert u or not opt.state
    config["survey_augmentation"] = survey_spec
    write(HOME / "protocol.json", config)
    train_panel = gpu(data.panel(0, FIXED_TRAIN_SEED))
    val_panel = gpu(data.panel(-1, VAL_SEED))
    engine = Engine(model, opt, item(train_panel, 0))
    write(HOME / "gradient-checks.json", engine.checks)
    print(
        "CUDA worker ready",
        os.getpid(),
        "resuming at",
        u,
        "reserved MiB",
        torch.cuda.memory_reserved() / 2**20,
        flush=True,
    )
    tick, starting_update = time.monotonic(), u
    draws = saved_draws
    while True:
        if last is None or u != last["updates"] and u % FRESH == 0:
            val = engine.evaluate(val_panel)
            metrics = summarize(val)
            last = dict(
                updates=u,
                lr=LR,
                timestamp=time.time(),
                validation=metrics,
                fixed_train=summarize(engine.evaluate(train_panel)),
                online_train=online(np.asarray(pending)) if pending else None,
                by_noise_m={
                    str(s): val[[c[1] == s for c in CELLS], STEPS, 0].mean(0).tolist()
                    for s in LEVELS
                },
                by_obstacles_m={
                    str(o): val[[c[2] == o for c in CELLS], STEPS, 0].mean(0).tolist()
                    for o in OBSTACLES
                },
            )
            pending = []
            if best is None or metrics["loss_m"] < best["loss_m"]:
                best = dict(updates=u, **metrics)
            print(
                "Joint XYZ sparsemax validation",
                u,
                "loss, XYZ, final, drift (m)",
                *[
                    round(metrics[k], 6)
                    for k in ("loss_m", "xyz_error_m", "final_m", "exact_drift_m")
                ],
                flush=True,
            )
        state = dict(
            config=config,
            updates=u,
            best=best,
            last=last,
            phase_stats=pending,
            last_surveys=draws,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            next_block=u // FRESH,
            next_pass=(u % FRESH) // PASS,
        )
        if best["updates"] == u:
            write(HOME / "best.pt", state)
        write(latest, state)
        if last["updates"] == u:
            append_history(last)
        stopped = (HOME / "STOP").exists()
        write(
            HOME / "status.json",
            dict(
                pid=os.getpid(),
                timestamp=time.time(),
                updates=u,
                lr=LR,
                state="stopped" if stopped else "training",
                device=torch.cuda.get_device_name(),
                best=best,
                last=last,
                last_surveys=draws,
                updates_per_second=(u - starting_update) / max(time.monotonic() - tick, 1e-6),
                gpu_reserved_mib=torch.cuda.memory_reserved() / 2**20,
            ),
        )
        if stopped:
            return
        yield True  # A complete checkpoint is on disk. Wait for launch().
        if data.choose(u):
            train_panel = data.pad_panel(train_panel)
            val_panel = data.pad_panel(val_panel)
            del engine
            engine = Engine(model, opt, item(train_panel, 0))
        batch = gpu(list(data.batches(u)))
        stats = torch.empty((PASS, 8), device=DEVICE)
        for j in range(PASS):
            stats[j].copy_(engine.step(item(batch, j)))
        yield True  # The CUDA work is queued. Other streams can progress before finish().
        block = stats.cpu().numpy()
        if not np.isfinite(block).all():
            raise ArithmeticError(
                "Nonfinite gradient or loss, keeping previous complete checkpoint"
            )
        pending.extend(block.tolist())
        draws = data.last_draws
        u += PASS
        del batch, stats


if __name__ == "__main__":
    if (HOME / "ENABLED").exists():
        raise SystemExit("Joint training belongs to the shared overnight worker.")
    with worker_lock(HOME / "worker.lock"):
        main()
