"""Paired training runs. Freeze either DirectXYZ or its five-step sparsemax refiner."""

import hashlib
import io
import json
import os
import time

import numpy as np
import torch
from torch import nn

from archive_xyz_data import CELLS, SEED, ROOMS, LEVELS, OBSTACLES, FRESH, PASS, N
from archive_xyz_model import DirectXYZ
from joint_survey_maps import SurveyData, COPIES, SEED as SURVEY_SEED
from recurrent_geometry_models import Config, Updater
from train_archive_xyz import write, gpu, item
from train_joint_xyz_sparse import XYZ_CONFIG, VAL_SEED, FIXED_TRAIN_SEED, TRANSLATION_M
from train_joint_xyz_sparse import CLIP, LR, STEPS, gradient_vector

from archive_paths import HERE

HOME = HERE / "archive-xyz-frozen-sparsemax"
REVERSE_HOME = HOME.parent / "archive-frozen-xyz-sparsemax"
FORK = 194112
PINS = {
    "joint-194112.pt": "f3a72c10ac2ca9c0832b9f497f68061c8bff779235148cc05f86b270d44ef961",
    "sparsemax-425664.pt": "2b32bc4df18adab7796e462bdbe8eb23fdacdd7ee5a2cf19151416042ed1efb0",
}


def pinned(name, home=HOME):
    raw = (home / "parents" / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PINS[name]
    return torch.load(io.BytesIO(raw), weights_only=False, map_location="cpu")


def save(path, obj):
    for attempt in range(8):
        try:
            write(path, obj)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.1)


def append(row, home=HOME):
    path = home / "history.jsonl"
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
                previous = json.loads(tail.splitlines()[-1])["updates"]
                assert previous <= row["updates"]
                if previous == row["updates"]:
                    return
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)


class Frozen(nn.Module):
    def __init__(self, source, sparse, freeze_xyz=False):
        super().__init__()
        self.xyz = DirectXYZ(**XYZ_CONFIG)
        self.xyz.load_state_dict(
            {k[4:]: v for k, v in source["model"].items() if k.startswith("xyz.")}
        )
        self.refiner = Updater(Config(**sparse["config"]))
        self.refiner.load_state_dict(sparse["model"])
        self.freeze_xyz = freeze_xyz
        self.fixed.requires_grad_(False).eval()
        assert (
            self.refiner.cfg.solver == "transfer-sparse-radial"
            and self.refiner.cfg.steps == STEPS == 5
        )

    @property
    def fixed(self):
        return self.xyz if self.freeze_xyz else self.refiner

    @property
    def trainable(self):
        return self.refiner if self.freeze_xyz else self.xyz

    def forward(self, v, vm, r, rm, truth, *, movement=False):
        x = self.xyz(v, vm, r, rm)
        start = x
        a = r.flatten(0, 1)
        ma = rm.flatten(0, 1).clone()
        mb = vm.flatten(0, 1)
        active = ma.any(1) & mb.any(1)
        ma[:, 0] |= ~active
        safe = mb.clone()
        safe[:, 0] |= ~active
        fixed = (a, ma, v, safe, mb & active[:, None])
        cache = self.refiner.query_once(a, ma)
        errors = [(x - truth).norm(dim=-1)]
        for _ in range(STEPS):
            # Keep the path through all five steps in either direction of the comparison.
            x = x + self.refiner.move(x, fixed, cache)
            errors.append((x - truth).norm(dim=-1))
        errors = torch.stack(errors).view(STEPS + 1, 2, N)
        if movement:
            displacement = (x - start).norm(dim=-1).view(2, N)
            return torch.cat(
                (errors, displacement[None], (displacement < 0.001).float()[None]), dim=0
            )
        return errors


class Engine:
    def __init__(self, model, opt, sample):
        self.model, self.opt = model, opt
        self.inputs = tuple(t.clone() for t in sample)
        self.train_graph = torch.cuda.CUDAGraph()
        self.eval_graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.current_stream()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            stats = self.backward()
            val = self.measure()
        grad = gradient_vector(model.trainable).clone()
        g = float(grad.norm() if model.freeze_xyz else model.xyz.vt[0].weight.grad.norm())
        assert g > 0 and np.isfinite(g)
        assert all(p.grad is None for p in model.fixed.parameters())
        opt.zero_grad(set_to_none=True)
        stream.synchronize()
        with torch.cuda.graph(self.train_graph, stream=stream):
            self.stat = self.backward()
        with torch.cuda.graph(self.eval_graph, stream=stream):
            self.output = self.measure()
        for _ in range(2):
            self.train_graph.replay()
            self.eval_graph.replay()
            torch.testing.assert_close(self.stat, stats, rtol=5e-4, atol=2e-5)
            torch.testing.assert_close(self.output, val, rtol=5e-4, atol=2e-5)
            diff = (gradient_vector(model.trainable) - grad).norm() / grad.norm()
            assert float(diff) < 5e-4
        if model.freeze_xyz:
            self.checks = dict(
                step5_to_refiner_gradient_norm_after_clip=g,
                xyz_parameters_with_grad=0,
                confidence_gradient_norm=float(model.refiner.confidence.weight.grad.norm()),
                radial_gradient_norm=float(model.refiner.radial[-1].weight.grad.norm()),
            )
        else:
            self.checks = dict(
                step5_to_xyz_input_gradient_norm_after_clip=g, sparsemax_parameters_with_grad=0
            )
        self.checks["graph_gradient_relative_error"] = float(diff)

    def backward(self):
        e = self.model(*self.inputs)
        loss = e[-1].mean()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.trainable.parameters(), CLIP)
        return torch.stack((e[0].detach().mean(), loss.detach(), norm))

    @torch.no_grad()
    def measure(self):
        return self.model(*self.inputs, movement=self.model.freeze_xyz).mean(-1)

    def replay(self, panel, train):
        shape = (PASS, 3) if train else (PASS, *self.output.shape)
        out = torch.empty(shape, device="cuda")
        for i in range(PASS):
            for dest, src in zip(self.inputs, item(panel, i), strict=True):
                dest.copy_(src)
            if train:
                self.train_graph.replay()
                self.opt.step()
                out[i].copy_(self.stat)
            else:
                self.eval_graph.replay()
                out[i].copy_(self.output)
        return out


def summary(a):
    assert np.isfinite(a).all()
    e = a[:, : STEPS + 1].mean(0)
    extra = {}
    if a.shape[1] > STEPS + 1:
        extra = dict(
            mean_displacement_m=float(a[:, STEPS + 1].mean()),
            sub_mm_fraction=float(a[:, STEPS + 2].mean()),
        )
    return dict(
        loss_m=float(e[-1].mean()),
        xyz_error_m=float(e[0].mean()),
        final_m=float(e[-1].mean()),
        true_m=float(e[-1, 0]),
        reconstructed_m=float(e[-1, 1]),
        trajectories_m={
            name: dict(xyz=e[:, i].tolist()) for i, name in enumerate(("true", "reconstructed"))
        },
        **extra,
    )


def online(rows):
    if not rows:
        return None
    a = np.array(rows)
    return dict(
        xyz_error_m=float(a[:, 0].mean()),
        loss_m=float(a[:, 1].mean()),
        median_gradient=float(np.median(a[:, 2])),
        clipped_fraction=float((a[:, 2] > CLIP).mean()),
    )


def train(freeze_xyz=False):
    home = REVERSE_HOME if freeze_xyz else HOME
    label = "Frozen DirectXYZ" if freeze_xyz else "Frozen sparsemax"
    data = SurveyData()
    data.extent = TRANSLATION_M
    assert FORK % FRESH == 0 and len(data.active) == 45
    assert max(x["start_update"] for x in data.active.values()) < FORK
    data.choose(FORK)
    assert len(data.extra) == 45
    source = pinned("joint-194112.pt", home)
    sparse = pinned("sparsemax-425664.pt", home)
    assert source["updates"] == FORK and sparse["state"]["updates"] == 425664
    model = Frozen(source, sparse, freeze_xyz).cuda()
    ref = {k: v.clone() for k, v in model.fixed.state_dict().items()}
    assert model.trainable.training and not model.fixed.training
    opt = torch.optim.AdamW(model.trainable.parameters(), lr=LR, weight_decay=0.0001, fused=True)
    spec = dict(
        parents_sha256=PINS,
        xyz=XYZ_CONFIG,
        refiner=sparse["config"],
        xyz_parent=FORK,
        sparsemax_parent=425664,
        refiner_frozen=not freeze_xyz,
        steps=STEPS,
        lr=LR,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        optimizer="fresh fused AdamW on " + ("sparsemax" if freeze_xyz else "DirectXYZ") + " only",
        gradient_clip_global=CLIP,
        weight_decay=0.0001,
        loss="mean Euclidean error at step 5 only, both map types",
        selection="minimum validation final_m",
        update_limit=None,
        lr_schedule="constant",
        early_stopping=False,
        seed=SEED,
        queries=N,
        rooms=list(ROOMS),
        sigma_m=list(LEVELS),
        obstacles=list(OBSTACLES),
        maps=["true VTs", "MPUrge-star + image-source from empty survey"],
        sampling="joint training stream continued at parent update, paired true and reconstructed maps",
        augmentation="Haar SO(3) per query, common translation for each pair",
        translation_uniform_per_axis_m=[-data.extent, data.extent],
        survey_seed=SURVEY_SEED,
        positive_noise_survey_draws=COPIES,
        validation_seed=VAL_SEED,
        fixed_train_seed=FIXED_TRAIN_SEED,
        validation_every=FRESH,
        save_every=PASS,
        **data.audit(),
    )
    del source, sparse
    latest = home / "latest.pt"
    u, best, last, pending, draws = 0, None, None, [], None
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        assert spec == ck["config"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        u, best, last, pending, draws = (
            ck[k] for k in ("updates", "best", "last", "phase_stats", "last_surveys")
        )
        assert u % PASS == 0 and len(pending) == u % FRESH
        assert all(int(s["step"]) == u for s in opt.state.values())
        assert all(g["lr"] == LR for g in opt.param_groups)
        append(last, home)
        del ck
    save(home / "protocol.json", spec)
    fixed = gpu(data.panel(0, FIXED_TRAIN_SEED))
    valid = gpu(data.panel(-1, VAL_SEED))
    engine = Engine(model, opt, item(fixed, 0))
    check = engine.checks
    check["start_update"] = u
    print(label, "GPU gradient check", check, flush=True)
    probe = model.refiner.radial[-1].weight if freeze_xyz else next(model.xyz.parameters())
    first = probe.detach().clone()
    changed = "sparsemax_changed_at" if freeze_xyz else "xyz_changed_at"
    while True:
        assert all(p.grad is None and not p.requires_grad for p in model.fixed.parameters())
        drift = float(
            torch.stack(
                [(v - ref[k]).abs().max() for k, v in model.fixed.state_dict().items()]
            ).max()
        )
        assert drift == 0
        check["frozen_max_abs_change"] = drift
        if u > check["start_update"] and changed not in check:
            assert not torch.equal(first, probe)
            check[changed] = u
        if last is None or u != last["updates"] and u % FRESH == 0:
            val = engine.replay(valid, False).cpu().numpy().astype(float)
            v = summary(val)
            if u == 0:
                # Match the saved crossed evaluation on these exact 576 queries.
                with np.load(
                    HOME.parent / "archive-joint-xyz-sparsemax" / "crossed-20261220" / "paired.npz"
                ) as f:
                    expected = f["errors_cm"][0, :, 2, 2].mean(-1) / 100
                np.testing.assert_allclose(val[:, STEPS], expected, atol=0.0002, rtol=0.001)
            last = dict(
                updates=u,
                timestamp=time.time(),
                lr=LR,
                validation=v,
                fixed_train=summary(engine.replay(fixed, False).cpu().numpy().astype(float)),
                online_train=online(pending),
                by_noise_m={
                    str(x): val[[c[1] == x for c in CELLS], STEPS].mean(0).tolist() for x in LEVELS
                },
                by_obstacles_m={
                    str(x): val[[c[2] == x for c in CELLS], STEPS].mean(0).tolist()
                    for x in OBSTACLES
                },
            )
            if freeze_xyz:
                last["sub_mm_by_noise"] = {
                    str(x): val[[c[1] == x for c in CELLS], STEPS + 2].mean(0).tolist()
                    for x in LEVELS
                }
            pending = []
            if best is None or v["final_m"] < best["final_m"]:
                best = dict(updates=u, **v)
            print(label, "validation", u, v["xyz_error_m"], v["final_m"], flush=True)
        state = dict(
            config=spec,
            updates=u,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            best=best,
            last=last,
            phase_stats=pending,
            last_surveys=draws,
            next_draw_update=FORK + u,
        )
        if best["updates"] == u:
            save(home / "best.pt", state)
        save(latest, state)
        if last["updates"] == u:
            append(last, home)
        stop = (home / "STOP").exists()
        save(
            home / "status.json",
            dict(
                pid=os.getpid(),
                timestamp=time.time(),
                device=torch.cuda.get_device_name(),
                state="stopped" if stop else "training",
                lr=LR,
                updates=u,
                last=last,
                best=best,
                checks=check,
                last_surveys=draws,
                online_train=online(pending) or last["online_train"],
            ),
        )
        if stop:
            return
        yield True
        resized = data.choose(FORK + u)
        assert not resized
        batch = gpu(list(data.batches(FORK + u)))
        stats = engine.replay(batch, True)
        yield True
        steps = stats.cpu().numpy()
        if not np.isfinite(steps).all():
            raise ArithmeticError("Nonfinite training result, retaining previous checkpoint")
        pending.extend(steps.tolist())
        u += PASS
        draws = data.last_draws
        del batch, stats


class Trainer:
    def __init__(self, *, freeze_xyz=False):
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.worker = train(freeze_xyz)
        with (
            torch.random.fork_rng(devices=[torch.cuda.current_device()]),
            torch.cuda.stream(self.stream),
        ):
            self.active = next(self.worker, False)
        self.stream.synchronize()

    def launch(self):
        if self.active:
            with torch.cuda.stream(self.stream):
                self.active = next(self.worker, False)

    def finish(self):
        if self.active:
            with torch.cuda.stream(self.stream):
                self.active = next(self.worker, False)
            self.stream.synchronize()
