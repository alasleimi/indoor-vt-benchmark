"""GPU-only, single-pass XYZ regression. Runs on a separate stream of the archive GPU worker."""

import json
import os
import time

import numpy as np
import torch

from archive_xyz_data import Data, CELLS, SEED, ROOMS, LEVELS, OBSTACLES, PASS, FRESH, N
from archive_xyz_model import DirectXYZ


from archive_paths import HERE

HOME = HERE / "archive-direct-xyz"
CFG = dict(width=64, heads=4, depth=3)
LR = 0.001
REDUCE_AFTER = 682560
REDUCED_LR = 0.00025
assert REDUCE_AFTER % FRESH == 0
DECAY = 0.0001


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def gpu(rows):
    return tuple(torch.as_tensor(np.stack(a), device="cuda") for a in zip(*rows, strict=True))


def item(arrays, i):
    return tuple(t[i] for t in arrays)


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY, fused=True)


def rate_config(completed):
    # Checkpoints report the rate used for the last completed update.
    if completed <= REDUCE_AFTER:
        return dict(lr=LR, lr_schedule="constant")
    return dict(lr=REDUCED_LR, lr_schedule="manual", initial_lr=LR, lr_change_after=REDUCE_AFTER)


class Engine:
    """Fixed masks and shapes for graph replay. Only valid keys participate."""

    def __init__(self, sample):
        assert torch.cuda.is_available()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(SEED)
            self.model = DirectXYZ(**CFG).cuda()
        assert all(p.is_cuda for p in self.model.parameters())
        self.inputs = tuple(t.clone() for t in sample)
        self.train_graph = self.eval_graph = None
        self.model.train()
        self.opt = optimizer(self.model)
        self.mode = "CUDA eager"
        for _ in range(3):
            self.model.zero_grad(set_to_none=True)
            reference = self.backward()
            with torch.no_grad():
                ref_errors = self.errors()
        refs = [p.grad.detach().clone() for p in self.model.parameters()]
        self.model.zero_grad(set_to_none=True)
        graph, evalgraph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        stream = torch.cuda.current_stream()
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            self.stat = self.backward()
        with torch.no_grad(), torch.cuda.graph(evalgraph, stream=stream):
            self.err = self.errors()
        graph.replay()
        evalgraph.replay()
        torch.testing.assert_close(reference, self.stat, rtol=1e-4, atol=2e-5)
        torch.testing.assert_close(ref_errors, self.err, rtol=1e-4, atol=2e-5)
        diff = torch.cat(
            [(p.grad - g).flatten() for p, g in zip(self.model.parameters(), refs)]
        ).norm()
        assert diff.item() < 5e-4, diff.item()
        self.train_graph, self.eval_graph = graph, evalgraph
        self.mode = "CUDA graph"

    def errors(self):
        return (self.model(*self.inputs[:-1]) - self.inputs[-1]).norm(dim=-1)

    def backward(self):
        errors = self.errors().view(2, N)
        loss = errors.mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
        return torch.stack((loss.detach(), grad.detach(), *errors.detach().mean(1).unbind()))

    def feed(self, row):
        for dest, src in zip(self.inputs, row, strict=True):
            dest.copy_(src)

    def step(self):
        # The captured backward pass writes a fresh gradient into every fixed buffer.
        self.train_graph.replay()
        self.opt.step()
        return self.stat

    @torch.no_grad()
    def evaluate(self, rows):
        out = torch.empty((len(rows[0]), 2, N), device="cuda")
        for i in range(len(out)):
            self.feed(item(rows, i))
            self.eval_graph.replay()
            out[i].copy_(self.err.view(2, N))
        return out.cpu().numpy()


def shuffle(rows):
    v, vm, p, pm, t = rows
    return v, vm, p.roll(1, 1).clone(), pm.roll(1, 1).clone(), t


def sanity(engine, tiny):
    # All queries have identical VT tokens within each map type. Only their peaks differ.
    v, vm, p, pm, t = item(tiny, 0)
    assert torch.equal(v[:N], v[:1].expand_as(v[:N])) and torch.equal(
        v[N:], v[N : N + 1].expand_as(v[N:])
    )
    assert len(torch.unique(t, dim=0)) == N
    initial = engine.evaluate(tiny)
    baseline = float((t - t.mean(0)).norm(dim=-1).mean())
    ref = engine.model(v, vm, p, pm).detach()
    with torch.no_grad():
        swapped = engine.model(v.flip([1, 2]), vm.flip([1, 2]), p.flip([1, 2]), pm.flip([1, 2]))
        torch.testing.assert_close(ref, swapped, atol=1e-5, rtol=2e-5)
    record = dict(
        passed=False,
        device=torch.cuda.get_device_name(),
        examples=N,
        maps_per_query=2,
        room=ROOMS[0],
        sigma_m=0.1,
        obstacles=1,
        frame="fixed, identical for all queries",
        initial_m=float(initial.mean()),
        centroid_m=baseline,
        threshold_m=min(0.1, 0.05 * baseline),
        validation_used=False,
        lr=LR,
        trace=[],
    )
    write(HOME / "overfit.json", record)
    print("XYZ GPU overfit starting", record, flush=True)
    for i in range(1, 401):
        engine.feed(item(tiny, 0))
        for _ in range(25):
            engine.step()
        e = engine.evaluate(tiny)[0]
        if not np.isfinite(e).all():
            raise ArithmeticError("Nonfinite tiny-set error")
        row = dict(
            updates=25 * i,
            loss_m=float(e.mean()),
            true_m=float(e[0].mean()),
            reconstructed_m=float(e[1].mean()),
        )
        record["trace"].append(row)
        if max(row["true_m"], row["reconstructed_m"]) < record["threshold_m"]:
            scrambled = float(engine.evaluate(shuffle(tiny)).mean())
            record.update(shuffled_fingerprints_m=scrambled, passed=scrambled > baseline / 2)
        if i % 10 == 0 or record["passed"]:
            print("XYZ GPU overfit", row, flush=True)
            write(HOME / "overfit.json", record)
        if record["passed"]:
            return record
    raise RuntimeError("The fixed-frame overfit check did not pass. Full training has not started.")


def report(errors):
    assert np.isfinite(errors).all()
    return dict(
        loss_m=float(errors.mean()),
        true_m=float(errors[:, 0].mean()),
        reconstructed_m=float(errors[:, 1].mean()),
    )


class Trainer:
    def __init__(self):
        HOME.mkdir(exist_ok=True)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.setup()
        self.stream.synchronize()

    def setup(self):
        self.data = Data()
        audit = self.data.audit()
        tiny = gpu([self.data.tiny()])
        self.engine = e = Engine(item(tiny, 0))
        self.config = dict(
            model="DirectXYZ",
            **CFG,
            parameters=sum(p.numel() for p in e.model.parameters()),
            inputs=["VT xyz and normalized xyz in current frame", "peak ranges", "validity masks"],
            target="absolute Cartesian xyz in the same frame",
            loss="mean Euclidean distance in metres",
            source="paired true and MPUrge-star + image-source maps, empty surveys only",
            queries=N,
            paired_maps=2,
            rooms=list(ROOMS),
            sigma_m=list(LEVELS),
            obstacles=list(OBSTACLES),
            rotation="Haar SO(3) per query, common to map pair and target",
            translation="uniform per axis, half max training survey span in either direction",
            translation_extent_m=self.data.extent,
            seed=SEED,
            train_draws="72 cells, four passes with independent frames",
            optimizer="AdamW",
            weight_decay=DECAY,
            gradient_clip=2,
            **rate_config(0),
            early_stopping=False,
            update_limit=None,
            initialization="fresh, no transfer from small subset",
            selection="mean absolute position error over both map types and fixed augmented validation queries",
            native_check="same validation queries in original coordinates",
            gpu_mode=e.mode,
            device=torch.cuda.get_device_name(),
            **audit,
        )
        ck = HOME / "latest.pt"
        self.updates = 0
        self.best = None
        self.last = None
        if ck.exists():
            saved = torch.load(ck, map_location="cpu", weights_only=False)
            self.config.update(rate_config(saved["updates"]))
            assert (
                saved["config"] == self.config
                and json.loads((HOME / "overfit.json").read_text())["passed"]
            )
            e.model.load_state_dict(saved["model"])
            e.opt.load_state_dict(saved["optimizer"])
            self.updates, self.best, self.last = saved["updates"], saved["best"], saved["last"]
            assert all(int(s["step"]) == self.updates for s in e.opt.state.values())
        else:
            fresh = {k: v.detach().clone() for k, v in e.model.state_dict().items()}
            sanity(e, tiny)
            e.model.load_state_dict(fresh)
            e.opt = optimizer(e.model)
            assert not e.opt.state
            assert all(torch.equal(fresh[k], v) for k, v in e.model.state_dict().items())
        assert all(g["lr"] == self.config["lr"] for g in e.opt.param_groups)
        write(HOME / "protocol.json", self.config)
        self.val = gpu(self.data.panel(-1, 14122026))
        self.native = gpu(self.data.panel(-1, None))
        self.fixed = gpu(self.data.panel(0, 14122027))
        self.shuffled = shuffle(self.val)
        self.stats = torch.empty((FRESH, 4), device="cuda")
        if self.updates == 0:
            self.validate()
        print(
            "XYZ GPU training ready",
            self.config["parameters"],
            "parameters at",
            self.updates,
            flush=True,
        )

    def validate(self):
        e = self.engine
        val = e.evaluate(self.val)
        metric = report(val)
        row = dict(
            updates=self.updates,
            lr=e.opt.param_groups[0]["lr"],
            validation=metric,
            native=report(e.evaluate(self.native)),
            shuffled=report(e.evaluate(self.shuffled)),
            fixed_train=report(e.evaluate(self.fixed)),
        )
        if self.updates:
            s = self.stats.cpu().numpy()
            assert np.isfinite(s).all()
            row.update(
                online_train_m=float(s[:, 0].mean()),
                median_gradient=float(np.median(s[:, 1])),
                clipped_fraction=float((s[:, 1] > 2).mean()),
                true_online_m=float(s[:, 2].mean()),
                reconstructed_online_m=float(s[:, 3].mean()),
            )
        row["validation_by_noise"] = {
            str(sigma): report(val[[c[1] == sigma for c in CELLS]]) for sigma in LEVELS
        }
        row["validation_by_obstacles"] = {
            str(obs): report(val[[c[2] == obs for c in CELLS]]) for obs in OBSTACLES
        }
        self.last = row
        improved = self.best is None or metric["loss_m"] < self.best["loss_m"]
        if improved:
            self.best = dict(updates=self.updates, **metric)
        state = dict(
            config=self.config,
            updates=self.updates,
            model=e.model.state_dict(),
            optimizer=e.opt.state_dict(),
            best=self.best,
            last=row,
        )
        if improved:
            write(HOME / "best.pt", state)
        write(HOME / "latest.pt", state)
        with (HOME / "history.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print("XYZ GPU validation", self.updates, metric, flush=True)
        self.status()

    def status(self):
        write(
            HOME / "status.json",
            dict(
                pid=os.getpid(),
                timestamp=time.time(),
                device="cuda",
                lr=self.engine.opt.param_groups[0]["lr"],
                updates=self.updates,
                latest_checkpoint=self.last["updates"],
                best=self.best,
                last=self.last,
            ),
        )

    def launch(self):
        if self.updates == REDUCE_AFTER:
            # AdamW runs outside the CUDA graph. Preserve its steps and moments.
            self.config.update(rate_config(self.updates + 1))
            for group in self.engine.opt.param_groups:
                group["lr"] = self.config["lr"]
            write(HOME / "protocol.json", self.config)
            print("DirectXYZ AdamW LR after", self.updates, "=", self.config["lr"], flush=True)
        with torch.cuda.stream(self.stream):
            self.batch = gpu(list(self.data.batches(self.updates)))
            for j in range(PASS):
                self.engine.feed(item(self.batch, j))
                self.stats[self.updates % FRESH + j].copy_(self.engine.step())

    def finish(self):
        self.stream.synchronize()
        with torch.cuda.stream(self.stream):
            self.updates += PASS
            start = (self.updates - PASS) % FRESH
            if not torch.isfinite(self.stats[start : start + PASS]).all().item():
                raise ArithmeticError("Nonfinite XYZ training metric")
            if self.updates % FRESH == 0:
                self.validate()
            else:
                self.status()
        self.stream.synchronize()
