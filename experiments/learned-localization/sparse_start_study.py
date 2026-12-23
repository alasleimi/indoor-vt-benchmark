"""Matched archive-only continuations of the sparsemax validation record.

One CUDA graph for the six parameter/optimizer states. All updates are independent.
The overnight worker calls tick() between its normal scheduling rounds.
"""

import hashlib
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
import torch
from overnight_gpu_steps import grad_vector, order_and_rotations
from recurrent_geometry_models import Config, Updater
from sparse_start_inputs import CELLS, FORK, FRESH, LEVELS, PASS, ROOT, Draws, choices, digest
from torch.nn import functional as F
from train_recurrent_archive import Episodes, writejson, writept

PIN = ROOT / "parent-425664.pt"
SHA = "2b32bc4df18adab7796e462bdbe8eb23fdacdd7ee5a2cf19151416042ed1efb0"
LR = 0.00025
# Fraction of the start loss assigned to exact positions, worsening penalty, training draws.
ARMS = {
    "control": (0.5, 1, 1),
    "A-exact10": (0.1, 1, 1),
    "B-no-penalty": (0.5, 0, 1),
    "C-exact10-no-penalty": (0.1, 0, 1),
    "D-map-only": (0.0, 0, 1),
    "E-four-surveys": (0.5, 1, 4),
}
CRITERIA = {
    "best": "five_m",
    "best-map": "reconstructed_map_start_m",
    "best-objective": "objective_m",
}


def spec(name):
    w, c, k = ARMS[name]
    return dict(exact_weight=w, penalty=c, draws=k)


def log(path, record):
    with path.open("a", encoding="utf8") as f:
        print(json.dumps(record, allow_nan=False), file=f)


def numbers(m):
    return sum(p.numel() for p in m.parameters())


def coeffs(name):
    w, c, _ = ARMS[name]
    return torch.tensor([2 * (1 - w), 2 * w, c], device="cuda", dtype=torch.float32)


def weighted(e, coef):
    # e axes: time, VT map, start type (MAP, exact), query.
    vals = e[1:] + coef[2] * (e[1:] - e[:-1]).relu()
    return (vals * coef[:2].reshape(1, 1, 2, 1)).mean()


def trainstep(model, batch, rotation, coef):
    e, _, _ = model.trace(batch, rotation=rotation)
    loss = weighted(e, coef)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=False)
    return torch.stack(
        [loss.detach(), norm, e[-1, 1, 0].detach().mean(), e[-1, 1, 1].detach().mean()]
    )


def check_steps(model, optimizer, update):
    # The confidence head joined the pretrained uniform model at update 215,424.
    # AdamW bias correction depends on each parameter's actual age.
    for name, p in model.named_parameters():
        expected = update - (215424 if name.startswith("confidence.") else 0)
        actual = int(optimizer.state[p]["step"])
        if actual != expected:
            raise ValueError((name, actual, expected))


def load(file):
    return torch.load(file, map_location="cpu", weights_only=False)


def make_panel(batches, qmax, vmax):
    def pad(batch):
        q, mask, v, vm, x, y = batch
        dq = qmax - q.shape[-1]
        dv = vmax - v.shape[-2]
        assert dq >= 0 and dv >= 0
        return (
            F.pad(q, (0, dq)),
            F.pad(mask, (0, dq)),
            F.pad(v, (0, 0, 0, dv)),
            F.pad(vm, (0, dv)),
            x,
            y,
        )

    return tuple(torch.stack(z).contiguous() for z in zip(*(pad(b) for b in batches)))


def item(panel, i):
    return tuple(t[i] for t in panel)


class Engine:
    """The graph owns buffers and gradients, never an optimizer or a branch's moments."""

    def __init__(self, parent, example):
        cfg = Config(**parent["config"])
        assert (cfg.steps, cfg.solver, cfg.width, cfg.depth, cfg.lr) == (
            5,
            "transfer-sparse-radial",
            24,
            3,
            LR,
        )
        self.model = Updater(cfg).cuda()
        self.model.load_state_dict(parent["model"], strict=True)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=LR, weight_decay=0.0001)
        self.input = tuple(t.clone() for t in example)
        self.rot = torch.eye(3, device="cuda")
        self.coef = coeffs("control")
        self.train_graph = torch.cuda.CUDAGraph()
        self.val_graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.current_stream()
        for _ in range(3):
            self.opt.zero_grad(set_to_none=True)
            test = trainstep(self.model, self.input, self.rot, self.coef)
            before = self.measure()
        assert test.isfinite().all() and test[1] > 0
        grad = grad_vector(self.model).clone()
        self.opt.zero_grad(set_to_none=True)
        stream.synchronize()
        with torch.cuda.graph(self.train_graph, stream=stream):
            self.stats = trainstep(self.model, self.input, self.rot, self.coef)
        with torch.cuda.graph(self.val_graph, stream=stream):
            self.observed = self.measure()
        self.train_graph.replay()
        self.val_graph.replay()
        torch.testing.assert_close(test, self.stats, atol=2e-6, rtol=1e-4)
        torch.testing.assert_close(self.observed, before, atol=2e-6, rtol=1e-4)
        rel = float((grad_vector(self.model) - grad).norm() / grad.norm())
        assert rel < 5e-4
        self.checks = dict(gradient_relative_error=rel, parameters=numbers(self.model))
        # Replay against explicit per-start losses and confirm the no-exact branch
        # contributes precisely zero gradient from the exact position.
        stats = {}
        e = before[:-1]
        for name, (w, c, _) in ARMS.items():
            coef = coeffs(name)
            z = e.clone().requires_grad_()
            loss = weighted(z, coef)
            loss.backward()
            if w == 0:
                assert not torch.count_nonzero(z.grad[:, :, 1])
            v = e[1:] + c * (e[1:] - e[:-1]).relu()
            want = (1 - w) * v[:, :, 0].mean() + w * v[:, :, 1].mean()
            self.coef.copy_(coef)
            self.train_graph.replay()
            torch.testing.assert_close(self.stats[0], want, atol=2e-6, rtol=1e-4)
            assert self.stats[1].item() > 0
            stats[name] = float(want)
        self.checks["objective_parity_m"] = stats

    @torch.no_grad()
    def measure(self):
        e, _, positions = self.model.trace(self.input)
        delta = (positions[-1] - positions[0]).norm(dim=-1).reshape(1, *e.shape[1:])
        return torch.cat([e, delta], dim=0)

    def restore(self, ck, name, u):
        # In-place copies leave the captured parameter and gradient addresses unchanged.
        self.model.load_state_dict(ck["model"], strict=True)
        self.opt.load_state_dict(ck["optimizer"])
        assert len(self.opt.state) == len(list(self.model.parameters()))
        check_steps(self.model, self.opt, u)
        assert self.opt.param_groups[0]["lr"] == LR
        self.coef.copy_(coeffs(name))

    def feed(self, panel, i):
        for t, s in zip(self.input, panel, strict=True):
            t.copy_(s[i])

    def step(self, panel, order, rotations):
        out = torch.empty((PASS, 4), device="cuda")
        for j, i in enumerate(order):
            self.feed(panel, int(i))
            self.rot.copy_(rotations[j])
            self.train_graph.replay()
            self.opt.step()
            out[j].copy_(self.stats)
        a = out.cpu().numpy()
        if not np.isfinite(a).all():
            raise ArithmeticError("Nonfinite gradient/loss")
        return a

    @torch.no_grad()
    def eval(self, panel):
        out = torch.empty((PASS, *self.observed.shape), device="cuda")
        for i in range(PASS):
            self.feed(panel, i)
            self.val_graph.replay()
            out[i].copy_(self.observed)
        vals = out.cpu().numpy()
        assert np.isfinite(vals).all()
        return vals


def summarize(vals, labels, name):
    # Full paired validation remains identical even for D, which has no exact-start training loss.
    w, c, _ = ARMS[name]
    e = vals[:, :-1].astype(float)
    up = np.maximum(0, e[:, 1:] - e[:, :-1])
    v = e[:, 1:] + c * up

    def stats(i):
        final = e[i, -1, 1, 0]
        drift = e[i, -1, 1, 1]
        moves = vals[i, -1, 1, 0]
        return dict(
            map_m=float(final.mean()),
            p90_m=float(np.percentile(final, 90)),
            drift_m=float(drift.mean()),
            below_1cm=int((moves < 0.01).sum()),
            n=int(final.size),
            median_move_m=float(np.median(moves)),
            start_m=float(e[i, 0, 1, 0].mean()),
            trajectory_m=e[i, :, 1, 0].mean(axis=(0, 2)).tolist(),
        )

    return dict(
        five_m=float((e[:, 1:] + up).mean()),
        objective_m=float((1 - w) * v[:, :, :, 0].mean() + w * v[:, :, :, 1].mean()),
        reconstructed_map_start_m=float(e[:, -1, 1, 0].mean()),
        reconstructed_exact_drift_m=float(e[:, -1, 1, 1].mean()),
        map_p90_m=float(np.percentile(e[:, -1, 1, 0], 90)),
        true_map_start_m=float(e[:, -1, 0, 0].mean()),
        by_noise={str(s): stats(labels[:, 1] == s) for s in LEVELS},
        by_obstacles={str(o): stats(labels[:, 2] == o) for o in (0, 1, 3, 5)},
    )


def atomic(fn, path, obj):
    for attempt in range(4):
        try:
            return fn(path, obj)
        except (OSError, RuntimeError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


class Study:
    def __init__(self):
        assert digest(PIN) == SHA
        parent = load(PIN)
        assert (
            parent["state"]["updates"] == FORK
            and parent["state"]["best"] == parent["state"]["history"][-1]["five_m"]
        )
        assert parent["next_block"] == FORK // FRESH and parent["next_pass"] == 0
        self.draws = Draws()
        self.data = Episodes()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="survey-draws")
        self.next = None
        self.block = None
        self.raw = None
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.qmax = self.draws.m.cases.data["ranges"].shape[1]
        self.vmax = max(
            len(v)
            for r in range(3)
            for s in LEVELS
            for split in (False, True)
            for pair in self.data.maps(r, s, split)
            for v in pair
        )
        self.vmax = max(self.vmax, max(len(v) for pair in self.draws.maps.values() for v in pair))
        val = self.data.store.batches("validation")
        self.labels = np.array(
            [[int(r["room"]), float(r["sigma"]), int(r["obstacles"])] for r in val]
        )
        assert all(int(r["split"]) == 1 and not r["training_survey"] for r in val)
        assert sorted(map(tuple, self.labels)) == sorted(CELLS)
        self.protocol = dict(
            parent=PIN.name,
            sha256=SHA,
            absolute_fork_update=FORK,
            lr=LR,
            maps="50% true, 50% reconstructed for every query",
            steps=5,
            queries=8,
            passes=4,
            rotation_seed="numpy SEED 20261209 + absolute block, original pass permutation and SO(3) rotations",
            arms={n: spec(n) for n in ARMS},
            training_survey_sha=self.draws.fingerprints,
            starting_block=FORK // FRESH,
            loss="Per-step mean error plus penalty * relu(current - previous), gradients through both",
            landmarks="best = common conservative validation, best-map = reconstructed MAP-start final error, best-objective = branch validation objective",
            optimizer="AdamW restored, constant rate, clip 2, no automatic stopping",
            validation="original held-out R1, R2, L queries, both starts, original maps only",
        )
        writejson(ROOT / "protocol.json", self.protocol)
        with (
            torch.random.fork_rng(devices=[torch.cuda.current_device()]),
            torch.cuda.stream(self.stream),
        ):
            self.val = tuple(
                x.cuda()
                for x in make_panel([self.data.pack(r, "cpu") for r in val], self.qmax, self.vmax)
            )
            self.eng = Engine(parent, item(self.val, 0))
            initial = self.eng.eval(self.val)
            check = summarize(initial, self.labels, "control")
            original = parent["state"]["history"][-1]
            for k in ("five_m", "reconstructed_map_start_m", "reconstructed_exact_drift_m"):
                if abs(check[k] - original[k]) > 2e-5:
                    raise ValueError((k, check[k], original[k]))
            writejson(
                ROOT / "checks.json",
                dict(
                    **self.eng.checks,
                    original=original,
                    recomputed={
                        k: check[k]
                        for k in (
                            "five_m",
                            "reconstructed_map_start_m",
                            "reconstructed_exact_drift_m",
                        )
                    },
                    all_extra_surveys_verified=len(self.draws.maps),
                    query_padding=self.qmax,
                    vt_padding=self.vmax,
                ),
            )
            self.completed = {}
            for name in ARMS:
                home = ROOT / name
                home.mkdir(exist_ok=True)
                latest = home / "latest.pt"
                if latest.exists():
                    ck = load(latest)
                    assert ck["state"]["parent_sha256"] == SHA and ck["settings"] == spec(name)
                    self.completed[name] = ck["state"]["updates"]
                    continue
                self.eng.restore(parent, name, FORK)
                state = dict(
                    updates=FORK,
                    fork_update=FORK,
                    parent_sha256=SHA,
                    records={},
                    pending=[],
                    last_turn=None,
                )
                self.save(name, state, initial)
            self.stream.synchronize()
        self.setup_at = time.time()
        print("Sparsemax matched runs ready", self.completed, flush=True)

    def save(self, name, state, val):
        home = ROOT / name
        u = state["updates"]
        changes = []
        if val is not None:
            v = summarize(val, self.labels, name)
            if state["pending"]:
                z = np.array(state["pending"])
                v.update(
                    online_train_m=float(z[:, 0].mean()),
                    gradient_mean=float(z[:, 1].mean()),
                    clip_fraction=float((z[:, 1] > 2).mean()),
                    online_map_m=float(z[:, 2].mean()),
                    online_exact_drift_m=float(z[:, 3].mean()),
                )
            state["pending"] = []
            v.update(updates=u, since_fork=u - FORK, lr=LR, timestamp=time.time())
            state["validation"] = v
            for tag, key in CRITERIA.items():
                if tag not in state["records"] or v[key] < state["records"][tag]["value_m"]:
                    changes.append(tag)
                    state["records"][tag] = dict(updates=u, value_m=v[key], criterion=key)
            state["best"] = state["records"]["best"]["value_m"]
        ck = dict(
            model=self.eng.model.state_dict(),
            optimizer=self.eng.opt.state_dict(),
            config=asdict(self.eng.model.cfg),
            settings=spec(name),
            state=state,
            next_block=u // FRESH,
            next_pass=(u % FRESH) // PASS,
        )
        check_steps(self.eng.model, self.eng.opt, u)
        for tag in changes:
            atomic(writept, home / (tag + ".pt"), ck)
        atomic(writept, home / "latest.pt", ck)
        if val is not None:
            log(home / "history.jsonl", state["validation"])
        self.completed[name] = u
        status = {k: v for k, v in state.items() if k != "pending"}
        status.update(lr=LR, settings=spec(name), since_fork=u - FORK, saved_at=time.time())
        atomic(writejson, home / "status.json", status)

    def panel(self, block, phase):
        if self.block != block:
            if self.next is not None and self.next[0] == block:
                if not self.next[1].done():
                    return None
                data = self.next[1].result()
            elif block == FORK // FRESH:
                data = self.draws.read(block)
            else:
                self.next = (block, self.executor.submit(self.draws.read, block))
                return None
            self.rows, self.xs = data
            assert np.array_equal(
                self.xs[0], np.stack([r["initial"] for r in self.rows]).astype("f")
            )
            self.raw = make_panel(
                [self.data.pack(r, "cpu") for r in self.rows], self.qmax, self.vmax
            )
            self.block = block
            self.next = (block + 1, self.executor.submit(self.draws.read, block + 1))
        q, qm, v, vm, x, y = self.raw
        alt = v.clone()
        am = vm.clone()
        ax = x.clone()
        ids = choices(block, phase)
        for i, r in enumerate(self.rows):
            room = int(r["room"])
            level = LEVELS.index(float(r["sigma"]))
            if not level:
                continue
            draw = ids[room, level]
            if not draw:
                continue
            alt[i, 1].zero_()
            am[i, 1].zero_()
            for a, p in enumerate(self.draws.maps[room, level, draw]):
                alt[i, 1, a, : len(p)].copy_(torch.from_numpy(p))
                am[i, 1, a, : len(p)] = True
            ax[i].copy_(torch.from_numpy(self.xs[draw, i]))
        assert torch.equal(alt[:, 0], v[:, 0]) and torch.equal(am[:, 0], vm[:, 0])
        base = tuple(t.cuda() for t in self.raw)
        augmented = (base[0], base[1], alt.cuda(), am.cuda(), ax.cuda(), base[5])
        return base, augmented, {f"r{r}_s{LEVELS[level]:g}": d for (r, level), d in ids.items()}

    def active(self):
        return [n for n in ARMS if not (ROOT / n / "STOP").exists()]

    def turn(self, stop):
        names = self.active()
        if not names or stop():
            return False
        u = min(self.completed[n] for n in names)
        names = [n for n in names if self.completed[n] == u]
        block, offset = divmod(u, FRESH)
        phase = offset // PASS
        t0 = time.monotonic()
        with torch.cuda.stream(self.stream):
            data = self.panel(block, phase)
            if data is None:
                return False
            base, augmented, selection = data
            order, rotations = order_and_rotations(block, phase, PASS)
            rotated = rotations.cpu().numpy()
            verify = hashlib.sha256(
                order.tobytes()
                + rotated.tobytes()
                + base[0].cpu().numpy().tobytes()
                + base[-1].cpu().numpy().tobytes()
            ).hexdigest()
            for name in names:
                if stop():
                    break
                if (ROOT / name / "STOP").exists():
                    continue
                ck = load(ROOT / name / "latest.pt")
                state = ck["state"]
                assert state["updates"] == u and ck["settings"] == spec(name)
                self.eng.restore(ck, name, u)
                multi = ARMS[name][-1] > 1
                stats = self.eng.step(augmented if multi else base, order, rotations)
                state["pending"].extend(stats.tolist())
                state["updates"] += PASS
                state["last_turn"] = dict(
                    block=block,
                    pass_index=phase,
                    paired_batch_sha256=verify,
                    last_train_m=float(stats[:, 0].mean()),
                    mean_gradient=float(stats[:, 1].mean()),
                    clip_fraction=float((stats[:, 1] > 2).mean()),
                    survey_draws=selection if multi else "original",
                )
                val = self.eng.eval(self.val) if state["updates"] % FRESH == 0 else None
                self.save(name, state, val)
            self.stream.synchronize()
        log(
            ROOT / "passes.jsonl",
            dict(
                timestamp=time.time(),
                elapsed=time.monotonic() - t0,
                from_update=u,
                completed=self.completed,
                paired_batch_sha256=verify,
                survey_draws=selection,
            ),
        )
        print("Sparsemax start/loss pass", self.completed, flush=True)
        return True


class Companion:
    def __init__(self):
        self.study = None
        self.retry_after = 0.0

    def tick(self, worker_stop):
        def stop():
            return (
                worker_stop.exists() or (ROOT / "STOP").exists() or not (ROOT / "ENABLED").exists()
            )

        if stop() or time.monotonic() < self.retry_after:
            return
        try:
            if self.study is None:
                self.study = Study()
            # One complete paired block per scheduling sweep. If inputs are still
            # being prepared, return immediately to the existing experiments.
            for _ in range(4):
                if not self.study.turn(stop):
                    break
                if all(self.study.completed[n] % FRESH == 0 for n in self.study.active()):
                    break
        except Exception:
            with (ROOT / "worker.err").open("a") as f:
                print(time.ctime(), file=f)
                traceback.print_exc(file=f)
            # Other experiments stay live. Each arm resumes from its own last full pass.
            if self.study is not None:
                self.study.executor.shutdown(wait=False, cancel_futures=True)
            self.study = None
            self.retry_after = time.monotonic() + 15
            torch.cuda.empty_cache()
