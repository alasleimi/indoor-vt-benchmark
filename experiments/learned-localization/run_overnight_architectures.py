"""Time-share indefinitely, measuring the throughput of actual mixed-model updates."""

import gc
import hashlib
import json
import time
import traceback
from dataclasses import asdict
from functools import lru_cache

import numpy as np
import torch

from overnight_architectures import CONFIGS as INITIAL_CONFIGS, DEST, REPEATS, original as geo
from extended_overnight_arms import (
    ADDED,
    PARENT,
    PARENT_UPDATE,
    PARENT_SHA,
    TRANSFER,
    initialize_transfer,
)

from overnight_gpu_steps import UpdateLane, pad_batches, run_packed
from recurrent_archive_data import Measurements, draw_block
from archive_worker_lock import worker_lock
import cube_start_arm as cube

CONFIGS = {**INITIAL_CONFIGS, **ADDED}

# The random-start task shares GPU time, but has its own validation objective.
CUBE_ENABLED = (cube.HOME / "ENABLED").exists()
if CUBE_ENABLED:
    CONFIGS[cube.NAME] = cube.CFG

MIB = 1024**2
PASS = len(geo.CELLS)
STATE = DEST / "arms"
PREFIX = geo.OUT / "width48-replay-lr19" / "step-003456.pt"

# These changes take effect after complete validation blocks. UpdateLane keeps
# AdamW outside its CUDA graph and reloads the optimizer for each new block.
LR_CHANGES = {
    "depth3-transfer-sparse": dict(after_update=331776, lr=0.00025),
    "w64-depth2": dict(after_update=371808, lr=0.00025),
    "w64-depth2-null": dict(after_update=436896, lr=0.00025),
    "ten-steps": dict(after_update=465984, lr=0.00025),
}
assert all(change["after_update"] % geo.VALID_EVERY == 0 for change in LR_CHANGES.values())


def rate_for_update(name, update):
    change = LR_CHANGES.get(name)
    if change and update > change["after_update"]:
        return change["lr"]
    return CONFIGS[name].lr


def json_at(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def available(name):
    if name == cube.NAME:
        return cube.SOURCE.is_file() and (cube.HOME / "ENABLED").exists()
    if name in TRANSFER:
        return PARENT.is_file()
    return (geo.pretrain_home(name) / "complete.json").exists()


def log(name, data):
    with (DEST / name).open("a", encoding="utf-8") as f:
        print(json.dumps(dict(time=time.time(), **data)), file=f)


def open_arm(name):
    cfg = CONFIGS[name]
    home = STATE / name
    home.mkdir(exist_ok=True, parents=True)
    m = (
        geo.build("depth3", "cuda", warm=False)
        if name == cube.NAME
        else geo.build(name, "cuda", warm=name not in TRANSFER)
    )
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr, weight_decay=0.0001)
    path = home / "latest.pt"
    state = dict(updates=0, source="one-step pretrained", phase_stats=[], history=[], best=None)
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        state = ck["state"]
        assert ck["config"] == dict(asdict(cfg), lr=rate_for_update(name, state["updates"]))
    elif name == cube.NAME:
        ck = cube.initialize(state)
    elif name in TRANSFER:
        initialize_transfer(m, opt, state)
        ck = None
    elif name == "width48":
        ck = torch.load(PREFIX, map_location="cpu", weights_only=False)
        assert ck["config"] == asdict(cfg) and ck["updates"] == 3456
        assert all(r["lr"] == 0.001 for r in ck["history"] if r["updates"])
        assert all(int(s["step"]) == 3456 for s in ck["optimizer"]["state"].values())
        assert (
            hashlib.sha256((geo.pretrain_home(name) / "selected.pt").read_bytes()).hexdigest()
            == ck["protocol"]["pretrained_sha256"]
        )
        state.update(updates=3456, source="original width48 replay full AdamW checkpoint at 3456")
    else:
        ck = None
    if ck is not None:
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        assert all(
            group["lr"] == rate_for_update(name, state["updates"]) for group in opt.param_groups
        )
        if name == cube.NAME:
            assert state["parent_sha256"] == cube.SHA
            assert all(int(s["step"]) == state["updates"] for s in opt.state.values())
    lr = rate_for_update(name, state["updates"] + 1)
    for group in opt.param_groups:
        if group["lr"] != lr:
            print(
                name,
                "after update",
                state["updates"],
                "AdamW LR",
                group["lr"],
                "->",
                lr,
                flush=True,
            )
            group["lr"] = lr
    return m, opt, state


@torch.no_grad()
def validate(model, panel, state, cfg):
    # Preserve the original reductions, moving only the two requested tensors
    # to the host once per panel. Direction reversals are unused by this search.
    model.eval()
    errors_by_batch = []
    loss_by_batch = []
    for batch in panel:
        e, loss_value, _ = model.trace(batch, cfg.steps)
        errors_by_batch.append(e)
        loss_by_batch.append(loss_value.mean(dim=(1, 2, 3)))
    loss = torch.stack(loss_by_batch).cpu().numpy()
    errors = torch.stack(errors_by_batch).cpu().numpy().mean(axis=(0, 4))
    model.train()
    r = dict(
        updates=state["updates"],
        native_m=float(loss.mean()),
        five_m=float(loss[:, :5].mean()),
        reconstructed_map_start_m=float(errors[5, 1, 0]),
        reconstructed_exact_drift_m=float(errors[5, 1, 1]),
    )
    if state["phase_stats"]:
        r["online_train_m"] = float(np.mean(state["phase_stats"]))
    state["history"].append(r)
    state["phase_stats"] = []
    return r


def save(name, m, opt, state):
    home = STATE / name
    lr = opt.param_groups[0]["lr"]
    assert lr == rate_for_update(name, state["updates"])
    ck = dict(
        config=dict(asdict(CONFIGS[name]), lr=lr),
        model=m.state_dict(),
        optimizer=opt.state_dict(),
        state=state,
        next_block=state["updates"] // geo.VALID_EVERY,
        next_pass=state["updates"] % geo.VALID_EVERY // PASS,
    )
    row = state["history"][-1]
    if row["updates"] == state["updates"]:
        row["lr"] = lr
    best = row["updates"] == state["updates"] and (
        state["best"] is None or row["five_m"] < state["best"]
    )
    if best:
        state["best"] = row["five_m"]
        geo.writept(home / "best.pt", ck)
    geo.writept(home / "latest.pt", ck)
    geo.writejson(
        home / "status.json",
        dict(
            updates=state["updates"],
            lr=lr,
            best=state["best"],
            validation=row,
            source=state["source"],
            latest_online_m=state.get("latest_online_m"),
            **(
                {k: state.get(k) for k in ("fork_update", "last_pass")} if name == cube.NAME else {}
            ),
        ),
    )
    geo.writejson(home / "history.json", state["history"])


def scoreboard():
    rows = [
        "# BearingCorrection overnight search",
        "",
        "Recurrent AdamW starts at 0.001. "
        + " ".join(
            f"{name} uses {change['lr']} after update {change['after_update']:,}."
            for name, change in LR_CHANGES.items()
        )
        + " Validation uses the same archived queries in R1, R2 and L. "
        "Error and exact-start drift use the reconstructed map at step five. Validation is refreshed every 288 optimizer updates. "
        "W48 resumes with its first 3,456 compatible updates and AdamW moments.",
        "",
        "| Architecture | Updates | Validation update | Five-step loss (cm) | Native loss (cm) | MAP-start error (cm) | Exact-start drift (cm) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in CONFIGS:
        if name == cube.NAME:
            continue
        st = json_at(STATE / name / "status.json", {})
        if st:
            v = st["validation"]
            rows.append(
                f"| {name} | {st['updates']:,} | {v['updates']:,} | {100 * v['five_m']:.3f} | {100 * v['native_m']:.3f} | {100 * v['reconstructed_map_start_m']:.3f} | {100 * v['reconstructed_exact_drift_m']:.3f} |"
            )
        else:
            label = "ready" if available(name) else "one-step pretraining"
            rows.append(f"| {name} | {label} | | | | | |")
    if CUBE_ENABLED:
        s = json_at(cube.HOME / "status.json", {})
        if s:
            v = s["validation"]
            rows += [
                "",
                "### Uniform W24 Ã—3 with random and exact starts",
                "",
                f"{s['updates'] - cube.FORK:,} new updates. Validation at {v['updates']:,} total updates. "
                f"Random-start loss with exact starts {100 * v['five_m']:.2f} cm. "
                f"Reconstructed-map errors after five steps are {100 * v['reconstructed_random_start_m']:.2f} cm from random, "
                f"{100 * v['reconstructed_exact_drift_m']:.2f} cm from exact and {100 * v['reconstructed_map_start_m']:.2f} cm from MPUrge-MAP.",
            ]
    tmp = DEST / "RESULTS.tmp"
    tmp.write_text("\n".join(rows) + "\n", encoding="utf-8")
    tmp.replace(DEST / "RESULTS.md")


class XYZCompanion:
    """Keep each XYZ experiment on its own stream outside the MAP-start rankings."""

    def __init__(self, mode):
        self.mode = mode
        self.trainer = None
        self.root = (
            DEST.parents[1]
            / {
                "direct": "archive-direct-xyz",
                "joint": "archive-joint-xyz-sparsemax",
                "frozen": "archive-xyz-frozen-sparsemax",
                "frozen_xyz": "archive-frozen-xyz-sparsemax",
            }[mode]
        )
        self.retry_after = 0

    def enabled(self):
        return (self.root / "ENABLED").exists() and not (self.root / "STOP").exists()

    def call(self, operation):
        try:
            if operation == "start":
                if not self.enabled():
                    self.trainer = None
                    return
                if self.trainer is None and time.monotonic() >= self.retry_after:
                    if self.mode in ("frozen", "frozen_xyz"):
                        import train_frozen_sparse_xyz as trainer_module
                    elif self.mode == "joint":
                        import train_joint_xyz_sparse as trainer_module
                    else:
                        import train_archive_xyz as trainer_module
                    if self.mode == "frozen_xyz":
                        assert self.root == trainer_module.REVERSE_HOME
                        self.trainer = trainer_module.Trainer(freeze_xyz=True)
                    else:
                        assert self.root == trainer_module.HOME
                        self.trainer = trainer_module.Trainer()
                    # Checkpoint a complete first block before sharing the GPU.
                    if self.mode == "direct" and self.trainer.updates == 0:
                        for _ in range(geo.VALID_EVERY // PASS):
                            self.trainer.launch()
                            self.trainer.finish()
            elif self.trainer is not None:
                getattr(self.trainer, operation)()
                if self.mode != "direct" and not self.trainer.active:
                    self.trainer = None
        except Exception:
            # A failed XYZ check must never discard another experiment's updates.
            with (self.root / "worker.err").open("a", encoding="utf-8") as f:
                print(time.ctime(), operation, file=f)
                traceback.print_exc(file=f)
            self.trainer = None
            self.retry_after = time.monotonic() + 60


def train():
    torch.set_num_threads(2)
    STATE.mkdir(parents=True, exist_ok=True)
    data = geo.Episodes()
    panel, validation_rows = geo.val_panel(data, "cuda")
    cube_panel = cube.setup(panel, validation_rows) if CUBE_ENABLED else None

    def evaluate(n, m, state):
        if n == cube.NAME:
            return cube.validate(m, panel, cube_panel, state)
        return validate(m, panel, state, CONFIGS[n])

    sampler = None
    companions = [XYZCompanion(mode) for mode in ("direct", "joint", "frozen", "frozen_xyz")]

    def xyz_streams(operation):
        for companion in companions:
            companion.call(operation)

    @lru_cache(maxsize=3)
    def batches(block):
        nonlocal sampler
        # While archived measurements for the existing arms are prepared on
        # the host, overlap a pass of XYZ updates on its GPU stream.
        xyz_streams("launch")
        if geo.block_path(block).exists():
            rows = data.store.batches(geo.block_path(block).stem)
        else:
            if sampler is None:
                sampler = Measurements()
            rows = draw_block(sampler, block)
        xyz_streams("finish")
        raw = [data.pack(row, "cuda") for row in rows]
        assert len(raw) == PASS
        return raw, pad_batches(raw)

    geo.writejson(
        DEST / "protocol.json",
        dict(
            learning_rate=0.001,
            learning_rate_changes=LR_CHANGES,
            optimizer="AdamW",
            weight_decay=0.0001,
            gradient_clip=2,
            seed=geo.SEED,
            training=geo.PROTOCOL,
            passes_per_block=geo.VALID_EVERY // PASS,
            schedule="Constant between listed manual changes. No automatic decay or stopping rule.",
            pretraining=geo.protocol()["initialization"],
            checkpoints="full AdamW after each 72 updates; best common five-step validation checkpoint retained",
            transfers=dict(
                arms=sorted(TRANSFER),
                parent_sha256=PARENT_SHA,
                parent_update=PARENT_UPDATE,
                weights="uniform over valid VTs at initialization",
                inherited_adamw=True,
            ),
            arms={
                n: dict(
                    config=asdict(c),
                    original_id=REPEATS.get(n),
                    parameters=sum(p.numel() for p in geo.Updater(c).parameters()),
                )
                for n, c in CONFIGS.items()
                if n != cube.NAME
            },
            random_start_fork=cube.protocol() if CUBE_ENABLED else None,
        ),
    )
    scoreboard()
    measured = {}
    validated = set()
    eager = {}
    while not (DEST / "STOP").exists():
        xyz_streams("start")
        names = [n for n in CONFIGS if available(n) and not (STATE / n / "STOP").exists()]
        if not names:
            if any(c.trainer is not None for c in companions):
                xyz_streams("launch")
                xyz_streams("finish")
                continue
            time.sleep(10)
            continue

        def priority(n):
            st = json_at(STATE / n / "status.json", {})
            u = st.get("updates", 3456 if n == "width48" else 0)
            c = CONFIGS[n]
            if n == cube.NAME:
                return (u - cube.FORK, c.width * c.steps * c.depth)
            return (u - (3456 if n == "width48" else 0), c.width * c.steps * c.depth)

        names.sort(key=priority)
        while names and not (DEST / "STOP").exists():
            lanes = []
            entries = []
            before_pack = time.monotonic()
            while names:
                n = names[0]
                cfg = CONFIGS[n]
                free, total = torch.cuda.mem_get_info()
                guess = (
                    measured.get(
                        n, max(240, 260 * (cfg.width / 24) ** 0.75 * cfg.depth * cfg.steps / 5)
                    )
                    * MIB
                )
                if lanes and free < guess + max(540 * MIB, total * 0.12):
                    break
                m, opt, state = open_arm(n)
                u = state["updates"]
                if not state["history"]:
                    baseline = evaluate(n, m, state)
                    if n in TRANSFER:
                        expected = torch.load(PARENT, map_location="cpu", weights_only=False)[
                            "state"
                        ]["best"]
                        assert abs(baseline["five_m"] - expected) < 5e-5, (
                            n,
                            baseline["five_m"],
                            expected,
                        )
                    save(n, m, opt, state)
                block, within = divmod(u, geo.VALID_EVERY)
                raw, padded = (None, None) if n == cube.NAME else batches(block)
                lane_type = cube.CubeLane if n == cube.NAME else UpdateLane
                before = torch.cuda.memory_reserved()
                free_before = torch.cuda.mem_get_info()[0]
                lane = None
                reason = None
                try:
                    lane = lane_type(
                        m,
                        opt,
                        raw,
                        padded,
                        block,
                        within // PASS,
                        verify=n not in validated,
                        eager=n in eager,
                    )
                except (RuntimeError, ArithmeticError) as exc:
                    reason = str(exc)
                if lane is None:
                    gc.collect()
                    torch.cuda.empty_cache()
                    if "out of memory" in reason.lower() and lanes:
                        m = opt = None
                        gc.collect()
                        torch.cuda.empty_cache()
                        break
                    eager[n] = reason
                    log("fallback.jsonl", dict(name=n, reason=reason))
                    lane = lane_type(m, opt, raw, padded, block, within // PASS, eager=True)
                if n not in validated:
                    log(
                        "implementation-checks.jsonl",
                        dict(name=n, graph=lane.graph is not None, **lane.parity),
                    )
                    validated.add(n)
                # Graph-private activation/workspace pools remain reserved after capture.
                reserved = torch.cuda.memory_reserved() - before
                device_delta = free_before - torch.cuda.mem_get_info()[0]
                measured[n] = max(150, max(reserved, device_delta) / MIB * 1.10)
                names.pop(0)
                entries.append((n, state))
                lanes.append(lane)
            print("Training", [(n, s["updates"]) for n, s in entries], flush=True)
            # Each original block is traversed four times. Reuse its graphs until
            # the first lane needs a fresh block; unfinished lanes resume exactly.
            setup_seconds = time.monotonic() - before_pack
            remaining = min(
                (geo.VALID_EVERY - (s["updates"] % geo.VALID_EVERY)) // PASS for n, s in entries
            )
            preferred = None
            for idx in range(remaining):
                if idx:
                    if (DEST / "STOP").exists() or any(
                        (STATE / n / "STOP").exists() for n, s in entries
                    ):
                        break
                    for lane, (n, state) in zip(lanes, entries):
                        b, w = divmod(state["updates"], geo.VALID_EVERY)
                        lane.next_pass(b, w // PASS)
                xyz_streams("launch")
                info = run_packed(lanes, preferred)
                xyz_streams("finish")
                preferred = info["lanes"]
                info["arms"] = [n for n, s in entries]
                info["setup_seconds"] = setup_seconds if idx == 0 else 0
                info["estimated_lane_mib"] = {n: round(measured[n]) for n, s in entries}
                log("packing.jsonl", info)
                print(info, flush=True)
                for lane, (n, state) in zip(lanes, entries):
                    stats = lane.stats.cpu().numpy()
                    if not np.isfinite(stats).all():
                        (STATE / n / "STOP").write_text(
                            "Numerically non-finite turn; previous full checkpoint retained.\n"
                        )
                        log(
                            "failures.jsonl",
                            dict(
                                name=n,
                                updates=state["updates"],
                                reason="nonfinite loss or gradient",
                            ),
                        )
                        continue
                    state["updates"] += len(stats)
                    state["latest_online_m"] = float(stats[:, 0].mean())
                    state["phase_stats"].append(state["latest_online_m"])
                    if n == cube.NAME:
                        cube.record_norms(state, stats)
                    if state["updates"] % geo.VALID_EVERY == 0:
                        evaluate(n, lane.model, state)
                    save(n, lane.model, lane.opt, state)
                scoreboard()
            for lane in lanes:
                lane.close()
            del lanes, entries, lane, m, opt
            gc.collect()
            torch.cuda.empty_cache()
            scoreboard()


if __name__ == "__main__":
    with worker_lock(DEST / "worker.lock"):
        train()
