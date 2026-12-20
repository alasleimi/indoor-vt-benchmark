"""Overnight radial architectures and their original one-step pretraining."""

from dataclasses import replace

import torch

import run_geometry_ablations as original
from archive_worker_lock import worker_lock

DEST = original.OUT / "overnight-architecture-search"
REPEATS = {
    "lr-1e-3": 19,
    "width48": 3,
    "width64": 4,
    "width96": 5,
    "weighted-radial": 6,
    "null-only": 11,
    "angular": 13,
    "depth2": 14,
    "depth3": 15,
    "ten-steps": 16,
}
BASE = original.ARMS["control"]
EXTRA = {
    "w64-depth2": replace(BASE, width=64, depth=2),
    "w64-null": replace(BASE, width=64, null=True),
    "w64-depth2-null": replace(BASE, width=64, depth=2, null=True),
    "w64-depth3": replace(BASE, width=64, depth=3),
}
CONFIGS = {
    name: replace(config, lr=0.001, warmup=0)
    for name, config in {**{n: original.ARMS[n] for n in REPEATS}, **EXTRA}.items()
}
original.ARMS.update({name: CONFIGS[name] for name in EXTRA})


def pretrain():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with worker_lock(DEST / "pretraining.lock"):
        data = original.Episodes()
        val, _ = original.val_panel(data, "cuda")
        for chunk in range(45):
            pending = [
                name
                for name in EXTRA
                if not (original.pretrain_home(name) / "complete.json").exists()
            ]
            if not pending or (DEST / "STOP").exists():
                break
            original.prepare_weights(data, val, "cuda", names=pending, chunks=[chunk])
        finished = [n for n in EXTRA if (original.pretrain_home(n) / "complete.json").exists()]
        if len(finished) == len(EXTRA):
            original.writejson(
                DEST / "pretraining-complete.json", dict(architectures=finished, updates=3200)
            )
        print("One-step pretraining available:", finished, flush=True)


if __name__ == "__main__":
    pretrain()
