"""Follow-up architectures sharing the archive-only overnight training protocol."""

import hashlib
from dataclasses import replace

import torch

from archive_worker_lock import worker_lock
from overnight_architectures import BASE, DEST, original as geo

ADDED = {
    "w48-depth3": replace(BASE, width=48, depth=3, lr=0.001),
    "depth3-gn-uniform": replace(BASE, depth=3, solver="gn-uniform", lr=0.001),
    "depth3-transfer-weighted": replace(BASE, depth=3, solver="transfer-weighted-radial", lr=0.001),
    "depth3-transfer-sparse": replace(BASE, depth=3, solver="transfer-sparse-radial", lr=0.001),
    "depth3-transfer-entmax15": replace(BASE, depth=3, solver="transfer-entmax15-radial", lr=0.001),
    "depth4": replace(BASE, depth=4, lr=0.001),
}
geo.ARMS.update(ADDED)
TRANSFER = {"depth3-transfer-weighted", "depth3-transfer-sparse", "depth3-transfer-entmax15"}
FRESH = [n for n in ADDED if n not in TRANSFER]
PARENT = DEST / "initializations" / "depth3-validation-best-215424.pt"
PARENT_SHA = "327b0719790c44fd27d67a41728528851026ce0e0be267f94d2aaefc331c7e4d"
PARENT_UPDATE = 215424
PRETRAIN_DONE = "extended-pretraining-complete.json"


def initialize_transfer(model, optimizer, state):
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest() == PARENT_SHA
    parent = torch.load(PARENT, map_location="cpu", weights_only=False)
    assert parent["state"]["updates"] == PARENT_UPDATE
    assert parent["state"]["best"] == parent["state"]["history"][-1]["five_m"]
    assert (
        parent["config"]["solver"] == "radial"
        and parent["config"]["depth"] == 3
        and parent["config"]["width"] == 24
    )
    missing, unexpected = model.load_state_dict(parent["model"], strict=False)
    assert set(missing) == {"confidence.weight", "confidence.bias"} and not unexpected
    assert not any(torch.count_nonzero(p).item() for p in model.confidence.parameters())
    # Restore the original moments and step counter by parameter name. AdamW
    # creates fresh state for the two new confidence parameters on their first update.
    parent_model = geo.Updater(geo.Config(**parent["config"]))
    src = parent["optimizer"]
    dst = optimizer.state_dict()
    assert len(src["param_groups"]) == len(dst["param_groups"]) == 1
    old_ids = src["param_groups"][0]["params"]
    new_ids = dst["param_groups"][0]["params"]
    by_name = dict(zip((n for n, _ in model.named_parameters()), new_ids, strict=True))
    for (name, _), i in zip(parent_model.named_parameters(), old_ids, strict=True):
        dst["state"][by_name[name]] = src["state"][i]
    assert all(int(s["step"]) == PARENT_UPDATE for s in dst["state"].values())
    optimizer.load_state_dict(dst)
    state.update(
        updates=PARENT_UPDATE,
        fork_update=PARENT_UPDATE,
        source="W24 three-block archive-validation best; uniform confidence initialization",
        parent_sha256=PARENT_SHA,
    )


def pretrain():
    # Keep concurrent pretraining off the GPU used by the recurrent scheduler.
    torch.set_num_threads(2)
    with worker_lock(DEST / "extended-pretraining.lock"):
        if (DEST / PRETRAIN_DONE).exists():
            return
        data = geo.Episodes()
        validation, _ = geo.val_panel(data, "cpu")
        for chunk in range(45):
            pending = [n for n in FRESH if not (geo.pretrain_home(n) / "complete.json").exists()]
            if not pending or (DEST / "STOP").exists():
                break
            geo.prepare_weights(data, validation, "cpu", names=pending, chunks=[chunk])
        if all((geo.pretrain_home(n) / "complete.json").exists() for n in FRESH):
            geo.writejson(
                DEST / PRETRAIN_DONE, dict(architectures=FRESH, updates=3200, device="cpu")
            )


if __name__ == "__main__":
    pretrain()
