"""Run one stage on CUDA with the original model, batches, augmentation and loss."""

import argparse
from itertools import islice
from pathlib import Path

import torch
from localization_bundle import ARMS, CACHE, load, prepare

STAGES = ("uniform", "sparse", "random", "direct", "joint", "frozen", *ARMS)
XYZ = {"direct", "joint", "frozen"}


def initialise(name):
    """Start at the exact parent for this stage. Only a transfer inherits Adam moments."""
    import cube_start_arm as cube
    import extended_overnight_arms as extended
    import train_archive_xyz as direct
    import train_joint_xyz_sparse as joint
    from overnight_architectures import CONFIGS
    from recurrent_geometry_models import Updater
    from train_frozen_sparse_xyz import Frozen

    u = 0
    torch.manual_seed(direct.SEED)
    if name == "direct":
        net = direct.DirectXYZ(**direct.CFG).cuda()
        return net, direct.optimizer(net), 0
    if name == "joint":
        net, _ = joint.from_parents()
        return net, joint.new_opt(net), 0
    if name == "frozen":
        net = Frozen(load("joint"), load("sparse"), freeze_xyz=True).cuda()
        return (
            net,
            torch.optim.AdamW(
                net.trainable.parameters(), lr=joint.LR, weight_decay=0.0001, fused=True
            ),
            0,
        )

    cfg = (
        CONFIGS["depth3"]
        if name in ("uniform", "random")
        else extended.ADDED["depth3-transfer-sparse"]
    )
    net = Updater(cfg).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=0.0001)
    if name == "uniform":
        net.load_state_dict(load("pretrain")["model"])
    elif name == "sparse":
        state = {}
        extended.initialize_transfer(net, opt, state)
        u = state["updates"]
    else:
        ck = cube.initialize({}) if name == "random" else load("sparse")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        u = ck["state"]["updates"]
    return net, opt, u


def xyz_batches(name, u):
    from archive_xyz_data import PASS, Data
    from joint_survey_maps import SurveyData
    from train_frozen_sparse_xyz import FORK
    from train_joint_xyz_sparse import TRANSLATION_M

    data = Data() if name == "direct" else SurveyData()
    if name != "direct":
        data.extent = TRANSLATION_M
    if name == "frozen":
        u += FORK
    while True:
        off = u % PASS
        if name != "direct":
            data.choose(u - off)
        for batch in islice(data.batches(u - off), off, None):
            yield tuple(torch.as_tensor(t, device="cuda") for t in batch), None
            u += 1


def radial_batches(name, u):
    import cube_start_arm as cube
    from overnight_gpu_steps import order_and_rotations, pad_batches
    from recurrent_archive_data import LEVELS, Measurements, draw_block
    from sparse_start_inputs import FORK, FRESH, PASS, Draws, choices
    from sparse_start_study import item, make_panel
    from train_recurrent_archive import Episodes

    episodes = Episodes()
    bank = Draws() if name in ARMS else None
    multi = bank if name == "E" else None
    if bank:
        width = bank.m.cases.data["ranges"].shape[1]
        max_vts = max(
            len(points)
            for r in range(3)
            for s in LEVELS
            for split in (False, True)
            for pair in episodes.maps(r, s, split)
            for points in pair
        )
        max_vts = max(max_vts, max(len(p) for pair in bank.maps.values() for p in pair))
    sampler = Measurements() if name not in ("random", "E") else None
    old = None
    while True:
        block, offset = divmod(u, FRESH)
        phase, skip = divmod(offset, PASS)
        if name == "random":
            _, raw = cube.raw_block(block, phase, "cpu")
        else:
            if old != block:
                if multi is not None:
                    rows, xs = multi.read(block)
                elif bank is not None and block == FORK // FRESH:
                    rows, _ = bank.read(block)
                elif block == 0:
                    rows = episodes.store.batches("training-000000")
                else:
                    rows = draw_block(sampler, block)
                original = [episodes.pack(r, "cpu") for r in rows]
                old = block
            raw = original
            if multi is not None:
                selected = choices(block, phase)
                raw = []
                for i, (r, batch) in enumerate(zip(rows, original, strict=True)):
                    room = int(r["room"])
                    level = LEVELS.index(float(r["sigma"]))
                    draw = selected.get((room, level), 0)
                    if draw:
                        q, mask, v, vm, x, y = batch
                        pts = multi.maps[room, level, draw]
                        size = max(v.shape[-2], *map(len, pts))
                        new = torch.zeros(2, 2, size, 3)
                        valid = torch.zeros(2, 2, size, dtype=torch.bool)
                        new[0, :, : v.shape[-2]] = v[0]
                        valid[0, :, : v.shape[-2]] = vm[0]
                        for ap, p in enumerate(pts):
                            new[1, ap, : len(p)] = torch.from_numpy(p)
                            valid[1, ap, : len(p)] = True
                        batch = q, mask, new, valid, torch.from_numpy(xs[draw, i]), y
                    raw.append(batch)
        if name in ARMS:
            # All loss arms used identical static shapes, including the four-draw arm.
            panel = make_panel(raw, width, max_vts)
            batches = [item(panel, i) for i in range(PASS)]
        else:
            batches = pad_batches(raw)
        order, rotations = order_and_rotations(block, phase, PASS)
        for j in range(skip, PASS):
            yield tuple(t.cuda() for t in batches[order[j]]), rotations[j]
            u += 1


def objective(name, net, batch, rotation):
    if name == "direct":
        return (net(*batch[:-1]) - batch[-1]).norm(dim=-1).mean()
    if name == "joint":
        return net(*batch)[0]
    if name == "frozen":
        return net(*batch)[-1].mean()
    e, loss, _ = net.trace(batch, rotation=rotation)
    if name in ARMS:
        from sparse_start_study import coeffs, weighted

        return weighted(e, coeffs(ARMS[name]))
    return loss.mean()


def stage(name, steps, path, resume=False):
    from rank_training import writept
    from run_overnight_architectures import rate_for_update
    from sparse_start_study import check_steps
    from train_archive_xyz import rate_config

    net, opt, u = initialise(name)
    if resume:
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if ck["stage"] != name:
            raise ValueError("Wrong saved training stage")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        u = ck["updates"]
    elif path.exists():
        raise FileExistsError(f"Use --resume or choose a different --output directory: {path}")
    if name in ARMS:
        check_steps(net, opt, u)
    batches = (xyz_batches if name in XYZ else radial_batches)(name, u)
    print(name, "starting at", u, flush=True)
    for i in range(steps):
        if name == "sparse":
            opt.param_groups[0]["lr"] = rate_for_update("depth3-transfer-sparse", u + 1)
        elif name == "direct":
            opt.param_groups[0]["lr"] = rate_config(u + 1)["lr"]
        batch, rotation = next(batches)
        opt.zero_grad(set_to_none=True)
        loss = objective(name, net, batch, rotation)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        if name == "frozen" and any(p.grad is not None for p in net.fixed.parameters()):
            raise RuntimeError("Unexpected gradient on DirectXYZ")
        opt.step()
        u += 1
        if u % 72 == 0 or i + 1 == steps:
            if name in ARMS:
                check_steps(net, opt, u)
            print(
                name, u, "loss (m)", float(loss.detach()), "gradient norm", float(norm), flush=True
            )
            writept(
                path,
                dict(stage=name, updates=u, model=net.state_dict(), optimizer=opt.state_dict()),
            )


def pretrain():
    from run_geometry_ablations import Episodes, Writer, prepare_weights, val_panel

    data = Episodes()
    panel, _ = val_panel(data, "cuda")
    writer = Writer()
    for chunk in range(45):
        writer.make(32 + chunk)
        prepare_weights(data, panel, "cuda", names=["depth3"], chunks=[chunk])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "pretrain", "smoke"))
    parser.add_argument("--steps", type=int, help="Number of additional optimizer updates")
    parser.add_argument("--output", type=Path, default=CACHE / "training")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA-enabled PyTorch installation.")
    if args.stage in STAGES and (not args.steps or args.steps < 1):
        parser.error("Choose a positive --steps count")
    if args.stage not in STAGES and (args.resume or args.steps):
        parser.error("Pretraining uses its original schedule. Smoke runs one update per stage.")
    torch.set_num_threads(1)
    prepare()
    if args.stage == "pretrain":
        return pretrain()
    if args.stage == "smoke":
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp:
            for name in STAGES:
                stage(name, 1, Path(temp) / (name + ".pt"))
                torch.cuda.empty_cache()
        return
    args.output.mkdir(exist_ok=True, parents=True)
    stage(args.stage, args.steps, args.output / (args.stage + ".pt"), args.resume)


if __name__ == "__main__":
    main()
