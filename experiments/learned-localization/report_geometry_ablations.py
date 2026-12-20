"""Rebuild condition tables and plots from saved, paired archived trajectories."""

import csv
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


GROUPS = {
    "Width and heads": ["control", "two-heads", "width48", "width64", "width96"],
    "Position update": ["control", "weighted-radial", "gauss-newton", "prior-control", "prior-gn"],
    "Peak and VT attention": ["control", "signed-only", "null-only", "signed-null", "angular"],
    "Depth and recurrence": ["control", "ten-steps", "depth2", "depth3", "depth2-three-steps"],
    "Initial learning rate": ["control", "lr-3e-4", "lr-1e-3", "lr-1e-3-warmup"],
}
ORACLE_LABEL = {
    "radial": "Radial, unit gain",
    "calibrated_radial": "Radial, conservative gain",
    "GN": "GN, conservative damping",
    "radial_position": "Radial, ordinary-start gain",
    "matched_position": "Radial, gain over matched VTs",
    "GN_position": "GN, ordinary-start damping",
    "GN_undamped": "Undamped GN",
}
CONTRASTS = [
    ("two-heads", "control"),
    ("width48", "control"),
    ("width64", "control"),
    ("width96", "control"),
    ("weighted-radial", "control"),
    ("gauss-newton", "weighted-radial"),
    ("gauss-newton", "control"),
    ("prior-gn", "prior-control"),
    ("signed-only", "control"),
    ("null-only", "control"),
    ("signed-null", "control"),
    ("angular", "control"),
    ("depth2", "control"),
    ("depth3", "control"),
    ("ten-steps", "control"),
    ("depth2-three-steps", "depth2"),
    ("lr-3e-4", "control"),
    ("lr-1e-3", "control"),
    ("lr-1e-3-warmup", "lr-1e-3"),
]


def save_csv(path, data):
    if not data:
        return
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
    temp.replace(path)


def save_plot(fig, path):
    fig.tight_layout()
    temp = path.with_suffix(".tmp.png")
    fig.savefig(temp, dpi=135, bbox_inches="tight")
    plt.close(fig)
    temp.replace(path)


def oracle_plots(root):
    with (root / "oracle-summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    methods = [
        "radial",
        "calibrated_radial",
        "GN",
        "radial_position",
        "matched_position",
        "GN_position",
        "GN_undamped",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for i, mp in enumerate(("true", "reconstructed")):
        for j, start in enumerate(("MPUrge-MAP", "exact")):
            ax = axes[i, j]
            for m in methods:
                r = next(
                    r
                    for r in rows
                    if (r["method"], r["map"], r["start"], r["stratum"]) == (m, mp, start, "all")
                )
                ax.plot(
                    range(11),
                    [float(r[f"step{k}_cm"]) for k in range(11)],
                    marker=".",
                    label=ORACLE_LABEL[m],
                )
            ax.set(
                title=f"{mp.capitalize()} map Â· {start} start",
                xlabel="Iteration",
                ylabel="Mean position error (cm)",
            )
            ax.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8)
    save_plot(fig, root / "oracle-iterations.png")
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    fig.suptitle("Position error after five updates with oracle peak assignments", fontsize=15)
    thresholds = json.loads((root / "oracle-protocol.json").read_text())["tertiles"]

    def count_labels(key):
        a, b = map(int, thresholds[key])
        return [f"â‰¤{a}", str(b) if b == a + 1 else f"{a + 1}â€“{b}", f"â‰¥{b + 1}"]

    lo, hi = thresholds["conditioning"]
    labels = {
        "initial_bin": ["â‰¤0.1", "0.1â€“0.3", "0.3â€“0.5", ">0.5"],
        "matched_bin": count_labels("matched"),
        "supplied_bin": count_labels("supplied"),
        "condition_bin": [f"â‰¤{lo:.3f}", f"{lo:.3f}â€“{hi:.3f}", f">{hi:.3f}"],
    }
    for i, mp in enumerate(("true", "reconstructed")):
        for j, (group, order) in enumerate(
            (
                ("initial_bin", ["<=0.1", "0.1-0.3", "0.3-0.5", ">0.5"]),
                ("matched_bin", ["low", "middle", "high"]),
                ("supplied_bin", ["low", "middle", "high"]),
                ("condition_bin", ["low", "middle", "high"]),
            )
        ):
            ax = axes[i, j]
            xx = np.arange(len(order))
            for m, marker in zip(
                ("radial", "radial_position", "matched_position", "GN_position"),
                ("o", "s", "^", "D"),
            ):
                lookup = {
                    r["bin"]: r
                    for r in rows
                    if (r["map"], r["start"], r["method"], r["stratum"])
                    == (mp, "MPUrge-MAP", m, group)
                }
                ax.plot(
                    xx,
                    [float(lookup[k]["step5_cm"]) if k in lookup else np.nan for k in order],
                    marker=marker,
                    label=ORACLE_LABEL[m],
                )
            counts = [int(lookup[k]["n"]) if k in lookup else 0 for k in order]
            assert sum(counts) == 576
            ax.set_xticks(xx, [f"{lab}\nn={n}" for lab, n in zip(labels[group], counts)])
            ax.set_title(
                f"{mp} Â· "
                + {
                    "initial_bin": "initial error (m)",
                    "matched_bin": "matched VTs",
                    "supplied_bin": "supplied VTs",
                    "condition_bin": "geometry ratio",
                }[group]
            )
            ax.set_ylabel("Step 5 mean error (cm)")
            ax.grid(alpha=0.22)
            ax.tick_params(axis="x", labelsize=8)
    axes[0, 0].legend(fontsize=7)
    save_plot(fig, root / "oracle-strata.png")


def render(root):
    folders = list(sorted((root / "arms").glob("*"))) if (root / "arms").exists() else []
    folders += [root / "historical", root / "no-motion"]
    metrics = []
    conditions = []
    by_arm = {}
    histories = {}
    trajectories = {}
    loss_parts = []
    for folder in folders:
        name = folder.name
        hist_path = folder / "history.json"
        hist = json.loads(hist_path.read_text()) if hist_path.is_file() else []
        if hist:
            histories[name] = hist
        path = (root / "historical" if name == "no-motion" else folder) / "best-validation.npz"
        if not path.exists():
            continue
        if name not in ("historical", "no-motion") and (
            not hist or not (folder / "status.json").exists()
        ):
            continue
        with np.load(path) as a:
            e = a["errors"]
            rev = a["reversed"]
            sig = a["sigma"]
            obs = a["obstacles"]
            loss_value = a["loss"]
            if name == "no-motion":
                e = np.repeat(e[:, :1], e.shape[1], axis=1)
                loss_value = e[:, 1:].mean(axis=(2, 3, 4))
                rev = np.zeros_like(rev)
            trajectories[name] = (e, a["room"], a["ids"], sig, obs)
        by_arm[name] = e.mean(axis=(0, 4))
        if hist:
            status = json.loads((folder / "status.json").read_text())
            n = status["best_updates"]
            item = next(r for r in hist if r["updates"] == n)
            own = item["validation_loss_m"]
            params = item["parameters"]
            current = status["updates"]
            done = status["complete"]
        elif name == "no-motion":
            n = current = params = 0
            own = float(loss_value[:, :5].mean())
            done = True
        else:
            item = json.loads((folder / "summary.json").read_text())
            n = current = item["updates"]
            own = item["loss_m"]
            params = item["params"]
            done = True
        err = e[:, :6].astype(np.float64) * 100
        worsening = np.maximum(np.diff(err, axis=1), 0)
        ordinary_gain = (err[:, :1, :, 0] - err[:, 1:, :, 0]).mean()
        exact_drift = err[:, 1:, :, 1].mean()
        ordinary_penalty = worsening[:, :, :, 0].mean()
        exact_penalty = worsening[:, :, :, 1].mean()
        net_gain = (ordinary_gain - exact_drift - ordinary_penalty - exact_penalty) / 2
        direct_gain = err[:, 0].mean() - 100 * float(loss_value[:, :5].mean())
        np.testing.assert_allclose(net_gain, direct_gain, atol=2e-5)
        loss_parts.append(
            dict(
                arm=name,
                selected_update=n,
                ordinary_error_reduction_cm=ordinary_gain,
                exact_start_drift_cm=exact_drift,
                ordinary_worsening_penalty_cm=ordinary_penalty,
                exact_worsening_penalty_cm=exact_penalty,
                net_improvement_over_stay_still_cm=net_gain,
            )
        )
        for mp, label in enumerate(("true", "reconstructed")):
            for s, start in enumerate(("MPUrge-MAP", "exact")):
                v = e[:, :, mp, s, :]
                for t in range(11):
                    err = v[:, t]
                    metrics.append(
                        dict(
                            arm=name,
                            complete=done,
                            updates=current,
                            best_updates=n,
                            params=params,
                            own_horizon_loss_cm=100 * own,
                            common_5_loss_cm=100 * float(loss_value[:, :5].mean()),
                            map=label,
                            start=start,
                            iteration=t,
                            mean_cm=100 * float(err.mean()),
                            median_cm=100 * float(np.median(err)),
                            p90_cm=100 * float(np.quantile(err, 0.9)),
                            worse_than_start_pct=100 * float((err > v[:, 0] + 1e-6).mean()),
                            last_step_worsened_pct=100 * float((err > v[:, t - 1] + 1e-6).mean())
                            if t
                            else 0,
                            reversed_last_step_pct=100 * float(rev[:, t - 2, mp, s].mean())
                            if t >= 2
                            else "",
                        )
                    )
                for sigma in np.unique(sig):
                    for o in np.unique(obs):
                        select = (sig == sigma) & (obs == o)
                        conditions.append(
                            dict(
                                arm=name,
                                map=label,
                                start=start,
                                sigma=sigma,
                                obstacles=o,
                                n=int(select.sum() * v.shape[-1]),
                                **{
                                    f"step{t}_cm": 100 * float(v[select, t].mean())
                                    for t in range(11)
                                },
                            )
                        )
    save_csv(root / "learned-iterations.csv", metrics)
    save_csv(root / "learned-conditions.csv", conditions)
    paired = []
    for arm, comparison in CONTRASTS:
        if arm not in trajectories or comparison not in trajectories:
            continue
        x, room, *keys = trajectories[arm]
        y, room0, *keys0 = trajectories[comparison]
        for key, key0 in zip([room, *keys], [room0, *keys0]):
            np.testing.assert_array_equal(key, key0)
        delta = 100 * (x - y)
        for m, map_type in enumerate(("true", "reconstructed")):
            for s, start_type in enumerate(("MPUrge-MAP", "exact")):
                for t in (1, 3, 5, 10):
                    d = delta[:, t, m, s]
                    rooms = [float(d[room == i].mean()) for i in range(3)]
                    paired.append(
                        dict(
                            arm=arm,
                            control=comparison,
                            map=map_type,
                            start=start_type,
                            iteration=t,
                            mean_paired_delta_cm=float(d.mean()),
                            median_paired_delta_cm=float(np.median(d)),
                            queries_improved_pct=100 * float((d < -1e-4).mean()),
                            rooms_improved=sum(v < 0 for v in rooms),
                            rectangle00_delta_cm=rooms[0],
                            rectangle01_delta_cm=rooms[1],
                            L_delta_cm=rooms[2],
                        )
                    )
    save_csv(root / "paired-contrasts.csv", paired)
    if not by_arm:
        return
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True)
    for i in range(2):
        for j in range(2):
            ax = axes[i, j]
            ax.set(
                title=("True" if i == 0 else "Reconstructed")
                + " map Â· "
                + ("MPUrge-MAP" if j == 0 else "exact")
                + " start",
                xlabel="Iteration",
                ylabel="Mean error (cm)",
            )
            for a in ("no-motion", "historical", "control", "gauss-newton", "width48", "width64"):
                if a in by_arm:
                    ax.plot(
                        range(11),
                        100 * by_arm[a][:, i, j],
                        marker=".",
                        linestyle="--" if a == "no-motion" else "-",
                        label=a,
                    )
            ax.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8)
    save_plot(fig, root / "localization-per-iteration.png")
    save_csv(root / "five-step-loss-decomposition.csv", loss_parts)
    summarize(root, metrics, histories)
    if not histories:
        return
    depth_arms = GROUPS["Depth and recurrence"]
    config = json.loads((root / "protocol.json").read_text())["arms"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    zoom = axes[0, 0].inset_axes([0.32, 0.19, 0.63, 0.33])
    for arm in depth_arms:
        if arm not in histories:
            continue
        h = histories[arm]
        steps = config[arm]["steps"]
        depth = config[arm]["depth"]
        label = f"{depth} block{'s' if depth != 1 else ''}, {steps} steps"
        line = axes[0, 0].plot(
            [r["updates"] for r in h], [100 * r["common_five_loss_m"] for r in h], label=label
        )
        color = line[0].get_color()
        recent = [r for r in h if r["updates"] > 0][-6:]
        zoom.plot(
            [r["updates"] for r in recent],
            [100 * r["common_five_loss_m"] for r in recent],
            color=color,
        )
        train = [r for r in h if "train_loss_m" in r]
        axes[0, 1].plot(
            [r["updates"] for r in train], [100 * r["train_loss_m"] for r in train], color=color
        )
        for s in (0, 1):
            curve = 100 * by_arm[arm][:, 1, s]
            axes[1, s].plot(range(11), curve, color=color, marker=".")
            axes[1, s].scatter(
                [steps], [curve[steps]], s=45, facecolors="white", edgecolors=color, zorder=3
            )
    axes[0, 0].set(
        title="Validation loss over the same five iterations",
        xlabel="Optimizer updates",
        ylabel="Conservative loss (cm)",
    )
    axes[0, 1].set(
        title="Training loss over each model's training horizon",
        xlabel="Optimizer updates",
        ylabel="Conservative loss (cm)",
    )
    baseline = next((r["common_5_loss_cm"] for r in metrics if r["arm"] == "no-motion"), None)
    if baseline is not None:
        zoom.axhline(baseline, linestyle="--", color="0.35", linewidth=0.9)
    zoom.set_title("Last six checks Â· dashed = stay still", fontsize=8)
    zoom.tick_params(labelsize=7)
    zoom.grid(alpha=0.18)
    for s in (0, 1):
        axes[1, s].set(
            title="Reconstructed map Â· " + ("MPUrge-MAP" if s == 0 else "exact") + " start",
            xlabel="Iteration (open marker = training horizon)",
            ylabel="Mean position error (cm)",
        )
    if axes[0, 0].lines:
        axes[0, 0].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.22)
    save_plot(fig, root / "depth-and-recurrence-common-horizon.png")
    for g, arms in GROUPS.items():
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
        for name in arms:
            if name not in histories:
                continue
            hist = histories[name]
            lines = axes[0].plot(
                [r["updates"] for r in hist],
                [100 * r["validation_loss_m"] for r in hist],
                label=name,
            )
            training = [r for r in hist if "train_loss_m" in r]
            axes[0].plot(
                [r["updates"] for r in training],
                [100 * r["train_loss_m"] for r in training],
                linestyle=":",
                color=lines[0].get_color(),
                alpha=0.7,
            )
            for s in (0, 1):
                axes[s + 1].plot(range(11), 100 * by_arm[name][:, 1, s], marker=".", label=name)
        axes[0].set(
            title="Validation (solid) and train (dotted)",
            xlabel="Optimizer updates",
            ylabel="Conservative loss (cm)",
        )
        for j in range(2):
            axes[j + 1].set(
                title="Reconstructed map Â· " + ("MPUrge-MAP" if j == 0 else "exact") + " start",
                xlabel="Iteration",
                ylabel="Mean position error (cm)",
            )
        for ax in axes:
            ax.grid(alpha=0.22)
        if axes[0].lines:
            axes[0].legend(fontsize=7)
        save_plot(fig, root / (g.lower().replace(" ", "-") + ".png"))


def summarize(root, metrics, histories):
    prior = json.loads((root.parent / "lea-recurrent-rotated" / "history.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    for lr in sorted({r["lr"] for r in prior}, reverse=True):
        part = [r for r in prior if r["lr"] == lr]
        line = axes[0].plot(
            [r["updates"] for r in part],
            [100 * r["validation"]["loss_m"] for r in part],
            label=f"LR {lr:g}",
        )
        trained = [r for r in part if "train_loss_m" in r]
        axes[0].plot(
            [r["updates"] for r in trained],
            [100 * r["train_loss_m"] for r in trained],
            linestyle=":",
            color=line[0].get_color(),
        )
    axes[0].set(
        title="Original run Â· validation (solid), train (dotted)",
        xlabel="Optimizer updates",
        ylabel="Conservative loss (cm)",
    )
    for width in (24, 48, 64, 96):
        hist = (
            root
            / "archive-pretraining"
            / f"w{width}-h4-d1-radial-signed0-null0-angle0"
            / "history.json"
        )
        if hist.exists():
            rows = json.loads(hist.read_text())
            axes[1].plot(
                [r["updates"] for r in rows],
                [100 * r["validation_m"] for r in rows],
                label=f"Width {width}",
                marker=".",
            )
    axes[1].set(
        title="One-step pretraining Â· ordinary starts",
        xlabel="Optimizer updates",
        ylabel="Validation position error (cm)",
    )
    for ax in axes:
        ax.grid(alpha=0.22)
        if ax.lines:
            ax.legend(fontsize=8)
    save_plot(fig, root / "archive-training-curves.png")
    lookup = {(r["arm"], r["map"], r["start"]): r for r in metrics if r["iteration"] == 5}
    hist = "historical"
    arms = sorted({k[0] for k in lookup}, key=lambda name: (name not in ("no-motion", hist), name))
    status = (
        "Completed"
        if sum(
            lookup[(a, "true", "exact")]["complete"] for a in arms if a not in ("no-motion", hist)
        )
        == 20
        else "In progress"
    )
    text = [
        "# Recurrent localization on the three archived rooms",
        "",
        f"**{status}.** The validation comparisons use the same 576 archived query draws. Each recurrent comparison uses both supplied maps and both receiver starts. These queries also determine checkpoint selection. Transfer to the benchmark rectangle would require a separate evaluation.",
        "",
        "## True-assignment control",
        "",
        "Mean error after five updates from MPUrge-MAP starts, in cm. A single scalar gain and a single dimensionless Gaussâ€“Newton damping were selected on a separate archived training block. The ordinary-start objective minimizes position error after five steps. Conservative calibration also penalizes moving away from an exact start.",
        "",
        "| True-assignment update | True VT map | Reconstructed map |",
        "|---|---:|---:|",
    ]
    with (root / "oracle-summary.csv").open() as f:
        oracle = {
            (r["method"], r["map"]): float(r["step5_cm"])
            for r in csv.DictReader(f)
            if r["stratum"] == "all" and r["start"] == "MPUrge-MAP"
        }
    for name, label in (
        ("radial", "Radial, unit gain, divided by supplied count"),
        ("radial_position", "Radial, ordinary-start gain, divided by supplied count"),
        ("matched_position", "Radial, ordinary-start gain, divided by matched count"),
        ("GN_position", "Gaussâ€“Newton, ordinary-start damping, divided by matched count"),
        ("calibrated_radial", "Radial, conservative gain, divided by supplied count"),
        ("matched_gain", "Radial, conservative gain, divided by matched count"),
        ("GN", "Gaussâ€“Newton, conservative damping"),
        ("GN_undamped", "Gaussâ€“Newton, undamped"),
    ):
        text.append(
            f"| {label} | {oracle[name, 'true']:.2f} | {oracle[name, 'reconstructed']:.2f} |"
        )
    text.extend(
        [
            "",
            "Ordinary-start calibration selected gain 3.0 when dividing by all supplied VTs, gain 1.5 when dividing by matched VTs, and normalized damping 0.3. Conservative calibration selected 1.5, 1.0 and 1.0, respectively. All settings are fixed across noise, rooms and obstacle counts.",
            "",
            "The simulator gives the emitting source for each measured peak. For the reconstructed map, an estimate is associated to at most one true source within 0.5 m, separately within each AP. Unidentified estimates supply no oracle residual. The [stratified results](oracle-summary.csv), [stratified plot](oracle-strata.png) and [iteration plot](oracle-iterations.png) cover initial error, supplied VT count, identifiable VT count and geometric conditioning. Conditioning is the smallest eigenvalue of the mean matched direction outer product divided by its largest eigenvalue.",
            "",
            "The reconstructed maps with 51 supplied VTs account for 32 queries. Every one comes from the L-shaped room at 0.5 m noise. This group's high error combines the effects of room, noise and map quality.",
            "",
            "## Learned updates",
            "",
            "Columns give mean position error in cm after exactly five applications of the selected checkpoint, including for networks trained to three or ten steps. The conservative loss is averaged over steps one to five. Exact starts measure drift. Rows marked training can change.",
            "",
            "| Model | Status | Updates run | Selected update | 5-step loss | True, MAP start | True, exact start | Reconstructed, MAP start | Reconstructed, exact start |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in arms:
        row = lookup[name, "true", "exact"]
        status_text = {"historical": "previous run", "no-motion": "fixed reference"}.get(
            name, "finished" if row["complete"] else "training"
        )
        errors = [
            lookup[name, m, s]["mean_cm"]
            for m in ("true", "reconstructed")
            for s in ("MPUrge-MAP", "exact")
        ]
        text.append(
            f"| {name} | {status_text} | {row['updates']:,} | {row['best_updates']:,} | {row['common_5_loss_cm']:.2f} | "
            + " | ".join(f"{e:.2f}" for e in errors)
            + " |"
        )
    text.extend(
        [
            "",
            "The 20 new configurations use identical archived data, sampling order and rotation draws. Fresh architectures receive 3,200 ordinary-start pretraining updates, then conservative recurrent training. The two transferred models start from the original 21,312-update archived checkpoint. Each conservative update uses eight distinct queries across 32 paired map/start cases. One validation check follows every 288 updates. Each configuration runs to its validation plateau.",
            "",
            "The historical and fresh controls have different initialization histories. Compare fresh variants to the fresh control, and transferred Gaussâ€“Newton to the transferred radial control. Identical noise levels across the three rooms and equal obstacle-count weighting define the archive averages. The fixed three-room panel measures performance on held-out positions within those rooms.",
            "",
            "[Historical learning and new pretraining curves](archive-training-curves.png) Â· [Per-step localization](localization-per-iteration.png) Â· [Per-noise and obstacle results](learned-conditions.csv) Â· [Per-step means, tails and reversals](learned-iterations.csv)",
        ]
    )
    if (root / "paired-contrasts.csv").exists():
        text.extend(
            [
                "",
                "[Paired comparisons](paired-contrasts.csv) use the identical query positions for each model and its designated control. A negative difference in cm favors the first model. Each row gives the overall, median and room-specific differences. The three rooms are fixed, so these results describe those rooms.",
            ]
        )
        text.extend(
            [
                "",
                "### Isolated effects after five iterations",
                "",
                "Differences compare the selected checkpoint of each model to its named control. The first column averages conservative loss over both maps and both starts. The last three columns use reconstructed VT maps. During training the selected checkpoints can have different update counts.",
                "",
                "| Model vs control | Change in conservative loss (cm) | Change from MAP start (cm) | Change in exact-start drift (cm) | Rooms improved from MAP start |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        with (root / "paired-contrasts.csv").open() as f:
            contrasts = {
                (r["arm"], r["control"], r["start"]): r
                for r in csv.DictReader(f)
                if r["iteration"] == "5" and r["map"] == "reconstructed"
            }
        for arm, base in CONTRASTS:
            ordinary = contrasts.get((arm, base, "MPUrge-MAP"))
            if not ordinary:
                continue
            exact = contrasts[arm, base, "exact"]
            gain = (
                lookup[arm, "true", "exact"]["common_5_loss_cm"]
                - lookup[base, "true", "exact"]["common_5_loss_cm"]
            )
            text.append(
                f"| {arm} vs {base} | {gain:+.2f} | {float(ordinary['mean_paired_delta_cm']):+.2f} | {float(exact['mean_paired_delta_cm']):+.2f} | {ordinary['rooms_improved']}/3 |"
            )
    text.extend(
        [
            "",
            "## Capacity before recurrent training",
            "",
            "Each fresh model first learns a single position correction from ordinary MPUrge-MAP starts. The table gives the best one-step validation error across both map types at learning rate 0.0003. The starting error averaged 31.64 cm.",
            "",
            "| Width | Heads | Dimensions per head | Parameters | Selected update | One-step error (cm) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    tested = json.loads((root / "sanity.json").read_text())
    for arm, w, h in [
        ("control", 24, 4),
        ("two-heads", 24, 2),
        ("width48", 48, 4),
        ("width64", 64, 4),
        ("width96", 96, 4),
    ]:
        p = (
            root
            / "archive-pretraining"
            / f"w{w}-h{h}-d1-radial-signed0-null0-angle0"
            / "history.json"
        )
        if p.exists():
            rec = min(json.loads(p.read_text()), key=lambda r: r["validation_m"])
            text.append(
                f"| {w} | {h} | {w // h} | {tested[arm]['params']:,} | {rec['updates']:,} | {100 * rec['validation_m']:.2f} |"
            )
    text.extend(
        [
            "",
            "## Learning-rate history of the original model",
            "",
            "The original run trained on a fixed sequence of rates. The best observed validation loss in each phase shows how much the later phases contributed. A comparison that changes plateau patience would be required to determine whether an individual reduction came too early.",
            "",
            "| Rate | First update at this rate | Last update | Best validation loss (cm) | Best update in phase |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for lr in sorted({r["lr"] for r in prior}, reverse=True):
        segment = [r for r in prior if r["lr"] == lr]
        best = min(segment, key=lambda r: r["validation"]["loss_m"])
        text.append(
            f"| {lr:g} | {segment[0]['updates']:,} | {segment[-1]['updates']:,} | {100 * best['validation']['loss_m']:.3f} | {best['updates']:,} |"
        )
    if histories:
        text.extend(
            [
                "",
                " Â· ".join(
                    f"[{group}]({group.lower().replace(' ', '-')}.png)" for group in GROUPS
                ),
                "",
                "[Depth and recurrence at a common validation horizon](depth-and-recurrence-common-horizon.png) evaluates all five configurations through exactly five iterations. Open markers on the localization curves identify how far each model was unrolled during training.",
                "",
                "## Optimizer diagnostics",
                "",
                "Each row is the most recent validation checkpoint for a configuration. Gradient norm is measured before clipping at 2. The clipped column gives the percentage of optimizer steps in the preceding validation interval that exceeded that norm.",
                "",
                "Each of the three plateau reductions halves the current learning rate. Starting at 0.0002, 0.0003 or 0.001 therefore also changes the final rate to 0.000025, 0.0000375 or 0.000125. The three runs compare entire schedules. One of the two 0.001 runs warms up linearly over the first 288 updates. Both then follow the same plateau rule. The paired first-reduction experiment starts from identical AdamW state.",
                "",
                "| Model | Updates | Learning rate | Train loss (cm) | Validation loss (cm) | Median gradient norm | Clipped | GN damping |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, hist in sorted(histories.items()):
            if not hist or "train_loss_m" not in hist[-1]:
                continue
            row = hist[-1]
            damping = f"{row['damping']:.3f}" if "damping" in row else "â€”"
            text.append(
                f"| {name} | {row['updates']:,} | {row['lr']:g} | {100 * row['train_loss_m']:.2f} | {100 * row['validation_loss_m']:.2f} | {row['median_grad']:.2f} | {100 * row['clipped_fraction']:.1f}% | {damping} |"
            )
        text.extend(
            [
                "",
                "### Measured training cost",
                "",
                "Median elapsed time per optimizer update on the RTX 4050 laptop GPU. Timings cover forward and backward passes and the optimizer step for a batch of eight queries with both maps and starts. Validation and checkpoint writing are excluded. Each median is over 288-update intervals. Differences can reflect laptop clock speeds and concurrent workloads.",
                "",
                "| Model | Parameters | Timed intervals | Milliseconds per update |",
                "|---|---:|---:|---:|",
            ]
        )
        for name in (
            "control",
            "two-heads",
            "width48",
            "width64",
            "width96",
            "weighted-radial",
            "gauss-newton",
            "depth2",
            "depth3",
            "ten-steps",
            "depth2-three-steps",
        ):
            hist = histories.get(name, [])
            times = [
                r["train_seconds"] / (r["updates"] - last["updates"])
                for last, r in zip(hist, hist[1:])
                if "train_seconds" in r
            ]
            if times:
                text.append(
                    f"| {name} | {hist[-1]['parameters']:,} | {len(times)} | {1000 * np.median(times):.1f} |"
                )
    if (root / "head-diagnostics-early.md").exists():
        stage = "final" if (root / "head-diagnostics-final.md").exists() else "early"
        text.extend(
            [
                "",
                "## What the heads learned",
                "",
                f"[{stage.capitalize()} missing-peak diagnostic](head-diagnostics-{stage}.md) compares learned solver weights and null attention against simulator identities within each receiver query and AP. The associated CSV also measures the predicted physical range residual.",
            ]
        )
        if (root / "head-diagnostics-at-5760.md").exists():
            text.extend(
                [
                    "",
                    "[Matched checkpoint at 5,760 updates](head-diagnostics-at-5760.md) measures the same quantities for every head at ten times the 576-update inspection. All heads use the identical archived query draws.",
                ]
            )
    if (root / "fixed-loss-early.md").exists():
        stage = "final" if (root / "fixed-loss-final.md").exists() else "early"
        text.extend(
            [
                "",
                "[Fixed training and validation losses](fixed-loss-"
                + stage
                + ".md) compare the same frozen weights on a balanced panel of 1,728 training query draws and 576 validation query draws. Each loss is also compared with leaving the starting position in place on that panel.",
            ]
        )
    if (root / "reserved-queries" / "RESULTS.md").exists():
        text.extend(
            [
                "",
                "[Frozen-checkpoint comparison on 864 additional queries](reserved-queries/RESULTS.md) covers the 12 remaining positions in each archive condition with fresh query noise. All networks use the weights selected before this check.",
            ]
        )
    parts = root / "five-step-loss-decomposition.csv"
    if parts.exists():
        text.extend(
            [
                "",
                "## What drives the conservative loss?",
                "",
                "For each frozen checkpoint, average over the same first five iterations and both map types. Start with the reduction in ordinary-start position error. Subtract the exact-start drift and each start type's extra penalty for any step that increases the error. Divide by two because ordinary and exact starts have equal weight. The resulting net gain is the loss improvement over keeping the receiver stationary. All values are in cm.",
                "",
                "| Model | Ordinary error reduction | Exact-start drift | Ordinary worsening penalty | Exact worsening penalty | Net gain |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        with parts.open() as f:
            split = {r["arm"]: r for r in csv.DictReader(f)}
        for arm in ("historical", "control", "ten-steps", "depth2", "depth3", "gauss-newton"):
            if arm not in split:
                continue
            row = split[arm]
            columns = (
                "ordinary_error_reduction_cm",
                "exact_start_drift_cm",
                "ordinary_worsening_penalty_cm",
                "exact_worsening_penalty_cm",
                "net_improvement_over_stay_still_cm",
            )
            text.append(
                "| " + arm + " | " + " | ".join(f"{float(row[c]):.3f}" for c in columns) + " |"
            )
        text.extend(
            [
                "",
                "[Five-step loss decomposition for all checkpoints](five-step-loss-decomposition.csv)",
            ]
        )
    if (root / "direction-vs-length-early.md").exists():
        stage = "final" if (root / "direction-vs-length-final.md").exists() else "early"
        text.extend(
            [
                "",
                "[Direction versus step length](direction-vs-length-"
                + stage
                + ".md) holds the per-VT network fixed and compares the Gaussâ€“Newton direction to a radial update of identical length at each position.",
            ]
        )
    fork = root / "first-lr-drop" / "result.json"
    if fork.exists():
        trial = json.loads(fork.read_text())
        kept = json.loads((fork.parent / "retain.json").read_text())
        halved = json.loads((fork.parent / "reduce.json").read_text())
        x = np.array([r["updates"] for r in kept]) - trial["fork_updates"]
        np.testing.assert_array_equal(x, [r["updates"] - trial["fork_updates"] for r in halved])
        assert x[0] == 0 and x[-1] == trial["additional_updates"] and kept[0] == halved[0]
        kept_loss = np.array([r["loss_m"] for r in kept])
        halved_loss = np.array([r["loss_m"] for r in halved])
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        axes[0].plot(x, 100 * kept_loss, marker="o", label="Retain 0.0002")
        axes[0].plot(x, 100 * halved_loss, marker="s", label="Reduce to 0.0001")
        axes[0].set(title="Five-step validation loss", ylabel="Conservative loss (cm)")
        axes[0].legend(fontsize=8)
        axes[1].plot(x, 1000 * (kept_loss - halved_loss), marker="o", color="#56487b")
        axes[1].axhline(0, color="0.35", linestyle="--", linewidth=1)
        axes[1].set(
            title="Positive values favor the reduced rate",
            ylabel="Retained minus reduced loss (mm)",
        )
        for ax in axes:
            ax.set_xlabel("Updates since the first scheduled reduction")
            ax.grid(alpha=0.22)
        save_plot(fig, fork.parent / "paired-learning-curves.png")
        text.extend(
            [
                "",
                "## Controlled first learning-rate reduction",
                "",
                f"At update {trial['fork_updates']:,}, both CPU copies started at the identical fresh-control checkpoint with the same AdamW moments. They processed the same batches and rotations for another {trial['additional_updates']:,} updates. Holding the rate at 0.0002 gave final conservative validation loss of {100 * trial['retained']['loss_m']:.3f} cm. Reducing to 0.0001 gave {100 * trial['reduced']['loss_m']:.3f} cm. This comparison concerns the first reduction of the fresh control.",
                "",
                f"The paired endpoint difference (retained minus reduced) was {10 * trial['retain_minus_reduce_cm']:+.3f} mm. On reconstructed maps the retained rate gave {100 * kept[-1]['step5_m'][1][0]:.2f} cm ordinary-start error and {100 * kept[-1]['step5_m'][1][1]:.2f} cm exact-start drift. The reduced rate gave {100 * halved[-1]['step5_m'][1][0]:.2f} cm and {100 * halved[-1]['step5_m'][1][1]:.2f} cm, respectively.",
                "",
                "[Paired learning curves](first-lr-drop/paired-learning-curves.png) Â· [Unchanged rate at each validation](first-lr-drop/retain.json) Â· [Reduced rate at each validation](first-lr-drop/reduce.json)",
            ]
        )
    path = root / "RESULTS.md"
    temp = path.with_suffix(".tmp.md")
    temp.write_text("\n".join(text) + "\n", encoding="utf-8")
    temp.replace(path)


if __name__ == "__main__":
    from archive_paths import HERE

    root = HERE / "lea-geometry-ablations"
    oracle_plots(root)
    render(root)
