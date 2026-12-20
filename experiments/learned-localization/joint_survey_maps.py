"""Additional independent empty-survey maps, exclusively for the joint XYZ training stream."""

import hashlib
import json
import os
import threading
import time
import traceback
import numpy as np
from archive_paths import HERE
from archive_xyz_data import Data, PASS, FRESH, LEVELS, ROOMS

ROOT = HERE / "archive-joint-xyz-sparsemax" / "survey-draws"

COPIES = FRESH // PASS
SEED = 2026121805
# Visit every room at each level before starting another round.
CELLS = [(room, level) for level in (5, 1, 3, 2, 4) for room in (2, 0, 1)]
assert set(CELLS) == {(r, j) for r in range(len(ROOMS)) for j in range(1, len(LEVELS))}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def key(room, level, copy):
    return f"r{room}-s{level}-draw{copy}"


def seed(room, level, copy):
    return [SEED, room, level, copy]


def compare(a, b):
    """Minimum-sum-distance pairing within one AP. Extra VTs stay unmatched."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    d = cdist(a, b)
    i, j = linear_sum_assignment(d)
    return dict(counts=[len(a), len(b)], distances_m=d[i, j].tolist())


def audit():
    # Separate diagnostic only. Validation coordinates never enter the training pool.
    rows = []
    for r, level_index in CELLS:
        name = f"r{r}_s{LEVELS[level_index]:g}.npz"
        with (
            np.load(HERE / "archive-supplier" / ("training-" + name)) as a,
            np.load(HERE / "archive-supplier" / name) as b,
        ):
            for ap in "AB":
                rows.append(
                    dict(room=ROOMS[r], sigma=LEVELS[level_index], ap=ap, **compare(a[ap], b[ap]))
                )
    write_json(ROOT / "train-vs-validation.json", rows)
    for s in LEVELS[1:]:
        sub = [x for x in rows if x["sigma"] == s]
        ds = np.concatenate([x["distances_m"] for x in sub])
        print(
            s,
            "m, AP counts changed",
            sum(x["counts"][0] != x["counts"][1] for x in sub),
            "out of",
            len(sub),
            "median cm",
            round(100 * np.median(ds), 2),
        )


def make_one(room, level, copy, pause):
    """Same survey sampling, star generator, frozen image settings and CUDA solver as Cases.supplier."""
    from archive_cases import Cases, FINISHER, GPU_OPTIONS, supplier_pool_inputs, generate_pools
    from shared_image_configuration import settings_from_parameters, reuse_deletion_terms
    from shared_image_likelihood_finisher import fit
    from likelihood_gpu_reductions import GPUInference
    from indoor_vt.execution.artifacts import read_npz, write_npz

    start = time.monotonic()
    name = key(room, level, copy)
    path = ROOT / (name + ".npz")
    sigma = LEVELS[level]
    c = Cases()
    ids = c.joint_ids(room * 20, 0, 0)
    survey = c.measure(ids, sigma, seed(room, level, copy))
    old = c.survey(room, sigma, training=True)
    np.testing.assert_array_equal(survey.xyz, old.xyz)
    assert all(
        not np.array_equal(old.channels[ap].values, survey.channels[ap].values) for ap in "AB"
    )
    del c, old
    info = dict(
        name=name,
        room=ROOMS[room],
        sigma=sigma,
        copy=copy,
        seed=seed(room, level, copy),
        n_receivers=len(ids),
        xyz_sha256=hashlib.sha256(survey.xyz.tobytes()).hexdigest(),
    )
    write_json(ROOT / "building.json", dict(**info, stage="MPUrge-star"))
    pause()
    pools = generate_pools(survey)
    param = FINISHER
    num = param["numerics"]
    inputs = supplier_pool_inputs(survey, param, pools)
    ck = ROOT / (name + ".resume.npz")
    state = None
    if ck.exists():
        state, meta = read_npz(ck)
        assert meta["inputs"] == inputs

    def save_step(value):
        write_npz(ck, value, metadata=dict(inputs=inputs))
        write_json(
            ROOT / "building.json",
            dict(
                **info,
                stage="image-source",
                step=value["completed_steps"],
                counts=value["history"][-1]["counts"],
            ),
        )
        pause()

    pause()
    out = fit(
        survey.xyz,
        survey.channels,
        pools,
        settings_from_parameters(param),
        engines={ap: GPUInference(num["tolerance"], **GPU_OPTIONS) for ap in "AB"},
        coordinate_scaling=num["coordinate_scaling"],
        image_aware_ranking=num["image_aware_ranking"],
        proposal_backend=num["proposal_backend"],
        reuse_deletion_terms=reuse_deletion_terms(num),
        checkpoint=save_step,
        initial_state=state,
    )
    assert out["converged"]
    pts = out["xyz"]
    with np.load(HERE / "archive-supplier" / f"training-r{room}_s{sigma:g}.npz") as prev:
        relative = {ap: compare(prev[ap], pts[ap]) for ap in "AB"}
    assert all(
        len(pts[ap]) > 0 and pts[ap].shape[1] == 3 and np.isfinite(pts[ap]).all() for ap in "AB"
    )
    info.update(inputs=inputs, against_original=relative, seconds=time.monotonic() - start)
    tmp = ROOT / (name + ".tmp.npz")
    np.savez_compressed(tmp, A=pts["A"], B=pts["B"], record=json.dumps(info, allow_nan=False))
    tmp.replace(path)
    ck.unlink(missing_ok=True)
    write_json(ROOT / "building.json", dict(**info, stage="ready"))


class Producer:
    """Only build on this experiment's GPU turns. Pause before any other CUDA graph capture."""

    def __init__(self):
        ROOT.mkdir(parents=True, exist_ok=True)
        self.cv = threading.Condition()
        self.enabled = False
        self.idle = True
        self.thread = None
        self.exit = False

    def barrier(self):
        with self.cv:
            if not self.enabled:
                self.idle = True
                self.cv.notify_all()
                self.cv.wait_for(lambda: self.enabled or self.exit)
            if self.exit:
                raise SystemExit
            self.idle = False

    def launch(self):
        with self.cv:
            if self.thread is None:
                self.thread = threading.Thread(
                    target=self.worker, name="joint-surveys", daemon=True
                )
                self.thread.start()
            self.enabled = True
            self.cv.notify_all()

    def pause(self):
        with self.cv:
            self.enabled = False
            self.cv.wait_for(lambda: self.idle)

    def close(self):
        with self.cv:
            self.exit = True
            self.cv.notify_all()

    def worker(self):
        import torch

        try:
            self.barrier()
            jobs = [
                (r, level_index, i)
                for i in range(1, COPIES)
                for r, level_index in CELLS
                if not (ROOT / (key(r, level_index, i) + ".npz")).exists()
            ]
            if not jobs:
                return
            # The analysis scripts set thread defaults on import. Preserve this process's settings.
            names = (
                "NUMBA_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
            )
            env = {k: os.environ.get(k) for k in names}
            try:
                import archive_cases  # noqa: F401
                import star_ral_pipeline  # noqa: F401
            finally:
                for k, v in env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            # Only this map producer shares a CUDA context with graph replay.
            # Keep the same damped message iterations without capturing them.
            from bethe_matching_cuda import avoid_graph_capture

            avoid_graph_capture.set(True)
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):

                def pause():
                    if not self.enabled:
                        stream.synchronize()
                        self.barrier()

                failures = []
                for job in jobs:
                    pause()
                    try:
                        make_one(*job, pause)
                    except Exception:
                        with (ROOT / "generator.err").open("a") as f:
                            print(time.ctime(), job, file=f)
                            traceback.print_exc(file=f)
                        failures.append(job)
                    stream.synchronize()
                write_json(ROOT / "queue.json", dict(complete=not failures, failures=failures))
        except Exception:
            with (ROOT / "generator.err").open("a") as f:
                print(time.ctime(), file=f)
                traceback.print_exc(file=f)
        finally:
            with self.cv:
                self.idle = True
                self.cv.notify_all()


class SurveyData(Data):
    """Fixed panels keep the original maps. Only batches() rotates the survey draws."""

    def __init__(self):
        super().__init__()
        self.schedule = ROOT / "activation.json"
        self.active = json.loads(self.schedule.read_text()) if self.schedule.exists() else {}
        self.extra = {}
        self.original = {
            (r, level_index): self.maps[0, r, LEVELS[level_index]][1] for r, level_index in CELLS
        }
        self.original_vmax = self.vmax

    def choose(self, start):
        old_vmax = self.vmax
        selected = {}
        changed = False
        for r, level_index in CELLS:
            draws = [0]
            since = 0
            for i in range(1, COPIES):
                name = key(r, level_index, i)
                path = ROOT / (name + ".npz")
                if name not in self.active:
                    if not path.is_file():
                        continue
                    self.active[name] = {
                        "start_update": start,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                    changed = True
                event = self.active[name]
                if event["start_update"] > start:
                    continue
                if name not in self.extra:
                    assert hashlib.sha256(path.read_bytes()).hexdigest() == event["sha256"]
                    with np.load(path) as f:
                        record = json.loads(f["record"].item())
                        assert (
                            record["seed"] == seed(r, level_index, i)
                            and record["sigma"] == LEVELS[level_index]
                            and record["room"] == ROOMS[r]
                        )
                        self.extra[name] = [f[ap] for ap in "AB"]
                    self.vmax = max(self.vmax, *(len(x) for x in self.extra[name]))
                since = max(since, event["start_update"])
                draws.append(i)
            # Bring the new realization into the next pass. After the bank is
            # full, a cyclic shift makes each query see all four draws in four passes.
            if len(draws) == COPIES and start // FRESH > since // FRESH:
                rng = np.random.default_rng([SEED, r, level_index, start // FRESH, 617])
                choice = int(rng.permutation(draws)[(start % FRESH) // PASS])
            else:
                choice = draws[-1 - (start - since) // PASS % len(draws)]
            selected[(r, level_index)] = choice
        if changed:
            write_json(self.schedule, self.active)
        self.selection = selected
        return self.vmax != old_vmax

    def batches(self, start):
        report = {}
        for (r, level_index), i in self.selection.items():
            self.maps[0, r, LEVELS[level_index]][1] = (
                self.extra[key(r, level_index, i)] if i else self.original[r, level_index]
            )
            report[f"r{r}_s{LEVELS[level_index]:g}"] = i
        self.last_draws = dict(
            first_update=start + 1,
            last_update=start + PASS,
            draws=report,
            ready_extra_maps=len(self.extra),
            target_extra_maps=len(CELLS) * (COPIES - 1),
        )
        try:
            yield from super().batches(start)
        finally:
            for (r, level_index), orig in self.original.items():
                self.maps[0, r, LEVELS[level_index]][1] = orig

    def pad_panel(self, rows):
        # Never discard VTs if a fresh realization has a larger set.
        v, vm, r, rm, y = rows
        gap = self.vmax - v.shape[-2]
        if gap == 0:
            return rows
        from torch.nn.functional import pad

        return pad(v, (0, 0, 0, gap)), pad(vm, (0, gap)), r, rm, y


if __name__ == "__main__":
    audit()
