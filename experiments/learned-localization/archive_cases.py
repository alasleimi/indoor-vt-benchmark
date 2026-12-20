# Imports follow the experiment path or thread setup.
# ruff: noqa: E402
"""Fixed downstream development cases; never reads rectangle evaluation observations."""

import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
from archive_paths import ARCH, HERE
import numpy as np
from indoor_vt.science.models import Ragged, Survey
from indoor_vt.execution.presets import mpurge_map as mpurge_map
from archive_paths import REPO
from indoor_vt.acquisition.records import read_json
from branch_map_scores import map_scores

# Frozen MAP settings from rectangle-star-likelihood-ral-v1/selection.json.
MAP_PARAMETERS = {"alpha": 0.5, "half_window": 4, "neighbors": 3, "power": 0.5, "unify": True}
RECONSTRUCTION = read_json(REPO / "docs/vt-localisation/v11/reconstruction.json")
FINISHER = RECONSTRUCTION["finisher"]
GPU_OPTIONS = dict(raw_pointers=True, packed_transfers=False)


def score_matrix(queries, refs, p, *, bound_minima=True):
    """The optimized two-AP path used for all reported MAP starts."""
    if not bound_minima:
        raise ValueError("This experiment uses the bounded-minima scorer")
    out = np.zeros((len(queries.xyz), len(refs.xyz)))
    for ap in "AB":
        rows = refs.channels[ap]
        for i in range(len(queries.xyz)):
            out[i] += (
                map_scores(
                    queries.channels[ap][i], rows.values, rows.offsets, p["half_window"], p["alpha"]
                )
                / 2
            )
    return out


def supplier_pool_inputs(survey, parameters, pools):
    from indoor_vt.acquisition.records import digest

    return digest(
        dict(
            xyz=survey.xyz.tolist(),
            parameters=parameters,
            pools={ap: v.tolist() for ap, v in pools.items()},
            channels={
                ap: dict(values=v.values.tolist(), offsets=v.offsets.tolist())
                for ap, v in survey.channels.items()
            },
        )
    )


def generate_pools(survey):
    from star_ral_pipeline import star_likelihood_reconstructor

    return star_likelihood_reconstructor(**RECONSTRUCTION).proposer.generate(survey)


class Cases:
    def __init__(self):
        self.data = dict(np.load(ARCH / "fingerprints.npz"))
        self.catalog = read_json(ARCH / "label_catalogues.json")

    def joint_ids(self, group, kind, split):
        d = self.data

        def col(g):
            idx = np.flatnonzero((d["kind"] == kind) & (d["group"] == g) & (d["split"] == split))
            return {int(d["position"][i]): i for i in idx}

        x, y = col(group), col(group + 1)
        return np.array([[x[k], y[k]] for k in sorted(x.keys() & y.keys())])

    def measure(self, ids, sigma, seed):
        rng = np.random.default_rng(seed)
        d = self.data
        channels = {}
        for j, ap in enumerate("AB"):
            row = []
            for idx in ids[:, j]:
                x = d["ranges"][idx, d["mask"][idx]]
                v = x + rng.normal(0, sigma, len(x))
                row.append(np.sort(v[v >= 0]))
            channels[ap] = Ragged.pack(row)
        np.testing.assert_array_equal(d["xyz"][ids[:, 0]], d["xyz"][ids[:, 1]])
        return Survey(d["xyz"][ids[:, 0]], channels, d["position"][ids[:, 0]])

    def recon(self, room, sigma):
        ids = self.joint_ids(room * 20, 0, 1)
        s = self.measure(ids, sigma, 132803 + room * 1040 + round(1000 * sigma))
        truth = {}
        for j, ap in enumerate("AB"):
            d = self.data
            visible = np.unique(d["source_ids"][ids[:, j]][d["mask"][ids[:, j]]])
            truth[ap] = np.asarray(self.catalog[str(room * 20 + j)]["xyz"])[visible]
        return s, truth

    def survey(self, room, sigma, *, training=False):
        ids = self.joint_ids(room * 20, 0, 0)
        seed = 351821 if training else 752103
        return self.measure(ids, sigma, seed + room * 1040 + round(1000 * sigma))

    @staticmethod
    def supplier(room, sigma, survey, build, *, training=False):
        directory = HERE / "archive-supplier"
        directory.mkdir(exist_ok=True)
        path = directory / (("training-" if training else "") + f"r{room}_s{sigma:g}.npz")
        if not path.exists():
            if not build:
                raise FileNotFoundError(path)
            from shared_image_configuration import settings_from_parameters, reuse_deletion_terms
            from shared_image_likelihood_finisher import fit
            from likelihood_gpu_reductions import GPUInference
            from indoor_vt.execution.artifacts import read_npz, write_npz

            param = FINISHER
            num = param["numerics"]
            prepared = directory / "pools" / path.name
            if prepared.is_file():
                with np.load(prepared) as saved:
                    pools = {ap: saved[ap] for ap in "AB"}
                    expected = saved["inputs"].item()
            else:
                pools = generate_pools(survey)
                expected = None
            checkpoint = path.with_suffix(".resume.npz")
            inputs = supplier_pool_inputs(survey, param, pools)
            if expected is not None and expected != inputs:
                raise ValueError("Saved proposals differ from this measured survey")
            state = None
            if checkpoint.is_file():
                state, metadata = read_npz(checkpoint)
                if metadata.get("inputs") != inputs:
                    state = None

            def save_iteration(value):
                write_npz(checkpoint, value, metadata=dict(inputs=inputs))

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
                checkpoint=save_iteration,
                initial_state=state,
            )
            assert out["converged"]
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **out["xyz"])
            tmp.replace(path)
            checkpoint.unlink(missing_ok=True)
        with np.load(path) as f:
            return {ap: f[ap] for ap in "AB"}
