"""CPU contract checks without archived measurements, checkpoints or CUDA."""

import torch

from archive_xyz_model import DirectXYZ
from recurrent_geometry_models import Config, Updater, masked_sparsemax
from train_frozen_sparse_xyz import Frozen
from train_joint_xyz_sparse import XYZ_CONFIG
from archive_cases import MAP_PARAMETERS, score_matrix
from indoor_vt.science.models import Ragged, Survey
from indoor_vt.execution.presets import mpurge_map
import numpy as np


def main():
    torch.set_num_threads(1)
    torch.manual_seed(19)
    net = DirectXYZ(**XYZ_CONFIG).eval()
    assert sum(p.numel() for p in net.parameters()) == 319043
    points = torch.randn(16, 2, 6, 3)
    ranges = torch.rand(16, 2, 5) * 8
    vm = torch.ones_like(points[..., 0], dtype=torch.bool)
    pm = torch.ones_like(ranges, dtype=torch.bool)
    pm[0, 0] = False
    vm[1, 1, -2:] = False
    inputs = (points, vm, ranges, pm)
    initial = net(*inputs)
    assert initial.shape == (16, 3) and torch.isfinite(initial).all()
    shuffled = net(points.flip(2), vm.flip(2), ranges.flip(2), pm.flip(2))
    torch.testing.assert_close(initial, shuffled, atol=1e-5, rtol=1e-5)

    weights = masked_sparsemax(ranges[:, 0], pm[:, 0])
    torch.testing.assert_close(weights.sum(-1), pm[:, 0].any(-1).float())
    assert (weights >= 0).all() and (weights[~pm[:, 0]] == 0).all()
    source = {"model": {"xyz." + k: v for k, v in net.state_dict().items()}}
    config = dict(width=24, heads=4, depth=3, solver="transfer-sparse-radial")
    sparse = {"config": config, "model": Updater(Config(**config)).state_dict()}
    truth = torch.rand(16, 3)
    for freeze_xyz in (False, True):
        pair = Frozen(source, sparse, freeze_xyz)
        trajectory = pair(*inputs, truth)
        assert trajectory.shape == (6, 2, 8) and torch.isfinite(trajectory).all()
        trajectory[-1].mean().backward()
        assert all(p.grad is None for p in pair.fixed.parameters())
        assert any(
            p.grad is not None and p.grad.abs().max().item() > 0
            for p in pair.trainable.parameters()
        )
    radial = Updater(Config(width=24, depth=3))
    batch = (ranges[:8], pm[:8], points[:2], vm[:2], torch.rand(8, 3), truth[:8])
    errors, _, _ = radial.trace(batch, 5)
    assert errors.shape == (6, 2, 2, 8) and torch.isfinite(errors).all()

    xyz = np.arange(12, dtype=float).reshape(4, 3)
    refs = Survey(
        xyz,
        {ap: Ragged.pack([[2 + i * 0.2, 3 + i * 0.3, 5.0, 8.0] for i in range(4)]) for ap in "AB"},
        np.arange(4),
    )
    q = refs.select([1])
    row = score_matrix(q, refs, MAP_PARAMETERS)[0]
    estimate = mpurge_map(MAP_PARAMETERS, unify=True).estimator.estimate(xyz, row).xyz
    assert np.argmin(row) == 1 and np.isfinite(estimate).all()
    print(
        "Passed DirectXYZ, both frozen training directions, radial and sparsemax rollout, and MPUrge-MAP checks."
    )


if __name__ == "__main__":
    main()
