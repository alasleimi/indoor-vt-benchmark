"""Opt-in same-model GPU inference; aggregate gradients before host transfer.

The default belief tolerance remains 1e-11. Looser tolerances are explicit
experimental settings, not silently adopted by the calibration queue. A failed
GPU solve falls back to the existing fully checked inference implementation.
"""

import numpy as np
import torch
from bethe_matching_cuda_fused import solve
from matching_likelihood_batch import infer


class GPUInference:
    def __init__(
        self, tolerance=1e-11, mixed_precision=False, raw_pointers=False, packed_transfers=False
    ):
        self.tolerance = tolerance
        self.packed_transfers = packed_transfers
        self.solver = solve
        if mixed_precision:
            from bethe_matching_cuda_mixed import solve as mixed_solve

            self.solver = mixed_solve
        if raw_pointers:
            assert not mixed_precision
            from functools import partial

            self.solver = partial(solve, raw_pointers=True)
        self.key = None
        self.warm = {}
        self.calls = 0
        self.fallbacks = 0
        self.reference_calls = 0

    def reference(self, *args):
        """Strict CPU evaluation of the identical objective for failed solves.

        Explicit backend selection avoids mutating the process-wide backend or
        leaking a change into a later reconstruction/control arm.
        """
        self.reference_calls += 1
        return infer(*args, backend="cpu")

    @torch.inference_mode()
    def __call__(self, points, xyz, values, offsets, sigma, log_activity):
        self.calls += 1
        if not len(points):
            return dict(
                log_partition=np.zeros(len(xyz)),
                range_gradient=np.empty((0, 3)),
                mass=np.empty((len(xyz), 0)),
                row_duals=np.zeros(len(values)),
                numerical_fallbacks=[],
            )
        key = (id(xyz), id(values), id(offsets))
        if key != self.key:
            n = len(xyz)
            m = int(np.max(np.diff(offsets)))
            padded = np.zeros((n, m))
            mask = np.zeros((n, m), bool)
            for i in range(n):
                row = values[offsets[i] : offsets[i + 1]]
                padded[i, : len(row)] = row
                mask[i, : len(row)] = True
            self.x = torch.as_tensor(xyz, device="cuda", dtype=torch.float64)
            self.r = torch.as_tensor(padded, device="cuda", dtype=torch.float64)
            self.mask = torch.as_tensor(mask, device="cuda")
            self.key = key
            self.warm = {}
        if self.packed_transfers:
            parameters = torch.as_tensor(
                np.column_stack((points, log_activity)), device="cuda", dtype=torch.float64
            )
            v = parameters[:, :3]
            activity = parameters[:, 3]
        else:
            v = torch.as_tensor(points, device="cuda", dtype=torch.float64)
            activity = torch.as_tensor(log_activity, device="cuda", dtype=torch.float64)
        delta = v[None, :, :] - self.x[:, None, :]
        distance = torch.linalg.vector_norm(delta, dim=2)
        error = distance[:, None, :] - self.r[:, :, None]
        w = torch.where(
            self.mask[:, :, None],
            activity[None, None, :] - error.square() / (2 * sigma * sigma),
            -torch.inf,
        )
        # w <= log_activity, so the CPU upper bound can prove the existing
        # overflow check false without a device synchronization. Retain the
        # exact original device check whenever the bound is inconclusive.
        overflow_possible = (
            not self.packed_transfers or np.max(log_activity, initial=-np.inf) >= 600
        )
        if overflow_possible and bool(w.amax() >= 600):
            self.fallbacks += 1
            return infer(points, xyz, values, offsets, sigma, log_activity)
        shape = tuple(w.shape)
        p, u, z, ok, warm = self.solver(
            w, warm=self.warm.get(shape), half_damping=False, tolerance=self.tolerance
        )
        if not bool(ok.all()):
            p, u, z, ok, warm = self.solver(
                w, iterations=8192, warm=warm, half_damping=False, tolerance=self.tolerance
            )
        self.warm[shape] = warm
        if len(self.warm) > 2:
            self.warm.pop(next(iter(self.warm)))
        if not bool(ok.all()):
            self.fallbacks += 1
            return infer(points, xyz, values, offsets, sigma, log_activity)
        mass = p.sum(1)
        # Direct residual sum preserves tiny noiseless discrepancies.
        residual = (error * p).sum(1)
        radial = torch.where(distance > 0, residual / (sigma * sigma * distance), 0.0)
        gradient = (radial[:, :, None] * delta).sum(0)
        if self.packed_transfers:
            # Concatenation/copy performs no arithmetic. Returned arrays are
            # disjoint views into one owned CPU buffer, with the same layout.
            packed = (
                torch.cat((z.ravel(), gradient.ravel(), mass.ravel(), u[self.mask])).cpu().numpy()
            )
            n = len(xyz)
            k = len(points)
            first = n + 3 * k
            last = first + n * k
            return dict(
                log_partition=packed[:n],
                range_gradient=packed[n:first].reshape(k, 3),
                mass=packed[first:last].reshape(n, k),
                row_duals=packed[last:],
                numerical_fallbacks=[],
            )
        return dict(
            log_partition=z.cpu().numpy(),
            range_gradient=gradient.cpu().numpy(),
            mass=mass.cpu().numpy(),
            row_duals=u[self.mask].cpu().numpy(),
            numerical_fallbacks=[],
        )
