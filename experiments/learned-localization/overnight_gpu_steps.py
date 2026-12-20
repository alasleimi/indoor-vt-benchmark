"""Replay the exact recurrent forward/backward on CUDA; keep AdamW outside capture."""

import time

import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation

from run_geometry_ablations import SEED


def pad_batches(batches):
    # Extra slots have false masks. Keep the query count, targets and rotations intact.
    q = max(b[0].shape[-1] for b in batches)
    v = max(b[2].shape[-2] for b in batches)
    padded = []
    for a, ma, xyz, mb, x, y in batches:
        dq = q - a.shape[-1]
        dv = v - xyz.shape[-2]
        padded.append(
            (
                F.pad(a, (0, dq)),
                F.pad(ma, (0, dq)),
                F.pad(xyz, (0, 0, 0, dv)),
                F.pad(mb, (0, dv)),
                x,
                y,
            )
        )
    return padded


def order_and_rotations(block, which, length):
    rng = np.random.default_rng(SEED + block)
    for _ in range(which + 1):
        order = rng.permutation(length)
        rotations = Rotation.random(length, random_state=rng).as_matrix()
    return order, torch.as_tensor(rotations, dtype=torch.float32, device="cuda")


def backward(model, batch, rotation):
    loss = model.trace(batch, rotation=rotation)[1].mean()
    loss.backward()
    # Finite loss/gradients are checked before committing the turn. No host sync per step.
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=False)
    return torch.stack((loss.detach(), norm.detach()))


def grad_vector(model):
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


class UpdateLane:
    def __init__(self, model, opt, batches, padded, block, which, verify=True, *, eager=False):
        self.model = model
        self.opt = opt
        self.raw = batches
        self.padded = padded
        self.order, self.rots = order_and_rotations(block, which, len(batches))
        self.stream = torch.cuda.Stream()
        self.graph = None
        self.stats = torch.empty((len(self.order), 2), device="cuda")
        self.parity = {}
        self.stream.wait_stream(torch.cuda.default_stream())
        if eager:
            return
        i = self.order[0]
        rot = self.rots[0]
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(torch.cuda.default_stream())
            opt.zero_grad(set_to_none=True)
            if verify:
                obs = backward(model, batches[i], rot).cpu().numpy()
                reference = grad_vector(model).detach().clone()
            self.inputs = tuple(t.clone() for t in padded[i])
            self.rot = rot.clone()
            opt.zero_grad(set_to_none=True)
            backward(model, self.inputs, self.rot)
        self.stream.synchronize()
        opt.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            self.observation = backward(model, self.inputs, self.rot)
        self.graph = graph
        with torch.cuda.stream(self.stream):
            self.graph.replay()
            if verify:
                actual = self.observation.cpu().numpy()
                grad = grad_vector(model)
                difference = (grad - reference).norm().item() / max(reference.norm().item(), 1e-8)
                self.parity = dict(
                    loss_difference=float(abs(obs[0] - actual[0])),
                    gradient_relative_l2=difference,
                    gradient_norm_difference=float(abs(obs[1] - actual[1])),
                )
                if not (np.allclose(actual, obs, rtol=5e-4, atol=2e-5) and difference < 5e-4):
                    raise ArithmeticError(f"Padded graph differs from original: {self.parity}")
        self.stream.synchronize()

    def update(self, j):
        i = self.order[j]
        with torch.cuda.stream(self.stream):
            if self.graph is None:
                self.opt.zero_grad(set_to_none=True)
                observation = backward(self.model, self.raw[i], self.rots[j])
            else:
                for target, source in zip(self.inputs, self.padded[i]):
                    target.copy_(source)
                self.rot.copy_(self.rots[j])
                self.graph.replay()
                observation = self.observation
            self.opt.step()
            self.stats[j].copy_(observation)

    def next_pass(self, block, which):
        # Same shapes and static buffers; only ordering and rotations change.
        self.order, self.rots = order_and_rotations(block, which, len(self.raw))
        self.stream.wait_stream(torch.cuda.default_stream())

    def close(self):
        self.stream.synchronize()
        self.graph = None
        self.opt.zero_grad(set_to_none=True)


def work(lanes, start, end, parallel):
    tick = time.perf_counter()
    for lo in range(0, len(lanes), parallel):
        group = lanes[lo : lo + parallel]
        for j in range(start, end):
            for lane in group:
                lane.update(j)
        for lane in group:
            lane.stream.synchronize()
    return time.perf_counter() - tick


def run_packed(lanes, preferred=None):
    # Trials are real optimizer updates. Every lane sees exactly the original order.
    n = len(lanes)
    length = len(lanes[0].order)
    assert all(len(lane.order) == length for lane in lanes)
    if preferred is not None:
        elapsed = work(lanes, 0, length, preferred)
        return dict(resident=n, lanes=preferred, remaining_updates_per_s=length * n / elapsed)
    widths = sorted({1, n, *[2**i for i in range(1, n.bit_length()) if 2**i < n]})
    # Two opposite-order sweeps counter launch warm-up and transient GPU traffic.
    start = 0
    samples = {k: [] for k in widths}
    for sequence in [widths, list(reversed(widths))] if n > 1 else []:
        for k in sequence:
            end = start + 4
            samples[k].append(work(lanes, start, end, k) / (4 * n))
            start = end
    k = min(widths, key=lambda k: float(np.median(samples[k]))) if n > 1 else 1
    elapsed = work(lanes, start, length, k)
    return dict(
        resident=n,
        lanes=k,
        measured_updates_per_s={str(i): 1 / float(np.median(t)) for i, t in samples.items() if t},
        remaining_updates_per_s=(length - start) * n / elapsed,
    )
