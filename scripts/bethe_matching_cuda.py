"""Optional float64 GPU arithmetic for the unchanged Bethe message equations.

The CPU remains the checked fallback for messages that do not converge. Warm
starts affect only numerical speed: node/edge belief agreement is checked on
every call, including calls at a different set of coordinates.
"""

import os
from contextvars import ContextVar
import numpy as np
import torch

_cache = {}
_graphs = {}
# A concurrent survey fit can run on a worker that is replaying training
# graphs. Opt out of capturing a new graph in that context only.
avoid_graph_capture = ContextVar("avoid_bethe_graph_capture", default=False)


def excluding_sum(t, axis):
    # Prefix/suffix sums preserve the unmatched-state 1 even when one edge
    # dominates. total - edge would suffer cancellation in that situation.
    pad = list(t.shape)
    pad[axis] = 1
    zero = torch.zeros(pad, dtype=t.dtype, device=t.device)
    forward = torch.cat((zero, torch.cumsum(t, axis)), axis)
    reverse = torch.cat((torch.flip(torch.cumsum(torch.flip(t, [axis]), axis), [axis]), zero), axis)
    left = [slice(None)] * t.ndim
    right = left.copy()
    left[axis] = slice(0, -1)
    right[axis] = slice(1, None)
    return 1.0 + forward[tuple(left)] + reverse[tuple(right)]


@torch.inference_mode()
def solve_batch(w, *, iterations=512, warm=None):
    """Batch [receiver, observed peak, source], padded edges have log weight -inf."""
    if w.shape[1] == 0 or w.shape[2] == 0:
        return (
            torch.zeros_like(w),
            torch.zeros(w.shape[:2], dtype=w.dtype, device=w.device),
            torch.zeros(w.shape[0], dtype=w.dtype, device=w.device),
            torch.ones(w.shape[0], dtype=torch.bool, device=w.device),
            (torch.ones_like(w), torch.ones_like(w)),
        )
    weights = torch.exp(w)
    if warm is None or warm[0].shape != w.shape:
        a = torch.ones_like(w)
        b = torch.ones_like(w)
    else:
        a = warm[0].clone()
        b = warm[1].clone()
    good = torch.zeros(w.shape[0], dtype=torch.bool, device=w.device)
    for step in range(iterations):
        na = torch.reciprocal(excluding_sum(weights * b, 2))
        nb = torch.reciprocal(excluding_sum(weights * na, 1))
        a = torch.sqrt(a) * torch.sqrt(na)
        b = torch.sqrt(b) * torch.sqrt(nb)
        if step % 16 == 15:
            product = weights * a * b
            p = product / (1.0 + product)
            row = weights * b
            col = weights * a
            row = row / (1.0 + row.sum(2, keepdim=True))
            col = col / (1.0 + col.sum(1, keepdim=True))
            error = torch.maximum(
                torch.amax(abs(p - row), dim=(1, 2)), torch.amax(abs(p - col), dim=(1, 2))
            )
            good = error < 1e-11
            if bool(torch.all(good)):
                break
    product = weights * a * b
    p = product / (1.0 + product)
    row = torch.log1p((weights * b).sum(2))
    col = torch.log1p((weights * a).sum(1))
    z = row.sum(1) + col.sum(1) - torch.log1p(product).sum((1, 2))
    return p, -row, z, good, (a, b)


@torch.inference_mode()
def solve_graph(w, *, iterations=512, warm=None):
    """Capture 16 unchanged message updates to reduce Windows launch overhead."""
    if avoid_graph_capture.get() or not w.shape[1] or not w.shape[2]:
        return solve_batch(w, iterations=iterations, warm=warm)
    shape = tuple(w.shape)
    if shape not in _graphs:
        # Keep at most two shapes (current source count and trial count).
        if len(_graphs) >= 2:
            _graphs.pop(next(iter(_graphs)))
        weights = torch.empty_like(w)
        aa = torch.ones_like(w)
        bb = torch.ones_like(w)

        def block():
            a = aa
            b = bb
            for _ in range(16):
                na = torch.reciprocal(excluding_sum(weights * b, 2))
                nb = torch.reciprocal(excluding_sum(weights * na, 1))
                a = torch.sqrt(a) * torch.sqrt(na)
                b = torch.sqrt(b) * torch.sqrt(nb)
            aa.copy_(a)
            bb.copy_(b)
            product = weights * a * b
            p = product / (1.0 + product)
            row = weights * b
            col = weights * a
            row_prob = row / (1.0 + row.sum(2, keepdim=True))
            col_prob = col / (1.0 + col.sum(1, keepdim=True))
            error = torch.maximum(
                torch.amax(abs(p - row_prob), dim=(1, 2)), torch.amax(abs(p - col_prob), dim=(1, 2))
            )
            row_log = torch.log1p(row.sum(2))
            col_log = torch.log1p(col.sum(1))
            z = row_log.sum(1) + col_log.sum(1) - torch.log1p(product).sum((1, 2))
            return p, -row_log, z, error < 1e-11

        weights.fill_(1.0)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            block()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = block()
        _graphs[shape] = (weights, aa, bb, graph, output)
    weights, aa, bb, graph, output = _graphs[shape]
    weights.copy_(torch.exp(w))
    if warm is None or warm[0].shape != w.shape:
        aa.fill_(1.0)
        bb.fill_(1.0)
    else:
        aa.copy_(warm[0])
        bb.copy_(warm[1])
    for _ in range((iterations + 15) // 16):
        graph.replay()
        if bool(torch.all(output[3])):
            break
    return *output, (aa.clone(), bb.clone())


def messages(points, xyz, values, offsets, sigma, log_activity):
    global _cache
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA backend explicitly requested but unavailable")
    if _cache.get("xyz") is not xyz or _cache.get("values") is not values:
        m = int(np.max(np.diff(offsets)))
        padded = np.zeros((len(xyz), m))
        mask = np.zeros_like(padded, dtype=bool)
        for i in range(len(xyz)):
            r = values[offsets[i] : offsets[i + 1]]
            padded[i, : len(r)] = r
            mask[i, : len(r)] = True
        _cache = dict(
            xyz=xyz,
            values=values,
            x=torch.as_tensor(xyz, dtype=torch.float64, device="cuda"),
            r=torch.as_tensor(padded, dtype=torch.float64, device="cuda"),
            mask=torch.as_tensor(mask, device="cuda"),
        )
    v = torch.as_tensor(points, dtype=torch.float64, device="cuda")
    distance = torch.linalg.vector_norm(v[None, :, :] - _cache["x"][:, None, :], dim=2)
    activity = torch.as_tensor(log_activity, dtype=torch.float64, device="cuda")
    w = activity[None, None, :] - (distance[:, None, :] - _cache["r"][:, :, None]) ** 2 / (
        2 * sigma * sigma
    )
    w = torch.where(_cache["mask"][:, :, None], w, -torch.inf)
    if w.numel() and bool(torch.amax(w) >= 600.0):
        # Same arithmetic bound as the ordinary-space CPU solver.
        from matching_likelihood_batch import messages as cpu_messages

        return cpu_messages(points, xyz, values, offsets, sigma, log_activity)
    # At high detection rates a valid fixed point often takes more than 512
    # iterations. Continue the unchanged GPU equations before invoking the
    # much more expensive per-receiver CPU fallback. Every result still has
    # to pass exactly the same node/edge consistency test.
    warm_by_shape = _cache.setdefault("warm_by_shape", {})
    shape = tuple(w.shape)
    numerical_solver = os.environ.get("VT_MATCHING_CUDA_SOLVER", "graph")
    if numerical_solver in ("fused", "fused_undamped"):
        from bethe_matching_cuda_fused import solve as fused_solver

        def solver(w, **kwargs):
            return fused_solver(w, half_damping=numerical_solver == "fused", **kwargs)
    elif numerical_solver == "graph":
        solver = solve_graph
    else:
        raise ValueError(("Unknown CUDA numerical solver", numerical_solver))
    p, u, z, ok, warm = solver(w, warm=warm_by_shape.get(shape))
    if not bool(torch.all(ok)):
        p, u, z, ok, warm = solver(w, iterations=8192, warm=warm)
    if shape not in warm_by_shape and len(warm_by_shape) >= 2:
        warm_by_shape.pop(next(iter(warm_by_shape)))
    warm_by_shape[shape] = warm
    padded_u = u.cpu().numpy()
    duals = np.empty(len(values))
    for i in range(len(xyz)):
        duals[offsets[i] : offsets[i + 1]] = padded_u[i, : offsets[i + 1] - offsets[i]]
    return p.cpu().numpy(), z.cpu().numpy(), duals, ok.cpu().numpy().astype(np.int64)
