"""Experimental mixed-precision initialization, checked in float64.

Every returned belief and partition comes from the ordinary float64 solver
and meets its requested consistency tolerance. Float32 only supplies starting
messages when an initial short float64 solve has not converged. This is not an
alternative assignment model. Unsafe float32 magnitudes use float64 throughout.
"""

import re
import numpy as np
import torch
import cupy as cp
from bethe_matching_cuda_fused import solve as solve64, _undamped_source

source = _undamped_source.replace("double", "float")
for old, new in [
    ("fmax(", "fmaxf("),
    ("fabs(", "fabsf("),
    ("log1p(", "log1pf("),
    ("sqrt(", "sqrtf("),
]:
    source = source.replace(old, new)
source = re.sub(r"(?<![\w.])(\d+)\.(?![\w.])", r"\1.f", source)
kernel = cp.RawKernel(source, "messages", options=("--std=c++11", "--fmad=false"))


@torch.inference_mode()
def solve(w, *, iterations=512, warm=None, half_damping=False, tolerance=1e-7):
    assert not half_damping
    n, m, k = w.shape
    # Keep the common nearly-converged case on its existing short path.
    first = solve64(
        w, iterations=min(32, iterations), warm=warm, half_damping=False, tolerance=tolerance
    )
    if bool(first[3].all()) or iterations <= 32:
        return first
    shared = (2 * m * k + m + k + 9) * 4
    maximum_log = np.log(np.finfo(np.float32).max) - np.log(max(m, k, 1) + 1)
    limit = cp.cuda.runtime.getDeviceProperties(w.device.index or 0)["sharedMemPerBlock"]
    if not m or not k or m * k > 4096 or shared > limit or bool(w.amax() >= maximum_log):
        return solve64(
            w, iterations=iterations, warm=first[-1], half_damping=False, tolerance=tolerance
        )
    weights = w.exp().float().contiguous()
    a, b = (t.float().contiguous() for t in first[-1])
    p = torch.empty_like(weights)
    u = torch.empty((n, m), device=w.device, dtype=torch.float32)
    z = torch.empty(n, device=w.device, dtype=torch.float32)
    good = torch.empty(n, device=w.device, dtype=torch.bool)
    used = torch.empty(n, device=w.device, dtype=torch.int32)
    with cp.cuda.ExternalStream(torch.cuda.current_stream(w.device).cuda_stream):
        args = tuple(cp.from_dlpack(t) for t in (weights, a, b, p, u, z, good, used))
        kernel(
            (n,),
            (256,),
            args + (np.int32(m), np.int32(k), np.int32(iterations), np.float32(1e-5)),
            shared_mem=shared,
        )
    initial = (
        (a.double(), b.double())
        if bool(torch.isfinite(a).all() & torch.isfinite(b).all())
        else first[-1]
    )
    return solve64(w, iterations=iterations, warm=initial, half_damping=False, tolerance=tolerance)
