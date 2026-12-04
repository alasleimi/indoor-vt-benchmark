# ruff: noqa: E402 -- thread/runtime setup must precede numerical imports
"""Numerical prototype: unchanged Bethe messages in one block per receiver.

All arithmetic is double precision. A receiver exits only after the same
1e-11 node/edge belief agreement used by the original solver. Oversized
matrices use the original implementation; no observations are truncated.
CuPy provides runtime compilation, not a different matching model.
"""

import os
from pathlib import Path

import numpy as np
import torch

# PyTorch's CUDA runtime is bundled in its Windows wheel.
_dll_handle = (
    os.add_dll_directory(str(Path(torch.__file__).parent / "lib")) if os.name == "nt" else None
)
import cupy as cp

_source = r"""
__device__ double warp_sum(double q) {
    for(int d=16;d;d/=2) q+=__shfl_down_sync(0xffffffff,q,d);
    return __shfl_sync(0xffffffff,q,0);
}
__device__ double warp_max(double q) {
    for(int d=16;d;d/=2) q=fmax(q,__shfl_down_sync(0xffffffff,q,d));
    return __shfl_sync(0xffffffff,q,0);
}
__device__ double block_sum(double q, double* scratch) {
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    q=warp_sum(q);
    if(lane==0) scratch[warp]=q;
    __syncthreads();
    q=warp_sum(threadIdx.x<8?scratch[lane]:0.);
    if(threadIdx.x==0) scratch[8]=q;
    __syncthreads();
    return scratch[8];
}
__device__ double block_max(double q, double* scratch) {
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    q=warp_max(q);
    if(lane==0) scratch[warp]=q;
    __syncthreads();
    q=warp_max(threadIdx.x<8?scratch[lane]:0.);
    if(threadIdx.x==0) scratch[8]=q;
    __syncthreads();
    return scratch[8];
}
extern "C" __global__ void messages(
    const double* weights, double* all_a, double* all_b,
    double* all_p, double* all_u, double* all_z, unsigned char* good,
    int* used, const int M, const int K, const int iterations, const double tolerance) {
    extern __shared__ double shared[];
    const int tid=threadIdx.x, lane=tid%32, warp=tid/32, P=M*K;
    const int offset=blockIdx.x*P;
    const double* w=weights+offset;
    double* a=shared; double* b=a+P;
    double* rs=b+P; double* cs=rs+M; double* scratch=cs+K;
    for(int e=tid;e<P;e+=256) { a[e]=all_a[offset+e]; b[e]=all_b[offset+e]; }
    __syncthreads();
    bool converged=false; int step=0;
    for(;step<iterations;++step) {
        double old_a[16];
        for(int e=tid,j=0;e<P;e+=256,++j) old_a[j]=a[e];
        // Exclude a dominant edge without catastrophic total-minus-edge
        // cancellation. The largest term is accumulated separately.
        for(int r=warp;r<M;r+=8) {
            double mx=0.;
            for(int k=lane;k<K;k+=32) mx=fmax(mx,w[r*K+k]*b[r*K+k]);
            mx=warp_max(mx);
            double rest=0., count=0.;
            for(int k=lane;k<K;k+=32) {
                double q=w[r*K+k]*b[r*K+k];
                if(q==mx) count+=1.; else rest+=q;
            }
            rest=warp_sum(rest); count=warp_sum(count);
            for(int k=lane;k<K;k+=32) {
                int e=r*K+k; double q=w[e]*b[e];
                double other=q==mx?(count-1.)*mx+rest:count*mx+(rest-q);
                a[e]=1./(1.+other);
            }
        }
        __syncthreads();
        for(int k=warp;k<K;k+=8) {
            double mx=0.;
            for(int r=lane;r<M;r+=32) mx=fmax(mx,w[r*K+k]*a[r*K+k]);
            mx=warp_max(mx);
            double rest=0., count=0.;
            for(int r=lane;r<M;r+=32) {
                double q=w[r*K+k]*a[r*K+k];
                if(q==mx) count+=1.; else rest+=q;
            }
            rest=warp_sum(rest); count=warp_sum(count);
            for(int r=lane;r<M;r+=32) {
                int e=r*K+k; double q=w[e]*a[e];
                double other=q==mx?(count-1.)*mx+rest:count*mx+(rest-q);
                b[e]=sqrt(b[e])*sqrt(1./(1.+other));
            }
        }
        __syncthreads();
        for(int e=tid,j=0;e<P;e+=256,++j) a[e]=sqrt(old_a[j])*sqrt(a[e]);
        __syncthreads();
        if(step%16==15) {
            for(int r=warp;r<M;r+=8) {
                double q=0.; for(int k=lane;k<K;k+=32) q+=w[r*K+k]*b[r*K+k];
                q=warp_sum(q); if(lane==0) rs[r]=1.+q;
            }
            for(int k=warp;k<K;k+=8) {
                double q=0.; for(int r=lane;r<M;r+=32) q+=w[r*K+k]*a[r*K+k];
                q=warp_sum(q); if(lane==0) cs[k]=1.+q;
            }
            __syncthreads();
            double error=0.;
            for(int e=tid;e<P;e+=256) {
                double t=w[e]*a[e]*b[e], p=t/(1.+t);
                error=fmax(error,fabs(p-w[e]*b[e]/rs[e/K]));
                error=fmax(error,fabs(p-w[e]*a[e]/cs[e%K]));
            }
            error=block_max(error,scratch);
            converged=error<tolerance;
            if(converged) { ++step; break; }
        }
    }
    double log_z=0.;
    for(int r=warp;r<M;r+=8) {
        double q=0.; for(int k=lane;k<K;k+=32) q+=w[r*K+k]*b[r*K+k];
        q=warp_sum(q);
        if(lane==0) { q=log1p(q); all_u[blockIdx.x*M+r]=-q; log_z+=q; }
    }
    for(int k=warp;k<K;k+=8) {
        double q=0.; for(int r=lane;r<M;r+=32) q+=w[r*K+k]*a[r*K+k];
        q=warp_sum(q); if(lane==0) log_z+=log1p(q);
    }
    for(int e=tid;e<P;e+=256) {
        double t=w[e]*a[e]*b[e];
        all_p[offset+e]=t/(1.+t); log_z-=log1p(t);
        all_a[offset+e]=a[e]; all_b[offset+e]=b[e];
    }
    log_z=block_sum(log_z,scratch);
    if(tid==0) { all_z[blockIdx.x]=log_z; good[blockIdx.x]=converged; used[blockIdx.x]=step; }
}
"""
_kernel = cp.RawKernel(_source, "messages", options=("--std=c++11", "--fmad=false"))
# Alternating undamped updates solve the same fixed-point equations. Both
# variants must pass the identical node/edge consistency check; the caller
# retains checked CPU/variational fallbacks for nonconvergence. This is a
# numerical backend option, not a statistical model or calibration parameter.
_undamped_source = _source.replace("b[e]=sqrt(b[e])*sqrt(1./(1.+other));", "b[e]=1./(1.+other);")
_undamped_source = _undamped_source.replace("a[e]=sqrt(old_a[j])*sqrt(a[e]);", "a[e]=a[e];")
_undamped_kernel = cp.RawKernel(
    _undamped_source, "messages", options=("--std=c++11", "--fmad=false")
)


@torch.inference_mode()
def solve(
    w,
    *,
    iterations=512,
    warm=None,
    return_iterations=False,
    half_damping=True,
    tolerance=1e-11,
    raw_pointers=False,
):
    from bethe_matching_cuda import solve_graph

    if w.dtype != torch.float64 or w.device.type != "cuda":
        raise ValueError("The fused solver requires CUDA float64 log weights")
    if not np.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("Belief consistency tolerance must be finite and between zero and one")
    n, m, k = w.shape
    shared_bytes = (2 * m * k + m + k + 9) * 8
    limit = cp.cuda.runtime.getDeviceProperties(w.device.index or 0)["sharedMemPerBlock"]
    if not m or not k or m * k > 4096 or shared_bytes > limit:
        result = solve_graph(w, iterations=iterations, warm=warm)
        return (result, None) if return_iterations else result
    weights = torch.exp(w).contiguous()
    if warm is None or warm[0].shape != w.shape:
        a = torch.ones_like(weights)
        b = torch.ones_like(weights)
    else:
        a = warm[0].contiguous().clone()
        b = warm[1].contiguous().clone()
    p = torch.empty_like(weights)
    u = torch.empty((n, m), device=w.device, dtype=w.dtype)
    z = torch.empty(n, device=w.device, dtype=w.dtype)
    good = torch.empty(n, device=w.device, dtype=torch.bool)
    used = torch.empty(n, device=w.device, dtype=torch.int32)
    with cp.cuda.ExternalStream(torch.cuda.current_stream(w.device).cuda_stream):
        tensors = (weights, a, b, p, u, z, good, used)
        # The pointer ABI is64-bit on this CUDA platform. Tensors stay alive
        # throughout launch and the kernel uses their current Torch stream.
        # This removes wrapper/stream discovery only; it changes no kernel
        # operation, layout, iteration or floating-point value.
        args = (
            tuple(np.uint64(t.data_ptr()) for t in tensors)
            if raw_pointers
            else tuple(cp.from_dlpack(t) for t in tensors)
        )
        kernel = _kernel if half_damping else _undamped_kernel
        kernel(
            (n,),
            (256,),
            args + (np.int32(m), np.int32(k), np.int32(iterations), np.float64(tolerance)),
            shared_mem=shared_bytes,
        )
    result = (p, u, z, good, (a, b))
    return (result, used) if return_iterations else result
