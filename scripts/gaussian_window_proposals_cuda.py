"""Double-precision GPU evaluation of the existing insertion ranking.

Same Gaussian tail bound and conditional likelihood as the CPU implementation.
Only numerical reductions move to the GPU; candidate refinement and full
source-set acceptance remain unchanged. Memory is O(candidates * receivers).
"""

import numpy as np
import torch
from bethe_matching_cuda_fused import cp

_source = r"""
__device__ double warp_sum(double x) {
    for (int d=16;d;d/=2) x+=__shfl_down_sync(0xffffffff,x,d);
    return x;
}
extern "C" __global__ void rank_candidates(
    const double* ranges, const double* values, const long long* offsets,
    const double* duals, double* priority, const int N,
    const double radius, const double lognormal, const double inverse_variance) {
    __shared__ double partial[8];
    const int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    double total=0.;
    for (int i=tid;i<N;i+=256) {
        const double distance=ranges[blockIdx.x*N+i];
        const long long first=offsets[i], last=offsets[i+1];
        long long left=first, right=last;
        while(left<right) {
            long long middle=(left+right)/2;
            if(values[middle]<distance-radius) left=middle+1; else right=middle;
        }
        const long long lo=left;
        left=first; right=last;
        while(left<right) {
            long long middle=(left+right)/2;
            if(values[middle]<=distance+radius) left=middle+1; else right=middle;
        }
        const long long hi=left;
        double maximum=0.;
        for(long long a=lo;a<hi;++a) {
            double e=distance-values[a];
            maximum=fmax(maximum,duals[a]-lognormal-e*e*inverse_variance);
        }
        double sum=exp(-maximum);
        for(long long a=lo;a<hi;++a) {
            double e=distance-values[a];
            sum+=exp(duals[a]-lognormal-e*e*inverse_variance-maximum);
        }
        total+=log(2.)-maximum-log(sum);
    }
    total=warp_sum(total);
    if(lane==0) partial[warp]=total;
    __syncthreads();
    if(warp==0) {
        total=warp_sum(lane<8?partial[lane]:0.);
        if(lane==0) priority[blockIdx.x]=total;
    }
}
"""
_kernel = cp.RawKernel(_source, "rank_candidates", options=("--std=c++11", "--fmad=false"))


class GPURank:
    def __init__(self):
        self.key = None

    @torch.inference_mode()
    def __call__(self, points, xyz, values, offsets, duals, sigma, background):
        key = (id(points), id(xyz), id(values), id(offsets))
        if self.key != key:
            # Compute in bounded chunks, avoiding a candidates*receivers*3
            # temporary that could dominate device memory on larger pools.
            p = torch.tensor(points, device="cuda", dtype=torch.float64)
            x = torch.tensor(xyz, device="cuda", dtype=torch.float64)
            self.ranges = torch.empty((len(points), len(xyz)), device="cuda", dtype=torch.float64)
            chunk = max(1, (16 * 1024 * 1024) // max(24 * len(xyz), 1))
            for first in range(0, len(points), chunk):
                self.ranges[first : first + chunk] = torch.linalg.vector_norm(
                    p[first : first + chunk, None, :] - x[None, :, :], dim=2
                )
            self.values = torch.tensor(values, device="cuda", dtype=torch.float64)
            self.offsets = torch.tensor(offsets, device="cuda", dtype=torch.int64)
            self.priority = torch.empty(len(points), device="cuda", dtype=torch.float64)
            self.key = key
        if not len(points):
            return np.empty(0)
        u = torch.as_tensor(duals, device="cuda", dtype=torch.float64)
        lognormal = np.log(sigma * np.sqrt(2 * np.pi) * background)
        radius = sigma * np.sqrt(
            max(1.0, 2 * (-lognormal + np.log(max(1, len(values))) - np.log(np.finfo(float).eps)))
        )
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            args = tuple(
                cp.from_dlpack(t)
                for t in (self.ranges, self.values, self.offsets, u, self.priority)
            )
            _kernel(
                (len(points),),
                (256,),
                args
                + (
                    np.int32(len(xyz)),
                    np.float64(radius),
                    np.float64(lognormal),
                    np.float64(1 / (2 * sigma * sigma)),
                ),
            )
        return self.priority.cpu().numpy()
