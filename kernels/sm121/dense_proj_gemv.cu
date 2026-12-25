// Fused BF16 Dense Attention Projection GEMV/GEMM for GB10 (sm_121a)
// Handles:
//   - Fused QKV+Gate+RelProj ([2304] -> [3072 + 1024 + 1024 + 3072 + 384 = 8576])
//   - Wo projection ([3072] -> [2304])
//   - M=1 decode (memory-bandwidth bound) AND M=8 DFlash2 verify batch (8x weight reuse!)

#include "inkling_sm121.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace inkling {

__device__ __forceinline__ float warp_sum_dense(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Baseline v0: scalar BF16 GEMV (1 warp per output row)
__global__ void dense_gemv_bf16_v0(
    const __nv_bfloat16* __restrict__ x, // [M, K]
    const __nv_bfloat16* __restrict__ w, // [N, K]
    __nv_bfloat16* __restrict__ y,       // [M, N]
    int M, int N, int K
) {
    int n = blockIdx.x;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;
    int lane = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)m * K;
    const __nv_bfloat16* wr = w + (size_t)n * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__bfloat162float(wr[k]), __bfloat162float(xr[k]), acc);
    }
    acc = warp_sum_dense(acc);
    if (lane == 0) y[(size_t)m * N + n] = __float2bfloat16(acc);
}

// Hill-Climbed v1: Vectorized uint4 (128-bit = 8x BF16) + Shared-Memory X Cache + 4 Rows/Block
// Supports M=1..8 simultaneously so DFlash2 M=8 reads W ONCE for all 8 tokens (8x BW amortization)!
template <int MAX_M>
__global__ void dense_gemm_bf16_vec128_opt(
    const __nv_bfloat16* __restrict__ x, // [M, K]
    const __nv_bfloat16* __restrict__ w, // [N, K]
    __nv_bfloat16* __restrict__ y,       // [M, N]
    int M, int N, int K
) {
    // Dynamic shared memory holds x[0..M, 0..K] as bf16 (for M=8, K=3072 -> 48 KB)
    extern __shared__ __nv_bfloat16 s_x_bf16[];

    int total_x_vec = (M * K) / 8;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);
    uint4* sx_vec = reinterpret_cast<uint4*>(s_x_bf16);
    for (int i = threadIdx.x; i < total_x_vec; i += blockDim.x) {
        sx_vec[i] = x_vec[i];
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w + (size_t)n * K);
    int k_vecs = K / 8;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kv = lane; kv < k_vecs; kv += 32) {
        // Read W ONCE per 8 weights, reuse across all M tokens in registers!
        uint4 wpack = __ldg(w_vec + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wpack);
        float2 wf[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(w2[i]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xpack = sx_vec[m * k_vecs + kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xpack);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 xf = __bfloat1622float2(x2[i]);
                    acc[m] = fmaf(wf[i].x, xf.x, fmaf(wf[i].y, xf.y, acc[m]));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_sum_dense(acc[m]);
            if (lane == 0) {
                y[(size_t)m * N + n] = __float2bfloat16(sum);
            }
        }
    }
}

void launch_dense_gemm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M, int N, int K,
    int variant,
    cudaStream_t stream
) {
    if (variant == 0) {
        dim3 grid(N, M);
        dense_gemv_bf16_v0<<<grid, 32, 0, stream>>>(x, w, y, M, N, K);
    } else if (M <= 1) {
        dim3 grid((N + 3) / 4);
        size_t smem = (size_t)M * K * sizeof(__nv_bfloat16);
        dense_gemm_bf16_vec128_opt<1><<<grid, 128, smem, stream>>>(x, w, y, M, N, K);
    } else if (M <= 8) {
        dim3 grid((N + 3) / 4);
        size_t smem = (size_t)M * K * sizeof(__nv_bfloat16);
        // Allow up to 64 KB shared memory on sm_121a for M=8, K=3072 (49 KB)
        cudaFuncSetAttribute(dense_gemm_bf16_vec128_opt<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        dense_gemm_bf16_vec128_opt<8><<<grid, 128, smem, stream>>>(x, w, y, M, N, K);
    } else {
        // Chunked over M in groups of 8
        for (int m0 = 0; m0 < M; m0 += 8) {
            int cur_m = (M - m0 < 8) ? (M - m0) : 8;
            dim3 grid((N + 3) / 4);
            size_t smem = (size_t)cur_m * K * sizeof(__nv_bfloat16);
            cudaFuncSetAttribute(dense_gemm_bf16_vec128_opt<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            dense_gemm_bf16_vec128_opt<8><<<grid, 128, smem, stream>>>(
                x + (size_t)m0 * K, w, y + (size_t)m0 * N, cur_m, N, K);
        }
    }
}

} // namespace inkling
