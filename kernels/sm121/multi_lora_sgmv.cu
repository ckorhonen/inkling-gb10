// Punica / S-LoRA Fused Multi-LoRA SGMV + Fast In-Place BF16 Delta Swap for GB10 (sm_121a)
//
// Tailored to Inkling-2-Mini's 264 ToggleLoRALinear modules:
//   - 120 attention projections (r=64, alpha=128)
//   - 144 Inkling2LoopMessageGate projections (r=16, alpha=32)
//
// Strict tenant isolation:
//   - token_slots[m] == -1 => Base model (zero delta added, memory untouched)
//   - token_slots[m] == s >= 0 => loads ONLY lora_a_ptrs[s] and lora_b_ptrs[s]

#include "inkling_sm121.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace inkling {

__device__ __forceinline__ float warp_sum_lora(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Stage 1: Shrink `mid[m, r] = sum_k A[slot[m]][r, k] * x[m, k]` (vectorized uint4)
__global__ void multi_lora_shrink_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const void* const* __restrict__ a_ptrs,   // [num_slots] -> BF16 [R, K]
    const int32_t* __restrict__ token_slots,  // [M]
    float* __restrict__ mid,                  // [M, R]
    int M, int K, int R
) {
    int m = blockIdx.y;
    if (m >= M) return;
    int slot = token_slots[m];
    if (slot < 0) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= R) return;

    const __nv_bfloat16* a_mat = static_cast<const __nv_bfloat16*>(a_ptrs[slot]);
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)m * K);
    const uint4* a4 = reinterpret_cast<const uint4*>(a_mat + (size_t)r * K);

    float acc = 0.0f;
    int k_vecs = K / 8;
    for (int kv = lane; kv < k_vecs; kv += 32) {
        uint4 xp = __ldg(x4 + kv);
        uint4 ap = __ldg(a4 + kv);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ap);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 xf = __bfloat1622float2(x2[i]);
            float2 af = __bfloat1622float2(a2[i]);
            acc = fmaf(af.x, xf.x, fmaf(af.y, xf.y, acc));
        }
    }
    acc = warp_sum_lora(acc);
    if (lane == 0) {
        mid[(size_t)m * R + r] = acc;
    }
}

// Stage 2: Expand & Accumulate `y[m, n] += scale[slot[m]] * sum_r B[slot[m]][n, r] * mid[m, r]`
__global__ void multi_lora_expand_kernel(
    const float* __restrict__ mid,            // [M, R]
    const void* const* __restrict__ b_ptrs,   // [num_slots] -> BF16 [N, R]
    const float* __restrict__ scales,         // [num_slots]
    const int32_t* __restrict__ token_slots,  // [M]
    __nv_bfloat16* __restrict__ y,            // [M, N]
    int M, int N, int R
) {
    int m = blockIdx.y;
    if (m >= M) return;
    int slot = token_slots[m];
    if (slot < 0) return;

    extern __shared__ float s_mid[];
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        s_mid[r] = mid[(size_t)m * R + r];
    }
    __syncthreads();

    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const __nv_bfloat16* b_row = static_cast<const __nv_bfloat16*>(b_ptrs[slot]) + (size_t)n * R;
    float acc = 0.0f;
    // R is 64 or 16 (always multiple of 8 -> uint4 vectorized load!)
    const uint4* b4 = reinterpret_cast<const uint4*>(b_row);
    int r_vecs = R / 8;
    for (int rv = 0; rv < r_vecs; ++rv) {
        uint4 bp = __ldg(b4 + rv);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bp);
        int base = rv * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 bf = __bfloat1622float2(b2[i]);
            acc = fmaf(bf.x, s_mid[base + 2 * i], fmaf(bf.y, s_mid[base + 2 * i + 1], acc));
        }
    }
    float prev = __bfloat162float(y[(size_t)m * N + n]);
    y[(size_t)m * N + n] = __float2bfloat16(prev + acc * scales[slot]);
}

// Fast In-Place BF16 Delta Apply: W[n, k] += signed_scale * sum_r B[n, r] * A[r, k]
// Tiled 16x16 output block with shared-memory caching of B_tile & A_tile
__global__ void inplace_delta_apply_bf16_kernel(
    __nv_bfloat16* __restrict__ w_base,       // [N, K]
    const __nv_bfloat16* __restrict__ lora_a, // [R, K]
    const __nv_bfloat16* __restrict__ lora_b, // [N, R]
    float signed_scale,
    int N, int K, int R
) {
    constexpr int TN = 16;
    constexpr int TK = 16;
    __shared__ float sB[TN][16];
    __shared__ float sA[16][TK];

    int n = blockIdx.y * TN + threadIdx.y;
    int k = blockIdx.x * TK + threadIdx.x;
    float acc = 0.0f;

    for (int r0 = 0; r0 < R; r0 += 16) {
        int r_b = r0 + threadIdx.x;
        int r_a = r0 + threadIdx.y;
        sB[threadIdx.y][threadIdx.x] = (n < N && r_b < R) ? __bfloat162float(lora_b[(size_t)n * R + r_b]) : 0.0f;
        sA[threadIdx.y][threadIdx.x] = (r_a < R && k < K) ? __bfloat162float(lora_a[(size_t)r_a * K + k]) : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(sB[threadIdx.y][i], sA[i][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (n < N && k < K) {
        size_t idx = (size_t)n * K + k;
        float w_val = __bfloat162float(w_base[idx]);
        w_base[idx] = __float2bfloat16(w_val + signed_scale * acc);
    }
}

} // namespace inkling

extern "C" int inkling_cuda_multi_lora_sgmv_bf16(
    const void* x_bf16,
    void* y_bf16,
    const void* const* lora_a_ptrs,
    const void* const* lora_b_ptrs,
    const float* scales,
    const int32_t* token_slots,
    int M,
    int in_features,
    int out_features,
    int rank,
    void* cuda_stream
) {
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    static float* d_mid = nullptr;
    static size_t cap_elems = 0;
    size_t need = (size_t)M * rank;
    if (need > cap_elems) {
        if (d_mid) cudaFree(d_mid);
        cap_elems = (need < 4096) ? 4096 : need;
        cudaError_t err = cudaMalloc(&d_mid, cap_elems * sizeof(float));
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    dim3 g1((rank + 3) / 4, M);
    inkling::multi_lora_shrink_kernel<<<g1, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        lora_a_ptrs,
        token_slots,
        d_mid,
        M, in_features, rank
    );

    dim3 g2((out_features + 127) / 128, M);
    size_t smem = (size_t)rank * sizeof(float);
    inkling::multi_lora_expand_kernel<<<g2, 128, smem, stream>>>(
        d_mid,
        lora_b_ptrs,
        scales,
        token_slots,
        static_cast<__nv_bfloat16*>(y_bf16),
        M, out_features, rank
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int inkling_cuda_inplace_delta_apply_bf16(
    void* w_base_bf16,
    const void* lora_a_bf16,
    const void* lora_b_bf16,
    float signed_scale,
    int out_features,
    int in_features,
    int rank,
    void* cuda_stream
) {
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 block(16, 16);
    dim3 grid((in_features + 15) / 16, (out_features + 15) / 16);
    inkling::inplace_delta_apply_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<__nv_bfloat16*>(w_base_bf16),
        static_cast<const __nv_bfloat16*>(lora_a_bf16),
        static_cast<const __nv_bfloat16*>(lora_b_bf16),
        signed_scale,
        out_features,
        in_features,
        rank
    );
    return static_cast<int>(cudaGetLastError());
}
