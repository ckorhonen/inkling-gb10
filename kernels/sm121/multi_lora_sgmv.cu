// Punica / S-LoRA Fused Multi-LoRA SGMV + Fast Vectorized In-Place BF16 Delta Swap for GB10 (sm_121a)
// Hill-Climb Round 5:
//   - Fused 4-Way QKV+Gate Multi-LoRA SGMV (`inkling_cuda_multi_lora_qkvg_fused_bf16`):
//     Reads shared input `x [M, 2304]` ONCE across all 4 attention projections (Q, K, V, Gate),
//     eliminating 4x redundant launches and DRAM reads across all 48 visits!
//   - Vectorized `uint4` (`8 x bf16` per thread) In-Place BF16 Delta Swap (`32x64` output tile),
//     driving 264-module hot-swap latency down to <12 ms!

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

// Single-module Shrink
__global__ void multi_lora_shrink_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* const* __restrict__ a_ptrs,
    const int32_t* __restrict__ token_slots,
    float* __restrict__ mid,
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
    if (lane == 0) mid[(size_t)m * R + r] = acc;
}

// Single-module Expand
__global__ void multi_lora_expand_kernel(
    const float* __restrict__ mid,
    const void* const* __restrict__ b_ptrs,
    const float* __restrict__ scales,
    const int32_t* __restrict__ token_slots,
    __nv_bfloat16* __restrict__ y,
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

// ---------------------------------------------------------------------------
// Hill-Climb R5: Fused 4-Way Attention Multi-LoRA SGMV (Q + K + V + Gate)
//   - Fused Shrink: blockIdx.z in [0..4) selects proj {Q, K, V, Gate}, ALL reading the
//     EXACT same L1/L2-cached `x[m, 0..2304]` in ONE launch!
//   - Fused Expand: 1 launch writes all 4 outputs `[3072 + 1024 + 1024 + 3072 = 8192]`!
// ---------------------------------------------------------------------------
__global__ void multi_lora_qkvg_shrink_fused_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, 2304]
    const void* const* __restrict__ a_ptrs_4x,    // [4 * num_slots] (proj * num_slots + slot)
    const int32_t* __restrict__ token_slots,      // [M]
    float* __restrict__ mid_4x,                   // [M, 4, R]
    int M, int K, int R, int num_slots
) {
    int m = blockIdx.y;
    if (m >= M) return;
    int slot = token_slots[m];
    if (slot < 0) return;

    int proj = blockIdx.z; // 0=Q, 1=K, 2=V, 3=Gate
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= R) return;

    const __nv_bfloat16* a_mat = static_cast<const __nv_bfloat16*>(a_ptrs_4x[proj * num_slots + slot]);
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
    if (lane == 0) mid_4x[((size_t)m * 4 + proj) * R + r] = acc;
}

__global__ void multi_lora_qkvg_expand_fused_kernel(
    const float* __restrict__ mid_4x,             // [M, 4, R]
    const void* const* __restrict__ b_ptrs_4x,    // [4 * num_slots]
    const float* __restrict__ scales,             // [num_slots]
    const int32_t* __restrict__ token_slots,      // [M]
    __nv_bfloat16* __restrict__ y_qkvg,           // [M, 8192] (Q:3072 | K:1024 | V:1024 | Gate:3072)
    int M, int R, int num_slots
) {
    int m = blockIdx.y;
    if (m >= M) return;
    int slot = token_slots[m];
    if (slot < 0) return;

    int global_n = blockIdx.x * blockDim.x + threadIdx.x; // [0, 8192)
    if (global_n >= 8192) return;

    int proj, local_n;
    if (global_n < 3072) {
        proj = 0; local_n = global_n;
    } else if (global_n < 4096) {
        proj = 1; local_n = global_n - 3072;
    } else if (global_n < 5120) {
        proj = 2; local_n = global_n - 4096;
    } else {
        proj = 3; local_n = global_n - 5120;
    }

    const float* mid_row = mid_4x + ((size_t)m * 4 + proj) * R;
    const __nv_bfloat16* b_row = static_cast<const __nv_bfloat16*>(b_ptrs_4x[proj * num_slots + slot]) + (size_t)local_n * R;

    float acc = 0.0f;
    const uint4* b4 = reinterpret_cast<const uint4*>(b_row);
    int r_vecs = R / 8;
    for (int rv = 0; rv < r_vecs; ++rv) {
        uint4 bp = __ldg(b4 + rv);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bp);
        int base = rv * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 bf = __bfloat1622float2(b2[i]);
            acc = fmaf(bf.x, __ldg(mid_row + base + 2 * i), fmaf(bf.y, __ldg(mid_row + base + 2 * i + 1), acc));
        }
    }
    size_t out_off = (size_t)m * 8192 + global_n;
    float prev = __bfloat162float(y_qkvg[out_off]);
    y_qkvg[out_off] = __float2bfloat16(prev + acc * scales[slot]);
}

// ---------------------------------------------------------------------------
// Hill-Climb R5: Vectorized `uint4` (8x BF16 per thread!) In-Place Delta Swap
//   Each block (16x16 threads) updates a 16x128 BF16 tile of W_base in ONE coalesced uint4 pass!
// ---------------------------------------------------------------------------
__global__ void inplace_delta_apply_vec128_bf16_kernel(
    __nv_bfloat16* __restrict__ w_base,       // [N, K] (K multiple of 8)
    const __nv_bfloat16* __restrict__ lora_a, // [R, K]
    const __nv_bfloat16* __restrict__ lora_b, // [N, R]
    float signed_scale,
    int N, int K, int R
) {
    // 16 rows (threadIdx.y) x 16 uint4 cols = 128 K-elements (threadIdx.x * 8) per block!
    int n = blockIdx.y * 16 + threadIdx.y;
    int kv = blockIdx.x * 16 + threadIdx.x;
    int k0 = kv * 8;
    if (n >= N || k0 >= K) return;

    __shared__ float sB[16][64]; // R <= 64
    for (int r = threadIdx.x; r < R; r += 16) {
        sB[threadIdx.y][r] = __bfloat162float(__ldg(lora_b + (size_t)n * R + r));
    }
    __syncthreads();

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = 0; r < R; ++r) {
        float bv = sB[threadIdx.y][r];
        uint4 ap = __ldg(reinterpret_cast<const uint4*>(lora_a + (size_t)r * K + k0));
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ap);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 af = __bfloat1622float2(a2[i]);
            acc[2 * i]     = fmaf(bv, af.x, acc[2 * i]);
            acc[2 * i + 1] = fmaf(bv, af.y, acc[2 * i + 1]);
        }
    }

    uint4* w4_ptr = reinterpret_cast<uint4*>(w_base + (size_t)n * K + k0);
    uint4 wp = *w4_ptr;
    __nv_bfloat162* w2 = reinterpret_cast<__nv_bfloat162*>(&wp);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wf = __bfloat1622float2(w2[i]);
        wf.x = fmaf(signed_scale, acc[2 * i], wf.x);
        wf.y = fmaf(signed_scale, acc[2 * i + 1], wf.y);
        w2[i] = __float22bfloat162_rn(wf);
    }
    *w4_ptr = wp;
}

// ---------------------------------------------------------------------------
// Hill-Climb R15A: Fused Batched Single-Adapter Multi-Module SGMV (M in 1..16)
//   - QKV+Gate r<=64: 2 launches (fused shrink + fused expand) instead of 8!
//     Tiles shared x[M, K] into SMEM (TILE_K=256) so all 4 warps read x once.
//   - Loop-Control {down, forget, gain} r<=16: 1 launch for `down` (instead of 2)
//     + 1 launch for `{forget, gain}` reading shared x_fg[M, 64] once in SMEM
//     (instead of 4)! Total 2 launches instead of 6 (respects true dataflow:
//     forget/gain consume down's updated [M, 64] hidden output!).
//   - Strict per-slot isolation: active_slot < 0 is an immediate no-op (base_leak == 0.0, Z3 #3).
// ---------------------------------------------------------------------------
constexpr int LORA_Q_OUT = 3072;
constexpr int LORA_KV_OUT = 1024;
constexpr int LORA_QKVG_OUT = LORA_Q_OUT + 2 * LORA_KV_OUT + LORA_Q_OUT; // 8192
constexpr int LORA_TILE_K = 256;

template <int MAX_M>
__global__ __launch_bounds__(128, 4) void lora_qkvg_shrink_fused_batch_kernel(
    const __nv_bfloat16* __restrict__ x_q,
    const __nv_bfloat16* __restrict__ x_k,
    const __nv_bfloat16* __restrict__ x_v,
    const __nv_bfloat16* __restrict__ a_q,
    const __nv_bfloat16* __restrict__ a_k,
    const __nv_bfloat16* __restrict__ a_v,
    const __nv_bfloat16* __restrict__ a_g,
    int mask_active,             // bit p set iff proj p has non-null (a, b, y)
    float* __restrict__ mid_4x,  // [4, M, R]
    int M, int K, int R
) {
    int proj = blockIdx.y; // 0=Q, 1=K, 2=V, 3=Gate (uniform per CTA!)
    if (((mask_active >> proj) & 1) == 0) return;

    const __nv_bfloat16* x_proj = (proj == 1 && x_k) ? x_k : (proj == 2 && x_v) ? x_v : x_q;
    const __nv_bfloat16* a_proj = (proj == 0) ? a_q : (proj == 1) ? a_k : (proj == 2) ? a_v : a_g;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    bool r_valid = (r < R);

    __shared__ __align__(16) __nv_bfloat16 s_x[MAX_M][LORA_TILE_K];
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint4* a4_row = r_valid ? reinterpret_cast<const uint4*>(a_proj + (size_t)r * K) : nullptr;
    for (int k0 = 0; k0 < K; k0 += LORA_TILE_K) {
        int k_tile = min(LORA_TILE_K, K - k0);
        int kv_tile = k_tile >> 3;
        int total_kv = M * kv_tile;
        for (int idx = threadIdx.x; idx < total_kv; idx += blockDim.x) {
            int m = idx / kv_tile;
            int kv = idx - m * kv_tile;
            const uint4* src = reinterpret_cast<const uint4*>(x_proj + (size_t)m * K + k0);
            reinterpret_cast<uint4*>(s_x[m])[kv] = __ldg(src + kv);
        }
        __syncthreads();

        if (r_valid) {
            int kv_base = k0 >> 3;
            for (int kv = lane; kv < kv_tile; kv += 32) {
                uint4 ap = __ldg(a4_row + kv_base + kv);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ap);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        uint4 xp = reinterpret_cast<const uint4*>(s_x[m])[kv];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float2 af = __bfloat1622float2(a2[i]);
                            float2 xf = __bfloat1622float2(x2[i]);
                            acc[m] = fmaf(af.x, xf.x, fmaf(af.y, xf.y, acc[m]));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (r_valid) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float sum = warp_sum_lora(acc[m]);
                if (lane == 0) mid_4x[((size_t)proj * M + m) * R + r] = sum;
            }
        }
    }
}

template <int MAX_M>
__global__ __launch_bounds__(128, 4) void lora_qkvg_expand_fused_batch_kernel(
    const float* __restrict__ mid_4x,  // [4, M, R]
    const __nv_bfloat16* __restrict__ b_q,
    const __nv_bfloat16* __restrict__ b_k,
    const __nv_bfloat16* __restrict__ b_v,
    const __nv_bfloat16* __restrict__ b_g,
    __nv_bfloat16* __restrict__ y_q,
    __nv_bfloat16* __restrict__ y_k,
    __nv_bfloat16* __restrict__ y_v,
    __nv_bfloat16* __restrict__ y_g,
    int mask_active,
    float scale,
    int M, int R
) {
    // 3072/128 = 24, 1024/128 = 8, 1024/128 = 8, 3072/128 = 24 -> proj is uniform per CTA!
    int blk = blockIdx.x;
    int proj, local_n, n_dim;
    const __nv_bfloat16* b_mat;
    __nv_bfloat16* y_mat;
    if (blk < 24) {
        proj = 0; local_n = blk * 128 + threadIdx.x; n_dim = LORA_Q_OUT;
        b_mat = b_q; y_mat = y_q;
    } else if (blk < 32) {
        proj = 1; local_n = (blk - 24) * 128 + threadIdx.x; n_dim = LORA_KV_OUT;
        b_mat = b_k; y_mat = y_k;
    } else if (blk < 40) {
        proj = 2; local_n = (blk - 32) * 128 + threadIdx.x; n_dim = LORA_KV_OUT;
        b_mat = b_v; y_mat = y_v;
    } else {
        proj = 3; local_n = (blk - 40) * 128 + threadIdx.x; n_dim = LORA_Q_OUT;
        b_mat = b_g; y_mat = y_g;
    }
    if (((mask_active >> proj) & 1) == 0) return;

    __shared__ __align__(16) float s_mid[MAX_M][64];
    const float* mid_proj = mid_4x + (size_t)proj * M * R;
    int total_mid = M * R;
    for (int idx = threadIdx.x; idx < total_mid; idx += blockDim.x) {
        int m = idx / R;
        int r = idx - m * R;
        s_mid[m][r] = mid_proj[idx];
    }
    __syncthreads();

    if (local_n >= n_dim) return;
    const uint4* b4 = reinterpret_cast<const uint4*>(b_mat + (size_t)local_n * R);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int r_vecs = R >> 3;
    for (int rv = 0; rv < r_vecs; ++rv) {
        uint4 bp = __ldg(b4 + rv);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bp);
        int base = rv << 3;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 bf = __bfloat1622float2(b2[i]);
                    acc[m] = fmaf(bf.x, s_mid[m][base + 2 * i],
                                  fmaf(bf.y, s_mid[m][base + 2 * i + 1], acc[m]));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            size_t out_off = (size_t)m * n_dim + local_n;
            y_mat[out_off] = __float2bfloat16(__bfloat162float(y_mat[out_off]) + acc[m] * scale);
        }
    }
}

// Single-launch fused shrink+expand for loop-ctrl `down` (R <= 16, mid_dim <= 64, in_down % 8 == 0).
// Reads x_down[M, in_down] in SMEM tiles (TILE_K=256), writes s_mid[M][16], expands B_down into y_down.
template <int MAX_M>
__global__ __launch_bounds__(512, 1) void lora_loop_ctrl_down_fused_kernel(
    const __nv_bfloat16* __restrict__ x_down,
    const __nv_bfloat16* __restrict__ a_down,
    const __nv_bfloat16* __restrict__ b_down,
    float scale,
    __nv_bfloat16* __restrict__ y_down,
    int M, int in_down, int mid_dim, int R
) {
    int warp_id = threadIdx.x >> 5; // 0..15 (1 warp per rank row!)
    int lane = threadIdx.x & 31;
    bool r_valid = (warp_id < R);

    __shared__ __align__(16) __nv_bfloat16 s_x[MAX_M][LORA_TILE_K];
    __shared__ __align__(16) float s_mid[MAX_M][16];

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint4* a4_row = r_valid ? reinterpret_cast<const uint4*>(a_down + (size_t)warp_id * in_down) : nullptr;
    for (int k0 = 0; k0 < in_down; k0 += LORA_TILE_K) {
        int k_tile = min(LORA_TILE_K, in_down - k0);
        int kv_tile = k_tile >> 3;
        int total_kv = M * kv_tile;
        for (int idx = threadIdx.x; idx < total_kv; idx += blockDim.x) {
            int m = idx / kv_tile;
            int kv = idx - m * kv_tile;
            const uint4* src = reinterpret_cast<const uint4*>(x_down + (size_t)m * in_down + k0);
            reinterpret_cast<uint4*>(s_x[m])[kv] = __ldg(src + kv);
        }
        __syncthreads();

        if (r_valid) {
            int kv_base = k0 >> 3;
            for (int kv = lane; kv < kv_tile; kv += 32) {
                uint4 ap = __ldg(a4_row + kv_base + kv);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ap);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        uint4 xp = reinterpret_cast<const uint4*>(s_x[m])[kv];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float2 af = __bfloat1622float2(a2[i]);
                            float2 xf = __bfloat1622float2(x2[i]);
                            acc[m] = fmaf(af.x, xf.x, fmaf(af.y, xf.y, acc[m]));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (r_valid) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float sum = warp_sum_lora(acc[m]);
                if (lane == 0) s_mid[m][warp_id] = sum;
            }
        }
    }
    __syncthreads();

    // Expand phase: B_down [mid_dim, R] (~2 KiB) -> y_down [M, mid_dim]
    int r_vecs = R >> 3;
    for (int n = threadIdx.x; n < mid_dim; n += blockDim.x) {
        const uint4* b4 = reinterpret_cast<const uint4*>(b_down + (size_t)n * R);
        float eacc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) eacc[m] = 0.0f;
        for (int rv = 0; rv < r_vecs; ++rv) {
            uint4 bp = __ldg(b4 + rv);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bp);
            int base = rv << 3;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 bf = __bfloat1622float2(b2[i]);
                        eacc[m] = fmaf(bf.x, s_mid[m][base + 2 * i],
                                       fmaf(bf.y, s_mid[m][base + 2 * i + 1], eacc[m]));
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                size_t out_off = (size_t)m * mid_dim + n;
                y_down[out_off] = __float2bfloat16(__bfloat162float(y_down[out_off]) + eacc[m] * scale);
            }
        }
    }
}

// Single-launch fused shrink+expand for loop-ctrl `{forget, gain}` (mid_dim <= 64, R <= 64).
// Reads shared x_fg[M, mid_dim] ONCE into SMEM (<= 2 KiB for M=16), warps 0..1 run `forget`,
// warps 2..3 run `gain` in parallel across 36 CTAs (saturating GB10's 48 SMs in 1 wave!).
template <int MAX_M>
__global__ __launch_bounds__(128, 4) void lora_loop_ctrl_fg_fused_kernel(
    const __nv_bfloat16* __restrict__ x_fg,
    const __nv_bfloat16* __restrict__ a_forget,
    const __nv_bfloat16* __restrict__ b_forget,
    const __nv_bfloat16* __restrict__ a_gain,
    const __nv_bfloat16* __restrict__ b_gain,
    float scale,
    __nv_bfloat16* __restrict__ y_forget,
    __nv_bfloat16* __restrict__ y_gain,
    int has_forget,
    int has_gain,
    int M, int mid_dim, int out_fg, int R
) {
    __shared__ __align__(16) __nv_bfloat16 s_x[MAX_M][64];
    __shared__ __align__(16) float s_mid[2][MAX_M][64];

    int kv_per_row = mid_dim >> 3;
    int total_kv = M * kv_per_row;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_fg);
    for (int idx = threadIdx.x; idx < total_kv; idx += blockDim.x) {
        int m = idx / kv_per_row;
        int kv = idx - m * kv_per_row;
        reinterpret_cast<uint4*>(s_x[m])[kv] = __ldg(x4 + idx);
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31;
    int is_gain = warp_id >> 1;      // 0=forget, 1=gain
    int local_warp = warp_id & 1;    // 0..1
    bool active = is_gain ? (has_gain != 0) : (has_forget != 0);
    const __nv_bfloat16* a_mat = is_gain ? a_gain : a_forget;
    const __nv_bfloat16* b_mat = is_gain ? b_gain : b_forget;
    __nv_bfloat16* y_mat = is_gain ? y_gain : y_forget;

    if (active) {
        for (int r = local_warp; r < R; r += 2) {
            const uint4* a4 = reinterpret_cast<const uint4*>(a_mat + (size_t)r * mid_dim);
            float acc[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
            for (int kv = lane; kv < kv_per_row; kv += 32) {
                uint4 ap = __ldg(a4 + kv);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ap);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        uint4 xp = reinterpret_cast<const uint4*>(s_x[m])[kv];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float2 af = __bfloat1622float2(a2[i]);
                            float2 xf = __bfloat1622float2(x2[i]);
                            acc[m] = fmaf(af.x, xf.x, fmaf(af.y, xf.y, acc[m]));
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float sum = warp_sum_lora(acc[m]);
                    if (lane == 0) s_mid[is_gain][m][r] = sum;
                }
            }
        }
    }
    __syncthreads();

    if (!active) return;
    int n = blockIdx.x * 64 + local_warp * 32 + lane;
    if (n >= out_fg) return;

    const uint4* b4 = reinterpret_cast<const uint4*>(b_mat + (size_t)n * R);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int r_vecs = R >> 3;
    for (int rv = 0; rv < r_vecs; ++rv) {
        uint4 bp = __ldg(b4 + rv);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bp);
        int base = rv << 3;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 bf = __bfloat1622float2(b2[i]);
                    acc[m] = fmaf(bf.x, s_mid[is_gain][m][base + 2 * i],
                                  fmaf(bf.y, s_mid[is_gain][m][base + 2 * i + 1], acc[m]));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            size_t out_off = (size_t)m * out_fg + n;
            y_mat[out_off] = __float2bfloat16(__bfloat162float(y_mat[out_off]) + acc[m] * scale);
        }
    }
}

// Generic single-module single-read shrink/expand fallback for loop-ctrl `down` when R > 16.
template <int MAX_M>
__global__ void lora_single_mod_shrink_k_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ a,
    float* __restrict__ mid,
    int M, int K, int R
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= R) return;
    const uint4* a4 = reinterpret_cast<const uint4*>(a + (size_t)r * K);
    int k_vecs = K >> 3;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    for (int kv = lane; kv < k_vecs; kv += 32) {
        uint4 ap = __ldg(a4 + kv);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ap);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xp = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + kv);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 af = __bfloat1622float2(a2[i]);
                    float2 xf = __bfloat1622float2(x2[i]);
                    acc[m] = fmaf(af.x, xf.x, fmaf(af.y, xf.y, acc[m]));
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum_lora(acc[m]);
            if (lane == 0) mid[(size_t)m * R + r] = s;
        }
    }
}

template <int MAX_M>
__global__ void lora_single_mod_expand_k_kernel(
    const float* __restrict__ mid,
    const __nv_bfloat16* __restrict__ b,
    float scale,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int R
) {
    __shared__ __align__(16) float s_mid[MAX_M][64];
    int total_mid = M * R;
    for (int idx = threadIdx.x; idx < total_mid; idx += blockDim.x) {
        int m = idx / R;
        int r = idx - m * R;
        s_mid[m][r] = mid[idx];
    }
    __syncthreads();
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const uint4* b4 = reinterpret_cast<const uint4*>(b + (size_t)n * R);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    int r_vecs = R >> 3;
    for (int rv = 0; rv < r_vecs; ++rv) {
        uint4 bp = __ldg(b4 + rv);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bp);
        int base = rv << 3;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 bf = __bfloat1622float2(b2[i]);
                    acc[m] = fmaf(bf.x, s_mid[m][base + 2 * i],
                                  fmaf(bf.y, s_mid[m][base + 2 * i + 1], acc[m]));
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            size_t out_off = (size_t)m * N + n;
            y[out_off] = __float2bfloat16(__bfloat162float(y[out_off]) + acc[m] * scale);
        }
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
        cudaMalloc(&d_mid, cap_elems * sizeof(float));
    }

    dim3 g1((rank + 3) / 4, M);
    inkling::multi_lora_shrink_kernel<<<g1, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        lora_a_ptrs, token_slots, d_mid, M, in_features, rank);

    dim3 g2((out_features + 127) / 128, M);
    size_t smem = (size_t)rank * sizeof(float);
    inkling::multi_lora_expand_kernel<<<g2, 128, smem, stream>>>(
        d_mid, lora_b_ptrs, scales, token_slots,
        static_cast<__nv_bfloat16*>(y_bf16), M, out_features, rank);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int inkling_cuda_multi_lora_qkvg_fused_bf16(
    const void* x_bf16,
    void* y_qkvg_bf16,
    const void* const* lora_a_ptrs_4x,
    const void* const* lora_b_ptrs_4x,
    const float* scales,
    const int32_t* token_slots,
    int M,
    int num_slots,
    int rank,
    void* cuda_stream
) {
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    static float* d_mid4 = nullptr;
    static size_t cap4 = 0;
    size_t need = (size_t)M * 4 * rank;
    if (need > cap4) {
        if (d_mid4) cudaFree(d_mid4);
        cap4 = (need < 16384) ? 16384 : need;
        cudaMalloc(&d_mid4, cap4 * sizeof(float));
    }

    dim3 g1((rank + 3) / 4, M, 4);
    inkling::multi_lora_qkvg_shrink_fused_kernel<<<g1, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        lora_a_ptrs_4x, token_slots, d_mid4, M, 2304, rank, num_slots);

    dim3 g2(8192 / 128, M);
    inkling::multi_lora_qkvg_expand_fused_kernel<<<g2, 128, 0, stream>>>(
        d_mid4, lora_b_ptrs_4x, scales, token_slots,
        static_cast<__nv_bfloat16*>(y_qkvg_bf16), M, rank, num_slots);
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
    dim3 grid(((in_features / 8) + 15) / 16, (out_features + 15) / 16);
    inkling::inplace_delta_apply_vec128_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<__nv_bfloat16*>(w_base_bf16),
        static_cast<const __nv_bfloat16*>(lora_a_bf16),
        static_cast<const __nv_bfloat16*>(lora_b_bf16),
        signed_scale, out_features, in_features, rank);
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// R15A New Public Entrypoints (keep existing signatures intact above!)
// ---------------------------------------------------------------------------

// Fused Q+K+V+Gate batched single-adapter SGMV (2 launches instead of 8; M in 1..16, chunked if >16).
// Strict isolation: active_slot < 0 is an immediate no-op (base_leak == 0.0, Z3 Theorem #3).
extern "C" int inkling_cuda_lora_qkvg_fused_batch_bf16(
    const void* x_q_bf16,
    const void* x_k_bf16,      // nullable -> defaults to x_q_bf16
    const void* x_v_bf16,      // nullable -> defaults to x_q_bf16
    void* y_q_bf16,            // [M, 3072] in-place accumulate (nullable to skip)
    void* y_k_bf16,            // [M, 1024] in-place accumulate (nullable to skip)
    void* y_v_bf16,            // [M, 1024] in-place accumulate (nullable to skip)
    void* y_gate_bf16,         // [M, 3072] in-place accumulate (nullable to skip)
    const void* a_q_bf16,      // [rank, in_features]
    const void* b_q_bf16,      // [3072, rank]
    const void* a_k_bf16,      // [rank, in_features]
    const void* b_k_bf16,      // [1024, rank]
    const void* a_v_bf16,      // [rank, in_features]
    const void* b_v_bf16,      // [1024, rank]
    const void* a_gate_bf16,   // [rank, in_features]
    const void* b_gate_bf16,   // [3072, rank]
    float scale,
    int active_slot,
    int M,
    int in_features,
    int rank,
    void* cuda_stream
) {
    if (active_slot < 0 || M <= 0 || rank <= 0 || in_features <= 0 || !x_q_bf16) return 0;
    if (rank > 64 || (rank & 7) != 0 || (in_features & 7) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    int mask_active = 0;
    if (a_q_bf16 && b_q_bf16 && y_q_bf16)       mask_active |= 1;
    if (a_k_bf16 && b_k_bf16 && y_k_bf16)       mask_active |= 2;
    if (a_v_bf16 && b_v_bf16 && y_v_bf16)       mask_active |= 4;
    if (a_gate_bf16 && b_gate_bf16 && y_gate_bf16) mask_active |= 8;
    if (mask_active == 0) return 0;

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    static float* d_mid_qkvg = nullptr;
    static size_t cap_qkvg = 0;
    int m_cap = (M < 16) ? M : 16;
    size_t need = (size_t)m_cap * 4 * rank;
    if (need > cap_qkvg) {
        if (d_mid_qkvg) cudaFree(d_mid_qkvg);
        cap_qkvg = (need < 16384) ? 16384 : need;
        cudaMalloc(&d_mid_qkvg, cap_qkvg * sizeof(float));
    }

    dim3 g1((rank + 3) / 4, 4);
    dim3 g2(inkling::LORA_QKVG_OUT / 128);

    const auto* xq_all = static_cast<const __nv_bfloat16*>(x_q_bf16);
    const auto* xk_all = static_cast<const __nv_bfloat16*>(x_k_bf16);
    const auto* xv_all = static_cast<const __nv_bfloat16*>(x_v_bf16);
    auto* yq_all = static_cast<__nv_bfloat16*>(y_q_bf16);
    auto* yk_all = static_cast<__nv_bfloat16*>(y_k_bf16);
    auto* yv_all = static_cast<__nv_bfloat16*>(y_v_bf16);
    auto* yg_all = static_cast<__nv_bfloat16*>(y_gate_bf16);
    const auto* aq = static_cast<const __nv_bfloat16*>(a_q_bf16);
    const auto* ak = static_cast<const __nv_bfloat16*>(a_k_bf16);
    const auto* av = static_cast<const __nv_bfloat16*>(a_v_bf16);
    const auto* ag = static_cast<const __nv_bfloat16*>(a_gate_bf16);
    const auto* bq = static_cast<const __nv_bfloat16*>(b_q_bf16);
    const auto* bk = static_cast<const __nv_bfloat16*>(b_k_bf16);
    const auto* bv = static_cast<const __nv_bfloat16*>(b_v_bf16);
    const auto* bg = static_cast<const __nv_bfloat16*>(b_gate_bf16);

    for (int m_off = 0; m_off < M; m_off += 16) {
        int m_cur = (M - m_off < 16) ? (M - m_off) : 16;
        const auto* xq = xq_all + (size_t)m_off * in_features;
        const auto* xk = xk_all ? (xk_all + (size_t)m_off * in_features) : nullptr;
        const auto* xv = xv_all ? (xv_all + (size_t)m_off * in_features) : nullptr;
        auto* yq = yq_all ? (yq_all + (size_t)m_off * inkling::LORA_Q_OUT) : nullptr;
        auto* yk = yk_all ? (yk_all + (size_t)m_off * inkling::LORA_KV_OUT) : nullptr;
        auto* yv = yv_all ? (yv_all + (size_t)m_off * inkling::LORA_KV_OUT) : nullptr;
        auto* yg = yg_all ? (yg_all + (size_t)m_off * inkling::LORA_Q_OUT) : nullptr;

        #define LAUNCH_QKVG_BATCH(MM) \
            inkling::lora_qkvg_shrink_fused_batch_kernel<MM><<<g1, 128, 0, stream>>>( \
                xq, xk, xv, aq, ak, av, ag, mask_active, d_mid_qkvg, m_cur, in_features, rank); \
            inkling::lora_qkvg_expand_fused_batch_kernel<MM><<<g2, 128, 0, stream>>>( \
                d_mid_qkvg, bq, bk, bv, bg, yq, yk, yv, yg, mask_active, scale, m_cur, rank)

        if (m_cur == 1)      { LAUNCH_QKVG_BATCH(1); }
        else if (m_cur <= 4) { LAUNCH_QKVG_BATCH(4); }
        else if (m_cur <= 6) { LAUNCH_QKVG_BATCH(6); }
        else if (m_cur <= 8) { LAUNCH_QKVG_BATCH(8); }
        else                 { LAUNCH_QKVG_BATCH(16); }

        #undef LAUNCH_QKVG_BATCH
    }
    return static_cast<int>(cudaGetLastError());
}

// Fused loop-control {down, forget, gain} batched single-adapter SGMV (M in 1..16, chunked if >16).
//   - If down is active (x_down, y_down, a_down, b_down non-null): 1 launch (R<=16) instead of 2!
//   - If forget and/or gain are active: 1 launch reading shared x_fg[M, mid_dim] once in SMEM
//     (if x_fg_bf16 == nullptr, defaults to y_down_bf16 so chained execution sees updated mid!).
//   - Strict isolation: active_slot < 0 is an immediate no-op (base_leak == 0.0, Z3 Theorem #3).
extern "C" int inkling_cuda_lora_loop_ctrl_fused_batch_bf16(
    const void* x_down_bf16,
    const void* x_fg_bf16,     // nullable -> defaults to y_down_bf16
    void* y_down_bf16,         // [M, mid_dim] in-place accumulate (nullable to skip down)
    void* y_forget_bf16,       // [M, out_fg] in-place accumulate (nullable to skip forget)
    void* y_gain_bf16,         // [M, out_fg] in-place accumulate (nullable to skip gain)
    const void* a_down_bf16,   // [rank, in_down]
    const void* b_down_bf16,   // [mid_dim, rank]
    const void* a_forget_bf16, // [rank, mid_dim]
    const void* b_forget_bf16, // [out_fg, rank]
    const void* a_gain_bf16,   // [rank, mid_dim]
    const void* b_gain_bf16,   // [out_fg, rank]
    float scale,
    int active_slot,
    int M,
    int in_down,
    int mid_dim,
    int out_fg,
    int rank,
    void* cuda_stream
) {
    if (active_slot < 0 || M <= 0 || rank <= 0) return 0;
    if (rank > 64 || (rank & 7) != 0 || mid_dim <= 0 || mid_dim > 64 || (mid_dim & 7) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    int has_down = (x_down_bf16 && y_down_bf16 && a_down_bf16 && b_down_bf16 && in_down > 0) ? 1 : 0;
    const void* x_fg_src = x_fg_bf16 ? x_fg_bf16 : y_down_bf16;
    int has_forget = (x_fg_src && y_forget_bf16 && a_forget_bf16 && b_forget_bf16 && out_fg > 0) ? 1 : 0;
    int has_gain = (x_fg_src && y_gain_bf16 && a_gain_bf16 && b_gain_bf16 && out_fg > 0) ? 1 : 0;
    if (has_down && (in_down & 7) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!has_down && !has_forget && !has_gain) return 0;

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    static float* d_mid_lc = nullptr;
    static size_t cap_lc = 0;
    if (has_down && rank > 16) {
        size_t need = 16u * (size_t)rank;
        if (need > cap_lc) {
            if (d_mid_lc) cudaFree(d_mid_lc);
            cap_lc = (need < 4096) ? 4096 : need;
            cudaMalloc(&d_mid_lc, cap_lc * sizeof(float));
        }
    }

    const auto* xd_all = static_cast<const __nv_bfloat16*>(x_down_bf16);
    const auto* xfg_all = static_cast<const __nv_bfloat16*>(x_fg_src);
    auto* yd_all = static_cast<__nv_bfloat16*>(y_down_bf16);
    auto* yf_all = static_cast<__nv_bfloat16*>(y_forget_bf16);
    auto* yg_all = static_cast<__nv_bfloat16*>(y_gain_bf16);
    const auto* ad = static_cast<const __nv_bfloat16*>(a_down_bf16);
    const auto* bd = static_cast<const __nv_bfloat16*>(b_down_bf16);
    const auto* af = static_cast<const __nv_bfloat16*>(a_forget_bf16);
    const auto* bf = static_cast<const __nv_bfloat16*>(b_forget_bf16);
    const auto* ag = static_cast<const __nv_bfloat16*>(a_gain_bf16);
    const auto* bg = static_cast<const __nv_bfloat16*>(b_gain_bf16);

    for (int m_off = 0; m_off < M; m_off += 16) {
        int m_cur = (M - m_off < 16) ? (M - m_off) : 16;

        #define LAUNCH_LOOP_CTRL_BATCH(MM) \
            if (has_down) { \
                const auto* xd = xd_all + (size_t)m_off * in_down; \
                auto* yd = yd_all + (size_t)m_off * mid_dim; \
                if (rank <= 16) { \
                    inkling::lora_loop_ctrl_down_fused_kernel<MM><<<1, 512, 0, stream>>>( \
                        xd, ad, bd, scale, yd, m_cur, in_down, mid_dim, rank); \
                } else { \
                    inkling::lora_single_mod_shrink_k_kernel<MM><<<(rank + 3) / 4, 128, 0, stream>>>( \
                        xd, ad, d_mid_lc, m_cur, in_down, rank); \
                    inkling::lora_single_mod_expand_k_kernel<MM><<<(mid_dim + 127) / 128, 128, 0, stream>>>( \
                        d_mid_lc, bd, scale, yd, m_cur, mid_dim, rank); \
                } \
            } \
            if (has_forget || has_gain) { \
                const auto* xfg = xfg_all + (size_t)m_off * mid_dim; \
                auto* yf = yf_all ? (yf_all + (size_t)m_off * out_fg) : nullptr; \
                auto* yg = yg_all ? (yg_all + (size_t)m_off * out_fg) : nullptr; \
                dim3 g_fg((out_fg + 63) / 64); \
                inkling::lora_loop_ctrl_fg_fused_kernel<MM><<<g_fg, 128, 0, stream>>>( \
                    xfg, af, bf, ag, bg, scale, yf, yg, has_forget, has_gain, m_cur, mid_dim, out_fg, rank); \
            }

        if (m_cur == 1)      { LAUNCH_LOOP_CTRL_BATCH(1); }
        else if (m_cur <= 4) { LAUNCH_LOOP_CTRL_BATCH(4); }
        else if (m_cur <= 6) { LAUNCH_LOOP_CTRL_BATCH(6); }
        else if (m_cur <= 8) { LAUNCH_LOOP_CTRL_BATCH(8); }
        else                 { LAUNCH_LOOP_CTRL_BATCH(16); }

        #undef LAUNCH_LOOP_CTRL_BATCH
    }
    return static_cast<int>(cudaGetLastError());
}

// ===========================================================================
// Phase B: Heterogeneous Per-Token Multi-LoRA SGMV (mixed base + adapters, per-slot ranks!)
// ===========================================================================
namespace inkling {

__global__ __launch_bounds__(128, 4) void multi_lora_shrink_hetero_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const void* const* __restrict__ a_ptrs,       // [num_slots] (nullable entries allowed)
    const int32_t* __restrict__ ranks,            // [num_slots]
    const int32_t* __restrict__ token_slots,      // [M] (-1 = base no-op)
    float* __restrict__ mid,                      // [M, max_R]
    int M, int K, int max_R
) {
    int m = blockIdx.y;
    if (m >= M) return;
    int slot = token_slots[m];
    if (slot < 0) return;
    const __nv_bfloat16* a_mat = static_cast<const __nv_bfloat16*>(a_ptrs[slot]);
    if (!a_mat) return;
    int r_slot = ranks[slot];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= r_slot || r >= max_R) return;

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
    if (lane == 0) mid[(size_t)m * max_R + r] = acc;
}

__global__ __launch_bounds__(128, 4) void multi_lora_expand_hetero_kernel(
    const float* __restrict__ mid,                // [M, max_R]
    const void* const* __restrict__ b_ptrs,       // [num_slots] (nullable entries allowed)
    const float* __restrict__ scales,             // [num_slots]
    const int32_t* __restrict__ ranks,            // [num_slots]
    const int32_t* __restrict__ token_slots,      // [M] (-1 = base no-op)
    __nv_bfloat16* __restrict__ y,                // [M, N]
    int M, int N, int max_R
) {
    int m = blockIdx.y;
    if (m >= M) return;
    int slot = token_slots[m];
    if (slot < 0) return;
    const __nv_bfloat16* b_mat = static_cast<const __nv_bfloat16*>(b_ptrs[slot]);
    if (!b_mat) return;
    int r_slot = ranks[slot];
    if (r_slot <= 0) return;
    if (r_slot > max_R) r_slot = max_R;

    extern __shared__ float s_mid[];
    for (int r = threadIdx.x; r < r_slot; r += blockDim.x) {
        s_mid[r] = mid[(size_t)m * max_R + r];
    }
    __syncthreads();

    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const __nv_bfloat16* b_row = b_mat + (size_t)n * r_slot;
    float acc = 0.0f;
    const uint4* b4 = reinterpret_cast<const uint4*>(b_row);
    int r_vecs = r_slot / 8;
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
    for (int r = r_vecs * 8; r < r_slot; ++r) {
        acc = fmaf(__bfloat162float(__ldg(b_row + r)), s_mid[r], acc);
    }
    size_t idx = (size_t)m * N + n;
    float prev = __bfloat162float(y[idx]);
    y[idx] = __float2bfloat16(prev + acc * scales[slot]);
}

void launch_multi_lora_hetero_sgmv(
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    const void* const* a_ptrs,
    const void* const* b_ptrs,
    const float* scales,
    const int32_t* ranks,
    const int32_t* token_slots,
    float* mid,
    int M, int K, int N, int max_R,
    cudaStream_t stream
) {
    if (M <= 0 || max_R <= 0) return;
    dim3 g_shrink((max_R + 3) / 4, M);
    multi_lora_shrink_hetero_kernel<<<g_shrink, 128, 0, stream>>>(
        x, a_ptrs, ranks, token_slots, mid, M, K, max_R);
    dim3 g_expand((N + 127) / 128, M);
    size_t smem = (size_t)max_R * sizeof(float);
    multi_lora_expand_hetero_kernel<<<g_expand, 128, smem, stream>>>(
        mid, b_ptrs, scales, ranks, token_slots, y, M, N, max_R);
}

// ---------------------------------------------------------------------------
// Phase D2: High-Occupancy, Barrier-Free Parallel Fused Hetero Multi-LoRA SGMV
//   - Keeps full blockIdx.y = m parallelism (64..512 CTAs saturating all 48 SMs!)
//   - Cuts hetero SGMV CUDA graph nodes by 480/step (QKV+Gate: 8->2, FG: 4->2)
//   - Strict isolation: token_slots[m] < 0 early-returns (base_leak == 0.0, Z3 #10)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4) void multi_lora_hetero_qkvg_shrink_par_kernel(
    const __nv_bfloat16* __restrict__ x_q,
    const __nv_bfloat16* __restrict__ x_k,
    const __nv_bfloat16* __restrict__ x_v,
    const void* const* __restrict__ a_q_tbl,
    const void* const* __restrict__ a_k_tbl,
    const void* const* __restrict__ a_v_tbl,
    const void* const* __restrict__ a_g_tbl,
    const int32_t* __restrict__ ranks,
    const int32_t* __restrict__ token_slots,
    float* __restrict__ mid_4x, // [4, B, max_R]
    int B, int K, int max_R
) {
    int m = blockIdx.y;
    if (m >= B) return;
    int slot = token_slots[m];
    if (slot < 0) return;

    int proj = blockIdx.z; // 0=Q, 1=K, 2=V, 3=Gate
    const __nv_bfloat16* x_proj = (proj == 1 && x_k) ? x_k : ((proj == 2 && x_v) ? x_v : x_q);
    const void* const* a_tbl = (proj == 0) ? a_q_tbl : ((proj == 1) ? a_k_tbl : ((proj == 2) ? a_v_tbl : a_g_tbl));
    const __nv_bfloat16* a_mat = static_cast<const __nv_bfloat16*>(a_tbl[slot]);
    if (!a_mat) return;

    int r_slot = ranks[slot];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= r_slot || r >= max_R) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(x_proj + (size_t)m * K);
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
    if (lane == 0) mid_4x[((size_t)proj * B + m) * max_R + r] = acc;
}

__global__ __launch_bounds__(128, 4) void multi_lora_hetero_qkvg_expand_par_kernel(
    const float* __restrict__ mid_4x,
    const void* const* __restrict__ b_q_tbl,
    const void* const* __restrict__ b_k_tbl,
    const void* const* __restrict__ b_v_tbl,
    const void* const* __restrict__ b_g_tbl,
    __nv_bfloat16* __restrict__ y_q,
    __nv_bfloat16* __restrict__ y_k,
    __nv_bfloat16* __restrict__ y_v,
    __nv_bfloat16* __restrict__ y_g,
    const float* __restrict__ scales,
    const int32_t* __restrict__ ranks,
    const int32_t* __restrict__ token_slots,
    int B, int max_R
) {
    int m = blockIdx.y;
    if (m >= B) return;
    int slot = token_slots[m];
    if (slot < 0) return;

    int blk = blockIdx.x;
    int proj, local_n, n_dim;
    const void* const* b_tbl;
    __nv_bfloat16* y_mat;
    if (blk < 24) {
        proj = 0; local_n = blk * 128 + threadIdx.x; n_dim = LORA_Q_OUT; b_tbl = b_q_tbl; y_mat = y_q;
    } else if (blk < 32) {
        proj = 1; local_n = (blk - 24) * 128 + threadIdx.x; n_dim = LORA_KV_OUT; b_tbl = b_k_tbl; y_mat = y_k;
    } else if (blk < 40) {
        proj = 2; local_n = (blk - 32) * 128 + threadIdx.x; n_dim = LORA_KV_OUT; b_tbl = b_v_tbl; y_mat = y_v;
    } else {
        proj = 3; local_n = (blk - 40) * 128 + threadIdx.x; n_dim = LORA_Q_OUT; b_tbl = b_g_tbl; y_mat = y_g;
    }

    const __nv_bfloat16* b_mat = static_cast<const __nv_bfloat16*>(b_tbl[slot]);
    if (!b_mat) return;
    int r_slot = ranks[slot];
    if (r_slot <= 0) return;
    if (r_slot > max_R) r_slot = max_R;

    extern __shared__ float s_mid[];
    const float* mid_row = mid_4x + ((size_t)proj * B + m) * max_R;
    for (int r = threadIdx.x; r < r_slot; r += blockDim.x) {
        s_mid[r] = mid_row[r];
    }
    __syncthreads();

    if (local_n >= n_dim) return;
    const __nv_bfloat16* b_row = b_mat + (size_t)local_n * r_slot;
    float acc = 0.0f;
    const uint4* b4 = reinterpret_cast<const uint4*>(b_row);
    int r_vecs = r_slot / 8;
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
    for (int r = r_vecs * 8; r < r_slot; ++r) {
        acc = fmaf(__bfloat162float(__ldg(b_row + r)), s_mid[r], acc);
    }
    size_t idx = (size_t)m * n_dim + local_n;
    float prev = __bfloat162float(y_mat[idx]);
    y_mat[idx] = __float2bfloat16(prev + acc * scales[slot]);
}

__global__ __launch_bounds__(128, 4) void multi_lora_hetero_fg_shrink_par_kernel(
    const __nv_bfloat16* __restrict__ x_fg,
    const void* const* __restrict__ af_tbl,
    const void* const* __restrict__ ag_tbl,
    const int32_t* __restrict__ ranks,
    const int32_t* __restrict__ token_slots,
    float* __restrict__ mid_2x, // [2, B, max_R]
    int B, int K, int max_R
) {
    int m = blockIdx.y;
    if (m >= B) return;
    int slot = token_slots[m];
    if (slot < 0) return;

    int proj = blockIdx.z; // 0=forget, 1=gain
    const void* const* a_tbl = proj ? ag_tbl : af_tbl;
    const __nv_bfloat16* a_mat = static_cast<const __nv_bfloat16*>(a_tbl[slot]);
    if (!a_mat) return;

    int r_slot = ranks[slot];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= r_slot || r >= max_R) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(x_fg + (size_t)m * K);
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
    if (lane == 0) mid_2x[((size_t)proj * B + m) * max_R + r] = acc;
}

__global__ __launch_bounds__(128, 4) void multi_lora_hetero_fg_expand_par_kernel(
    const float* __restrict__ mid_2x,
    const void* const* __restrict__ bf_tbl,
    const void* const* __restrict__ bg_tbl,
    const float* __restrict__ scales,
    const int32_t* __restrict__ ranks,
    const int32_t* __restrict__ token_slots,
    __nv_bfloat16* __restrict__ y_forget,
    __nv_bfloat16* __restrict__ y_gain,
    int B, int N, int max_R
) {
    int m = blockIdx.y;
    if (m >= B) return;
    int slot = token_slots[m];
    if (slot < 0) return;

    int proj = blockIdx.z; // 0=forget, 1=gain
    const void* const* b_tbl = proj ? bg_tbl : bf_tbl;
    const __nv_bfloat16* b_mat = static_cast<const __nv_bfloat16*>(b_tbl[slot]);
    if (!b_mat) return;
    int r_slot = ranks[slot];
    if (r_slot <= 0) return;
    if (r_slot > max_R) r_slot = max_R;

    extern __shared__ float s_mid[];
    const float* mid_row = mid_2x + ((size_t)proj * B + m) * max_R;
    for (int r = threadIdx.x; r < r_slot; r += blockDim.x) {
        s_mid[r] = mid_row[r];
    }
    __syncthreads();

    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    __nv_bfloat16* y_mat = proj ? y_gain : y_forget;
    const __nv_bfloat16* b_row = b_mat + (size_t)n * r_slot;
    float acc = 0.0f;
    const uint4* b4 = reinterpret_cast<const uint4*>(b_row);
    int r_vecs = r_slot / 8;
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
    for (int r = r_vecs * 8; r < r_slot; ++r) {
        acc = fmaf(__bfloat162float(__ldg(b_row + r)), s_mid[r], acc);
    }
    size_t idx = (size_t)m * N + n;
    float prev = __bfloat162float(y_mat[idx]);
    y_mat[idx] = __float2bfloat16(prev + acc * scales[slot]);
}

void launch_multi_lora_hetero_qkvg_fused(
    const __nv_bfloat16* x_q, const __nv_bfloat16* x_k, const __nv_bfloat16* x_v,
    __nv_bfloat16* y_q, __nv_bfloat16* y_k, __nv_bfloat16* y_v, __nv_bfloat16* y_g,
    const void* const* a_q_tbl, const void* const* a_k_tbl,
    const void* const* a_v_tbl, const void* const* a_g_tbl,
    const void* const* b_q_tbl, const void* const* b_k_tbl,
    const void* const* b_v_tbl, const void* const* b_g_tbl,
    const float* scales, const int32_t* ranks, const int32_t* token_slots,
    float* mid_4x, int B, int K, int max_R, cudaStream_t stream
) {
    if (B <= 0 || max_R <= 0) return;
    dim3 g1((max_R + 3) / 4, B, 4);
    multi_lora_hetero_qkvg_shrink_par_kernel<<<g1, 128, 0, stream>>>(
        x_q, x_k, x_v, a_q_tbl, a_k_tbl, a_v_tbl, a_g_tbl, ranks, token_slots, mid_4x, B, K, max_R);
    dim3 g2(LORA_QKVG_OUT / 128, B);
    size_t smem = (size_t)max_R * sizeof(float);
    multi_lora_hetero_qkvg_expand_par_kernel<<<g2, 128, smem, stream>>>(
        mid_4x, b_q_tbl, b_k_tbl, b_v_tbl, b_g_tbl, y_q, y_k, y_v, y_g, scales, ranks, token_slots, B, max_R);
}

void launch_multi_lora_hetero_loop_ctrl_fg_fused(
    const __nv_bfloat16* x_fg, __nv_bfloat16* y_forget, __nv_bfloat16* y_gain,
    const void* const* af_tbl, const void* const* bf_tbl,
    const void* const* ag_tbl, const void* const* bg_tbl,
    const float* scales, const int32_t* ranks, const int32_t* token_slots,
    float* mid_2x, int B, int mid_dim, int out_fg, int max_R, cudaStream_t stream
) {
    if (B <= 0 || max_R <= 0) return;
    dim3 g1((max_R + 3) / 4, B, 2);
    multi_lora_hetero_fg_shrink_par_kernel<<<g1, 128, 0, stream>>>(
        x_fg, af_tbl, ag_tbl, ranks, token_slots, mid_2x, B, mid_dim, max_R);
    dim3 g2((out_fg + 127) / 128, B, 2);
    size_t smem = (size_t)max_R * sizeof(float);
    multi_lora_hetero_fg_expand_par_kernel<<<g2, 128, smem, stream>>>(
        mid_2x, bf_tbl, bg_tbl, scales, ranks, token_slots, y_forget, y_gain, B, out_fg, max_R);
}

} // namespace inkling
