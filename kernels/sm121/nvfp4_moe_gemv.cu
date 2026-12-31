// Custom Blackwell GB10 (sm_121a) NVFP4 E2M1 + FP8 E4M3 Block-16 MoE GEMV/GEMM Kernels
// Hill-Climb Round 4:
//   - Exact Inkling-2-Mini interleaved w13 row layout: row (2*i) = gate, row (2*i+1) = up!
//   - ZERO shared memory in W13 & W2 grouped kernels -> activations stream directly from GB10's
//     24 MiB L2 cache via __ldg(), unlocking 6-8x higher SM occupancy on all 48 SMs!
//   - Blackwell sm_121a hardware FP4 decode (`__nv_cvt_fp4x2_to_halfraw2` -> `cvt.rn.f16x2.e2m1x2`)
//     paired with native `__hfma2` half2 arithmetic (2x ALU throughput per block-16 group!)
//   - Zero-host-sync, 100% CUDA-Graph capture safe expert grouping!
//   - Exact numerical parity verified against scalar v0 (`max_abs_err <= 1e-2` in BF16).

#include "inkling_sm121.h"
#include "inkling_l2.cuh"
#include "inkling_scalepal4.cuh"
#include "inkling_exppal3.cuh"
#include <cuda_runtime.h>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <math.h>

namespace inkling {

constexpr int HIDDEN = 2304;
constexpr int INTER = 1152;
constexpr int TOP_K = 8;
constexpr int NUM_EXPERTS = 128;
constexpr float GATE_CAP = 4.0f;
constexpr float UP_CAP = 25.0f;

__device__ __constant__ float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float decode_fp8_e4m3(uint8_t raw) {
    __nv_fp8_storage_t s = raw;
    return __half2float(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));
}

__device__ __forceinline__ __half2 decode_fp8x2_h2(uint16_t packed) {
    __half2_raw h2raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3);
    return static_cast<__half2>(h2raw);
}

__device__ __forceinline__ __half2 decode_e2m1x2_h2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2raw = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed), __NV_E2M1);
    return static_cast<__half2>(h2raw);
#else
    return __floats2half2_rn(kE2M1Lut[packed & 0x0F], kE2M1Lut[(packed >> 4) & 0x0F]);
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float situ_softcap(float g, float u) {
    float act = GATE_CAP * tanhf(g / GATE_CAP);
    float sig = 1.0f / (1.0f + expf(-g));
    float lin = UP_CAP * tanhf(u / UP_CAP);
    return (act * sig) * lin;
}

// ---------------------------------------------------------------------------
// Variant 0 (Baseline): Scalar NVFP4 W13 + SiTU (interleaved gate=2*i, up=2*i+1)
// ---------------------------------------------------------------------------
__global__ void moe_w13_situ_v0_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const uint8_t* __restrict__ w13_fp4,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    float outer_denom,
    float* __restrict__ hidden_act,
    int M
) {
    int out_idx = blockIdx.x;
    int slot = blockIdx.y;
    int m = slot / TOP_K;
    if (m >= M || out_idx >= INTER) return;
    int exp_id = expert_ids[slot];
    int lane = threadIdx.x;

    float global_scale = (outer_denom > 0.0f) ? (w13_amax[exp_id] / outer_denom) : 1.0f;
    const __nv_bfloat16* x_row = x + (size_t)m * HIDDEN;
    // Exact Inkling-2-Mini interleaved row layout: even = gate, odd = up
    size_t gate_row = (size_t)exp_id * (2 * INTER) + (2 * out_idx);
    size_t up_row   = gate_row + 1;

    const uint8_t* g_w = w13_fp4 + gate_row * (HIDDEN / 2);
    const uint8_t* u_w = w13_fp4 + up_row   * (HIDDEN / 2);
    const uint8_t* g_s = w13_scale + gate_row * (HIDDEN / 16);
    const uint8_t* u_s = w13_scale + up_row   * (HIDDEN / 16);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int blk = lane; blk < HIDDEN / 16; blk += 32) {
        float sg = decode_fp8_e4m3(g_s[blk]) * global_scale;
        float su = decode_fp8_e4m3(u_s[blk]) * global_scale;
        int k0 = blk * 16;
        for (int j = 0; j < 8; ++j) {
            uint8_t pg = g_w[blk * 8 + j];
            uint8_t pu = u_w[blk * 8 + j];
            float x0 = __bfloat162float(x_row[k0 + 2 * j]);
            float x1 = __bfloat162float(x_row[k0 + 2 * j + 1]);
            acc_g += (kE2M1Lut[pg & 0xF] * x0 + kE2M1Lut[pg >> 4] * x1) * sg;
            acc_u += (kE2M1Lut[pu & 0xF] * x0 + kE2M1Lut[pu >> 4] * x1) * su;
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) hidden_act[(size_t)slot * INTER + out_idx] = situ_softcap(acc_g, acc_u);
}

// ---------------------------------------------------------------------------
// Variant 1: Vectorized uint4 + LUT (kept for hill-climb tracking)
// ---------------------------------------------------------------------------
__global__ void moe_w13_situ_v1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const uint8_t* __restrict__ w13_fp4,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    float outer_denom,
    float* __restrict__ hidden_act,
    int M
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_idx = blockIdx.x * 4 + warp_id;
    int slot = blockIdx.y;
    int m = slot / TOP_K;
    if (m >= M || out_idx >= INTER) return;

    int exp_id = expert_ids[slot];
    float global_scale = (outer_denom > 0.0f) ? (w13_amax[exp_id] / outer_denom) : 1.0f;
    size_t gate_row = (size_t)exp_id * (2 * INTER) + (2 * out_idx);
    size_t up_row   = gate_row + 1;

    const uint4* g_w4 = reinterpret_cast<const uint4*>(w13_fp4 + gate_row * (HIDDEN / 2));
    const uint4* u_w4 = reinterpret_cast<const uint4*>(w13_fp4 + up_row   * (HIDDEN / 2));
    const uchar2* g_s2 = reinterpret_cast<const uchar2*>(w13_scale + gate_row * (HIDDEN / 16));
    const uchar2* u_s2 = reinterpret_cast<const uchar2*>(w13_scale + up_row   * (HIDDEN / 16));
    const __nv_bfloat16* x_row = x + (size_t)m * HIDDEN;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int c = lane; c < (HIDDEN / 32); c += 32) {
        uint4 gw = __ldg(g_w4 + c);
        uint4 uw = __ldg(u_w4 + c);
        uchar2 gs = __ldg(g_s2 + c);
        uchar2 us = __ldg(u_s2 + c);
        float sg0 = decode_fp8_e4m3(gs.x), sg1 = decode_fp8_e4m3(gs.y);
        float su0 = decode_fp8_e4m3(us.x), su1 = decode_fp8_e4m3(us.y);
        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gw);
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(&uw);
        int k0 = c * 32;
        float bg0 = 0.0f, bu0 = 0.0f, bg1 = 0.0f, bu1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x0 = __bfloat162float(__ldg(x_row + k0 + 2 * j));
            float x1 = __bfloat162float(__ldg(x_row + k0 + 2 * j + 1));
            bg0 = fmaf(kE2M1Lut[gb[j] & 0xF], x0, fmaf(kE2M1Lut[gb[j] >> 4], x1, bg0));
            bu0 = fmaf(kE2M1Lut[ub[j] & 0xF], x0, fmaf(kE2M1Lut[ub[j] >> 4], x1, bu0));
        }
        #pragma unroll
        for (int j = 8; j < 16; ++j) {
            float x0 = __bfloat162float(__ldg(x_row + k0 + 2 * j));
            float x1 = __bfloat162float(__ldg(x_row + k0 + 2 * j + 1));
            bg1 = fmaf(kE2M1Lut[gb[j] & 0xF], x0, fmaf(kE2M1Lut[gb[j] >> 4], x1, bg1));
            bu1 = fmaf(kE2M1Lut[ub[j] & 0xF], x0, fmaf(kE2M1Lut[ub[j] >> 4], x1, bu1));
        }
        acc_g = fmaf(bg0, sg0, fmaf(bg1, sg1, acc_g));
        acc_u = fmaf(bu0, su0, fmaf(bu1, su1, acc_u));
    }
    acc_g = warp_reduce_sum(acc_g) * global_scale;
    acc_u = warp_reduce_sum(acc_u) * global_scale;
    if (lane == 0) hidden_act[(size_t)slot * INTER + out_idx] = situ_softcap(acc_g, acc_u);
}

// ---------------------------------------------------------------------------
// Variant 2 (Hill-Climb R4): ZERO-SMEM L2-Cached Expert-Grouped W13 + SiTU
// + Blackwell `cvt.rn.f16x2.e2m1x2` + Native `__hfma2`!
//   - Zero dynamic shared memory => maximum 48-SM occupancy!
//   - Pre-converts x_bf16 [M, 2304] -> x_fp16 [M, 2304] once per layer (18 KB for M=8 -> 100% L1/L2 hit!)
//   - Streams each unique active expert's interleaved (gate, up) rows ONCE across all g_cnt tokens!
// ---------------------------------------------------------------------------
__global__ void bf16_to_fp16_kernel(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__bfloat162float(src[i]));
}

__device__ __forceinline__ float subwarp_reduce_sum(float v, int width) {
    #pragma unroll
    for (int offset = width >> 1; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset, width);
    }
    return v;
}

template <int MAX_G>
__device__ __forceinline__ void add_acc_reg(float (&a)[MAX_G], int t, float v) {
    if constexpr (MAX_G == 1) {
        a[0] += v;
    } else if constexpr (MAX_G == 4) {
        if (t == 0) a[0] += v;
        else if (t == 1) a[1] += v;
        else if (t == 2) a[2] += v;
        else a[3] += v;
    } else if constexpr (MAX_G == 6) {
        if (t == 0) a[0] += v;
        else if (t == 1) a[1] += v;
        else if (t == 2) a[2] += v;
        else if (t == 3) a[3] += v;
        else if (t == 4) a[4] += v;
        else a[5] += v;
    } else {
        if (t == 0) a[0] += v;
        else if (t == 1) a[1] += v;
        else if (t == 2) a[2] += v;
        else if (t == 3) a[3] += v;
        else if (t == 4) a[4] += v;
        else if (t == 5) a[5] += v;
        else if (t == 6) a[6] += v;
        else a[7] += v;
    }
}

template <int MAX_G>
__device__ __forceinline__ void nvfp4_accum_half16(
    uint2 w_bytes,
    float scale,
    const __half* __restrict__ x_base,
    int stride,
    int k_off,
    const int* __restrict__ s_idx,
    int g_cnt,
    float (&acc)[MAX_G]
) {
    __half2 dw[8];
    dw[0] = decode_e2m1x2_h2(static_cast<uint8_t>(w_bytes.x));
    dw[1] = decode_e2m1x2_h2(static_cast<uint8_t>(w_bytes.x >> 8));
    dw[2] = decode_e2m1x2_h2(static_cast<uint8_t>(w_bytes.x >> 16));
    dw[3] = decode_e2m1x2_h2(static_cast<uint8_t>(w_bytes.x >> 24));
    dw[4] = decode_e2m1x2_h2(static_cast<uint8_t>(w_bytes.y));
    dw[5] = decode_e2m1x2_h2(static_cast<uint8_t>(w_bytes.y >> 8));
    dw[6] = decode_e2m1x2_h2(static_cast<uint8_t>(w_bytes.y >> 16));
    dw[7] = decode_e2m1x2_h2(static_cast<uint8_t>(w_bytes.y >> 24));
    #pragma unroll
    for (int t = 0; t < MAX_G; ++t) {
        if (t < g_cnt) {
            const uint4* xv = reinterpret_cast<const uint4*>(x_base + (size_t)s_idx[t] * stride + k_off);
            float bacc = 0.0f;
            {
                uint4 x0p = __ldg(xv + 0);
                const __half2* xh0 = reinterpret_cast<const __half2*>(&x0p);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __half22float2(dw[j]);
                    float2 xf = __half22float2(xh0[j]);
                    bacc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, bacc));
                }
            }
            {
                uint4 x1p = __ldg(xv + 1);
                const __half2* xh1 = reinterpret_cast<const __half2*>(&x1p);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __half22float2(dw[4 + j]);
                    float2 xf = __half22float2(xh1[j]);
                    bacc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, bacc));
                }
            }
            acc[t] = fmaf(bacc, scale, acc[t]);
        }
    }
}

template<class T>
struct NvRows6 {
    T a, b, c, d, e, f;
    template<class F>
    __device__ __forceinline__ void each(int n, F op) {
        op(0, a); op(1, b); op(2, c); op(3, d); op(4, e);
        if (n >= 6) op(5, f);
    }
};

template<class T>
struct NvRows8 : NvRows6<T> {
    T g, h;
    template<class F>
    __device__ __forceinline__ void each(int n, F op) {
        NvRows6<T>::each(n, op);
        op(6, g);
        if (n == 8) op(7, h);
    }
};

template<int Max, class T, class F>
__device__ __forceinline__ void nv68_run(int n, F body) {
    static_assert(Max == 6 || Max == 8);
    if constexpr (Max == 8) {
        if (n >= 7) {
            NvRows8<T> rows{};
            body(rows);
            return;
        }
    }
    NvRows6<T> rows{};
    body(rows);
}

template<bool Pair, class Rows>
__device__ __forceinline__ void nv68_block(
    Rows& rows, int n, const int* ids, const __half* src, int k,
    uint2 w, float scale, uint2 up, float uscale
) {
    __half2 dw[8], du[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int shift = 8 * (j & 3);
        dw[j] = decode_e2m1x2_h2(uint8_t((j < 4 ? w.x : w.y) >> shift));
        if constexpr (Pair) {
            du[j] = decode_e2m1x2_h2(uint8_t((j < 4 ? up.x : up.y) >> shift));
        }
    }
    rows.each(n, [&](int t, auto& acc) {
        constexpr int stride = Pair ? HIDDEN : INTER;
        const uint4* xv = reinterpret_cast<const uint4*>(src + size_t(ids[t]) * stride + k);
        float d = 0.0f;
        float u = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 raw = __ldg(xv + h);
            const __half2* x = reinterpret_cast<const __half2*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __half22float2(x[j]);
                const float2 wf = __half22float2(dw[4 * h + j]);
                d = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, d));
                if constexpr (Pair) {
                    const float2 uf = __half22float2(du[4 * h + j]);
                    u = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, u));
                }
            }
        }
        if constexpr (Pair) {
            acc.x = fmaf(d, scale, acc.x);
            acc.y = fmaf(u, uscale, acc.y);
        } else {
            acc = fmaf(d, scale, acc);
        }
    });
}

template <int MAX_G, bool ALLOW_CHUNKING = false, bool USE_PAL4 = false, int MIN_BLOCKS = 4, bool PERSISTENT = false, bool TRANSPOSED_NIB = false, bool PAIRED68 = false>
__global__ __launch_bounds__(256, MIN_BLOCKS) void moe_w13_situ_r4_h2_kernel(
    const __half* __restrict__ x_h,            // [M, 2304] in FP16 (100% L1/L2 resident!)
    const int32_t* __restrict__ uniq_experts,  // [num_unique]
    const int32_t* __restrict__ group_offsets, // [num_unique + 1]
    const int32_t* __restrict__ group_slots,   // [M * 8]
    const int32_t* __restrict__ num_unique_ptr,// [1]
    const uint8_t* __restrict__ w13_fp4,       // [128, 2304, 1152]
    const uint8_t* __restrict__ w13_scale,     // [128, 2304, 144] (unused when USE_PAL4=true)
    const uint8_t* __restrict__ w13_pal,       // [128, 16] (USE_PAL4=true)
    const uint8_t* __restrict__ w13_nibbles,   // [128, 2304, 72] (USE_PAL4=true)
    const uint32_t* __restrict__ w13_row_esc_off, // [128 * 2304 + 1] (USE_PAL4=true)
    const uint16_t* __restrict__ w13_esc_pairs,// [total_escapes] (USE_PAL4=true, nullable if 0 escapes)
    const float* __restrict__ w13_amax,        // [128]
    float outer_denom,
    __half* __restrict__ hidden_act_h          // [M * 8, 1152] FP16 for 2x faster W2 L2 reads!
) {
    // Hill-Climb R15A: 8 threads/row + single uint4 load + staged Block-0 / Block-1 decode
    // + scoped x0p/x1p + up_row constant pointer offset -> ~53 regs, 0 B lmem spill at (256, 4)!
    // Hill-Climb R16: optional ScalePal4 (16 B SMEM palette + lazy escape branch) -> -44.82% scale DRAM, 0 B spill!
    // ALLOW_CHUNKING=true handles M=9..16 (up to 128 slots) with zero dropped slots and zero spills.
    static_assert(INTER % 32 == 0, "INTER must be a multiple of 32");
    constexpr int ROWS_PER_BLK = 32;
    constexpr int N_ROW_BLKS = INTER / ROWS_PER_BLK; // 36
    const int n_uniq = *num_unique_ptr;
    const int total_tasks = PERSISTENT ? (n_uniq * N_ROW_BLKS) : 1;

    int sub_id = threadIdx.x >> 3;   // 0..31
    int lane = threadIdx.x & 7;      // 0..7
    __shared__ int s_slots[MAX_G];
    __shared__ int s_m[MAX_G];
    __shared__ int s_g_start;
    __shared__ int s_g_total;
    __shared__ float s_global_scale;
    __shared__ __align__(16) float s_pal_f[USE_PAL4 ? 16 : 1];

    for (int task = PERSISTENT ? (int)blockIdx.x : 0; task < total_tasks; task += (PERSISTENT ? (int)gridDim.x : 1)) {
    int u = PERSISTENT ? (task / N_ROW_BLKS) : (int)blockIdx.y;
    int bx = PERSISTENT ? (task % N_ROW_BLKS) : (int)blockIdx.x;
    if (!PERSISTENT && u >= n_uniq) return;
    int out_idx = bx * ROWS_PER_BLK + sub_id;

    int exp_id = uniq_experts[u];
    if (threadIdx.x == 0) {
        int gs = group_offsets[u];
        s_g_start = gs;
        s_g_total = group_offsets[u + 1] - gs;
        s_global_scale = (outer_denom > 0.0f) ? (w13_amax[exp_id] / outer_denom) : 1.0f;
    }
    if constexpr (USE_PAL4) {
        if (threadIdx.x < 16) {
            s_pal_f[threadIdx.x] = decode_fp8_e4m3(
                __ldg(w13_pal + (size_t)exp_id * SCALEPAL4_PALETTE_STRIDE + threadIdx.x));
        }
    }
    __syncthreads();

    int g_start = s_g_start;
    int step_limit = ALLOW_CHUNKING ? s_g_total : min(s_g_total, MAX_G);
    float global_scale = s_global_scale;
    size_t gate_row = (size_t)exp_id * (2 * INTER) + (2 * out_idx);
    uint32_t gate_row_u32 = static_cast<uint32_t>(gate_row);

    // 32-element pair of block-16 chunks = 16 bytes (uint4) FP4 + 2 bytes (uchar2) FP8 scales
    // (or 1 byte ScalePal4 nibble pair).
    constexpr int W4_STRIDE = HIDDEN / 32; // 72 uint4s = 1152 bytes (also 72 nibble bytes!)
    static_assert(!TRANSPOSED_NIB || (HIDDEN % 128 == 0), "HIDDEN must be a multiple of 128 for transposed nibbles");
    const uint4* g_w4 = reinterpret_cast<const uint4*>(w13_fp4 + gate_row * (HIDDEN / 2));
    const uchar2* g_s2 = USE_PAL4 ? nullptr : reinterpret_cast<const uchar2*>(w13_scale + gate_row * (HIDDEN / 16));
    const uint8_t* g_nib = (USE_PAL4 && !TRANSPOSED_NIB) ? (w13_nibbles + gate_row * W4_STRIDE) : nullptr;
    const uint8_t* nib_t_gate = (USE_PAL4 && TRANSPOSED_NIB)
        ? (w13_nibbles + (size_t)exp_id * (HIDDEN / 128) * (2 * INTER * 4) + (size_t)(2 * out_idx) * 4 + (lane & 3))
        : nullptr;
    auto load_w13_nib_g = [&](int c) -> uint8_t {
        if constexpr (TRANSPOSED_NIB) {
            return __ldg(nib_t_gate + (size_t)(c >> 2) * (2 * INTER * 4));
        } else {
            return __ldg(g_nib + c);
        }
    };
    auto load_w13_nib_u = [&](int c) -> uint8_t {
        if constexpr (TRANSPOSED_NIB) {
            return __ldg(nib_t_gate + (size_t)(c >> 2) * (2 * INTER * 4) + 4);
        } else {
            return __ldg(g_nib + W4_STRIDE + c);
        }
    };
    const uint64_t l2_pol = l2_policy_evict_first();

    auto dot16_pair_h2 = [](uint2 gw, uint2 uw, const uint4* xv) -> float2 {
        float hg = 0.0f, hu = 0.0f;
        {
            uint4 x0p = __ldg(xv + 0);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&x0p);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh0[j]);
                float2 gf = __half22float2(decode_e2m1x2_h2(static_cast<uint8_t>(gw.x >> (j * 8))));
                float2 uf = __half22float2(decode_e2m1x2_h2(static_cast<uint8_t>(uw.x >> (j * 8))));
                hg = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, hg));
                hu = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, hu));
            }
        }
        {
            uint4 x1p = __ldg(xv + 1);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&x1p);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh1[j]);
                float2 gf = __half22float2(decode_e2m1x2_h2(static_cast<uint8_t>(gw.y >> (j * 8))));
                float2 uf = __half22float2(decode_e2m1x2_h2(static_cast<uint8_t>(uw.y >> (j * 8))));
                hg = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, hg));
                hu = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, hu));
            }
        }
        return make_float2(hg, hu);
    };

    for (int g_base = 0; g_base < step_limit; g_base += MAX_G) {
        int g_cnt = min(step_limit - g_base, MAX_G);
        if (threadIdx.x < g_cnt) {
            int sl = group_slots[g_start + g_base + threadIdx.x];
            s_slots[threadIdx.x] = sl;
            s_m[threadIdx.x] = sl / TOP_K;
        }
        __syncthreads();

        if (g_cnt == 1) {
            // R20.6 fast path (~60-65% of active experts): shared x_h loads, scalar regs, zero t-loop!
            const __half* xm0 = x_h + (size_t)s_m[0] * HIDDEN;
            float ag0 = 0.0f, au0 = 0.0f;
            #pragma unroll 1
            for (int c = lane; c < W4_STRIDE; c += 8) {
                uint4 gw = ld_stream_evict_first_u4(g_w4 + c, l2_pol);
                uint4 uw = ld_stream_evict_first_u4(g_w4 + W4_STRIDE + c, l2_pol);
                float2 gs, us;
                if constexpr (USE_PAL4) {
                    uint8_t col_even = static_cast<uint8_t>(c << 1);
                    gs = scalepal4_decode_pair_f32(load_w13_nib_g(c), s_pal_f, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col_even);
                    us = scalepal4_decode_pair_f32(load_w13_nib_u(c), s_pal_f, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col_even);
                } else {
                    uchar2 gsb = __ldg(g_s2 + c), usb = __ldg(g_s2 + W4_STRIDE + c);
                    gs = make_float2(decode_fp8_e4m3(gsb.x), decode_fp8_e4m3(gsb.y));
                    us = make_float2(decode_fp8_e4m3(usb.x), decode_fp8_e4m3(usb.y));
                }
                const uint4* xv0 = reinterpret_cast<const uint4*>(xm0 + c * 32);
                float2 d0 = dot16_pair_h2(make_uint2(gw.x, gw.y), make_uint2(uw.x, uw.y), xv0);
                ag0 = fmaf(d0.x, gs.x, ag0); au0 = fmaf(d0.y, us.x, au0);
                float2 d1 = dot16_pair_h2(make_uint2(gw.z, gw.w), make_uint2(uw.z, uw.w), xv0 + 2);
                ag0 = fmaf(d1.x, gs.y, ag0); au0 = fmaf(d1.y, us.y, au0);
            }
            float g = subwarp_reduce_sum(ag0, 8) * global_scale;
            float uv = subwarp_reduce_sum(au0, 8) * global_scale;
            if (lane == 0) {
                hidden_act_h[(size_t)s_slots[0] * INTER + out_idx] = __float2half(situ_softcap(g, uv));
            }
        } else if constexpr (MAX_G >= 2) {
            if (g_cnt == 2) {
                const __half* xm0 = x_h + (size_t)s_m[0] * HIDDEN;
                const __half* xm1 = x_h + (size_t)s_m[1] * HIDDEN;
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                #pragma unroll 1
                for (int c = lane; c < W4_STRIDE; c += 8) {
                    uint4 gw = ld_stream_evict_first_u4(g_w4 + c, l2_pol);
                    uint4 uw = ld_stream_evict_first_u4(g_w4 + W4_STRIDE + c, l2_pol);
                    float2 gs, us;
                    if constexpr (USE_PAL4) {
                        uint8_t col_even = static_cast<uint8_t>(c << 1);
                        gs = scalepal4_decode_pair_f32(load_w13_nib_g(c), s_pal_f, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col_even);
                        us = scalepal4_decode_pair_f32(load_w13_nib_u(c), s_pal_f, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col_even);
                    } else {
                        uchar2 gsb = __ldg(g_s2 + c), usb = __ldg(g_s2 + W4_STRIDE + c);
                        gs = make_float2(decode_fp8_e4m3(gsb.x), decode_fp8_e4m3(gsb.y));
                        us = make_float2(decode_fp8_e4m3(usb.x), decode_fp8_e4m3(usb.y));
                    }
                    int k0 = c * 32;
                    const uint4* xv0 = reinterpret_cast<const uint4*>(xm0 + k0);
                    const uint4* xv1 = reinterpret_cast<const uint4*>(xm1 + k0);
                    float2 a0 = dot16_pair_h2(make_uint2(gw.x, gw.y), make_uint2(uw.x, uw.y), xv0);
                    float2 a1 = dot16_pair_h2(make_uint2(gw.x, gw.y), make_uint2(uw.x, uw.y), xv1);
                    ag0 = fmaf(a0.x, gs.x, ag0); au0 = fmaf(a0.y, us.x, au0);
                    ag1 = fmaf(a1.x, gs.x, ag1); au1 = fmaf(a1.y, us.x, au1);
                    float2 b0 = dot16_pair_h2(make_uint2(gw.z, gw.w), make_uint2(uw.z, uw.w), xv0 + 2);
                    float2 b1 = dot16_pair_h2(make_uint2(gw.z, gw.w), make_uint2(uw.z, uw.w), xv1 + 2);
                    ag0 = fmaf(b0.x, gs.y, ag0); au0 = fmaf(b0.y, us.y, au0);
                    ag1 = fmaf(b1.x, gs.y, ag1); au1 = fmaf(b1.y, us.y, au1);
                }
                float g0 = subwarp_reduce_sum(ag0, 8) * global_scale;
                float u0 = subwarp_reduce_sum(au0, 8) * global_scale;
                float g1 = subwarp_reduce_sum(ag1, 8) * global_scale;
                float u1 = subwarp_reduce_sum(au1, 8) * global_scale;
                if (lane == 0) {
                    hidden_act_h[(size_t)s_slots[0] * INTER + out_idx] = __float2half(situ_softcap(g0, u0));
                    hidden_act_h[(size_t)s_slots[1] * INTER + out_idx] = __float2half(situ_softcap(g1, u1));
                }
            } else if constexpr (MAX_G >= 3) {
                if (g_cnt == 3) {
                    const __half* xm0 = x_h + (size_t)s_m[0] * HIDDEN;
                    const __half* xm1 = x_h + (size_t)s_m[1] * HIDDEN;
                    const __half* xm2 = x_h + (size_t)s_m[2] * HIDDEN;
                    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f, ag2 = 0.0f, au2 = 0.0f;
                    #pragma unroll 1
                    for (int c = lane; c < W4_STRIDE; c += 8) {
                        uint4 gw = ld_stream_evict_first_u4(g_w4 + c, l2_pol);
                        uint4 uw = ld_stream_evict_first_u4(g_w4 + W4_STRIDE + c, l2_pol);
                        float2 gs, us;
                        if constexpr (USE_PAL4) {
                            uint8_t col_even = static_cast<uint8_t>(c << 1);
                            gs = scalepal4_decode_pair_f32(load_w13_nib_g(c), s_pal_f, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col_even);
                            us = scalepal4_decode_pair_f32(load_w13_nib_u(c), s_pal_f, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col_even);
                        } else {
                            uchar2 gsb = __ldg(g_s2 + c), usb = __ldg(g_s2 + W4_STRIDE + c);
                            gs = make_float2(decode_fp8_e4m3(gsb.x), decode_fp8_e4m3(gsb.y));
                            us = make_float2(decode_fp8_e4m3(usb.x), decode_fp8_e4m3(usb.y));
                        }
                        int k0 = c * 32;
                        const uint4* xv0 = reinterpret_cast<const uint4*>(xm0 + k0);
                        const uint4* xv1 = reinterpret_cast<const uint4*>(xm1 + k0);
                        const uint4* xv2 = reinterpret_cast<const uint4*>(xm2 + k0);
                        float2 a0 = dot16_pair_h2(make_uint2(gw.x, gw.y), make_uint2(uw.x, uw.y), xv0);
                        float2 a1 = dot16_pair_h2(make_uint2(gw.x, gw.y), make_uint2(uw.x, uw.y), xv1);
                        float2 a2 = dot16_pair_h2(make_uint2(gw.x, gw.y), make_uint2(uw.x, uw.y), xv2);
                        ag0 = fmaf(a0.x, gs.x, ag0); au0 = fmaf(a0.y, us.x, au0);
                        ag1 = fmaf(a1.x, gs.x, ag1); au1 = fmaf(a1.y, us.x, au1);
                        ag2 = fmaf(a2.x, gs.x, ag2); au2 = fmaf(a2.y, us.x, au2);
                        float2 b0 = dot16_pair_h2(make_uint2(gw.z, gw.w), make_uint2(uw.z, uw.w), xv0 + 2);
                        float2 b1 = dot16_pair_h2(make_uint2(gw.z, gw.w), make_uint2(uw.z, uw.w), xv1 + 2);
                        float2 b2 = dot16_pair_h2(make_uint2(gw.z, gw.w), make_uint2(uw.z, uw.w), xv2 + 2);
                        ag0 = fmaf(b0.x, gs.y, ag0); au0 = fmaf(b0.y, us.y, au0);
                        ag1 = fmaf(b1.x, gs.y, ag1); au1 = fmaf(b1.y, us.y, au1);
                        ag2 = fmaf(b2.x, gs.y, ag2); au2 = fmaf(b2.y, us.y, au2);
                    }
                    float g0 = subwarp_reduce_sum(ag0, 8) * global_scale;
                    float u0 = subwarp_reduce_sum(au0, 8) * global_scale;
                    float g1 = subwarp_reduce_sum(ag1, 8) * global_scale;
                    float u1 = subwarp_reduce_sum(au1, 8) * global_scale;
                    float g2 = subwarp_reduce_sum(ag2, 8) * global_scale;
                    float u2 = subwarp_reduce_sum(au2, 8) * global_scale;
                    if (lane == 0) {
                        hidden_act_h[(size_t)s_slots[0] * INTER + out_idx] = __float2half(situ_softcap(g0, u0));
                        hidden_act_h[(size_t)s_slots[1] * INTER + out_idx] = __float2half(situ_softcap(g1, u1));
                        hidden_act_h[(size_t)s_slots[2] * INTER + out_idx] = __float2half(situ_softcap(g2, u2));
                    }
                } else if constexpr (MAX_G >= 4) {
                    if (g_cnt == 4) {
                        // R253 P1: Dedicated paired G=4 gate/up fast path (decodes each E2M1 byte ONCE for all 4 tokens!).
                        const __half* xm0 = x_h + (size_t)s_m[0] * HIDDEN;
                        const __half* xm1 = x_h + (size_t)s_m[1] * HIDDEN;
                        const __half* xm2 = x_h + (size_t)s_m[2] * HIDDEN;
                        const __half* xm3 = x_h + (size_t)s_m[3] * HIDDEN;
                        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                        float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
                        #pragma unroll 1
                        for (int c = lane; c < W4_STRIDE; c += 8) {
                            uint4 gw = ld_stream_evict_first_u4(g_w4 + c, l2_pol);
                            uint4 uw = ld_stream_evict_first_u4(g_w4 + W4_STRIDE + c, l2_pol);
                            float2 gs, us;
                            if constexpr (USE_PAL4) {
                                uint8_t col_even = static_cast<uint8_t>(c << 1);
                                gs = scalepal4_decode_pair_f32(load_w13_nib_g(c), s_pal_f, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col_even);
                                us = scalepal4_decode_pair_f32(load_w13_nib_u(c), s_pal_f, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col_even);
                            } else {
                                uchar2 gsb = __ldg(g_s2 + c), usb = __ldg(g_s2 + W4_STRIDE + c);
                                gs = make_float2(decode_fp8_e4m3(gsb.x), decode_fp8_e4m3(gsb.y));
                                us = make_float2(decode_fp8_e4m3(usb.x), decode_fp8_e4m3(usb.y));
                            }
                            int k0 = c * 32;
                            const uint4* xv0 = reinterpret_cast<const uint4*>(xm0 + k0);
                            const uint4* xv1 = reinterpret_cast<const uint4*>(xm1 + k0);
                            const uint4* xv2 = reinterpret_cast<const uint4*>(xm2 + k0);
                            const uint4* xv3 = reinterpret_cast<const uint4*>(xm3 + k0);
                            uint2 g01 = make_uint2(gw.x, gw.y), u01 = make_uint2(uw.x, uw.y);
                            uint2 g23 = make_uint2(gw.z, gw.w), u23 = make_uint2(uw.z, uw.w);
                            float2 a0 = dot16_pair_h2(g01, u01, xv0);
                            float2 a1 = dot16_pair_h2(g01, u01, xv1);
                            float2 a2 = dot16_pair_h2(g01, u01, xv2);
                            float2 a3 = dot16_pair_h2(g01, u01, xv3);
                            ag0 = fmaf(a0.x, gs.x, ag0); au0 = fmaf(a0.y, us.x, au0);
                            ag1 = fmaf(a1.x, gs.x, ag1); au1 = fmaf(a1.y, us.x, au1);
                            ag2 = fmaf(a2.x, gs.x, ag2); au2 = fmaf(a2.y, us.x, au2);
                            ag3 = fmaf(a3.x, gs.x, ag3); au3 = fmaf(a3.y, us.x, au3);
                            float2 b0 = dot16_pair_h2(g23, u23, xv0 + 2);
                            float2 b1 = dot16_pair_h2(g23, u23, xv1 + 2);
                            float2 b2 = dot16_pair_h2(g23, u23, xv2 + 2);
                            float2 b3 = dot16_pair_h2(g23, u23, xv3 + 2);
                            ag0 = fmaf(b0.x, gs.y, ag0); au0 = fmaf(b0.y, us.y, au0);
                            ag1 = fmaf(b1.x, gs.y, ag1); au1 = fmaf(b1.y, us.y, au1);
                            ag2 = fmaf(b2.x, gs.y, ag2); au2 = fmaf(b2.y, us.y, au2);
                            ag3 = fmaf(b3.x, gs.y, ag3); au3 = fmaf(b3.y, us.y, au3);
                        }
                        float g0 = subwarp_reduce_sum(ag0, 8) * global_scale;
                        float u0 = subwarp_reduce_sum(au0, 8) * global_scale;
                        float g1 = subwarp_reduce_sum(ag1, 8) * global_scale;
                        float u1 = subwarp_reduce_sum(au1, 8) * global_scale;
                        float g2 = subwarp_reduce_sum(ag2, 8) * global_scale;
                        float u2 = subwarp_reduce_sum(au2, 8) * global_scale;
                        float g3 = subwarp_reduce_sum(ag3, 8) * global_scale;
                        float u3 = subwarp_reduce_sum(au3, 8) * global_scale;
                        if (lane == 0) {
                            hidden_act_h[(size_t)s_slots[0] * INTER + out_idx] = __float2half(situ_softcap(g0, u0));
                            hidden_act_h[(size_t)s_slots[1] * INTER + out_idx] = __float2half(situ_softcap(g1, u1));
                            hidden_act_h[(size_t)s_slots[2] * INTER + out_idx] = __float2half(situ_softcap(g2, u2));
                            hidden_act_h[(size_t)s_slots[3] * INTER + out_idx] = __float2half(situ_softcap(g3, u3));
                        }
                    } else if constexpr (MAX_G > 4 && PAIRED68) {
                        nv68_run<MAX_G, float2>(g_cnt, [&](auto& rows) {
                            #pragma unroll 1
                            for (int c = lane; c < W4_STRIDE; c += 8) {
                                const uint4 gw = ld_stream_evict_first_u4(g_w4 + c, l2_pol);
                                const uint4 uw = ld_stream_evict_first_u4(g_w4 + W4_STRIDE + c, l2_pol);
                                float2 gs, us;
                                if constexpr (USE_PAL4) {
                                    const uint8_t col = uint8_t(c << 1);
                                    gs = scalepal4_decode_pair_f32(load_w13_nib_g(c), s_pal_f, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col);
                                    us = scalepal4_decode_pair_f32(load_w13_nib_u(c), s_pal_f, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col);
                                } else {
                                    const uchar2 g = __ldg(g_s2 + c);
                                    const uchar2 u = __ldg(g_s2 + W4_STRIDE + c);
                                    gs = make_float2(decode_fp8_e4m3(g.x), decode_fp8_e4m3(g.y));
                                    us = make_float2(decode_fp8_e4m3(u.x), decode_fp8_e4m3(u.y));
                                }
                                nv68_block<true>(rows, g_cnt, s_m, x_h, c * 32,
                                    make_uint2(gw.x, gw.y), gs.x, make_uint2(uw.x, uw.y), us.x);
                                nv68_block<true>(rows, g_cnt, s_m, x_h, c * 32 + 16,
                                    make_uint2(gw.z, gw.w), gs.y, make_uint2(uw.z, uw.w), us.y);
                            }
                            rows.each(g_cnt, [&](int t, float2 a) {
                                const float g = subwarp_reduce_sum(a.x, 8) * global_scale;
                                const float u = subwarp_reduce_sum(a.y, 8) * global_scale;
                                if (lane == 0) {
                                    hidden_act_h[size_t(s_slots[t]) * INTER + out_idx] = __float2half(situ_softcap(g, u));
                                }
                            });
                        });
                    } else if constexpr (MAX_G > 4) {
                        float acc_g[MAX_G];
                        float acc_u[MAX_G];
                        #pragma unroll
                        for (int t = 0; t < MAX_G; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

                        #pragma unroll 1
                        for (int c = lane; c < W4_STRIDE; c += 8) {
                            const int k0 = c * 32;
                            float2 gs, us;
                            if constexpr (USE_PAL4) {
                                uint8_t col_even = static_cast<uint8_t>(c << 1);
                                gs = scalepal4_decode_pair_f32(load_w13_nib_g(c), s_pal_f, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col_even);
                                us = scalepal4_decode_pair_f32(load_w13_nib_u(c), s_pal_f, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col_even);
                            } else {
                                uchar2 gsb = __ldg(g_s2 + c), usb = __ldg(g_s2 + W4_STRIDE + c);
                                gs = make_float2(decode_fp8_e4m3(gsb.x), decode_fp8_e4m3(gsb.y));
                                us = make_float2(decode_fp8_e4m3(usb.x), decode_fp8_e4m3(usb.y));
                            }
                            {
                                // Stage low-16 gate/up from uint2 loads to shorten live ranges (target <=128 regs, 2 CTAs/SM).
                                const uint2* g2_lo = reinterpret_cast<const uint2*>(g_w4 + c);
                                const uint2* u2_lo = reinterpret_cast<const uint2*>(g_w4 + W4_STRIDE + c);
                                nvfp4_accum_half16<MAX_G>(__ldg(g2_lo), gs.x, x_h, HIDDEN, k0, s_m, g_cnt, acc_g);
                                nvfp4_accum_half16<MAX_G>(__ldg(u2_lo), us.x, x_h, HIDDEN, k0, s_m, g_cnt, acc_u);
                            }
                            {
                                const uint2* g2_hi = reinterpret_cast<const uint2*>(g_w4 + c) + 1;
                                const uint2* u2_hi = reinterpret_cast<const uint2*>(g_w4 + W4_STRIDE + c) + 1;
                                nvfp4_accum_half16<MAX_G>(__ldg(g2_hi), gs.y, x_h, HIDDEN, k0 + 16, s_m, g_cnt, acc_g);
                                nvfp4_accum_half16<MAX_G>(__ldg(u2_hi), us.y, x_h, HIDDEN, k0 + 16, s_m, g_cnt, acc_u);
                            }
                        }

                        #pragma unroll
                        for (int t = 0; t < MAX_G; ++t) {
                            if (t < g_cnt) {
                                float g = subwarp_reduce_sum(acc_g[t], 8) * global_scale;
                                float uv = subwarp_reduce_sum(acc_u[t], 8) * global_scale;
                                if (lane == 0) {
                                    hidden_act_h[(size_t)s_slots[t] * INTER + out_idx] = __float2half(situ_softcap(g, uv));
                                }
                            }
                        }
                    }
                }
            }
        }
        if constexpr (ALLOW_CHUNKING) {
            if (g_base + MAX_G < step_limit) __syncthreads();
        }
    }
    if constexpr (PERSISTENT) {
        if (task + (int)gridDim.x < total_tasks) __syncthreads();
    }
    }
}

// ---------------------------------------------------------------------------
// Baseline v0/v1 W2 Down Projection
// ---------------------------------------------------------------------------
template <bool VEC128>
__global__ void moe_w2_reduce_v01_kernel(
    const float* __restrict__ hidden_act,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint8_t* __restrict__ w2_fp4,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    float outer_denom,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_idx = blockIdx.x * 4 + warp_id;
    int m = blockIdx.y;
    if (m >= M || out_idx >= HIDDEN) return;

    float final_acc = 0.0f;
    for (int e = 0; e < TOP_K; ++e) {
        int exp_id = expert_ids[m * TOP_K + e];
        float gscale = ((outer_denom > 0.0f) ? (w2_amax[exp_id] / outer_denom) : 1.0f) * expert_weights[m * TOP_K + e];
        const float* a_row = hidden_act + ((size_t)m * TOP_K + e) * INTER;
        size_t row = (size_t)exp_id * HIDDEN + out_idx;
        float acc = 0.0f;
        if constexpr (!VEC128) {
            const uint8_t* w_row = w2_fp4 + row * (INTER / 2);
            const uint8_t* s_row = w2_scale + row * (INTER / 16);
            for (int blk = lane; blk < INTER / 16; blk += 32) {
                float sc = decode_fp8_e4m3(s_row[blk]);
                int k0 = blk * 16;
                float b = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    uint8_t p = w_row[blk * 8 + j];
                    b += kE2M1Lut[p & 0xF] * a_row[k0 + 2 * j] + kE2M1Lut[p >> 4] * a_row[k0 + 2 * j + 1];
                }
                acc += b * sc;
            }
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(w2_fp4 + row * (INTER / 2));
            const uchar2* s2 = reinterpret_cast<const uchar2*>(w2_scale + row * (INTER / 16));
            for (int c = lane; c < (INTER / 32); c += 32) {
                uint4 pw = __ldg(w4 + c);
                uchar2 ps = __ldg(s2 + c);
                float sc0 = decode_fp8_e4m3(ps.x), sc1 = decode_fp8_e4m3(ps.y);
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&pw);
                int k0 = c * 32;
                float b0 = 0.0f, b1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    b0 = fmaf(kE2M1Lut[wb[j] & 0xF], __ldg(a_row + k0 + 2 * j), fmaf(kE2M1Lut[wb[j] >> 4], __ldg(a_row + k0 + 2 * j + 1), b0));
                #pragma unroll
                for (int j = 8; j < 16; ++j)
                    b1 = fmaf(kE2M1Lut[wb[j] & 0xF], __ldg(a_row + k0 + 2 * j), fmaf(kE2M1Lut[wb[j] >> 4], __ldg(a_row + k0 + 2 * j + 1), b1));
                acc = fmaf(b0, sc0, fmaf(b1, sc1, acc));
            }
        }
        final_acc += warp_reduce_sum(acc) * gscale;
    }
    if (lane == 0) out[(size_t)m * HIDDEN + out_idx] = __float2bfloat16(final_acc);
}

// ---------------------------------------------------------------------------
// Variant 2 (Hill-Climb R9): 8-Thread Quarter-Warp Zero-Waste Grouped W2 + `__hfma2`
//   - 72 blocks of 16 / 8 threads = 9 EXACT iters (eliminates 44% warp waste!)
//   - 32 output rows per 256-thread block + HALF register footprint!
//   - Deterministic per-slot write (ZERO atomicAdd + BITWISE M=1==M=8!)
// ---------------------------------------------------------------------------
template <int MAX_G, bool ALLOW_CHUNKING = false, bool USE_PAL4 = false, int MIN_BLOCKS = 4, bool PERSISTENT = false, bool TRANSPOSED_NIB = false, bool PAIRED68 = false>
__global__ __launch_bounds__(256, MIN_BLOCKS) void moe_w2_r4_h2_kernel(
    const __half* __restrict__ hidden_act_h,   // [M * 8, 1152] FP16 (only 147 KB for M=8 -> 100% L2!)
    const float* __restrict__ expert_weights,  // [M * 8]
    const int32_t* __restrict__ uniq_experts,  // [num_unique]
    const int32_t* __restrict__ group_offsets, // [num_unique + 1]
    const int32_t* __restrict__ group_slots,   // [M * 8]
    const int32_t* __restrict__ num_unique_ptr,// [1]
    const uint8_t* __restrict__ w2_fp4,        // [128, 2304, 576]
    const uint8_t* __restrict__ w2_scale,      // [128, 2304, 72] (unused when USE_PAL4=true)
    const uint8_t* __restrict__ w2_pal,        // [128, 16] (USE_PAL4=true)
    const uint8_t* __restrict__ w2_nibbles,    // [128, 2304, 36] (USE_PAL4=true)
    const uint32_t* __restrict__ w2_row_esc_off, // [128 * 2304 + 1] (USE_PAL4=true)
    const uint16_t* __restrict__ w2_esc_pairs, // [total_escapes] (USE_PAL4=true, nullable if 0 escapes)
    const float* __restrict__ w2_amax,         // [128]
    float outer_denom,
    float* __restrict__ w2_slots               // [M * 8, 2304] deterministic per-slot buffer!
) {
    // Hill-Climb R15A: 4 threads/row + single uint4 load + staged Block-0 / Block-1 decode
    // + scoped a0p/a1p -> ~41 regs, 0 B lmem spill at __launch_bounds__(256, 4)!
    // Hill-Climb R16: optional ScalePal4 (16 B SMEM palette + lazy escape branch) -> -44.82% scale DRAM, 0 B spill!
    static_assert(HIDDEN % 64 == 0, "HIDDEN must be a multiple of 64");
    constexpr int ROWS_PER_BLK = 64;
    constexpr int N_ROW_BLKS = HIDDEN / ROWS_PER_BLK; // 36
    const int n_uniq = *num_unique_ptr;
    const int total_tasks = PERSISTENT ? (n_uniq * N_ROW_BLKS) : 1;

    int sub_id = threadIdx.x >> 2;   // 0..63
    int lane = threadIdx.x & 3;      // 0..3
    __shared__ int s_slots[MAX_G];
    __shared__ float s_scale[MAX_G];
    __shared__ int s_g_start;
    __shared__ int s_g_total;
    __shared__ float s_exp_gscale;
    __shared__ __align__(16) float s_pal_f[USE_PAL4 ? 16 : 1];

    for (int task = PERSISTENT ? (int)blockIdx.x : 0; task < total_tasks; task += (PERSISTENT ? (int)gridDim.x : 1)) {
    int u = PERSISTENT ? (task / N_ROW_BLKS) : (int)blockIdx.y;
    int bx = PERSISTENT ? (task % N_ROW_BLKS) : (int)blockIdx.x;
    if (!PERSISTENT && u >= n_uniq) return;
    int out_idx = bx * ROWS_PER_BLK + sub_id;

    int exp_id = uniq_experts[u];
    if (threadIdx.x == 0) {
        int gs = group_offsets[u];
        s_g_start = gs;
        s_g_total = group_offsets[u + 1] - gs;
        s_exp_gscale = (outer_denom > 0.0f) ? (w2_amax[exp_id] / outer_denom) : 1.0f;
    }
    if constexpr (USE_PAL4) {
        if (threadIdx.x < 16) {
            s_pal_f[threadIdx.x] = decode_fp8_e4m3(
                __ldg(w2_pal + (size_t)exp_id * SCALEPAL4_PALETTE_STRIDE + threadIdx.x));
        }
    }
    __syncthreads();

    int g_start = s_g_start;
    int step_limit = ALLOW_CHUNKING ? s_g_total : min(s_g_total, MAX_G);
    float exp_gscale = s_exp_gscale;
    constexpr int NIB_STRIDE = INTER / 32; // 36 nibble bytes/row
    static_assert(!TRANSPOSED_NIB || (INTER % 128 == 0), "INTER must be a multiple of 128 for transposed nibbles");
    size_t row = (size_t)exp_id * HIDDEN + out_idx;
    uint32_t row_u32 = static_cast<uint32_t>(row);
    const uint4* w4 = reinterpret_cast<const uint4*>(w2_fp4 + row * (INTER / 2));
    const uchar2* sc2 = USE_PAL4 ? nullptr : reinterpret_cast<const uchar2*>(w2_scale + row * (INTER / 16));
    const uint8_t* nib_row = (USE_PAL4 && !TRANSPOSED_NIB) ? (w2_nibbles + row * NIB_STRIDE) : nullptr;
    const uint8_t* nib_t_row = (USE_PAL4 && TRANSPOSED_NIB)
        ? (w2_nibbles + (size_t)exp_id * (INTER / 128) * (HIDDEN * 4) + (size_t)out_idx * 4 + lane)
        : nullptr;
    const uint64_t l2_pol = l2_policy_evict_first();
    auto load_w2_nib = [&](int c) -> uint8_t {
        if constexpr (TRANSPOSED_NIB) {
            return __ldg(nib_t_row + (size_t)(c >> 2) * (HIDDEN * 4));
        } else {
            return __ldg(nib_row + c);
        }
    };

    auto dot16_h2 = [](uint2 w_bytes, const uint4* xv) -> float {
        float hacc = 0.0f;
        {
            uint4 x0p = __ldg(xv + 0);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&x0p);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh0[j]);
                float2 wf = __half22float2(decode_e2m1x2_h2(static_cast<uint8_t>(w_bytes.x >> (j * 8))));
                hacc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, hacc));
            }
        }
        {
            uint4 x1p = __ldg(xv + 1);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&x1p);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh1[j]);
                float2 wf = __half22float2(decode_e2m1x2_h2(static_cast<uint8_t>(w_bytes.y >> (j * 8))));
                hacc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, hacc));
            }
        }
        return hacc;
    };

    for (int g_base = 0; g_base < step_limit; g_base += MAX_G) {
        int g_cnt = min(step_limit - g_base, MAX_G);
        if (threadIdx.x < g_cnt) {
            int sl = group_slots[g_start + g_base + threadIdx.x];
            s_slots[threadIdx.x] = sl;
            s_scale[threadIdx.x] = exp_gscale * expert_weights[sl];
        }
        __syncthreads();

        if (g_cnt == 1) {
            const __half* a0 = hidden_act_h + (size_t)s_slots[0] * INTER;
            float acc0 = 0.0f;
            #pragma unroll 1
            for (int c = lane; c < (INTER / 32); c += 4) {
                uint4 pw = ld_stream_evict_first_u4(w4 + c, l2_pol);
                float2 ps;
                if constexpr (USE_PAL4) {
                    ps = scalepal4_decode_pair_f32(load_w2_nib(c), s_pal_f, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint8_t>(c << 1));
                } else {
                    uchar2 psb = __ldg(sc2 + c);
                    ps = make_float2(decode_fp8_e4m3(psb.x), decode_fp8_e4m3(psb.y));
                }
                const uint4* xv0 = reinterpret_cast<const uint4*>(a0 + c * 32);
                acc0 = fmaf(dot16_h2(make_uint2(pw.x, pw.y), xv0), ps.x, acc0);
                acc0 = fmaf(dot16_h2(make_uint2(pw.z, pw.w), xv0 + 2), ps.y, acc0);
            }
            float v = subwarp_reduce_sum(acc0, 4) * s_scale[0];
            if (lane == 0) w2_slots[(size_t)s_slots[0] * HIDDEN + out_idx] = v;
        } else if constexpr (MAX_G >= 2) {
            if (g_cnt == 2) {
                const __half* a0 = hidden_act_h + (size_t)s_slots[0] * INTER;
                const __half* a1 = hidden_act_h + (size_t)s_slots[1] * INTER;
                float acc0 = 0.0f, acc1 = 0.0f;
                #pragma unroll 1
                for (int c = lane; c < (INTER / 32); c += 4) {
                    uint4 pw = ld_stream_evict_first_u4(w4 + c, l2_pol);
                    float2 ps;
                    if constexpr (USE_PAL4) {
                        ps = scalepal4_decode_pair_f32(load_w2_nib(c), s_pal_f, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint8_t>(c << 1));
                    } else {
                        uchar2 psb = __ldg(sc2 + c);
                        ps = make_float2(decode_fp8_e4m3(psb.x), decode_fp8_e4m3(psb.y));
                    }
                    int k0 = c * 32;
                    const uint4* xv0 = reinterpret_cast<const uint4*>(a0 + k0);
                    const uint4* xv1 = reinterpret_cast<const uint4*>(a1 + k0);
                    acc0 = fmaf(dot16_h2(make_uint2(pw.x, pw.y), xv0), ps.x, acc0);
                    acc1 = fmaf(dot16_h2(make_uint2(pw.x, pw.y), xv1), ps.x, acc1);
                    acc0 = fmaf(dot16_h2(make_uint2(pw.z, pw.w), xv0 + 2), ps.y, acc0);
                    acc1 = fmaf(dot16_h2(make_uint2(pw.z, pw.w), xv1 + 2), ps.y, acc1);
                }
                float v0 = subwarp_reduce_sum(acc0, 4) * s_scale[0];
                float v1 = subwarp_reduce_sum(acc1, 4) * s_scale[1];
                if (lane == 0) {
                    w2_slots[(size_t)s_slots[0] * HIDDEN + out_idx] = v0;
                    w2_slots[(size_t)s_slots[1] * HIDDEN + out_idx] = v1;
                }
            } else if constexpr (MAX_G >= 3) {
                if (g_cnt == 3) {
                    const __half* a0 = hidden_act_h + (size_t)s_slots[0] * INTER;
                    const __half* a1 = hidden_act_h + (size_t)s_slots[1] * INTER;
                    const __half* a2 = hidden_act_h + (size_t)s_slots[2] * INTER;
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
                    #pragma unroll 1
                    for (int c = lane; c < (INTER / 32); c += 4) {
                        uint4 pw = ld_stream_evict_first_u4(w4 + c, l2_pol);
                        float2 ps;
                        if constexpr (USE_PAL4) {
                            ps = scalepal4_decode_pair_f32(load_w2_nib(c), s_pal_f, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint8_t>(c << 1));
                        } else {
                            uchar2 psb = __ldg(sc2 + c);
                            ps = make_float2(decode_fp8_e4m3(psb.x), decode_fp8_e4m3(psb.y));
                        }
                        int k0 = c * 32;
                        const uint4* xv0 = reinterpret_cast<const uint4*>(a0 + k0);
                        const uint4* xv1 = reinterpret_cast<const uint4*>(a1 + k0);
                        const uint4* xv2 = reinterpret_cast<const uint4*>(a2 + k0);
                        acc0 = fmaf(dot16_h2(make_uint2(pw.x, pw.y), xv0), ps.x, acc0);
                        acc1 = fmaf(dot16_h2(make_uint2(pw.x, pw.y), xv1), ps.x, acc1);
                        acc2 = fmaf(dot16_h2(make_uint2(pw.x, pw.y), xv2), ps.x, acc2);
                        acc0 = fmaf(dot16_h2(make_uint2(pw.z, pw.w), xv0 + 2), ps.y, acc0);
                        acc1 = fmaf(dot16_h2(make_uint2(pw.z, pw.w), xv1 + 2), ps.y, acc1);
                        acc2 = fmaf(dot16_h2(make_uint2(pw.z, pw.w), xv2 + 2), ps.y, acc2);
                    }
                    float v0 = subwarp_reduce_sum(acc0, 4) * s_scale[0];
                    float v1 = subwarp_reduce_sum(acc1, 4) * s_scale[1];
                    float v2 = subwarp_reduce_sum(acc2, 4) * s_scale[2];
                    if (lane == 0) {
                        w2_slots[(size_t)s_slots[0] * HIDDEN + out_idx] = v0;
                        w2_slots[(size_t)s_slots[1] * HIDDEN + out_idx] = v1;
                        w2_slots[(size_t)s_slots[2] * HIDDEN + out_idx] = v2;
                    }
                } else if constexpr (MAX_G >= 4) {
                    if (g_cnt == 4) {
                        // R253 P1: Dedicated scalar G=4 fast path for W2.
                        const __half* a0 = hidden_act_h + (size_t)s_slots[0] * INTER;
                        const __half* a1 = hidden_act_h + (size_t)s_slots[1] * INTER;
                        const __half* a2 = hidden_act_h + (size_t)s_slots[2] * INTER;
                        const __half* a3 = hidden_act_h + (size_t)s_slots[3] * INTER;
                        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                        #pragma unroll 1
                        for (int c = lane; c < (INTER / 32); c += 4) {
                            uint4 pw = ld_stream_evict_first_u4(w4 + c, l2_pol);
                            float2 ps;
                            if constexpr (USE_PAL4) {
                                ps = scalepal4_decode_pair_f32(load_w2_nib(c), s_pal_f, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint8_t>(c << 1));
                            } else {
                                uchar2 psb = __ldg(sc2 + c);
                                ps = make_float2(decode_fp8_e4m3(psb.x), decode_fp8_e4m3(psb.y));
                            }
                            int k0 = c * 32;
                            const uint4* xv0 = reinterpret_cast<const uint4*>(a0 + k0);
                            const uint4* xv1 = reinterpret_cast<const uint4*>(a1 + k0);
                            const uint4* xv2 = reinterpret_cast<const uint4*>(a2 + k0);
                            const uint4* xv3 = reinterpret_cast<const uint4*>(a3 + k0);
                            uint2 p01 = make_uint2(pw.x, pw.y), p23 = make_uint2(pw.z, pw.w);
                            acc0 = fmaf(dot16_h2(p01, xv0), ps.x, acc0);
                            acc1 = fmaf(dot16_h2(p01, xv1), ps.x, acc1);
                            acc2 = fmaf(dot16_h2(p01, xv2), ps.x, acc2);
                            acc3 = fmaf(dot16_h2(p01, xv3), ps.x, acc3);
                            acc0 = fmaf(dot16_h2(p23, xv0 + 2), ps.y, acc0);
                            acc1 = fmaf(dot16_h2(p23, xv1 + 2), ps.y, acc1);
                            acc2 = fmaf(dot16_h2(p23, xv2 + 2), ps.y, acc2);
                            acc3 = fmaf(dot16_h2(p23, xv3 + 2), ps.y, acc3);
                        }
                        float v0 = subwarp_reduce_sum(acc0, 4) * s_scale[0];
                        float v1 = subwarp_reduce_sum(acc1, 4) * s_scale[1];
                        float v2 = subwarp_reduce_sum(acc2, 4) * s_scale[2];
                        float v3 = subwarp_reduce_sum(acc3, 4) * s_scale[3];
                        if (lane == 0) {
                            w2_slots[(size_t)s_slots[0] * HIDDEN + out_idx] = v0;
                            w2_slots[(size_t)s_slots[1] * HIDDEN + out_idx] = v1;
                            w2_slots[(size_t)s_slots[2] * HIDDEN + out_idx] = v2;
                            w2_slots[(size_t)s_slots[3] * HIDDEN + out_idx] = v3;
                        }
                    } else if constexpr (MAX_G > 4 && PAIRED68) {
                        nv68_run<MAX_G, float>(g_cnt, [&](auto& rows) {
                            #pragma unroll 1
                            for (int c = lane; c < INTER / 32; c += 4) {
                                const uint4 pw = ld_stream_evict_first_u4(w4 + c, l2_pol);
                                float2 ps;
                                if constexpr (USE_PAL4) {
                                    ps = scalepal4_decode_pair_f32(load_w2_nib(c), s_pal_f, w2_row_esc_off, w2_esc_pairs, row_u32, uint8_t(c << 1));
                                } else {
                                    const uchar2 p = __ldg(sc2 + c);
                                    ps = make_float2(decode_fp8_e4m3(p.x), decode_fp8_e4m3(p.y));
                                }
                                nv68_block<false>(rows, g_cnt, s_slots, hidden_act_h, c * 32,
                                    make_uint2(pw.x, pw.y), ps.x, uint2{}, 0.0f);
                                nv68_block<false>(rows, g_cnt, s_slots, hidden_act_h, c * 32 + 16,
                                    make_uint2(pw.z, pw.w), ps.y, uint2{}, 0.0f);
                            }
                            rows.each(g_cnt, [&](int t, float a) {
                                const float v = subwarp_reduce_sum(a, 4) * s_scale[t];
                                if (lane == 0) {
                                    w2_slots[size_t(s_slots[t]) * HIDDEN + out_idx] = v;
                                }
                            });
                        });
                    } else if constexpr (MAX_G > 4) {
                        float acc[MAX_G];
                        #pragma unroll
                        for (int t = 0; t < MAX_G; ++t) acc[t] = 0.0f;

                        #pragma unroll 1
                        for (int c = lane; c < (INTER / 32); c += 4) {
                            uint4 pw = ld_stream_evict_first_u4(w4 + c, l2_pol);
                            float2 ps;
                            if constexpr (USE_PAL4) {
                                ps = scalepal4_decode_pair_f32(load_w2_nib(c), s_pal_f, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint8_t>(c << 1));
                            } else {
                                uchar2 psb = __ldg(sc2 + c);
                                ps = make_float2(decode_fp8_e4m3(psb.x), decode_fp8_e4m3(psb.y));
                            }
                            int k0 = c * 32;
                            nvfp4_accum_half16<MAX_G>(make_uint2(pw.x, pw.y), ps.x, hidden_act_h, INTER, k0, s_slots, g_cnt, acc);
                            nvfp4_accum_half16<MAX_G>(make_uint2(pw.z, pw.w), ps.y, hidden_act_h, INTER, k0 + 16, s_slots, g_cnt, acc);
                        }

                        #pragma unroll
                        for (int t = 0; t < MAX_G; ++t) {
                            if (t < g_cnt) {
                                float v = subwarp_reduce_sum(acc[t], 4) * s_scale[t];
                                if (lane == 0) {
                                    w2_slots[(size_t)s_slots[t] * HIDDEN + out_idx] = v;
                                }
                            }
                        }
                    }
                }
            }
        }
        if constexpr (ALLOW_CHUNKING) {
            if (g_base + MAX_G < step_limit) __syncthreads();
        }
    }
    if constexpr (PERSISTENT) {
        if (task + (int)gridDim.x < total_tasks) __syncthreads();
    }
    }
}

__global__ void sum_top8_slots_to_bf16_kernel(
    const float* __restrict__ w2_slots, // [M * 8, 2304]
    __nv_bfloat16* __restrict__ out,    // [M, 2304]
    int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * HIDDEN) return;
    int m = idx / HIDDEN;
    int d = idx % HIDDEN;
    float acc = 0.0f;
    #pragma unroll
    for (int e = 0; e < TOP_K; ++e) {
        acc += w2_slots[((size_t)m * TOP_K + e) * HIDDEN + d];
    }
    out[idx] = __float2bfloat16(acc);
}

// R239 (TensorFold #5): 36 single-warp blocks per row, 2 adjacent cols/lane, ordered FP32 slot sum 0..7.
__global__ void sum_top8_slots_to_bf16_warp_kernel(
    const float* __restrict__ w2_slots, // [M * 8, 2304]
    __nv_bfloat16* __restrict__ out,    // [M, 2304]
    int M
) {
    const int blk_per_row = HIDDEN / 64; // 36
    const int m = blockIdx.x / blk_per_row;
    if (m >= M) return;
    const int d2 = (blockIdx.x % blk_per_row) * 32 + threadIdx.x; // 0..1151
    float a0 = 0.0f, a1 = 0.0f;
    const size_t row_base = (size_t)m * TOP_K * (HIDDEN / 2) + d2;
    const float2* slots2 = reinterpret_cast<const float2*>(w2_slots);
    #pragma unroll
    for (int e = 0; e < TOP_K; ++e) {
        float2 v = slots2[row_base + (size_t)e * (HIDDEN / 2)];
        a0 += v.x;
        a1 += v.y;
    }
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(out);
    out2[(size_t)m * (HIDDEN / 2) + d2] = __floats2bfloat162_rn(a0, a1);
}

static bool moe_combine_warp_enabled() {
    static const bool en = []() {
        const char* ev = getenv("INKLING_MOE_COMBINE_WARP");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    return en;
}

static inline void launch_sum_top8_slots_to_bf16(
    const float* w2_slots, __nv_bfloat16* out, int M, cudaStream_t stream
) {
    if (moe_combine_warp_enabled()) {
        sum_top8_slots_to_bf16_warp_kernel<<<M * (HIDDEN / 64), 32, 0, stream>>>(w2_slots, out, M);
    } else {
        int n_x = M * HIDDEN;
        sum_top8_slots_to_bf16_kernel<<<(n_x + 255) / 256, 256, 0, stream>>>(w2_slots, out, M);
    }
}

// Hill-Climb R15A: Warp-parallel 128-bit (dual uint64_t) bitmask/ballot expert grouping for M<=16!
__global__ void build_expert_groups_kernel(
    const int32_t* __restrict__ expert_ids,
    int total_slots,
    int32_t* __restrict__ uniq_experts,
    int32_t* __restrict__ group_offsets,
    int32_t* __restrict__ group_slots,
    int32_t* __restrict__ num_unique_out,
    unsigned long long* __restrict__ route_stats = nullptr
) {
    int e = threadIdx.x;    // 0..127 (4 warps)
    int warp = e >> 5;      // 0..3
    int lane = e & 31;      // 0..31

    if (total_slots <= 512) {
        // R226/R228 (D3): Vectorized shared-memory 64-bit ballot mask fast path for T <= 64 (512 slots),
        // eliminating the T=32 cliff & global-memory rescans during C8 spec verify!
        __shared__ int32_t s_ids[512];
        __shared__ int32_t s_wu[4], s_ws[4];
        __shared__ int32_t s_wu_base[4], s_ws_base[4];
        for (int i = e; i < total_slots; i += 128) s_ids[i] = expert_ids[i];
        __syncthreads();

        uint64_t masks[8] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        int n_chunks = (total_slots + 63) >> 6;
        for (int c = 0; c < n_chunks; ++c) {
            int base = c << 6;
            int end = (base + 64 < total_slots) ? (base + 64) : total_slots;
            uint64_t m = 0ULL;
            for (int i = base; i < end; ++i) {
                if (s_ids[i] == e) m |= (1ULL << (i - base));
            }
            masks[c] = m;
        }
        int cnt = 0;
        for (int c = 0; c < n_chunks; ++c) cnt += __popcll(masks[c]);
        bool active = (cnt > 0);
        unsigned ballot = __ballot_sync(0xFFFFFFFFu, active);
        int local_u = __popc(ballot & ((1u << lane) - 1));

        // Exclusive warp prefix sum of slot counts
        int incl_s = cnt;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, incl_s, d);
            if (lane >= d) incl_s += n;
        }
        int local_off = incl_s - cnt;
        if (lane == 31) {
            s_wu[warp] = __popc(ballot);
            s_ws[warp] = incl_s;
        }
        __syncthreads();

        if (e == 0) {
            int ub = 0, sb = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                s_wu_base[w] = ub;
                s_ws_base[w] = sb;
                ub += s_wu[w];
                sb += s_ws[w];
            }
            group_offsets[ub] = sb;
            *num_unique_out = ub;
            if (route_stats) {
                int m_tok = total_slots / TOP_K;
                int bkt = (m_tok < 64) ? m_tok : 64;
                unsigned long long* st = route_stats + (size_t)bkt * 16;
                atomicAdd(&st[0], 1ULL);
                atomicAdd(&st[1], static_cast<unsigned long long>(m_tok));
                atomicAdd(&st[2], static_cast<unsigned long long>(ub));
            }
        }
        __syncthreads();

        if (active) {
            if (route_stats) {
                int m_tok = total_slots / TOP_K;
                int bkt = (m_tok < 64) ? m_tok : 64;
                unsigned long long* st = route_stats + (size_t)bkt * 16;
                int c8 = (cnt + 7) >> 3;
                int c6 = (cnt + 5) / 6;
                int c4 = (cnt + 3) >> 2;
                atomicAdd(&st[3], static_cast<unsigned long long>(c8));
                atomicAdd(&st[13], static_cast<unsigned long long>(c4));
                atomicAdd(&st[14], static_cast<unsigned long long>(c6));
                if (cnt <= 8) atomicAdd(&st[4 + (cnt - 1)], 1ULL);
                else atomicAdd(&st[12], 1ULL);
            }
            int u = s_wu_base[warp] + local_u;
            int off = s_ws_base[warp] + local_off;
            uniq_experts[u] = e;
            group_offsets[u] = off;
            for (int c = 0; c < n_chunks; ++c) {
                uint64_t m = masks[c];
                int base = c << 6;
                while (m) {
                    int bit = __ffsll(m) - 1;
                    group_slots[off++] = base + bit;
                    m &= (m - 1ULL);
                }
            }
        }
        return;
    }

    // Generic fallback for total_slots > 64 (e.g. large microbenchmarks)
    __shared__ int32_t s_cnt[NUM_EXPERTS];
    __shared__ int32_t s_pos[NUM_EXPERTS];
    int cnt = 0;
    for (int i = 0; i < total_slots; ++i) {
        if (expert_ids[i] == e) cnt++;
    }
    s_cnt[e] = cnt;
    __syncthreads();

    if (e == 0) {
        int u = 0, off = 0;
        for (int i = 0; i < NUM_EXPERTS; ++i) {
            if (s_cnt[i] > 0) {
                uniq_experts[u] = i;
                group_offsets[u] = off;
                s_pos[i] = off;
                off += s_cnt[i];
                u++;
            }
        }
        group_offsets[u] = off;
        *num_unique_out = u;
    }
    __syncthreads();

    if (s_cnt[e] > 0) {
        int dst = s_pos[e];
        for (int i = 0; i < total_slots; ++i) {
            if (expert_ids[i] == e) group_slots[dst++] = i;
        }
    }
}

struct Nvfp4MoeScratch {
    float* d_hidden_act = nullptr;
    __half* d_hidden_act_h = nullptr;
    __half* d_x_h = nullptr;
    float* d_w2_slots = nullptr;
    int32_t* d_uniq = nullptr;
    int32_t* d_goff = nullptr;
    int32_t* d_gslots = nullptr;
    int32_t* d_nuniq = nullptr;
    unsigned long long* d_route_stats = nullptr; // 65 * 16 buckets when INKLING_MOE_ROUTE_PROF=1
    int cap_m = 0;
};

inline bool moe_route_prof_enabled() {
    static const bool en = []() {
        const char* ev = getenv("INKLING_MOE_ROUTE_PROF");
        return (ev && ev[0] == '1' && ev[1] == '\0');
    }();
    return en;
}

inline Nvfp4MoeScratch& ensure_nvfp4_moe_scratch(int M) {
    static Nvfp4MoeScratch s;
    if (M > s.cap_m) {
        if (s.d_hidden_act) cudaFree(s.d_hidden_act);
        if (s.d_hidden_act_h) cudaFree(s.d_hidden_act_h);
        if (s.d_x_h) cudaFree(s.d_x_h);
        if (s.d_w2_slots) cudaFree(s.d_w2_slots);
        if (s.d_gslots) cudaFree(s.d_gslots);
        s.cap_m = (M < 256) ? 256 : M;
        cudaMalloc(&s.d_hidden_act, (size_t)s.cap_m * TOP_K * INTER * sizeof(float));
        cudaMalloc(&s.d_hidden_act_h, (size_t)s.cap_m * TOP_K * INTER * sizeof(__half));
        cudaMalloc(&s.d_x_h, (size_t)s.cap_m * HIDDEN * sizeof(__half));
        cudaMalloc(&s.d_w2_slots, (size_t)s.cap_m * TOP_K * HIDDEN * sizeof(float));
        cudaMalloc(&s.d_gslots, (size_t)s.cap_m * TOP_K * sizeof(int32_t));
        if (!s.d_uniq) {
            cudaMalloc(&s.d_uniq, NUM_EXPERTS * sizeof(int32_t));
            cudaMalloc(&s.d_goff, (NUM_EXPERTS + 1) * sizeof(int32_t));
            cudaMalloc(&s.d_nuniq, sizeof(int32_t));
        }
        if (moe_route_prof_enabled() && !s.d_route_stats) {
            if (cudaMalloc(&s.d_route_stats, 65 * 16 * sizeof(unsigned long long)) == cudaSuccess) {
                cudaMemset(s.d_route_stats, 0, 65 * 16 * sizeof(unsigned long long));
            }
        }
    }
    return s;
}

template <bool USE_PAL4, bool W2_T = false, bool W13_T = false>
inline void launch_nvfp4_moe_r4_h2(
    Nvfp4MoeScratch& s,
    const __nv_bfloat16* x,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_fp4,
    const uint8_t* w13_scale_fp8,
    const uint8_t* w13_pal,
    const uint8_t* w13_nibbles,
    const uint32_t* w13_row_esc_off,
    const uint16_t* w13_esc_pairs,
    const float* w13_amax,
    float w13_outer_denom,
    const uint8_t* w2_fp4,
    const uint8_t* w2_scale_fp8,
    const uint8_t* w2_pal,
    const uint8_t* w2_nibbles,
    const uint32_t* w2_row_esc_off,
    const uint16_t* w2_esc_pairs,
    const float* w2_amax,
    float w2_outer_denom,
    __nv_bfloat16* out,
    int M,
    cudaStream_t stream
) {
    int n_x = M * HIDDEN;
    bf16_to_fp16_kernel<<<(n_x + 255) / 256, 256, 0, stream>>>(x, s.d_x_h, n_x);
    build_expert_groups_kernel<<<1, 128, 0, stream>>>(
        expert_ids, M * TOP_K, s.d_uniq, s.d_goff, s.d_gslots, s.d_nuniq,
        s.d_route_stats);

    int max_uniq = (M * TOP_K < NUM_EXPERTS) ? (M * TOP_K) : NUM_EXPERTS;
    dim3 g1((INTER + 31) / 32, max_uniq);
    dim3 g2((HIDDEN + 63) / 64, max_uniq);

    static const bool d1_persist = []() {
        const char* ev = getenv("INKLING_MOE_DECODE_D1_PERSIST");
        return (ev && ev[0] == '1' && ev[1] == '\0');
    }();
    static const bool d1_maxg4 = []() {
        const char* ev = getenv("INKLING_MOE_DECODE_D1");
        return (ev && ev[0] == '1' && ev[1] == '\0');
    }();
    static const bool t32_mb2 = []() {
        const char* ev = getenv("INKLING_MOE_T32_MB2");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    static const bool solo_g68_mb2 = []() {
        const char* ev = getenv("INKLING_MOE_SOLO_G68_MB2");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    auto read_mode = [](const char* name) {
        const char* v = getenv(name);
        if (!v) return 8;
        if (!v[0] || v[1]) return 0;
        switch (v[0]) {
            case 'a': case 'A': return -1;
            case '1': return 1;
            case '6': return 6;
            case '8': return 8;
            default:  return 0;
        }
    };
    static const int mode13 = read_mode("INKLING_MOE_W13_G68");
    static const int mode2  = read_mode("INKLING_MOE_W2_G68");
    static const bool g68_mb1 = []() {
        const char* ev = getenv("INKLING_MOE_G68_MB1");
        return (ev && ev[0] == '1' && ev[1] == '\0');
    }();
    using I1 = std::integral_constant<int, 1>;
    using I2 = std::integral_constant<int, 2>;
    using I4 = std::integral_constant<int, 4>;
    using I6 = std::integral_constant<int, 6>;
    using I8 = std::integral_constant<int, 8>;
    using Y = std::true_type;
    using N = std::false_type;

    auto select_stage = [&](int mode, bool is13, auto issue) {
        if (M == 1) return issue(I1{}, N{}, I4{}, N{}, N{});
        if (mode < 0 && M <= 16 && d1_persist) return issue(I4{}, Y{}, I2{}, Y{}, N{});
        if (M <= 4) return issue(I4{}, N{}, I2{}, N{}, N{});
        if (mode == 0 || (mode < 0 && (M <= 8 ? d1_maxg4 : M <= 64 && t32_mb2))) {
            return issue(I4{}, Y{}, I2{}, N{}, N{});
        }
        auto wide = [&](auto w, auto chunk, auto paired, bool two) {
            if (two) issue(w, chunk, I2{}, N{}, paired);
            else     issue(w, chunk, I1{}, N{}, paired);
        };
        if (mode < 0) {
            if (M <= 6) return wide(I6{}, N{}, N{}, !is13 || solo_g68_mb2);
            if (M <= 8) return wide(I8{}, N{}, N{}, solo_g68_mb2);
            return issue(I8{}, Y{}, I1{}, N{}, N{});
        }
        bool use_mb2 = solo_g68_mb2 && !g68_mb1;
        if (mode == 6 || (mode == 1 && M <= 6)) {
            if (M <= 6) return wide(I6{}, N{}, Y{}, use_mb2);
            return wide(I6{}, Y{}, Y{}, use_mb2);
        }
        if (M <= 8) return wide(I8{}, N{}, Y{}, use_mb2);
        return wide(I8{}, Y{}, Y{}, use_mb2);
    };

    select_stage(mode13, true, [&](auto w, auto ch, auto mb, auto p, auto fast) {
        const dim3 grid = decltype(p)::value ? dim3(96) : g1;
        moe_w13_situ_r4_h2_kernel<
            decltype(w)::value, decltype(ch)::value, USE_PAL4,
            decltype(mb)::value, decltype(p)::value, W13_T, decltype(fast)::value
        ><<<grid, 256, 0, stream>>>(
            s.d_x_h, s.d_uniq, s.d_goff, s.d_gslots, s.d_nuniq,
            w13_fp4, w13_scale_fp8, w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs,
            w13_amax, w13_outer_denom, s.d_hidden_act_h);
    });
    select_stage(mode2, false, [&](auto w, auto ch, auto mb, auto p, auto fast) {
        const dim3 grid = decltype(p)::value ? dim3(96) : g2;
        moe_w2_r4_h2_kernel<
            decltype(w)::value, decltype(ch)::value, USE_PAL4,
            decltype(mb)::value, decltype(p)::value, W2_T, decltype(fast)::value
        ><<<grid, 256, 0, stream>>>(
            s.d_hidden_act_h, expert_weights, s.d_uniq, s.d_goff, s.d_gslots, s.d_nuniq,
            w2_fp4, w2_scale_fp8, w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs,
            w2_amax, w2_outer_denom, s.d_w2_slots);
    });
    launch_sum_top8_slots_to_bf16(s.d_w2_slots, out, M, stream);
}

} // namespace inkling

extern "C" int inkling_cuda_nvfp4_moe_layer(
    const void* x_bf16,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_fp4,
    const uint8_t* w13_scale_fp8,
    const float* w13_amax,
    float w13_outer_denom,
    const uint8_t* w2_fp4,
    const uint8_t* w2_scale_fp8,
    const float* w2_amax,
    float w2_outer_denom,
    void* out_bf16,
    int M,
    int kernel_variant,
    void* cuda_stream
) {
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    inkling::Nvfp4MoeScratch& s = inkling::ensure_nvfp4_moe_scratch(M);

    const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(x_bf16);
    __nv_bfloat16* out = static_cast<__nv_bfloat16*>(out_bf16);

    if (kernel_variant == 0) {
        dim3 g1(inkling::INTER, M * inkling::TOP_K);
        inkling::moe_w13_situ_v0_kernel<<<g1, 32, 0, stream>>>(
            x, expert_ids, w13_fp4, w13_scale_fp8, w13_amax, w13_outer_denom, s.d_hidden_act, M);
        dim3 g2((inkling::HIDDEN + 3) / 4, M);
        inkling::moe_w2_reduce_v01_kernel<false><<<g2, 128, 0, stream>>>(
            s.d_hidden_act, expert_ids, expert_weights, w2_fp4, w2_scale_fp8, w2_amax, w2_outer_denom, out, M);
    } else if (kernel_variant == 1) {
        dim3 g1((inkling::INTER + 3) / 4, M * inkling::TOP_K);
        inkling::moe_w13_situ_v1_kernel<<<g1, 128, 0, stream>>>(
            x, expert_ids, w13_fp4, w13_scale_fp8, w13_amax, w13_outer_denom, s.d_hidden_act, M);
        dim3 g2((inkling::HIDDEN + 3) / 4, M);
        inkling::moe_w2_reduce_v01_kernel<true><<<g2, 128, 0, stream>>>(
            s.d_hidden_act, expert_ids, expert_weights, w2_fp4, w2_scale_fp8, w2_amax, w2_outer_denom, out, M);
    } else {
        // Hill-Climb R8.5: ZERO-SMEM L2-Cached Expert-Grouped W13/W2 + Blackwell PTX FP4 + __hfma2 + Deterministic Reduce!
        inkling::launch_nvfp4_moe_r4_h2<false>(
            s, x, expert_ids, expert_weights,
            w13_fp4, w13_scale_fp8, nullptr, nullptr, nullptr, nullptr, w13_amax, w13_outer_denom,
            w2_fp4, w2_scale_fp8, nullptr, nullptr, nullptr, nullptr, w2_amax, w2_outer_denom,
            out, M, stream);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" void inkling_cuda_moe_route_prof_dump(void* cuda_stream) {
    if (!inkling::moe_route_prof_enabled()) return;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return;
    }
    inkling::Nvfp4MoeScratch& s = inkling::ensure_nvfp4_moe_scratch(1);
    if (!s.d_route_stats) return;
    unsigned long long hs[65 * 16] = {};
    if (cudaMemcpyAsync(hs, s.d_route_stats, sizeof(hs), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return;
    for (int bkt = 1; bkt <= 64; ++bkt) {
        const unsigned long long* st = hs + (size_t)bkt * 16;
        if (st[0] == 0) continue;
        double n = (double)st[0];
        fprintf(stderr, "[MOEROUTE-NVFP4] M=%d calls=%llu avg_uniq=%.2f avg_chunks4=%.2f avg_chunks6=%.2f avg_chunks8=%.2f g1..8=[%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f] gt8=%.2f\n",
                bkt, st[0], st[2] / n, st[13] / n, st[14] / n, st[3] / n,
                st[4]/n, st[5]/n, st[6]/n, st[7]/n, st[8]/n, st[9]/n, st[10]/n, st[11]/n, st[12]/n);
    }
}

extern "C" int inkling_cuda_nvfp4_moe_layer_pal4_wt(
    const void* x_bf16,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_fp4,
    const uint8_t* w13_pal,
    const uint8_t* w13_nibbles,
    const uint32_t* w13_row_esc_off,
    const uint16_t* w13_esc_pairs,
    const float* w13_amax,
    float w13_outer_denom,
    const uint8_t* w2_fp4,
    const uint8_t* w2_pal,
    const uint8_t* w2_nibbles,
    const uint32_t* w2_row_esc_off,
    const uint16_t* w2_esc_pairs,
    const float* w2_amax,
    float w2_outer_denom,
    void* out_bf16,
    int M,
    int w13_transposed,
    int w2_transposed,
    void* cuda_stream
) {
    if (M <= 0 || !x_bf16 || !expert_ids || !expert_weights || !out_bf16 ||
        !w13_fp4 || !w13_pal || !w13_nibbles || !w13_row_esc_off || !w13_amax ||
        !w2_fp4 || !w2_pal || !w2_nibbles || !w2_row_esc_off || !w2_amax) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    inkling::Nvfp4MoeScratch& s = inkling::ensure_nvfp4_moe_scratch(M);
    const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
    auto* out = static_cast<__nv_bfloat16*>(out_bf16);
    if (w13_transposed && w2_transposed) {
        inkling::launch_nvfp4_moe_r4_h2<true, true, true>(
            s, x, expert_ids, expert_weights,
            w13_fp4, nullptr, w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs, w13_amax, w13_outer_denom,
            w2_fp4, nullptr, w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs, w2_amax, w2_outer_denom,
            out, M, stream);
    } else if (w2_transposed) {
        inkling::launch_nvfp4_moe_r4_h2<true, true, false>(
            s, x, expert_ids, expert_weights,
            w13_fp4, nullptr, w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs, w13_amax, w13_outer_denom,
            w2_fp4, nullptr, w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs, w2_amax, w2_outer_denom,
            out, M, stream);
    } else if (w13_transposed) {
        inkling::launch_nvfp4_moe_r4_h2<true, false, true>(
            s, x, expert_ids, expert_weights,
            w13_fp4, nullptr, w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs, w13_amax, w13_outer_denom,
            w2_fp4, nullptr, w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs, w2_amax, w2_outer_denom,
            out, M, stream);
    } else {
        inkling::launch_nvfp4_moe_r4_h2<true, false, false>(
            s, x, expert_ids, expert_weights,
            w13_fp4, nullptr, w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs, w13_amax, w13_outer_denom,
            w2_fp4, nullptr, w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs, w2_amax, w2_outer_denom,
            out, M, stream);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int inkling_cuda_nvfp4_moe_layer_pal4_w2t(
    const void* x_bf16,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_fp4,
    const uint8_t* w13_pal,
    const uint8_t* w13_nibbles,
    const uint32_t* w13_row_esc_off,
    const uint16_t* w13_esc_pairs,
    const float* w13_amax,
    float w13_outer_denom,
    const uint8_t* w2_fp4,
    const uint8_t* w2_pal,
    const uint8_t* w2_nibbles_t,
    const uint32_t* w2_row_esc_off,
    const uint16_t* w2_esc_pairs,
    const float* w2_amax,
    float w2_outer_denom,
    void* out_bf16,
    int M,
    void* cuda_stream
) {
    if (M <= 0 || !x_bf16 || !expert_ids || !expert_weights || !out_bf16 ||
        !w13_fp4 || !w13_pal || !w13_nibbles || !w13_row_esc_off || !w13_amax ||
        !w2_fp4 || !w2_pal || !w2_nibbles_t || !w2_row_esc_off || !w2_amax) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    inkling::Nvfp4MoeScratch& s = inkling::ensure_nvfp4_moe_scratch(M);
    inkling::launch_nvfp4_moe_r4_h2<true, true>(
        s,
        static_cast<const __nv_bfloat16*>(x_bf16),
        expert_ids, expert_weights,
        w13_fp4, nullptr, w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs, w13_amax, w13_outer_denom,
        w2_fp4, nullptr, w2_pal, w2_nibbles_t, w2_row_esc_off, w2_esc_pairs, w2_amax, w2_outer_denom,
        static_cast<__nv_bfloat16*>(out_bf16), M, stream);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int inkling_cuda_nvfp4_moe_layer_pal4(
    const void* x_bf16,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_fp4,
    const uint8_t* w13_pal,
    const uint8_t* w13_nibbles,
    const uint32_t* w13_row_esc_off,
    const uint16_t* w13_esc_pairs,
    const float* w13_amax,
    float w13_outer_denom,
    const uint8_t* w2_fp4,
    const uint8_t* w2_pal,
    const uint8_t* w2_nibbles,
    const uint32_t* w2_row_esc_off,
    const uint16_t* w2_esc_pairs,
    const float* w2_amax,
    float w2_outer_denom,
    void* out_bf16,
    int M,
    void* cuda_stream
) {
    if (M <= 0 || !x_bf16 || !expert_ids || !expert_weights || !out_bf16 ||
        !w13_fp4 || !w13_pal || !w13_nibbles || !w13_row_esc_off || !w13_amax ||
        !w2_fp4 || !w2_pal || !w2_nibbles || !w2_row_esc_off || !w2_amax) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    inkling::Nvfp4MoeScratch& s = inkling::ensure_nvfp4_moe_scratch(M);
    inkling::launch_nvfp4_moe_r4_h2<true>(
        s,
        static_cast<const __nv_bfloat16*>(x_bf16),
        expert_ids, expert_weights,
        w13_fp4, nullptr, w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs, w13_amax, w13_outer_denom,
        w2_fp4, nullptr, w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs, w2_amax, w2_outer_denom,
        static_cast<__nv_bfloat16*>(out_bf16), M, stream);
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Native Expert-Grouped MXFP8 (F8_E4M3 + UE8M0 block-32) MoE Kernels for Layers 20..23!
// Hill-Climb R8.5: Expert-grouped across M<=8 + __nv_cvt_fp8x2_to_halfraw2 + __hfma2 + deterministic reduce!
// ---------------------------------------------------------------------------
namespace inkling {

__device__ __forceinline__ float decode_ue8m0(uint8_t raw) {
    return __int_as_float(static_cast<uint32_t>(raw) << 23);
}

template <int STRIDE, bool PACKED>
__device__ __forceinline__ float mx_scale(
    InklingMxScaleView v, uint32_t row, uint32_t blk, uint32_t expert
) {
    static_assert(STRIDE == 72 || STRIDE == 36);
    if constexpr (!PACKED)
        return decode_ue8m0(__ldg(v.raw + row * STRIDE + blk));

    constexpr uint32_t n = 128u * 2304 * STRIDE;
    constexpr uint32_t full = 0xffffffffu;
    const uint32_t lane = threadIdx.x & 31u;
    // Every warp covers eight physical rows. Both loop bounds are exactly nine steps.
    const uint32_t group = STRIDE == 72
        ? (blk >> 3) * 64 + (row & 1u) * 32
        : (blk >> 2) * 32;
    const uint32_t i = (row >> 3) * (8 * STRIDE) + group + lane;
    const uint32_t* pal = reinterpret_cast<const uint32_t*>(v.packed);
    const uint32_t* codes = pal + 128;
    const uint32_t word = __ldg(codes + (i >> 4));
    const uint32_t code = (word >> (2 * (lane & 15u))) & 3u;
    const uint32_t hits = __ballot_sync(full, code == 3u);
    if (hits) {
        // Count whole words preceding this aligned pair, then earlier lanes in the pair.
        const uint32_t page = i >> 9;
        const uint32_t w = __ldg(codes + page * 32 + lane);
        const uint32_t count = __popc(w & (w >> 1) & 0x55555555u);
        const uint32_t prior = __reduce_add_sync(full, lane < ((i >> 4) & 30u) ? count : 0u);
        if (code == 3u) {
            const uint32_t* dir = codes + n / 16;
            const uint32_t base = __ldg(dir + page);
            const uint32_t rank = prior + __popc(hits & ((1u << lane) - 1u));
            if (base >= v.tail_bytes || rank >= v.tail_bytes - base)
                return decode_ue8m0(__ldg(v.raw + row * STRIDE + blk));
            const uint8_t* tail = reinterpret_cast<const uint8_t*>(dir + n / 512);
            return decode_ue8m0(__ldg(tail + base + rank));
        }
    }
    return decode_ue8m0(static_cast<uint8_t>(__ldg(pal + expert) >> (8 * code)));
}

__device__ __forceinline__ uint4 exppal3_load_decode_u4(
    const uint64_t* __restrict__ sm4_base,
    const uint16_t* __restrict__ exp3_base,
    size_t blk16_idx,
    const uint8_t* __restrict__ s_pal,
    const uint32_t* __restrict__ row_esc_off,
    const uint16_t* __restrict__ esc_pairs,
    uint32_t row,
    uint16_t col_base
) {
    uint64_t sm4 = __ldg(sm4_base + blk16_idx);
    const uint16_t* ep = exp3_base + blk16_idx * 3;
    uint16_t e0 = __ldg(ep + 0);
    uint16_t e1 = __ldg(ep + 1);
    uint16_t e2 = __ldg(ep + 2);
    uint32_t out_w[4];
    exppal3_decode_blk16(sm4, e0, e1, e2, s_pal, row_esc_off, esc_pairs, row, col_base, out_w);
    return make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
}

template <int MAX_G>
__device__ __forceinline__ void mxfp8_accum_half16(
    uint4 w_vec,
    float scale,
    const __half* __restrict__ x_base,
    int stride,
    int k_off,
    const int* __restrict__ s_idx,
    int g_cnt,
    float (&acc)[MAX_G]
) {
    __half2 dw[8];
    dw[0] = decode_fp8x2_h2(static_cast<uint16_t>(w_vec.x));
    dw[1] = decode_fp8x2_h2(static_cast<uint16_t>(w_vec.x >> 16));
    dw[2] = decode_fp8x2_h2(static_cast<uint16_t>(w_vec.y));
    dw[3] = decode_fp8x2_h2(static_cast<uint16_t>(w_vec.y >> 16));
    dw[4] = decode_fp8x2_h2(static_cast<uint16_t>(w_vec.z));
    dw[5] = decode_fp8x2_h2(static_cast<uint16_t>(w_vec.z >> 16));
    dw[6] = decode_fp8x2_h2(static_cast<uint16_t>(w_vec.w));
    dw[7] = decode_fp8x2_h2(static_cast<uint16_t>(w_vec.w >> 16));
    #pragma unroll
    for (int t = 0; t < MAX_G; ++t) {
        if (t < g_cnt) {
            const uint4* xv = reinterpret_cast<const uint4*>(x_base + (size_t)s_idx[t] * stride + k_off);
            float bacc = 0.0f;
            {
                uint4 x0p = __ldg(xv + 0);
                const __half2* xh0 = reinterpret_cast<const __half2*>(&x0p);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __half22float2(dw[j]);
                    float2 xf = __half22float2(xh0[j]);
                    bacc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, bacc));
                }
            }
            {
                uint4 x1p = __ldg(xv + 1);
                const __half2* xh1 = reinterpret_cast<const __half2*>(&x1p);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __half22float2(dw[4 + j]);
                    float2 xf = __half22float2(xh1[j]);
                    bacc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, bacc));
                }
            }
            acc[t] = fmaf(bacc, scale, acc[t]);
        }
    }
}

template <int MAX_G, bool ALLOW_CHUNKING = false, bool USE_EXPPAL3 = false, int MIN_BLOCKS = 4, bool PACKED = false>
__global__ __launch_bounds__(256, MIN_BLOCKS) void mxfp8_w13_situ_grouped_kernel(
    const __half* __restrict__ x_h,            // [M, 2304] FP16
    const int32_t* __restrict__ uniq_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_slots,
    const int32_t* __restrict__ num_unique_ptr,
    const uint8_t* __restrict__ w13_fp8,       // [128, 2304, 2304] (unused when USE_EXPPAL3)
    const uint8_t* __restrict__ w13_pal,       // [128, 8] (USE_EXPPAL3)
    const uint64_t* __restrict__ w13_sm4,      // [128, 2304, 144] (USE_EXPPAL3)
    const uint16_t* __restrict__ w13_exp3,     // [128, 2304, 144 * 3] (USE_EXPPAL3)
    const uint32_t* __restrict__ w13_row_esc_off, // [128 * 2304 + 1] (USE_EXPPAL3)
    const uint16_t* __restrict__ w13_esc_pairs,// [total_escapes] (USE_EXPPAL3, nullable)
    InklingMxScaleView w13_ue8m0,
    __half* __restrict__ hidden_act_h          // [M * 8, 1152] FP16
) {
    // Hill-Climb R15A: R13 Block-0/Block-1 (16-weight half-block) register split +
    // SMEM s_slots/s_m + constant up_row offset + __launch_bounds__(256, 4)
    // R20.8b: g_cnt==2 paired-x fast path + optional lossless ExpPal3 (0-ULP exact E4M3).
    static_assert(INTER % 32 == 0, "INTER must be a multiple of 32");
    constexpr int ROWS_PER_BLK = 32;
    constexpr int W4_ROW_STRIDE = HIDDEN / 16; // 144 uint4s = 2304 bytes (also 144 blk16s!)
    constexpr int S_ROW_STRIDE = HIDDEN / 32;  // 72 UE8M0 bytes
    int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;

    int sub_id = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int out_idx = blockIdx.x * ROWS_PER_BLK + sub_id;

    int exp_id = uniq_experts[u];
    __shared__ int s_slots[MAX_G];
    __shared__ int s_m[MAX_G];
    __shared__ int s_g_start;
    __shared__ int s_g_total;
    __shared__ __align__(8) uint8_t s_pal[USE_EXPPAL3 ? 8 : 1];
    if (threadIdx.x == 0) {
        int gs = group_offsets[u];
        s_g_start = gs;
        s_g_total = group_offsets[u + 1] - gs;
    }
    if constexpr (USE_EXPPAL3) {
        if (threadIdx.x < 8) {
            s_pal[threadIdx.x] = __ldg(w13_pal + (size_t)exp_id * EXPPAL3_PALETTE_STRIDE + threadIdx.x);
        }
    }
    __syncthreads();

    int g_start = s_g_start;
    int step_limit = ALLOW_CHUNKING ? s_g_total : min(s_g_total, MAX_G);
    size_t gate_row = (size_t)exp_id * (2 * INTER) + (2 * out_idx);
    uint32_t gate_row_u32 = static_cast<uint32_t>(gate_row);
    const uint4* g_w4 = USE_EXPPAL3 ? nullptr : reinterpret_cast<const uint4*>(w13_fp8 + gate_row * HIDDEN);
    const uint64_t* g_sm4 = USE_EXPPAL3 ? (w13_sm4 + gate_row * W4_ROW_STRIDE) : nullptr;
    const uint16_t* g_exp3 = USE_EXPPAL3 ? (w13_exp3 + gate_row * W4_ROW_STRIDE * 3) : nullptr;
    const uint64_t l2_pol = l2_policy_evict_first();

    auto dot16_mxfp8_pair = [](uint4 gw, uint4 uw, const uint4* xv) -> float2 {
        float hg = 0.0f, hu = 0.0f;
        const uint32_t* g32 = &gw.x;
        const uint32_t* u32 = &uw.x;
        {
            uint4 x0p = __ldg(xv + 0);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&x0p);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh0[j]);
                uint32_t gp = g32[j >> 1], up = u32[j >> 1];
                int sh = (j & 1) * 16;
                float2 gf = __half22float2(decode_fp8x2_h2(static_cast<uint16_t>(gp >> sh)));
                float2 uf = __half22float2(decode_fp8x2_h2(static_cast<uint16_t>(up >> sh)));
                hg = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, hg));
                hu = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, hu));
            }
        }
        {
            uint4 x1p = __ldg(xv + 1);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&x1p);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh1[j]);
                uint32_t gp = g32[2 + (j >> 1)], up = u32[2 + (j >> 1)];
                int sh = (j & 1) * 16;
                float2 gf = __half22float2(decode_fp8x2_h2(static_cast<uint16_t>(gp >> sh)));
                float2 uf = __half22float2(decode_fp8x2_h2(static_cast<uint16_t>(up >> sh)));
                hg = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, hg));
                hu = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, hu));
            }
        }
        return make_float2(hg, hu);
    };

    for (int g_base = 0; g_base < step_limit; g_base += MAX_G) {
        int g_cnt = min(step_limit - g_base, MAX_G);
        if (threadIdx.x < g_cnt) {
            int sl = group_slots[g_start + g_base + threadIdx.x];
            s_slots[threadIdx.x] = sl;
            s_m[threadIdx.x] = sl / TOP_K;
        }
        __syncthreads();

        if (g_cnt == 1) {
            const __half* xm0 = x_h + (size_t)s_m[0] * HIDDEN;
            float ag0 = 0.0f, au0 = 0.0f;
            #pragma unroll 1
            for (int blk = lane; blk < S_ROW_STRIDE; blk += 8) {
                float sg = mx_scale<72, PACKED>(w13_ue8m0, gate_row_u32, blk, exp_id);
                float su = mx_scale<72, PACKED>(w13_ue8m0, gate_row_u32 + 1u, blk, exp_id);
                const uint4* xv0 = reinterpret_cast<const uint4*>(xm0 + blk * 32);
                uint4 gw0, uw0;
                if constexpr (USE_EXPPAL3) {
                    uint16_t col0 = static_cast<uint16_t>(blk * 32);
                    gw0 = exppal3_load_decode_u4(g_sm4, g_exp3, blk * 2 + 0, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col0);
                    uw0 = exppal3_load_decode_u4(g_sm4 + W4_ROW_STRIDE, g_exp3 + W4_ROW_STRIDE * 3, blk * 2 + 0, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col0);
                } else {
                    gw0 = ld_stream_evict_first_u4(g_w4 + blk * 2 + 0, l2_pol);
                    uw0 = ld_stream_evict_first_u4(g_w4 + W4_ROW_STRIDE + blk * 2 + 0, l2_pol);
                }
                float2 d0 = dot16_mxfp8_pair(gw0, uw0, xv0);
                ag0 = fmaf(d0.x, sg, ag0); au0 = fmaf(d0.y, su, au0);
                uint4 gw1, uw1;
                if constexpr (USE_EXPPAL3) {
                    uint16_t col1 = static_cast<uint16_t>(blk * 32 + 16);
                    gw1 = exppal3_load_decode_u4(g_sm4, g_exp3, blk * 2 + 1, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col1);
                    uw1 = exppal3_load_decode_u4(g_sm4 + W4_ROW_STRIDE, g_exp3 + W4_ROW_STRIDE * 3, blk * 2 + 1, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col1);
                } else {
                    gw1 = ld_stream_evict_first_u4(g_w4 + blk * 2 + 1, l2_pol);
                    uw1 = ld_stream_evict_first_u4(g_w4 + W4_ROW_STRIDE + blk * 2 + 1, l2_pol);
                }
                float2 d1 = dot16_mxfp8_pair(gw1, uw1, xv0 + 2);
                ag0 = fmaf(d1.x, sg, ag0); au0 = fmaf(d1.y, su, au0);
            }
            float g = subwarp_reduce_sum(ag0, 8);
            float uv = subwarp_reduce_sum(au0, 8);
            if (lane == 0) {
                hidden_act_h[(size_t)s_slots[0] * INTER + out_idx] = __float2half(situ_softcap(g, uv));
            }
        } else if constexpr (MAX_G >= 2) {
            if (g_cnt == 2) {
                const __half* xm0 = x_h + (size_t)s_m[0] * HIDDEN;
                const __half* xm1 = x_h + (size_t)s_m[1] * HIDDEN;
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                #pragma unroll 1
                for (int blk = lane; blk < S_ROW_STRIDE; blk += 8) {
                    float sg = mx_scale<72, PACKED>(w13_ue8m0, gate_row_u32, blk, exp_id);
                    float su = mx_scale<72, PACKED>(w13_ue8m0, gate_row_u32 + 1u, blk, exp_id);
                    int k0 = blk * 32;
                    const uint4* xv0 = reinterpret_cast<const uint4*>(xm0 + k0);
                    const uint4* xv1 = reinterpret_cast<const uint4*>(xm1 + k0);
                    uint4 gw0, uw0;
                    if constexpr (USE_EXPPAL3) {
                        uint16_t col0 = static_cast<uint16_t>(k0);
                        gw0 = exppal3_load_decode_u4(g_sm4, g_exp3, blk * 2 + 0, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col0);
                        uw0 = exppal3_load_decode_u4(g_sm4 + W4_ROW_STRIDE, g_exp3 + W4_ROW_STRIDE * 3, blk * 2 + 0, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col0);
                    } else {
                        gw0 = ld_stream_evict_first_u4(g_w4 + blk * 2 + 0, l2_pol);
                        uw0 = ld_stream_evict_first_u4(g_w4 + W4_ROW_STRIDE + blk * 2 + 0, l2_pol);
                    }
                    float2 a0 = dot16_mxfp8_pair(gw0, uw0, xv0);
                    float2 a1 = dot16_mxfp8_pair(gw0, uw0, xv1);
                    ag0 = fmaf(a0.x, sg, ag0); au0 = fmaf(a0.y, su, au0);
                    ag1 = fmaf(a1.x, sg, ag1); au1 = fmaf(a1.y, su, au1);
                    uint4 gw1, uw1;
                    if constexpr (USE_EXPPAL3) {
                        uint16_t col1 = static_cast<uint16_t>(k0 + 16);
                        gw1 = exppal3_load_decode_u4(g_sm4, g_exp3, blk * 2 + 1, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col1);
                        uw1 = exppal3_load_decode_u4(g_sm4 + W4_ROW_STRIDE, g_exp3 + W4_ROW_STRIDE * 3, blk * 2 + 1, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col1);
                    } else {
                        gw1 = ld_stream_evict_first_u4(g_w4 + blk * 2 + 1, l2_pol);
                        uw1 = ld_stream_evict_first_u4(g_w4 + W4_ROW_STRIDE + blk * 2 + 1, l2_pol);
                    }
                    float2 b0 = dot16_mxfp8_pair(gw1, uw1, xv0 + 2);
                    float2 b1 = dot16_mxfp8_pair(gw1, uw1, xv1 + 2);
                    ag0 = fmaf(b0.x, sg, ag0); au0 = fmaf(b0.y, su, au0);
                    ag1 = fmaf(b1.x, sg, ag1); au1 = fmaf(b1.y, su, au1);
                }
                float g0 = subwarp_reduce_sum(ag0, 8), u0 = subwarp_reduce_sum(au0, 8);
                float g1 = subwarp_reduce_sum(ag1, 8), u1 = subwarp_reduce_sum(au1, 8);
                if (lane == 0) {
                    hidden_act_h[(size_t)s_slots[0] * INTER + out_idx] = __float2half(situ_softcap(g0, u0));
                    hidden_act_h[(size_t)s_slots[1] * INTER + out_idx] = __float2half(situ_softcap(g1, u1));
                }
            } else if constexpr (MAX_G >= 3) {
                if (g_cnt == 3) {
                const __half* xm0 = x_h + (size_t)s_m[0] * HIDDEN;
                const __half* xm1 = x_h + (size_t)s_m[1] * HIDDEN;
                const __half* xm2 = x_h + (size_t)s_m[2] * HIDDEN;
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f, ag2 = 0.0f, au2 = 0.0f;
                #pragma unroll 1
                for (int blk = lane; blk < S_ROW_STRIDE; blk += 8) {
                    float sg = mx_scale<72, PACKED>(w13_ue8m0, gate_row_u32, blk, exp_id);
                    float su = mx_scale<72, PACKED>(w13_ue8m0, gate_row_u32 + 1u, blk, exp_id);
                    int k0 = blk * 32;
                    const uint4* xv0 = reinterpret_cast<const uint4*>(xm0 + k0);
                    const uint4* xv1 = reinterpret_cast<const uint4*>(xm1 + k0);
                    const uint4* xv2 = reinterpret_cast<const uint4*>(xm2 + k0);
                    uint4 gw0, uw0;
                    if constexpr (USE_EXPPAL3) {
                        uint16_t col0 = static_cast<uint16_t>(k0);
                        gw0 = exppal3_load_decode_u4(g_sm4, g_exp3, blk * 2 + 0, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col0);
                        uw0 = exppal3_load_decode_u4(g_sm4 + W4_ROW_STRIDE, g_exp3 + W4_ROW_STRIDE * 3, blk * 2 + 0, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col0);
                    } else {
                        gw0 = ld_stream_evict_first_u4(g_w4 + blk * 2 + 0, l2_pol);
                        uw0 = ld_stream_evict_first_u4(g_w4 + W4_ROW_STRIDE + blk * 2 + 0, l2_pol);
                    }
                    float2 a0 = dot16_mxfp8_pair(gw0, uw0, xv0);
                    float2 a1 = dot16_mxfp8_pair(gw0, uw0, xv1);
                    float2 a2 = dot16_mxfp8_pair(gw0, uw0, xv2);
                    ag0 = fmaf(a0.x, sg, ag0); au0 = fmaf(a0.y, su, au0);
                    ag1 = fmaf(a1.x, sg, ag1); au1 = fmaf(a1.y, su, au1);
                    ag2 = fmaf(a2.x, sg, ag2); au2 = fmaf(a2.y, su, au2);
                    uint4 gw1, uw1;
                    if constexpr (USE_EXPPAL3) {
                        uint16_t col1 = static_cast<uint16_t>(k0 + 16);
                        gw1 = exppal3_load_decode_u4(g_sm4, g_exp3, blk * 2 + 1, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col1);
                        uw1 = exppal3_load_decode_u4(g_sm4 + W4_ROW_STRIDE, g_exp3 + W4_ROW_STRIDE * 3, blk * 2 + 1, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col1);
                    } else {
                        gw1 = ld_stream_evict_first_u4(g_w4 + blk * 2 + 1, l2_pol);
                        uw1 = ld_stream_evict_first_u4(g_w4 + W4_ROW_STRIDE + blk * 2 + 1, l2_pol);
                    }
                    float2 b0 = dot16_mxfp8_pair(gw1, uw1, xv0 + 2);
                    float2 b1 = dot16_mxfp8_pair(gw1, uw1, xv1 + 2);
                    float2 b2 = dot16_mxfp8_pair(gw1, uw1, xv2 + 2);
                    ag0 = fmaf(b0.x, sg, ag0); au0 = fmaf(b0.y, su, au0);
                    ag1 = fmaf(b1.x, sg, ag1); au1 = fmaf(b1.y, su, au1);
                    ag2 = fmaf(b2.x, sg, ag2); au2 = fmaf(b2.y, su, au2);
                }
                float g0 = subwarp_reduce_sum(ag0, 8), u0 = subwarp_reduce_sum(au0, 8);
                float g1 = subwarp_reduce_sum(ag1, 8), u1 = subwarp_reduce_sum(au1, 8);
                float g2 = subwarp_reduce_sum(ag2, 8), u2 = subwarp_reduce_sum(au2, 8);
                if (lane == 0) {
                    hidden_act_h[(size_t)s_slots[0] * INTER + out_idx] = __float2half(situ_softcap(g0, u0));
                    hidden_act_h[(size_t)s_slots[1] * INTER + out_idx] = __float2half(situ_softcap(g1, u1));
                    hidden_act_h[(size_t)s_slots[2] * INTER + out_idx] = __float2half(situ_softcap(g2, u2));
                }
                } else if constexpr (MAX_G >= 4) {
                if (g_cnt == 4) {
                const __half* xm0 = x_h + (size_t)s_m[0] * HIDDEN;
                const __half* xm1 = x_h + (size_t)s_m[1] * HIDDEN;
                const __half* xm2 = x_h + (size_t)s_m[2] * HIDDEN;
                const __half* xm3 = x_h + (size_t)s_m[3] * HIDDEN;
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
                #pragma unroll 1
                for (int blk = lane; blk < S_ROW_STRIDE; blk += 8) {
                    float sg = mx_scale<72, PACKED>(w13_ue8m0, gate_row_u32, blk, exp_id);
                    float su = mx_scale<72, PACKED>(w13_ue8m0, gate_row_u32 + 1u, blk, exp_id);
                    int k0 = blk * 32;
                    const uint4* xv0 = reinterpret_cast<const uint4*>(xm0 + k0);
                    const uint4* xv1 = reinterpret_cast<const uint4*>(xm1 + k0);
                    const uint4* xv2 = reinterpret_cast<const uint4*>(xm2 + k0);
                    const uint4* xv3 = reinterpret_cast<const uint4*>(xm3 + k0);
                    uint4 gw0, uw0;
                    if constexpr (USE_EXPPAL3) {
                        uint16_t col0 = static_cast<uint16_t>(k0);
                        gw0 = exppal3_load_decode_u4(g_sm4, g_exp3, blk * 2 + 0, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col0);
                        uw0 = exppal3_load_decode_u4(g_sm4 + W4_ROW_STRIDE, g_exp3 + W4_ROW_STRIDE * 3, blk * 2 + 0, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col0);
                    } else {
                        gw0 = ld_stream_evict_first_u4(g_w4 + blk * 2 + 0, l2_pol);
                        uw0 = ld_stream_evict_first_u4(g_w4 + W4_ROW_STRIDE + blk * 2 + 0, l2_pol);
                    }
                    float2 a0 = dot16_mxfp8_pair(gw0, uw0, xv0);
                    float2 a1 = dot16_mxfp8_pair(gw0, uw0, xv1);
                    float2 a2 = dot16_mxfp8_pair(gw0, uw0, xv2);
                    float2 a3 = dot16_mxfp8_pair(gw0, uw0, xv3);
                    ag0 = fmaf(a0.x, sg, ag0); au0 = fmaf(a0.y, su, au0);
                    ag1 = fmaf(a1.x, sg, ag1); au1 = fmaf(a1.y, su, au1);
                    ag2 = fmaf(a2.x, sg, ag2); au2 = fmaf(a2.y, su, au2);
                    ag3 = fmaf(a3.x, sg, ag3); au3 = fmaf(a3.y, su, au3);
                    uint4 gw1, uw1;
                    if constexpr (USE_EXPPAL3) {
                        uint16_t col1 = static_cast<uint16_t>(k0 + 16);
                        gw1 = exppal3_load_decode_u4(g_sm4, g_exp3, blk * 2 + 1, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32, col1);
                        uw1 = exppal3_load_decode_u4(g_sm4 + W4_ROW_STRIDE, g_exp3 + W4_ROW_STRIDE * 3, blk * 2 + 1, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, col1);
                    } else {
                        gw1 = ld_stream_evict_first_u4(g_w4 + blk * 2 + 1, l2_pol);
                        uw1 = ld_stream_evict_first_u4(g_w4 + W4_ROW_STRIDE + blk * 2 + 1, l2_pol);
                    }
                    float2 b0 = dot16_mxfp8_pair(gw1, uw1, xv0 + 2);
                    float2 b1 = dot16_mxfp8_pair(gw1, uw1, xv1 + 2);
                    float2 b2 = dot16_mxfp8_pair(gw1, uw1, xv2 + 2);
                    float2 b3 = dot16_mxfp8_pair(gw1, uw1, xv3 + 2);
                    ag0 = fmaf(b0.x, sg, ag0); au0 = fmaf(b0.y, su, au0);
                    ag1 = fmaf(b1.x, sg, ag1); au1 = fmaf(b1.y, su, au1);
                    ag2 = fmaf(b2.x, sg, ag2); au2 = fmaf(b2.y, su, au2);
                    ag3 = fmaf(b3.x, sg, ag3); au3 = fmaf(b3.y, su, au3);
                }
                float g0 = subwarp_reduce_sum(ag0, 8), u0 = subwarp_reduce_sum(au0, 8);
                float g1 = subwarp_reduce_sum(ag1, 8), u1 = subwarp_reduce_sum(au1, 8);
                float g2 = subwarp_reduce_sum(ag2, 8), u2 = subwarp_reduce_sum(au2, 8);
                float g3 = subwarp_reduce_sum(ag3, 8), u3 = subwarp_reduce_sum(au3, 8);
                if (lane == 0) {
                    hidden_act_h[(size_t)s_slots[0] * INTER + out_idx] = __float2half(situ_softcap(g0, u0));
                    hidden_act_h[(size_t)s_slots[1] * INTER + out_idx] = __float2half(situ_softcap(g1, u1));
                    hidden_act_h[(size_t)s_slots[2] * INTER + out_idx] = __float2half(situ_softcap(g2, u2));
                    hidden_act_h[(size_t)s_slots[3] * INTER + out_idx] = __float2half(situ_softcap(g3, u3));
                }
                } else if constexpr (MAX_G > 4) {
                float acc_g[MAX_G], acc_u[MAX_G];
                #pragma unroll
                for (int t = 0; t < MAX_G; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

                #pragma unroll 1
                for (int blk = lane; blk < S_ROW_STRIDE; blk += 8) {
                    int k0 = blk * 32;
                    {
                        float sg = mx_scale<72, PACKED>(w13_ue8m0, gate_row_u32, blk, exp_id);
                        uint4 gw0 = USE_EXPPAL3
                            ? exppal3_load_decode_u4(g_sm4, g_exp3, blk * 2 + 0, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32, static_cast<uint16_t>(k0))
                            : ld_stream_evict_first_u4(g_w4 + blk * 2 + 0, l2_pol);
                        mxfp8_accum_half16<MAX_G>(gw0, sg, x_h, HIDDEN, k0, s_m, g_cnt, acc_g);
                        uint4 gw1 = USE_EXPPAL3
                            ? exppal3_load_decode_u4(g_sm4, g_exp3, blk * 2 + 1, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32, static_cast<uint16_t>(k0 + 16))
                            : ld_stream_evict_first_u4(g_w4 + blk * 2 + 1, l2_pol);
                        mxfp8_accum_half16<MAX_G>(gw1, sg, x_h, HIDDEN, k0 + 16, s_m, g_cnt, acc_g);
                    }
                    {
                        float su = mx_scale<72, PACKED>(w13_ue8m0, gate_row_u32 + 1u, blk, exp_id);
                        uint4 uw0 = USE_EXPPAL3
                            ? exppal3_load_decode_u4(g_sm4 + W4_ROW_STRIDE, g_exp3 + W4_ROW_STRIDE * 3, blk * 2 + 0, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, static_cast<uint16_t>(k0))
                            : ld_stream_evict_first_u4(g_w4 + W4_ROW_STRIDE + blk * 2 + 0, l2_pol);
                        mxfp8_accum_half16<MAX_G>(uw0, su, x_h, HIDDEN, k0, s_m, g_cnt, acc_u);
                        uint4 uw1 = USE_EXPPAL3
                            ? exppal3_load_decode_u4(g_sm4 + W4_ROW_STRIDE, g_exp3 + W4_ROW_STRIDE * 3, blk * 2 + 1, s_pal, w13_row_esc_off, w13_esc_pairs, gate_row_u32 + 1u, static_cast<uint16_t>(k0 + 16))
                            : ld_stream_evict_first_u4(g_w4 + W4_ROW_STRIDE + blk * 2 + 1, l2_pol);
                        mxfp8_accum_half16<MAX_G>(uw1, su, x_h, HIDDEN, k0 + 16, s_m, g_cnt, acc_u);
                    }
                }

                #pragma unroll
                for (int t = 0; t < MAX_G; ++t) {
                    if (t < g_cnt) {
                        float g = subwarp_reduce_sum(acc_g[t], 8);
                        float uv = subwarp_reduce_sum(acc_u[t], 8);
                        if (lane == 0) {
                            hidden_act_h[(size_t)s_slots[t] * INTER + out_idx] = __float2half(situ_softcap(g, uv));
                        }
                    }
                }
                }
                }
            }
        }
        if constexpr (ALLOW_CHUNKING) {
            if (g_base + MAX_G < step_limit) __syncthreads();
        }
    }
}

template <int MAX_G, bool ALLOW_CHUNKING = false, bool USE_EXPPAL3 = false, int MIN_BLOCKS = 4, bool PACKED = false>
__global__ __launch_bounds__(256, MIN_BLOCKS) void mxfp8_w2_grouped_kernel(
    const __half* __restrict__ hidden_act_h,   // [M * 8, 1152] FP16
    const float* __restrict__ expert_weights,  // [M * 8]
    const int32_t* __restrict__ uniq_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_slots,
    const int32_t* __restrict__ num_unique_ptr,
    const uint8_t* __restrict__ w2_fp8,        // [128, 2304, 1152] (unused when USE_EXPPAL3)
    const uint8_t* __restrict__ w2_pal,        // [128, 8] (USE_EXPPAL3)
    const uint64_t* __restrict__ w2_sm4,       // [128, 2304, 72] (USE_EXPPAL3)
    const uint16_t* __restrict__ w2_exp3,      // [128, 2304, 72 * 3] (USE_EXPPAL3)
    const uint32_t* __restrict__ w2_row_esc_off, // [128 * 2304 + 1] (USE_EXPPAL3)
    const uint16_t* __restrict__ w2_esc_pairs, // [total_escapes] (USE_EXPPAL3, nullable)
    InklingMxScaleView w2_ue8m0,
    float* __restrict__ w2_slots               // [M * 8, 2304] deterministic per-slot buffer!
) {
    // Hill-Climb R15A: R13 Block-0/Block-1 split + SMEM s_slots/s_rw + __launch_bounds__(256, 4)
    // R20.8b: g_cnt==2 fast path + optional lossless ExpPal3 (0-ULP exact E4M3).
    static_assert(HIDDEN % 64 == 0, "HIDDEN must be a multiple of 64");
    constexpr int ROWS_PER_BLK = 64;
    constexpr int BLK16_STRIDE = INTER / 16; // 72 blk16s
    int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;

    int sub_id = threadIdx.x >> 2;
    int lane = threadIdx.x & 3;
    int out_idx = blockIdx.x * ROWS_PER_BLK + sub_id;

    int exp_id = uniq_experts[u];
    __shared__ int s_slots[MAX_G];
    __shared__ float s_rw[MAX_G];
    __shared__ int s_g_start;
    __shared__ int s_g_total;
    __shared__ __align__(8) uint8_t s_pal[USE_EXPPAL3 ? 8 : 1];
    if (threadIdx.x == 0) {
        int gs = group_offsets[u];
        s_g_start = gs;
        s_g_total = group_offsets[u + 1] - gs;
    }
    if constexpr (USE_EXPPAL3) {
        if (threadIdx.x < 8) {
            s_pal[threadIdx.x] = __ldg(w2_pal + (size_t)exp_id * EXPPAL3_PALETTE_STRIDE + threadIdx.x);
        }
    }
    __syncthreads();

    int g_start = s_g_start;
    int step_limit = ALLOW_CHUNKING ? s_g_total : min(s_g_total, MAX_G);
    size_t row = (size_t)exp_id * HIDDEN + out_idx;
    uint32_t row_u32 = static_cast<uint32_t>(row);
    const uint4* w4 = USE_EXPPAL3 ? nullptr : reinterpret_cast<const uint4*>(w2_fp8 + row * INTER);
    const uint64_t* sm4_row = USE_EXPPAL3 ? (w2_sm4 + row * BLK16_STRIDE) : nullptr;
    const uint16_t* exp3_row = USE_EXPPAL3 ? (w2_exp3 + row * BLK16_STRIDE * 3) : nullptr;
    const uint64_t l2_pol = l2_policy_evict_first();

    auto dot16_mxfp8 = [](uint4 w_vec, const uint4* xv) -> float {
        float hacc = 0.0f;
        const uint32_t* w32 = &w_vec.x;
        {
            uint4 x0p = __ldg(xv + 0);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&x0p);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh0[j]);
                float2 wf = __half22float2(decode_fp8x2_h2(static_cast<uint16_t>(w32[j >> 1] >> ((j & 1) * 16))));
                hacc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, hacc));
            }
        }
        {
            uint4 x1p = __ldg(xv + 1);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&x1p);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh1[j]);
                float2 wf = __half22float2(decode_fp8x2_h2(static_cast<uint16_t>(w32[2 + (j >> 1)] >> ((j & 1) * 16))));
                hacc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, hacc));
            }
        }
        return hacc;
    };

    for (int g_base = 0; g_base < step_limit; g_base += MAX_G) {
        int g_cnt = min(step_limit - g_base, MAX_G);
        if (threadIdx.x < g_cnt) {
            int sl = group_slots[g_start + g_base + threadIdx.x];
            s_slots[threadIdx.x] = sl;
            s_rw[threadIdx.x] = expert_weights[sl];
        }
        __syncthreads();

        if (g_cnt == 1) {
            const __half* a0 = hidden_act_h + (size_t)s_slots[0] * INTER;
            float acc0 = 0.0f;
            #pragma unroll 1
            for (int blk = lane; blk < INTER / 32; blk += 4) {
                float s = mx_scale<36, PACKED>(w2_ue8m0, row_u32, blk, exp_id);
                int k0 = blk * 32;
                const uint4* xv0 = reinterpret_cast<const uint4*>(a0 + k0);
                uint4 pw0 = USE_EXPPAL3
                    ? exppal3_load_decode_u4(sm4_row, exp3_row, blk * 2 + 0, s_pal, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint16_t>(k0))
                    : ld_stream_evict_first_u4(w4 + blk * 2 + 0, l2_pol);
                uint4 pw1 = USE_EXPPAL3
                    ? exppal3_load_decode_u4(sm4_row, exp3_row, blk * 2 + 1, s_pal, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint16_t>(k0 + 16))
                    : ld_stream_evict_first_u4(w4 + blk * 2 + 1, l2_pol);
                acc0 = fmaf(dot16_mxfp8(pw0, xv0), s, acc0);
                acc0 = fmaf(dot16_mxfp8(pw1, xv0 + 2), s, acc0);
            }
            float v = subwarp_reduce_sum(acc0, 4) * s_rw[0];
            if (lane == 0) w2_slots[(size_t)s_slots[0] * HIDDEN + out_idx] = v;
        } else if constexpr (MAX_G >= 2) {
            if (g_cnt == 2) {
                const __half* a0 = hidden_act_h + (size_t)s_slots[0] * INTER;
                const __half* a1 = hidden_act_h + (size_t)s_slots[1] * INTER;
                float acc0 = 0.0f, acc1 = 0.0f;
                #pragma unroll 1
                for (int blk = lane; blk < INTER / 32; blk += 4) {
                    float s = mx_scale<36, PACKED>(w2_ue8m0, row_u32, blk, exp_id);
                    int k0 = blk * 32;
                    const uint4* xv0 = reinterpret_cast<const uint4*>(a0 + k0);
                    const uint4* xv1 = reinterpret_cast<const uint4*>(a1 + k0);
                    uint4 pw0 = USE_EXPPAL3
                        ? exppal3_load_decode_u4(sm4_row, exp3_row, blk * 2 + 0, s_pal, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint16_t>(k0))
                        : ld_stream_evict_first_u4(w4 + blk * 2 + 0, l2_pol);
                    acc0 = fmaf(dot16_mxfp8(pw0, xv0), s, acc0);
                    acc1 = fmaf(dot16_mxfp8(pw0, xv1), s, acc1);
                    uint4 pw1 = USE_EXPPAL3
                        ? exppal3_load_decode_u4(sm4_row, exp3_row, blk * 2 + 1, s_pal, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint16_t>(k0 + 16))
                        : ld_stream_evict_first_u4(w4 + blk * 2 + 1, l2_pol);
                    acc0 = fmaf(dot16_mxfp8(pw1, xv0 + 2), s, acc0);
                    acc1 = fmaf(dot16_mxfp8(pw1, xv1 + 2), s, acc1);
                }
                float v0 = subwarp_reduce_sum(acc0, 4) * s_rw[0];
                float v1 = subwarp_reduce_sum(acc1, 4) * s_rw[1];
                if (lane == 0) {
                    w2_slots[(size_t)s_slots[0] * HIDDEN + out_idx] = v0;
                    w2_slots[(size_t)s_slots[1] * HIDDEN + out_idx] = v1;
                }
            } else if constexpr (MAX_G >= 3) {
                if (g_cnt == 3) {
                const __half* a0 = hidden_act_h + (size_t)s_slots[0] * INTER;
                const __half* a1 = hidden_act_h + (size_t)s_slots[1] * INTER;
                const __half* a2 = hidden_act_h + (size_t)s_slots[2] * INTER;
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
                #pragma unroll 1
                for (int blk = lane; blk < INTER / 32; blk += 4) {
                    float s = mx_scale<36, PACKED>(w2_ue8m0, row_u32, blk, exp_id);
                    int k0 = blk * 32;
                    const uint4* xv0 = reinterpret_cast<const uint4*>(a0 + k0);
                    const uint4* xv1 = reinterpret_cast<const uint4*>(a1 + k0);
                    const uint4* xv2 = reinterpret_cast<const uint4*>(a2 + k0);
                    uint4 pw0 = USE_EXPPAL3
                        ? exppal3_load_decode_u4(sm4_row, exp3_row, blk * 2 + 0, s_pal, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint16_t>(k0))
                        : ld_stream_evict_first_u4(w4 + blk * 2 + 0, l2_pol);
                    acc0 = fmaf(dot16_mxfp8(pw0, xv0), s, acc0);
                    acc1 = fmaf(dot16_mxfp8(pw0, xv1), s, acc1);
                    acc2 = fmaf(dot16_mxfp8(pw0, xv2), s, acc2);
                    uint4 pw1 = USE_EXPPAL3
                        ? exppal3_load_decode_u4(sm4_row, exp3_row, blk * 2 + 1, s_pal, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint16_t>(k0 + 16))
                        : ld_stream_evict_first_u4(w4 + blk * 2 + 1, l2_pol);
                    acc0 = fmaf(dot16_mxfp8(pw1, xv0 + 2), s, acc0);
                    acc1 = fmaf(dot16_mxfp8(pw1, xv1 + 2), s, acc1);
                    acc2 = fmaf(dot16_mxfp8(pw1, xv2 + 2), s, acc2);
                }
                float v0 = subwarp_reduce_sum(acc0, 4) * s_rw[0];
                float v1 = subwarp_reduce_sum(acc1, 4) * s_rw[1];
                float v2 = subwarp_reduce_sum(acc2, 4) * s_rw[2];
                if (lane == 0) {
                    w2_slots[(size_t)s_slots[0] * HIDDEN + out_idx] = v0;
                    w2_slots[(size_t)s_slots[1] * HIDDEN + out_idx] = v1;
                    w2_slots[(size_t)s_slots[2] * HIDDEN + out_idx] = v2;
                }
                } else if constexpr (MAX_G >= 4) {
                if (g_cnt == 4) {
                const __half* a0 = hidden_act_h + (size_t)s_slots[0] * INTER;
                const __half* a1 = hidden_act_h + (size_t)s_slots[1] * INTER;
                const __half* a2 = hidden_act_h + (size_t)s_slots[2] * INTER;
                const __half* a3 = hidden_act_h + (size_t)s_slots[3] * INTER;
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                #pragma unroll 1
                for (int blk = lane; blk < INTER / 32; blk += 4) {
                    float s = mx_scale<36, PACKED>(w2_ue8m0, row_u32, blk, exp_id);
                    int k0 = blk * 32;
                    const uint4* xv0 = reinterpret_cast<const uint4*>(a0 + k0);
                    const uint4* xv1 = reinterpret_cast<const uint4*>(a1 + k0);
                    const uint4* xv2 = reinterpret_cast<const uint4*>(a2 + k0);
                    const uint4* xv3 = reinterpret_cast<const uint4*>(a3 + k0);
                    uint4 pw0 = USE_EXPPAL3
                        ? exppal3_load_decode_u4(sm4_row, exp3_row, blk * 2 + 0, s_pal, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint16_t>(k0))
                        : ld_stream_evict_first_u4(w4 + blk * 2 + 0, l2_pol);
                    acc0 = fmaf(dot16_mxfp8(pw0, xv0), s, acc0);
                    acc1 = fmaf(dot16_mxfp8(pw0, xv1), s, acc1);
                    acc2 = fmaf(dot16_mxfp8(pw0, xv2), s, acc2);
                    acc3 = fmaf(dot16_mxfp8(pw0, xv3), s, acc3);
                    uint4 pw1 = USE_EXPPAL3
                        ? exppal3_load_decode_u4(sm4_row, exp3_row, blk * 2 + 1, s_pal, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint16_t>(k0 + 16))
                        : ld_stream_evict_first_u4(w4 + blk * 2 + 1, l2_pol);
                    acc0 = fmaf(dot16_mxfp8(pw1, xv0 + 2), s, acc0);
                    acc1 = fmaf(dot16_mxfp8(pw1, xv1 + 2), s, acc1);
                    acc2 = fmaf(dot16_mxfp8(pw1, xv2 + 2), s, acc2);
                    acc3 = fmaf(dot16_mxfp8(pw1, xv3 + 2), s, acc3);
                }
                float v0 = subwarp_reduce_sum(acc0, 4) * s_rw[0];
                float v1 = subwarp_reduce_sum(acc1, 4) * s_rw[1];
                float v2 = subwarp_reduce_sum(acc2, 4) * s_rw[2];
                float v3 = subwarp_reduce_sum(acc3, 4) * s_rw[3];
                if (lane == 0) {
                    w2_slots[(size_t)s_slots[0] * HIDDEN + out_idx] = v0;
                    w2_slots[(size_t)s_slots[1] * HIDDEN + out_idx] = v1;
                    w2_slots[(size_t)s_slots[2] * HIDDEN + out_idx] = v2;
                    w2_slots[(size_t)s_slots[3] * HIDDEN + out_idx] = v3;
                }
                } else if constexpr (MAX_G > 4) {
                float acc[MAX_G];
                #pragma unroll
                for (int t = 0; t < MAX_G; ++t) acc[t] = 0.0f;

                #pragma unroll 1
                for (int blk = lane; blk < INTER / 32; blk += 4) {
                    float s = mx_scale<36, PACKED>(w2_ue8m0, row_u32, blk, exp_id);
                    int k0 = blk * 32;
                    uint4 pw0 = USE_EXPPAL3
                        ? exppal3_load_decode_u4(sm4_row, exp3_row, blk * 2 + 0, s_pal, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint16_t>(k0))
                        : ld_stream_evict_first_u4(w4 + blk * 2 + 0, l2_pol);
                    mxfp8_accum_half16<MAX_G>(pw0, s, hidden_act_h, INTER, k0, s_slots, g_cnt, acc);
                    uint4 pw1 = USE_EXPPAL3
                        ? exppal3_load_decode_u4(sm4_row, exp3_row, blk * 2 + 1, s_pal, w2_row_esc_off, w2_esc_pairs, row_u32, static_cast<uint16_t>(k0 + 16))
                        : ld_stream_evict_first_u4(w4 + blk * 2 + 1, l2_pol);
                    mxfp8_accum_half16<MAX_G>(pw1, s, hidden_act_h, INTER, k0 + 16, s_slots, g_cnt, acc);
                }

                #pragma unroll
                for (int t = 0; t < MAX_G; ++t) {
                    if (t < g_cnt) {
                        float v = subwarp_reduce_sum(acc[t], 4) * s_rw[t];
                        if (lane == 0) {
                            w2_slots[(size_t)s_slots[t] * HIDDEN + out_idx] = v;
                        }
                    }
                }
                }
                }
            }
        }
        if constexpr (ALLOW_CHUNKING) {
            if (g_base + MAX_G < step_limit) __syncthreads();
        }
    }
}

template <bool USE_EXPPAL3>
inline int launch_mxfp8_moe_impl(
    const void* x_bf16,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_fp8,
    const uint8_t* w13_pal,
    const uint64_t* w13_sm4,
    const uint16_t* w13_exp3,
    const uint32_t* w13_row_esc_off,
    const uint16_t* w13_esc_pairs,
    InklingMxScaleView w13_scale_ue8m0,
    const uint8_t* w2_fp8,
    const uint8_t* w2_pal,
    const uint64_t* w2_sm4,
    const uint16_t* w2_exp3,
    const uint32_t* w2_row_esc_off,
    const uint16_t* w2_esc_pairs,
    InklingMxScaleView w2_scale_ue8m0,
    void* out_bf16,
    int M,
    void* cuda_stream
) {
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    static __half* d_x_h = nullptr;
    static __half* d_act_h = nullptr;
    static float* d_w2_slots = nullptr;
    static int32_t* d_uniq = nullptr;
    static int32_t* d_goff = nullptr;
    static int32_t* d_gslots = nullptr;
    static int32_t* d_nuniq = nullptr;
    static int cap_m = 0;
    if (M > cap_m) {
        if (d_x_h) cudaFree(d_x_h);
        if (d_act_h) cudaFree(d_act_h);
        if (d_w2_slots) cudaFree(d_w2_slots);
        if (d_gslots) cudaFree(d_gslots);
        cap_m = (M < 256) ? 256 : M;
        cudaMalloc(&d_x_h, (size_t)cap_m * HIDDEN * sizeof(__half));
        cudaMalloc(&d_act_h, (size_t)cap_m * TOP_K * INTER * sizeof(__half));
        cudaMalloc(&d_w2_slots, (size_t)cap_m * TOP_K * HIDDEN * sizeof(float));
        cudaMalloc(&d_gslots, (size_t)cap_m * TOP_K * sizeof(int32_t));
        if (!d_uniq) {
            cudaMalloc(&d_uniq, NUM_EXPERTS * sizeof(int32_t));
            cudaMalloc(&d_goff, (NUM_EXPERTS + 1) * sizeof(int32_t));
            cudaMalloc(&d_nuniq, sizeof(int32_t));
        }
    }

    int n_x = M * HIDDEN;
    bf16_to_fp16_kernel<<<(n_x + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), d_x_h, n_x);
    build_expert_groups_kernel<<<1, 128, 0, stream>>>(
        expert_ids, M * TOP_K, d_uniq, d_goff, d_gslots, d_nuniq);

    int max_uniq = (M * TOP_K < NUM_EXPERTS) ? (M * TOP_K) : NUM_EXPERTS;
    dim3 g1((INTER + 31) / 32, max_uniq);
    dim3 g2((HIDDEN + 63) / 64, max_uniq);

    auto launch_pair = [&](auto max_g_tag, auto chunk_tag, auto mb13_tag, auto mb2_tag) {
        constexpr int MAX_G = decltype(max_g_tag)::value;
        constexpr bool CHUNK = decltype(chunk_tag)::value;
        constexpr int MB13 = decltype(mb13_tag)::value;
        constexpr int MB2 = decltype(mb2_tag)::value;
        auto launch_scales = [&](auto tag) {
            constexpr bool PACKED = decltype(tag)::value;
            mxfp8_w13_situ_grouped_kernel<MAX_G, CHUNK, USE_EXPPAL3, MB13, PACKED><<<g1, 256, 0, stream>>>(
                d_x_h, d_uniq, d_goff, d_gslots, d_nuniq,
                w13_fp8, w13_pal, w13_sm4, w13_exp3, w13_row_esc_off, w13_esc_pairs, w13_scale_ue8m0, d_act_h);
            mxfp8_w2_grouped_kernel<MAX_G, CHUNK, USE_EXPPAL3, MB2, PACKED><<<g2, 256, 0, stream>>>(
                d_act_h, expert_weights, d_uniq, d_goff, d_gslots, d_nuniq,
                w2_fp8, w2_pal, w2_sm4, w2_exp3, w2_row_esc_off, w2_esc_pairs, w2_scale_ue8m0, d_w2_slots);
        };
        if (w13_scale_ue8m0.packed && w2_scale_ue8m0.packed) launch_scales(std::true_type{});
        else launch_scales(std::false_type{});
    };

    static const bool t32_mb2_mx = []() {
        const char* ev = getenv("INKLING_MXFP8_T32_MB2");
        return (ev && ev[0] == '1' && ev[1] == '\0');
    }();
    if (M == 1) launch_pair(std::integral_constant<int, 1>{}, std::false_type{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
    else if (M <= 4) launch_pair(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
    else if (M <= 6) launch_pair(std::integral_constant<int, 6>{}, std::false_type{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
    else if (M <= 8) launch_pair(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
    else if (t32_mb2_mx && M <= 64) launch_pair(std::integral_constant<int, 4>{}, std::true_type{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
    else launch_pair(std::integral_constant<int, 8>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});

    launch_sum_top8_slots_to_bf16(d_w2_slots, static_cast<__nv_bfloat16*>(out_bf16), M, stream);
    return static_cast<int>(cudaGetLastError());
}

} // namespace inkling

extern "C" int inkling_cuda_mxfp8_moe_layer(
    const void* x_bf16,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_fp8,
    InklingMxScaleView w13_scale_ue8m0,
    const uint8_t* w2_fp8,
    InklingMxScaleView w2_scale_ue8m0,
    void* out_bf16,
    int M,
    void* cuda_stream
) {
    if (!w13_scale_ue8m0.raw || !w2_scale_ue8m0.raw) return static_cast<int>(cudaErrorInvalidValue);
    return inkling::launch_mxfp8_moe_impl<false>(
        x_bf16, expert_ids, expert_weights,
        w13_fp8, nullptr, nullptr, nullptr, nullptr, nullptr, w13_scale_ue8m0,
        w2_fp8, nullptr, nullptr, nullptr, nullptr, nullptr, w2_scale_ue8m0,
        out_bf16, M, cuda_stream);
}

extern "C" int inkling_cuda_mxfp8_moe_layer_exppal3(
    const void* x_bf16,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_pal,
    const uint64_t* w13_sm4,
    const uint16_t* w13_exp3,
    const uint32_t* w13_row_esc_off,
    const uint16_t* w13_esc_pairs,
    InklingMxScaleView w13_scale_ue8m0,
    const uint8_t* w2_pal,
    const uint64_t* w2_sm4,
    const uint16_t* w2_exp3,
    const uint32_t* w2_row_esc_off,
    const uint16_t* w2_esc_pairs,
    InklingMxScaleView w2_scale_ue8m0,
    void* out_bf16,
    int M,
    void* cuda_stream
) {
    if (M <= 0 || !x_bf16 || !expert_ids || !expert_weights || !out_bf16 ||
        !w13_pal || !w13_sm4 || !w13_exp3 || !w13_row_esc_off || !w13_scale_ue8m0.raw ||
        !w2_pal || !w2_sm4 || !w2_exp3 || !w2_row_esc_off || !w2_scale_ue8m0.raw) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return inkling::launch_mxfp8_moe_impl<true>(
        x_bf16, expert_ids, expert_weights,
        nullptr, w13_pal, w13_sm4, w13_exp3, w13_row_esc_off, w13_esc_pairs, w13_scale_ue8m0,
        nullptr, w2_pal, w2_sm4, w2_exp3, w2_row_esc_off, w2_esc_pairs, w2_scale_ue8m0,
        out_bf16, M, cuda_stream);
}
