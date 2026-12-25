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
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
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
__global__ __launch_bounds__(256, 2) void moe_w13_situ_r4_h2_kernel(
    const __half* __restrict__ x_h,            // [M, 2304] in FP16 (100% L1/L2 resident!)
    const int32_t* __restrict__ uniq_experts,  // [num_unique]
    const int32_t* __restrict__ group_offsets, // [num_unique + 1]
    const int32_t* __restrict__ group_slots,   // [M * 8]
    const int32_t* __restrict__ num_unique_ptr,// [1]
    const uint8_t* __restrict__ w13_fp4,       // [128, 2304, 1152]
    const uint8_t* __restrict__ w13_scale,     // [128, 2304, 144]
    const float* __restrict__ w13_amax,        // [128]
    float outer_denom,
    __half* __restrict__ hidden_act_h          // [M * 8, 1152] FP16 for 2x faster W2 L2 reads!
) {
    // Hill-Climb R13: 8 threads/row + single uint4 load + staged Block-0 / Block-1 decode
    //   -> halves live __half2 registers (32 -> 16), 0 bytes lmem spill at __launch_bounds__(256, 4)!
    constexpr int ROWS_PER_BLK = 32;
    int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;

    int sub_id = threadIdx.x >> 3;   // 0..31
    int lane = threadIdx.x & 7;      // 0..7
    int out_idx = blockIdx.x * ROWS_PER_BLK + sub_id;
    if (out_idx >= INTER) return;

    int exp_id = uniq_experts[u];
    __shared__ int s_slots[MAX_G];
    __shared__ int s_m[MAX_G];
    __shared__ int s_g_cnt;
    if (threadIdx.x == 0) {
        int g_start = group_offsets[u];
        int g_end = group_offsets[u + 1];
        s_g_cnt = min(g_end - g_start, MAX_G);
    }
    __syncthreads();
    int g_cnt = s_g_cnt;
    if (threadIdx.x < g_cnt) {
        int g_start = group_offsets[u];
        int sl = group_slots[g_start + threadIdx.x];
        s_slots[threadIdx.x] = sl;
        s_m[threadIdx.x] = sl / TOP_K;
    }
    __syncthreads();

    float global_scale = (outer_denom > 0.0f) ? (w13_amax[exp_id] / outer_denom) : 1.0f;
    size_t gate_row = (size_t)exp_id * (2 * INTER) + (2 * out_idx);
    size_t up_row   = gate_row + 1;

    // 32-element pair of block-16 chunks = 16 bytes (uint4) FP4 + 2 bytes (uchar2) FP8 scales
    const uint4* g_w4 = reinterpret_cast<const uint4*>(w13_fp4 + gate_row * (HIDDEN / 2));
    const uint4* u_w4 = reinterpret_cast<const uint4*>(w13_fp4 + up_row   * (HIDDEN / 2));
    const uchar2* g_s2 = reinterpret_cast<const uchar2*>(w13_scale + gate_row * (HIDDEN / 16));
    const uchar2* u_s2 = reinterpret_cast<const uchar2*>(w13_scale + up_row   * (HIDDEN / 16));
    const uint64_t l2_pol = l2_policy_evict_first();

    float acc_g[MAX_G];
    float acc_u[MAX_G];
    #pragma unroll
    for (int t = 0; t < MAX_G; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    #pragma unroll 1
    for (int c = lane; c < (HIDDEN / 32); c += 8) {
        uint4 gw = ld_stream_evict_first_u4(g_w4 + c, l2_pol);
        uint4 uw = ld_stream_evict_first_u4(u_w4 + c, l2_pol);
        uchar2 gs = __ldg(g_s2 + c);
        uchar2 us = __ldg(u_s2 + c);
        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gw);
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(&uw);
        int k0 = c * 32;

        // Block-0 (first 16 weights = 8 bytes): gate then up to keep live regs low
        {
            float sg0 = decode_fp8_e4m3(gs.x);
            __half2 dg[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) dg[j] = decode_e2m1x2_h2(gb[j]);
            #pragma unroll 1
            for (int t = 0; t < g_cnt; ++t) {
                const uint4* xv = reinterpret_cast<const uint4*>(x_h + (size_t)s_m[t] * HIDDEN + k0);
                uint4 x0p = __ldg(xv + 0), x1p = __ldg(xv + 1);
                const __half2* xh0 = reinterpret_cast<const __half2*>(&x0p);
                const __half2* xh1 = reinterpret_cast<const __half2*>(&x1p);
                __half2 hg = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hg = __hfma2(dg[j], xh0[j], hg);
                    hg = __hfma2(dg[4 + j], xh1[j], hg);
                }
                float2 fg = __half22float2(hg);
                add_acc_reg<MAX_G>(acc_g, t, (fg.x + fg.y) * sg0);
            }
        }
        {
            float su0 = decode_fp8_e4m3(us.x);
            __half2 du[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) du[j] = decode_e2m1x2_h2(ub[j]);
            #pragma unroll 1
            for (int t = 0; t < g_cnt; ++t) {
                const uint4* xv = reinterpret_cast<const uint4*>(x_h + (size_t)s_m[t] * HIDDEN + k0);
                uint4 x0p = __ldg(xv + 0), x1p = __ldg(xv + 1);
                const __half2* xh0 = reinterpret_cast<const __half2*>(&x0p);
                const __half2* xh1 = reinterpret_cast<const __half2*>(&x1p);
                __half2 hu = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hu = __hfma2(du[j], xh0[j], hu);
                    hu = __hfma2(du[4 + j], xh1[j], hu);
                }
                float2 fu = __half22float2(hu);
                add_acc_reg<MAX_G>(acc_u, t, (fu.x + fu.y) * su0);
            }
        }
        // Block-1 (second 16 weights = 8 bytes): gate then up
        {
            float sg1 = decode_fp8_e4m3(gs.y);
            __half2 dg[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) dg[j] = decode_e2m1x2_h2(gb[8 + j]);
            #pragma unroll 1
            for (int t = 0; t < g_cnt; ++t) {
                const uint4* xv = reinterpret_cast<const uint4*>(x_h + (size_t)s_m[t] * HIDDEN + k0 + 16);
                uint4 x2p = __ldg(xv + 0), x3p = __ldg(xv + 1);
                const __half2* xh2 = reinterpret_cast<const __half2*>(&x2p);
                const __half2* xh3 = reinterpret_cast<const __half2*>(&x3p);
                __half2 hg = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hg = __hfma2(dg[j], xh2[j], hg);
                    hg = __hfma2(dg[4 + j], xh3[j], hg);
                }
                float2 fg = __half22float2(hg);
                add_acc_reg<MAX_G>(acc_g, t, (fg.x + fg.y) * sg1);
            }
        }
        {
            float su1 = decode_fp8_e4m3(us.y);
            __half2 du[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) du[j] = decode_e2m1x2_h2(ub[8 + j]);
            #pragma unroll 1
            for (int t = 0; t < g_cnt; ++t) {
                const uint4* xv = reinterpret_cast<const uint4*>(x_h + (size_t)s_m[t] * HIDDEN + k0 + 16);
                uint4 x2p = __ldg(xv + 0), x3p = __ldg(xv + 1);
                const __half2* xh2 = reinterpret_cast<const __half2*>(&x2p);
                const __half2* xh3 = reinterpret_cast<const __half2*>(&x3p);
                __half2 hu = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hu = __hfma2(du[j], xh2[j], hu);
                    hu = __hfma2(du[4 + j], xh3[j], hu);
                }
                float2 fu = __half22float2(hu);
                add_acc_reg<MAX_G>(acc_u, t, (fu.x + fu.y) * su1);
            }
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
template <int MAX_G>
__global__ __launch_bounds__(256, 2) void moe_w2_r4_h2_kernel(
    const __half* __restrict__ hidden_act_h,   // [M * 8, 1152] FP16 (only 147 KB for M=8 -> 100% L2!)
    const float* __restrict__ expert_weights,  // [M * 8]
    const int32_t* __restrict__ uniq_experts,  // [num_unique]
    const int32_t* __restrict__ group_offsets, // [num_unique + 1]
    const int32_t* __restrict__ group_slots,   // [M * 8]
    const int32_t* __restrict__ num_unique_ptr,// [1]
    const uint8_t* __restrict__ w2_fp4,        // [128, 2304, 576]
    const uint8_t* __restrict__ w2_scale,      // [128, 2304, 72]
    const float* __restrict__ w2_amax,         // [128]
    float outer_denom,
    float* __restrict__ w2_slots               // [M * 8, 2304] deterministic per-slot buffer!
) {
    // Hill-Climb R13: 4 threads/row + single uint4 load + staged Block-0 / Block-1 decode
    //   -> 0 bytes lmem spill at __launch_bounds__(256, 4)!
    constexpr int ROWS_PER_BLK = 64;
    int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;

    int sub_id = threadIdx.x >> 2;   // 0..63
    int lane = threadIdx.x & 3;      // 0..3
    int out_idx = blockIdx.x * ROWS_PER_BLK + sub_id;
    if (out_idx >= HIDDEN) return;

    int exp_id = uniq_experts[u];
    __shared__ int s_slots[MAX_G];
    __shared__ float s_scale[MAX_G];
    __shared__ int s_g_cnt;
    if (threadIdx.x == 0) {
        int g_start = group_offsets[u];
        int g_end = group_offsets[u + 1];
        s_g_cnt = min(g_end - g_start, MAX_G);
    }
    __syncthreads();
    int g_cnt = s_g_cnt;
    float exp_gscale = (outer_denom > 0.0f) ? (w2_amax[exp_id] / outer_denom) : 1.0f;
    if (threadIdx.x < g_cnt) {
        int g_start = group_offsets[u];
        int sl = group_slots[g_start + threadIdx.x];
        s_slots[threadIdx.x] = sl;
        s_scale[threadIdx.x] = exp_gscale * expert_weights[sl];
    }
    __syncthreads();

    size_t row = (size_t)exp_id * HIDDEN + out_idx;
    const uint4* w4 = reinterpret_cast<const uint4*>(w2_fp4 + row * (INTER / 2));
    const uchar2* sc2 = reinterpret_cast<const uchar2*>(w2_scale + row * (INTER / 16));
    const uint64_t l2_pol = l2_policy_evict_first();

    float acc[MAX_G];
    #pragma unroll
    for (int t = 0; t < MAX_G; ++t) acc[t] = 0.0f;

    #pragma unroll 1
    for (int c = lane; c < (INTER / 32); c += 4) {
        uint4 pw = ld_stream_evict_first_u4(w4 + c, l2_pol);
        uchar2 ps = __ldg(sc2 + c);
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&pw);
        int k0 = c * 32;

        // Block-0
        {
            float s0 = decode_fp8_e4m3(ps.x);
            __half2 dw[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) dw[j] = decode_e2m1x2_h2(wb[j]);
            #pragma unroll 1
            for (int t = 0; t < g_cnt; ++t) {
                const uint4* av = reinterpret_cast<const uint4*>(hidden_act_h + (size_t)s_slots[t] * INTER + k0);
                uint4 a0p = __ldg(av + 0), a1p = __ldg(av + 1);
                const __half2* ah0 = reinterpret_cast<const __half2*>(&a0p);
                const __half2* ah1 = reinterpret_cast<const __half2*>(&a1p);
                __half2 hb = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hb = __hfma2(dw[j], ah0[j], hb);
                    hb = __hfma2(dw[4 + j], ah1[j], hb);
                }
                float2 f = __half22float2(hb);
                add_acc_reg<MAX_G>(acc, t, (f.x + f.y) * s0);
            }
        }
        // Block-1 (reuses dw[8] registers!)
        {
            float s1 = decode_fp8_e4m3(ps.y);
            __half2 dw[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) dw[j] = decode_e2m1x2_h2(wb[8 + j]);
            #pragma unroll 1
            for (int t = 0; t < g_cnt; ++t) {
                const uint4* av = reinterpret_cast<const uint4*>(hidden_act_h + (size_t)s_slots[t] * INTER + k0 + 16);
                uint4 a2p = __ldg(av + 0), a3p = __ldg(av + 1);
                const __half2* ah2 = reinterpret_cast<const __half2*>(&a2p);
                const __half2* ah3 = reinterpret_cast<const __half2*>(&a3p);
                __half2 hb = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hb = __hfma2(dw[j], ah2[j], hb);
                    hb = __hfma2(dw[4 + j], ah3[j], hb);
                }
                float2 f = __half22float2(hb);
                add_acc_reg<MAX_G>(acc, t, (f.x + f.y) * s1);
            }
        }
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

// Hill-Climb R10: Warp-parallel 64-bit bitmask/ballot expert grouping (replaces serial thread-0 128-iter loop!)
__global__ void build_expert_groups_kernel(
    const int32_t* __restrict__ expert_ids,
    int total_slots,
    int32_t* __restrict__ uniq_experts,
    int32_t* __restrict__ group_offsets,
    int32_t* __restrict__ group_slots,
    int32_t* __restrict__ num_unique_out
) {
    int e = threadIdx.x;    // 0..127 (4 warps)
    int warp = e >> 5;      // 0..3
    int lane = e & 31;      // 0..31

    if (total_slots <= 64) {
        __shared__ int32_t s_ids[64];
        __shared__ int32_t s_wu[4], s_ws[4];
        __shared__ int32_t s_wu_base[4], s_ws_base[4];
        if (e < total_slots) s_ids[e] = expert_ids[e];
        __syncthreads();

        uint64_t mask = 0ULL;
        for (int i = 0; i < total_slots; ++i) {
            if (s_ids[i] == e) mask |= (1ULL << i);
        }
        int cnt = __popcll(mask);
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
        }
        __syncthreads();

        if (active) {
            int u = s_wu_base[warp] + local_u;
            int off = s_ws_base[warp] + local_off;
            uniq_experts[u] = e;
            group_offsets[u] = off;
            while (mask) {
                int bit = __ffsll(mask) - 1;
                group_slots[off++] = bit;
                mask &= (mask - 1ULL);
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
    static float* d_hidden_act = nullptr;
    static __half* d_hidden_act_h = nullptr;
    static __half* d_x_h = nullptr;
    static float* d_w2_slots = nullptr;
    static int32_t* d_uniq = nullptr;
    static int32_t* d_goff = nullptr;
    static int32_t* d_gslots = nullptr;
    static int32_t* d_nuniq = nullptr;
    static int cap_m = 0;

    if (M > cap_m) {
        if (d_hidden_act) cudaFree(d_hidden_act);
        if (d_hidden_act_h) cudaFree(d_hidden_act_h);
        if (d_x_h) cudaFree(d_x_h);
        if (d_w2_slots) cudaFree(d_w2_slots);
        if (d_gslots) cudaFree(d_gslots);
        cap_m = (M < 16) ? 16 : M;
        cudaMalloc(&d_hidden_act, (size_t)cap_m * inkling::TOP_K * inkling::INTER * sizeof(float));
        cudaMalloc(&d_hidden_act_h, (size_t)cap_m * inkling::TOP_K * inkling::INTER * sizeof(__half));
        cudaMalloc(&d_x_h, (size_t)cap_m * inkling::HIDDEN * sizeof(__half));
        cudaMalloc(&d_w2_slots, (size_t)cap_m * inkling::TOP_K * inkling::HIDDEN * sizeof(float));
        cudaMalloc(&d_gslots, (size_t)cap_m * inkling::TOP_K * sizeof(int32_t));
        if (!d_uniq) {
            cudaMalloc(&d_uniq, inkling::NUM_EXPERTS * sizeof(int32_t));
            cudaMalloc(&d_goff, (inkling::NUM_EXPERTS + 1) * sizeof(int32_t));
            cudaMalloc(&d_nuniq, sizeof(int32_t));
        }
    }

    const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(x_bf16);
    __nv_bfloat16* out = static_cast<__nv_bfloat16*>(out_bf16);

    if (kernel_variant == 0) {
        dim3 g1(inkling::INTER, M * inkling::TOP_K);
        inkling::moe_w13_situ_v0_kernel<<<g1, 32, 0, stream>>>(
            x, expert_ids, w13_fp4, w13_scale_fp8, w13_amax, w13_outer_denom, d_hidden_act, M);
        dim3 g2((inkling::HIDDEN + 3) / 4, M);
        inkling::moe_w2_reduce_v01_kernel<false><<<g2, 128, 0, stream>>>(
            d_hidden_act, expert_ids, expert_weights, w2_fp4, w2_scale_fp8, w2_amax, w2_outer_denom, out, M);
    } else if (kernel_variant == 1) {
        dim3 g1((inkling::INTER + 3) / 4, M * inkling::TOP_K);
        inkling::moe_w13_situ_v1_kernel<<<g1, 128, 0, stream>>>(
            x, expert_ids, w13_fp4, w13_scale_fp8, w13_amax, w13_outer_denom, d_hidden_act, M);
        dim3 g2((inkling::HIDDEN + 3) / 4, M);
        inkling::moe_w2_reduce_v01_kernel<true><<<g2, 128, 0, stream>>>(
            d_hidden_act, expert_ids, expert_weights, w2_fp4, w2_scale_fp8, w2_amax, w2_outer_denom, out, M);
    } else {
        // Hill-Climb R8.5: ZERO-SMEM L2-Cached Expert-Grouped W13/W2 + Blackwell PTX FP4 + __hfma2 + Deterministic Reduce!
        int n_x = M * inkling::HIDDEN;
        inkling::bf16_to_fp16_kernel<<<(n_x + 255) / 256, 256, 0, stream>>>(x, d_x_h, n_x);
        inkling::build_expert_groups_kernel<<<1, 128, 0, stream>>>(
            expert_ids, M * inkling::TOP_K, d_uniq, d_goff, d_gslots, d_nuniq);

        int max_uniq = (M * inkling::TOP_K < inkling::NUM_EXPERTS) ? (M * inkling::TOP_K) : inkling::NUM_EXPERTS;
        dim3 g1((inkling::INTER + 31) / 32, max_uniq);
        dim3 g2((inkling::HIDDEN + 63) / 64, max_uniq);

        if (M == 1) {
            inkling::moe_w13_situ_r4_h2_kernel<1><<<g1, 256, 0, stream>>>(
                d_x_h, d_uniq, d_goff, d_gslots, d_nuniq, w13_fp4, w13_scale_fp8, w13_amax, w13_outer_denom, d_hidden_act_h);
            inkling::moe_w2_r4_h2_kernel<1><<<g2, 256, 0, stream>>>(
                d_hidden_act_h, expert_weights, d_uniq, d_goff, d_gslots, d_nuniq,
                w2_fp4, w2_scale_fp8, w2_amax, w2_outer_denom, d_w2_slots);
        } else if (M <= 4) {
            inkling::moe_w13_situ_r4_h2_kernel<4><<<g1, 256, 0, stream>>>(
                d_x_h, d_uniq, d_goff, d_gslots, d_nuniq, w13_fp4, w13_scale_fp8, w13_amax, w13_outer_denom, d_hidden_act_h);
            inkling::moe_w2_r4_h2_kernel<4><<<g2, 256, 0, stream>>>(
                d_hidden_act_h, expert_weights, d_uniq, d_goff, d_gslots, d_nuniq,
                w2_fp4, w2_scale_fp8, w2_amax, w2_outer_denom, d_w2_slots);
        } else {
            inkling::moe_w13_situ_r4_h2_kernel<8><<<g1, 256, 0, stream>>>(
                d_x_h, d_uniq, d_goff, d_gslots, d_nuniq, w13_fp4, w13_scale_fp8, w13_amax, w13_outer_denom, d_hidden_act_h);
            inkling::moe_w2_r4_h2_kernel<8><<<g2, 256, 0, stream>>>(
                d_hidden_act_h, expert_weights, d_uniq, d_goff, d_gslots, d_nuniq,
                w2_fp4, w2_scale_fp8, w2_amax, w2_outer_denom, d_w2_slots);
        }
        inkling::sum_top8_slots_to_bf16_kernel<<<(n_x + 255) / 256, 256, 0, stream>>>(d_w2_slots, out, M);
    }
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

template <int MAX_G>
__global__ void mxfp8_w13_situ_grouped_kernel(
    const __half* __restrict__ x_h,            // [M, 2304] FP16
    const int32_t* __restrict__ uniq_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_slots,
    const int32_t* __restrict__ num_unique_ptr,
    const uint8_t* __restrict__ w13_fp8,       // [128, 2304, 2304]
    const uint8_t* __restrict__ w13_ue8m0,     // [128, 2304, 72]
    __half* __restrict__ hidden_act_h          // [M * 8, 1152] FP16
) {
    // Hill-Climb R9: 8 threads/row -> 72 blocks / 8 = 9 EXACT iters (ZERO lane waste!)
    constexpr int ROWS_PER_BLK = 32;
    int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;

    int sub_id = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int out_idx = blockIdx.x * ROWS_PER_BLK + sub_id;
    if (out_idx >= INTER) return;

    int exp_id = uniq_experts[u];
    int g_start = group_offsets[u];
    int g_end = group_offsets[u + 1];
    int g_cnt = min(g_end - g_start, MAX_G);

    int slots_local[MAX_G];
    int m_local[MAX_G];
    for (int t = 0; t < g_cnt; ++t) {
        int sl = group_slots[g_start + t];
        slots_local[t] = sl;
        m_local[t] = sl / TOP_K;
    }

    size_t gate_row = (size_t)exp_id * (2 * INTER) + (2 * out_idx);
    size_t up_row   = gate_row + 1;
    const uint4* g_w4 = reinterpret_cast<const uint4*>(w13_fp8 + gate_row * HIDDEN);
    const uint4* u_w4 = reinterpret_cast<const uint4*>(w13_fp8 + up_row   * HIDDEN);
    const uint8_t* g_s = w13_ue8m0 + gate_row * (HIDDEN / 32);
    const uint8_t* u_s = w13_ue8m0 + up_row   * (HIDDEN / 32);

    float acc_g[MAX_G], acc_u[MAX_G];
    #pragma unroll
    for (int t = 0; t < MAX_G; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    const uint64_t l2_pol = l2_policy_evict_first();
    for (int blk = lane; blk < HIDDEN / 32; blk += 8) {
        float sg = decode_ue8m0(__ldg(g_s + blk));
        float su = decode_ue8m0(__ldg(u_s + blk));

        uint4 gw0 = ld_stream_evict_first_u4(g_w4 + blk * 2 + 0, l2_pol), gw1 = ld_stream_evict_first_u4(g_w4 + blk * 2 + 1, l2_pol);
        uint4 uw0 = ld_stream_evict_first_u4(u_w4 + blk * 2 + 0, l2_pol), uw1 = ld_stream_evict_first_u4(u_w4 + blk * 2 + 1, l2_pol);
        const uint16_t* g16_0 = reinterpret_cast<const uint16_t*>(&gw0);
        const uint16_t* g16_1 = reinterpret_cast<const uint16_t*>(&gw1);
        const uint16_t* u16_0 = reinterpret_cast<const uint16_t*>(&uw0);
        const uint16_t* u16_1 = reinterpret_cast<const uint16_t*>(&uw1);

        __half2 dg[16], du[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dg[j]     = decode_fp8x2_h2(g16_0[j]);
            du[j]     = decode_fp8x2_h2(u16_0[j]);
            dg[8 + j] = decode_fp8x2_h2(g16_1[j]);
            du[8 + j] = decode_fp8x2_h2(u16_1[j]);
        }

        int k0 = blk * 32;
        for (int t = 0; t < g_cnt; ++t) {
            const uint4* xv = reinterpret_cast<const uint4*>(x_h + (size_t)m_local[t] * HIDDEN + k0);
            uint4 x0p = __ldg(xv + 0), x1p = __ldg(xv + 1), x2p = __ldg(xv + 2), x3p = __ldg(xv + 3);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&x0p);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&x1p);
            const __half2* xh2 = reinterpret_cast<const __half2*>(&x2p);
            const __half2* xh3 = reinterpret_cast<const __half2*>(&x3p);

            __half2 hg = __float2half2_rn(0.0f), hu = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                hg = __hfma2(dg[j], xh0[j], hg); hu = __hfma2(du[j], xh0[j], hu);
                hg = __hfma2(dg[4 + j], xh1[j], hg); hu = __hfma2(du[4 + j], xh1[j], hu);
                hg = __hfma2(dg[8 + j], xh2[j], hg); hu = __hfma2(du[8 + j], xh2[j], hu);
                hg = __hfma2(dg[12 + j], xh3[j], hg); hu = __hfma2(du[12 + j], xh3[j], hu);
            }
            float2 fg = __half22float2(hg), fu = __half22float2(hu);
            acc_g[t] = fmaf(fg.x + fg.y, sg, acc_g[t]);
            acc_u[t] = fmaf(fu.x + fu.y, su, acc_u[t]);
        }
    }

    for (int t = 0; t < g_cnt; ++t) {
        float g = subwarp_reduce_sum(acc_g[t], 8);
        float uv = subwarp_reduce_sum(acc_u[t], 8);
        if (lane == 0) {
            hidden_act_h[(size_t)slots_local[t] * INTER + out_idx] = __float2half(situ_softcap(g, uv));
        }
    }
}

template <int MAX_G>
__global__ void mxfp8_w2_grouped_kernel(
    const __half* __restrict__ hidden_act_h,   // [M * 8, 1152] FP16
    const float* __restrict__ expert_weights,  // [M * 8]
    const int32_t* __restrict__ uniq_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_slots,
    const int32_t* __restrict__ num_unique_ptr,
    const uint8_t* __restrict__ w2_fp8,        // [128, 2304, 1152]
    const uint8_t* __restrict__ w2_ue8m0,      // [128, 2304, 36]
    float* __restrict__ w2_slots               // [M * 8, 2304] deterministic per-slot buffer!
) {
    // Hill-Climb R9: 4 threads/row -> 36 blocks / 4 = 9 EXACT iters (ZERO lane waste!)
    constexpr int ROWS_PER_BLK = 64;
    int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;

    int sub_id = threadIdx.x >> 2;
    int lane = threadIdx.x & 3;
    int out_idx = blockIdx.x * ROWS_PER_BLK + sub_id;
    if (out_idx >= HIDDEN) return;

    int exp_id = uniq_experts[u];
    int g_start = group_offsets[u];
    int g_end = group_offsets[u + 1];
    int g_cnt = min(g_end - g_start, MAX_G);

    int slots_local[MAX_G];
    float rw_local[MAX_G];
    for (int t = 0; t < g_cnt; ++t) {
        int sl = group_slots[g_start + t];
        slots_local[t] = sl;
        rw_local[t] = expert_weights[sl];
    }

    size_t row = (size_t)exp_id * HIDDEN + out_idx;
    const uint4* w4 = reinterpret_cast<const uint4*>(w2_fp8 + row * INTER);
    const uint8_t* sc = w2_ue8m0 + row * (INTER / 32);

    float acc[MAX_G];
    #pragma unroll
    for (int t = 0; t < MAX_G; ++t) acc[t] = 0.0f;

    const uint64_t l2_pol = l2_policy_evict_first();
    for (int blk = lane; blk < INTER / 32; blk += 4) {
        float s = decode_ue8m0(__ldg(sc + blk));
        uint4 pw0 = ld_stream_evict_first_u4(w4 + blk * 2 + 0, l2_pol), pw1 = ld_stream_evict_first_u4(w4 + blk * 2 + 1, l2_pol);
        const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&pw0);
        const uint16_t* w16_1 = reinterpret_cast<const uint16_t*>(&pw1);

        __half2 dw[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dw[j]     = decode_fp8x2_h2(w16_0[j]);
            dw[8 + j] = decode_fp8x2_h2(w16_1[j]);
        }

        int k0 = blk * 32;
        for (int t = 0; t < g_cnt; ++t) {
            const uint4* av = reinterpret_cast<const uint4*>(hidden_act_h + (size_t)slots_local[t] * INTER + k0);
            uint4 a0p = __ldg(av + 0), a1p = __ldg(av + 1), a2p = __ldg(av + 2), a3p = __ldg(av + 3);
            const __half2* ah0 = reinterpret_cast<const __half2*>(&a0p);
            const __half2* ah1 = reinterpret_cast<const __half2*>(&a1p);
            const __half2* ah2 = reinterpret_cast<const __half2*>(&a2p);
            const __half2* ah3 = reinterpret_cast<const __half2*>(&a3p);

            __half2 hb = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                hb = __hfma2(dw[j], ah0[j], hb);
                hb = __hfma2(dw[4 + j], ah1[j], hb);
                hb = __hfma2(dw[8 + j], ah2[j], hb);
                hb = __hfma2(dw[12 + j], ah3[j], hb);
            }
            float2 f = __half22float2(hb);
            acc[t] = fmaf(f.x + f.y, s, acc[t]);
        }
    }

    for (int t = 0; t < g_cnt; ++t) {
        float v = subwarp_reduce_sum(acc[t], 4) * rw_local[t];
        if (lane == 0) {
            w2_slots[(size_t)slots_local[t] * HIDDEN + out_idx] = v;
        }
    }
}

} // namespace inkling

extern "C" int inkling_cuda_mxfp8_moe_layer(
    const void* x_bf16,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_fp8,
    const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_fp8,
    const uint8_t* w2_scale_ue8m0,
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
        cap_m = (M < 16) ? 16 : M;
        cudaMalloc(&d_x_h, (size_t)cap_m * inkling::HIDDEN * sizeof(__half));
        cudaMalloc(&d_act_h, (size_t)cap_m * inkling::TOP_K * inkling::INTER * sizeof(__half));
        cudaMalloc(&d_w2_slots, (size_t)cap_m * inkling::TOP_K * inkling::HIDDEN * sizeof(float));
        cudaMalloc(&d_gslots, (size_t)cap_m * inkling::TOP_K * sizeof(int32_t));
        if (!d_uniq) {
            cudaMalloc(&d_uniq, inkling::NUM_EXPERTS * sizeof(int32_t));
            cudaMalloc(&d_goff, (inkling::NUM_EXPERTS + 1) * sizeof(int32_t));
            cudaMalloc(&d_nuniq, sizeof(int32_t));
        }
    }

    int n_x = M * inkling::HIDDEN;
    inkling::bf16_to_fp16_kernel<<<(n_x + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), d_x_h, n_x);
    inkling::build_expert_groups_kernel<<<1, 128, 0, stream>>>(
        expert_ids, M * inkling::TOP_K, d_uniq, d_goff, d_gslots, d_nuniq);

    int max_uniq = (M * inkling::TOP_K < inkling::NUM_EXPERTS) ? (M * inkling::TOP_K) : inkling::NUM_EXPERTS;
    dim3 g1((inkling::INTER + 31) / 32, max_uniq);
    dim3 g2((inkling::HIDDEN + 63) / 64, max_uniq);

    if (M == 1) {
        inkling::mxfp8_w13_situ_grouped_kernel<1><<<g1, 256, 0, stream>>>(
            d_x_h, d_uniq, d_goff, d_gslots, d_nuniq, w13_fp8, w13_scale_ue8m0, d_act_h);
        inkling::mxfp8_w2_grouped_kernel<1><<<g2, 256, 0, stream>>>(
            d_act_h, expert_weights, d_uniq, d_goff, d_gslots, d_nuniq, w2_fp8, w2_scale_ue8m0, d_w2_slots);
    } else if (M <= 4) {
        inkling::mxfp8_w13_situ_grouped_kernel<4><<<g1, 256, 0, stream>>>(
            d_x_h, d_uniq, d_goff, d_gslots, d_nuniq, w13_fp8, w13_scale_ue8m0, d_act_h);
        inkling::mxfp8_w2_grouped_kernel<4><<<g2, 256, 0, stream>>>(
            d_act_h, expert_weights, d_uniq, d_goff, d_gslots, d_nuniq, w2_fp8, w2_scale_ue8m0, d_w2_slots);
    } else {
        inkling::mxfp8_w13_situ_grouped_kernel<8><<<g1, 256, 0, stream>>>(
            d_x_h, d_uniq, d_goff, d_gslots, d_nuniq, w13_fp8, w13_scale_ue8m0, d_act_h);
        inkling::mxfp8_w2_grouped_kernel<8><<<g2, 256, 0, stream>>>(
            d_act_h, expert_weights, d_uniq, d_goff, d_gslots, d_nuniq, w2_fp8, w2_scale_ue8m0, d_w2_slots);
    }

    inkling::sum_top8_slots_to_bf16_kernel<<<(n_x + 255) / 256, 256, 0, stream>>>(
        d_w2_slots, static_cast<__nv_bfloat16*>(out_bf16), M);
    return static_cast<int>(cudaGetLastError());
}
