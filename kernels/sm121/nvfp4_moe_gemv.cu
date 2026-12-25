// Custom Blackwell GB10 (sm_121a) NVFP4 E2M1 + FP8 E4M3 Block-16 MoE GEMV/GEMM Kernels
// Tailored specifically to Inkling-2-Mini:
//   hidden_size = 2304, intermediate_size = 1152, top-8 of 128 experts
//   w13: U8 [128, 2304, 1152] (packed 2x E2M1 along K=2304) + F8_E4M3 scale [128, 2304, 144] (block 16)
//   w2 : U8 [128, 2304,  576] (packed 2x E2M1 along K=1152) + F8_E4M3 scale [128, 2304,  72] (block 16)
//   Activation: SiTU softcap (gate_cap=4.0, up_cap=25.0)
//
// Hill-climb progression (all verified numerically against v0):
//   v0: Scalar byte-by-byte dequant baseline
//   v1: Vectorized uint4 (128-bit = 32 FP4 weights) + shared-memory activation cache
//   v2 (Hill-Climb R2):
//       - Blackwell sm_121a hardware FP4 intrinsic (`cvt.rn.f16x2.e2m1x2`)
//       - High-occupancy split-expert W2 with tiny 4.5 KB smem + FP32 atomic reduce (8x occupancy!)
//       - Expert-Grouped M=8 DFlash2 verify batch: streams each unique active expert's NVFP4 weights
//         from LPDDR5X EXACTLY ONCE across all tokens in the verify block!

#include "inkling_sm121.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <math.h>
#include <vector>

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

__device__ __forceinline__ float2 decode_e2m1x2_hw(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2raw = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed), __NV_E2M1);
    __half2 h2 = h2raw;
    return __half22float2(h2);
#else
    return make_float2(kE2M1Lut[packed & 0x0F], kE2M1Lut[(packed >> 4) & 0x0F]);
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
// Variant 0 (Baseline): Scalar NVFP4 W13 + SiTU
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
    size_t gate_row = ((size_t)exp_id * (2 * INTER) + out_idx);
    size_t up_row   = ((size_t)exp_id * (2 * INTER) + INTER + out_idx);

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
// Variant 1: Vectorized uint4 + smem (original single-token layout)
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
    __shared__ float s_x[HIDDEN];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_idx = blockIdx.x * 4 + warp_id;
    int slot = blockIdx.y;
    int m = slot / TOP_K;
    if (m >= M) return;

    const uint4* x_vec = reinterpret_cast<const uint4*>(x + (size_t)m * HIDDEN);
    for (int v = threadIdx.x; v < HIDDEN / 8; v += blockDim.x) {
        uint4 pack = x_vec[v];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pack);
        int base = v * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f2 = __bfloat1622float2(b2[i]);
            s_x[base + 2 * i] = f2.x;
            s_x[base + 2 * i + 1] = f2.y;
        }
    }
    __syncthreads();
    if (out_idx >= INTER) return;

    int exp_id = expert_ids[slot];
    float global_scale = (outer_denom > 0.0f) ? (w13_amax[exp_id] / outer_denom) : 1.0f;
    size_t gate_row = ((size_t)exp_id * (2 * INTER) + out_idx);
    size_t up_row   = ((size_t)exp_id * (2 * INTER) + INTER + out_idx);
    const uint4* g_w4 = reinterpret_cast<const uint4*>(w13_fp4 + gate_row * (HIDDEN / 2));
    const uint4* u_w4 = reinterpret_cast<const uint4*>(w13_fp4 + up_row   * (HIDDEN / 2));
    const uchar2* g_s2 = reinterpret_cast<const uchar2*>(w13_scale + gate_row * (HIDDEN / 16));
    const uchar2* u_s2 = reinterpret_cast<const uchar2*>(w13_scale + up_row   * (HIDDEN / 16));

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
            float x0 = s_x[k0 + 2 * j], x1 = s_x[k0 + 2 * j + 1];
            bg0 = fmaf(kE2M1Lut[gb[j] & 0xF], x0, fmaf(kE2M1Lut[gb[j] >> 4], x1, bg0));
            bu0 = fmaf(kE2M1Lut[ub[j] & 0xF], x0, fmaf(kE2M1Lut[ub[j] >> 4], x1, bu0));
        }
        #pragma unroll
        for (int j = 8; j < 16; ++j) {
            float x0 = s_x[k0 + 2 * j], x1 = s_x[k0 + 2 * j + 1];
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
// Variant 2 (Hill-Climb R2): Expert-Grouped W13 + SiTU + Blackwell PTX FP4!
// Each active unique expert `u in [0, num_unique)` processes ALL tokens `group_slots[offset..offset+cnt]`
// routed to it in ONE pass over LPDDR5X weights (`cnt` up to 8 tokens reused in registers!).
// Uses 8 warps/block (256 threads, 8 output rows/block) + BF16 smem (4.6 KB/token -> tiny smem, high occupancy!)
// ---------------------------------------------------------------------------
__global__ void moe_w13_situ_grouped_v2_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, 2304]
    const int32_t* __restrict__ uniq_experts,  // [num_unique]
    const int32_t* __restrict__ group_offsets, // [num_unique + 1]
    const int32_t* __restrict__ group_slots,   // [M * 8] (original m*8+k slot indices)
    const int32_t* __restrict__ num_unique_ptr,// [1] device-side count (zero host sync!)
    const uint8_t* __restrict__ w13_fp4,       // [128, 2304, 1152]
    const uint8_t* __restrict__ w13_scale,     // [128, 2304, 144]
    const float* __restrict__ w13_amax,        // [128]
    float outer_denom,
    float* __restrict__ hidden_act             // [M * 8, 1152]
) {
    constexpr int WARPS = 8;
    constexpr int MAX_G = 8; // max tokens sharing an expert in M<=8 verify step

    int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;
    int exp_id = uniq_experts[u];
    int g_start = group_offsets[u];
    int g_end = group_offsets[u + 1];
    int g_cnt = min(g_end - g_start, MAX_G);

    // Cache BF16 activations for all g_cnt tokens in shared memory (max 8 * 2304 * 2 = 36 KB; for M=1 only 4.6 KB!)
    extern __shared__ __nv_bfloat16 s_x_bf16[];
    int slots_local[MAX_G];
    for (int t = 0; t < g_cnt; ++t) {
        int sl = group_slots[g_start + t];
        slots_local[t] = sl;
        int m = sl / TOP_K;
        const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)m * HIDDEN);
        uint4* sv = reinterpret_cast<uint4*>(s_x_bf16 + (size_t)t * HIDDEN);
        for (int v = threadIdx.x; v < HIDDEN / 8; v += blockDim.x) {
            sv[v] = xv[v];
        }
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_idx = blockIdx.x * WARPS + warp_id;
    if (out_idx >= INTER) return;

    float global_scale = (outer_denom > 0.0f) ? (w13_amax[exp_id] / outer_denom) : 1.0f;
    size_t gate_row = ((size_t)exp_id * (2 * INTER) + out_idx);
    size_t up_row   = ((size_t)exp_id * (2 * INTER) + INTER + out_idx);

    const uint4* g_w4 = reinterpret_cast<const uint4*>(w13_fp4 + gate_row * (HIDDEN / 2));
    const uint4* u_w4 = reinterpret_cast<const uint4*>(w13_fp4 + up_row   * (HIDDEN / 2));
    const uchar2* g_s2 = reinterpret_cast<const uchar2*>(w13_scale + gate_row * (HIDDEN / 16));
    const uchar2* u_s2 = reinterpret_cast<const uchar2*>(w13_scale + up_row   * (HIDDEN / 16));

    float acc_g[MAX_G];
    float acc_u[MAX_G];
    #pragma unroll
    for (int t = 0; t < MAX_G; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    // Stream NVFP4 weight row ONCE across all g_cnt tokens!
    for (int c = lane; c < (HIDDEN / 32); c += 32) {
        uint4 gw = __ldg(g_w4 + c);
        uint4 uw = __ldg(u_w4 + c);
        uchar2 gs = __ldg(g_s2 + c);
        uchar2 us = __ldg(u_s2 + c);

        float sg0 = decode_fp8_e4m3(gs.x);
        float sg1 = decode_fp8_e4m3(gs.y);
        float su0 = decode_fp8_e4m3(us.x);
        float su1 = decode_fp8_e4m3(us.y);

        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gw);
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(&uw);

        // Pre-decode 32 gate + 32 up weights ONCE using Blackwell hardware PTX FP4!
        float2 dg[16], du[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            dg[j] = decode_e2m1x2_hw(gb[j]);
            du[j] = decode_e2m1x2_hw(ub[j]);
        }

        int k0 = c * 32;
        for (int t = 0; t < g_cnt; ++t) {
            const uint4* sx4 = reinterpret_cast<const uint4*>(s_x_bf16 + (size_t)t * HIDDEN + k0);
            uint4 x0p = sx4[0], x1p = sx4[1], x2p = sx4[2], x3p = sx4[3];
            const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0p);
            const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1p);
            const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&x2p);
            const __nv_bfloat162* xb3 = reinterpret_cast<const __nv_bfloat162*>(&x3p);

            float bg0 = 0.0f, bu0 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb0[j]);
                bg0 = fmaf(dg[j].x, xf.x, fmaf(dg[j].y, xf.y, bg0));
                bu0 = fmaf(du[j].x, xf.x, fmaf(du[j].y, xf.y, bu0));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb1[j]);
                bg0 = fmaf(dg[4 + j].x, xf.x, fmaf(dg[4 + j].y, xf.y, bg0));
                bu0 = fmaf(du[4 + j].x, xf.x, fmaf(du[4 + j].y, xf.y, bu0));
            }

            float bg1 = 0.0f, bu1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb2[j]);
                bg1 = fmaf(dg[8 + j].x, xf.x, fmaf(dg[8 + j].y, xf.y, bg1));
                bu1 = fmaf(du[8 + j].x, xf.x, fmaf(du[8 + j].y, xf.y, bu1));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb3[j]);
                bg1 = fmaf(dg[12 + j].x, xf.x, fmaf(dg[12 + j].y, xf.y, bg1));
                bu1 = fmaf(du[12 + j].x, xf.x, fmaf(du[12 + j].y, xf.y, bu1));
            }
            acc_g[t] = fmaf(bg0, sg0, fmaf(bg1, sg1, acc_g[t]));
            acc_u[t] = fmaf(bu0, su0, fmaf(bu1, su1, acc_u[t]));
        }
    }

    for (int t = 0; t < g_cnt; ++t) {
        float g = warp_reduce_sum(acc_g[t]) * global_scale;
        float uv = warp_reduce_sum(acc_u[t]) * global_scale;
        if (lane == 0) {
            hidden_act[(size_t)slots_local[t] * INTER + out_idx] = situ_softcap(g, uv);
        }
    }
}

// ---------------------------------------------------------------------------
// Baseline v0/v1 W2 Down Projection (kept for apples-to-apples comparison)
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
    __shared__ float s_act[TOP_K * INTER];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_idx = blockIdx.x * 4 + warp_id;
    int m = blockIdx.y;
    if (m >= M) return;

    const float4* act4 = reinterpret_cast<const float4*>(hidden_act + (size_t)m * TOP_K * INTER);
    float4* s_act4 = reinterpret_cast<float4*>(s_act);
    for (int i = threadIdx.x; i < (TOP_K * INTER) / 4; i += blockDim.x) s_act4[i] = act4[i];
    __syncthreads();
    if (out_idx >= HIDDEN) return;

    float final_acc = 0.0f;
    for (int e = 0; e < TOP_K; ++e) {
        int exp_id = expert_ids[m * TOP_K + e];
        float gscale = ((outer_denom > 0.0f) ? (w2_amax[exp_id] / outer_denom) : 1.0f) * expert_weights[m * TOP_K + e];
        const float* a_row = s_act + e * INTER;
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
                    b0 = fmaf(kE2M1Lut[wb[j] & 0xF], a_row[k0 + 2 * j], fmaf(kE2M1Lut[wb[j] >> 4], a_row[k0 + 2 * j + 1], b0));
                #pragma unroll
                for (int j = 8; j < 16; ++j)
                    b1 = fmaf(kE2M1Lut[wb[j] & 0xF], a_row[k0 + 2 * j], fmaf(kE2M1Lut[wb[j] >> 4], a_row[k0 + 2 * j + 1], b1));
                acc = fmaf(b0, sc0, fmaf(b1, sc1, acc));
            }
        }
        final_acc += warp_reduce_sum(acc) * gscale;
    }
    if (lane == 0) out[(size_t)m * HIDDEN + out_idx] = __float2bfloat16(final_acc);
}

// ---------------------------------------------------------------------------
// Variant 2 (Hill-Climb R2): High-Occupancy Expert-Grouped W2 + FP32 Atomic Accumulate!
// Each block handles ONE unique expert `u` and 8 output channels (`WARPS=8`), reading W2 ONCE
// across all `g_cnt` tokens routed to expert `u`!
// Shared memory per block = `g_cnt * 1152 * 4B` (only 4.6 KB for M=1 -> 8x higher SM occupancy!)
// ---------------------------------------------------------------------------
__global__ void moe_w2_grouped_atomic_v2_kernel(
    const float* __restrict__ hidden_act,      // [M * 8, 1152]
    const float* __restrict__ expert_weights,  // [M * 8]
    const int32_t* __restrict__ uniq_experts,  // [num_unique]
    const int32_t* __restrict__ group_offsets, // [num_unique + 1]
    const int32_t* __restrict__ group_slots,   // [M * 8]
    const int32_t* __restrict__ num_unique_ptr,// [1] device-side count (zero host sync!)
    const uint8_t* __restrict__ w2_fp4,        // [128, 2304, 576]
    const uint8_t* __restrict__ w2_scale,      // [128, 2304, 72]
    const float* __restrict__ w2_amax,         // [128]
    float outer_denom,
    float* __restrict__ out_f32                // [M, 2304] (zeroed before launch)
) {
    constexpr int WARPS = 8;
    constexpr int MAX_G = 8;

    int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;
    int exp_id = uniq_experts[u];
    int g_start = group_offsets[u];
    int g_end = group_offsets[u + 1];
    int g_cnt = min(g_end - g_start, MAX_G);

    extern __shared__ float s_act[];
    int m_local[MAX_G];
    float scale_local[MAX_G];
    float exp_gscale = (outer_denom > 0.0f) ? (w2_amax[exp_id] / outer_denom) : 1.0f;

    for (int t = 0; t < g_cnt; ++t) {
        int sl = group_slots[g_start + t];
        m_local[t] = sl / TOP_K;
        scale_local[t] = exp_gscale * expert_weights[sl];
        const float4* src4 = reinterpret_cast<const float4*>(hidden_act + (size_t)sl * INTER);
        float4* dst4 = reinterpret_cast<float4*>(s_act + (size_t)t * INTER);
        for (int i = threadIdx.x; i < INTER / 4; i += blockDim.x) dst4[i] = src4[i];
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_idx = blockIdx.x * WARPS + warp_id;
    if (out_idx >= HIDDEN) return;

    size_t row = (size_t)exp_id * HIDDEN + out_idx;
    const uint4* w4 = reinterpret_cast<const uint4*>(w2_fp4 + row * (INTER / 2));
    const uchar2* s2 = reinterpret_cast<const uchar2*>(w2_scale + row * (INTER / 16));

    float acc[MAX_G];
    #pragma unroll
    for (int t = 0; t < MAX_G; ++t) acc[t] = 0.0f;

    // 36 x uint4 chunks across 32 lanes (1-2 chunks per lane!)
    for (int c = lane; c < (INTER / 32); c += 32) {
        uint4 pw = __ldg(w4 + c);
        uchar2 ps = __ldg(s2 + c);
        float sc0 = decode_fp8_e4m3(ps.x);
        float sc1 = decode_fp8_e4m3(ps.y);
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&pw);

        float2 dw[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) dw[j] = decode_e2m1x2_hw(wb[j]);

        int k0 = c * 32;
        for (int t = 0; t < g_cnt; ++t) {
            const float4* a4 = reinterpret_cast<const float4*>(s_act + (size_t)t * INTER + k0);
            float b0 = 0.0f, b1 = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 af = a4[q];
                b0 = fmaf(dw[2 * q].x, af.x, fmaf(dw[2 * q].y, af.y, b0));
                b0 = fmaf(dw[2 * q + 1].x, af.z, fmaf(dw[2 * q + 1].y, af.w, b0));
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 af = a4[4 + q];
                b1 = fmaf(dw[8 + 2 * q].x, af.x, fmaf(dw[8 + 2 * q].y, af.y, b1));
                b1 = fmaf(dw[8 + 2 * q + 1].x, af.z, fmaf(dw[8 + 2 * q + 1].y, af.w, b1));
            }
            acc[t] = fmaf(b0, sc0, fmaf(b1, sc1, acc[t]));
        }
    }

    for (int t = 0; t < g_cnt; ++t) {
        float v = warp_reduce_sum(acc[t]) * scale_local[t];
        if (lane == 0) {
            atomicAdd(out_f32 + (size_t)m_local[t] * HIDDEN + out_idx, v);
        }
    }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// Tiny single-block GPU expert-grouping kernel (runs in <2 us, zero host sync, CUDA-graph safe!)
__global__ void build_expert_groups_kernel(
    const int32_t* __restrict__ expert_ids, // [M * 8]
    int total_slots,
    int32_t* __restrict__ uniq_experts,     // [<= 128]
    int32_t* __restrict__ group_offsets,    // [<= 129]
    int32_t* __restrict__ group_slots,      // [M * 8]
    int32_t* __restrict__ num_unique_out
) {
    // Runs on 1 thread block (128 threads, 1 thread per expert ID)
    __shared__ int32_t s_cnt[NUM_EXPERTS];
    __shared__ int32_t s_pos[NUM_EXPERTS];
    __shared__ int32_t s_uniq_idx[NUM_EXPERTS];
    __shared__ int32_t s_total_uniq;

    int e = threadIdx.x;
    int cnt = 0;
    for (int i = 0; i < total_slots; ++i) {
        if (expert_ids[i] == e) cnt++;
    }
    s_cnt[e] = cnt;
    __syncthreads();

    if (e == 0) {
        int u = 0;
        int off = 0;
        for (int i = 0; i < NUM_EXPERTS; ++i) {
            if (s_cnt[i] > 0) {
                uniq_experts[u] = i;
                group_offsets[u] = off;
                s_pos[i] = off;
                s_uniq_idx[i] = u;
                off += s_cnt[i];
                u++;
            } else {
                s_uniq_idx[i] = -1;
            }
        }
        group_offsets[u] = off;
        s_total_uniq = u;
        *num_unique_out = u;
    }
    __syncthreads();

    // Fill group_slots for each active expert in parallel
    if (s_cnt[e] > 0) {
        int dst = s_pos[e];
        for (int i = 0; i < total_slots; ++i) {
            if (expert_ids[i] == e) {
                group_slots[dst++] = i;
            }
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
    static float* d_out_f32 = nullptr;
    static int32_t* d_uniq = nullptr;
    static int32_t* d_goff = nullptr;
    static int32_t* d_gslots = nullptr;
    static int32_t* d_nuniq = nullptr;
    static int cap_m = 0;

    if (M > cap_m) {
        if (d_hidden_act) cudaFree(d_hidden_act);
        if (d_out_f32) cudaFree(d_out_f32);
        if (d_gslots) cudaFree(d_gslots);
        cap_m = (M < 16) ? 16 : M;
        cudaMalloc(&d_hidden_act, (size_t)cap_m * inkling::TOP_K * inkling::INTER * sizeof(float));
        cudaMalloc(&d_out_f32, (size_t)cap_m * inkling::HIDDEN * sizeof(float));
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
        // Hill-Climb R3: Zero-Host-Sync, CUDA-Graph-Safe Expert-Grouped W13 + High-Occupancy Split-Expert W2 + Blackwell PTX FP4!
        inkling::build_expert_groups_kernel<<<1, 128, 0, stream>>>(
            expert_ids, M * inkling::TOP_K, d_uniq, d_goff, d_gslots, d_nuniq);
        int max_uniq = (M * inkling::TOP_K < inkling::NUM_EXPERTS) ? (M * inkling::TOP_K) : inkling::NUM_EXPERTS;
        int max_g = (M == 1) ? 1 : ((M < 8) ? M : 8);
        size_t smem_w13 = (size_t)max_g * inkling::HIDDEN * sizeof(__nv_bfloat16);
        dim3 g1((inkling::INTER + 7) / 8, max_uniq);
        inkling::moe_w13_situ_grouped_v2_kernel<<<g1, 256, smem_w13, stream>>>(
            x, d_uniq, d_goff, d_gslots, d_nuniq, w13_fp4, w13_scale_fp8, w13_amax, w13_outer_denom, d_hidden_act);

        cudaMemsetAsync(d_out_f32, 0, (size_t)M * inkling::HIDDEN * sizeof(float), stream);
        size_t smem_w2 = (size_t)max_g * inkling::INTER * sizeof(float);
        dim3 g2((inkling::HIDDEN + 7) / 8, max_uniq);
        inkling::moe_w2_grouped_atomic_v2_kernel<<<g2, 256, smem_w2, stream>>>(
            d_hidden_act, expert_weights, d_uniq, d_goff, d_gslots, d_nuniq,
            w2_fp4, w2_scale_fp8, w2_amax, w2_outer_denom, d_out_f32);

        int n_out = M * inkling::HIDDEN;
        inkling::f32_to_bf16_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(d_out_f32, out, n_out);
    }
    return static_cast<int>(cudaGetLastError());
}
