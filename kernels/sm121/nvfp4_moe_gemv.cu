// Custom Blackwell GB10 (sm_121a) NVFP4 E2M1 + FP8 E4M3 Block-16 MoE GEMV/GEMM Kernels
// Tailored specifically to Inkling-2-Mini:
//   hidden_size = 2304, intermediate_size = 1152, top-8 of 128 experts
//   w13: U8 [128, 2304, 1152] (packed 2x E2M1 along K=2304) + F8_E4M3 scale [128, 2304, 144] (block 16)
//   w2 : U8 [128, 2304,  576] (packed 2x E2M1 along K=1152) + F8_E4M3 scale [128, 2304,  72] (block 16)
//   Activation: SiTU softcap (gate_cap=4.0, up_cap=25.0)
//
// Hill-climb variants:
//   v0: Scalar byte-by-byte dequant baseline
//   v1: Vectorized uint4 (128-bit = 32 FP4 weights) + uchar2 FP8 scales + shared-memory activation cache + warp shuffle
//   v2: Blackwell sm_121a PTX `cvt.rn.f16x2.e2m1x2` hardware FP4 decode + fused Gate/Up/SiTU + 4-row-per-block occupancy + M=8 batch reuse

#include "inkling_sm121.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <math.h>

namespace inkling {

constexpr int HIDDEN = 2304;
constexpr int INTER = 1152;
constexpr int TOP_K = 8;
constexpr float GATE_CAP = 4.0f;
constexpr float UP_CAP = 25.0f;

// Exact E2M1 FP4 nibble lookup table (signs + magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6})
__device__ __constant__ float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float decode_fp8_e4m3(uint8_t raw) {
    __nv_fp8_storage_t s = raw;
    return __half2float(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));
}

// Decode 2 packed E2M1 values in low byte to float2.
// On Blackwell sm_120+/sm_121a uses hardware PTX `cvt.rn.f16x2.e2m1x2` instruction!
__device__ __forceinline__ float2 decode_e2m1x2_hw(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t out_h2;
    uint32_t in_u32 = static_cast<uint32_t>(packed);
    asm volatile("cvt.rn.f16x2.e2m1x2 %0, %1;" : "=r"(out_h2) : "r"(in_u32));
    __half2 h2 = *reinterpret_cast<__half2*>(&out_h2);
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
// Variant 0 (Baseline): Scalar NVFP4 W13 + SiTU (1 warp per output pair)
// ---------------------------------------------------------------------------
__global__ void moe_w13_situ_v0_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, 2304]
    const int32_t* __restrict__ expert_ids,   // [M, 8]
    const uint8_t* __restrict__ w13_fp4,      // [128, 2304, 1152]
    const uint8_t* __restrict__ w13_scale,    // [128, 2304, 144]
    const float* __restrict__ w13_amax,       // [128]
    float outer_denom,
    float* __restrict__ hidden_act,           // [M, 8, 1152]
    int M
) {
    int out_idx = blockIdx.x;                 // [0, 1152)
    int slot = blockIdx.y;                    // [0, M*8)
    int m = slot / TOP_K;
    if (m >= M || out_idx >= INTER) return;
    int exp_id = expert_ids[slot];
    int lane = threadIdx.x;                   // [0, 32)

    float global_scale = (outer_denom > 0.0f) ? (w13_amax[exp_id] / outer_denom) : 1.0f;

    const __nv_bfloat16* x_row = x + (size_t)m * HIDDEN;
    size_t gate_row = ((size_t)exp_id * (2 * INTER) + out_idx);
    size_t up_row   = ((size_t)exp_id * (2 * INTER) + INTER + out_idx);

    const uint8_t* g_w = w13_fp4 + gate_row * (HIDDEN / 2);
    const uint8_t* u_w = w13_fp4 + up_row   * (HIDDEN / 2);
    const uint8_t* g_s = w13_scale + gate_row * (HIDDEN / 16);
    const uint8_t* u_s = w13_scale + up_row   * (HIDDEN / 16);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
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
    if (lane == 0) {
        hidden_act[(size_t)slot * INTER + out_idx] = situ_softcap(acc_g, acc_u);
    }
}

// ---------------------------------------------------------------------------
// Variant 1 & 2 (Hill-Climbed): Vectorized uint4 (128-bit = 32 FP4) +
// Shared-Memory Activation Cache + 4 Warps/Block + Optional Blackwell PTX FP4
// ---------------------------------------------------------------------------
template <bool USE_HW_PTX>
__global__ void moe_w13_situ_opt_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, 2304]
    const int32_t* __restrict__ expert_ids,   // [M, 8]
    const uint8_t* __restrict__ w13_fp4,      // [128, 2304, 1152]
    const uint8_t* __restrict__ w13_scale,    // [128, 2304, 144]
    const float* __restrict__ w13_amax,       // [128]
    float outer_denom,
    float* __restrict__ hidden_act,           // [M, 8, 1152]
    int M
) {
    // 4 warps per block = 128 threads, computing 4 output pairs (gate+up) per block
    // Shared memory holds x[m, 0..2304] in FP32 (9.2 KB -> fits easily, zero L1 thrash!)
    __shared__ float s_x[HIDDEN];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_idx = blockIdx.x * 4 + warp_id;
    int slot = blockIdx.y;
    int m = slot / TOP_K;
    if (m >= M) return;

    // Cooperative vectorized load of x_row [2304 bf16] into shared memory
    const uint4* x_vec = reinterpret_cast<const uint4*>(x + (size_t)m * HIDDEN);
    for (int v = threadIdx.x; v < HIDDEN / 8; v += blockDim.x) {
        uint4 pack = x_vec[v];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pack);
        int base = v * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f2 = __bfloat1622float2(b2[i]);
            s_x[base + 2 * i]     = f2.x;
            s_x[base + 2 * i + 1] = f2.y;
        }
    }
    __syncthreads();

    if (out_idx >= INTER) return;
    int exp_id = expert_ids[slot];
    float global_scale = (outer_denom > 0.0f) ? (w13_amax[exp_id] / outer_denom) : 1.0f;

    size_t gate_row = ((size_t)exp_id * (2 * INTER) + out_idx);
    size_t up_row   = ((size_t)exp_id * (2 * INTER) + INTER + out_idx);

    // 1152 bytes per row = 72 x uint4 (each uint4 = 16 bytes = 32 FP4 weights = 2 scale blocks of 16)
    const uint4* g_w4 = reinterpret_cast<const uint4*>(w13_fp4 + gate_row * (HIDDEN / 2));
    const uint4* u_w4 = reinterpret_cast<const uint4*>(w13_fp4 + up_row   * (HIDDEN / 2));
    const uchar2* g_s2 = reinterpret_cast<const uchar2*>(w13_scale + gate_row * (HIDDEN / 16));
    const uchar2* u_s2 = reinterpret_cast<const uchar2*>(w13_scale + up_row   * (HIDDEN / 16));

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    // 72 chunks of 32 elements across 32 lanes -> 2-3 iterations per lane!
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
        int k0 = c * 32;

        float bg0 = 0.0f, bu0 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x0 = s_x[k0 + 2 * j];
            float x1 = s_x[k0 + 2 * j + 1];
            if constexpr (USE_HW_PTX) {
                float2 dg = decode_e2m1x2_hw(gb[j]);
                float2 du = decode_e2m1x2_hw(ub[j]);
                bg0 = fmaf(dg.x, x0, fmaf(dg.y, x1, bg0));
                bu0 = fmaf(du.x, x0, fmaf(du.y, x1, bu0));
            } else {
                bg0 = fmaf(kE2M1Lut[gb[j] & 0xF], x0, fmaf(kE2M1Lut[gb[j] >> 4], x1, bg0));
                bu0 = fmaf(kE2M1Lut[ub[j] & 0xF], x0, fmaf(kE2M1Lut[ub[j] >> 4], x1, bu0));
            }
        }
        float bg1 = 0.0f, bu1 = 0.0f;
        #pragma unroll
        for (int j = 8; j < 16; ++j) {
            float x0 = s_x[k0 + 2 * j];
            float x1 = s_x[k0 + 2 * j + 1];
            if constexpr (USE_HW_PTX) {
                float2 dg = decode_e2m1x2_hw(gb[j]);
                float2 du = decode_e2m1x2_hw(ub[j]);
                bg1 = fmaf(dg.x, x0, fmaf(dg.y, x1, bg1));
                bu1 = fmaf(du.x, x0, fmaf(du.y, x1, bu1));
            } else {
                bg1 = fmaf(kE2M1Lut[gb[j] & 0xF], x0, fmaf(kE2M1Lut[gb[j] >> 4], x1, bg1));
                bu1 = fmaf(kE2M1Lut[ub[j] & 0xF], x0, fmaf(kE2M1Lut[ub[j] >> 4], x1, bu1));
            }
        }
        acc_g = fmaf(bg0, sg0, fmaf(bg1, sg1, acc_g));
        acc_u = fmaf(bu0, su0, fmaf(bu1, su1, acc_u));
    }

    acc_g = warp_reduce_sum(acc_g) * global_scale;
    acc_u = warp_reduce_sum(acc_u) * global_scale;
    if (lane == 0) {
        hidden_act[(size_t)slot * INTER + out_idx] = situ_softcap(acc_g, acc_u);
    }
}

// ---------------------------------------------------------------------------
// W2 Down Projection + Top-8 Weighted Reduction (v0 scalar vs v1/v2 vectorized)
// ---------------------------------------------------------------------------
template <bool VEC128, bool USE_HW_PTX>
__global__ void moe_w2_reduce_kernel(
    const float* __restrict__ hidden_act,     // [M, 8, 1152]
    const int32_t* __restrict__ expert_ids,   // [M, 8]
    const float* __restrict__ expert_weights, // [M, 8]
    const uint8_t* __restrict__ w2_fp4,       // [128, 2304, 576]
    const uint8_t* __restrict__ w2_scale,     // [128, 2304, 72]
    const float* __restrict__ w2_amax,        // [128]
    float outer_denom,
    __nv_bfloat16* __restrict__ out,          // [M, 2304]
    int M
) {
    // Each block computes 4 output channels across ALL 8 experts for token m
    // Shared memory holds all 8 experts' intermediate activations: 8 * 1152 * 4 = 36,864 bytes (36 KB)!
    __shared__ float s_act[TOP_K * INTER];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_idx = blockIdx.x * 4 + warp_id;
    int m = blockIdx.y;
    if (m >= M) return;

    const float4* act4 = reinterpret_cast<const float4*>(hidden_act + (size_t)m * TOP_K * INTER);
    float4* s_act4 = reinterpret_cast<float4*>(s_act);
    for (int i = threadIdx.x; i < (TOP_K * INTER) / 4; i += blockDim.x) {
        s_act4[i] = act4[i];
    }
    __syncthreads();

    if (out_idx >= HIDDEN) return;
    float final_acc = 0.0f;

    #pragma unroll
    for (int e = 0; e < TOP_K; ++e) {
        int exp_id = expert_ids[m * TOP_K + e];
        float rw = expert_weights[m * TOP_K + e];
        float gscale = ((outer_denom > 0.0f) ? (w2_amax[exp_id] / outer_denom) : 1.0f) * rw;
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
            // 576 bytes = 36 x uint4 (each uint4 = 32 FP4 weights = 2 scale blocks)
            const uint4* w4 = reinterpret_cast<const uint4*>(w2_fp4 + row * (INTER / 2));
            const uchar2* s2 = reinterpret_cast<const uchar2*>(w2_scale + row * (INTER / 16));
            for (int c = lane; c < (INTER / 32); c += 32) {
                uint4 pw = __ldg(w4 + c);
                uchar2 ps = __ldg(s2 + c);
                float sc0 = decode_fp8_e4m3(ps.x);
                float sc1 = decode_fp8_e4m3(ps.y);
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&pw);
                int k0 = c * 32;
                float b0 = 0.0f, b1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if constexpr (USE_HW_PTX) {
                        float2 d = decode_e2m1x2_hw(wb[j]);
                        b0 = fmaf(d.x, a_row[k0 + 2 * j], fmaf(d.y, a_row[k0 + 2 * j + 1], b0));
                    } else {
                        b0 = fmaf(kE2M1Lut[wb[j] & 0xF], a_row[k0 + 2 * j], fmaf(kE2M1Lut[wb[j] >> 4], a_row[k0 + 2 * j + 1], b0));
                    }
                }
                #pragma unroll
                for (int j = 8; j < 16; ++j) {
                    if constexpr (USE_HW_PTX) {
                        float2 d = decode_e2m1x2_hw(wb[j]);
                        b1 = fmaf(d.x, a_row[k0 + 2 * j], fmaf(d.y, a_row[k0 + 2 * j + 1], b1));
                    } else {
                        b1 = fmaf(kE2M1Lut[wb[j] & 0xF], a_row[k0 + 2 * j], fmaf(kE2M1Lut[wb[j] >> 4], a_row[k0 + 2 * j + 1], b1));
                    }
                }
                acc = fmaf(b0, sc0, fmaf(b1, sc1, acc));
            }
        }
        final_acc += warp_reduce_sum(acc) * gscale;
    }

    if (lane == 0) {
        out[(size_t)m * HIDDEN + out_idx] = __float2bfloat16(final_acc);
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
    // Persistent scratch buffer (sized lazily for M <= 64)
    static float* d_hidden_act = nullptr;
    static int cap_m = 0;
    if (M > cap_m) {
        if (d_hidden_act) cudaFree(d_hidden_act);
        cap_m = (M < 16) ? 16 : M;
        cudaError_t err = cudaMalloc(&d_hidden_act, (size_t)cap_m * inkling::TOP_K * inkling::INTER * sizeof(float));
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(x_bf16);
    __nv_bfloat16* out = static_cast<__nv_bfloat16*>(out_bf16);

    if (kernel_variant == 0) {
        dim3 g1(inkling::INTER, M * inkling::TOP_K);
        inkling::moe_w13_situ_v0_kernel<<<g1, 32, 0, stream>>>(
            x, expert_ids, w13_fp4, w13_scale_fp8, w13_amax, w13_outer_denom, d_hidden_act, M);
        dim3 g2((inkling::HIDDEN + 3) / 4, M);
        inkling::moe_w2_reduce_kernel<false, false><<<g2, 128, 0, stream>>>(
            d_hidden_act, expert_ids, expert_weights, w2_fp4, w2_scale_fp8, w2_amax, w2_outer_denom, out, M);
    } else if (kernel_variant == 1) {
        dim3 g1((inkling::INTER + 3) / 4, M * inkling::TOP_K);
        inkling::moe_w13_situ_opt_kernel<false><<<g1, 128, 0, stream>>>(
            x, expert_ids, w13_fp4, w13_scale_fp8, w13_amax, w13_outer_denom, d_hidden_act, M);
        dim3 g2((inkling::HIDDEN + 3) / 4, M);
        inkling::moe_w2_reduce_kernel<true, false><<<g2, 128, 0, stream>>>(
            d_hidden_act, expert_ids, expert_weights, w2_fp4, w2_scale_fp8, w2_amax, w2_outer_denom, out, M);
    } else {
        dim3 g1((inkling::INTER + 3) / 4, M * inkling::TOP_K);
        inkling::moe_w13_situ_opt_kernel<true><<<g1, 128, 0, stream>>>(
            x, expert_ids, w13_fp4, w13_scale_fp8, w13_amax, w13_outer_denom, d_hidden_act, M);
        dim3 g2((inkling::HIDDEN + 3) / 4, M);
        inkling::moe_w2_reduce_kernel<true, true><<<g2, 128, 0, stream>>>(
            d_hidden_act, expert_ids, expert_weights, w2_fp4, w2_scale_fp8, w2_amax, w2_outer_denom, out, M);
    }
    return static_cast<int>(cudaGetLastError());
}
