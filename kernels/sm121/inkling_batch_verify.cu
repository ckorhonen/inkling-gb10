// Batched M=K (K <= 8) Target Verification, Fast Batched Prefill, and CUDA-Graph-Ready
// Device-Indexed Kernels for Inkling-2-Mini (inkling2_loop) on NVIDIA GB10 (sm_121a).
//
// Exploits GB10's 273 GB/s LPDDR5X roofline:
//   - Dense BF16 weights (QKV+R+Gate+Sink, Wo, Loop Controllers, lm_head) are read ONCE for all K tokens (8x reuse!)
//   - Grouped NVFP4 MoE reads each unique active expert ONCE across all K tokens (788 us/layer!)
//   - Exact causal SConv4 over K tokens with per-step state history snapshots so rollback after
//     speculative acceptance `a in [1..=K]` is BITWISE EXACT!
//   - Captures target features at visits {5, 23, 41, 48} for the native 3-layer DFlash2 drafter!

#include "inkling_sm121.h"
#include "inkling_l2.cuh"
#include "inkling_pico12_kv12.cuh"
#include "inkling_head_score.cuh"
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <cuda/atomic>
#include <math.h>
#include <math_constants.h>
#include <stdlib.h>

namespace inkling {

constexpr int B_HIDDEN = 2304;
constexpr int B_HEAD_DIM = 128;
constexpr int B_Q_HEADS = 24;
constexpr int B_KV_HEADS = 8;
constexpr int B_Q_DIM = 3072;
constexpr int B_KV_DIM = 1024;
constexpr int B_D_REL = 16;
constexpr int B_REL_DIM = 384;
constexpr int B_REL_EXT = 1024;
constexpr int B_VOCAB = 200058;
constexpr int B_PAGE_SIZE = 128;
constexpr int B_SWA_WIN = 1024;
constexpr int B_SWA_RING = 2048; // 2x logical window so M<=8 writes/rollbacks never clobber live slots
constexpr int B_SWA_MASK = B_SWA_RING - 1;
constexpr int B_NUM_EXPERTS = 128;
constexpr int B_TOP_K = 8;
constexpr float B_RMS_EPS = 1e-6f;
constexpr float B_QK_CLIP = 22.627416997969522f;
constexpr float B_REL_CLIP = 8.0f;
constexpr float B_ROUTE_SCALE = 8.0f;
constexpr float B_LOGIT_SOFTCAP = 30.0f;
static_assert(B_LOGIT_SOFTCAP == HEAD_LOGIT_SOFTCAP);
constexpr float B_LOG_FLOOR = 8192.0f;
constexpr float B_LOG_ALPHA = 0.1f;

__device__ __forceinline__ float b_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float b_warp_allreduce(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    return v;
}

// ---------------------------------------------------------------------------
// 1. Batched Embed + RMSNorm: grid(M), block(256)
// ---------------------------------------------------------------------------
__global__ void batch_embed_rmsnorm_f32_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ embed_norm,
    const int32_t* __restrict__ token_ids, // [M] (device pointer -> CUDA Graph safe!)
    float* __restrict__ out_f32,           // [M, 2304]
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int tok = token_ids[m];
    const __nv_bfloat16* row = embed_table + (size_t)tok * B_HIDDEN;
    float* dst = out_f32 + (size_t)m * B_HIDDEN;

    __shared__ float s_sq[8];
    float sq = 0.0f;
    for (int i = tid; i < B_HIDDEN; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        sq = fmaf(v, v, sq);
    }
    sq = b_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)B_HIDDEN + B_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < B_HIDDEN; i += blockDim.x) {
        dst[i] = __bfloat162float(row[i]) * inv * __bfloat162float(embed_norm[i]);
    }
}

// ---------------------------------------------------------------------------
// 2. Batched RMSNorm F32 -> BF16 (grid M) and F32 -> F32 (grid M)
// ---------------------------------------------------------------------------
__global__ void batch_rms_norm_f32_to_bf16_kernel(
    const float* __restrict__ x,          // [M, hidden]
    const __nv_bfloat16* __restrict__ g,  // [hidden] or nullptr
    __nv_bfloat16* __restrict__ dst,      // [M, hidden]
    int M, int hidden
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)m * hidden;
    __nv_bfloat16* dr = dst + (size_t)m * hidden;
    __shared__ float s_sq[8];
    float sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = xr[i];
        sq = fmaf(v, v, sq);
    }
    sq = b_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)hidden + B_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float gv = g ? __bfloat162float(g[i]) : 1.0f;
        dr[i] = __float2bfloat16(xr[i] * inv * gv);
    }
}

// R20.9e: 3-way batched RMSNorm F32 -> BF16 (grid=(M, 3), block=256; bit-exact!)
__global__ void batch_rms_norm_f32_to_bf16_3way_kernel(
    const float* __restrict__ in0, const float* __restrict__ in1, const float* __restrict__ in2,
    const __nv_bfloat16* __restrict__ g0, const __nv_bfloat16* __restrict__ g1, const __nv_bfloat16* __restrict__ g2,
    __nv_bfloat16* __restrict__ out0, __nv_bfloat16* __restrict__ out1, __nv_bfloat16* __restrict__ out2,
    int M, int hidden
) {
    int m = blockIdx.x;
    int way = blockIdx.y;
    if (m >= M || way >= 3) return;
    const float* x = (way == 0) ? in0 : ((way == 1) ? in1 : in2);
    const __nv_bfloat16* g = (way == 0) ? g0 : ((way == 1) ? g1 : g2);
    __nv_bfloat16* dst = (way == 0) ? out0 : ((way == 1) ? out1 : out2);
    int tid = threadIdx.x;
    const float* xr = x + (size_t)m * hidden;
    __nv_bfloat16* dr = dst + (size_t)m * hidden;
    __shared__ float s_sq[8];
    float sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = xr[i];
        sq = fmaf(v, v, sq);
    }
    sq = b_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)hidden + B_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float gv = g ? __bfloat162float(g[i]) : 1.0f;
        dr[i] = __float2bfloat16(xr[i] * inv * gv);
    }
}

__global__ void batch_rms_norm_f32_to_f32_kernel(
    const float* __restrict__ x, // [M, hidden]
    float* __restrict__ dst,     // [M, hidden]
    int M, int hidden
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)m * hidden;
    float* dr = dst + (size_t)m * hidden;
    __shared__ float s_sq[8];
    float sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = xr[i];
        sq = fmaf(v, v, sq);
    }
    sq = b_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)hidden + B_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < hidden; i += blockDim.x) dr[i] = xr[i] * inv;
}

// ---------------------------------------------------------------------------
// 3. Batched DepthMix: grid(Q, M), block(256)
//    block_stack layout: [B, M, hidden], cur: [M, hidden], dst: [Q, M, hidden]
// ---------------------------------------------------------------------------
__global__ void batch_depth_mix_kernel(
    const float* __restrict__ block_stack, // [B, M, hidden] (already RMS-normalized)
    const float* __restrict__ cur,         // [M, hidden]
    const float* __restrict__ query,       // [Q, hidden]
    float* __restrict__ dst,               // [Q, M, hidden]
    int B, int Q, int M, int hidden
) {
    int q = blockIdx.x;
    int m = blockIdx.y;
    if (q >= Q || m >= M) return;
    int tid = threadIdx.x;

    const float4* qv4 = reinterpret_cast<const float4*>(query + (size_t)q * hidden);
    const float4* cur4 = reinterpret_cast<const float4*>(cur + (size_t)m * hidden);
    const float4* stack4 = reinterpret_cast<const float4*>(block_stack);
    int h4 = hidden >> 2;
    size_t m_off4 = (size_t)m * (size_t)h4;
    size_t b_stride4 = (size_t)M * (size_t)h4;

    constexpr int MAX_B = 8;
    float dot[MAX_B + 1];
    #pragma unroll
    for (int b = 0; b <= MAX_B; ++b) dot[b] = 0.0f;
    float cur_sq = 0.0f;

    for (int i = tid; i < h4; i += blockDim.x) {
        float4 qi = qv4[i];
        float4 xi = cur4[i];
        cur_sq = fmaf(xi.x, xi.x, fmaf(xi.y, xi.y, fmaf(xi.z, xi.z, fmaf(xi.w, xi.w, cur_sq))));
        dot[B] = fmaf(xi.x, qi.x, fmaf(xi.y, qi.y, fmaf(xi.z, qi.z, fmaf(xi.w, qi.w, dot[B]))));
        for (int b = 0; b < B; ++b) {
            float4 bi = stack4[(size_t)b * b_stride4 + m_off4 + (size_t)i];
            dot[b] = fmaf(bi.x, qi.x, fmaf(bi.y, qi.y, fmaf(bi.z, qi.z, fmaf(bi.w, qi.w, dot[b]))));
        }
    }

    __shared__ float s_warp[8][MAX_B + 2];
    int wid = tid >> 5;
    int lane = tid & 31;
    for (int b = 0; b <= B; ++b) {
        float v = b_warp_sum(dot[b]);
        if (lane == 0) s_warp[wid][b] = v;
    }
    float sq_w = b_warp_sum(cur_sq);
    if (lane == 0) s_warp[wid][B + 1] = sq_w;
    __syncthreads();

    __shared__ float s_w[MAX_B + 1];
    __shared__ float s_cur_inv_rms;
    if (tid == 0) {
        float s_dot[MAX_B + 2];
        for (int b = 0; b <= B + 1; ++b) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) acc += s_warp[w][b];
            s_dot[b] = acc;
        }
        float inv_rms = rsqrtf(s_dot[B + 1] / (float)hidden + B_RMS_EPS);
        s_cur_inv_rms = inv_rms;
        float inv_sqrt_d = rsqrtf((float)hidden);
        float max_s = -INFINITY;
        for (int b = 0; b < B; ++b) {
            s_w[b] = s_dot[b] * inv_sqrt_d;
            max_s = fmaxf(max_s, s_w[b]);
        }
        s_w[B] = s_dot[B] * inv_rms * inv_sqrt_d;
        max_s = fmaxf(max_s, s_w[B]);
        float sum_e = 0.0f;
        for (int b = 0; b <= B; ++b) {
            s_w[b] = expf(s_w[b] - max_s);
            sum_e += s_w[b];
        }
        for (int b = 0; b <= B; ++b) s_w[b] /= sum_e;
    }
    __syncthreads();

    float inv_rms = s_cur_inv_rms;
    float w_cur = inv_rms * s_w[B];
    float4* out4 = reinterpret_cast<float4*>(dst + ((size_t)q * M + m) * hidden);
    for (int i = tid; i < h4; i += blockDim.x) {
        float4 xi = cur4[i];
        float4 acc = make_float4(xi.x * w_cur, xi.y * w_cur, xi.z * w_cur, xi.w * w_cur);
        for (int b = 0; b < B; ++b) {
            float wb = s_w[b];
            float4 bi = stack4[(size_t)b * b_stride4 + m_off4 + (size_t)i];
            acc.x = fmaf(bi.x, wb, acc.x);
            acc.y = fmaf(bi.y, wb, acc.y);
            acc.z = fmaf(bi.z, wb, acc.z);
            acc.w = fmaf(bi.w, wb, acc.w);
        }
        out4[i] = acc;
    }
}

// R20.6: Fused DepthMix (Q=1) + RMSNorm (F32 -> BF16).
// Eliminates 49 kernel launches and 49 roundtrips through `d_b_mixed` per verify cycle!
__global__ __launch_bounds__(256, 4) void batch_depth_mix_rmsnorm_bf16_kernel(
    const float* __restrict__ block_stack, // [B, M, hidden] (already RMS-normalized)
    const float* __restrict__ cur,         // [M, hidden]
    const float* __restrict__ query,       // [1, hidden]
    const __nv_bfloat16* __restrict__ gamma, // [hidden]
    __nv_bfloat16* __restrict__ dst_bf16,  // [M, hidden]
    int B, int M, int hidden
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const float4* qv4 = reinterpret_cast<const float4*>(query);
    const float4* cur4 = reinterpret_cast<const float4*>(cur + (size_t)m * hidden);
    const float4* stack4 = reinterpret_cast<const float4*>(block_stack);
    int h4 = hidden >> 2;
    size_t m_off4 = (size_t)m * (size_t)h4;
    size_t b_stride4 = (size_t)M * (size_t)h4;

    constexpr int MAX_B = 8;
    float dot[MAX_B + 1];
    #pragma unroll
    for (int b = 0; b <= MAX_B; ++b) dot[b] = 0.0f;
    float cur_sq = 0.0f;

    for (int i = tid; i < h4; i += blockDim.x) {
        float4 qi = qv4[i];
        float4 xi = cur4[i];
        cur_sq = fmaf(xi.x, xi.x, fmaf(xi.y, xi.y, fmaf(xi.z, xi.z, fmaf(xi.w, xi.w, cur_sq))));
        dot[B] = fmaf(xi.x, qi.x, fmaf(xi.y, qi.y, fmaf(xi.z, qi.z, fmaf(xi.w, qi.w, dot[B]))));
        for (int b = 0; b < B; ++b) {
            float4 bi = stack4[(size_t)b * b_stride4 + m_off4 + (size_t)i];
            dot[b] = fmaf(bi.x, qi.x, fmaf(bi.y, qi.y, fmaf(bi.z, qi.z, fmaf(bi.w, qi.w, dot[b]))));
        }
    }

    __shared__ float s_warp[8][MAX_B + 2];
    for (int b = 0; b <= B; ++b) {
        float v = b_warp_sum(dot[b]);
        if (lane == 0) s_warp[wid][b] = v;
    }
    float sq_w = b_warp_sum(cur_sq);
    if (lane == 0) s_warp[wid][B + 1] = sq_w;
    __syncthreads();

    __shared__ float s_w[MAX_B + 1];
    __shared__ float s_cur_inv_rms;
    if (tid == 0) {
        float s_dot[MAX_B + 2];
        for (int b = 0; b <= B + 1; ++b) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) acc += s_warp[w][b];
            s_dot[b] = acc;
        }
        float inv_rms = rsqrtf(s_dot[B + 1] / (float)hidden + B_RMS_EPS);
        s_cur_inv_rms = inv_rms;
        float inv_sqrt_d = rsqrtf((float)hidden);
        float max_s = -INFINITY;
        for (int b = 0; b < B; ++b) {
            s_w[b] = s_dot[b] * inv_sqrt_d;
            max_s = fmaxf(max_s, s_w[b]);
        }
        s_w[B] = s_dot[B] * inv_rms * inv_sqrt_d;
        max_s = fmaxf(max_s, s_w[B]);
        float sum_e = 0.0f;
        for (int b = 0; b <= B; ++b) {
            s_w[b] = expf(s_w[b] - max_s);
            sum_e += s_w[b];
        }
        for (int b = 0; b <= B; ++b) s_w[b] /= sum_e;
    }
    __syncthreads();

    float inv_rms = s_cur_inv_rms;
    float w_cur = inv_rms * s_w[B];
    __align__(16) __shared__ float s_mix[B_HIDDEN]; // 9,216 B SMEM (16B-aligned for float4!)
    float mix_sq = 0.0f;
    for (int i = tid; i < h4; i += blockDim.x) {
        float4 xi = cur4[i];
        float4 acc = make_float4(xi.x * w_cur, xi.y * w_cur, xi.z * w_cur, xi.w * w_cur);
        for (int b = 0; b < B; ++b) {
            float wb = s_w[b];
            float4 bi = stack4[(size_t)b * b_stride4 + m_off4 + (size_t)i];
            acc.x = fmaf(bi.x, wb, acc.x);
            acc.y = fmaf(bi.y, wb, acc.y);
            acc.z = fmaf(bi.z, wb, acc.z);
            acc.w = fmaf(bi.w, wb, acc.w);
        }
        *reinterpret_cast<float4*>(s_mix + (i << 2)) = acc;
        mix_sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, mix_sq))));
    }
    float msq_w = b_warp_sum(mix_sq);
    if (lane == 0) s_warp[wid][0] = msq_w;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_warp[w][0];
        s_cur_inv_rms = rsqrtf(tot / (float)hidden + B_RMS_EPS);
    }
    __syncthreads();
    float out_inv = s_cur_inv_rms;
    __nv_bfloat16* dr = dst_bf16 + (size_t)m * hidden;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float gv = gamma ? __bfloat162float(gamma[i]) : 1.0f;
        dr[i] = __float2bfloat16(s_mix[i] * out_inv * gv);
    }
}

// ---------------------------------------------------------------------------
// 4. Batched Fused 6-Proj Dense BF16 GEMM (M <= 8): reads W ONCE for all M tokens!
// ---------------------------------------------------------------------------
template <int MAX_M>
__global__ void batch_fused_attn_6proj_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_q, // [M, 2304]
    const __nv_bfloat16* __restrict__ x_k, // [M, 2304]
    const __nv_bfloat16* __restrict__ x_v, // [M, 2304]
    const __nv_bfloat16* __restrict__ wq,
    const __nv_bfloat16* __restrict__ wk,
    const __nv_bfloat16* __restrict__ wv,
    const __nv_bfloat16* __restrict__ wr,
    const __nv_bfloat16* __restrict__ wgate,
    const __nv_bfloat16* __restrict__ wsink,
    __nv_bfloat16* __restrict__ yq,        // [M, 3072]
    __nv_bfloat16* __restrict__ yk,        // [M, 1024]
    __nv_bfloat16* __restrict__ yv,        // [M, 1024]
    __nv_bfloat16* __restrict__ yr,        // [M, 384]
    __nv_bfloat16* __restrict__ ygate,     // [M, 3072]
    __nv_bfloat16* __restrict__ ysink,     // [M, 24]
    int M
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_g = blockIdx.x * 4 + warp_id;
    if (row_g >= 8600) return;

    const __nv_bfloat16* x_base;
    const __nv_bfloat16* w_row;
    __nv_bfloat16* y_base;
    int y_stride;
    int local_r;

    if (row_g < 3072) {
        local_r = row_g; x_base = x_q; w_row = wq + (size_t)local_r * B_HIDDEN; y_base = yq; y_stride = 3072;
    } else if (row_g < 4096) {
        local_r = row_g - 3072; x_base = x_k; w_row = wk + (size_t)local_r * B_HIDDEN; y_base = yk; y_stride = 1024;
    } else if (row_g < 5120) {
        local_r = row_g - 4096; x_base = x_v; w_row = wv + (size_t)local_r * B_HIDDEN; y_base = yv; y_stride = 1024;
    } else if (row_g < 5504) {
        local_r = row_g - 5120; x_base = x_q; w_row = wr + (size_t)local_r * B_HIDDEN; y_base = yr; y_stride = 384;
    } else if (row_g < 8576) {
        local_r = row_g - 5504; x_base = x_q; w_row = wgate + (size_t)local_r * B_HIDDEN; y_base = ygate; y_stride = 3072;
    } else {
        local_r = row_g - 8576; x_base = x_q; w_row = wsink + (size_t)local_r * B_HIDDEN; y_base = ysink; y_stride = 24;
    }

    const uint4* wv4 = reinterpret_cast<const uint4*>(w_row);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kv = lane; kv < B_HIDDEN / 8; kv += 32) {
        uint4 wp = __ldg(wv4 + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        float2 wf[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(w2[i]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xp = __ldg(reinterpret_cast<const uint4*>(x_base + (size_t)m * B_HIDDEN) + kv);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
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
            float sum = b_warp_sum(acc[m]);
            if (lane == 0) y_base[(size_t)m * y_stride + local_r] = __float2bfloat16(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Batched Causal SConv4 (M <= 8) with Coalesced SoA Per-Step History Snapshots!
//    Saves state_hist[m, 3, C] (SoA for coalesced restore across all 48 visits!).
// ---------------------------------------------------------------------------
__global__ void batch_sconv4_causal_kernel(
    const __nv_bfloat16* __restrict__ cur,       // [M, C]
    const __nv_bfloat16* __restrict__ w_stat,    // [C, 4]
    const float* __restrict__ dyn_taps,          // [M, 8, 4] or nullptr
    float* __restrict__ state,                   // [C, 3] (read initial, write final after M-1)
    float* __restrict__ state_hist,              // [M, 3, C] SoA or nullptr (saves exact post-m state!)
    __nv_bfloat16* __restrict__ dst,             // [M, C]
    int M, int C, int n_heads, float inv_sqrt_scale
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float w0 = __bfloat162float(w_stat[c * 4 + 0]);
    float w1 = __bfloat162float(w_stat[c * 4 + 1]);
    float w2 = __bfloat162float(w_stat[c * 4 + 2]);
    float w3 = __bfloat162float(w_stat[c * 4 + 3]);

    float h0 = state[c * 3 + 0];
    float h1 = state[c * 3 + 1];
    float h2 = state[c * 3 + 2];
    int h = (n_heads > 1) ? (c / (C / n_heads)) : 0;

    for (int m = 0; m < M; ++m) {
        float x3 = __bfloat162float(cur[(size_t)m * C + c]);
        float y = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
        if (dyn_taps != nullptr) {
            const float* d = dyn_taps + ((size_t)m * n_heads + h) * 4;
            y += x3 * d[0] + h2 * d[1] + h1 * d[2] + h0 * d[3];
        }
        dst[(size_t)m * C + c] = __float2bfloat16((x3 + y) * inv_sqrt_scale);
        h0 = h1;
        h1 = h2;
        h2 = x3;
        if (state_hist != nullptr) {
            float* sh = state_hist + (size_t)m * 3 * C;
            sh[0 * C + c] = h0;
            sh[1 * C + c] = h1;
            sh[2 * C + c] = h2;
        }
    }
    state[c * 3 + 0] = h0;
    state[c * 3 + 1] = h1;
    state[c * 3 + 2] = h2;
}

// R20.9a: Fused SConv4 + Exact BF16 Round + Residual Add (0-ULP bit-exact!).
// Eliminates d_b_wo_conv / d_b_moe_conv DRAM round-trips and 96 launches/step.
__global__ void batch_sconv4_causal_residual_add_kernel(
    const __nv_bfloat16* __restrict__ cur,       // [M, C]
    const __nv_bfloat16* __restrict__ w_stat,    // [C, 4]
    const float* __restrict__ dyn_taps,          // [M, n_heads, 4] or nullptr
    float* __restrict__ state,                   // [C, 3]
    float* __restrict__ state_hist,              // [M, 3, C] SoA or nullptr
    float* __restrict__ res_cur_f32,             // [M, C] FP32 residual stream
    int add_a,                                   // 1: +=, 0: overwrite (=)
    int M, int C, int n_heads, float inv_sqrt_scale
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float w0 = __bfloat162float(w_stat[c * 4 + 0]);
    float w1 = __bfloat162float(w_stat[c * 4 + 1]);
    float w2 = __bfloat162float(w_stat[c * 4 + 2]);
    float w3 = __bfloat162float(w_stat[c * 4 + 3]);

    float h0 = state[c * 3 + 0];
    float h1 = state[c * 3 + 1];
    float h2 = state[c * 3 + 2];
    int h = (n_heads > 1) ? (c / (C / n_heads)) : 0;

    for (int m = 0; m < M; ++m) {
        size_t idx = (size_t)m * C + c;
        float x3 = __bfloat162float(cur[idx]);
        float y = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
        if (dyn_taps != nullptr) {
            const float* d = dyn_taps + ((size_t)m * n_heads + h) * 4;
            y += x3 * d[0] + h2 * d[1] + h1 * d[2] + h0 * d[3];
        }
        float out_bf16_f = __bfloat162float(__float2bfloat16((x3 + y) * inv_sqrt_scale));
        res_cur_f32[idx] = add_a ? (res_cur_f32[idx] + out_bf16_f) : out_bf16_f;
        h0 = h1;
        h1 = h2;
        h2 = x3;
        if (state_hist != nullptr) {
            float* sh = state_hist + (size_t)m * 3 * C;
            sh[0 * C + c] = h0;
            sh[1 * C + c] = h1;
            sh[2 * C + c] = h2;
        }
    }
    state[c * 3 + 0] = h0;
    state[c * 3 + 1] = h1;
    state[c * 3 + 2] = h2;
}

// ---------------------------------------------------------------------------
// R20.8b: Fused SWA-1024 K/V Prologue (SConv4 + Exact BF16 Round + L2Clip/RMSNorm + Ring Write)
// Replaces 5 launches (sconv4_k, sconv4_v, clip_k, rmsnorm_v, write_kv) with 1 launch on all
// 40 SWA visits -> 160 fewer launches/step, 100% bit-exact (including BF16 intermediate rounding)!
// Grid: dim3(16) — blocks 0..7 = K heads (L2-clip), blocks 8..15 = V heads (no-gamma RMSNorm).
// Block: 128 threads (thread d owns channel c = h * 128 + d).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4) void batch_sconv4_kv_norm_write_swa_kernel(
    const __nv_bfloat16* __restrict__ k_cur,     // [M, 1024]
    const __nv_bfloat16* __restrict__ v_cur,     // [M, 1024]
    const __nv_bfloat16* __restrict__ k_w_stat,  // [1024, 4]
    const __nv_bfloat16* __restrict__ v_w_stat,  // [1024, 4]
    float* __restrict__ k_state,                 // [1024, 3]
    float* __restrict__ v_state,                 // [1024, 3]
    float* __restrict__ k_state_hist,            // [M, 3, 1024] SoA or nullptr
    float* __restrict__ v_state_hist,            // [M, 3, 1024] SoA or nullptr
    __nv_bfloat16* __restrict__ k_cache,         // [2048, 1024]
    __nv_bfloat16* __restrict__ v_cache,         // [2048, 1024]
    const int32_t* __restrict__ d_pos_base,      // [1]
    float inv_sqrt_scale,
    float qk_clip,
    int M
) {
    int b = blockIdx.x;
    bool is_v = (b >= B_KV_HEADS);
    int h = is_v ? (b - B_KV_HEADS) : b;
    int d = threadIdx.x; // 0..127
    int c = h * B_HEAD_DIM + d;

    const __nv_bfloat16* cur = is_v ? v_cur : k_cur;
    const __nv_bfloat16* w_stat = is_v ? v_w_stat : k_w_stat;
    float* state = is_v ? v_state : k_state;
    float* state_hist = is_v ? v_state_hist : k_state_hist;
    __nv_bfloat16* cache = is_v ? v_cache : k_cache;

    float w0 = __bfloat162float(w_stat[c * 4 + 0]);
    float w1 = __bfloat162float(w_stat[c * 4 + 1]);
    float w2 = __bfloat162float(w_stat[c * 4 + 2]);
    float w3 = __bfloat162float(w_stat[c * 4 + 3]);
    float h0 = state[c * 3 + 0];
    float h1 = state[c * 3 + 1];
    float h2 = state[c * 3 + 2];
    int pos_base = *d_pos_base;

    __shared__ float s_sq[4];
    __shared__ float s_mult;

    for (int m = 0; m < M; ++m) {
        float x3 = __bfloat162float(cur[(size_t)m * B_KV_DIM + c]);
        float y = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
        // Exact BF16 intermediate round-trip matching unfused sconv4 -> clip/rmsnorm
        float val = __bfloat162float(__float2bfloat16((x3 + y) * inv_sqrt_scale));
        h0 = h1;
        h1 = h2;
        h2 = x3;
        if (state_hist != nullptr) {
            float* sh = state_hist + (size_t)m * 3 * B_KV_DIM;
            sh[0 * B_KV_DIM + c] = h0;
            sh[1 * B_KV_DIM + c] = h1;
            sh[2 * B_KV_DIM + c] = h2;
        }
        float sq = b_warp_sum(val * val);
        if ((d & 31) == 0) s_sq[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
            if (is_v) {
                s_mult = rsqrtf(tot / (float)B_HEAD_DIM + B_RMS_EPS);
            } else {
                float norm = sqrtf(tot);
                s_mult = (norm > qk_clip) ? (qk_clip / norm) : 1.0f;
            }
        }
        __syncthreads();
        int pos = pos_base + m;
        size_t dst_slot = (size_t)(pos & B_SWA_MASK);
        cache[dst_slot * B_KV_DIM + c] = __float2bfloat16(val * s_mult);
        if (m + 1 < M) __syncthreads();
    }
    state[c * 3 + 0] = h0;
    state[c * 3 + 1] = h1;
    state[c * 3 + 2] = h2;
}

// ---------------------------------------------------------------------------
// 6. Batched QK/R L2-Clip (with device-side pos_base -> CUDA Graph safe!) + V RMSNorm
// ---------------------------------------------------------------------------
__global__ void batch_head_scale_l2_clip_kernel(
    __nv_bfloat16* __restrict__ x,           // [M, n_heads, dim]
    const __nv_bfloat16* __restrict__ scale, // [n_heads, dim] or nullptr
    float threshold,
    const int32_t* __restrict__ d_pos_base,  // [1] device pos
    int apply_log_tau,
    int M, int n_heads, int dim
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_heads || m >= M) return;

    __nv_bfloat16* row = x + ((size_t)m * n_heads + h) * dim;
    const __nv_bfloat16* srow = scale ? (scale + h * dim) : nullptr;

    __shared__ float s_sq[4];
    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (srow) v *= __bfloat162float(srow[i]);
        sq = fmaf(v, v, sq);
    }
    sq = b_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();

    __shared__ float s_mult;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        float norm = sqrtf(tot);
        float clip_s = (norm > threshold) ? (threshold / norm) : 1.0f;
        float tau = 1.0f;
        if (apply_log_tau) {
            int pos = (*d_pos_base) + m;
            float ratio = ((float)(pos + 1)) / B_LOG_FLOOR;
            if (ratio > 1.0f) tau = 1.0f + B_LOG_ALPHA * logf(ratio);
        }
        s_mult = clip_s * tau;
    }
    __syncthreads();

    float mult = s_mult;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (srow) v *= __bfloat162float(srow[i]);
        row[i] = __float2bfloat16(v * mult);
    }
}

// R20.9a: Fused SWA Q + R L2-clip (grid=(24, M), block=128; saves 40 launches/step, 0-ULP exact!)
__global__ void batch_q_r_scale_l2_clip_swa_kernel(
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ q_scale,
    float q_threshold,
    __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ r_scale,
    float r_threshold,
    int M, int n_heads, int q_dim, int r_dim
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_heads || m >= M) return;

    __nv_bfloat16* qrow = q + ((size_t)m * n_heads + h) * q_dim;
    const __nv_bfloat16* qsrow = q_scale ? (q_scale + h * q_dim) : nullptr;
    __shared__ float s_sq[4];
    float sq_q = 0.0f;
    for (int i = tid; i < q_dim; i += 128) {
        float v = __bfloat162float(qrow[i]);
        if (qsrow) v *= __bfloat162float(qsrow[i]);
        sq_q = fmaf(v, v, sq_q);
    }
    sq_q = b_warp_sum(sq_q);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq_q;

    // Warp 0 simultaneously reduces R (dim=16) with zero extra barrier!
    float r_val = 0.0f;
    float r_mult = 1.0f;
    if (tid < 32) {
        __nv_bfloat16* rrow = r + ((size_t)m * n_heads + h) * r_dim;
        const __nv_bfloat16* rsrow = r_scale ? (r_scale + h * r_dim) : nullptr;
        float sq_r = 0.0f;
        if (tid < r_dim) {
            r_val = __bfloat162float(rrow[tid]);
            if (rsrow) r_val *= __bfloat162float(rsrow[tid]);
            sq_r = r_val * r_val;
        }
        sq_r = __shfl_sync(0xFFFFFFFFu, b_warp_sum(sq_r), 0);
        float rn = sqrtf(sq_r);
        r_mult = (rn > r_threshold) ? (r_threshold / rn) : 1.0f;
        if (tid < r_dim) rrow[tid] = __float2bfloat16(r_val * r_mult);
    }
    __syncthreads();

    float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
    float qn = sqrtf(tot);
    float q_mult = (qn > q_threshold) ? (q_threshold / qn) : 1.0f;
    for (int i = tid; i < q_dim; i += 128) {
        float v = __bfloat162float(qrow[i]);
        if (qsrow) v *= __bfloat162float(qsrow[i]);
        qrow[i] = __float2bfloat16(v * q_mult);
    }
}

__global__ void batch_head_rmsnorm_no_gamma_kernel(
    __nv_bfloat16* __restrict__ v, // [M, n_heads, dim]
    int M, int n_heads, int dim
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_heads || m >= M) return;
    __nv_bfloat16* row = v + ((size_t)m * n_heads + h) * dim;
    __shared__ float s_sq[4];
    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float x = __bfloat162float(row[i]);
        sq = fmaf(x, x, sq);
    }
    sq = b_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)dim + B_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < dim; i += blockDim.x) row[i] = __float2bfloat16(__bfloat162float(row[i]) * inv);
}

__global__ void batch_compute_rel_bias_kernel(
    const __nv_bfloat16* __restrict__ r_cur,    // [M, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj, // [16, 1024]
    const __nv_bfloat16* __restrict__ sinks,    // [M, 24]
    const int32_t* __restrict__ d_pos_base,     // [1] device pos_base (nullable -> full 1025)
    float* __restrict__ rel_bias,               // [M, 24, 1025]
    int M
) {
    int h = blockIdx.y;
    int m = blockIdx.z;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= B_Q_HEADS || m >= M || d >= 1025) return;

    // Clamp relative bias compute to active window [0 .. min(cur_pos+1, 1025)) plus sink index 1024
    int max_dist = d_pos_base ? min((*d_pos_base) + m + 1, 1025) : 1025;
    if (d >= max_dist && d != 1024) return;

    float sink_val = __bfloat162float(sinks[m * B_Q_HEADS + h]);
    size_t out_off = ((size_t)m * B_Q_HEADS + h) * 1025 + d;
    if (d == 1024) {
        rel_bias[out_off] = -sink_val;
        return;
    }
    float acc = 0.0f;
    const __nv_bfloat16* rh = r_cur + ((size_t)m * B_Q_HEADS + h) * B_D_REL;
    #pragma unroll
    for (int k = 0; k < B_D_REL; ++k) {
        acc = fmaf(__bfloat162float(rh[k]), __bfloat162float(rel_proj[k * B_REL_EXT + d]), acc);
    }
    rel_bias[out_off] = acc - sink_val;
}

// Write M consecutive tokens into Paged Global KV or SWA-1024 Ring Buffer (device pos_base -> CUDA Graph safe!)
__global__ void batch_write_kv_kernel(
    const __nv_bfloat16* __restrict__ k_cur, // [M, 1024]
    const __nv_bfloat16* __restrict__ v_cur, // [M, 1024]
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table, // [max_pages] or nullptr for linear global
    const int32_t* __restrict__ d_pos_base,
    int is_swa,
    int M
) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= B_KV_DIM) return;
    int pos = (*d_pos_base) + m;
    size_t dst_slot;
    if (is_swa) {
        dst_slot = (size_t)(pos & B_SWA_MASK);
    } else if (block_table != nullptr) {
        int phys_blk = block_table[pos >> 7];
        dst_slot = ((size_t)phys_blk << 7) | (size_t)(pos & 127);
    } else {
        dst_slot = (size_t)pos;
    }
    k_cache[dst_slot * B_KV_DIM + i] = k_cur[(size_t)m * B_KV_DIM + i];
    v_cache[dst_slot * B_KV_DIM + i] = v_cur[(size_t)m * B_KV_DIM + i];
}

// ---------------------------------------------------------------------------
// 7. Hill-Climb R10: mr2..mr8 Shared-KV Paged GQA-3 Split Attention!
//    - M==1: Zero-SMEM single-warp fast path with block_table + L2::evict_first streaming hints.
//    - M>=2: Reads each 16-token K/V tile ONCE into 8 KB SMEM via 128-bit uint4 streaming loads
//      and reuses it across ALL M query tokens AND ALL 3 GQA Q-heads (up to 8x less DRAM traffic!)
// ---------------------------------------------------------------------------
__global__ void batch_causal_attn_split_stage1(
    const __nv_bfloat16* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_bias,           // [M, 24, 1025]
    const __nv_bfloat16* __restrict__ k_cache,    // Global: [max_pages*128, 8, 128], SWA: [1024, 8, 128]
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,      // [max_pages] or nullptr
    const int32_t* __restrict__ d_pos_base,       // [1] device pos
    int is_swa,
    int num_splits,
    float* __restrict__ partial_out,              // [M, 24, num_splits, 128]
    float* __restrict__ partial_m,                // [M, 24, num_splits]
    float* __restrict__ partial_l                 // [M, 24, num_splits]
) {
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    int m = blockIdx.z;
    int lane = threadIdx.x;
    float inv_sqrt_d = 1.0f / sqrtf((float)B_HEAD_DIM);

    int cur_pos = (*d_pos_base) + m;
    int win_len = is_swa ? min(cur_pos + 1, 1024) : (cur_pos + 1);
    int win_start = cur_pos + 1 - win_len;
    int num_pages = (cur_pos + 1 + 127) >> 7;

    float q0[3], q1[3], q2[3], q3[3];
    float m_run[3], l_run[3];
    float o0[3], o1[3], o2[3], o3[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int qh = kvh * 3 + g;
        uint2 qp = *reinterpret_cast<const uint2*>(q + ((size_t)m * B_Q_HEADS + qh) * B_HEAD_DIM + lane * 4);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
        float2 qa = __bfloat1622float2(qb[0]);
        float2 qc = __bfloat1622float2(qb[1]);
        q0[g] = qa.x * inv_sqrt_d; q1[g] = qa.y * inv_sqrt_d;
        q2[g] = qc.x * inv_sqrt_d; q3[g] = qc.y * inv_sqrt_d;
        m_run[g] = -INFINITY;
        l_run[g] = 0.0f;
        o0[g] = o1[g] = o2[g] = o3[g] = 0.0f;
    }

    const uint64_t l2_pol = l2_policy_evict_first();
    // Fixed 128-token page-strided splits: identical KV elements & order per cur_pos across ALL M!
    for (int page = split; page < num_pages; page += num_splits) {
        int p_start = max(win_start, page << 7);
        int p_end = min(cur_pos + 1, (page + 1) << 7);
        if (p_start >= p_end) continue;
        for (int pos = p_start; pos < p_end; ++pos) {
            size_t slot;
            if (is_swa) {
                slot = (size_t)(pos & B_SWA_MASK);
            } else if (block_table != nullptr) {
                int phys_blk = block_table[pos >> 7];
                slot = ((size_t)phys_blk << 7) | (size_t)(pos & 127);
            } else {
                slot = (size_t)pos;
            }
            size_t kv_off = (slot * B_KV_HEADS + kvh) * B_HEAD_DIM + lane * 4;

            uint2 kp = is_swa ? __ldg(reinterpret_cast<const uint2*>(k_cache + kv_off))
                              : ld_stream_evict_first_u2(k_cache + kv_off, l2_pol);
            uint2 vp = is_swa ? __ldg(reinterpret_cast<const uint2*>(v_cache + kv_off))
                              : ld_stream_evict_first_u2(v_cache + kv_off, l2_pol);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
            float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
            float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

            int dist = cur_pos - pos;
            int r_idx = (dist < 1024) ? dist : 1024;

            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                int qh = kvh * 3 + g;
                float dot = fmaf(q0[g], ka.x, fmaf(q1[g], ka.y, fmaf(q2[g], kc.x, q3[g] * kc.y)));
                float score = b_warp_allreduce(dot) + rel_bias[((size_t)m * B_Q_HEADS + qh) * 1025 + r_idx];

                float new_m = fmaxf(m_run[g], score);
                float exp_old = (m_run[g] == -INFINITY) ? 0.0f : __expf(m_run[g] - new_m);
                float exp_cur = __expf(score - new_m);
                o0[g] = fmaf(o0[g], exp_old, exp_cur * va.x);
                o1[g] = fmaf(o1[g], exp_old, exp_cur * va.y);
                o2[g] = fmaf(o2[g], exp_old, exp_cur * vc.x);
                o3[g] = fmaf(o3[g], exp_old, exp_cur * vc.y);
                l_run[g] = fmaf(l_run[g], exp_old, exp_cur);
                m_run[g] = new_m;
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int qh = kvh * 3 + g;
        size_t base = ((size_t)m * B_Q_HEADS + qh) * num_splits + split;
        float* dst = partial_out + base * B_HEAD_DIM + lane * 4;
        dst[0] = o0[g]; dst[1] = o1[g]; dst[2] = o2[g]; dst[3] = o3[g];
        if (lane == 0) {
            partial_m[base] = m_run[g];
            partial_l[base] = l_run[g];
        }
    }
}

// Shared-KV Paged Attention for M in {2,3,4,5,6,8}:
//   - Grid: (8 KV heads, num_splits)
//   - Each CTA owns all 3 GQA Q-heads x M query tokens, split into (3 * M_GROUPS) warps
//     where each warp handles 1 Q-head x up to MR_SUB query tokens in registers (40 regs/thread!).
//   - Each 16-token K/V tile is loaded ONCE into SMEM using 128-bit uint4 streaming loads
//     with L1::no_allocate + L2::evict_first (for global) + block_table indirection!
template <int MR_SUB>
__global__ void batch_causal_attn_shared_kv_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_bias,           // [M, 24, 1025]
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,      // [max_pages] or nullptr
    const int32_t* __restrict__ d_pos_base,       // [1]
    int is_swa,
    int num_splits,
    int M,
    float* __restrict__ partial_out,              // [M, 24, num_splits, 128]
    float* __restrict__ partial_m,                // [M, 24, num_splits]
    float* __restrict__ partial_l                 // [M, 24, num_splits]
) {
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = warp_id % 3;
    int m_base = blockIdx.z * 16 + (warp_id / 3) * MR_SUB;
    int qh = kvh * 3 + g;

    float inv_sqrt_d = 1.0f / sqrtf((float)B_HEAD_DIM);
    int pos_base = *d_pos_base;
    int win_start = is_swa ? max(0, pos_base + 1 - 1024) : 0;
    int win_end = pos_base + M;
    int num_pages = (win_end + 127) >> 7;

    float q0[MR_SUB], q1[MR_SUB], q2[MR_SUB], q3[MR_SUB];
    float m_run[MR_SUB], l_run[MR_SUB];
    float o0[MR_SUB], o1[MR_SUB], o2[MR_SUB], o3[MR_SUB];
    int cur_pos[MR_SUB];
    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int m = m_base + t;
        cur_pos[t] = pos_base + m;
        m_run[t] = -INFINITY;
        l_run[t] = 0.0f;
        o0[t] = o1[t] = o2[t] = o3[t] = 0.0f;
        if (m < M) {
            uint2 qp = *reinterpret_cast<const uint2*>(q + ((size_t)m * B_Q_HEADS + qh) * B_HEAD_DIM + lane * 4);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
            float2 qa = __bfloat1622float2(qb[0]);
            float2 qc = __bfloat1622float2(qb[1]);
            q0[t] = qa.x * inv_sqrt_d; q1[t] = qa.y * inv_sqrt_d;
            q2[t] = qc.x * inv_sqrt_d; q3[t] = qc.y * inv_sqrt_d;
        } else {
            q0[t] = q1[t] = q2[t] = q3[t] = 0.0f;
        }
    }

    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];
    // MR=2 is SWA-only. Compile out the streaming policy and global load path.
    const uint64_t l2_pol = MR_SUB == 2 ? 0 : l2_policy_evict_first();

    // Fixed 128-token page-strided splits: identical KV elements & order per cur_pos across ALL M!
    for (int page = split; page < num_pages; page += num_splits) {
        int p_start = max(win_start, page << 7);
        int p_end = min(win_end, (page + 1) << 7);
        if (p_start >= p_end) continue;
        for (int t_base = p_start; t_base < p_end; t_base += 16) {
            int tile_len = min(16, p_end - t_base);
            int total_vec = tile_len * 16; // 16 uint4s = 128 BF16 per KV row
            for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
                bool is_v = idx >= total_vec;
                int idx2 = is_v ? (idx - total_vec) : idx;
                int ti = idx2 >> 4;
                int vi = idx2 & 15;
                int pos = t_base + ti;
                size_t slot;
                if (is_swa) {
                    slot = (size_t)(pos & B_SWA_MASK);
                } else if (block_table != nullptr) {
                    int phys_blk = block_table[pos >> 7];
                    slot = ((size_t)phys_blk << 7) | (size_t)(pos & 127);
                } else {
                    slot = (size_t)pos;
                }
                const __nv_bfloat16* base_ptr = (is_v ? v_cache : k_cache) + (slot * B_KV_HEADS + kvh) * B_HEAD_DIM;
                const uint4* src = reinterpret_cast<const uint4*>(base_ptr) + vi;
                uint4 val = (MR_SUB == 2 || is_swa) ? __ldg(src) : ld_stream_evict_first_u4(src, l2_pol);
                if (is_v) s_v[ti][vi] = val;
                else s_k[ti][vi] = val;
            }
            __syncthreads();

            for (int ti = 0; ti < tile_len; ++ti) {
                int pos = t_base + ti;
                uint2 kp = reinterpret_cast<const uint2*>(s_k[ti])[lane];
                uint2 vp = reinterpret_cast<const uint2*>(s_v[ti])[lane];
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

                #pragma unroll
                for (int t = 0; t < MR_SUB; ++t) {
                    int m = m_base + t;
                    if (m < M && pos <= cur_pos[t]) {
                        int dist = cur_pos[t] - pos;
                        if (!is_swa || dist < 1024) {
                            int r_idx = (dist < 1024) ? dist : 1024;
                            float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                            float score = b_warp_allreduce(dot) + rel_bias[((size_t)m * B_Q_HEADS + qh) * 1025 + r_idx];

                            float new_m = fmaxf(m_run[t], score);
                            float exp_old = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - new_m);
                            float exp_cur = __expf(score - new_m);
                            o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                            o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                            o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                            o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                            l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                            m_run[t] = new_m;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int m = m_base + t;
        if (m < M) {
            size_t base = ((size_t)m * B_Q_HEADS + qh) * num_splits + split;
            float* dst = partial_out + base * B_HEAD_DIM + lane * 4;
            dst[0] = o0[t]; dst[1] = o1[t]; dst[2] = o2[t]; dst[3] = o3[t];
            if (lane == 0) {
                partial_m[base] = m_run[t];
                partial_l[base] = l_run[t];
            }
        }
    }
}

void launch_batch_causal_attn_split_stage1(
    const __nv_bfloat16* q,
    const float* rel_bias,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* block_table,
    const int32_t* d_pos_base,
    int is_swa,
    int num_splits,
    int M,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    cudaStream_t stream
) {
    static const bool solo_mr2 = [] {
        const char* p = getenv("INKLING_SOLO_SWA_MR2");
        return !(p && p[0] == '0' && p[1] == '\0');
    }();
    if (solo_mr2 && is_swa && M >= 4 && M <= 8) {
        const int nw = 3 * ((M + 1) / 2);
        batch_causal_attn_shared_kv_stage1_kernel<2><<<dim3(8, num_splits), nw * 32, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, block_table, d_pos_base, is_swa, num_splits, M,
            partial_out, partial_m, partial_l);
        return;
    }
    if (M <= 1) {
        // R13-C: Unify M=1 BF16 attention with shared-KV kernel (<1>, 3 warps) for exact 0-ULP M=1==M=16 parity!
        batch_causal_attn_shared_kv_stage1_kernel<1><<<dim3(8, num_splits), 96, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, block_table, d_pos_base, is_swa, num_splits, M,
            partial_out, partial_m, partial_l);
    } else if (M <= 4) {
        // 3 warps (96 threads) sharing 1 KV tile across all 3 GQA heads x up to 4 query tokens!
        batch_causal_attn_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 96, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, block_table, d_pos_base, is_swa, num_splits, M,
            partial_out, partial_m, partial_l);
    } else if (M <= 8) {
        // 6 warps (192 threads) sharing 1 KV tile across all 3 GQA heads x up to 8 query tokens!
        batch_causal_attn_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 192, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, block_table, d_pos_base, is_swa, num_splits, M,
            partial_out, partial_m, partial_l);
    } else if (M <= 12) {
        // 9 warps (288 threads) sharing 1 KV tile across all 3 GQA heads x up to 12 query tokens (0 extra regs/thread)!
        batch_causal_attn_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 288, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, block_table, d_pos_base, is_swa, num_splits, M,
            partial_out, partial_m, partial_l);
    } else if (M <= 16) {
        // 12 warps (384 threads) sharing 1 KV tile across all 3 GQA heads x up to 16 query tokens (0 extra regs/thread)!
        batch_causal_attn_shared_kv_stage1_kernel<4><<<dim3(8, num_splits, 1), 384, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, block_table, d_pos_base, is_swa, num_splits, M,
            partial_out, partial_m, partial_l);
    } else {
        // Tile M > 16 across blockIdx.z with 384 thr (12 warps <= 65,536 regs/CTA on sm_121a; L2-shared KV)!
        int z_tiles = (M + 15) / 16;
        batch_causal_attn_shared_kv_stage1_kernel<4><<<dim3(8, num_splits, z_tiles), 384, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, block_table, d_pos_base, is_swa, num_splits, M,
            partial_out, partial_m, partial_l);
    }
}

// ---------------------------------------------------------------------------
// R20.7b: Split-K 8-Warp Register-Direct MMA (mma.sync.aligned.m16n8k16) PICO12
// 16 output rows/CTA (2 n-tiles x 8 warps splitting K), ZERO __syncthreads() in K-loop!
// Contiguous 8*t..8*t+7 K-order matches single uint4 __ldg loads of x and uint2+u32 W loads.
// HI_M=false (M<=8) and HI_M=true (M<=16) execute identical FP32 MMA reduction on rows 0..7.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void b_mma_m16n8k16_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#else
    (void)c0; (void)c1; (void)c2; (void)c3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

// 538 CTAs x 256 threads (8 warps splitting K=2304 -> 72 tiles32 -> 9 steps/warp exact!):
//   [0..192): wq (3072), [192..256): wk (1024), [256..320): wv (1024),
//   [320..344): wr (384), [344..536): wgate (3072), [536..538): wsink (24, tail=8 on 537).
template <bool HI_M>
__global__ __launch_bounds__(256, 2) void batch_fused_attn_6proj_pico12_splitk_kernel(
    const __nv_bfloat16* __restrict__ x_q,
    const __nv_bfloat16* __restrict__ x_k,
    const __nv_bfloat16* __restrict__ x_v,
    Pico12GpuView wq, Pico12GpuView wk, Pico12GpuView wv,
    Pico12GpuView wr, Pico12GpuView wgate,
    const __nv_bfloat16* __restrict__ wsink,
    __nv_bfloat16* __restrict__ yq,
    __nv_bfloat16* __restrict__ yk,
    __nv_bfloat16* __restrict__ yv,
    __nv_bfloat16* __restrict__ yr,
    __nv_bfloat16* __restrict__ ygate,
    __nv_bfloat16* __restrict__ ysink,
    int M
) {
    constexpr int WK = 8;
    constexpr int RB = HI_M ? 16 : 8;
    constexpr int K_TILES32 = B_HIDDEN / 32; // 72 = 8 warps * 9 steps exact
    constexpr int K_STEPS = K_TILES32 / WK;  // 9

    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2; // 0..7
    int t = lane & 3;  // 0..3

    const __nv_bfloat16* x_base;
    __nv_bfloat16* y_base;
    int y_stride, base_row, base_nt;
    int active_cols = 16;
    bool is_wsink = false;
    Pico12GpuView mat{};

    if (bid < 192) {
        x_base = x_q; y_base = yq; y_stride = 3072; mat = wq; base_row = bid * 16; base_nt = bid * 2;
    } else if (bid < 256) {
        x_base = x_k; y_base = yk; y_stride = 1024; mat = wk; base_row = (bid - 192) * 16; base_nt = (bid - 192) * 2;
    } else if (bid < 320) {
        x_base = x_v; y_base = yv; y_stride = 1024; mat = wv; base_row = (bid - 256) * 16; base_nt = (bid - 256) * 2;
    } else if (bid < 344) {
        x_base = x_q; y_base = yr; y_stride = 384; mat = wr; base_row = (bid - 320) * 16; base_nt = (bid - 320) * 2;
    } else if (bid < 536) {
        x_base = x_q; y_base = ygate; y_stride = 3072; mat = wgate; base_row = (bid - 344) * 16; base_nt = (bid - 344) * 2;
    } else {
        x_base = x_q; y_base = ysink; y_stride = 24; is_wsink = true;
        base_row = (bid - 536) * 16; base_nt = (bid - 536) * 2;
        if (bid == 537) active_cols = 8;
    }

    const uint64_t l2_pol = l2_policy_evict_first();
    const bool live0 = (g < M);
    const bool live1 = HI_M && (g + 8 < M);
    const __nv_bfloat16* x_row0 = x_base + (size_t)(live0 ? g : 0) * B_HIDDEN;
    const __nv_bfloat16* x_row1 = x_base + (size_t)(live1 ? (g + 8) : 0) * B_HIDDEN;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    int kt_start = wid * K_STEPS;
    if (!is_wsink) {
        size_t t0_base = (size_t)base_nt * K_TILES32 + kt_start;
        size_t t1_base = (size_t)(base_nt + 1) * K_TILES32 + kt_start;
        #pragma unroll 3
        for (int s = 0; s < K_STEPS; ++s) {
            size_t ti0 = t0_base + s;
            size_t ti1 = t1_base + s;
            uint2 lo0 = ld_stream_evict_first_u2(mat.frag_low + ti0 * 32 + lane, l2_pol);
            uint32_t hi0 = ld_stream_evict_first_u32(mat.frag_hi4 + ti0 * 32 + lane, l2_pol);
            uint2 lo1 = ld_stream_evict_first_u2(mat.frag_low + ti1 * 32 + lane, l2_pol);
            uint32_t hi1 = ld_stream_evict_first_u32(mat.frag_hi4 + ti1 * 32 + lane, l2_pol);

            int k_col = (kt_start + s) * 32 + 8 * t;
            uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x_row0 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xb = live1 ? __ldg(reinterpret_cast<const uint4*>(x_row1 + k_col)) : make_uint4(0u, 0u, 0u, 0u);

            uint4 bf0 = pico12_decode_frag_b8_exact(
                lo0, hi0, mat.lut[0], mat.lut[1], mat.escapes, mat.tile_ptr, mat.entries, ti0, lane);
            b_mma_m16n8k16_bf16_f32(c00, c01, c02, c03, xa.x, xb.x, xa.y, xb.y, bf0.x, bf0.y);
            b_mma_m16n8k16_bf16_f32(c00, c01, c02, c03, xa.z, xb.z, xa.w, xb.w, bf0.z, bf0.w);

            uint4 bf1 = pico12_decode_frag_b8_exact(
                lo1, hi1, mat.lut[0], mat.lut[1], mat.escapes, mat.tile_ptr, mat.entries, ti1, lane);
            b_mma_m16n8k16_bf16_f32(c10, c11, c12, c13, xa.x, xb.x, xa.y, xb.y, bf1.x, bf1.y);
            b_mma_m16n8k16_bf16_f32(c10, c11, c12, c13, xa.z, xb.z, xa.w, xb.w, bf1.z, bf1.w);
        }
    } else {
        const __nv_bfloat16* w0_row = wsink + (size_t)(base_row + g) * B_HIDDEN;
        const __nv_bfloat16* w1_row = wsink + (size_t)(base_row + 8 + g) * B_HIDDEN;
        #pragma unroll 3
        for (int s = 0; s < K_STEPS; ++s) {
            int k_col = (kt_start + s) * 32 + 8 * t;
            uint4 bf0 = __ldg(reinterpret_cast<const uint4*>(w0_row + k_col));
            uint4 bf1 = (active_cols == 16)
                ? __ldg(reinterpret_cast<const uint4*>(w1_row + k_col))
                : make_uint4(0u, 0u, 0u, 0u);
            uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x_row0 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xb = live1 ? __ldg(reinterpret_cast<const uint4*>(x_row1 + k_col)) : make_uint4(0u, 0u, 0u, 0u);

            b_mma_m16n8k16_bf16_f32(c00, c01, c02, c03, xa.x, xb.x, xa.y, xb.y, bf0.x, bf0.y);
            b_mma_m16n8k16_bf16_f32(c00, c01, c02, c03, xa.z, xb.z, xa.w, xb.w, bf0.z, bf0.w);
            b_mma_m16n8k16_bf16_f32(c10, c11, c12, c13, xa.x, xb.x, xa.y, xb.y, bf1.x, bf1.y);
            b_mma_m16n8k16_bf16_f32(c10, c11, c12, c13, xa.z, xb.z, xa.w, xb.w, bf1.z, bf1.w);
        }
    }

    __shared__ float s_red[WK][RB][16];
    s_red[wid][g][2 * t + 0] = c00;
    s_red[wid][g][2 * t + 1] = c01;
    s_red[wid][g][8 + 2 * t + 0] = c10;
    s_red[wid][g][8 + 2 * t + 1] = c11;
    if constexpr (HI_M) {
        s_red[wid][g + 8][2 * t + 0] = c02;
        s_red[wid][g + 8][2 * t + 1] = c03;
        s_red[wid][g + 8][8 + 2 * t + 0] = c12;
        s_red[wid][g + 8][8 + 2 * t + 1] = c13;
    }
    __syncthreads();

    if (tid < M * 16) {
        int m = tid >> 4;
        int r = tid & 15;
        if (r < active_cols) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < WK; ++w) acc += s_red[w][m][r];
            y_base[(size_t)m * y_stride + base_row + r] = __float2bfloat16(acc);
        }
    }
}

// R20.9b: Single-pass M<=32 PICO12 Split-K MMA (decodes PICO12 weights ONCE for all 32 tokens!).
__global__ __launch_bounds__(256, 2) void batch_fused_attn_6proj_pico12_splitk_m32_kernel(
    const __nv_bfloat16* __restrict__ x_q,
    const __nv_bfloat16* __restrict__ x_k,
    const __nv_bfloat16* __restrict__ x_v,
    Pico12GpuView wq, Pico12GpuView wk, Pico12GpuView wv,
    Pico12GpuView wr, Pico12GpuView wgate,
    const __nv_bfloat16* __restrict__ wsink,
    __nv_bfloat16* __restrict__ yq,
    __nv_bfloat16* __restrict__ yk,
    __nv_bfloat16* __restrict__ yv,
    __nv_bfloat16* __restrict__ yr,
    __nv_bfloat16* __restrict__ ygate,
    __nv_bfloat16* __restrict__ ysink,
    int M
) {
    constexpr int WK = 8;
    constexpr int K_TILES32 = B_HIDDEN / 32;
    constexpr int K_STEPS = K_TILES32 / WK;

    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    const __nv_bfloat16* x_base;
    __nv_bfloat16* y_base;
    int y_stride, base_row, base_nt;
    int active_cols = 16;
    bool is_wsink = false;
    Pico12GpuView mat{};

    if (bid < 192) {
        x_base = x_q; y_base = yq; y_stride = 3072; mat = wq; base_row = bid * 16; base_nt = bid * 2;
    } else if (bid < 256) {
        x_base = x_k; y_base = yk; y_stride = 1024; mat = wk; base_row = (bid - 192) * 16; base_nt = (bid - 192) * 2;
    } else if (bid < 320) {
        x_base = x_v; y_base = yv; y_stride = 1024; mat = wv; base_row = (bid - 256) * 16; base_nt = (bid - 256) * 2;
    } else if (bid < 344) {
        x_base = x_q; y_base = yr; y_stride = 384; mat = wr; base_row = (bid - 320) * 16; base_nt = (bid - 320) * 2;
    } else if (bid < 536) {
        x_base = x_q; y_base = ygate; y_stride = 3072; mat = wgate; base_row = (bid - 344) * 16; base_nt = (bid - 344) * 2;
    } else {
        x_base = x_q; y_base = ysink; y_stride = 24; is_wsink = true;
        base_row = (bid - 536) * 16; base_nt = (bid - 536) * 2;
        if (bid == 537) active_cols = 8;
    }

    const uint64_t l2_pol = l2_policy_evict_first();
    const bool live0 = (g < M), live1 = (g + 8 < M), live2 = (g + 16 < M), live3 = (g + 24 < M);
    const __nv_bfloat16* x_r0 = x_base + (size_t)(live0 ? g : 0) * B_HIDDEN;
    const __nv_bfloat16* x_r1 = x_base + (size_t)(live1 ? (g + 8) : 0) * B_HIDDEN;
    const __nv_bfloat16* x_r2 = x_base + (size_t)(live2 ? (g + 16) : 0) * B_HIDDEN;
    const __nv_bfloat16* x_r3 = x_base + (size_t)(live3 ? (g + 24) : 0) * B_HIDDEN;

    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
    float b00 = 0, b01 = 0, b02 = 0, b03 = 0, b10 = 0, b11 = 0, b12 = 0, b13 = 0;

    int kt_start = wid * K_STEPS;
    if (!is_wsink) {
        size_t t0_base = (size_t)base_nt * K_TILES32 + kt_start;
        size_t t1_base = (size_t)(base_nt + 1) * K_TILES32 + kt_start;
        #pragma unroll 2
        for (int s = 0; s < K_STEPS; ++s) {
            size_t ti0 = t0_base + s;
            size_t ti1 = t1_base + s;
            uint2 lo0 = ld_stream_evict_first_u2(mat.frag_low + ti0 * 32 + lane, l2_pol);
            uint32_t hi0 = ld_stream_evict_first_u32(mat.frag_hi4 + ti0 * 32 + lane, l2_pol);
            uint2 lo1 = ld_stream_evict_first_u2(mat.frag_low + ti1 * 32 + lane, l2_pol);
            uint32_t hi1 = ld_stream_evict_first_u32(mat.frag_hi4 + ti1 * 32 + lane, l2_pol);

            int k_col = (kt_start + s) * 32 + 8 * t;
            uint4 bf0 = pico12_decode_frag_b8_exact(
                lo0, hi0, mat.lut[0], mat.lut[1], mat.escapes, mat.tile_ptr, mat.entries, ti0, lane);
            uint4 bf1 = pico12_decode_frag_b8_exact(
                lo1, hi1, mat.lut[0], mat.lut[1], mat.escapes, mat.tile_ptr, mat.entries, ti1, lane);

            uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x_r0 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xb = live1 ? __ldg(reinterpret_cast<const uint4*>(x_r1 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
            b_mma_m16n8k16_bf16_f32(a00, a01, a02, a03, xa.x, xb.x, xa.y, xb.y, bf0.x, bf0.y);
            b_mma_m16n8k16_bf16_f32(a00, a01, a02, a03, xa.z, xb.z, xa.w, xb.w, bf0.z, bf0.w);
            b_mma_m16n8k16_bf16_f32(a10, a11, a12, a13, xa.x, xb.x, xa.y, xb.y, bf1.x, bf1.y);
            b_mma_m16n8k16_bf16_f32(a10, a11, a12, a13, xa.z, xb.z, xa.w, xb.w, bf1.z, bf1.w);

            xa = live2 ? __ldg(reinterpret_cast<const uint4*>(x_r2 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
            xb = live3 ? __ldg(reinterpret_cast<const uint4*>(x_r3 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
            b_mma_m16n8k16_bf16_f32(b00, b01, b02, b03, xa.x, xb.x, xa.y, xb.y, bf0.x, bf0.y);
            b_mma_m16n8k16_bf16_f32(b00, b01, b02, b03, xa.z, xb.z, xa.w, xb.w, bf0.z, bf0.w);
            b_mma_m16n8k16_bf16_f32(b10, b11, b12, b13, xa.x, xb.x, xa.y, xb.y, bf1.x, bf1.y);
            b_mma_m16n8k16_bf16_f32(b10, b11, b12, b13, xa.z, xb.z, xa.w, xb.w, bf1.z, bf1.w);
        }
    } else {
        const __nv_bfloat16* w0_row = wsink + (size_t)(base_row + g) * B_HIDDEN;
        const __nv_bfloat16* w1_row = wsink + (size_t)(base_row + 8 + g) * B_HIDDEN;
        #pragma unroll 2
        for (int s = 0; s < K_STEPS; ++s) {
            int k_col = (kt_start + s) * 32 + 8 * t;
            uint4 bf0 = __ldg(reinterpret_cast<const uint4*>(w0_row + k_col));
            uint4 bf1 = (active_cols == 16) ? __ldg(reinterpret_cast<const uint4*>(w1_row + k_col)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x_r0 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xb = live1 ? __ldg(reinterpret_cast<const uint4*>(x_r1 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
            b_mma_m16n8k16_bf16_f32(a00, a01, a02, a03, xa.x, xb.x, xa.y, xb.y, bf0.x, bf0.y);
            b_mma_m16n8k16_bf16_f32(a00, a01, a02, a03, xa.z, xb.z, xa.w, xb.w, bf0.z, bf0.w);
            b_mma_m16n8k16_bf16_f32(a10, a11, a12, a13, xa.x, xb.x, xa.y, xb.y, bf1.x, bf1.y);
            b_mma_m16n8k16_bf16_f32(a10, a11, a12, a13, xa.z, xb.z, xa.w, xb.w, bf1.z, bf1.w);
            xa = live2 ? __ldg(reinterpret_cast<const uint4*>(x_r2 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
            xb = live3 ? __ldg(reinterpret_cast<const uint4*>(x_r3 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
            b_mma_m16n8k16_bf16_f32(b00, b01, b02, b03, xa.x, xb.x, xa.y, xb.y, bf0.x, bf0.y);
            b_mma_m16n8k16_bf16_f32(b00, b01, b02, b03, xa.z, xb.z, xa.w, xb.w, bf0.z, bf0.w);
            b_mma_m16n8k16_bf16_f32(b10, b11, b12, b13, xa.x, xb.x, xa.y, xb.y, bf1.x, bf1.y);
            b_mma_m16n8k16_bf16_f32(b10, b11, b12, b13, xa.z, xb.z, xa.w, xb.w, bf1.z, bf1.w);
        }
    }

    __shared__ float s_red[WK][16][16];
    s_red[wid][g][2 * t + 0] = a00; s_red[wid][g][2 * t + 1] = a01;
    s_red[wid][g][8 + 2 * t + 0] = a10; s_red[wid][g][8 + 2 * t + 1] = a11;
    s_red[wid][g + 8][2 * t + 0] = a02; s_red[wid][g + 8][2 * t + 1] = a03;
    s_red[wid][g + 8][8 + 2 * t + 0] = a12; s_red[wid][g + 8][8 + 2 * t + 1] = a13;
    __syncthreads();
    if (tid < 256) {
        int m = tid >> 4, r = tid & 15;
        if (m < M && r < active_cols) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < WK; ++w) acc += s_red[w][m][r];
            y_base[(size_t)m * y_stride + base_row + r] = __float2bfloat16(acc);
        }
    }
    __syncthreads();
    s_red[wid][g][2 * t + 0] = b00; s_red[wid][g][2 * t + 1] = b01;
    s_red[wid][g][8 + 2 * t + 0] = b10; s_red[wid][g][8 + 2 * t + 1] = b11;
    s_red[wid][g + 8][2 * t + 0] = b02; s_red[wid][g + 8][2 * t + 1] = b03;
    s_red[wid][g + 8][8 + 2 * t + 0] = b12; s_red[wid][g + 8][8 + 2 * t + 1] = b13;
    __syncthreads();
    if (tid < (M - 16) * 16) {
        int m = tid >> 4, r = tid & 15;
        if (r < active_cols) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < WK; ++w) acc += s_red[w][m][r];
            y_base[(size_t)(m + 16) * y_stride + base_row + r] = __float2bfloat16(acc);
        }
    }
}

// R20.9e: Single-pass M<=64 PICO12 Split-K MMA (decodes PICO12 weights ONCE for all 64 tokens!).
__global__ __launch_bounds__(256, 1) void batch_fused_attn_6proj_pico12_splitk_m64_kernel(
    const __nv_bfloat16* __restrict__ x_q,
    const __nv_bfloat16* __restrict__ x_k,
    const __nv_bfloat16* __restrict__ x_v,
    Pico12GpuView wq, Pico12GpuView wk, Pico12GpuView wv,
    Pico12GpuView wr, Pico12GpuView wgate,
    const __nv_bfloat16* __restrict__ wsink,
    __nv_bfloat16* __restrict__ yq,
    __nv_bfloat16* __restrict__ yk,
    __nv_bfloat16* __restrict__ yv,
    __nv_bfloat16* __restrict__ yr,
    __nv_bfloat16* __restrict__ ygate,
    __nv_bfloat16* __restrict__ ysink,
    int M
) {
    constexpr int WK = 8;
    constexpr int K_TILES32 = B_HIDDEN / 32;
    constexpr int K_STEPS = K_TILES32 / WK;

    int bid = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const __nv_bfloat16* x_base;
    __nv_bfloat16* y_base;
    int y_stride, base_row, base_nt, active_cols = 16;
    bool is_wsink = false;
    Pico12GpuView mat{};

    if (bid < 192) {
        x_base = x_q; y_base = yq; y_stride = 3072; mat = wq; base_row = bid * 16; base_nt = bid * 2;
    } else if (bid < 256) {
        x_base = x_k; y_base = yk; y_stride = 1024; mat = wk; base_row = (bid - 192) * 16; base_nt = (bid - 192) * 2;
    } else if (bid < 320) {
        x_base = x_v; y_base = yv; y_stride = 1024; mat = wv; base_row = (bid - 256) * 16; base_nt = (bid - 256) * 2;
    } else if (bid < 344) {
        x_base = x_q; y_base = yr; y_stride = 384; mat = wr; base_row = (bid - 320) * 16; base_nt = (bid - 320) * 2;
    } else if (bid < 536) {
        x_base = x_q; y_base = ygate; y_stride = 3072; mat = wgate; base_row = (bid - 344) * 16; base_nt = (bid - 344) * 2;
    } else {
        x_base = x_q; y_base = ysink; y_stride = 24; is_wsink = true;
        base_row = (bid - 536) * 16; base_nt = (bid - 536) * 2;
        if (bid == 537) active_cols = 8;
    }

    const uint64_t l2_pol = l2_policy_evict_first();
    const bool l0 = (g < M), l1 = (g + 8 < M), l2 = (g + 16 < M), l3 = (g + 24 < M);
    const bool l4 = (g + 32 < M), l5 = (g + 40 < M), l6 = (g + 48 < M), l7 = (g + 56 < M);
    const __nv_bfloat16* xr0 = x_base + (size_t)(l0 ? g : 0) * B_HIDDEN;
    const __nv_bfloat16* xr1 = x_base + (size_t)(l1 ? (g + 8) : 0) * B_HIDDEN;
    const __nv_bfloat16* xr2 = x_base + (size_t)(l2 ? (g + 16) : 0) * B_HIDDEN;
    const __nv_bfloat16* xr3 = x_base + (size_t)(l3 ? (g + 24) : 0) * B_HIDDEN;
    const __nv_bfloat16* xr4 = x_base + (size_t)(l4 ? (g + 32) : 0) * B_HIDDEN;
    const __nv_bfloat16* xr5 = x_base + (size_t)(l5 ? (g + 40) : 0) * B_HIDDEN;
    const __nv_bfloat16* xr6 = x_base + (size_t)(l6 ? (g + 48) : 0) * B_HIDDEN;
    const __nv_bfloat16* xr7 = x_base + (size_t)(l7 ? (g + 56) : 0) * B_HIDDEN;

    float a00=0,a01=0,a02=0,a03=0,a10=0,a11=0,a12=0,a13=0;
    float b00=0,b01=0,b02=0,b03=0,b10=0,b11=0,b12=0,b13=0;
    float c00=0,c01=0,c02=0,c03=0,c10=0,c11=0,c12=0,c13=0;
    float d00=0,d01=0,d02=0,d03=0,d10=0,d11=0,d12=0,d13=0;

    int kt_start = wid * K_STEPS;
    if (!is_wsink) {
        size_t t0_base = (size_t)base_nt * K_TILES32 + kt_start;
        size_t t1_base = (size_t)(base_nt + 1) * K_TILES32 + kt_start;
        for (int s = 0; s < K_STEPS; ++s) {
            size_t ti0 = t0_base + s, ti1 = t1_base + s;
            uint2 lo0 = ld_stream_evict_first_u2(mat.frag_low + ti0 * 32 + lane, l2_pol);
            uint32_t hi0 = ld_stream_evict_first_u32(mat.frag_hi4 + ti0 * 32 + lane, l2_pol);
            uint2 lo1 = ld_stream_evict_first_u2(mat.frag_low + ti1 * 32 + lane, l2_pol);
            uint32_t hi1 = ld_stream_evict_first_u32(mat.frag_hi4 + ti1 * 32 + lane, l2_pol);
            int kc = (kt_start + s) * 32 + 8 * t;
            uint4 bf0 = pico12_decode_frag_b8_exact(lo0, hi0, mat.lut[0], mat.lut[1], mat.escapes, mat.tile_ptr, mat.entries, ti0, lane);
            uint4 bf1 = pico12_decode_frag_b8_exact(lo1, hi1, mat.lut[0], mat.lut[1], mat.escapes, mat.tile_ptr, mat.entries, ti1, lane);
            auto mac_pair = [&](const __nv_bfloat16* ra, bool la, const __nv_bfloat16* rb, bool lb,
                                float& p00, float& p01, float& p02, float& p03,
                                float& p10, float& p11, float& p12, float& p13) {
                uint4 xa = la ? __ldg(reinterpret_cast<const uint4*>(ra + kc)) : make_uint4(0u,0u,0u,0u);
                uint4 xb = lb ? __ldg(reinterpret_cast<const uint4*>(rb + kc)) : make_uint4(0u,0u,0u,0u);
                b_mma_m16n8k16_bf16_f32(p00,p01,p02,p03, xa.x,xb.x,xa.y,xb.y, bf0.x,bf0.y);
                b_mma_m16n8k16_bf16_f32(p00,p01,p02,p03, xa.z,xb.z,xa.w,xb.w, bf0.z,bf0.w);
                b_mma_m16n8k16_bf16_f32(p10,p11,p12,p13, xa.x,xb.x,xa.y,xb.y, bf1.x,bf1.y);
                b_mma_m16n8k16_bf16_f32(p10,p11,p12,p13, xa.z,xb.z,xa.w,xb.w, bf1.z,bf1.w);
            };
            mac_pair(xr0,l0,xr1,l1, a00,a01,a02,a03,a10,a11,a12,a13);
            mac_pair(xr2,l2,xr3,l3, b00,b01,b02,b03,b10,b11,b12,b13);
            mac_pair(xr4,l4,xr5,l5, c00,c01,c02,c03,c10,c11,c12,c13);
            mac_pair(xr6,l6,xr7,l7, d00,d01,d02,d03,d10,d11,d12,d13);
        }
    } else {
        const __nv_bfloat16* w0_row = wsink + (size_t)(base_row + g) * B_HIDDEN;
        const __nv_bfloat16* w1_row = wsink + (size_t)(base_row + 8 + g) * B_HIDDEN;
        for (int s = 0; s < K_STEPS; ++s) {
            int kc = (kt_start + s) * 32 + 8 * t;
            uint4 bf0 = __ldg(reinterpret_cast<const uint4*>(w0_row + kc));
            uint4 bf1 = (active_cols == 16) ? __ldg(reinterpret_cast<const uint4*>(w1_row + kc)) : make_uint4(0u,0u,0u,0u);
            auto mac_pair = [&](const __nv_bfloat16* ra, bool la, const __nv_bfloat16* rb, bool lb,
                                float& p00, float& p01, float& p02, float& p03,
                                float& p10, float& p11, float& p12, float& p13) {
                uint4 xa = la ? __ldg(reinterpret_cast<const uint4*>(ra + kc)) : make_uint4(0u,0u,0u,0u);
                uint4 xb = lb ? __ldg(reinterpret_cast<const uint4*>(rb + kc)) : make_uint4(0u,0u,0u,0u);
                b_mma_m16n8k16_bf16_f32(p00,p01,p02,p03, xa.x,xb.x,xa.y,xb.y, bf0.x,bf0.y);
                b_mma_m16n8k16_bf16_f32(p00,p01,p02,p03, xa.z,xb.z,xa.w,xb.w, bf0.z,bf0.w);
                b_mma_m16n8k16_bf16_f32(p10,p11,p12,p13, xa.x,xb.x,xa.y,xb.y, bf1.x,bf1.y);
                b_mma_m16n8k16_bf16_f32(p10,p11,p12,p13, xa.z,xb.z,xa.w,xb.w, bf1.z,bf1.w);
            };
            mac_pair(xr0,l0,xr1,l1, a00,a01,a02,a03,a10,a11,a12,a13);
            mac_pair(xr2,l2,xr3,l3, b00,b01,b02,b03,b10,b11,b12,b13);
            mac_pair(xr4,l4,xr5,l5, c00,c01,c02,c03,c10,c11,c12,c13);
            mac_pair(xr6,l6,xr7,l7, d00,d01,d02,d03,d10,d11,d12,d13);
        }
    }

    __shared__ float s_red[WK][16][16];
    auto flush_tile = [&](int m_off, float p00, float p01, float p02, float p03,
                          float p10, float p11, float p12, float p13) {
        if (m_off > 0) __syncthreads();
        s_red[wid][g][2 * t + 0] = p00; s_red[wid][g][2 * t + 1] = p01;
        s_red[wid][g][8 + 2 * t + 0] = p10; s_red[wid][g][8 + 2 * t + 1] = p11;
        s_red[wid][g + 8][2 * t + 0] = p02; s_red[wid][g + 8][2 * t + 1] = p03;
        s_red[wid][g + 8][8 + 2 * t + 0] = p12; s_red[wid][g + 8][8 + 2 * t + 1] = p13;
        __syncthreads();
        if (m_off < M && tid < (M - m_off) * 16) {
            int m = tid >> 4, r = tid & 15;
            if (r < active_cols) {
                float acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < WK; ++w) acc += s_red[w][m][r];
                y_base[(size_t)(m + m_off) * y_stride + base_row + r] = __float2bfloat16(acc);
            }
        }
    };
    flush_tile(0,  a00,a01,a02,a03,a10,a11,a12,a13);
    flush_tile(16, b00,b01,b02,b03,b10,b11,b12,b13);
    flush_tile(32, c00,c01,c02,c03,c10,c11,c12,c13);
    flush_tile(48, d00,d01,d02,d03,d10,d11,d12,d13);
}

void launch_batch_fused_attn_6proj_pico12(
    const __nv_bfloat16* x_q, const __nv_bfloat16* x_k, const __nv_bfloat16* x_v,
    Pico12GpuView wq, Pico12GpuView wk, Pico12GpuView wv,
    Pico12GpuView wr, Pico12GpuView wgate,
    const __nv_bfloat16* wsink,
    __nv_bfloat16* yq, __nv_bfloat16* yk, __nv_bfloat16* yv,
    __nv_bfloat16* yr, __nv_bfloat16* ygate, __nv_bfloat16* ysink,
    int M, cudaStream_t stream
) {
    dim3 grid(538);
    if (M <= 8) {
        batch_fused_attn_6proj_pico12_splitk_kernel<false><<<grid, 256, 0, stream>>>(
            x_q, x_k, x_v, wq, wk, wv, wr, wgate, wsink, yq, yk, yv, yr, ygate, ysink, M);
    } else if (M <= 16) {
        batch_fused_attn_6proj_pico12_splitk_kernel<true><<<grid, 256, 0, stream>>>(
            x_q, x_k, x_v, wq, wk, wv, wr, wgate, wsink, yq, yk, yv, yr, ygate, ysink, M);
    } else if (M <= 32) {
        batch_fused_attn_6proj_pico12_splitk_m32_kernel<<<grid, 256, 0, stream>>>(
            x_q, x_k, x_v, wq, wk, wv, wr, wgate, wsink, yq, yk, yv, yr, ygate, ysink, M);
    } else if (M <= 64) {
        batch_fused_attn_6proj_pico12_splitk_m64_kernel<<<grid, 256, 0, stream>>>(
            x_q, x_k, x_v, wq, wk, wv, wr, wgate, wsink, yq, yk, yv, yr, ygate, ysink, M);
    } else {
        for (int m0 = 0; m0 < M; m0 += 64) {
            int cm = (M - m0 < 64) ? (M - m0) : 64;
            launch_batch_fused_attn_6proj_pico12(
                x_q + (size_t)m0 * B_HIDDEN, x_k + (size_t)m0 * B_HIDDEN, x_v + (size_t)m0 * B_HIDDEN,
                wq, wk, wv, wr, wgate, wsink,
                yq + (size_t)m0 * 3072, yk + (size_t)m0 * 1024, yv + (size_t)m0 * 1024,
                yr + (size_t)m0 * 384, ygate + (size_t)m0 * 3072, ysink + (size_t)m0 * 24, cm, stream);
        }
    }
}

template <bool HI_M>
__global__ __launch_bounds__(256, 2) void batch_dense_gemm_pico12_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    Pico12GpuView w,
    __nv_bfloat16* __restrict__ y,
    int M
) {
    constexpr int WK = 8;
    constexpr int RB = HI_M ? 16 : 8;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int base_nt = blockIdx.x * 2;
    int base_row = blockIdx.x * 16;
    bool has_nt1 = (base_nt + 1 < w.n_tiles);
    int active_cols = has_nt1 ? 16 : 8;

    const uint64_t l2_pol = l2_policy_evict_first();
    int cols = w.cols;
    int k_tiles32 = w.k_tiles32;
    int k_steps = (k_tiles32 + WK - 1) / WK;
    int kt_start = wid * k_steps;
    int kt_end = min(k_tiles32, kt_start + k_steps);

    const bool live0 = (g < M);
    const bool live1 = HI_M && (g + 8 < M);
    const __nv_bfloat16* x_row0 = x + (size_t)(live0 ? g : 0) * cols;
    const __nv_bfloat16* x_row1 = x + (size_t)(live1 ? (g + 8) : 0) * cols;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    size_t t0_row = (size_t)base_nt * k_tiles32;
    size_t t1_row = (size_t)(base_nt + 1) * k_tiles32;

    #pragma unroll 4
    for (int kt = kt_start; kt < kt_end; ++kt) {
        size_t ti0 = t0_row + kt;
        uint2 lo0 = ld_stream_evict_first_u2(w.frag_low + ti0 * 32 + lane, l2_pol);
        uint32_t hi0 = ld_stream_evict_first_u32(w.frag_hi4 + ti0 * 32 + lane, l2_pol);
        uint2 lo1 = make_uint2(0u, 0u);
        uint32_t hi1 = 0u;
        size_t ti1 = t1_row + kt;
        if (has_nt1) {
            lo1 = ld_stream_evict_first_u2(w.frag_low + ti1 * 32 + lane, l2_pol);
            hi1 = ld_stream_evict_first_u32(w.frag_hi4 + ti1 * 32 + lane, l2_pol);
        }

        int k_col = kt * 32 + 8 * t;
        uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x_row0 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 xb = live1 ? __ldg(reinterpret_cast<const uint4*>(x_row1 + k_col)) : make_uint4(0u, 0u, 0u, 0u);

        uint4 bf0 = pico12_decode_frag_b8_exact(
            lo0, hi0, w.lut[0], w.lut[1], w.escapes, w.tile_ptr, w.entries, ti0, lane);
        b_mma_m16n8k16_bf16_f32(c00, c01, c02, c03, xa.x, xb.x, xa.y, xb.y, bf0.x, bf0.y);
        b_mma_m16n8k16_bf16_f32(c00, c01, c02, c03, xa.z, xb.z, xa.w, xb.w, bf0.z, bf0.w);

        if (has_nt1) {
            uint4 bf1 = pico12_decode_frag_b8_exact(
                lo1, hi1, w.lut[0], w.lut[1], w.escapes, w.tile_ptr, w.entries, ti1, lane);
            b_mma_m16n8k16_bf16_f32(c10, c11, c12, c13, xa.x, xb.x, xa.y, xb.y, bf1.x, bf1.y);
            b_mma_m16n8k16_bf16_f32(c10, c11, c12, c13, xa.z, xb.z, xa.w, xb.w, bf1.z, bf1.w);
        }
    }

    __shared__ float s_red[WK][RB][16];
    s_red[wid][g][2 * t + 0] = c00;
    s_red[wid][g][2 * t + 1] = c01;
    s_red[wid][g][8 + 2 * t + 0] = c10;
    s_red[wid][g][8 + 2 * t + 1] = c11;
    if constexpr (HI_M) {
        s_red[wid][g + 8][2 * t + 0] = c02;
        s_red[wid][g + 8][2 * t + 1] = c03;
        s_red[wid][g + 8][8 + 2 * t + 0] = c12;
        s_red[wid][g + 8][8 + 2 * t + 1] = c13;
    }
    __syncthreads();

    if (tid < M * 16) {
        int m = tid >> 4;
        int r = tid & 15;
        if (r < active_cols) {
            float acc = 0.0f;
            #pragma unroll
            for (int wk = 0; wk < WK; ++wk) acc += s_red[wk][m][r];
            y[(size_t)m * w.rows + base_row + r] = __float2bfloat16(acc);
        }
    }
}

__global__ __launch_bounds__(256, 2) void batch_dense_gemm_pico12_splitk_m32_kernel(
    const __nv_bfloat16* __restrict__ x,
    Pico12GpuView w,
    __nv_bfloat16* __restrict__ y,
    int M
) {
    constexpr int WK = 8;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int base_nt = blockIdx.x * 2, base_row = blockIdx.x * 16;
    bool has_nt1 = (base_nt + 1 < w.n_tiles);
    int active_cols = has_nt1 ? 16 : 8;
    const uint64_t l2_pol = l2_policy_evict_first();
    int cols = w.cols, k_tiles32 = w.k_tiles32;
    int k_steps = (k_tiles32 + WK - 1) / WK;
    int kt_start = wid * k_steps, kt_end = min(k_tiles32, kt_start + k_steps);

    const bool live0 = (g < M), live1 = (g + 8 < M), live2 = (g + 16 < M), live3 = (g + 24 < M);
    const __nv_bfloat16* x_r0 = x + (size_t)(live0 ? g : 0) * cols;
    const __nv_bfloat16* x_r1 = x + (size_t)(live1 ? (g + 8) : 0) * cols;
    const __nv_bfloat16* x_r2 = x + (size_t)(live2 ? (g + 16) : 0) * cols;
    const __nv_bfloat16* x_r3 = x + (size_t)(live3 ? (g + 24) : 0) * cols;

    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
    float b00 = 0, b01 = 0, b02 = 0, b03 = 0, b10 = 0, b11 = 0, b12 = 0, b13 = 0;
    size_t t0_row = (size_t)base_nt * k_tiles32;
    size_t t1_row = (size_t)(base_nt + 1) * k_tiles32;

    #pragma unroll 2
    for (int kt = kt_start; kt < kt_end; ++kt) {
        size_t ti0 = t0_row + kt;
        uint2 lo0 = ld_stream_evict_first_u2(w.frag_low + ti0 * 32 + lane, l2_pol);
        uint32_t hi0 = ld_stream_evict_first_u32(w.frag_hi4 + ti0 * 32 + lane, l2_pol);
        uint4 bf0 = pico12_decode_frag_b8_exact(
            lo0, hi0, w.lut[0], w.lut[1], w.escapes, w.tile_ptr, w.entries, ti0, lane);
        uint4 bf1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_nt1) {
            size_t ti1 = t1_row + kt;
            uint2 lo1 = ld_stream_evict_first_u2(w.frag_low + ti1 * 32 + lane, l2_pol);
            uint32_t hi1 = ld_stream_evict_first_u32(w.frag_hi4 + ti1 * 32 + lane, l2_pol);
            bf1 = pico12_decode_frag_b8_exact(
                lo1, hi1, w.lut[0], w.lut[1], w.escapes, w.tile_ptr, w.entries, ti1, lane);
        }
        int k_col = kt * 32 + 8 * t;
        uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x_r0 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 xb = live1 ? __ldg(reinterpret_cast<const uint4*>(x_r1 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
        b_mma_m16n8k16_bf16_f32(a00, a01, a02, a03, xa.x, xb.x, xa.y, xb.y, bf0.x, bf0.y);
        b_mma_m16n8k16_bf16_f32(a00, a01, a02, a03, xa.z, xb.z, xa.w, xb.w, bf0.z, bf0.w);
        if (has_nt1) {
            b_mma_m16n8k16_bf16_f32(a10, a11, a12, a13, xa.x, xb.x, xa.y, xb.y, bf1.x, bf1.y);
            b_mma_m16n8k16_bf16_f32(a10, a11, a12, a13, xa.z, xb.z, xa.w, xb.w, bf1.z, bf1.w);
        }
        xa = live2 ? __ldg(reinterpret_cast<const uint4*>(x_r2 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
        xb = live3 ? __ldg(reinterpret_cast<const uint4*>(x_r3 + k_col)) : make_uint4(0u, 0u, 0u, 0u);
        b_mma_m16n8k16_bf16_f32(b00, b01, b02, b03, xa.x, xb.x, xa.y, xb.y, bf0.x, bf0.y);
        b_mma_m16n8k16_bf16_f32(b00, b01, b02, b03, xa.z, xb.z, xa.w, xb.w, bf0.z, bf0.w);
        if (has_nt1) {
            b_mma_m16n8k16_bf16_f32(b10, b11, b12, b13, xa.x, xb.x, xa.y, xb.y, bf1.x, bf1.y);
            b_mma_m16n8k16_bf16_f32(b10, b11, b12, b13, xa.z, xb.z, xa.w, xb.w, bf1.z, bf1.w);
        }
    }

    __shared__ float s_red[WK][16][16];
    s_red[wid][g][2 * t + 0] = a00; s_red[wid][g][2 * t + 1] = a01;
    s_red[wid][g][8 + 2 * t + 0] = a10; s_red[wid][g][8 + 2 * t + 1] = a11;
    s_red[wid][g + 8][2 * t + 0] = a02; s_red[wid][g + 8][2 * t + 1] = a03;
    s_red[wid][g + 8][8 + 2 * t + 0] = a12; s_red[wid][g + 8][8 + 2 * t + 1] = a13;
    __syncthreads();
    if (tid < 256) {
        int m = tid >> 4, r = tid & 15;
        if (m < M && r < active_cols) {
            float acc = 0.0f;
            #pragma unroll
            for (int wk = 0; wk < WK; ++wk) acc += s_red[wk][m][r];
            y[(size_t)m * w.rows + base_row + r] = __float2bfloat16(acc);
        }
    }
    __syncthreads();
    s_red[wid][g][2 * t + 0] = b00; s_red[wid][g][2 * t + 1] = b01;
    s_red[wid][g][8 + 2 * t + 0] = b10; s_red[wid][g][8 + 2 * t + 1] = b11;
    s_red[wid][g + 8][2 * t + 0] = b02; s_red[wid][g + 8][2 * t + 1] = b03;
    s_red[wid][g + 8][8 + 2 * t + 0] = b12; s_red[wid][g + 8][8 + 2 * t + 1] = b13;
    __syncthreads();
    if (tid < (M - 16) * 16) {
        int m = tid >> 4, r = tid & 15;
        if (r < active_cols) {
            float acc = 0.0f;
            #pragma unroll
            for (int wk = 0; wk < WK; ++wk) acc += s_red[wk][m][r];
            y[(size_t)(m + 16) * w.rows + base_row + r] = __float2bfloat16(acc);
        }
    }
}

// R20.9e: Single-pass M<=64 PICO12 Split-K dense GEMM (decodes PICO12 weights ONCE for all 64 tokens!).
__global__ __launch_bounds__(256, 1) void batch_dense_gemm_pico12_splitk_m64_kernel(
    const __nv_bfloat16* __restrict__ x,
    Pico12GpuView w,
    __nv_bfloat16* __restrict__ y,
    int M
) {
    constexpr int WK = 8;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int base_nt = blockIdx.x * 2, base_row = blockIdx.x * 16;
    bool has_nt1 = (base_nt + 1 < w.n_tiles);
    int active_cols = has_nt1 ? 16 : 8;
    const uint64_t l2_pol = l2_policy_evict_first();
    int cols = w.cols, k_tiles32 = w.k_tiles32;
    int k_steps = (k_tiles32 + WK - 1) / WK;
    int kt_start = wid * k_steps, kt_end = min(k_tiles32, kt_start + k_steps);

    const bool l0 = (g < M), l1 = (g + 8 < M), l2 = (g + 16 < M), l3 = (g + 24 < M);
    const bool l4 = (g + 32 < M), l5 = (g + 40 < M), l6 = (g + 48 < M), l7 = (g + 56 < M);
    const __nv_bfloat16* xr0 = x + (size_t)(l0 ? g : 0) * cols;
    const __nv_bfloat16* xr1 = x + (size_t)(l1 ? (g + 8) : 0) * cols;
    const __nv_bfloat16* xr2 = x + (size_t)(l2 ? (g + 16) : 0) * cols;
    const __nv_bfloat16* xr3 = x + (size_t)(l3 ? (g + 24) : 0) * cols;
    const __nv_bfloat16* xr4 = x + (size_t)(l4 ? (g + 32) : 0) * cols;
    const __nv_bfloat16* xr5 = x + (size_t)(l5 ? (g + 40) : 0) * cols;
    const __nv_bfloat16* xr6 = x + (size_t)(l6 ? (g + 48) : 0) * cols;
    const __nv_bfloat16* xr7 = x + (size_t)(l7 ? (g + 56) : 0) * cols;

    float a00=0,a01=0,a02=0,a03=0,a10=0,a11=0,a12=0,a13=0;
    float b00=0,b01=0,b02=0,b03=0,b10=0,b11=0,b12=0,b13=0;
    float c00=0,c01=0,c02=0,c03=0,c10=0,c11=0,c12=0,c13=0;
    float d00=0,d01=0,d02=0,d03=0,d10=0,d11=0,d12=0,d13=0;
    size_t t0_row = (size_t)base_nt * k_tiles32;
    size_t t1_row = (size_t)(base_nt + 1) * k_tiles32;

    for (int kt = kt_start; kt < kt_end; ++kt) {
        size_t ti0 = t0_row + kt;
        uint2 lo0 = ld_stream_evict_first_u2(w.frag_low + ti0 * 32 + lane, l2_pol);
        uint32_t hi0 = ld_stream_evict_first_u32(w.frag_hi4 + ti0 * 32 + lane, l2_pol);
        uint4 bf0 = pico12_decode_frag_b8_exact(lo0, hi0, w.lut[0], w.lut[1], w.escapes, w.tile_ptr, w.entries, ti0, lane);
        uint4 bf1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_nt1) {
            size_t ti1 = t1_row + kt;
            uint2 lo1 = ld_stream_evict_first_u2(w.frag_low + ti1 * 32 + lane, l2_pol);
            uint32_t hi1 = ld_stream_evict_first_u32(w.frag_hi4 + ti1 * 32 + lane, l2_pol);
            bf1 = pico12_decode_frag_b8_exact(lo1, hi1, w.lut[0], w.lut[1], w.escapes, w.tile_ptr, w.entries, ti1, lane);
        }
        int kc = kt * 32 + 8 * t;
        auto mac_pair = [&](const __nv_bfloat16* ra, bool la, const __nv_bfloat16* rb, bool lb,
                            float& p00, float& p01, float& p02, float& p03,
                            float& p10, float& p11, float& p12, float& p13) {
            uint4 xa = la ? __ldg(reinterpret_cast<const uint4*>(ra + kc)) : make_uint4(0u,0u,0u,0u);
            uint4 xb = lb ? __ldg(reinterpret_cast<const uint4*>(rb + kc)) : make_uint4(0u,0u,0u,0u);
            b_mma_m16n8k16_bf16_f32(p00,p01,p02,p03, xa.x,xb.x,xa.y,xb.y, bf0.x,bf0.y);
            b_mma_m16n8k16_bf16_f32(p00,p01,p02,p03, xa.z,xb.z,xa.w,xb.w, bf0.z,bf0.w);
            if (has_nt1) {
                b_mma_m16n8k16_bf16_f32(p10,p11,p12,p13, xa.x,xb.x,xa.y,xb.y, bf1.x,bf1.y);
                b_mma_m16n8k16_bf16_f32(p10,p11,p12,p13, xa.z,xb.z,xa.w,xb.w, bf1.z,bf1.w);
            }
        };
        mac_pair(xr0,l0,xr1,l1, a00,a01,a02,a03,a10,a11,a12,a13);
        mac_pair(xr2,l2,xr3,l3, b00,b01,b02,b03,b10,b11,b12,b13);
        mac_pair(xr4,l4,xr5,l5, c00,c01,c02,c03,c10,c11,c12,c13);
        mac_pair(xr6,l6,xr7,l7, d00,d01,d02,d03,d10,d11,d12,d13);
    }

    __shared__ float s_red[WK][16][16];
    auto flush_tile = [&](int m_off, float p00, float p01, float p02, float p03,
                          float p10, float p11, float p12, float p13) {
        if (m_off > 0) __syncthreads();
        s_red[wid][g][2 * t + 0] = p00; s_red[wid][g][2 * t + 1] = p01;
        s_red[wid][g][8 + 2 * t + 0] = p10; s_red[wid][g][8 + 2 * t + 1] = p11;
        s_red[wid][g + 8][2 * t + 0] = p02; s_red[wid][g + 8][2 * t + 1] = p03;
        s_red[wid][g + 8][8 + 2 * t + 0] = p12; s_red[wid][g + 8][8 + 2 * t + 1] = p13;
        __syncthreads();
        if (m_off < M && tid < (M - m_off) * 16) {
            int m = tid >> 4, r = tid & 15;
            if (r < active_cols) {
                float acc = 0.0f;
                #pragma unroll
                for (int wk = 0; wk < WK; ++wk) acc += s_red[wk][m][r];
                y[(size_t)(m + m_off) * w.rows + base_row + r] = __float2bfloat16(acc);
            }
        }
    };
    flush_tile(0,  a00,a01,a02,a03,a10,a11,a12,a13);
    flush_tile(16, b00,b01,b02,b03,b10,b11,b12,b13);
    flush_tile(32, c00,c01,c02,c03,c10,c11,c12,c13);
    flush_tile(48, d00,d01,d02,d03,d10,d11,d12,d13);
}

void launch_batch_dense_gemm_pico12(
    const __nv_bfloat16* x,
    Pico12GpuView w,
    __nv_bfloat16* y,
    int M, cudaStream_t stream
) {
    dim3 grid((w.rows + 15) / 16);
    if (M <= 8) {
        batch_dense_gemm_pico12_splitk_kernel<false><<<grid, 256, 0, stream>>>(x, w, y, M);
    } else if (M <= 16) {
        batch_dense_gemm_pico12_splitk_kernel<true><<<grid, 256, 0, stream>>>(x, w, y, M);
    } else if (M <= 32) {
        batch_dense_gemm_pico12_splitk_m32_kernel<<<grid, 256, 0, stream>>>(x, w, y, M);
    } else if (M <= 64) {
        batch_dense_gemm_pico12_splitk_m64_kernel<<<grid, 256, 0, stream>>>(x, w, y, M);
    } else {
        for (int m0 = 0; m0 < M; m0 += 64) {
            int cm = (M - m0 < 64) ? (M - m0) : 64;
            launch_batch_dense_gemm_pico12(x + (size_t)m0 * w.cols, w, y + (size_t)m0 * w.rows, cm, stream);
        }
    }
}

// ---------------------------------------------------------------------------
// R12-B: KV12S Lossless 12-bit Global KV Writer & Shared-KV Attention (0-ULP exact!)
// ---------------------------------------------------------------------------
// Grid: (8 KV heads, M), Block: 64 threads (warp 0 packs K head, warp 1 packs V head)
__global__ void batch_write_kv12s_kernel(
    const __nv_bfloat16* __restrict__ k_cur, // [M, 8, 128]
    const __nv_bfloat16* __restrict__ v_cur, // [M, 8, 128]
    Kv12sHead* __restrict__ k_heads,
    Kv12sSpill* __restrict__ k_spill_pool,
    int32_t* __restrict__ k_spill_cnt,
    int32_t* __restrict__ k_spill_overflow,
    Kv12sHead* __restrict__ v_heads,
    Kv12sSpill* __restrict__ v_spill_pool,
    int32_t* __restrict__ v_spill_cnt,
    int32_t* __restrict__ v_spill_overflow,
    int max_spill_slots,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ d_pos_base,
    int M,
    int m_off
) {
    int kvh = blockIdx.x;
    int m = blockIdx.y + m_off;
    if (m >= M) return;
    int is_v = threadIdx.x >> 5; // 0 = K, 1 = V
    int lane = threadIdx.x & 31;
    int pos = (*d_pos_base) + m;
    size_t slot = block_table ? (((size_t)block_table[pos >> 7] << 7) | (size_t)(pos & 127)) : (size_t)pos;
    size_t head_idx = slot * B_KV_HEADS + kvh;

    const __nv_bfloat16* src = (is_v ? v_cur : k_cur) + ((size_t)m * B_KV_HEADS + kvh) * B_HEAD_DIM;
    uint2 bits = *reinterpret_cast<const uint2*>(src + lane * 4);
    if (is_v) kv12s_pack4_warp(bits, v_heads[head_idx], v_spill_pool, v_spill_cnt, v_spill_overflow, max_spill_slots);
    else kv12s_pack4_warp(bits, k_heads[head_idx], k_spill_pool, k_spill_cnt, k_spill_overflow, max_spill_slots);
}

// Single-token (M==1) zero-SMEM KV12S attention: 16 threads/KV-head (each owns 8 BF16 = 1 uint4 chunk!)
// Uses warp shuffle across 16-lane subwarp -> exact 1:1 with KV12S 8-channel chunks (zero duplicate loads!)
__device__ __forceinline__ float b_subwarp16_allreduce(float v) {
    unsigned sub_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    #pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) v += __shfl_xor_sync(sub_mask, v, mask, 16);
    return v;
}

__global__ void batch_causal_attn_kv12s_m1_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,          // [1, 24, 128]
    const float* __restrict__ rel_bias,           // [1, 24, 1025]
    const Kv12sHead* __restrict__ k_heads,
    const Kv12sSpill* __restrict__ k_spills,
    const Kv12sHead* __restrict__ v_heads,
    const Kv12sSpill* __restrict__ v_spills,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ d_pos_base,
    int num_splits,
    float* __restrict__ partial_out,              // [1, 24, num_splits, 128]
    float* __restrict__ partial_m,
    float* __restrict__ partial_l
) {
    // 1 CTA = 1 warp (32 threads) = 2 subwarps of 16 lanes; subwarp 0 does g=0,1,2 (wait: run 1 head/subwarp?
    // Even simpler: 3 subwarps of 16 lanes (48 -> 64 threads = 2 warps, 1 Q-head per subwarp, 4th idle OR load K/V once into SMEM!)
    // Use 16 lanes/chunk, 1 Q-head per subwarp via blockDim.x=64 (16 lanes x 3 active heads sharing SMEM? No:
    // keep register load super low with 1 warp doing 3 heads using 16-lane chunks!).
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    int sub = threadIdx.x >> 4; // 0, 1, 2 (g = Q-head index; 3 idle)
    int lane16 = threadIdx.x & 15; // owns chunk == lane16 (8 BF16 elements!)
    if (sub >= 3) return;
    int qh = kvh * 3 + sub;
    float inv_sqrt_d = rsqrtf((float)B_HEAD_DIM);

    int cur_pos = *d_pos_base;
    int win_len = cur_pos + 1;
    int chunk_s = (win_len + num_splits - 1) / num_splits;
    int i_start = split * chunk_s;
    int i_end = min(win_len, i_start + chunk_s);

    uint4 qp = *reinterpret_cast<const uint4*>(q + (size_t)qh * B_HEAD_DIM + lane16 * 8);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
    float2 qf[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 t = __bfloat1622float2(qb[i]);
        qf[i] = make_float2(t.x * inv_sqrt_d, t.y * inv_sqrt_d);
    }
    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_run = -INFINITY, l_run = 0.0f;
    const uint64_t l2_pol = l2_policy_evict_first();

    for (int pos = i_start; pos < i_end; ++pos) {
        size_t slot = block_table ? (((size_t)block_table[pos >> 7] << 7) | (size_t)(pos & 127)) : (size_t)pos;
        size_t head_idx = slot * B_KV_HEADS + kvh;
        uint4 kp = kv12s_load8_stream(k_heads, k_spills, head_idx, lane16, l2_pol);
        uint4 vp = kv12s_load8_stream(v_heads, v_spills, head_idx, lane16, l2_pol);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
        float dot = 0.0f;
        float2 vf[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = __bfloat1622float2(k2[i]);
            vf[i] = __bfloat1622float2(v2[i]);
            dot = fmaf(qf[i].x, kf.x, fmaf(qf[i].y, kf.y, dot));
        }
        int dist = cur_pos - pos;
        int r_idx = (dist < 1024) ? dist : 1024;
        float score = b_subwarp16_allreduce(dot) + rel_bias[(size_t)qh * 1025 + r_idx];
        float new_m = fmaxf(m_run, score);
        float exp_old = (m_run == -INFINITY) ? 0.0f : __expf(m_run - new_m);
        float exp_cur = __expf(score - new_m);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[2 * i]     = fmaf(o[2 * i],     exp_old, exp_cur * vf[i].x);
            o[2 * i + 1] = fmaf(o[2 * i + 1], exp_old, exp_cur * vf[i].y);
        }
        l_run = fmaf(l_run, exp_old, exp_cur);
        m_run = new_m;
    }

    size_t base = (size_t)qh * num_splits + split;
    float* dst = partial_out + base * B_HEAD_DIM + lane16 * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = o[i];
    if (lane16 == 0) {
        partial_m[base] = m_run;
        partial_l[base] = l_run;
    }
}

// Batched Shared-KV KV12S Paged Attention for M in {2..8}:
// Reads each 208-byte Kv12sHead ONCE (-18.75% DRAM vs 256 B BF16!) into 8 KB SMEM across all M tokens & 3 GQA heads!
template <int MR_SUB>
__global__ void batch_causal_attn_kv12s_shared_kv_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,
    const float* __restrict__ rel_bias,
    const Kv12sHead* __restrict__ k_heads,
    const Kv12sSpill* __restrict__ k_spills,
    const Kv12sHead* __restrict__ v_heads,
    const Kv12sSpill* __restrict__ v_spills,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ d_pos_base,
    int num_splits,
    int M,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l
) {
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = warp_id % 3;
    int m_base = blockIdx.z * 16 + (warp_id / 3) * MR_SUB;
    int qh = kvh * 3 + g;

    float inv_sqrt_d = rsqrtf((float)B_HEAD_DIM);
    int pos_base = *d_pos_base;
    int win_end = pos_base + M;
    int num_pages = (win_end + 127) >> 7;

    float q0[MR_SUB], q1[MR_SUB], q2[MR_SUB], q3[MR_SUB];
    float m_run[MR_SUB], l_run[MR_SUB];
    float o0[MR_SUB], o1[MR_SUB], o2[MR_SUB], o3[MR_SUB];
    int cur_pos[MR_SUB];
    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int m = m_base + t;
        cur_pos[t] = pos_base + m;
        m_run[t] = -INFINITY;
        l_run[t] = 0.0f;
        o0[t] = o1[t] = o2[t] = o3[t] = 0.0f;
        if (m < M) {
            uint2 qp = *reinterpret_cast<const uint2*>(q + ((size_t)m * B_Q_HEADS + qh) * B_HEAD_DIM + lane * 4);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
            float2 qa = __bfloat1622float2(qb[0]), qc = __bfloat1622float2(qb[1]);
            q0[t] = qa.x * inv_sqrt_d; q1[t] = qa.y * inv_sqrt_d;
            q2[t] = qc.x * inv_sqrt_d; q3[t] = qc.y * inv_sqrt_d;
        } else {
            q0[t] = q1[t] = q2[t] = q3[t] = 0.0f;
        }
    }

    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];
    const uint64_t l2_pol = l2_policy_evict_first();

    // Fixed 128-token page-strided splits: identical KV elements & order per cur_pos across ALL M!
    for (int page = split; page < num_pages; page += num_splits) {
        int p_start = page << 7;
        int p_end = min(win_end, (page + 1) << 7);
        for (int t_base = p_start; t_base < p_end; t_base += 16) {
            int tile_len = min(16, p_end - t_base);
            int subwarp_id = threadIdx.x >> 4;
            int lane16 = threadIdx.x & 15;
            int num_subwarps = blockDim.x >> 4;
            int total_heads = 2 * tile_len;
            for (int h_idx = subwarp_id; h_idx < total_heads; h_idx += num_subwarps) {
                bool is_v = h_idx >= tile_len;
                int ti = is_v ? (h_idx - tile_len) : h_idx;
                int pos = t_base + ti;
                size_t slot = block_table ? (((size_t)block_table[pos >> 7] << 7) | (size_t)(pos & 127)) : (size_t)pos;
                size_t head_idx = slot * B_KV_HEADS + kvh;
                uint4 dec = is_v
                    ? kv12s_load8_subwarp16_stream(v_heads, v_spills, head_idx, l2_pol)
                    : kv12s_load8_subwarp16_stream(k_heads, k_spills, head_idx, l2_pol);
                if (is_v) {
                    s_v[ti][lane16] = dec;
                } else {
                    s_k[ti][lane16] = dec;
                }
            }
            __syncthreads();

            for (int ti = 0; ti < tile_len; ++ti) {
                int pos = t_base + ti;
                uint2 kp = reinterpret_cast<const uint2*>(s_k[ti])[lane];
                uint2 vp = reinterpret_cast<const uint2*>(s_v[ti])[lane];
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

                #pragma unroll
                for (int t = 0; t < MR_SUB; ++t) {
                    int m = m_base + t;
                    if (m < M && pos <= cur_pos[t]) {
                        int dist = cur_pos[t] - pos;
                        int r_idx = (dist < 1024) ? dist : 1024;
                        float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                        float score = b_warp_allreduce(dot) + rel_bias[((size_t)m * B_Q_HEADS + qh) * 1025 + r_idx];

                        float new_m = fmaxf(m_run[t], score);
                        float exp_old = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - new_m);
                        float exp_cur = __expf(score - new_m);
                        o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                        o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                        o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                        o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                        l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                        m_run[t] = new_m;
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int m = m_base + t;
        if (m < M) {
            size_t base = ((size_t)m * B_Q_HEADS + qh) * num_splits + split;
            float* dst = partial_out + base * B_HEAD_DIM + lane * 4;
            dst[0] = o0[t]; dst[1] = o1[t]; dst[2] = o2[t]; dst[3] = o3[t];
            if (lane == 0) {
                partial_m[base] = m_run[t];
                partial_l[base] = l_run[t];
            }
        }
    }
}

void launch_batch_causal_attn_kv12s_stage1(
    const __nv_bfloat16* q,
    const float* rel_bias,
    const Kv12sHead* k_heads,
    const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads,
    const Kv12sSpill* v_spills,
    const int32_t* block_table,
    const int32_t* d_pos_base,
    int num_splits,
    int M,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    cudaStream_t stream
) {
    if (M <= 1) {
        // Unified 32-lane (4 elems/lane, b_warp_allreduce) reduction tree -> 100% bitwise parity with M=2..16!
        batch_causal_attn_kv12s_shared_kv_stage1_kernel<1><<<dim3(8, num_splits), 96, 0, stream>>>(
            q, rel_bias, k_heads, k_spills, v_heads, v_spills, block_table, d_pos_base,
            num_splits, M, partial_out, partial_m, partial_l);
    } else if (M <= 4) {
        batch_causal_attn_kv12s_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 96, 0, stream>>>(
            q, rel_bias, k_heads, k_spills, v_heads, v_spills, block_table, d_pos_base,
            num_splits, M, partial_out, partial_m, partial_l);
    } else if (M <= 8) {
        batch_causal_attn_kv12s_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 192, 0, stream>>>(
            q, rel_bias, k_heads, k_spills, v_heads, v_spills, block_table, d_pos_base,
            num_splits, M, partial_out, partial_m, partial_l);
    } else if (M <= 12) {
        batch_causal_attn_kv12s_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 288, 0, stream>>>(
            q, rel_bias, k_heads, k_spills, v_heads, v_spills, block_table, d_pos_base,
            num_splits, M, partial_out, partial_m, partial_l);
    } else if (M <= 16) {
        batch_causal_attn_kv12s_shared_kv_stage1_kernel<4><<<dim3(8, num_splits, 1), 384, 0, stream>>>(
            q, rel_bias, k_heads, k_spills, v_heads, v_spills, block_table, d_pos_base,
            num_splits, M, partial_out, partial_m, partial_l);
    } else {
        // Tile M > 16 across blockIdx.z with 384 thr (12 warps <= 65,536 regs/CTA on sm_121a; L2-shared KV)!
        int z_tiles = (M + 15) / 16;
        batch_causal_attn_kv12s_shared_kv_stage1_kernel<4><<<dim3(8, num_splits, z_tiles), 384, 0, stream>>>(
            q, rel_bias, k_heads, k_spills, v_heads, v_spills, block_table, d_pos_base,
            num_splits, M, partial_out, partial_m, partial_l);
    }
}

__global__ void batch_causal_attn_split_stage2(
    const float* __restrict__ partial_out, // [M, 24, num_splits, 128]
    const float* __restrict__ partial_m,   // [M, 24, num_splits]
    const float* __restrict__ partial_l,   // [M, 24, num_splits]
    int num_splits,
    __nv_bfloat16* __restrict__ out,       // [M, 24, 128]
    const __nv_bfloat16* __restrict__ gate // [M, 24, 128] or nullptr (R20.9a fused sigmoid gate!)
) {
    int qh = blockIdx.x;
    int m = blockIdx.y;
    int d = threadIdx.x;

    size_t row = ((size_t)m * B_Q_HEADS + qh) * num_splits;
    float m_max = 0.0f; // zero-sink
    for (int s = 0; s < num_splits; ++s) m_max = fmaxf(m_max, partial_m[row + s]);
    float l_sum = expf(0.0f - m_max);
    float o_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = partial_m[row + s];
        if (ms > -INFINITY) {
            float w = expf(ms - m_max);
            l_sum += partial_l[row + s] * w;
            o_sum += partial_out[(row + s) * B_HEAD_DIM + d] * w;
        }
    }
    __nv_bfloat16 v = __float2bfloat16(o_sum / l_sum);
    size_t idx = ((size_t)m * B_Q_HEADS + qh) * B_HEAD_DIM + d;
    if (gate != nullptr) {
        float g = __bfloat162float(gate[idx]);
        float sig = 1.0f / (1.0f + expf(-g));
        v = __float2bfloat16(__bfloat162float(v) * sig);
    }
    out[idx] = v;
}

// ---------------------------------------------------------------------------
// 8. Batched Loop Control Concat + Apply + Batched Multi-SM Router + Batched lm_head + Argmax
// ---------------------------------------------------------------------------
__global__ void batch_concat_two_rmsnorm_bf16_kernel(
    const float* __restrict__ a, // [M, 2304]
    const float* __restrict__ b, // [M, 2304]
    __nv_bfloat16* __restrict__ out4608, // [M, 4608]
    int M
) {
    int which = blockIdx.x; // 0 or 1
    int m = blockIdx.y;
    if (m >= M) return;
    const float* src = ((which == 0) ? a : b) + (size_t)m * B_HIDDEN;
    __nv_bfloat16* dst = out4608 + (size_t)m * (2 * B_HIDDEN) + which * B_HIDDEN;

    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < B_HIDDEN; i += blockDim.x) {
        float v = src[i];
        sq = fmaf(v, v, sq);
    }
    sq = b_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)B_HIDDEN + B_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < B_HIDDEN; i += blockDim.x) dst[i] = __float2bfloat16(src[i] * inv);
}

// R20.9e: 3-way batched loop-control concat+RMSNorm (grid=(2, M, 3), block=256; bit-exact!)
__global__ void batch_concat_two_rmsnorm_bf16_3way_kernel(
    const float* __restrict__ a0, const float* __restrict__ a1, const float* __restrict__ a2,
    const float* __restrict__ b0, const float* __restrict__ b1, const float* __restrict__ b2,
    __nv_bfloat16* __restrict__ out3, // [3, M, 4608]
    int M
) {
    int which = blockIdx.x; // 0 or 1
    int m = blockIdx.y;
    int way = blockIdx.z;   // 0, 1, or 2
    if (m >= M || way >= 3) return;
    const float* a = (way == 0) ? a0 : ((way == 1) ? a1 : a2);
    const float* b = (way == 0) ? b0 : ((way == 1) ? b1 : b2);
    const float* src = ((which == 0) ? a : b) + (size_t)m * B_HIDDEN;
    __nv_bfloat16* dst = out3 + ((size_t)way * M + m) * (2 * B_HIDDEN) + which * B_HIDDEN;

    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < B_HIDDEN; i += blockDim.x) {
        float v = src[i];
        sq = fmaf(v, v, sq);
    }
    sq = b_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)B_HIDDEN + B_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < B_HIDDEN; i += blockDim.x) dst[i] = __float2bfloat16(src[i] * inv);
}

__global__ __launch_bounds__(32, 8) void batch_loop_ctrl_down_1warp_m1_3way_kernel(
    const __nv_bfloat16* __restrict__ x3, // [3, 1, 4608]
    const __nv_bfloat16* __restrict__ w0, const __nv_bfloat16* __restrict__ w1, const __nv_bfloat16* __restrict__ w2,
    __nv_bfloat16* __restrict__ y3        // [3, 1, 64]
) {
    constexpr int K = 2 * B_HIDDEN;
    constexpr int K_VECS = K / 8;
    int n = blockIdx.x;
    int way = blockIdx.y;
    if (way >= 3) return;
    int lane = threadIdx.x & 31;
    const __nv_bfloat16* w = (way == 0) ? w0 : ((way == 1) ? w1 : w2);
    const uint4* w_vec = reinterpret_cast<const uint4*>(w + (size_t)n * K);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x3 + (size_t)way * K);
    float acc = 0.0f;
    #pragma unroll 4
    for (int kv = lane; kv < K_VECS; kv += 32) {
        uint4 wpack = __ldg(w_vec + kv);
        uint4 xpack = __ldg(x_vec + kv);
        const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&wpack);
        const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(&xpack);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(w2p[i]);
            float2 xf = __bfloat1622float2(x2p[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    float tot = b_warp_sum(acc);
    if (lane == 0) y3[way * 64 + n] = __float2bfloat16(tot);
}

__global__ __launch_bounds__(128, 4) void batch_loop_ctrl_down_mpar_3way_kernel(
    const __nv_bfloat16* __restrict__ x3, // [3, M, 4608]
    const __nv_bfloat16* __restrict__ w0, const __nv_bfloat16* __restrict__ w1, const __nv_bfloat16* __restrict__ w2,
    __nv_bfloat16* __restrict__ y3,       // [3, M, 64]
    int M
) {
    constexpr int K = 2 * B_HIDDEN;
    constexpr int K_VECS = K / 8;
    int n = blockIdx.x;
    int way = blockIdx.y;
    if (way >= 3) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const __nv_bfloat16* w = (way == 0) ? w0 : ((way == 1) ? w1 : w2);
    const uint4* w_vec = reinterpret_cast<const uint4*>(w + (size_t)n * K);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x3 + (size_t)way * M * K);
    for (int m = warp_id; m < M; m += 4) {
        const uint4* xm_vec = x_vec + (size_t)m * K_VECS;
        float acc = 0.0f;
        #pragma unroll 4
        for (int kv = lane; kv < K_VECS; kv += 32) {
            uint4 wpack = __ldg(w_vec + kv);
            uint4 xpack = __ldg(xm_vec + kv);
            const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&wpack);
            const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(&xpack);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wf = __bfloat1622float2(w2p[i]);
                float2 xf = __bfloat1622float2(x2p[i]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
        float tot = b_warp_sum(acc);
        if (lane == 0) y3[((size_t)way * M + m) * 64 + n] = __float2bfloat16(tot);
    }
}

template <int MAX_M>
__global__ __launch_bounds__(128, 4) void batch_fused_loop_ctrl_fg_apply_3way_kernel(
    const __nv_bfloat16* __restrict__ mid3, // [3, M_stride, 64]
    const __nv_bfloat16* __restrict__ wf0, const __nv_bfloat16* __restrict__ wf1, const __nv_bfloat16* __restrict__ wf2,
    const __nv_bfloat16* __restrict__ wg0, const __nv_bfloat16* __restrict__ wg1, const __nv_bfloat16* __restrict__ wg2,
    const float* __restrict__ cur0, const float* __restrict__ cur1, const float* __restrict__ cur2,
    const float* __restrict__ msg0, const float* __restrict__ msg1, const float* __restrict__ msg2,
    float* __restrict__ out3,               // [3, M_stride, 2304]
    int m_stride, int m0, int cur_m
) {
    int way = blockIdx.y;
    if (way >= 3) return;
    const __nv_bfloat16* mid = mid3 + ((size_t)way * m_stride + m0) * 64;
    const __nv_bfloat16* w_forget = (way == 0) ? wf0 : ((way == 1) ? wf1 : wf2);
    const __nv_bfloat16* w_gain = (way == 0) ? wg0 : ((way == 1) ? wg1 : wg2);
    const float* cur = ((way == 0) ? cur0 : ((way == 1) ? cur1 : cur2)) + (size_t)m0 * B_HIDDEN;
    const float* msg = ((way == 0) ? msg0 : ((way == 1) ? msg1 : msg2)) + (size_t)m0 * B_HIDDEN;
    float* out = out3 + ((size_t)way * m_stride + m0) * B_HIDDEN;

    __shared__ float s_mid[MAX_M][64];
    int tid = threadIdx.x;
    for (int i = tid; i < cur_m * 64; i += 128) {
        s_mid[i >> 6][i & 63] = __bfloat162float(mid[i]);
    }
    __syncthreads();

    int sub_id = tid >> 3;
    int lane = tid & 7;
    int col = blockIdx.x * 16 + sub_id;
    if (col >= B_HIDDEN) return;

    uint4 wf_p = __ldg(reinterpret_cast<const uint4*>(w_forget + (size_t)col * 64) + lane);
    uint4 wg_p = __ldg(reinterpret_cast<const uint4*>(w_gain + (size_t)col * 64) + lane);
    const __nv_bfloat162* wf2p = reinterpret_cast<const __nv_bfloat162*>(&wf_p);
    const __nv_bfloat162* wg2p = reinterpret_cast<const __nv_bfloat162*>(&wg_p);
    float2 ff[4], fg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ff[i] = __bfloat1622float2(wf2p[i]);
        fg[i] = __bfloat1622float2(wg2p[i]);
    }

    int k0 = lane << 3;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < cur_m) {
            float af = 0.0f, ag = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float x0 = s_mid[m][k0 + 2 * i];
                float x1 = s_mid[m][k0 + 2 * i + 1];
                af = fmaf(ff[i].x, x0, fmaf(ff[i].y, x1, af));
                ag = fmaf(fg[i].x, x0, fmaf(fg[i].y, x1, ag));
            }
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                af += __shfl_down_sync(0xFFFFFFFFu, af, off, 8);
                ag += __shfl_down_sync(0xFFFFFFFFu, ag, off, 8);
            }
            if (lane == 0) {
                float f = tanhf(__bfloat162float(__float2bfloat16(af)));
                float g = tanhf(__bfloat162float(__float2bfloat16(ag)));
                size_t idx = (size_t)m * B_HIDDEN + col;
                float c = cur[idx];
                out[idx] = (c - f * c) + g * msg[idx];
            }
        }
    }
}

void launch_batch_loop_ctrl_down_1warp_3way(
    const __nv_bfloat16* x3,
    const __nv_bfloat16* w0, const __nv_bfloat16* w1, const __nv_bfloat16* w2,
    __nv_bfloat16* y3, int M, cudaStream_t stream
) {
    dim3 grid(64, 3);
    if (M <= 1) {
        batch_loop_ctrl_down_1warp_m1_3way_kernel<<<grid, 32, 0, stream>>>(x3, w0, w1, w2, y3);
    } else {
        batch_loop_ctrl_down_mpar_3way_kernel<<<grid, 128, 0, stream>>>(x3, w0, w1, w2, y3, M);
    }
}

void launch_batch_fused_loop_ctrl_fg_apply_3way(
    const __nv_bfloat16* mid3,
    const __nv_bfloat16* wf0, const __nv_bfloat16* wf1, const __nv_bfloat16* wf2,
    const __nv_bfloat16* wg0, const __nv_bfloat16* wg1, const __nv_bfloat16* wg2,
    const float* cur0, const float* cur1, const float* cur2,
    const float* msg0, const float* msg1, const float* msg2,
    float* out3, int M, cudaStream_t stream
) {
    dim3 grid((B_HIDDEN + 15) / 16, 3);
    if (M <= 1) {
        batch_fused_loop_ctrl_fg_apply_3way_kernel<1><<<grid, 128, 0, stream>>>(mid3, wf0, wf1, wf2, wg0, wg1, wg2, cur0, cur1, cur2, msg0, msg1, msg2, out3, M, 0, M);
    } else if (M <= 4) {
        batch_fused_loop_ctrl_fg_apply_3way_kernel<4><<<grid, 128, 0, stream>>>(mid3, wf0, wf1, wf2, wg0, wg1, wg2, cur0, cur1, cur2, msg0, msg1, msg2, out3, M, 0, M);
    } else if (M <= 8) {
        batch_fused_loop_ctrl_fg_apply_3way_kernel<8><<<grid, 128, 0, stream>>>(mid3, wf0, wf1, wf2, wg0, wg1, wg2, cur0, cur1, cur2, msg0, msg1, msg2, out3, M, 0, M);
    } else if (M <= 12) {
        batch_fused_loop_ctrl_fg_apply_3way_kernel<12><<<grid, 128, 0, stream>>>(mid3, wf0, wf1, wf2, wg0, wg1, wg2, cur0, cur1, cur2, msg0, msg1, msg2, out3, M, 0, M);
    } else if (M <= 16) {
        batch_fused_loop_ctrl_fg_apply_3way_kernel<16><<<grid, 128, 0, stream>>>(mid3, wf0, wf1, wf2, wg0, wg1, wg2, cur0, cur1, cur2, msg0, msg1, msg2, out3, M, 0, M);
    } else {
        for (int m0 = 0; m0 < M; m0 += 16) {
            int cm = (M - m0 < 16) ? (M - m0) : 16;
            batch_fused_loop_ctrl_fg_apply_3way_kernel<16><<<grid, 128, 0, stream>>>(mid3, wf0, wf1, wf2, wg0, wg1, wg2, cur0, cur1, cur2, msg0, msg1, msg2, out3, M, m0, cm);
        }
    }
}

// R20.5: Exact 1-warp-per-row loop-controller down projection [64, 4608] for M==1.
// Launches 64 CTAs x 32 threads with `#pragma unroll 4` for 4x MLP while preserving 100%
// bitwise-identical FP32 K-reduction order to `dense_gemm_bf16_vec128_opt`.
__global__ __launch_bounds__(32, 8) void batch_loop_ctrl_down_1warp_m1_kernel(
    const __nv_bfloat16* __restrict__ x, // [1, 4608]
    const __nv_bfloat16* __restrict__ w, // [64, 4608]
    __nv_bfloat16* __restrict__ y        // [1, 64]
) {
    constexpr int K = 2 * B_HIDDEN; // 4608
    constexpr int K_VECS = K / 8;   // 576 uint4s
    int n = blockIdx.x;             // 0..63
    int lane = threadIdx.x & 31;    // 0..31

    const uint4* w_vec = reinterpret_cast<const uint4*>(w + (size_t)n * K);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    #pragma unroll 4
    for (int kv = lane; kv < K_VECS; kv += 32) {
        uint4 wpack = __ldg(w_vec + kv);
        uint4 xpack = __ldg(x_vec + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wpack);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xpack);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(w2[i]);
            float2 xf = __bfloat1622float2(x2[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    float tot = b_warp_sum(acc);
    if (lane == 0) y[n] = __float2bfloat16(tot);
}

// R20.5: 4-warp M-parallel loop-controller down projection [64, 4608] for M >= 2.
// Launches 64 CTAs x 128 threads partitioning `m` across warps (`m = warp_id; m < M; m += 4`).
// Every `(m, n)` executes the EXACT same 1-warp K-reduction order & shuffle sequence as
// `dense_gemm_bf16_vec128_opt` while sharing `w` in L1 across all 4 warps/CTA!
__global__ __launch_bounds__(128, 4) void batch_loop_ctrl_down_mpar_kernel(
    const __nv_bfloat16* __restrict__ x, // [M, 4608]
    const __nv_bfloat16* __restrict__ w, // [64, 4608]
    __nv_bfloat16* __restrict__ y,       // [M, 64]
    int M
) {
    constexpr int K = 2 * B_HIDDEN; // 4608
    constexpr int K_VECS = K / 8;   // 576 uint4s
    int n = blockIdx.x;             // 0..63
    int warp_id = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31;    // 0..31

    const uint4* w_vec = reinterpret_cast<const uint4*>(w + (size_t)n * K);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);

    for (int m = warp_id; m < M; m += 4) {
        const uint4* xm_vec = x_vec + (size_t)m * K_VECS;
        float acc = 0.0f;
        #pragma unroll 4
        for (int kv = lane; kv < K_VECS; kv += 32) {
            uint4 wpack = __ldg(w_vec + kv);
            uint4 xpack = __ldg(xm_vec + kv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wpack);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xpack);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wf = __bfloat1622float2(w2[i]);
                float2 xf = __bfloat1622float2(x2[i]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
        float tot = b_warp_sum(acc);
        if (lane == 0) y[(size_t)m * 64 + n] = __float2bfloat16(tot);
    }
}

// R20.4/20.5: Fused loop-controller forget[2304,64] + gain[2304,64] + apply_loop_control_f32!
// Eliminates 192 kernel launches & d_b_ctrl_f/d_b_ctrl_g DRAM traffic per verify step.
// Note: `cur` and `out` may alias (e.g. c_q/inp_q in-place), so neither carries __restrict__.
template <int MAX_M>
__global__ __launch_bounds__(128, 4) void batch_fused_loop_ctrl_fg_apply_kernel(
    const __nv_bfloat16* __restrict__ mid,       // [M, 64]
    const __nv_bfloat16* __restrict__ w_forget,  // [2304, 64]
    const __nv_bfloat16* __restrict__ w_gain,    // [2304, 64]
    const float* cur,                            // [M, 2304] (may alias out)
    const float* __restrict__ msg,               // [M, 2304]
    float* out,                                  // [M, 2304] (may alias cur)
    int M
) {
    __shared__ float s_mid[MAX_M][64];
    int tid = threadIdx.x;
    for (int i = tid; i < M * 64; i += 128) {
        s_mid[i >> 6][i & 63] = __bfloat162float(mid[i]);
    }
    __syncthreads();

    int sub_id = tid >> 3;          // 0..15
    int lane = tid & 7;             // 0..7 (each owns 8 contiguous BF16 = 1 uint4)
    int col = blockIdx.x * 16 + sub_id;
    if (col >= B_HIDDEN) return;

    uint4 wf_p = __ldg(reinterpret_cast<const uint4*>(w_forget + (size_t)col * 64) + lane);
    uint4 wg_p = __ldg(reinterpret_cast<const uint4*>(w_gain + (size_t)col * 64) + lane);
    const __nv_bfloat162* wf2 = reinterpret_cast<const __nv_bfloat162*>(&wf_p);
    const __nv_bfloat162* wg2 = reinterpret_cast<const __nv_bfloat162*>(&wg_p);
    float2 ff[4], fg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ff[i] = __bfloat1622float2(wf2[i]);
        fg[i] = __bfloat1622float2(wg2[i]);
    }

    int k0 = lane << 3;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float af = 0.0f, ag = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float x0 = s_mid[m][k0 + 2 * i];
                float x1 = s_mid[m][k0 + 2 * i + 1];
                af = fmaf(ff[i].x, x0, fmaf(ff[i].y, x1, af));
                ag = fmaf(fg[i].x, x0, fmaf(fg[i].y, x1, ag));
            }
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                af += __shfl_down_sync(0xFFFFFFFFu, af, off, 8);
                ag += __shfl_down_sync(0xFFFFFFFFu, ag, off, 8);
            }
            if (lane == 0) {
                float f = tanhf(__bfloat162float(__float2bfloat16(af)));
                float g = tanhf(__bfloat162float(__float2bfloat16(ag)));
                size_t idx = (size_t)m * B_HIDDEN + col;
                float c = cur[idx];
                out[idx] = (c - f * c) + g * msg[idx];
            }
        }
    }
}

void launch_batch_loop_ctrl_down_1warp(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M,
    cudaStream_t stream
) {
    if (M <= 1) {
        batch_loop_ctrl_down_1warp_m1_kernel<<<64, 32, 0, stream>>>(x, w, y);
    } else {
        batch_loop_ctrl_down_mpar_kernel<<<64, 128, 0, stream>>>(x, w, y, M);
    }
}

void launch_batch_fused_loop_ctrl_fg_apply(
    const __nv_bfloat16* mid,
    const __nv_bfloat16* w_forget,
    const __nv_bfloat16* w_gain,
    const float* cur,
    const float* msg,
    float* out,
    int M,
    cudaStream_t stream
) {
    constexpr int GRID = (B_HIDDEN + 15) / 16; // 144 CTAs
    if (M <= 1) {
        batch_fused_loop_ctrl_fg_apply_kernel<1><<<GRID, 128, 0, stream>>>(mid, w_forget, w_gain, cur, msg, out, M);
    } else if (M <= 4) {
        batch_fused_loop_ctrl_fg_apply_kernel<4><<<GRID, 128, 0, stream>>>(mid, w_forget, w_gain, cur, msg, out, M);
    } else if (M <= 8) {
        batch_fused_loop_ctrl_fg_apply_kernel<8><<<GRID, 128, 0, stream>>>(mid, w_forget, w_gain, cur, msg, out, M);
    } else if (M <= 12) {
        batch_fused_loop_ctrl_fg_apply_kernel<12><<<GRID, 128, 0, stream>>>(mid, w_forget, w_gain, cur, msg, out, M);
    } else if (M <= 16) {
        batch_fused_loop_ctrl_fg_apply_kernel<16><<<GRID, 128, 0, stream>>>(mid, w_forget, w_gain, cur, msg, out, M);
    } else {
        for (int m0 = 0; m0 < M; m0 += 16) {
            int cur_m = (M - m0 < 16) ? (M - m0) : 16;
            batch_fused_loop_ctrl_fg_apply_kernel<16><<<GRID, 128, 0, stream>>>(
                mid + (size_t)m0 * 64, w_forget, w_gain,
                cur + (size_t)m0 * B_HIDDEN, msg + (size_t)m0 * B_HIDDEN,
                out + (size_t)m0 * B_HIDDEN, cur_m);
        }
    }
}

__global__ void batch_moe_router_logits_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, 2304]
    const __nv_bfloat16* __restrict__ gate_w, // [128, 2304]
    const float* __restrict__ gate_bias,      // [128]
    float* __restrict__ out_sig,              // [M, 128]
    float* __restrict__ out_sel,              // [M, 128]
    int M
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 4 + warp_id;
    int m = blockIdx.y;
    if (e >= B_NUM_EXPERTS || m >= M) return;

    const uint4* wv = reinterpret_cast<const uint4*>(gate_w + (size_t)e * B_HIDDEN);
    const uint4* xv = reinterpret_cast<const uint4*>(x_bf16 + (size_t)m * B_HIDDEN);
    float acc = 0.0f;
    for (int kv = lane; kv < B_HIDDEN / 8; kv += 32) {
        uint4 wp = __ldg(wv + kv);
        uint4 xp = __ldg(xv + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(w2[i]);
            float2 xf = __bfloat1622float2(x2[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = b_warp_sum(acc);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc));
        out_sig[m * B_NUM_EXPERTS + e] = sig;
        out_sel[m * B_NUM_EXPERTS + e] = sig + gate_bias[e];
    }
}

// Hill-Climb R14: 1-warp-per-token register-resident Top-8 selector (<<<M, 32>>>)!
// Zero global rescans, zero local arrays, exact smallest-index tie-break (28.7 us -> < 2 us/layer!).
__global__ void batch_moe_router_select_top8_kernel(
    const float* __restrict__ sig, // [M, 128]
    const float* __restrict__ sel, // [M, 128]
    int32_t* __restrict__ out_ids, // [M, 8]
    float* __restrict__ out_w,     // [M, 8]
    int M
) {
    int m = blockIdx.x;
    int lane = threadIdx.x;
    if (m >= M || lane >= 32) return;

    const float* sg = sig + (size_t)m * B_NUM_EXPERTS;
    const float* sl = sel + (size_t)m * B_NUM_EXPERTS;

    float v_sel[4];
    float v_sig[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int id = lane + j * 32;
        v_sel[j] = __ldg(sl + id);
        v_sig[j] = __ldg(sg + id);
    }

    int32_t top_id[B_TOP_K];
    float top_w[B_TOP_K];
    float wsum = 0.0f;

    #pragma unroll
    for (int k = 0; k < B_TOP_K; ++k) {
        float my_v = -INFINITY;
        float my_s = 0.0f;
        int my_id = 128;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int id = lane + j * 32;
            if (v_sel[j] > my_v || (v_sel[j] == my_v && id < my_id)) {
                my_v = v_sel[j];
                my_s = v_sig[j];
                my_id = id;
            }
        }
        float bv = my_v;
        float bs = my_s;
        int bi = my_id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bs = os;
                bi = oi;
            }
        }
        // Mark winning slot -INFINITY in the winning lane
        if ((bi & 31) == lane) {
            int wj = bi >> 5;
            if (wj == 0) v_sel[0] = -INFINITY;
            else if (wj == 1) v_sel[1] = -INFINITY;
            else if (wj == 2) v_sel[2] = -INFINITY;
            else v_sel[3] = -INFINITY;
        }
        if (lane == 0) {
            top_id[k] = bi;
            top_w[k] = bs;
            wsum += bs;
        }
    }

    if (lane == 0) {
        float inv = B_ROUTE_SCALE / (wsum + 1e-20f);
        #pragma unroll
        for (int k = 0; k < B_TOP_K; ++k) {
            out_ids[m * B_TOP_K + k] = top_id[k];
            out_w[m * B_TOP_K + k] = top_w[k] * inv;
        }
    }
}

// R20.9a: Fused 1-CTA/token Router Logits + Top-8 Selection (grid=M, block=128).
// Eliminates 48 kernel launches and d_b_router_sig/sel DRAM round-trips; exact 0-ULP tie-break!
__global__ __launch_bounds__(128, 4) void batch_moe_router_fused_top8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, 2304]
    const __nv_bfloat16* __restrict__ gate_w, // [128, 2304]
    const float* __restrict__ gate_bias,      // [128]
    int32_t* __restrict__ out_ids,            // [M, 8]
    float* __restrict__ out_w,                // [M, 8]
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ __nv_bfloat16 s_x[B_HIDDEN]; // 4,608 B
    __shared__ float s_sig[B_NUM_EXPERTS];
    __shared__ float s_sel[B_NUM_EXPERTS];

    const uint4* gx = reinterpret_cast<const uint4*>(x_bf16 + (size_t)m * B_HIDDEN);
    uint4* sx = reinterpret_cast<uint4*>(s_x);
    for (int i = tid; i < B_HIDDEN / 8; i += 128) sx[i] = gx[i];
    __syncthreads();

    for (int e = wid; e < B_NUM_EXPERTS; e += 4) {
        const uint4* wv = reinterpret_cast<const uint4*>(gate_w + (size_t)e * B_HIDDEN);
        float acc = 0.0f;
        for (int kv = lane; kv < B_HIDDEN / 8; kv += 32) {
            uint4 wp = __ldg(wv + kv);
            uint4 xp = sx[kv];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wf = __bfloat1622float2(w2[i]);
                float2 xf = __bfloat1622float2(x2[i]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
        acc = b_warp_sum(acc);
        if (lane == 0) {
            float sig = 1.0f / (1.0f + expf(-acc));
            s_sig[e] = sig;
            s_sel[e] = sig + __ldg(gate_bias + e);
        }
    }
    __syncthreads();

    if (wid == 0) {
        float v_sel[4];
        float v_sig[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int id = lane + j * 32;
            v_sel[j] = s_sel[id];
            v_sig[j] = s_sig[id];
        }
        int32_t top_id[B_TOP_K];
        float top_w[B_TOP_K];
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < B_TOP_K; ++k) {
            float my_v = -INFINITY;
            float my_s = 0.0f;
            int my_id = 128;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int id = lane + j * 32;
                if (v_sel[j] > my_v || (v_sel[j] == my_v && id < my_id)) {
                    my_v = v_sel[j];
                    my_s = v_sig[j];
                    my_id = id;
                }
            }
            float bv = my_v, bs = my_s;
            int bi = my_id;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov; bs = os; bi = oi;
                }
            }
            if ((bi & 31) == lane) {
                int wj = bi >> 5;
                if (wj == 0) v_sel[0] = -INFINITY;
                else if (wj == 1) v_sel[1] = -INFINITY;
                else if (wj == 2) v_sel[2] = -INFINITY;
                else v_sel[3] = -INFINITY;
            }
            if (lane == 0) {
                top_id[k] = bi;
                top_w[k] = bs;
                wsum += bs;
            }
        }
        if (lane == 0) {
            float inv = B_ROUTE_SCALE / (wsum + 1e-20f);
            #pragma unroll
            for (int k = 0; k < B_TOP_K; ++k) {
                out_ids[m * B_TOP_K + k] = top_id[k];
                out_w[m * B_TOP_K + k] = top_w[k] * inv;
            }
        }
    }
}

// Batched lm_head (M <= 8): reads unembed [200058, 2304] ONCE for ALL M tokens (8x BW reuse!)
template <int MAX_M>
__global__ void batch_lm_head_softcap_f32_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,     // [M, 2304]
    const __nv_bfloat16* __restrict__ unembed_w,  // [201024, 2304]
    float* __restrict__ logits_f32,               // [M, 200058]
    int M
) {
    extern __shared__ __nv_bfloat16 s_x[];
    const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
    uint4* sv = reinterpret_cast<uint4*>(s_x);
    int total_v = (M * B_HIDDEN) / 8;
    for (int i = threadIdx.x; i < total_v; i += blockDim.x) sv[i] = xv[i];
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tok = blockIdx.x * 4 + warp_id;
    if (tok >= B_VOCAB) return;

    const uint4* wv = reinterpret_cast<const uint4*>(unembed_w + (size_t)tok * B_HIDDEN);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int k_vecs = B_HIDDEN / 8;
    for (int kv = lane; kv < k_vecs; kv += 32) {
        uint4 wp = __ldg(wv + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        float2 wf[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(w2[i]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xp = sv[m * k_vecs + kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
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
            float sum = b_warp_sum(acc[m]);
            if (lane == 0) {
                logits_f32[(size_t)m * B_VOCAB + tok] = head_score_f32(sum);
            }
        }
    }
}

// Batched 2-stage GPU argmax: grid(128, M) -> out_argmax[M]
__global__ void batch_argmax_stage1_kernel(
    const float* __restrict__ logits, // [M, 200058]
    int n,
    float* __restrict__ block_vals,   // [M, 128]
    int32_t* __restrict__ block_ids   // [M, 128]
) {
    int m = blockIdx.y;
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    const float* row = logits + (size_t)m * n;

    float best_v = -INFINITY;
    int32_t best_i = INT32_MAX;
    for (int i = gid; i < n; i += stride) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[tid] = best_v; s_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float cv = s_v[tid + s];
            int32_t ci = s_i[tid + s];
            if (cv > s_v[tid] || (cv == s_v[tid] && ci < s_i[tid])) {
                s_v[tid] = cv; s_i[tid] = ci;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_vals[m * 128 + blockIdx.x] = s_v[0];
        block_ids[m * 128 + blockIdx.x] = s_i[0];
    }
}

__global__ void batch_argmax_stage2_kernel(
    const float* __restrict__ block_vals, // [M, 128]
    const int32_t* __restrict__ block_ids,
    int32_t* __restrict__ out_argmax,     // [M]
    int M
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float best_v = -INFINITY;
    int32_t best_i = INT32_MAX;
    for (int i = 0; i < 128; ++i) {
        float v = block_vals[m * 128 + i];
        int32_t id = block_ids[m * 128 + i];
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    out_argmax[m] = (best_i == INT32_MAX) ? 0 : best_i;
}

// Hill-Climb R10-D: Single-Read Multi-LoRA SGMV (streams A and B ONCE across ALL M tokens in registers!)
template <int MAX_M>
__global__ void batch_lora_direct_shrink_single_read_kernel(
    const __nv_bfloat16* __restrict__ x, // [M, K]
    const __nv_bfloat16* __restrict__ a, // [R, K]
    float* __restrict__ mid,             // [M, R]
    int M, int K, int R
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= R) return;

    const uint4* a4 = reinterpret_cast<const uint4*>(a + (size_t)r * K);
    int k_vecs = K / 8;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kv = lane; kv < k_vecs; kv += 32) {
        uint4 ap = __ldg(a4 + kv);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ap);
        float2 af[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) af[i] = __bfloat1622float2(a2[i]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xp = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + kv);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 xf = __bfloat1622float2(x2[i]);
                    acc[m] = fmaf(af[i].x, xf.x, fmaf(af[i].y, xf.y, acc[m]));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = b_warp_sum(acc[m]);
            if (lane == 0) mid[(size_t)m * R + r] = sum;
        }
    }
}

template <int MAX_M>
__global__ void batch_lora_direct_expand_single_read_kernel(
    const float* __restrict__ mid,       // [M, R]
    const __nv_bfloat16* __restrict__ b, // [N, R]
    float scale,
    __nv_bfloat16* __restrict__ y,       // [M, N]
    int M, int N, int R
) {
    __shared__ float s_mid[MAX_M][64];
    int total_mid = M * R;
    for (int idx = threadIdx.x; idx < total_mid; idx += blockDim.x) {
        int m = idx / R;
        int r = idx % R;
        s_mid[m][r] = mid[idx];
    }
    __syncthreads();

    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const uint4* b4 = reinterpret_cast<const uint4*>(b + (size_t)n * R);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int r_vecs = R / 8;
    for (int rv = 0; rv < r_vecs; ++rv) {
        uint4 bp = __ldg(b4 + rv);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bp);
        float2 bf[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) bf[i] = __bfloat1622float2(b2[i]);
        int base = rv * 8;

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[m] = fmaf(bf[i].x, s_mid[m][base + 2 * i],
                                  fmaf(bf[i].y, s_mid[m][base + 2 * i + 1], acc[m]));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            size_t idx = (size_t)m * N + n;
            y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + acc[m] * scale);
        }
    }
}

void launch_batch_lora_direct_sgmv(
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    float* mid,
    float scale,
    int M, int K, int N, int R,
    cudaStream_t stream
) {
    dim3 g1((R + 3) / 4);
    dim3 g2((N + 127) / 128);
    for (int m0 = 0; m0 < M; m0 += 8) {
        int cm = (M - m0 < 8) ? (M - m0) : 8;
        const __nv_bfloat16* xm = x + (size_t)m0 * K;
        __nv_bfloat16* ym = y + (size_t)m0 * N;
        float* mm = mid + (size_t)m0 * R;
        if (cm <= 1) {
            batch_lora_direct_shrink_single_read_kernel<1><<<g1, 128, 0, stream>>>(xm, a, mm, cm, K, R);
            batch_lora_direct_expand_single_read_kernel<1><<<g2, 128, 0, stream>>>(mm, b, scale, ym, cm, N, R);
        } else if (cm <= 4) {
            batch_lora_direct_shrink_single_read_kernel<4><<<g1, 128, 0, stream>>>(xm, a, mm, cm, K, R);
            batch_lora_direct_expand_single_read_kernel<4><<<g2, 128, 0, stream>>>(mm, b, scale, ym, cm, N, R);
        } else {
            batch_lora_direct_shrink_single_read_kernel<8><<<g1, 128, 0, stream>>>(xm, a, mm, cm, K, R);
            batch_lora_direct_expand_single_read_kernel<8><<<g2, 128, 0, stream>>>(mm, b, scale, ym, cm, N, R);
        }
    }
}

// Explicit template launch wrappers callable from inkling_runtime.cu
void launch_batch_fused_attn_6proj(
    const __nv_bfloat16* x_q, const __nv_bfloat16* x_k, const __nv_bfloat16* x_v,
    const __nv_bfloat16* wq, const __nv_bfloat16* wk, const __nv_bfloat16* wv,
    const __nv_bfloat16* wr, const __nv_bfloat16* wgate, const __nv_bfloat16* wsink,
    __nv_bfloat16* yq, __nv_bfloat16* yk, __nv_bfloat16* yv,
    __nv_bfloat16* yr, __nv_bfloat16* ygate, __nv_bfloat16* ysink,
    int M, cudaStream_t stream
) {
    dim3 grid((8600 + 3) / 4);
    for (int m0 = 0; m0 < M; m0 += 8) {
        int cm = (M - m0 < 8) ? (M - m0) : 8;
        const __nv_bfloat16* xq = x_q + (size_t)m0 * B_HIDDEN;
        const __nv_bfloat16* xk = x_k + (size_t)m0 * B_HIDDEN;
        const __nv_bfloat16* xv = x_v + (size_t)m0 * B_HIDDEN;
        __nv_bfloat16* oyq = yq + (size_t)m0 * 3072;
        __nv_bfloat16* oyk = yk + (size_t)m0 * 1024;
        __nv_bfloat16* oyv = yv + (size_t)m0 * 1024;
        __nv_bfloat16* oyr = yr + (size_t)m0 * 384;
        __nv_bfloat16* oyg = ygate + (size_t)m0 * 3072;
        __nv_bfloat16* oys = ysink + (size_t)m0 * 24;
        if (cm == 1) {
            batch_fused_attn_6proj_bf16_kernel<1><<<grid, 128, 0, stream>>>(
                xq, xk, xv, wq, wk, wv, wr, wgate, wsink, oyq, oyk, oyv, oyr, oyg, oys, 1);
        } else if (cm <= 4) {
            batch_fused_attn_6proj_bf16_kernel<4><<<grid, 128, 0, stream>>>(
                xq, xk, xv, wq, wk, wv, wr, wgate, wsink, oyq, oyk, oyv, oyr, oyg, oys, cm);
        } else {
            batch_fused_attn_6proj_bf16_kernel<8><<<grid, 128, 0, stream>>>(
                xq, xk, xv, wq, wk, wv, wr, wgate, wsink, oyq, oyk, oyv, oyr, oyg, oys, cm);
        }
    }
}

void launch_batch_lm_head(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* unembed_w,
    float* logits_f32,
    int M, cudaStream_t stream
) {
    dim3 grid((B_VOCAB + 3) / 4);
    for (int m0 = 0; m0 < M; m0 += 8) {
        int cm = (M - m0 < 8) ? (M - m0) : 8;
        size_t smem = (size_t)cm * B_HIDDEN * sizeof(__nv_bfloat16);
        const __nv_bfloat16* xm = x_bf16 + (size_t)m0 * B_HIDDEN;
        float* lm = logits_f32 + (size_t)m0 * B_VOCAB;
        if (cm == 1) {
            batch_lm_head_softcap_f32_kernel<1><<<grid, 128, smem, stream>>>(xm, unembed_w, lm, 1);
        } else {
            batch_lm_head_softcap_f32_kernel<8><<<grid, 128, smem, stream>>>(xm, unembed_w, lm, cm);
        }
    }
}

// ---------------------------------------------------------------------------
// Hill-Climb R10-C: Certified Block-16 NVFP4 lm_head Pass-1 (461 MB -> 259 MB!)
//   + Multi-CTA Exact BF16 Fallback (dim3(16, M)) -> ZERO Prose/JSON overflow cliff!
//   Theorem: |W_bf16[r].x - W_nvfp4[r].x| <= (||W_bf16[r]-W_nvfp4[r]||_2
//                                            + 2^-10*(||W_bf16[r]||_2 + ||W_nvfp4[r]||_2)) * ||x||_2 + 2^-64
//   Directed-up IEEE rounding (__fmaf_ru / __fadd_ru / __fsqrt_ru) + FP32 accumulation
//   guarantees 100.000% BITWISE-IDENTICAL greedy argmax vs M=1 BF16!
// ---------------------------------------------------------------------------
constexpr float CERT_DOT_REL_ERR = 0x1p-10f;
constexpr float CERT_MAX_OPERAND = 0x1p30f;
constexpr float CERT_DOT_ABS_ERR = 0x1p-64f;
constexpr int CERT_EXACT_SPLITS = 48;

__device__ __forceinline__ float b_warp_sum_up(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v = __fadd_ru(v, __shfl_xor_sync(0xFFFFFFFFu, v, d));
    }
    return v;
}

__device__ __forceinline__ float b_decode_fp8_e4m3(uint8_t bits) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(bits), __NV_E4M3);
    return __half2float(static_cast<__half>(hr));
}

__device__ __forceinline__ float2 b_decode_e2m1x2_f2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed), __NV_E2M1);
    return __half22float2(static_cast<__half2>(h2r));
#else
    static const float lut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return make_float2(lut[packed & 0xF], lut[(packed >> 4) & 0xF]);
#endif
}

__device__ __forceinline__ __half2 b_decode_e2m1x2_h2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed), __NV_E2M1);
    return static_cast<__half2>(h2r);
#else
    float2 f = b_decode_e2m1x2_f2(packed);
    return __floats2half2_rn(f.x, f.y);
#endif
}

// ---------------------------------------------------------------------------
// Hill-Climb R20.7b: Tensor-Core INT6 (six_pair + Per-192-Group Cauchy-Schwarz Bounds)
//   345.7 MB Q + 4.8 MB SC + 4.8 MB Rt + 0.8 MB Nv = 356 MB (vs 461 MB FP8!)
//   12,504 CTAs (16 vocab rows/CTA, 12 warps = 1 warp/group), mma.sync.m16n8k16,
//   per-tile [lo, hi] bounds (eliminates 12.8 MB approx_logits DRAM write!).
//   Directed-up IEEE bounds guarantee 100.000% BITWISE-IDENTICAL greedy argmax!
// ---------------------------------------------------------------------------
constexpr int B_VOCAB_PAD = 200064;      // (200058 + 15) & ~15
constexpr int I6_GROUP_SIZE = 192;
constexpr int I6_GROUPS = B_HIDDEN / I6_GROUP_SIZE; // 12
constexpr int I6_STEP = 64;
constexpr int I6_STEPS = B_HIDDEN / I6_STEP;        // 36
constexpr int I6_STEPS_PER_GROUP = I6_GROUP_SIZE / I6_STEP; // 3
constexpr int I6_TILE_BYTES = 384;       // 256 B uint2 nibbles + 128 B u32 high-2-bit
constexpr int I6_NCTA = B_VOCAB_PAD / 16; // 12504
constexpr int MAX_CERT_CANDS = 2048;
constexpr int MAX_CERT_TILES = 2048;     // 32,768 vocab rows max fast path
constexpr float I6_CN = 2.0f * (144.0f * 17.0f + 32.0f) * 0x1p-23f; // ~5.91e-4f (exact cert_math.py)
constexpr float I6_INFL = 1.0f + 0x1p-16f;
constexpr float I6_XABS = 0x1p-58f;

// u = q + 32 in [1, 63] (q in [-31, 31]). BF16(128 + u) - 160 == exact BF16(q)!
__device__ __forceinline__ uint32_t i6_six_pair(uint32_t nib, uint32_t hi, int p) {
    const uint32_t lo = (nib >> (4 * (p & 3))) & 0x000F000Fu;
    const uint32_t h2 = ((hi >> (2 * p)) & 0x00030003u) << 4;
    uint32_t v = lo | h2 | 0x43004300u;
    const __nv_bfloat162 off = __floats2bfloat162_rn(160.0f, 160.0f);
    __nv_bfloat162 r = __hsub2(*reinterpret_cast<__nv_bfloat162*>(&v), off);
    return *reinterpret_cast<uint32_t*>(&r);
}

// Grid: B_VOCAB_PAD / 8 (25,008 CTAs), Block: 256 (8 warps = 1 warp/row in 8x64 tile)
__global__ void quantize_unembed_certified_int6_tc_kernel(
    const __nv_bfloat16* __restrict__ unembed_w, // [200058, 2304]
    uint8_t* __restrict__ out_q,                 // [(B_VOCAB_PAD/8) * 36 * 384]
    __half* __restrict__ out_sc,                 // [12, B_VOCAB_PAD]
    __half* __restrict__ out_rt,                 // [12, B_VOCAB_PAD]
    float* __restrict__ out_nv                   // [B_VOCAB_PAD]
) {
    int nt = blockIdx.x;
    int g = threadIdx.x >> 5;   // 0..7
    int lane = threadIdx.x & 31; // 0..31
    int v = nt * 8 + g;
    bool real_row = (v < B_VOCAB);

    __shared__ uint8_t s_u[8][I6_STEPS_PER_GROUP][I6_STEP]; // 1,536 B
    const __nv_bfloat16* src = real_row ? (unembed_w + (size_t)v * B_HIDDEN) : nullptr;
    float w_sq_tot = 0.0f, p_sq_tot = 0.0f;
    bool valid = true;

    for (int grp = 0; grp < I6_GROUPS; ++grp) {
        int grp_off = grp * I6_GROUP_SIZE;
        float mx = 0.0f;
        if (real_row) {
            #pragma unroll
            for (int e = lane; e < I6_GROUP_SIZE; e += 32) {
                mx = fmaxf(mx, fabsf(__bfloat162float(src[grp_off + e])));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        }
        __half sc_h = (real_row && mx > 0.0f) ? __float2half_ru(fmaxf(mx / 31.0f, 0x1p-14f)) : __half(1.0f);
        float sc = __half2float(sc_h);
        float inv_sc = 1.0f / sc;
        if (lane == 0) out_sc[(size_t)grp * B_VOCAB_PAD + v] = sc_h;

        float g_diff_sq = 0.0f;
        #pragma unroll
        for (int u = 0; u < I6_STEPS_PER_GROUP; ++u) {
            int s_off = grp_off + u * I6_STEP;
            #pragma unroll
            for (int e = lane; e < I6_STEP; e += 32) {
                uint8_t uval = 32u; // q = 0
                if (real_row) {
                    float wf = __bfloat162float(src[s_off + e]);
                    int q = __float2int_rn(wf * inv_sc);
                    q = max(-31, min(31, q));
                    uval = static_cast<uint8_t>(q + 32);
                    float dq = static_cast<float>(q) * sc;
                    valid &= fabsf(wf) <= CERT_MAX_OPERAND && fabsf(dq) <= CERT_MAX_OPERAND;
                    float d = __fsub_ru(fmaxf(wf, dq), fminf(wf, dq));
                    g_diff_sq = __fmaf_ru(d, d, g_diff_sq);
                    w_sq_tot = __fmaf_ru(wf, wf, w_sq_tot);
                    p_sq_tot = __fmaf_ru(dq, dq, p_sq_tot);
                }
                s_u[g][u][e] = uval;
            }
        }
        g_diff_sq = b_warp_sum_up(g_diff_sq);
        if (lane == 0) {
            out_rt[(size_t)grp * B_VOCAB_PAD + v] = real_row ? __float2half_ru(__fsqrt_ru(g_diff_sq)) : __half(0.0f);
        }
        __syncwarp();

        if (lane < 4) {
            int t = lane;
            int l = g * 4 + t;
            #pragma unroll
            for (int u = 0; u < I6_STEPS_PER_GROUP; ++u) {
                uint32_t nx = 0u, ny = 0u, wh = 0u;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t e0 = s_u[g][u][16 * t + 2 * p];
                    uint32_t e1 = s_u[g][u][16 * t + 2 * p + 1];
                    nx |= ((e0 & 0xFu) << (4 * p)) | ((e1 & 0xFu) << (16 + 4 * p));
                    wh |= (((e0 >> 4) & 3u) << (2 * p)) | (((e1 >> 4) & 3u) << (16 + 2 * p));
                }
                #pragma unroll
                for (int p = 4; p < 8; ++p) {
                    uint32_t e0 = s_u[g][u][16 * t + 2 * p];
                    uint32_t e1 = s_u[g][u][16 * t + 2 * p + 1];
                    int ps = p & 3;
                    ny |= ((e0 & 0xFu) << (4 * ps)) | ((e1 & 0xFu) << (16 + 4 * ps));
                    wh |= (((e0 >> 4) & 3u) << (2 * p)) | (((e1 >> 4) & 3u) << (16 + 2 * p));
                }
                size_t tile_idx = (size_t)nt * I6_STEPS + grp * I6_STEPS_PER_GROUP + u;
                uint8_t* base = out_q + tile_idx * I6_TILE_BYTES;
                *reinterpret_cast<uint2*>(base + 8 * l) = make_uint2(nx, ny);
                *reinterpret_cast<uint32_t*>(base + 256 + 4 * l) = wh;
            }
        }
        __syncwarp();
    }

    int all_valid = __all_sync(0xFFFFFFFFu, valid ? 1 : 0);
    w_sq_tot = b_warp_sum_up(w_sq_tot);
    p_sq_tot = b_warp_sum_up(p_sq_tot);
    if (lane == 0) {
        if (!real_row) out_nv[v] = 0.0f;
        else if (!all_valid) out_nv[v] = CUDART_INF_F;
        else out_nv[v] = __fmul_ru(I6_CN, fmaxf(__fsqrt_ru(w_sq_tot), __fsqrt_ru(p_sq_tot)));
    }
}

// IEEE-754 order-preserving float <-> uint32 bijection for atomicMax across [-inf, +inf].
__device__ __forceinline__ uint32_t b_float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}
__device__ __forceinline__ float b_ordered_u32_to_float(uint32_t u) {
    uint32_t f = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : (~u);
    return __uint_as_float(f);
}

__device__ __forceinline__
void cert_normalize_interval(float& lo, float& hi) {
    if (!isfinite(lo) || !isfinite(hi) || !(lo <= hi)) {
        lo = -CUDART_INF_F;
        hi = CUDART_INF_F;
        return;
    }

    // Widen endpoints in the FTZ-sensitive subnormal neighborhood.
    const uint32_t al = __float_as_uint(lo) & 0x7fffffffu;
    const uint32_t ah = __float_as_uint(hi) & 0x7fffffffu;
    if (al < 0x00800000u) lo = -0x1p-126f;
    if (ah < 0x00800000u) hi = 0x1p-126f;
}

__device__ __forceinline__
uint32_t cert_result_key(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t mag = bits & 0x7fffffffu;
    // Match numeric equality of +0 and -0.
    if (mag == 0u) return 0x80000000u;
    return b_float_to_ordered_u32(x);
}

// Characterize every non-NaN FP32 raw input with the same scalar score helper.
__global__ void cert_measure_score_bins_kernel(uint2* ranges) {
    const uint32_t bin = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    uint32_t lo = 0xffffffffu;
    uint32_t hi = 0u;
    for (uint32_t j = tid; j < 65536u; j += blockDim.x) {
        const uint32_t key = (bin << 16) | j;
        if (key < 0x007fffffu || key > 0xff800000u) continue;

        const float z = b_ordered_u32_to_float(key);
        const float y = head_score_f32(z);
        const uint32_t mag = __float_as_uint(y) & 0x7fffffffu;
        if (mag >= 0x7f800000u) {
            lo = 0u;
            hi = 0xffffffffu;
        } else if (mag < 0x00800000u) {
            lo = min(lo, b_float_to_ordered_u32(-0x1p-126f));
            hi = max(hi, b_float_to_ordered_u32(0x1p-126f));
        } else {
            const uint32_t k = cert_result_key(y);
            lo = min(lo, k);
            hi = max(hi, k);
        }
    }

    __shared__ uint2 s[256];
    s[tid] = make_uint2(lo, hi);
    __syncthreads();
    for (int d = 128; d > 0; d >>= 1) {
        if (tid < static_cast<unsigned>(d)) {
            s[tid].x = min(s[tid].x, s[tid + d].x);
            s[tid].y = max(s[tid].y, s[tid + d].y);
        }
        __syncthreads();
    }
    if (tid == 0) ranges[bin] = s[0];
}

__global__ void cert_build_score_cut_kernel(uint2* ranges, uint32_t* cut) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    constexpr uint32_t first = 0x007fu;
    constexpr uint32_t last = 0xff80u;
    for (uint32_t i = 0; i < CERT_SCORE_BINS; ++i) cut[i] = 0u;

    // Inclusive prefix maximum and suffix minimum over valid raw-input bins.
    uint32_t p = 0u;
    for (uint32_t i = first; i <= last; ++i) {
        p = max(p, ranges[i].y);
        ranges[i].y = p;
    }
    uint32_t s = 0xffffffffu;
    for (int i = static_cast<int>(last); i >= static_cast<int>(first); --i) {
        s = min(s, ranges[i].x);
        ranges[i].x = s;
    }

    // First prefix upper bound overlapping each suffix lower bound.
    uint32_t k = first;
    for (uint32_t i = first; i <= last; ++i) {
        const uint32_t lower = ranges[i].x;
        while (k < i && ranges[k].y < lower) ++k;
        cut[i] = k;
    }
}

bool cert_screen_requested() {
    static const bool enabled = []() {
        const char* e = std::getenv("INKLING_CERT_EXACT_SOFTCAP");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

// max_lb holds 32 ordered-LB words followed by 65536 immutable cut entries.
// temporary_logits provides at least 65536 * sizeof(uint2) bytes during init.
int initialize_cert_score_table(float* max_lb, float* temporary_logits, cudaStream_t stream) {
    if (!max_lb || !temporary_logits) return static_cast<int>(cudaErrorInvalidValue);
    auto* ranges = reinterpret_cast<uint2*>(temporary_logits);
    auto* cut = reinterpret_cast<uint32_t*>(max_lb) + CERT_LB_WORDS;
    cert_measure_score_bins_kernel<<<CERT_SCORE_BINS, 256, 0, stream>>>(ranges);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return static_cast<int>(e);
    cert_build_score_cut_kernel<<<1, 1, 0, stream>>>(ranges, cut);
    e = cudaGetLastError();
    if (e != cudaSuccess) return static_cast<int>(e);
    return static_cast<int>(cudaStreamSynchronize(stream));
}

// 1-CTA init for fused atomicMax lower bound, candidate count, and exact done-counter.
__global__ void batch_cert_init_kernel(
    uint32_t* __restrict__ max_lb_u32,
    int32_t* __restrict__ cand_cnt,
    int32_t* __restrict__ done_cnt,
    int M
) {
    int m = threadIdx.x;
    if (m < M) {
        max_lb_u32[m] = 0x007FFFFFu; // b_float_to_ordered_u32(-INFINITY)
        cand_cnt[m] = 0;
        done_cnt[m] = 0;
    }
}

// Grid: 12,504 CTAs (16 vocab rows/CTA), Block: 384 (12 warps = 1 warp/192-elem group)
template <bool HI_M>
__global__ __launch_bounds__(384) void batch_cert_int6_tc_screen_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, 2304]
    const uint8_t* __restrict__ u_i6_q,       // [(B_VOCAB_PAD/8) * 36 * 384]
    const __half* __restrict__ u_i6_sc,       // [12, B_VOCAB_PAD]
    const __half* __restrict__ u_i6_rt,       // [12, B_VOCAB_PAD]
    const float* __restrict__ u_i6_nv,        // [B_VOCAB_PAD]
    uint32_t* __restrict__ max_lb_u32,        // [M] ordered float atomicMax
    float* __restrict__ tile_hi,              // [M, I6_NCTA]
    int M
) {
    constexpr int RB = HI_M ? 16 : 8;
    __shared__ float s_red[I6_GROUPS][RB][16];
    __shared__ float s_xg2[I6_GROUPS][RB];

    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..11 (group id)
    int lane = tid & 31;
    int g = lane >> 2;    // 0..7
    int t = lane & 3;     // 0..3
    bool live0 = (g < M);
    bool live1 = HI_M && (g + 8 < M);
    int cta = blockIdx.x;
    int n_cta = cta * 16;
    const uint64_t l2_pol = l2_policy_evict_first();

    // 1. Issue streaming INT6 weight loads FIRST (2 n-tiles x 3 steps = 72 B/lane)
    uint2 wn[2][I6_STEPS_PER_GROUP];
    uint32_t wh[2][I6_STEPS_PER_GROUP];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        size_t tile0 = (size_t)(n_cta / 8 + i) * I6_STEPS + warp * I6_STEPS_PER_GROUP;
        #pragma unroll
        for (int u = 0; u < I6_STEPS_PER_GROUP; ++u) {
            const uint8_t* base = u_i6_q + (tile0 + u) * I6_TILE_BYTES;
            wn[i][u] = ld_stream_evict_first_u2(base + 8 * lane, l2_pol);
            wh[i][u] = ld_stream_evict_first_u32(base + 256 + 4 * lane, l2_pol);
        }
    }

    // 2. Load x slice for this warp's 192-elem group (L1/L2 resident!)
    int k0 = warp * I6_GROUP_SIZE + 16 * t;
    uint4 xa[I6_STEPS_PER_GROUP][2];
    uint4 xb[I6_STEPS_PER_GROUP][2];
    #pragma unroll
    for (int u = 0; u < I6_STEPS_PER_GROUP; ++u) {
        const __nv_bfloat16* xr0 = x_bf16 + (size_t)(live0 ? g : 0) * B_HIDDEN + k0 + u * I6_STEP;
        xa[u][0] = live0 ? __ldg(reinterpret_cast<const uint4*>(xr0)) : make_uint4(0u, 0u, 0u, 0u);
        xa[u][1] = live0 ? __ldg(reinterpret_cast<const uint4*>(xr0 + 8)) : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (HI_M) {
            const __nv_bfloat16* xr1 = x_bf16 + (size_t)(live1 ? (g + 8) : 0) * B_HIDDEN + k0 + u * I6_STEP;
            xb[u][0] = live1 ? __ldg(reinterpret_cast<const uint4*>(xr1)) : make_uint4(0u, 0u, 0u, 0u);
            xb[u][1] = live1 ? __ldg(reinterpret_cast<const uint4*>(xr1 + 8)) : make_uint4(0u, 0u, 0u, 0u);
        } else {
            xb[u][0] = make_uint4(0u, 0u, 0u, 0u);
            xb[u][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    // 3. Per-group ||x_g||^2 (fast FMA; conservative inflation applied in epilogue)
    float sq0 = 0.0f, sq1 = 0.0f;
    #pragma unroll
    for (int u = 0; u < I6_STEPS_PER_GROUP; ++u) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t* a = &xa[u][h].x;
            const uint32_t* b = &xb[u][h].x;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[j]));
                sq0 = fmaf(af.x, af.x, fmaf(af.y, af.y, sq0));
                if constexpr (HI_M) {
                    float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b[j]));
                    sq1 = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq1));
                }
            }
        }
    }
    sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 1);
    sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 2);
    if constexpr (HI_M) {
        sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 1);
        sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 2);
    }
    if (t == 0) {
        s_xg2[warp][g] = live0 ? sq0 : 0.0f;
        if constexpr (HI_M) s_xg2[warp][g + 8] = live1 ? sq1 : 0.0f;
    }

    // 4. Tensor-Core INT6 MMA (2 x 3 x 4 = 24 mma.sync.m16n8k16 per warp)
    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int u = 0; u < I6_STEPS_PER_GROUP; ++u) {
        #pragma unroll
        for (int j4 = 0; j4 < 4; ++j4) {
            const uint4& av = xa[u][j4 >> 1];
            const uint4& bv = xb[u][j4 >> 1];
            uint32_t a0 = (j4 & 1) ? av.z : av.x, a2 = (j4 & 1) ? av.w : av.y;
            uint32_t a1 = (j4 & 1) ? bv.z : bv.x, a3 = (j4 & 1) ? bv.w : bv.y;
            uint32_t b00 = i6_six_pair((j4 < 2) ? wn[0][u].x : wn[0][u].y, wh[0][u], 2 * j4);
            uint32_t b01 = i6_six_pair((j4 < 2) ? wn[0][u].x : wn[0][u].y, wh[0][u], 2 * j4 + 1);
            b_mma_m16n8k16_bf16_f32(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b00, b01);
            uint32_t b10 = i6_six_pair((j4 < 2) ? wn[1][u].x : wn[1][u].y, wh[1][u], 2 * j4);
            uint32_t b11 = i6_six_pair((j4 < 2) ? wn[1][u].x : wn[1][u].y, wh[1][u], 2 * j4 + 1);
            b_mma_m16n8k16_bf16_f32(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b10, b11);
        }
    }

    // 5. Scale by coalesced uint32_t (2x FP16) group scale and store partials to SMEM
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r = 8 * i + 2 * t;
        int n = n_cta + r;
        uint32_t s2 = __ldg(reinterpret_cast<const uint32_t*>(u_i6_sc + (size_t)warp * B_VOCAB_PAD + n));
        float s0 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2 & 0xFFFFu)));
        float s1 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2 >> 16)));
        float* cp = (i == 0) ? c0 : c1;
        s_red[warp][g][r] = cp[0] * s0;
        s_red[warp][g][r + 1] = cp[1] * s1;
        if constexpr (HI_M) {
            s_red[warp][g + 8][r] = cp[2] * s0;
            s_red[warp][g + 8][r + 1] = cp[3] * s1;
        }
    }
    __syncthreads();

    // 6. Reduce across 12 groups + per-tile max(lo), max(hi) across 16 vocab rows (uniform warp masks!)
    if (tid < RB * 16) {
        int m = tid >> 4;
        int r = tid & 15;
        int v = n_cta + r;
        float lo = -INFINITY, hi = -INFINITY;
        if (m < M && v < B_VOCAB) {
            float s = 0.0f;
            float err_g = 0.0f;
            float xsq = 0.0f;
            #pragma unroll
            for (int grp = 0; grp < I6_GROUPS; ++grp) {
                s += s_red[grp][m][r];
                float xg2 = s_xg2[grp][m];
                xsq += xg2;
                float xg = sqrtf(xg2) * I6_INFL + I6_XABS;
                err_g = fmaf(__half2float(__ldg(u_i6_rt + (size_t)grp * B_VOCAB_PAD + v)), xg, err_g);
            }
            float xn = sqrtf(xsq) * I6_INFL + 4.0f * I6_XABS;
            float B = (err_g * I6_INFL + __ldg(u_i6_nv + v) * xn) * I6_INFL;
            float slop = (fabsf(s) + B) * 0x1p-20f + 1e-30f;
            if (isfinite(s) && isfinite(B) && xn <= 1048576.0f) {
                lo = s - B - slop;
                hi = s + B + slop;
            } else {
                lo = -INFINITY; hi = CUDART_INF_F;
            }
            cert_normalize_interval(lo, hi);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            lo = fmaxf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
            hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
        }
        if (m < M && r == 0) {
            if (!isnan(lo)) atomicMax(&max_lb_u32[m], b_float_to_ordered_u32(lo));
            tile_hi[(size_t)m * I6_NCTA + cta] = hi;
        }
    }
}

// ---------------------------------------------------------------------------
// R20.9a: Certified Tensor-Core INT4 (g=64, 36 groups, 260.1 MB vs 356.1 MB INT6!)
// u = q + 8 in [1, 15] (q in [-7, 7]). BF16(128 + u) - 136 == exact BF16(q)!
// ---------------------------------------------------------------------------
constexpr int I4_GROUP_SIZE = 64;
constexpr int I4_GROUPS = B_HIDDEN / I4_GROUP_SIZE; // 36
constexpr int I4_TILE_BYTES = 256;                  // 8 x 64 nibbles (no high-bit array!)
constexpr int I4_GROUPS_PER_WARP = I4_GROUPS / I6_GROUPS; // 3

__device__ __forceinline__ uint32_t i4_nib_pair(uint32_t nib, int p) {
    const uint32_t lo = (nib >> (4 * (p & 3))) & 0x000F000Fu;
    uint32_t v = lo | 0x43004300u;
    const __nv_bfloat162 off = __floats2bfloat162_rn(136.0f, 136.0f);
    __nv_bfloat162 r = __hsub2(*reinterpret_cast<__nv_bfloat162*>(&v), off);
    return *reinterpret_cast<uint32_t*>(&r);
}

__global__ void quantize_unembed_certified_int4_tc_kernel(
    const __nv_bfloat16* __restrict__ unembed_w, // [200058, 2304]
    uint8_t* __restrict__ out_q,                 // [(B_VOCAB_PAD/8) * 36 * 256]
    __half* __restrict__ out_sc,                 // [36, B_VOCAB_PAD]
    __half* __restrict__ out_rt,                 // [36, B_VOCAB_PAD]
    float* __restrict__ out_nv                   // [B_VOCAB_PAD]
) {
    int nt = blockIdx.x;
    int g = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v = nt * 8 + g;
    bool real_row = (v < B_VOCAB);

    __shared__ uint8_t s_u[8][I4_GROUP_SIZE];
    const __nv_bfloat16* src = real_row ? (unembed_w + (size_t)v * B_HIDDEN) : nullptr;
    float w_sq_tot = 0.0f, p_sq_tot = 0.0f;
    bool valid = true;

    for (int grp = 0; grp < I4_GROUPS; ++grp) {
        int s_off = grp * I4_GROUP_SIZE;
        float mx = 0.0f;
        if (real_row) {
            #pragma unroll
            for (int e = lane; e < I4_GROUP_SIZE; e += 32) {
                mx = fmaxf(mx, fabsf(__bfloat162float(src[s_off + e])));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        }
        __half sc_h = (real_row && mx > 0.0f) ? __float2half_ru(fmaxf(mx / 7.0f, 0x1p-14f)) : __half(1.0f);
        float sc = __half2float(sc_h);
        float inv_sc = 1.0f / sc;
        if (lane == 0) out_sc[(size_t)grp * B_VOCAB_PAD + v] = sc_h;

        float g_diff_sq = 0.0f;
        #pragma unroll
        for (int e = lane; e < I4_GROUP_SIZE; e += 32) {
            uint8_t uval = 8u; // q = 0
            if (real_row) {
                float wf = __bfloat162float(src[s_off + e]);
                int q = __float2int_rn(wf * inv_sc);
                q = max(-7, min(7, q));
                uval = static_cast<uint8_t>(q + 8);
                float dq = static_cast<float>(q) * sc;
                valid &= fabsf(wf) <= CERT_MAX_OPERAND && fabsf(dq) <= CERT_MAX_OPERAND;
                float d = __fsub_ru(fmaxf(wf, dq), fminf(wf, dq));
                g_diff_sq = __fmaf_ru(d, d, g_diff_sq);
                w_sq_tot = __fmaf_ru(wf, wf, w_sq_tot);
                p_sq_tot = __fmaf_ru(dq, dq, p_sq_tot);
            }
            s_u[g][e] = uval;
        }
        g_diff_sq = b_warp_sum_up(g_diff_sq);
        if (lane == 0) {
            out_rt[(size_t)grp * B_VOCAB_PAD + v] = real_row ? __float2half_ru(__fsqrt_ru(g_diff_sq)) : __half(0.0f);
        }
        __syncwarp();

        if (lane < 4) {
            int t = lane;
            int l = g * 4 + t;
            uint32_t nx = 0u, ny = 0u;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t e0 = s_u[g][16 * t + 2 * p];
                uint32_t e1 = s_u[g][16 * t + 2 * p + 1];
                nx |= ((e0 & 0xFu) << (4 * p)) | ((e1 & 0xFu) << (16 + 4 * p));
            }
            #pragma unroll
            for (int p = 4; p < 8; ++p) {
                uint32_t e0 = s_u[g][16 * t + 2 * p];
                uint32_t e1 = s_u[g][16 * t + 2 * p + 1];
                int ps = p & 3;
                ny |= ((e0 & 0xFu) << (4 * ps)) | ((e1 & 0xFu) << (16 + 4 * ps));
            }
            size_t tile_idx = (size_t)nt * I4_GROUPS + grp;
            uint8_t* base = out_q + tile_idx * I4_TILE_BYTES;
            *reinterpret_cast<uint2*>(base + 8 * l) = make_uint2(nx, ny);
        }
        __syncwarp();
    }

    int all_valid = __all_sync(0xFFFFFFFFu, valid ? 1 : 0);
    w_sq_tot = b_warp_sum_up(w_sq_tot);
    p_sq_tot = b_warp_sum_up(p_sq_tot);
    if (lane == 0) {
        if (!real_row) out_nv[v] = 0.0f;
        else if (!all_valid) out_nv[v] = CUDART_INF_F;
        else out_nv[v] = __fmul_ru(I6_CN, fmaxf(__fsqrt_ru(w_sq_tot), __fsqrt_ru(p_sq_tot)));
    }
}

template <bool HI_M>
__global__ __launch_bounds__(384) void batch_cert_int4_tc_screen_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, 2304]
    const uint8_t* __restrict__ u_i4_q,       // [(B_VOCAB_PAD/8) * 36 * 256]
    const __half* __restrict__ u_i4_sc,       // [36, B_VOCAB_PAD]
    const __half* __restrict__ u_i4_rt,       // [36, B_VOCAB_PAD]
    const float* __restrict__ u_i4_nv,        // [B_VOCAB_PAD]
    uint32_t* __restrict__ max_lb_u32,        // [M] ordered float atomicMax
    float* __restrict__ tile_hi,              // [M, I6_NCTA]
    int M
) {
    constexpr int RB = HI_M ? 16 : 8;
    __shared__ float s_red[I6_GROUPS][RB][16];
    __shared__ float s_xg2[I4_GROUPS][RB];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool live0 = (g < M);
    bool live1 = HI_M && (g + 8 < M);
    int cta = blockIdx.x;
    int n_cta = cta * 16;
    const uint64_t l2_pol = l2_policy_evict_first();

    // Streaming INT4 weight loads (2 n-tiles x 3 sub-groups = 48 B/lane vs 72 B/lane INT6!)
    uint2 wn[2][I4_GROUPS_PER_WARP];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        size_t tile0 = (size_t)(n_cta / 8 + i) * I4_GROUPS + warp * I4_GROUPS_PER_WARP;
        #pragma unroll
        for (int u = 0; u < I4_GROUPS_PER_WARP; ++u) {
            const uint8_t* base = u_i4_q + (tile0 + u) * I4_TILE_BYTES;
            wn[i][u] = ld_stream_evict_first_u2(base + 8 * lane, l2_pol);
        }
    }

    int k0 = warp * I6_GROUP_SIZE + 16 * t;
    float sum0_lo = 0.0f, sum0_hi = 0.0f, sum1_lo = 0.0f, sum1_hi = 0.0f;
    float sum0_lo_b = 0.0f, sum0_hi_b = 0.0f, sum1_lo_b = 0.0f, sum1_hi_b = 0.0f;

    #pragma unroll
    for (int u = 0; u < I4_GROUPS_PER_WARP; ++u) {
        int grp = warp * I4_GROUPS_PER_WARP + u;
        const __nv_bfloat16* xr0 = x_bf16 + (size_t)(live0 ? g : 0) * B_HIDDEN + k0 + u * I4_GROUP_SIZE;
        uint4 xa0 = live0 ? __ldg(reinterpret_cast<const uint4*>(xr0)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 xa1 = live0 ? __ldg(reinterpret_cast<const uint4*>(xr0 + 8)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 xb0 = make_uint4(0u, 0u, 0u, 0u), xb1 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (HI_M) {
            const __nv_bfloat16* xr1 = x_bf16 + (size_t)(live1 ? (g + 8) : 0) * B_HIDDEN + k0 + u * I4_GROUP_SIZE;
            xb0 = live1 ? __ldg(reinterpret_cast<const uint4*>(xr1)) : make_uint4(0u, 0u, 0u, 0u);
            xb1 = live1 ? __ldg(reinterpret_cast<const uint4*>(xr1 + 8)) : make_uint4(0u, 0u, 0u, 0u);
        }

        float sq0 = 0.0f, sq1 = 0.0f;
        const uint32_t* a0p = &xa0.x; const uint32_t* a1p = &xa1.x;
        const uint32_t* b0p = &xb0.x; const uint32_t* b1p = &xb1.x;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0p[j]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1p[j]));
            sq0 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq0))));
            if constexpr (HI_M) {
                float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0p[j]));
                float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1p[j]));
                sq1 = fmaf(g0.x, g0.x, fmaf(g0.y, g0.y, fmaf(g1.x, g1.x, fmaf(g1.y, g1.y, sq1))));
            }
        }
        sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 1);
        sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 2);
        if constexpr (HI_M) {
            sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 1);
            sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 2);
        }
        if (t == 0) {
            s_xg2[grp][g] = live0 ? sq0 : 0.0f;
            if constexpr (HI_M) s_xg2[grp][g + 8] = live1 ? sq1 : 0.0f;
        }

        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int j4 = 0; j4 < 4; ++j4) {
            const uint4& av = (j4 < 2) ? xa0 : xa1;
            const uint4& bv = (j4 < 2) ? xb0 : xb1;
            uint32_t a0 = (j4 & 1) ? av.z : av.x, a2 = (j4 & 1) ? av.w : av.y;
            uint32_t a1 = (j4 & 1) ? bv.z : bv.x, a3 = (j4 & 1) ? bv.w : bv.y;
            uint32_t b00 = i4_nib_pair((j4 < 2) ? wn[0][u].x : wn[0][u].y, 2 * j4);
            uint32_t b01 = i4_nib_pair((j4 < 2) ? wn[0][u].x : wn[0][u].y, 2 * j4 + 1);
            b_mma_m16n8k16_bf16_f32(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b00, b01);
            uint32_t b10 = i4_nib_pair((j4 < 2) ? wn[1][u].x : wn[1][u].y, 2 * j4);
            uint32_t b11 = i4_nib_pair((j4 < 2) ? wn[1][u].x : wn[1][u].y, 2 * j4 + 1);
            b_mma_m16n8k16_bf16_f32(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b10, b11);
        }
        uint32_t s2_0 = __ldg(reinterpret_cast<const uint32_t*>(u_i4_sc + (size_t)grp * B_VOCAB_PAD + n_cta + 2 * t));
        float s00 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2_0 & 0xFFFFu)));
        float s01 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2_0 >> 16)));
        uint32_t s2_1 = __ldg(reinterpret_cast<const uint32_t*>(u_i4_sc + (size_t)grp * B_VOCAB_PAD + n_cta + 8 + 2 * t));
        float s10 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2_1 & 0xFFFFu)));
        float s11 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2_1 >> 16)));
        sum0_lo = fmaf(c0[0], s00, sum0_lo); sum0_hi = fmaf(c0[1], s01, sum0_hi);
        sum1_lo = fmaf(c1[0], s10, sum1_lo); sum1_hi = fmaf(c1[1], s11, sum1_hi);
        if constexpr (HI_M) {
            sum0_lo_b = fmaf(c0[2], s00, sum0_lo_b); sum0_hi_b = fmaf(c0[3], s01, sum0_hi_b);
            sum1_lo_b = fmaf(c1[2], s10, sum1_lo_b); sum1_hi_b = fmaf(c1[3], s11, sum1_hi_b);
        }
    }
    s_red[warp][g][2 * t + 0] = sum0_lo;
    s_red[warp][g][2 * t + 1] = sum0_hi;
    s_red[warp][g][8 + 2 * t + 0] = sum1_lo;
    s_red[warp][g][8 + 2 * t + 1] = sum1_hi;
    if constexpr (HI_M) {
        s_red[warp][g + 8][2 * t + 0] = sum0_lo_b;
        s_red[warp][g + 8][2 * t + 1] = sum0_hi_b;
        s_red[warp][g + 8][8 + 2 * t + 0] = sum1_lo_b;
        s_red[warp][g + 8][8 + 2 * t + 1] = sum1_hi_b;
    }
    __syncthreads();

    if (tid < RB * 16) {
        int m = tid >> 4;
        int r = tid & 15;
        int v = n_cta + r;
        float lo = -INFINITY, hi = -INFINITY;
        if (m < M && v < B_VOCAB) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < I6_GROUPS; ++w) s += s_red[w][m][r];
            float err_g = 0.0f;
            float xsq = 0.0f;
            #pragma unroll
            for (int grp = 0; grp < I4_GROUPS; ++grp) {
                float xg2 = s_xg2[grp][m];
                xsq += xg2;
                float xg = sqrtf(xg2) * I6_INFL + I6_XABS;
                err_g = fmaf(__half2float(__ldg(u_i4_rt + (size_t)grp * B_VOCAB_PAD + v)), xg, err_g);
            }
            float xn = sqrtf(xsq) * I6_INFL + 4.0f * I6_XABS;
            float B = (err_g * I6_INFL + __ldg(u_i4_nv + v) * xn) * I6_INFL;
            float slop = (fabsf(s) + B) * 0x1p-20f + 1e-30f;
            if (isfinite(s) && isfinite(B) && xn <= 1048576.0f) {
                lo = s - B - slop;
                hi = s + B + slop;
            } else {
                lo = -INFINITY; hi = CUDART_INF_F;
            }
            cert_normalize_interval(lo, hi);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            lo = fmaxf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
            hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
        }
        if (m < M && r == 0) {
            if (!isnan(lo)) atomicMax(&max_lb_u32[m], b_float_to_ordered_u32(lo));
            tile_hi[(size_t)m * I6_NCTA + cta] = hi;
        }
    }
}

__global__ void batch_cert_tile_reduce_lb_kernel(
    const float* __restrict__ tile_lo, // [M, I6_NCTA]
    float* __restrict__ out_max_lb,    // [M]
    int32_t* __restrict__ cand_cnt,    // [M]
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const float* row = tile_lo + (size_t)m * I6_NCTA;
    float mv = -INFINITY;
    for (int c = tid; c < I6_NCTA; c += blockDim.x) mv = fmaxf(mv, row[c]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mv = fmaxf(mv, __shfl_down_sync(0xFFFFFFFFu, mv, off));
    __shared__ float s_m[8];
    if ((tid & 31) == 0) s_m[tid >> 5] = mv;
    __syncthreads();
    if (tid == 0) {
        float best = s_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) best = fmaxf(best, s_m[w]);
        out_max_lb[m] = best;
        cand_cnt[m] = 0;
    }
}

__global__ void batch_cert_tile_collect_kernel(
    const float* __restrict__ tile_hi,      // [M, I6_NCTA]
    const uint32_t* __restrict__ max_lb_u32,// [CERT_LB_WORDS + CERT_SCORE_BINS]
    int32_t* __restrict__ cand_tiles,       // [M, MAX_CERT_CANDS]
    int32_t* __restrict__ cand_cnt,         // [M]
    int M
) {
    int m = blockIdx.y;
    if (m >= M) return;
    const uint32_t lb = max_lb_u32[m];
    const uint32_t lb_bin = lb >> 16;
    const uint32_t* cuts = max_lb_u32 + CERT_LB_WORDS;
    const uint32_t threshold_bin = cuts[lb_bin];
    const bool invalid_lb = lb <= 0x007fffffu || lb >= 0xff800000u;
    const float* row = tile_hi + (size_t)m * I6_NCTA;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int cta = gid; cta < I6_NCTA; cta += stride) {
        float hv = row[cta];
        const uint32_t upper_bin = b_float_to_ordered_u32(hv) >> 16;
        if (invalid_lb || !isfinite(hv) || upper_bin >= threshold_bin) {
            int pos = atomicAdd(&cand_cnt[m], 1);
            if (pos < MAX_CERT_TILES) cand_tiles[(size_t)m * MAX_CERT_CANDS + pos] = cta;
        }
    }
}

// Multi-CTA Exact BF16 Tile Evaluator with fused tail argmax (zero separate stage2 launch!)
__global__ void batch_cert_exact_bf16_tiles_stage1_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,    // [M, 2304]
    const __nv_bfloat16* __restrict__ unembed_w, // [200058, 2304]
    const int32_t* __restrict__ cand_tiles,      // [M, MAX_CERT_CANDS]
    const int32_t* __restrict__ cand_cnt,        // [M]
    float* __restrict__ part_vals,               // [M, CERT_EXACT_SPLITS]
    int32_t* __restrict__ part_ids,              // [M, CERT_EXACT_SPLITS]
    int32_t* __restrict__ done_cnt,              // [M]
    int32_t* __restrict__ out_argmax,            // [M]
    int M
) {
    int split = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M) return;

    int cnt = cand_cnt[m];
    bool overflow = (cnt > MAX_CERT_TILES) || (cnt <= 0);

    __shared__ __align__(16) __nv_bfloat16 s_x[B_HIDDEN];
    for (int i = threadIdx.x; i < B_HIDDEN; i += blockDim.x) s_x[i] = x_bf16[(size_t)m * B_HIDDEN + i];
    __syncthreads();

    constexpr int WARPS = 8;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const uint4* sv = reinterpret_cast<const uint4*>(s_x);
    const uint64_t l2_pol = l2_policy_evict_first();

    int n_eval = overflow ? B_VOCAB : (cnt * 16);
    int idx_start = split * WARPS + warp_id;
    int idx_step = CERT_EXACT_SPLITS * WARPS;

    float best_v = -INFINITY;
    int32_t best_id = INT32_MAX;

    for (int idx = idx_start; idx < n_eval; idx += idx_step) {
        int r = overflow ? idx : (cand_tiles[(size_t)m * MAX_CERT_CANDS + (idx >> 4)] * 16 + (idx & 15));
        if (r >= B_VOCAB) continue;
        const uint4* wv = reinterpret_cast<const uint4*>(unembed_w + (size_t)r * B_HIDDEN);
        float acc = 0.0f;
        for (int kv = lane; kv < B_HIDDEN / 8; kv += 32) {
            uint4 wp = overflow ? ld_stream_evict_first_u4(wv + kv, l2_pol) : __ldg(wv + kv);
            uint4 xp = sv[kv];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wf = __bfloat1622float2(w2[i]);
                float2 xf = __bfloat1622float2(x2[i]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
        acc = b_warp_sum(acc);
        if (lane == 0) {
            const float score = head_score_f32(acc);
            if (head_better(score, r, best_v, best_id)) {
                best_v = score;
                best_id = r;
            }
        }
    }

    __shared__ float s_bv[WARPS];
    __shared__ int32_t s_bi[WARPS];
    if (lane == 0) { s_bv[warp_id] = best_v; s_bi[warp_id] = best_id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mv = s_bv[0]; int32_t mi = s_bi[0];
        for (int w = 1; w < WARPS; ++w) {
            if (head_better(s_bv[w], s_bi[w], mv, mi)) {
                mv = s_bv[w]; mi = s_bi[w];
            }
        }
        part_vals[(size_t)m * CERT_EXACT_SPLITS + split] = mv;
        part_ids[(size_t)m * CERT_EXACT_SPLITS + split] = mi;
        cuda::atomic_ref<int, cuda::thread_scope_device> done_ref(done_cnt[m]);
        int prev = done_ref.fetch_add(1, cuda::memory_order_acq_rel);
        if (prev == CERT_EXACT_SPLITS - 1) {
            volatile const float* pv = part_vals + (size_t)m * CERT_EXACT_SPLITS;
            volatile const int32_t* pi = part_ids + (size_t)m * CERT_EXACT_SPLITS;
            float bv = pv[0];
            int32_t bi = pi[0];
            for (int s = 1; s < CERT_EXACT_SPLITS; ++s) {
                float v = pv[s];
                int32_t id = pi[s];
                if (head_better(v, id, bv, bi)) { bv = v; bi = id; }
            }
            out_argmax[m] = (bi == INT32_MAX) ? 0 : bi;
        }
    }
}

// R20.9b: Single-pass M<=32 INT6-TC certified screen (reads 356 MB lm_head ONCE for all 32 tokens!).
__global__ __launch_bounds__(384) void batch_cert_int6_tc_screen_m32_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, 2304]
    const uint8_t* __restrict__ u_i6_q,
    const __half* __restrict__ u_i6_sc,
    const __half* __restrict__ u_i6_rt,
    const float* __restrict__ u_i6_nv,
    uint32_t* __restrict__ max_lb_u32,
    float* __restrict__ tile_hi,
    int M
) {
    constexpr int RB = 16;
    __shared__ float s_red[I6_GROUPS][RB][16];
    __shared__ float s_xg2[I6_GROUPS][RB];

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int cta = blockIdx.x, n_cta = cta * 16;
    const uint64_t l2_pol = l2_policy_evict_first();

    // Load 356 MB INT6 weights ONCE into registers for BOTH halves!
    uint2 wn[2][I6_STEPS_PER_GROUP];
    uint32_t wh[2][I6_STEPS_PER_GROUP];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        size_t tile0 = (size_t)(n_cta / 8 + i) * I6_STEPS + warp * I6_STEPS_PER_GROUP;
        #pragma unroll
        for (int u = 0; u < I6_STEPS_PER_GROUP; ++u) {
            const uint8_t* base = u_i6_q + (tile0 + u) * I6_TILE_BYTES;
            wn[i][u] = ld_stream_evict_first_u2(base + 8 * lane, l2_pol);
            wh[i][u] = ld_stream_evict_first_u32(base + 256 + 4 * lane, l2_pol);
        }
    }
    int k0 = warp * I6_GROUP_SIZE + 16 * t;
    uint32_t s2_0 = __ldg(reinterpret_cast<const uint32_t*>(u_i6_sc + (size_t)warp * B_VOCAB_PAD + n_cta + 2 * t));
    uint32_t s2_1 = __ldg(reinterpret_cast<const uint32_t*>(u_i6_sc + (size_t)warp * B_VOCAB_PAD + n_cta + 8 + 2 * t));
    float s00 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2_0 & 0xFFFFu)));
    float s01 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2_0 >> 16)));
    float s10 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2_1 & 0xFFFFu)));
    float s11 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2_1 >> 16)));

    for (int mh = 0; mh < 2; ++mh) {
        int m_base = mh * 16;
        if (m_base >= M) break;
        bool live0 = (m_base + g < M);
        bool live1 = (m_base + g + 8 < M);
        uint4 xa[I6_STEPS_PER_GROUP][2];
        uint4 xb[I6_STEPS_PER_GROUP][2];
        float sq0 = 0.0f, sq1 = 0.0f;
        float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int u = 0; u < I6_STEPS_PER_GROUP; ++u) {
            const __nv_bfloat16* xr0 = x_bf16 + (size_t)(live0 ? (m_base + g) : 0) * B_HIDDEN + k0 + u * I6_STEP;
            const __nv_bfloat16* xr1 = x_bf16 + (size_t)(live1 ? (m_base + g + 8) : 0) * B_HIDDEN + k0 + u * I6_STEP;
            xa[u][0] = live0 ? __ldg(reinterpret_cast<const uint4*>(xr0)) : make_uint4(0u, 0u, 0u, 0u);
            xa[u][1] = live0 ? __ldg(reinterpret_cast<const uint4*>(xr0 + 8)) : make_uint4(0u, 0u, 0u, 0u);
            xb[u][0] = live1 ? __ldg(reinterpret_cast<const uint4*>(xr1)) : make_uint4(0u, 0u, 0u, 0u);
            xb[u][1] = live1 ? __ldg(reinterpret_cast<const uint4*>(xr1 + 8)) : make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t* a = &xa[u][h].x; const uint32_t* b = &xb[u][h].x;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 af = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[j]));
                    float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b[j]));
                    sq0 = fmaf(af.x, af.x, fmaf(af.y, af.y, sq0));
                    sq1 = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq1));
                }
            }
            #pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
                const uint4& av = xa[u][j4 >> 1]; const uint4& bv = xb[u][j4 >> 1];
                uint32_t a0 = (j4 & 1) ? av.z : av.x, a2 = (j4 & 1) ? av.w : av.y;
                uint32_t a1 = (j4 & 1) ? bv.z : bv.x, a3 = (j4 & 1) ? bv.w : bv.y;
                uint32_t b00 = i6_six_pair((j4 < 2) ? wn[0][u].x : wn[0][u].y, wh[0][u], 2 * j4);
                uint32_t b01 = i6_six_pair((j4 < 2) ? wn[0][u].x : wn[0][u].y, wh[0][u], 2 * j4 + 1);
                b_mma_m16n8k16_bf16_f32(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b00, b01);
                uint32_t b10 = i6_six_pair((j4 < 2) ? wn[1][u].x : wn[1][u].y, wh[1][u], 2 * j4);
                uint32_t b11 = i6_six_pair((j4 < 2) ? wn[1][u].x : wn[1][u].y, wh[1][u], 2 * j4 + 1);
                b_mma_m16n8k16_bf16_f32(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b10, b11);
            }
        }
        sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 1); sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 2);
        sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 1); sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 2);
        if (t == 0) { s_xg2[warp][g] = live0 ? sq0 : 0.0f; s_xg2[warp][g + 8] = live1 ? sq1 : 0.0f; }
        s_red[warp][g][2 * t + 0] = c0[0] * s00; s_red[warp][g][2 * t + 1] = c0[1] * s01;
        s_red[warp][g][8 + 2 * t + 0] = c1[0] * s10; s_red[warp][g][8 + 2 * t + 1] = c1[1] * s11;
        s_red[warp][g + 8][2 * t + 0] = c0[2] * s00; s_red[warp][g + 8][2 * t + 1] = c0[3] * s01;
        s_red[warp][g + 8][8 + 2 * t + 0] = c1[2] * s10; s_red[warp][g + 8][8 + 2 * t + 1] = c1[3] * s11;
        __syncthreads();
        if (tid < RB * 16) {
            int lm = tid >> 4, r = tid & 15, m = m_base + lm, v = n_cta + r;
            float lo = -INFINITY, hi = -INFINITY;
            if (m < M && v < B_VOCAB) {
                float s = 0.0f, err_g = 0.0f, xsq = 0.0f;
                #pragma unroll
                for (int grp = 0; grp < I6_GROUPS; ++grp) {
                    s += s_red[grp][lm][r];
                    float xg2 = s_xg2[grp][lm]; xsq += xg2;
                    err_g = fmaf(__half2float(__ldg(u_i6_rt + (size_t)grp * B_VOCAB_PAD + v)), sqrtf(xg2) * I6_INFL + I6_XABS, err_g);
                }
                float xn = sqrtf(xsq) * I6_INFL + 4.0f * I6_XABS;
                float B = (err_g * I6_INFL + __ldg(u_i6_nv + v) * xn) * I6_INFL;
                float slop = (fabsf(s) + B) * 0x1p-20f + 1e-30f;
                if (isfinite(s) && isfinite(B) && xn <= 1048576.0f) { lo = s - B - slop; hi = s + B + slop; }
                else { lo = -INFINITY; hi = CUDART_INF_F; }
                cert_normalize_interval(lo, hi);
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                lo = fmaxf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
                hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
            }
            if (m < M && r == 0) {
                if (!isnan(lo)) atomicMax(&max_lb_u32[m], b_float_to_ordered_u32(lo));
                tile_hi[(size_t)m * I6_NCTA + cta] = hi;
            }
        }
        if (mh == 0 && M > 16) __syncthreads();
    }
}

// R20.9b: Single-pass M<=32 INT4-TC (g=64) certified screen (reads 260 MB lm_head ONCE for all 32 tokens!).
__global__ __launch_bounds__(384) void batch_cert_int4_tc_screen_m32_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ u_i4_q,
    const __half* __restrict__ u_i4_sc,
    const __half* __restrict__ u_i4_rt,
    const float* __restrict__ u_i4_nv,
    uint32_t* __restrict__ max_lb_u32,
    float* __restrict__ tile_hi,
    int M
) {
    constexpr int RB = 16;
    __shared__ float s_red[I6_GROUPS][RB][16];
    __shared__ float s_xg2[I4_GROUPS][RB];

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int cta = blockIdx.x, n_cta = cta * 16;
    const uint64_t l2_pol = l2_policy_evict_first();

    uint2 wn[2][I4_GROUPS_PER_WARP];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        size_t tile0 = (size_t)(n_cta / 8 + i) * I4_GROUPS + warp * I4_GROUPS_PER_WARP;
        #pragma unroll
        for (int u = 0; u < I4_GROUPS_PER_WARP; ++u) {
            wn[i][u] = ld_stream_evict_first_u2(u_i4_q + (tile0 + u) * I4_TILE_BYTES + 8 * lane, l2_pol);
        }
    }
    int k0 = warp * I6_GROUP_SIZE + 16 * t;

    for (int mh = 0; mh < 2; ++mh) {
        int m_base = mh * 16;
        if (m_base >= M) break;
        bool live0 = (m_base + g < M), live1 = (m_base + g + 8 < M);
        float sum0_lo = 0, sum0_hi = 0, sum1_lo = 0, sum1_hi = 0;
        float sum0_lo_b = 0, sum0_hi_b = 0, sum1_lo_b = 0, sum1_hi_b = 0;
        #pragma unroll
        for (int u = 0; u < I4_GROUPS_PER_WARP; ++u) {
            int grp = warp * I4_GROUPS_PER_WARP + u;
            const __nv_bfloat16* xr0 = x_bf16 + (size_t)(live0 ? (m_base + g) : 0) * B_HIDDEN + k0 + u * I4_GROUP_SIZE;
            const __nv_bfloat16* xr1 = x_bf16 + (size_t)(live1 ? (m_base + g + 8) : 0) * B_HIDDEN + k0 + u * I4_GROUP_SIZE;
            uint4 xa0 = live0 ? __ldg(reinterpret_cast<const uint4*>(xr0)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xa1 = live0 ? __ldg(reinterpret_cast<const uint4*>(xr0 + 8)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xb0 = live1 ? __ldg(reinterpret_cast<const uint4*>(xr1)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xb1 = live1 ? __ldg(reinterpret_cast<const uint4*>(xr1 + 8)) : make_uint4(0u, 0u, 0u, 0u);
            float sq0 = 0.0f, sq1 = 0.0f;
            const uint32_t* a0p = &xa0.x; const uint32_t* a1p = &xa1.x;
            const uint32_t* b0p = &xb0.x; const uint32_t* b1p = &xb1.x;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0p[j]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1p[j]));
                float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0p[j]));
                float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1p[j]));
                sq0 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq0))));
                sq1 = fmaf(g0.x, g0.x, fmaf(g0.y, g0.y, fmaf(g1.x, g1.x, fmaf(g1.y, g1.y, sq1))));
            }
            sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 1); sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 2);
            sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 1); sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 2);
            if (t == 0) { s_xg2[grp][g] = live0 ? sq0 : 0.0f; s_xg2[grp][g + 8] = live1 ? sq1 : 0.0f; }
            float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
                const uint4& av = (j4 < 2) ? xa0 : xa1; const uint4& bv = (j4 < 2) ? xb0 : xb1;
                uint32_t a0 = (j4 & 1) ? av.z : av.x, a2 = (j4 & 1) ? av.w : av.y;
                uint32_t a1 = (j4 & 1) ? bv.z : bv.x, a3 = (j4 & 1) ? bv.w : bv.y;
                uint32_t b00 = i4_nib_pair((j4 < 2) ? wn[0][u].x : wn[0][u].y, 2 * j4);
                uint32_t b01 = i4_nib_pair((j4 < 2) ? wn[0][u].x : wn[0][u].y, 2 * j4 + 1);
                b_mma_m16n8k16_bf16_f32(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b00, b01);
                uint32_t b10 = i4_nib_pair((j4 < 2) ? wn[1][u].x : wn[1][u].y, 2 * j4);
                uint32_t b11 = i4_nib_pair((j4 < 2) ? wn[1][u].x : wn[1][u].y, 2 * j4 + 1);
                b_mma_m16n8k16_bf16_f32(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b10, b11);
            }
            uint32_t s2_0 = __ldg(reinterpret_cast<const uint32_t*>(u_i4_sc + (size_t)grp * B_VOCAB_PAD + n_cta + 2 * t));
            uint32_t s2_1 = __ldg(reinterpret_cast<const uint32_t*>(u_i4_sc + (size_t)grp * B_VOCAB_PAD + n_cta + 8 + 2 * t));
            float s00 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2_0 & 0xFFFFu)));
            float s01 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2_0 >> 16)));
            float s10 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2_1 & 0xFFFFu)));
            float s11 = __half2float(__ushort_as_half(static_cast<uint16_t>(s2_1 >> 16)));
            sum0_lo = fmaf(c0[0], s00, sum0_lo); sum0_hi = fmaf(c0[1], s01, sum0_hi);
            sum1_lo = fmaf(c1[0], s10, sum1_lo); sum1_hi = fmaf(c1[1], s11, sum1_hi);
            sum0_lo_b = fmaf(c0[2], s00, sum0_lo_b); sum0_hi_b = fmaf(c0[3], s01, sum0_hi_b);
            sum1_lo_b = fmaf(c1[2], s10, sum1_lo_b); sum1_hi_b = fmaf(c1[3], s11, sum1_hi_b);
        }
        s_red[warp][g][2 * t + 0] = sum0_lo; s_red[warp][g][2 * t + 1] = sum0_hi;
        s_red[warp][g][8 + 2 * t + 0] = sum1_lo; s_red[warp][g][8 + 2 * t + 1] = sum1_hi;
        s_red[warp][g + 8][2 * t + 0] = sum0_lo_b; s_red[warp][g + 8][2 * t + 1] = sum0_hi_b;
        s_red[warp][g + 8][8 + 2 * t + 0] = sum1_lo_b; s_red[warp][g + 8][8 + 2 * t + 1] = sum1_hi_b;
        __syncthreads();
        if (tid < RB * 16) {
            int lm = tid >> 4, r = tid & 15, m = m_base + lm, v = n_cta + r;
            float lo = -INFINITY, hi = -INFINITY;
            if (m < M && v < B_VOCAB) {
                float s = 0.0f, err_g = 0.0f, xsq = 0.0f;
                #pragma unroll
                for (int w = 0; w < I6_GROUPS; ++w) s += s_red[w][lm][r];
                #pragma unroll
                for (int grp = 0; grp < I4_GROUPS; ++grp) {
                    float xg2 = s_xg2[grp][lm]; xsq += xg2;
                    err_g = fmaf(__half2float(__ldg(u_i4_rt + (size_t)grp * B_VOCAB_PAD + v)), sqrtf(xg2) * I6_INFL + I6_XABS, err_g);
                }
                float xn = sqrtf(xsq) * I6_INFL + 4.0f * I6_XABS;
                float B = (err_g * I6_INFL + __ldg(u_i4_nv + v) * xn) * I6_INFL;
                float slop = (fabsf(s) + B) * 0x1p-20f + 1e-30f;
                if (isfinite(s) && isfinite(B) && xn <= 1048576.0f) { lo = s - B - slop; hi = s + B + slop; }
                else { lo = -INFINITY; hi = CUDART_INF_F; }
                cert_normalize_interval(lo, hi);
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                lo = fmaxf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
                hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
            }
            if (m < M && r == 0) {
                if (!isnan(lo)) atomicMax(&max_lb_u32[m], b_float_to_ordered_u32(lo));
                tile_hi[(size_t)m * I6_NCTA + cta] = hi;
            }
        }
        if (mh == 0 && M > 16) __syncthreads();
    }
}

void launch_batch_certified_lm_head_argmax(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* unembed_w,
    const uint8_t* u_i6_q,
    const __half* u_i6_sc,
    const __half* u_i6_rt,
    const float* u_i6_nv,
    float* tile_scratch, // >= 32 * I6_NCTA floats (reuses d_b_logits!)
    float* max_lb, // [32 + CERT_SCORE_BINS], table initialized before screened use
    int32_t* cand_tiles,
    int32_t* cand_cnt,
    float* exact_part_vals,
    int32_t* exact_part_ids,
    int32_t* done_cnt,
    int32_t* out_argmax,
    int M, cudaStream_t stream
) {
    uint32_t* max_lb_u32 = reinterpret_cast<uint32_t*>(max_lb);
    float* tile_hi = tile_scratch;
    if (M <= 32) {
        batch_cert_init_kernel<<<1, 64, 0, stream>>>(max_lb_u32, cand_cnt, done_cnt, M);
        if (cert_screen_requested()) {
            if (M <= 8) {
                batch_cert_int6_tc_screen_kernel<false><<<I6_NCTA, 384, 0, stream>>>(
                    x_bf16, u_i6_q, u_i6_sc, u_i6_rt, u_i6_nv, max_lb_u32, tile_hi, M);
            } else if (M <= 16) {
                batch_cert_int6_tc_screen_kernel<true><<<I6_NCTA, 384, 0, stream>>>(
                    x_bf16, u_i6_q, u_i6_sc, u_i6_rt, u_i6_nv, max_lb_u32, tile_hi, M);
            } else {
                batch_cert_int6_tc_screen_m32_kernel<<<I6_NCTA, 384, 0, stream>>>(
                    x_bf16, u_i6_q, u_i6_sc, u_i6_rt, u_i6_nv, max_lb_u32, tile_hi, M);
            }
            batch_cert_tile_collect_kernel<<<dim3(48, M), 256, 0, stream>>>(tile_hi, max_lb_u32, cand_tiles, cand_cnt, M);
        }
        batch_cert_exact_bf16_tiles_stage1_kernel<<<dim3(CERT_EXACT_SPLITS, M), 256, 0, stream>>>(
            x_bf16, unembed_w, cand_tiles, cand_cnt, exact_part_vals, exact_part_ids, done_cnt, out_argmax, M);
    } else {
        for (int m0 = 0; m0 < M; m0 += 32) {
            int cm = (M - m0 < 32) ? (M - m0) : 32;
            launch_batch_certified_lm_head_argmax(
                x_bf16 + (size_t)m0 * B_HIDDEN, unembed_w,
                u_i6_q, u_i6_sc, u_i6_rt, u_i6_nv,
                tile_scratch, max_lb, cand_tiles, cand_cnt,
                exact_part_vals, exact_part_ids, done_cnt, out_argmax + m0, cm, stream);
        }
    }
}

void launch_batch_certified_lm_head_argmax_i4(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* unembed_w,
    const uint8_t* u_i4_q,
    const __half* u_i4_sc,
    const __half* u_i4_rt,
    const float* u_i4_nv,
    float* tile_scratch,
    float* max_lb, // [32 + CERT_SCORE_BINS], table initialized before screened use
    int32_t* cand_tiles,
    int32_t* cand_cnt,
    float* exact_part_vals,
    int32_t* exact_part_ids,
    int32_t* done_cnt,
    int32_t* out_argmax,
    int M, cudaStream_t stream
) {
    uint32_t* max_lb_u32 = reinterpret_cast<uint32_t*>(max_lb);
    float* tile_hi = tile_scratch;
    if (M <= 32) {
        batch_cert_init_kernel<<<1, 64, 0, stream>>>(max_lb_u32, cand_cnt, done_cnt, M);
        if (cert_screen_requested()) {
            if (M <= 8) {
                batch_cert_int4_tc_screen_kernel<false><<<I6_NCTA, 384, 0, stream>>>(
                    x_bf16, u_i4_q, u_i4_sc, u_i4_rt, u_i4_nv, max_lb_u32, tile_hi, M);
            } else if (M <= 16) {
                batch_cert_int4_tc_screen_kernel<true><<<I6_NCTA, 384, 0, stream>>>(
                    x_bf16, u_i4_q, u_i4_sc, u_i4_rt, u_i4_nv, max_lb_u32, tile_hi, M);
            } else {
                batch_cert_int4_tc_screen_m32_kernel<<<I6_NCTA, 384, 0, stream>>>(
                    x_bf16, u_i4_q, u_i4_sc, u_i4_rt, u_i4_nv, max_lb_u32, tile_hi, M);
            }
            batch_cert_tile_collect_kernel<<<dim3(48, M), 256, 0, stream>>>(tile_hi, max_lb_u32, cand_tiles, cand_cnt, M);
        }
        batch_cert_exact_bf16_tiles_stage1_kernel<<<dim3(CERT_EXACT_SPLITS, M), 256, 0, stream>>>(
            x_bf16, unembed_w, cand_tiles, cand_cnt, exact_part_vals, exact_part_ids, done_cnt, out_argmax, M);
    } else {
        for (int m0 = 0; m0 < M; m0 += 32) {
            int cm = (M - m0 < 32) ? (M - m0) : 32;
            launch_batch_certified_lm_head_argmax_i4(
                x_bf16 + (size_t)m0 * B_HIDDEN, unembed_w,
                u_i4_q, u_i4_sc, u_i4_rt, u_i4_nv,
                tile_scratch, max_lb, cand_tiles, cand_cnt,
                exact_part_vals, exact_part_ids, done_cnt, out_argmax + m0, cm, stream);
        }
    }
}

// ---------------------------------------------------------------------------
// R15: 1-CTA KV12S spill counter snapshot (replaces 16x cudaMemcpyAsync calls)
// ---------------------------------------------------------------------------
struct Kv12sSnapArgs {
    const int32_t* live[16];
    int32_t* snap[16];
};

__global__ void snap_kv12s_spill_cnt_all8_kernel(
    Kv12sSnapArgs args,
    int n_ptrs
) {
    int i = threadIdx.x;
    if (i < n_ptrs) {
        *args.snap[i] = *args.live[i];
    }
}

void launch_snap_kv12s_spill_cnt_all8(
    const int32_t* const live_ptrs[16],
    int32_t* const snap_ptrs[16],
    int n_ptrs,
    cudaStream_t stream
) {
    Kv12sSnapArgs args{};
    int n = (n_ptrs < 16) ? n_ptrs : 16;
    for (int i = 0; i < n; ++i) {
        args.live[i] = live_ptrs[i];
        args.snap[i] = snap_ptrs[i];
    }
    snap_kv12s_spill_cnt_all8_kernel<<<1, 32, 0, stream>>>(args, n);
}

// ---------------------------------------------------------------------------
// R16: DDTree + SConv4 Ancestor Recurrence + Staging-Buffer Tree Verification
//      (100% 0-ULP bitwise-identical to M=1 sequential along any root-to-m path!)
//
// Invariants formally proved in verification/smt/08_ddtree_sconv4_ancestor_soundness.smt2:
//   1. parent[0] = -1, 0 <= parent[m] < m (topological DAG acyclicity)
//   2. depth[0] = 0, depth[m] = depth[parent[m]] + 1 <= 7 (block_size=8 horizon)
//   3. anc_mask[0] = 1, anc_mask[m] = anc_mask[parent[m]] | (1u << m) (zero cross-branch leak)
//   4. SConv4 reads state_hist[parent[m]] (never mutates live state during verify)
//   5. Live KV & KV12S spill pools are strictly read-only during verify; tree K/V live in
//      per-visit staging buffers k_tree/v_tree [M, 8, 128] (3.0 MiB across 48 visits) and are
//      evaluated inside their true logical page split ((pos_base + depth[j]) >> 7) % num_splits.
// ---------------------------------------------------------------------------
struct TreeVerifyMeta {
    int8_t parent[16];     // parent[0] = -1, 0 <= parent[m] < m
    int8_t depth[16];      // depth[0] = 0, depth[m] = depth[parent[m]] + 1 <= 7
    uint16_t anc_mask[16]; // anc_mask[0] = 1, anc_mask[m] = anc_mask[parent[m]] | (1u << m)
};
static_assert(sizeof(TreeVerifyMeta) == 64, "TreeVerifyMeta must be 64 bytes");

struct TreeWinPath {
    int8_t nodes[8];       // win_path[0..L-1] (L <= 8, depth[win_path[a]] == a)
};

// 1. Tree-aware SConv4: reads h0,h1,h2 from state_hist[d_meta->parent[m]] (or live state when parent[m] < 0),
//    exact same FP32 operation order as batch_sconv4_causal_kernel, writes post-m state to state_hist[m],
//    NEVER mutates live `state` during verify!
//    R17: takes device pointer `d_meta` (loaded via __ldg, 0 B stack frame, CUDA Graph safe).
__global__ void batch_sconv4_tree_kernel(
    const __nv_bfloat16* __restrict__ cur,       // [M, C]
    const __nv_bfloat16* __restrict__ w_stat,    // [C, 4]
    const float* __restrict__ dyn_taps,          // [M, n_heads, 4] or nullptr
    const float* __restrict__ state,             // [C, 3] (READ-ONLY during tree verify!)
    float* __restrict__ state_hist,              // [M, 3, C] SoA (required)
    __nv_bfloat16* __restrict__ dst,             // [M, C]
    const TreeVerifyMeta* __restrict__ d_meta,   // [1] device meta (read via __ldg)
    int M, int C, int n_heads, float inv_sqrt_scale
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || state_hist == nullptr) return;

    float w0 = __bfloat162float(w_stat[c * 4 + 0]);
    float w1 = __bfloat162float(w_stat[c * 4 + 1]);
    float w2 = __bfloat162float(w_stat[c * 4 + 2]);
    float w3 = __bfloat162float(w_stat[c * 4 + 3]);

    float init_h0 = state[c * 3 + 0];
    float init_h1 = state[c * 3 + 1];
    float init_h2 = state[c * 3 + 2];
    int h = (n_heads > 1) ? (c / (C / n_heads)) : 0;

    int m_lim = (M < 16) ? M : 16;
    for (int m = 0; m < m_lim; ++m) {
        int par = (int)__ldg(&d_meta->parent[m]);
        float h0, h1, h2;
        if (par < 0) {
            h0 = init_h0;
            h1 = init_h1;
            h2 = init_h2;
        } else {
            const float* psh = state_hist + (size_t)par * 3 * C;
            h0 = psh[0 * C + c];
            h1 = psh[1 * C + c];
            h2 = psh[2 * C + c];
        }
        float x3 = __bfloat162float(cur[(size_t)m * C + c]);
        float y = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
        if (dyn_taps != nullptr) {
            const float* d = dyn_taps + ((size_t)m * n_heads + h) * 4;
            y += x3 * d[0] + h2 * d[1] + h1 * d[2] + h0 * d[3];
        }
        dst[(size_t)m * C + c] = __float2bfloat16((x3 + y) * inv_sqrt_scale);
        h0 = h1;
        h1 = h2;
        h2 = x3;
        float* sh = state_hist + (size_t)m * 3 * C;
        sh[0 * C + c] = h0;
        sh[1 * C + c] = h1;
        sh[2 * C + c] = h2;
    }
}

// 1b. R20.9d: Fused Tree SConv4 + BF16 round + FP32 residual add (eliminates wo_conv/moe_conv round-trip + 96 launches/step!)
__global__ void batch_sconv4_tree_residual_add_kernel(
    const __nv_bfloat16* __restrict__ cur,       // [M, C]
    const __nv_bfloat16* __restrict__ w_stat,    // [C, 4]
    const float* __restrict__ dyn_taps,          // [M, n_heads, 4] or nullptr
    const float* __restrict__ state,             // [C, 3] (READ-ONLY during tree verify!)
    float* __restrict__ state_hist,              // [M, 3, C] SoA (required)
    float* __restrict__ res_cur_f32,             // [M, C] FP32 residual target
    const TreeVerifyMeta* __restrict__ d_meta,   // [1] device meta (read via __ldg)
    int add_cur, int M, int C, int n_heads, float inv_sqrt_scale
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || state_hist == nullptr) return;

    float w0 = __bfloat162float(w_stat[c * 4 + 0]);
    float w1 = __bfloat162float(w_stat[c * 4 + 1]);
    float w2 = __bfloat162float(w_stat[c * 4 + 2]);
    float w3 = __bfloat162float(w_stat[c * 4 + 3]);

    float init_h0 = state[c * 3 + 0];
    float init_h1 = state[c * 3 + 1];
    float init_h2 = state[c * 3 + 2];
    int h = (n_heads > 1) ? (c / (C / n_heads)) : 0;

    int m_lim = (M < 16) ? M : 16;
    for (int m = 0; m < m_lim; ++m) {
        int par = (int)__ldg(&d_meta->parent[m]);
        float h0, h1, h2;
        if (par < 0) {
            h0 = init_h0;
            h1 = init_h1;
            h2 = init_h2;
        } else {
            const float* psh = state_hist + (size_t)par * 3 * C;
            h0 = psh[0 * C + c];
            h1 = psh[1 * C + c];
            h2 = psh[2 * C + c];
        }
        float x3 = __bfloat162float(cur[(size_t)m * C + c]);
        float y = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
        if (dyn_taps != nullptr) {
            const float* d = dyn_taps + ((size_t)m * n_heads + h) * 4;
            y += x3 * d[0] + h2 * d[1] + h1 * d[2] + h0 * d[3];
        }
        float out_bf16_f = __bfloat162float(__float2bfloat16((x3 + y) * inv_sqrt_scale));
        size_t off = (size_t)m * C + c;
        res_cur_f32[off] = add_cur ? (res_cur_f32[off] + out_bf16_f) : out_bf16_f;

        float* sh = state_hist + (size_t)m * 3 * C;
        sh[0 * C + c] = h1;
        sh[1 * C + c] = h2;
        sh[2 * C + c] = x3;
    }
}

// 2. Tree-aware QK/R L2-Clip: uses pos_base + d_meta->depth[m] instead of pos_base + m
//    R17: takes device pointer `d_meta` (loaded via __ldg, 0 B stack frame, CUDA Graph safe).
__global__ void batch_head_scale_l2_clip_tree_kernel(
    __nv_bfloat16* __restrict__ x,           // [M, n_heads, dim]
    const __nv_bfloat16* __restrict__ scale, // [n_heads, dim] or nullptr
    float threshold,
    const int32_t* __restrict__ d_pos_base,  // [1] device pos
    int apply_log_tau,
    const TreeVerifyMeta* __restrict__ d_meta, // [1] device meta (read via __ldg)
    int M, int n_heads, int dim
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_heads || m >= M || m >= 16) return;

    __nv_bfloat16* row = x + ((size_t)m * n_heads + h) * dim;
    const __nv_bfloat16* srow = scale ? (scale + h * dim) : nullptr;

    __shared__ float s_sq[4];
    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (srow) v *= __bfloat162float(srow[i]);
        sq = fmaf(v, v, sq);
    }
    sq = b_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();

    __shared__ float s_mult;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        float norm = sqrtf(tot);
        float clip_s = (norm > threshold) ? (threshold / norm) : 1.0f;
        float tau = 1.0f;
        if (apply_log_tau) {
            int pos = (*d_pos_base) + (int)__ldg(&d_meta->depth[m]);
            float ratio = ((float)(pos + 1)) / B_LOG_FLOOR;
            if (ratio > 1.0f) tau = 1.0f + B_LOG_ALPHA * logf(ratio);
        }
        s_mult = clip_s * tau;
    }
    __syncthreads();

    float mult = s_mult;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (srow) v *= __bfloat162float(srow[i]);
        row[i] = __float2bfloat16(v * mult);
    }
}

// 2b. R20.9d: Fused Tree Q + R L2-Clip (+ optional global log-tau scaling, saves 48 launches/step, 0-ULP exact!)
__global__ void batch_q_r_scale_l2_clip_tree_kernel(
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ q_scale,
    float q_threshold,
    __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ r_scale,
    float r_threshold,
    const int32_t* __restrict__ d_pos_base,
    int apply_log_tau,
    const TreeVerifyMeta* __restrict__ d_meta,
    int M, int n_heads, int q_dim, int r_dim
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_heads || m >= M || m >= 16) return;

    float tau = 1.0f;
    if (apply_log_tau) {
        int pos = (*d_pos_base) + (int)__ldg(&d_meta->depth[m]);
        float ratio = ((float)(pos + 1)) / B_LOG_FLOOR;
        if (ratio > 1.0f) tau = 1.0f + B_LOG_ALPHA * logf(ratio);
    }

    __nv_bfloat16* qrow = q + ((size_t)m * n_heads + h) * q_dim;
    const __nv_bfloat16* qsrow = q_scale ? (q_scale + h * q_dim) : nullptr;
    __shared__ float s_sq[4];
    float sq_q = 0.0f;
    for (int i = tid; i < q_dim; i += 128) {
        float v = __bfloat162float(qrow[i]);
        if (qsrow) v *= __bfloat162float(qsrow[i]);
        sq_q = fmaf(v, v, sq_q);
    }
    sq_q = b_warp_sum(sq_q);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq_q;

    if (tid < 32) {
        __nv_bfloat16* rrow = r + ((size_t)m * n_heads + h) * r_dim;
        const __nv_bfloat16* rsrow = r_scale ? (r_scale + h * r_dim) : nullptr;
        float sq_r = 0.0f;
        for (int i = tid; i < r_dim; i += 32) {
            float v = __bfloat162float(rrow[i]);
            if (rsrow) v *= __bfloat162float(rsrow[i]);
            sq_r = fmaf(v, v, sq_r);
        }
        sq_r = __shfl_sync(0xFFFFFFFFu, b_warp_sum(sq_r), 0);
        float rn = sqrtf(sq_r);
        float r_mult = ((rn > r_threshold) ? (r_threshold / rn) : 1.0f) * tau;
        for (int i = tid; i < r_dim; i += 32) {
            float v = __bfloat162float(rrow[i]);
            if (rsrow) v *= __bfloat162float(rsrow[i]);
            rrow[i] = __float2bfloat16(v * r_mult);
        }
    }
    __syncthreads();

    float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
    float qn = sqrtf(tot);
    float q_mult = ((qn > q_threshold) ? (q_threshold / qn) : 1.0f) * tau;
    for (int i = tid; i < q_dim; i += 128) {
        float v = __bfloat162float(qrow[i]);
        if (qsrow) v *= __bfloat162float(qsrow[i]);
        qrow[i] = __float2bfloat16(v * q_mult);
    }
}

// 3. Tree-aware Relative Bias: clamps active dist window to pos_base + d_meta->depth[m] + 1
//    R17: takes device pointer `d_meta` (loaded via __ldg, 0 B stack frame, CUDA Graph safe).
__global__ void batch_compute_rel_bias_tree_kernel(
    const __nv_bfloat16* __restrict__ r_cur,    // [M, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj, // [16, 1024]
    const __nv_bfloat16* __restrict__ sinks,    // [M, 24]
    const int32_t* __restrict__ d_pos_base,     // [1] device pos_base (nullable -> full 1025)
    float* __restrict__ rel_bias,               // [M, 24, 1025]
    const TreeVerifyMeta* __restrict__ d_meta,  // [1] device meta (read via __ldg)
    int M
) {
    int h = blockIdx.y;
    int m = blockIdx.z;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= B_Q_HEADS || m >= M || m >= 16 || d >= 1025) return;

    int max_dist = d_pos_base ? min((*d_pos_base) + (int)__ldg(&d_meta->depth[m]) + 1, 1025) : 1025;
    if (d >= max_dist && d != 1024) return;

    float sink_val = __bfloat162float(sinks[m * B_Q_HEADS + h]);
    size_t out_off = ((size_t)m * B_Q_HEADS + h) * 1025 + d;
    if (d == 1024) {
        rel_bias[out_off] = -sink_val;
        return;
    }
    float acc = 0.0f;
    const __nv_bfloat16* rh = r_cur + ((size_t)m * B_Q_HEADS + h) * B_D_REL;
    #pragma unroll
    for (int k = 0; k < B_D_REL; ++k) {
        acc = fmaf(__bfloat162float(rh[k]), __bfloat162float(rel_proj[k * B_REL_EXT + d]), acc);
    }
    rel_bias[out_off] = acc - sink_val;
}

// 4. Tree-aware Shared-KV BF16 Attention (SWA & Global) with Per-Visit Staging Buffer!
//    - Phase 1 reads prefix pos < pos_base strictly from live k_cache / v_cache (READ-ONLY).
//    - Phase 2 reads tree nodes j in [0, M) from staging k_tree / v_tree [M, 8, 128] strictly
//      inside their true logical page split ((pos_base + depth[j]) >> 7) % num_splits == split
//      when (anc_mask[m] >> j) & 1u, with dist = depth[m] - depth[j].
//    - Same MR_SUB=4 structure -> 0 B register spills & 0-ULP parity with M=1 sequential!
//    - R17: takes device pointer `d_meta` (loaded via __ldg, 0 B stack frame, CUDA Graph safe).
template <int MR_SUB>
__global__ void batch_causal_attn_tree_shared_kv_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_bias,           // [M, 24, 1025]
    const __nv_bfloat16* __restrict__ k_cache,    // live prefix KV (READ-ONLY)
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_tree,     // staging [M, 8, 128]
    const __nv_bfloat16* __restrict__ v_tree,     // staging [M, 8, 128]
    const int32_t* __restrict__ block_table,      // [max_pages] or nullptr
    const int32_t* __restrict__ d_pos_base,       // [1]
    int is_swa,
    int num_splits,
    const TreeVerifyMeta* __restrict__ d_meta,    // [1] device meta (read via __ldg)
    int M,
    float* __restrict__ partial_out,              // [M, 24, num_splits, 128]
    float* __restrict__ partial_m,                // [M, 24, num_splits]
    float* __restrict__ partial_l                 // [M, 24, num_splits]
) {
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = warp_id % 3;
    int m_base = (warp_id / 3) * MR_SUB;
    int qh = kvh * 3 + g;

    int m_lim = (M < 16) ? M : 16;
    float inv_sqrt_d = 1.0f / sqrtf((float)B_HEAD_DIM);
    int pos_base = *d_pos_base;
    int win_start = is_swa ? max(0, pos_base + 1 - 1024) : 0;
    int win_end = pos_base;
    int num_pages = (win_end + 127) >> 7;

    float q0[MR_SUB], q1[MR_SUB], q2[MR_SUB], q3[MR_SUB];
    float m_run[MR_SUB], l_run[MR_SUB];
    float o0[MR_SUB], o1[MR_SUB], o2[MR_SUB], o3[MR_SUB];
    int cur_pos[MR_SUB];
    int cur_depth[MR_SUB];
    uint16_t cur_anc[MR_SUB];
    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int m = m_base + t;
        m_run[t] = -INFINITY;
        l_run[t] = 0.0f;
        o0[t] = o1[t] = o2[t] = o3[t] = 0.0f;
        if (m < m_lim) {
            cur_depth[t] = (int)__ldg(&d_meta->depth[m]);
            cur_pos[t] = pos_base + cur_depth[t];
            cur_anc[t] = __ldg(&d_meta->anc_mask[m]);
            uint2 qp = *reinterpret_cast<const uint2*>(q + ((size_t)m * B_Q_HEADS + qh) * B_HEAD_DIM + lane * 4);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
            float2 qa = __bfloat1622float2(qb[0]);
            float2 qc = __bfloat1622float2(qb[1]);
            q0[t] = qa.x * inv_sqrt_d; q1[t] = qa.y * inv_sqrt_d;
            q2[t] = qc.x * inv_sqrt_d; q3[t] = qc.y * inv_sqrt_d;
        } else {
            cur_depth[t] = 0;
            cur_pos[t] = pos_base;
            cur_anc[t] = 0u;
            q0[t] = q1[t] = q2[t] = q3[t] = 0.0f;
        }
    }

    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];
    const uint64_t l2_pol = l2_policy_evict_first();

    // Phase 1: Live prefix pages (pos < pos_base) in exact ascending page/pos order
    for (int page = split; page < num_pages; page += num_splits) {
        int p_start = max(win_start, page << 7);
        int p_end = min(win_end, (page + 1) << 7);
        if (p_start >= p_end) continue;
        for (int t_base = p_start; t_base < p_end; t_base += 16) {
            int tile_len = min(16, p_end - t_base);
            int total_vec = tile_len * 16;
            for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
                bool is_v = idx >= total_vec;
                int idx2 = is_v ? (idx - total_vec) : idx;
                int ti = idx2 >> 4;
                int vi = idx2 & 15;
                int pos = t_base + ti;
                size_t slot;
                if (is_swa) {
                    slot = (size_t)(pos & B_SWA_MASK);
                } else if (block_table != nullptr) {
                    int phys_blk = block_table[pos >> 7];
                    slot = ((size_t)phys_blk << 7) | (size_t)(pos & 127);
                } else {
                    slot = (size_t)pos;
                }
                const __nv_bfloat16* base_ptr = (is_v ? v_cache : k_cache) + (slot * B_KV_HEADS + kvh) * B_HEAD_DIM;
                const uint4* src = reinterpret_cast<const uint4*>(base_ptr) + vi;
                uint4 val = is_swa ? __ldg(src) : ld_stream_evict_first_u4(src, l2_pol);
                if (is_v) s_v[ti][vi] = val;
                else s_k[ti][vi] = val;
            }
            __syncthreads();

            for (int ti = 0; ti < tile_len; ++ti) {
                int pos = t_base + ti;
                uint2 kp = reinterpret_cast<const uint2*>(s_k[ti])[lane];
                uint2 vp = reinterpret_cast<const uint2*>(s_v[ti])[lane];
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

                #pragma unroll
                for (int t = 0; t < MR_SUB; ++t) {
                    int m = m_base + t;
                    if (m < m_lim) {
                        int dist = cur_pos[t] - pos;
                        if (!is_swa || dist < 1024) {
                            int r_idx = (dist < 1024) ? dist : 1024;
                            float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                            float score = b_warp_allreduce(dot) + rel_bias[((size_t)m * B_Q_HEADS + qh) * 1025 + r_idx];

                            float new_m = fmaxf(m_run[t], score);
                            float exp_old = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - new_m);
                            float exp_cur = __expf(score - new_m);
                            o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                            o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                            o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                            o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                            l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                            m_run[t] = new_m;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // Phase 2: Staging tree nodes j in [0, m_lim) inside their true logical page split
    // R211: skip redundant SMEM load & sync on 7/8 splits that cannot own any tree node [pos_base..pos_base+7].
    int s0 = (pos_base >> 7) % num_splits;
    int s1 = ((pos_base + 7) >> 7) % num_splits;
    if (m_lim > 0 && (split == s0 || split == s1)) {
        int total_vec = m_lim * 16;
        for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
            bool is_v = idx >= total_vec;
            int idx2 = is_v ? (idx - total_vec) : idx;
            int ti = idx2 >> 4;
            int vi = idx2 & 15;
            const __nv_bfloat16* base_ptr = (is_v ? v_tree : k_tree) + ((size_t)ti * B_KV_HEADS + kvh) * B_HEAD_DIM;
            uint4 val = __ldg(reinterpret_cast<const uint4*>(base_ptr) + vi);
            if (is_v) s_v[ti][vi] = val;
            else s_k[ti][vi] = val;
        }
        __syncthreads();

        for (int j = 0; j < m_lim; ++j) {
            int dj = (int)__ldg(&d_meta->depth[j]);
            int pos_j = pos_base + dj;
            if (((pos_j >> 7) % num_splits) != split) continue;

            uint2 kp = reinterpret_cast<const uint2*>(s_k[j])[lane];
            uint2 vp = reinterpret_cast<const uint2*>(s_v[j])[lane];
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
            float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
            float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

            #pragma unroll
            for (int t = 0; t < MR_SUB; ++t) {
                int m = m_base + t;
                if (m < m_lim && (((cur_anc[t] >> j) & 1u) != 0u)) {
                    int dist = cur_depth[t] - dj;
                    if (!is_swa || dist < 1024) {
                        int r_idx = (dist < 1024) ? dist : 1024;
                        float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                        float score = b_warp_allreduce(dot) + rel_bias[((size_t)m * B_Q_HEADS + qh) * 1025 + r_idx];

                        float new_m = fmaxf(m_run[t], score);
                        float exp_old = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - new_m);
                        float exp_cur = __expf(score - new_m);
                        o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                        o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                        o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                        o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                        l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                        m_run[t] = new_m;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int m = m_base + t;
        if (m < m_lim) {
            size_t base = ((size_t)m * B_Q_HEADS + qh) * num_splits + split;
            float* dst = partial_out + base * B_HEAD_DIM + lane * 4;
            dst[0] = o0[t]; dst[1] = o1[t]; dst[2] = o2[t]; dst[3] = o3[t];
            if (lane == 0) {
                partial_m[base] = m_run[t];
                partial_l[base] = l_run[t];
            }
        }
    }
}

void launch_batch_causal_attn_tree_split_stage1(
    const __nv_bfloat16* q,
    const float* rel_bias,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const __nv_bfloat16* k_tree,
    const __nv_bfloat16* v_tree,
    const int32_t* block_table,
    const int32_t* d_pos_base,
    int is_swa,
    int num_splits,
    const TreeVerifyMeta* d_meta,
    int M,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    cudaStream_t stream
) {
    if (M <= 0 || num_splits <= 0) return;
    if (M <= 1) {
        batch_causal_attn_tree_shared_kv_stage1_kernel<1><<<dim3(8, num_splits), 96, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, k_tree, v_tree, block_table, d_pos_base,
            is_swa, num_splits, d_meta, M, partial_out, partial_m, partial_l);
    } else if (M <= 4) {
        batch_causal_attn_tree_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 96, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, k_tree, v_tree, block_table, d_pos_base,
            is_swa, num_splits, d_meta, M, partial_out, partial_m, partial_l);
    } else if (M <= 8) {
        batch_causal_attn_tree_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 192, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, k_tree, v_tree, block_table, d_pos_base,
            is_swa, num_splits, d_meta, M, partial_out, partial_m, partial_l);
    } else if (M <= 12) {
        batch_causal_attn_tree_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 288, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, k_tree, v_tree, block_table, d_pos_base,
            is_swa, num_splits, d_meta, M, partial_out, partial_m, partial_l);
    } else {
        batch_causal_attn_tree_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 384, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, k_tree, v_tree, block_table, d_pos_base,
            is_swa, num_splits, d_meta, M, partial_out, partial_m, partial_l);
    }
}

// 5. Tree-aware Shared-KV KV12S Global Attention with Per-Visit BF16 Staging Buffer!
//    - Phase 1 decodes live prefix pos < pos_base via kv12s_decode_head_warp_smem (0 spill mutation!).
//    - Phase 2 reads staging k_tree / v_tree [M, 8, 128] strictly inside their true logical page split.
//    - R17: takes device pointer `d_meta` (loaded via __ldg, 0 B stack frame, CUDA Graph safe).
template <int MR_SUB>
__global__ void batch_causal_attn_kv12s_tree_shared_kv_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_bias,           // [M, 24, 1025]
    const Kv12sHead* __restrict__ k_heads,
    const Kv12sSpill* __restrict__ k_spills,
    const Kv12sHead* __restrict__ v_heads,
    const Kv12sSpill* __restrict__ v_spills,
    const __nv_bfloat16* __restrict__ k_tree,     // staging [M, 8, 128]
    const __nv_bfloat16* __restrict__ v_tree,     // staging [M, 8, 128]
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ d_pos_base,
    int num_splits,
    const TreeVerifyMeta* __restrict__ d_meta,    // [1] device meta (read via __ldg)
    int M,
    float* __restrict__ partial_out,              // [M, 24, num_splits, 128]
    float* __restrict__ partial_m,                // [M, 24, num_splits]
    float* __restrict__ partial_l                 // [M, 24, num_splits]
) {
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = warp_id % 3;
    int m_base = (warp_id / 3) * MR_SUB;
    int qh = kvh * 3 + g;

    int m_lim = (M < 16) ? M : 16;
    float inv_sqrt_d = rsqrtf((float)B_HEAD_DIM);
    int pos_base = *d_pos_base;
    int win_end = pos_base;
    int num_pages = (win_end + 127) >> 7;

    float q0[MR_SUB], q1[MR_SUB], q2[MR_SUB], q3[MR_SUB];
    float m_run[MR_SUB], l_run[MR_SUB];
    float o0[MR_SUB], o1[MR_SUB], o2[MR_SUB], o3[MR_SUB];
    int cur_pos[MR_SUB];
    int cur_depth[MR_SUB];
    uint16_t cur_anc[MR_SUB];
    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int m = m_base + t;
        m_run[t] = -INFINITY;
        l_run[t] = 0.0f;
        o0[t] = o1[t] = o2[t] = o3[t] = 0.0f;
        if (m < m_lim) {
            cur_depth[t] = (int)__ldg(&d_meta->depth[m]);
            cur_pos[t] = pos_base + cur_depth[t];
            cur_anc[t] = __ldg(&d_meta->anc_mask[m]);
            uint2 qp = *reinterpret_cast<const uint2*>(q + ((size_t)m * B_Q_HEADS + qh) * B_HEAD_DIM + lane * 4);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
            float2 qa = __bfloat1622float2(qb[0]), qc = __bfloat1622float2(qb[1]);
            q0[t] = qa.x * inv_sqrt_d; q1[t] = qa.y * inv_sqrt_d;
            q2[t] = qc.x * inv_sqrt_d; q3[t] = qc.y * inv_sqrt_d;
        } else {
            cur_depth[t] = 0;
            cur_pos[t] = pos_base;
            cur_anc[t] = 0u;
            q0[t] = q1[t] = q2[t] = q3[t] = 0.0f;
        }
    }

    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];
    const uint64_t l2_pol = l2_policy_evict_first();

    // Phase 1: Live KV12S prefix pages (pos < pos_base)
    for (int page = split; page < num_pages; page += num_splits) {
        int p_start = page << 7;
        int p_end = min(win_end, (page + 1) << 7);
        for (int t_base = p_start; t_base < p_end; t_base += 16) {
            int tile_len = min(16, p_end - t_base);
            int subwarp_id = threadIdx.x >> 4;
            int lane16 = threadIdx.x & 15;
            int num_subwarps = blockDim.x >> 4;
            int total_heads = 2 * tile_len;
            for (int h_idx = subwarp_id; h_idx < total_heads; h_idx += num_subwarps) {
                bool is_v = h_idx >= tile_len;
                int ti = is_v ? (h_idx - tile_len) : h_idx;
                int pos = t_base + ti;
                size_t slot = block_table ? (((size_t)block_table[pos >> 7] << 7) | (size_t)(pos & 127)) : (size_t)pos;
                size_t head_idx = slot * B_KV_HEADS + kvh;
                uint4 dec = is_v
                    ? kv12s_load8_subwarp16_stream(v_heads, v_spills, head_idx, l2_pol)
                    : kv12s_load8_subwarp16_stream(k_heads, k_spills, head_idx, l2_pol);
                if (is_v) {
                    s_v[ti][lane16] = dec;
                } else {
                    s_k[ti][lane16] = dec;
                }
            }
            __syncthreads();

            for (int ti = 0; ti < tile_len; ++ti) {
                int pos = t_base + ti;
                uint2 kp = reinterpret_cast<const uint2*>(s_k[ti])[lane];
                uint2 vp = reinterpret_cast<const uint2*>(s_v[ti])[lane];
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

                #pragma unroll
                for (int t = 0; t < MR_SUB; ++t) {
                    int m = m_base + t;
                    if (m < m_lim) {
                        int dist = cur_pos[t] - pos;
                        int r_idx = (dist < 1024) ? dist : 1024;
                        float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                        float score = b_warp_allreduce(dot) + rel_bias[((size_t)m * B_Q_HEADS + qh) * 1025 + r_idx];

                        float new_m = fmaxf(m_run[t], score);
                        float exp_old = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - new_m);
                        float exp_cur = __expf(score - new_m);
                        o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                        o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                        o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                        o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                        l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                        m_run[t] = new_m;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Phase 2: Staging BF16 tree nodes j in [0, m_lim) inside their true logical page split
    // R211: skip redundant SMEM load & sync on splits that cannot own any tree node [pos_base..pos_base+7].
    int s0 = (pos_base >> 7) % num_splits;
    int s1 = ((pos_base + 7) >> 7) % num_splits;
    if (m_lim > 0 && (split == s0 || split == s1)) {
        int total_vec = m_lim * 16;
        for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
            bool is_v = idx >= total_vec;
            int idx2 = is_v ? (idx - total_vec) : idx;
            int ti = idx2 >> 4;
            int vi = idx2 & 15;
            const __nv_bfloat16* base_ptr = (is_v ? v_tree : k_tree) + ((size_t)ti * B_KV_HEADS + kvh) * B_HEAD_DIM;
            uint4 val = __ldg(reinterpret_cast<const uint4*>(base_ptr) + vi);
            if (is_v) s_v[ti][vi] = val;
            else s_k[ti][vi] = val;
        }
        __syncthreads();

        for (int j = 0; j < m_lim; ++j) {
            int dj = (int)__ldg(&d_meta->depth[j]);
            int pos_j = pos_base + dj;
            if (((pos_j >> 7) % num_splits) != split) continue;

            uint2 kp = reinterpret_cast<const uint2*>(s_k[j])[lane];
            uint2 vp = reinterpret_cast<const uint2*>(s_v[j])[lane];
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
            float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
            float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

            #pragma unroll
            for (int t = 0; t < MR_SUB; ++t) {
                int m = m_base + t;
                if (m < m_lim && (((cur_anc[t] >> j) & 1u) != 0u)) {
                    int dist = cur_depth[t] - dj;
                    int r_idx = (dist < 1024) ? dist : 1024;
                    float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                    float score = b_warp_allreduce(dot) + rel_bias[((size_t)m * B_Q_HEADS + qh) * 1025 + r_idx];

                    float new_m = fmaxf(m_run[t], score);
                    float exp_old = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - new_m);
                    float exp_cur = __expf(score - new_m);
                    o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                    o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                    o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                    o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                    l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                    m_run[t] = new_m;
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int m = m_base + t;
        if (m < m_lim) {
            size_t base = ((size_t)m * B_Q_HEADS + qh) * num_splits + split;
            float* dst = partial_out + base * B_HEAD_DIM + lane * 4;
            dst[0] = o0[t]; dst[1] = o1[t]; dst[2] = o2[t]; dst[3] = o3[t];
            if (lane == 0) {
                partial_m[base] = m_run[t];
                partial_l[base] = l_run[t];
            }
        }
    }
}

void launch_batch_causal_attn_kv12s_tree_stage1(
    const __nv_bfloat16* q,
    const float* rel_bias,
    const Kv12sHead* k_heads,
    const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads,
    const Kv12sSpill* v_spills,
    const __nv_bfloat16* k_tree,
    const __nv_bfloat16* v_tree,
    const int32_t* block_table,
    const int32_t* d_pos_base,
    int num_splits,
    const TreeVerifyMeta* d_meta,
    int M,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    cudaStream_t stream
) {
    if (M <= 0 || num_splits <= 0) return;
    if (M <= 1) {
        batch_causal_attn_kv12s_tree_shared_kv_stage1_kernel<1><<<dim3(8, num_splits), 96, 0, stream>>>(
            q, rel_bias, k_heads, k_spills, v_heads, v_spills, k_tree, v_tree,
            block_table, d_pos_base, num_splits, d_meta, M, partial_out, partial_m, partial_l);
    } else if (M <= 4) {
        batch_causal_attn_kv12s_tree_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 96, 0, stream>>>(
            q, rel_bias, k_heads, k_spills, v_heads, v_spills, k_tree, v_tree,
            block_table, d_pos_base, num_splits, d_meta, M, partial_out, partial_m, partial_l);
    } else if (M <= 8) {
        batch_causal_attn_kv12s_tree_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 192, 0, stream>>>(
            q, rel_bias, k_heads, k_spills, v_heads, v_spills, k_tree, v_tree,
            block_table, d_pos_base, num_splits, d_meta, M, partial_out, partial_m, partial_l);
    } else if (M <= 12) {
        batch_causal_attn_kv12s_tree_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 288, 0, stream>>>(
            q, rel_bias, k_heads, k_spills, v_heads, v_spills, k_tree, v_tree,
            block_table, d_pos_base, num_splits, d_meta, M, partial_out, partial_m, partial_l);
    } else {
        batch_causal_attn_kv12s_tree_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 384, 0, stream>>>(
            q, rel_bias, k_heads, k_spills, v_heads, v_spills, k_tree, v_tree,
            block_table, d_pos_base, num_splits, d_meta, M, partial_out, partial_m, partial_l);
    }
}

// 6. Commit ONLY winning path win_path[0..L-1] (L <= 8) from staging buffer into live BF16 KV cache
__global__ void commit_tree_win_path_kv_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_tree, // [M, 1024]
    const __nv_bfloat16* __restrict__ v_tree, // [M, 1024]
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,  // [max_pages] or nullptr for linear global
    const int32_t* __restrict__ d_pos_base,
    TreeWinPath win_path,
    int L,
    int is_swa
) {
    int a = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= L || a >= 8 || i >= B_KV_DIM) return;
    int src_node = (int)win_path.nodes[a];
    if (src_node < 0 || src_node >= 16) return;
    int pos = (*d_pos_base) + a;
    size_t dst_slot;
    if (is_swa) {
        dst_slot = (size_t)(pos & B_SWA_MASK);
    } else if (block_table != nullptr) {
        int phys_blk = block_table[pos >> 7];
        dst_slot = ((size_t)phys_blk << 7) | (size_t)(pos & 127);
    } else {
        dst_slot = (size_t)pos;
    }
    k_cache[dst_slot * B_KV_DIM + i] = k_tree[(size_t)src_node * B_KV_DIM + i];
    v_cache[dst_slot * B_KV_DIM + i] = v_tree[(size_t)src_node * B_KV_DIM + i];
}

void launch_commit_tree_win_path_kv_bf16(
    const __nv_bfloat16* k_tree,
    const __nv_bfloat16* v_tree,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    const int32_t* block_table,
    const int32_t* d_pos_base,
    TreeWinPath win_path,
    int L,
    int is_swa,
    cudaStream_t stream
) {
    if (L <= 0) return;
    int l_eff = (L < 8) ? L : 8;
    commit_tree_win_path_kv_bf16_kernel<<<dim3((B_KV_DIM + 255) / 256, l_eff), 256, 0, stream>>>(
        k_tree, v_tree, k_cache, v_cache, block_table, d_pos_base, win_path, l_eff, is_swa);
}

// 7. Commit ONLY winning path win_path[0..L-1] (L <= 8) from BF16 staging into live KV12S global cache
//    Grid: (8 KV heads, L), Block: 64 (warp 0 packs K, warp 1 packs V via kv12s_pack4_warp)
__global__ void commit_tree_win_path_kv12s_kernel(
    const __nv_bfloat16* __restrict__ k_tree, // [M, 8, 128]
    const __nv_bfloat16* __restrict__ v_tree, // [M, 8, 128]
    Kv12sHead* __restrict__ k_heads,
    Kv12sSpill* __restrict__ k_spill_pool,
    int32_t* __restrict__ k_spill_cnt,
    int32_t* __restrict__ k_spill_overflow,
    Kv12sHead* __restrict__ v_heads,
    Kv12sSpill* __restrict__ v_spill_pool,
    int32_t* __restrict__ v_spill_cnt,
    int32_t* __restrict__ v_spill_overflow,
    int max_spill_slots,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ d_pos_base,
    TreeWinPath win_path,
    int L
) {
    int kvh = blockIdx.x;
    int a = blockIdx.y;
    if (a >= L || a >= 8) return;
    int src_node = (int)win_path.nodes[a];
    if (src_node < 0 || src_node >= 16) return;
    int is_v = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int pos = (*d_pos_base) + a;
    size_t slot = block_table ? (((size_t)block_table[pos >> 7] << 7) | (size_t)(pos & 127)) : (size_t)pos;
    size_t head_idx = slot * B_KV_HEADS + kvh;

    const __nv_bfloat16* src = (is_v ? v_tree : k_tree) + ((size_t)src_node * B_KV_HEADS + kvh) * B_HEAD_DIM;
    uint2 bits = *reinterpret_cast<const uint2*>(src + lane * 4);
    if (is_v) kv12s_pack4_warp(bits, v_heads[head_idx], v_spill_pool, v_spill_cnt, v_spill_overflow, max_spill_slots);
    else kv12s_pack4_warp(bits, k_heads[head_idx], k_spill_pool, k_spill_cnt, k_spill_overflow, max_spill_slots);
}

void launch_commit_tree_win_path_kv12s(
    const __nv_bfloat16* k_tree,
    const __nv_bfloat16* v_tree,
    Kv12sHead* k_heads,
    Kv12sSpill* k_spill_pool,
    int32_t* k_spill_cnt,
    int32_t* k_spill_overflow,
    Kv12sHead* v_heads,
    Kv12sSpill* v_spill_pool,
    int32_t* v_spill_cnt,
    int32_t* v_spill_overflow,
    int max_spill_slots,
    const int32_t* block_table,
    const int32_t* d_pos_base,
    TreeWinPath win_path,
    int L,
    cudaStream_t stream
) {
    if (L <= 0) return;
    int l_eff = (L < 8) ? L : 8;
    commit_tree_win_path_kv12s_kernel<<<dim3(8, l_eff), 64, 0, stream>>>(
        k_tree, v_tree, k_heads, k_spill_pool, k_spill_cnt, k_spill_overflow,
        v_heads, v_spill_pool, v_spill_cnt, v_spill_overflow,
        max_spill_slots, block_table, d_pos_base, win_path, l_eff);
}

// 8. Compact target feature taps d_t_feats[4, win_path[a], 2304] -> d_t_feats_compact[4, L, 2304]
__global__ void compact_t_feats_tree_kernel(
    const float* __restrict__ t_feats_src, // [4, M, 2304]
    float* __restrict__ t_feats_dst,       // [4, L, 2304]
    TreeWinPath win_path,
    int M,
    int L
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int a = blockIdx.y;
    int tap = blockIdx.z;
    if (i >= B_HIDDEN || a >= L || a >= 8 || tap >= 4) return;
    int src_node = (int)win_path.nodes[a];
    if (src_node < 0 || src_node >= M) return;
    t_feats_dst[((size_t)tap * L + a) * B_HIDDEN + i] =
        t_feats_src[((size_t)tap * M + src_node) * B_HIDDEN + i];
}

void launch_compact_t_feats_tree(
    const float* t_feats_src,
    float* t_feats_dst,
    TreeWinPath win_path,
    int M,
    int L,
    cudaStream_t stream
) {
    if (L <= 0 || M <= 0) return;
    int l_eff = (L < 8) ? L : 8;
    compact_t_feats_tree_kernel<<<dim3((B_HIDDEN + 255) / 256, l_eff, 4), 256, 0, stream>>>(
        t_feats_src, t_feats_dst, win_path, M, l_eff);
}

// ---------------------------------------------------------------------------
// Fidelity Microscope: Exact Softcapped Log-Softmax at Target Token IDs
//   Uses exact FP32 logit softcapping (30 * tanh(x / 30)) + 2-pass online max/sumexp.
// ---------------------------------------------------------------------------
__global__ void log_softmax_softcap_targets_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ target_ids,
    float* __restrict__ out_lp,
    int B,
    int V
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* row = logits + (size_t)b * V;
    const float cap = 30.0f;
    const float inv_cap = 1.0f / 30.0f;

    __shared__ float s_red[8];
    float local_max = -INFINITY;
    for (int v = tid; v < V; v += blockDim.x) {
        float sc = cap * tanhf(row[v] * inv_cap);
        local_max = fmaxf(local_max, sc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    if (lane == 0) s_red[wid] = local_max;
    __syncthreads();
    __shared__ float s_max;
    if (tid == 0) {
        float m = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_red[w]);
        s_max = m;
    }
    __syncthreads();
    float m_max = s_max;

    float local_sum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        float sc = cap * tanhf(row[v] * inv_cap);
        local_sum += expf(sc - m_max);
    }
    local_sum = b_warp_sum(local_sum);
    if (lane == 0) s_red[wid] = local_sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        int tgt = target_ids[b];
        if (tgt >= 0 && tgt < V) {
            float sc_t = cap * tanhf(row[tgt] * inv_cap);
            out_lp[b] = sc_t - m_max - logf(tot);
        } else {
            out_lp[b] = 0.0f;
        }
    }
}

void launch_log_softmax_softcap_targets(
    const float* logits,
    const int32_t* target_ids,
    float* out_lp,
    int B,
    int V,
    cudaStream_t stream
) {
    if (B <= 0 || V <= 0) return;
    log_softmax_softcap_targets_kernel<<<B, 256, 0, stream>>>(logits, target_ids, out_lp, B, V);
}

// ===========================================================================
// Phase B: Multi-Sequence Heterogeneous Continuous-Batching Kernels (B <= 16)
//   Each item `b in [0..B)` owns its own `seq_slot = d_seq_slots[b]`,
//   `cur_pos = d_seq_pos[b]`, SWA-2048 ring, SConv4 state, and paged block table!
//   Every sequence uses the EXACT solo M=1 global split count (6/24/48) so
//   heterogeneous-length mixed-LoRA batches achieve bit-exact parity vs solo M=1.
// ===========================================================================
__global__ void multiseq_sconv4_step_kernel(
    const __nv_bfloat16* __restrict__ cur,       // [B, C]
    const __nv_bfloat16* __restrict__ w_stat,    // [C, 4]
    const float* __restrict__ dyn_taps,          // [B, n_heads, 4] or nullptr
    float* __restrict__ st_base,                 // [max_seqs, st_seq_stride]
    size_t st_seq_stride,
    size_t ch_off,                               // channel offset (in floats) inside visit state
    const int32_t* __restrict__ d_seq_slots,     // [B]
    __nv_bfloat16* __restrict__ dst,             // [B, C]
    int B, int C, int n_heads, float inv_sqrt_scale
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;

    int seq = d_seq_slots[b];
    float* state = st_base + (size_t)seq * st_seq_stride + ch_off;

    float w0 = __bfloat162float(w_stat[c * 4 + 0]);
    float w1 = __bfloat162float(w_stat[c * 4 + 1]);
    float w2 = __bfloat162float(w_stat[c * 4 + 2]);
    float w3 = __bfloat162float(w_stat[c * 4 + 3]);

    float h0 = state[c * 3 + 0];
    float h1 = state[c * 3 + 1];
    float h2 = state[c * 3 + 2];
    int h = (n_heads > 1) ? (c / (C / n_heads)) : 0;

    float x3 = __bfloat162float(cur[(size_t)b * C + c]);
    float y = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
    if (dyn_taps != nullptr) {
        const float* d = dyn_taps + ((size_t)b * n_heads + h) * 4;
        y += x3 * d[0] + h2 * d[1] + h1 * d[2] + h0 * d[3];
    }
    dst[(size_t)b * C + c] = __float2bfloat16((x3 + y) * inv_sqrt_scale);
    state[c * 3 + 0] = h1;
    state[c * 3 + 1] = h2;
    state[c * 3 + 2] = x3;
}

__global__ void multiseq_sconv4_residual_add_kernel(
    const __nv_bfloat16* __restrict__ cur,       // [B, C]
    const __nv_bfloat16* __restrict__ w_stat,    // [C, 4]
    const float* __restrict__ dyn_taps,          // [B, n_heads, 4] or nullptr
    float* __restrict__ st_base,                 // [max_seqs, st_seq_stride]
    size_t st_seq_stride,
    size_t ch_off,
    const int32_t* __restrict__ d_seq_slots,     // [B]
    float* __restrict__ res_cur_f32,             // [B, C]
    int add_a,
    int B, int C, int n_heads, float inv_sqrt_scale
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;

    int seq = d_seq_slots[b];
    float* state = st_base + (size_t)seq * st_seq_stride + ch_off;

    float w0 = __bfloat162float(w_stat[c * 4 + 0]);
    float w1 = __bfloat162float(w_stat[c * 4 + 1]);
    float w2 = __bfloat162float(w_stat[c * 4 + 2]);
    float w3 = __bfloat162float(w_stat[c * 4 + 3]);

    float h0 = state[c * 3 + 0];
    float h1 = state[c * 3 + 1];
    float h2 = state[c * 3 + 2];
    int h = (n_heads > 1) ? (c / (C / n_heads)) : 0;

    size_t idx = (size_t)b * C + c;
    float x3 = __bfloat162float(cur[idx]);
    float y = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
    if (dyn_taps != nullptr) {
        const float* d = dyn_taps + ((size_t)b * n_heads + h) * 4;
        y += x3 * d[0] + h2 * d[1] + h1 * d[2] + h0 * d[3];
    }
    float out_bf16_f = __bfloat162float(__float2bfloat16((x3 + y) * inv_sqrt_scale));
    res_cur_f32[idx] = add_a ? (res_cur_f32[idx] + out_bf16_f) : out_bf16_f;
    state[c * 3 + 0] = h1;
    state[c * 3 + 1] = h2;
    state[c * 3 + 2] = x3;
}

__global__ void multiseq_head_scale_l2_clip_kernel(
    __nv_bfloat16* __restrict__ x,           // [B, n_heads, dim]
    const __nv_bfloat16* __restrict__ scale, // [n_heads, dim] or nullptr
    float threshold,
    const int32_t* __restrict__ d_seq_pos,   // [B]
    int apply_log_tau,
    int B, int n_heads, int dim
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_heads || b >= B) return;

    __nv_bfloat16* row = x + ((size_t)b * n_heads + h) * dim;
    const __nv_bfloat16* srow = scale ? (scale + h * dim) : nullptr;

    __shared__ float s_sq[4];
    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (srow) v *= __bfloat162float(srow[i]);
        sq = fmaf(v, v, sq);
    }
    sq = b_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();

    __shared__ float s_mult;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        float norm = sqrtf(tot);
        float clip_s = (norm > threshold) ? (threshold / norm) : 1.0f;
        float tau = 1.0f;
        if (apply_log_tau) {
            int pos = d_seq_pos[b];
            float ratio = ((float)(pos + 1)) / B_LOG_FLOOR;
            if (ratio > 1.0f) tau = 1.0f + B_LOG_ALPHA * logf(ratio);
        }
        s_mult = clip_s * tau;
    }
    __syncthreads();

    float mult = s_mult;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (srow) v *= __bfloat162float(srow[i]);
        row[i] = __float2bfloat16(v * mult);
    }
}

__global__ void multiseq_compute_rel_bias_kernel(
    const __nv_bfloat16* __restrict__ r_cur,    // [B, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj, // [16, 1024]
    const __nv_bfloat16* __restrict__ sinks,    // [B, 24]
    const int32_t* __restrict__ d_seq_pos,      // [B]
    float* __restrict__ rel_bias,               // [B, 24, 1025]
    int B
) {
    int h = blockIdx.y;
    int b = blockIdx.z;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= B_Q_HEADS || b >= B || d >= 1025) return;

    int max_dist = min(d_seq_pos[b] + 1, 1025);
    if (d >= max_dist && d != 1024) return;

    float sink_val = __bfloat162float(sinks[b * B_Q_HEADS + h]);
    size_t out_off = ((size_t)b * B_Q_HEADS + h) * 1025 + d;
    if (d == 1024) {
        rel_bias[out_off] = -sink_val;
        return;
    }
    float acc = 0.0f;
    const __nv_bfloat16* rh = r_cur + ((size_t)b * B_Q_HEADS + h) * B_D_REL;
    #pragma unroll
    for (int k = 0; k < B_D_REL; ++k) {
        acc = fmaf(__bfloat162float(rh[k]), __bfloat162float(rel_proj[k * B_REL_EXT + d]), acc);
    }
    rel_bias[out_off] = acc - sink_val;
}

// R235a: Bit-exact 1-CTA-per-(tok, h) rel_bias kernel (9x fewer CTAs, r_cur preloaded once in regs).
__global__ void multiseq_compute_rel_bias_fast_kernel(
    const __nv_bfloat16* __restrict__ r_cur,    // [B, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj, // [16, 1024]
    const __nv_bfloat16* __restrict__ sinks,    // [B, 24]
    const int32_t* __restrict__ d_seq_pos,      // [B]
    float* __restrict__ rel_bias,               // [B, 24, 1025]
    int B
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    if (h >= B_Q_HEADS || b >= B) return;

    int max_dist = min(d_seq_pos[b] + 1, 1025);
    float sink_val = __bfloat162float(__ldg(sinks + (size_t)b * B_Q_HEADS + h));
    float* out_row = rel_bias + ((size_t)b * B_Q_HEADS + h) * 1025;
    if (tid == 0) out_row[1024] = -sink_val;

    const uint4* rp = reinterpret_cast<const uint4*>(r_cur + ((size_t)b * B_Q_HEADS + h) * B_D_REL);
    uint4 r0 = __ldg(rp + 0);
    uint4 r1 = __ldg(rp + 1);
    const __nv_bfloat16* rb0 = reinterpret_cast<const __nv_bfloat16*>(&r0);
    const __nv_bfloat16* rb1 = reinterpret_cast<const __nv_bfloat16*>(&r1);
    float rf[B_D_REL];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        rf[k]     = __bfloat162float(rb0[k]);
        rf[k + 8] = __bfloat162float(rb1[k]);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < B_D_REL; ++k) {
        float rv = rf[k];
        const __nv_bfloat16* row = rel_proj + (size_t)k * B_REL_EXT + tid;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = tid + c * 256;
            if (d < max_dist) {
                acc[c] = fmaf(rv, __bfloat162float(__ldg(row + c * 256)), acc[c]);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = tid + c * 256;
        if (d < max_dist) out_row[d] = acc[c] - sink_val;
    }
}

__global__ void multiseq_write_kv_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_cur,          // [B, 1024]
    const __nv_bfloat16* __restrict__ v_cur,          // [B, 1024]
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_seq_block_tables,   // [max_seqs, max_global_pages]
    int max_global_pages,
    size_t swa_seq_stride,                            // RT_SWA_RING * RT_KV_DIM (elements)
    const int32_t* __restrict__ d_seq_slots,          // [B]
    const int32_t* __restrict__ d_seq_pos,            // [B]
    int is_swa,
    int B
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || i >= B_KV_DIM) return;
    int seq = d_seq_slots[b];
    int pos = d_seq_pos[b];
    size_t dst_slot;
    if (is_swa) {
        dst_slot = (size_t)seq * swa_seq_stride / B_KV_DIM + (size_t)(pos & B_SWA_MASK);
    } else {
        const int32_t* bt = d_seq_block_tables + (size_t)seq * max_global_pages;
        int phys_blk = bt[pos >> 7];
        dst_slot = ((size_t)phys_blk << 7) | (size_t)(pos & 127);
    }
    k_cache[dst_slot * B_KV_DIM + i] = k_cur[(size_t)b * B_KV_DIM + i];
    v_cache[dst_slot * B_KV_DIM + i] = v_cur[(size_t)b * B_KV_DIM + i];
}

__global__ void multiseq_write_kv12s_kernel(
    const __nv_bfloat16* __restrict__ k_cur,          // [B, 8, 128]
    const __nv_bfloat16* __restrict__ v_cur,          // [B, 8, 128]
    Kv12sHead* __restrict__ k_heads,
    Kv12sSpill* __restrict__ k_spill_pool,
    int32_t* __restrict__ k_spill_cnt,
    int32_t* __restrict__ k_spill_overflow,
    Kv12sHead* __restrict__ v_heads,
    Kv12sSpill* __restrict__ v_spill_pool,
    int32_t* __restrict__ v_spill_cnt,
    int32_t* __restrict__ v_spill_overflow,
    int max_spill_slots,
    const int32_t* __restrict__ d_seq_block_tables,
    int max_global_pages,
    const int32_t* __restrict__ d_seq_slots,
    const int32_t* __restrict__ d_seq_pos,
    int B
) {
    int kvh = blockIdx.x;
    int b = blockIdx.y;
    if (b >= B) return;
    int is_v = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int seq = d_seq_slots[b];
    int pos = d_seq_pos[b];
    const int32_t* bt = d_seq_block_tables + (size_t)seq * max_global_pages;
    size_t slot = ((size_t)bt[pos >> 7] << 7) | (size_t)(pos & 127);
    size_t head_idx = slot * B_KV_HEADS + kvh;

    const __nv_bfloat16* src = (is_v ? v_cur : k_cur) + ((size_t)b * B_KV_HEADS + kvh) * B_HEAD_DIM;
    uint2 bits = *reinterpret_cast<const uint2*>(src + lane * 4);
    if (is_v) kv12s_pack4_warp(bits, v_heads[head_idx], v_spill_pool, v_spill_cnt, v_spill_overflow, max_spill_slots);
    else kv12s_pack4_warp(bits, k_heads[head_idx], k_spill_pool, k_spill_cnt, k_spill_overflow, max_spill_slots);
}

__device__ __forceinline__ int multiseq_splits_for_pos(int pos, int is_swa) {
    if (is_swa) return 8;
    return (pos < 1024) ? 6 : ((pos < 16384) ? 24 : 48);
}

// r258 (Apache-2.0, chafreaky/spark-plug@4d9ee1bf): varlen C4/SWA split-K overrides.
// Default C4_SPLITS=6, SWA_SPLITS=3 (=0 kill-switch restores legacy split counts).
int inkling_varlen_c4_splits_override(int B, int pos, int default_splits) {
    static const int ov = []() {
        const char* e = getenv("INKLING_VARLEN_C4_SPLITS");
        if (!e || !e[0]) return 6;
        int v = atoi(e);
        if (v <= 0) return 0;
        return (v < 1) ? 1 : ((v > 48) ? 48 : v);
    }();
    if (ov > 0 && B >= 2 && B <= 4 && pos >= 1024) return ov;
    return default_splits;
}

int inkling_varlen_swa_splits_override(int B, int default_splits) {
    static const int ov = []() {
        const char* e = getenv("INKLING_VARLEN_SWA_SPLITS");
        if (!e || !e[0]) return 3;
        int v = atoi(e);
        if (v <= 0) return 0;
        return (v < 1) ? 1 : ((v > 16) ? 16 : v);
    }();
    if (ov > 0 && B >= 2 && B <= 4) return ov;
    return default_splits;
}

// R227: Bit-exact on-the-fly relative bias (eliminates 48 x 75 MB/step rel_bias DRAM writes in C4/C8!).
__device__ __forceinline__ float b_eval_rel_bias(
    const float* __restrict__ rel_bias,
    const __nv_bfloat16* __restrict__ r_cur,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const __nv_bfloat16* __restrict__ sinks,
    int tok, int qh, int dist
) {
    if (rel_bias) {
        int r_idx = (dist < 1024) ? dist : 1024;
        return rel_bias[((size_t)tok * B_Q_HEADS + qh) * 1025 + r_idx];
    }
    float neg_sink = -__bfloat162float(__ldg(sinks + (size_t)tok * B_Q_HEADS + qh));
    if (dist >= 1024) return neg_sink;
    const __nv_bfloat16* rh = r_cur + ((size_t)tok * B_Q_HEADS + qh) * B_D_REL;
    const __nv_bfloat16* pt = rel_proj_t + (size_t)dist * B_D_REL;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < B_D_REL; ++k) {
        acc = fmaf(__bfloat162float(__ldg(rh + k)), __bfloat162float(__ldg(pt + k)), acc);
    }
    return acc + neg_sink;
}

__global__ __launch_bounds__(96, 4) void multiseq_attn_bf16_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,              // [B, 24, 128]
    const float* __restrict__ rel_bias,               // [B, 24, 1025] or nullptr (on-the-fly)
    const __nv_bfloat16* __restrict__ r_cur,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const __nv_bfloat16* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_seq_block_tables,
    int max_global_pages,
    size_t swa_seq_stride,
    const int32_t* __restrict__ d_seq_slots,
    const int32_t* __restrict__ d_seq_pos,
    int is_swa,
    int max_splits,
    int B,
    float* __restrict__ partial_out,                  // [B, 24, max_splits, 128]
    float* __restrict__ partial_m,
    float* __restrict__ partial_l
) {
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    int b = blockIdx.z;
    if (b >= B) return;
    int warp_id = threadIdx.x >> 5; // 0..2 (3 GQA Q-heads per KV head)
    int lane = threadIdx.x & 31;
    int qh = kvh * 3 + warp_id;

    int cur_pos = d_seq_pos[b];
    int seq = d_seq_slots[b];
    int seq_splits = multiseq_splits_for_pos(cur_pos, is_swa);
    if (seq_splits > max_splits) seq_splits = max_splits;
    size_t base = ((size_t)b * B_Q_HEADS + qh) * max_splits + split;
    if (split >= seq_splits) {
        if (lane == 0) {
            partial_m[base] = -INFINITY;
            partial_l[base] = 0.0f;
        }
        return;
    }

    int win_start = is_swa ? max(0, cur_pos + 1 - B_SWA_WIN) : 0;
    int win_end = cur_pos + 1;
    int num_pages = (win_end + 127) >> 7;
    int first_page = win_start >> 7;
    int p0 = first_page + ((split - (first_page % seq_splits) + seq_splits) % seq_splits);

    float inv_sqrt_d = rsqrtf((float)B_HEAD_DIM);
    uint2 qp = *reinterpret_cast<const uint2*>(q + ((size_t)b * B_Q_HEADS + qh) * B_HEAD_DIM + lane * 4);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
    float2 qa = __bfloat1622float2(qb[0]);
    float2 qc = __bfloat1622float2(qb[1]);
    float q0 = qa.x * inv_sqrt_d;
    float q1 = qa.y * inv_sqrt_d;
    float q2 = qc.x * inv_sqrt_d;
    float q3 = qc.y * inv_sqrt_d;

    const int32_t* bt = is_swa ? nullptr : (d_seq_block_tables + (size_t)seq * max_global_pages);
    size_t swa_base_slot = is_swa ? ((size_t)seq * swa_seq_stride / B_KV_DIM) : 0;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];
    const uint64_t l2_pol = l2_policy_evict_first();

    // Fixed 128-token page-strided splits + 32-lane warp allreduce: 0-ULP exact match to batch_causal_attn_split_stage1!
    for (int page = p0; page < num_pages; page += seq_splits) {
        int p_start = max(win_start, page << 7);
        int p_end = min(win_end, (page + 1) << 7);
        if (p_start >= p_end) continue;
        for (int t_base = p_start; t_base < p_end; t_base += 16) {
            int tile_len = min(16, p_end - t_base);
            int total_vec = tile_len * 16; // 16 uint4s = 128 BF16 per KV row
            for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
                bool is_v = idx >= total_vec;
                int idx2 = is_v ? (idx - total_vec) : idx;
                int ti = idx2 >> 4;
                int vi = idx2 & 15;
                int pos = t_base + ti;
                size_t slot = is_swa
                    ? (swa_base_slot + (size_t)(pos & B_SWA_MASK))
                    : (((size_t)bt[pos >> 7] << 7) | (size_t)(pos & 127));
                const __nv_bfloat16* base_ptr = (is_v ? v_cache : k_cache) + (slot * B_KV_HEADS + kvh) * B_HEAD_DIM;
                const uint4* src = reinterpret_cast<const uint4*>(base_ptr) + vi;
                uint4 val = is_swa ? __ldg(src) : ld_stream_evict_first_u4(src, l2_pol);
                if (is_v) s_v[ti][vi] = val;
                else s_k[ti][vi] = val;
            }
            __syncthreads();

            for (int ti = 0; ti < tile_len; ++ti) {
                int pos = t_base + ti;
                int dist = cur_pos - pos;
                if (!is_swa || dist < 1024) {
                    int r_idx = (dist < 1024) ? dist : 1024;
                    uint2 kp = reinterpret_cast<const uint2*>(s_k[ti])[lane];
                    uint2 vp = reinterpret_cast<const uint2*>(s_v[ti])[lane];
                    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                    float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                    float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

                    float dot = fmaf(q0, ka.x, fmaf(q1, ka.y, fmaf(q2, kc.x, q3 * kc.y)));
                    float score = b_warp_allreduce(dot) + b_eval_rel_bias(rel_bias, r_cur, rel_proj_t, sinks, b, qh, dist);

                    float new_m = fmaxf(m_run, score);
                    float exp_old = (m_run == -INFINITY) ? 0.0f : __expf(m_run - new_m);
                    float exp_cur = __expf(score - new_m);
                    o0 = fmaf(o0, exp_old, exp_cur * va.x);
                    o1 = fmaf(o1, exp_old, exp_cur * va.y);
                    o2 = fmaf(o2, exp_old, exp_cur * vc.x);
                    o3 = fmaf(o3, exp_old, exp_cur * vc.y);
                    l_run = fmaf(l_run, exp_old, exp_cur);
                    m_run = new_m;
                }
            }
            __syncthreads();
        }
    }

    float* dst = partial_out + base * B_HEAD_DIM + lane * 4;
    dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
    if (lane == 0) {
        partial_m[base] = m_run;
        partial_l[base] = l_run;
    }
}

template <bool PIPE_KV12S = false>
__global__ __launch_bounds__(256, 2) void multiseq_attn_kv12s_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,              // [B, 24, 128]
    const float* __restrict__ rel_bias,               // [B, 24, 1025] or nullptr (on-the-fly)
    const __nv_bfloat16* __restrict__ r_cur,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const __nv_bfloat16* __restrict__ sinks,
    const Kv12sHead* __restrict__ k_heads,
    const Kv12sSpill* __restrict__ k_spills,
    const Kv12sHead* __restrict__ v_heads,
    const Kv12sSpill* __restrict__ v_spills,
    const int32_t* __restrict__ d_seq_block_tables,
    int max_global_pages,
    const int32_t* __restrict__ d_seq_slots,
    const int32_t* __restrict__ d_seq_pos,
    int max_splits,
    int B,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l
) {
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    int b = blockIdx.z;
    if (b >= B) return;
    int warp_id = threadIdx.x >> 5; // 0..2 compute 3 GQA Q-heads; 3..7 assist cooperative KV12S decode
    int lane = threadIdx.x & 31;
    int subwarp_id = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int qh = kvh * 3 + warp_id;

    int cur_pos = d_seq_pos[b];
    int seq = d_seq_slots[b];
    int seq_splits = multiseq_splits_for_pos(cur_pos, 0);
    if (seq_splits > max_splits) seq_splits = max_splits;
    size_t base = ((size_t)b * B_Q_HEADS + qh) * max_splits + split;
    if (split >= seq_splits) {
        if (warp_id < 3 && lane == 0) {
            partial_m[base] = -INFINITY;
            partial_l[base] = 0.0f;
        }
        return;
    }

    int win_end = cur_pos + 1;
    int num_pages = (win_end + 127) >> 7;
    int p0 = split;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (warp_id < 3) {
        float inv_sqrt_d = rsqrtf((float)B_HEAD_DIM);
        uint2 qp = *reinterpret_cast<const uint2*>(q + ((size_t)b * B_Q_HEADS + qh) * B_HEAD_DIM + lane * 4);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
        float2 qa = __bfloat1622float2(qb[0]);
        float2 qc = __bfloat1622float2(qb[1]);
        q0 = qa.x * inv_sqrt_d;
        q1 = qa.y * inv_sqrt_d;
        q2 = qc.x * inv_sqrt_d;
        q3 = qc.y * inv_sqrt_d;
    }

    const int32_t* bt = d_seq_block_tables + (size_t)seq * max_global_pages;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];
    const uint64_t l2_pol = l2_policy_evict_first();
    const int num_subwarps = blockDim.x >> 4; // 16 half-warps -> 2 rounds for 32 K+V heads

    // Fixed 128-token page-strided splits + 32-lane warp allreduce: 0-ULP exact match to batch_causal_attn_kv12s_stage1!
    auto compute_greedy_tile = [&](int t_base, int tile_len) {
        if (warp_id < 3) {
            for (int ti = 0; ti < tile_len; ++ti) {
                int pos = t_base + ti;
                int dist = cur_pos - pos;
                uint2 kp = reinterpret_cast<const uint2*>(s_k[ti])[lane];
                uint2 vp = reinterpret_cast<const uint2*>(s_v[ti])[lane];
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

                float dot = fmaf(q0, ka.x, fmaf(q1, ka.y, fmaf(q2, kc.x, q3 * kc.y)));
                float score = b_warp_allreduce(dot) + b_eval_rel_bias(rel_bias, r_cur, rel_proj_t, sinks, b, qh, dist);

                float new_m = fmaxf(m_run, score);
                float exp_old = (m_run == -INFINITY) ? 0.0f : __expf(m_run - new_m);
                float exp_cur = __expf(score - new_m);
                o0 = fmaf(o0, exp_old, exp_cur * va.x);
                o1 = fmaf(o1, exp_old, exp_cur * va.y);
                o2 = fmaf(o2, exp_old, exp_cur * vc.x);
                o3 = fmaf(o3, exp_old, exp_cur * vc.y);
                l_run = fmaf(l_run, exp_old, exp_cur);
                m_run = new_m;
            }
        }
    };
    for (int page = p0; page < num_pages; page += seq_splits) {
        int p_start = page << 7;
        int p_end = min(win_end, (page + 1) << 7);
        if constexpr (PIPE_KV12S) {
            int full_end = p_start + (((p_end - p_start) >> 4) << 4);
            if (full_end > p_start) {
                int p_i = p_start + subwarp_id;
                size_t slot0 = ((size_t)bt[p_i >> 7] << 7) | (size_t)(p_i & 127);
                size_t h0 = slot0 * B_KV_HEADS + kvh;
                uint4 raw_k = kv12s_fetch_raw16(k_heads, h0, l2_pol);
                uint4 raw_v = kv12s_fetch_raw16(v_heads, h0, l2_pol);
                for (int t_base = p_start; t_base < full_end; t_base += 16) {
                    s_k[subwarp_id][lane16] = kv12s_decode_raw16(raw_k, k_spills, l2_pol);
                    s_v[subwarp_id][lane16] = kv12s_decode_raw16(raw_v, v_spills, l2_pol);
                    __syncthreads();

                    uint4 next_raw_k, next_raw_v;
                    bool has_next = (t_base + 16 < full_end);
                    if (has_next) {
                        int pn = (t_base + 16) + subwarp_id;
                        size_t slotn = ((size_t)bt[pn >> 7] << 7) | (size_t)(pn & 127);
                        size_t hn = slotn * B_KV_HEADS + kvh;
                        next_raw_k = kv12s_fetch_raw16(k_heads, hn, l2_pol);
                        next_raw_v = kv12s_fetch_raw16(v_heads, hn, l2_pol);
                    }
                    compute_greedy_tile(t_base, 16);
                    __syncthreads();
                    if (has_next) {
                        raw_k = next_raw_k;
                        raw_v = next_raw_v;
                    }
                }
            }
            if (full_end < p_end) {
                int t_base = full_end;
                int tile_len = p_end - t_base;
                int total_heads = 2 * tile_len;
                for (int h_idx = subwarp_id; h_idx < total_heads; h_idx += num_subwarps) {
                    bool is_v = h_idx >= tile_len;
                    int ti = is_v ? (h_idx - tile_len) : h_idx;
                    int pos = t_base + ti;
                    size_t slot = ((size_t)bt[pos >> 7] << 7) | (size_t)(pos & 127);
                    size_t head_idx = slot * B_KV_HEADS + kvh;
                    uint4 dec = is_v
                        ? kv12s_load8_subwarp16_stream(v_heads, v_spills, head_idx, l2_pol)
                        : kv12s_load8_subwarp16_stream(k_heads, k_spills, head_idx, l2_pol);
                    if (is_v) s_v[ti][lane16] = dec;
                    else s_k[ti][lane16] = dec;
                }
                __syncthreads();
                compute_greedy_tile(t_base, tile_len);
                __syncthreads();
            }
        } else {
            for (int t_base = p_start; t_base < p_end; t_base += 16) {
                int tile_len = min(16, p_end - t_base);
                int total_heads = 2 * tile_len;
                for (int h_idx = subwarp_id; h_idx < total_heads; h_idx += num_subwarps) {
                    bool is_v = h_idx >= tile_len;
                    int ti = is_v ? (h_idx - tile_len) : h_idx;
                    int pos = t_base + ti;
                    size_t slot = ((size_t)bt[pos >> 7] << 7) | (size_t)(pos & 127);
                    size_t head_idx = slot * B_KV_HEADS + kvh;
                    uint4 dec = is_v
                        ? kv12s_load8_subwarp16_stream(v_heads, v_spills, head_idx, l2_pol)
                        : kv12s_load8_subwarp16_stream(k_heads, k_spills, head_idx, l2_pol);
                    if (is_v) s_v[ti][lane16] = dec;
                    else s_k[ti][lane16] = dec;
                }
                __syncthreads();
                compute_greedy_tile(t_base, tile_len);
                __syncthreads();
            }
        }
    }

    if (warp_id < 3) {
        float* dst = partial_out + base * B_HEAD_DIM + lane * 4;
        dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
        if (lane == 0) {
            partial_m[base] = m_run;
            partial_l[base] = l_run;
        }
    }
}

void launch_multiseq_attn_bf16_stage1(
    const __nv_bfloat16* q, const float* rel_bias,
    const __nv_bfloat16* r_cur, const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* d_seq_block_tables, int max_global_pages, size_t swa_seq_stride,
    const int32_t* d_seq_slots, const int32_t* d_seq_pos,
    int is_swa, int max_splits, int B,
    float* partial_out, float* partial_m, float* partial_l,
    cudaStream_t stream
) {
    dim3 grid(B_KV_HEADS, max_splits, B);
    multiseq_attn_bf16_stage1_kernel<<<grid, 96, 0, stream>>>(
        q, rel_bias, r_cur, rel_proj_t, sinks, k_cache, v_cache, d_seq_block_tables, max_global_pages, swa_seq_stride,
        d_seq_slots, d_seq_pos, is_swa, max_splits, B, partial_out, partial_m, partial_l);
}

void launch_multiseq_attn_kv12s_stage1(
    const __nv_bfloat16* q, const float* rel_bias,
    const __nv_bfloat16* r_cur, const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const Kv12sHead* k_heads, const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads, const Kv12sSpill* v_spills,
    const int32_t* d_seq_block_tables, int max_global_pages,
    const int32_t* d_seq_slots, const int32_t* d_seq_pos,
    int max_splits, int B,
    float* partial_out, float* partial_m, float* partial_l,
    cudaStream_t stream
) {
    static const bool pipe_greedy = []() {
        const char* ev = getenv("INKLING_KV12S_PIPE_GREEDY");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    dim3 grid(B_KV_HEADS, max_splits, B);
    if (pipe_greedy) {
        multiseq_attn_kv12s_stage1_kernel<true><<<grid, 256, 0, stream>>>(
            q, rel_bias, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills, d_seq_block_tables, max_global_pages,
            d_seq_slots, d_seq_pos, max_splits, B, partial_out, partial_m, partial_l);
    } else {
        multiseq_attn_kv12s_stage1_kernel<false><<<grid, 256, 0, stream>>>(
            q, rel_bias, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills, d_seq_block_tables, max_global_pages,
            d_seq_slots, d_seq_pos, max_splits, B, partial_out, partial_m, partial_l);
    }
}

// ===========================================================================
// R222: Ragged Multi-Sequence Linear Speculative Verify & Accepted-Only Commit
//   - Verify uses private staging KV (d_tree_k/v_stage) & SoA SConv4 history (d_sconv_hist)
//     and NEVER mutates live sconv_state, SWA ring, or KV12S / spill counters.
//   - Shared-KV attention grid (8, max_splits, B) shares ONE KV tile load across all L_s <= 8
//     tokens of sequence s (4x lower global KV DRAM traffic vs per-token grid!).
//   - Commit writes ONLY accepted tokens a in [0, accepted[s]) into live KV12S/BF16/SWA/SConv4.
// ===========================================================================
__global__ void multiseq_spec_sconv4_causal_kernel(
    const __nv_bfloat16* __restrict__ cur,       // [T, C]
    const __nv_bfloat16* __restrict__ w_stat,    // [C, 4]
    const float* __restrict__ dyn_taps,          // [T, n_heads, 4] or nullptr
    const float* __restrict__ st_base,           // [max_seqs, st_seq_stride] (READ-ONLY!)
    size_t st_seq_stride,
    size_t ch_off,
    const int32_t* __restrict__ d_b_seq_slots,   // [B]
    const int32_t* __restrict__ d_b_seg_start,   // [B]
    const int32_t* __restrict__ d_b_seg_len,     // [B]
    float* __restrict__ state_hist,              // [T, 3, C] SoA
    __nv_bfloat16* __restrict__ dst,             // [T, C]
    int B, int C, int n_heads, float inv_sqrt_scale
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;

    int seq = d_b_seq_slots[b];
    int seg_start = d_b_seg_start[b];
    int seg_len = d_b_seg_len[b];
    const float* state = st_base + (size_t)seq * st_seq_stride + ch_off;

    float w0 = __bfloat162float(w_stat[c * 4 + 0]);
    float w1 = __bfloat162float(w_stat[c * 4 + 1]);
    float w2 = __bfloat162float(w_stat[c * 4 + 2]);
    float w3 = __bfloat162float(w_stat[c * 4 + 3]);

    float h0 = state[c * 3 + 0];
    float h1 = state[c * 3 + 1];
    float h2 = state[c * 3 + 2];
    int h = (n_heads > 1) ? (c / (C / n_heads)) : 0;

    for (int l = 0; l < seg_len; ++l) {
        int t = seg_start + l;
        float x3 = __bfloat162float(cur[(size_t)t * C + c]);
        float y = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
        if (dyn_taps != nullptr) {
            const float* d = dyn_taps + ((size_t)t * n_heads + h) * 4;
            y += x3 * d[0] + h2 * d[1] + h1 * d[2] + h0 * d[3];
        }
        dst[(size_t)t * C + c] = __float2bfloat16((x3 + y) * inv_sqrt_scale);
        h0 = h1;
        h1 = h2;
        h2 = x3;
        if (state_hist != nullptr) {
            float* sh = state_hist + (size_t)t * 3 * C;
            sh[0 * C + c] = h0;
            sh[1 * C + c] = h1;
            sh[2 * C + c] = h2;
        }
    }
}

__global__ void multiseq_spec_sconv4_residual_add_kernel(
    const __nv_bfloat16* __restrict__ cur,       // [T, C]
    const __nv_bfloat16* __restrict__ w_stat,    // [C, 4]
    const float* __restrict__ dyn_taps,          // [T, n_heads, 4] or nullptr
    const float* __restrict__ st_base,           // [max_seqs, st_seq_stride] (READ-ONLY!)
    size_t st_seq_stride,
    size_t ch_off,
    const int32_t* __restrict__ d_b_seq_slots,   // [B]
    const int32_t* __restrict__ d_b_seg_start,   // [B]
    const int32_t* __restrict__ d_b_seg_len,     // [B]
    float* __restrict__ state_hist,              // [T, 3, C] SoA
    float* __restrict__ res_cur_f32,             // [T, C]
    int add_a,
    int B, int C, int n_heads, float inv_sqrt_scale
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;

    int seq = d_b_seq_slots[b];
    int seg_start = d_b_seg_start[b];
    int seg_len = d_b_seg_len[b];
    const float* state = st_base + (size_t)seq * st_seq_stride + ch_off;

    float w0 = __bfloat162float(w_stat[c * 4 + 0]);
    float w1 = __bfloat162float(w_stat[c * 4 + 1]);
    float w2 = __bfloat162float(w_stat[c * 4 + 2]);
    float w3 = __bfloat162float(w_stat[c * 4 + 3]);

    float h0 = state[c * 3 + 0];
    float h1 = state[c * 3 + 1];
    float h2 = state[c * 3 + 2];
    int h = (n_heads > 1) ? (c / (C / n_heads)) : 0;

    for (int l = 0; l < seg_len; ++l) {
        int t = seg_start + l;
        size_t idx = (size_t)t * C + c;
        float x3 = __bfloat162float(cur[idx]);
        float y = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
        if (dyn_taps != nullptr) {
            const float* d = dyn_taps + ((size_t)t * n_heads + h) * 4;
            y += x3 * d[0] + h2 * d[1] + h1 * d[2] + h0 * d[3];
        }
        float out_bf16_f = __bfloat162float(__float2bfloat16((x3 + y) * inv_sqrt_scale));
        res_cur_f32[idx] = add_a ? (res_cur_f32[idx] + out_bf16_f) : out_bf16_f;
        h0 = h1;
        h1 = h2;
        h2 = x3;
        if (state_hist != nullptr) {
            float* sh = state_hist + (size_t)t * 3 * C;
            sh[0 * C + c] = h0;
            sh[1 * C + c] = h1;
            sh[2 * C + c] = h2;
        }
    }
}

template <int MR_SUB, bool SWA_INT = false>
__global__ void multiseq_spec_attn_bf16_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,              // [T, 24, 128]
    const float* __restrict__ rel_bias,               // [T, 24, 1025] or nullptr (on-the-fly)
    const __nv_bfloat16* __restrict__ r_cur,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const __nv_bfloat16* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ k_cache,        // live prefix KV (READ-ONLY)
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_stage,        // private staging [T, 8, 128]
    const __nv_bfloat16* __restrict__ v_stage,
    const int32_t* __restrict__ d_seq_block_tables,
    int max_global_pages,
    size_t swa_seq_stride,
    const int32_t* __restrict__ d_b_seq_slots,        // [B]
    const int32_t* __restrict__ d_b_seg_start,        // [B]
    const int32_t* __restrict__ d_b_seg_len,          // [B] (1..8)
    const int32_t* __restrict__ d_b_pos_base,         // [B]
    int is_swa,
    int max_splits,
    int B,
    float* __restrict__ partial_out,                  // [T, 24, max_splits, 128]
    float* __restrict__ partial_m,
    float* __restrict__ partial_l
) {
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    int b = blockIdx.z;
    if (b >= B) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = warp_id % 3;
    int w_grp = warp_id / 3; // 0 or 1 (always 192 threads = 6 warps!)
    int qh = kvh * 3 + g;

    int seq = d_b_seq_slots[b];
    int seg_start = d_b_seg_start[b];
    int seg_len = d_b_seg_len[b];
    int pos_base = d_b_pos_base[b];
    // R235a/R250/R255-p1fix (Astra C4 P1-1): Disable even/odd collab_seq warp merge so
    // speculative attention preserves exact sequential online-softmax order matching direct attention.
    constexpr bool collab_seq = false;
    const bool warp_owner = collab_seq ? (w_grp == 0) : (w_grp * MR_SUB < seg_len);
    const bool warp_helper = collab_seq && (w_grp == 1);
    const bool warp_active = collab_seq ? true : warp_owner;
    int m_base = collab_seq ? 0 : (w_grp * MR_SUB);
    int seq_splits = multiseq_splits_for_pos(pos_base, is_swa);
    if (seq_splits > max_splits) seq_splits = max_splits;
    if (split >= seq_splits) {
        if (warp_owner && lane == 0) {
            #pragma unroll
            for (int t = 0; t < MR_SUB; ++t) {
                int l = m_base + t;
                if (l < seg_len) {
                    size_t base = ((size_t)(seg_start + l) * B_Q_HEADS + qh) * max_splits + split;
                    partial_m[base] = -INFINITY;
                    partial_l[base] = 0.0f;
                }
            }
        }
        return;
    }

    int win_start = is_swa ? max(0, pos_base + 1 - B_SWA_WIN) : 0;
    int win_end = pos_base;
    int num_pages = (win_end + 127) >> 7;
    int first_page = win_start >> 7;
    int p0 = first_page + ((split - (first_page % seq_splits) + seq_splits) % seq_splits);

    float inv_sqrt_d = rsqrtf((float)B_HEAD_DIM);
    float q0[MR_SUB], q1[MR_SUB], q2[MR_SUB], q3[MR_SUB];
    float m_run[MR_SUB], l_run[MR_SUB];
    float o0[MR_SUB], o1[MR_SUB], o2[MR_SUB], o3[MR_SUB];
    int cur_pos[MR_SUB];
    const float* rb_row[MR_SUB];
    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int l = m_base + t;
        m_run[t] = -INFINITY;
        l_run[t] = 0.0f;
        o0[t] = o1[t] = o2[t] = o3[t] = 0.0f;
        if (l < seg_len) {
            int tok = seg_start + l;
            cur_pos[t] = pos_base + l;
            rb_row[t] = (SWA_INT && rel_bias) ? (rel_bias + ((size_t)tok * B_Q_HEADS + qh) * 1025) : nullptr;
            uint2 qp = *reinterpret_cast<const uint2*>(q + ((size_t)tok * B_Q_HEADS + qh) * B_HEAD_DIM + lane * 4);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
            float2 qa = __bfloat1622float2(qb[0]), qc = __bfloat1622float2(qb[1]);
            q0[t] = qa.x * inv_sqrt_d; q1[t] = qa.y * inv_sqrt_d;
            q2[t] = qc.x * inv_sqrt_d; q3[t] = qc.y * inv_sqrt_d;
        } else {
            cur_pos[t] = pos_base;
            rb_row[t] = nullptr;
            q0[t] = q1[t] = q2[t] = q3[t] = 0.0f;
        }
    }

    const int32_t* bt = is_swa ? nullptr : (d_seq_block_tables + (size_t)seq * max_global_pages);
    size_t swa_base_slot = is_swa ? ((size_t)seq * swa_seq_stride / B_KV_DIM) : 0;
    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];
    const uint64_t l2_pol = l2_policy_evict_first();

    // Phase 1: Live prefix pages (pos < pos_base) shared across all seg_len tokens of seq b
    for (int page = p0; page < num_pages; page += seq_splits) {
        int p_start = max(win_start, page << 7);
        int p_end = min(win_end, (page + 1) << 7);
        if (p_start >= p_end) continue;
        for (int t_base = p_start; t_base < p_end; t_base += 16) {
            int tile_len = min(16, p_end - t_base);
            int total_vec = tile_len * 16;
            for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
                bool is_v = idx >= total_vec;
                int idx2 = is_v ? (idx - total_vec) : idx;
                int ti = idx2 >> 4;
                int vi = idx2 & 15;
                int pos = t_base + ti;
                size_t slot = is_swa
                    ? (swa_base_slot + (size_t)(pos & B_SWA_MASK))
                    : (((size_t)bt[pos >> 7] << 7) | (size_t)(pos & 127));
                const __nv_bfloat16* base_ptr = (is_v ? v_cache : k_cache) + (slot * B_KV_HEADS + kvh) * B_HEAD_DIM;
                const uint4* src = reinterpret_cast<const uint4*>(base_ptr) + vi;
                uint4 val = is_swa ? __ldg(src) : ld_stream_evict_first_u4(src, l2_pol);
                if (is_v) s_v[ti][vi] = val;
                else s_k[ti][vi] = val;
            }
            __syncthreads();

            if (warp_active) {
                const int ti_start = collab_seq ? w_grp : 0;
                const int ti_step  = collab_seq ? 2 : 1;
                const bool all_in_win = SWA_INT && is_swa && rel_bias && ((pos_base + seg_len - 1 - t_base) < 1024);
                if constexpr (SWA_INT) {
                    if (all_in_win) {
                        for (int ti = ti_start; ti < tile_len; ti += ti_step) {
                            int pos = t_base + ti;
                            uint2 kp = reinterpret_cast<const uint2*>(s_k[ti])[lane];
                            uint2 vp = reinterpret_cast<const uint2*>(s_v[ti])[lane];
                            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                            float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                            float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);
                            #pragma unroll
                            for (int t = 0; t < MR_SUB; ++t) {
                                int l = m_base + t;
                                if (l < seg_len) {
                                    int dist = cur_pos[t] - pos;
                                    float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                                    float score = b_warp_allreduce(dot) + __ldg(rb_row[t] + dist);
                                    float new_m = fmaxf(m_run[t], score);
                                    float exp_old = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - new_m);
                                    float exp_cur = __expf(score - new_m);
                                    o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                                    o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                                    o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                                    o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                                    l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                                    m_run[t] = new_m;
                                }
                            }
                        }
                    } else {
                        for (int ti = ti_start; ti < tile_len; ti += ti_step) {
                            int pos = t_base + ti;
                            uint2 kp = reinterpret_cast<const uint2*>(s_k[ti])[lane];
                            uint2 vp = reinterpret_cast<const uint2*>(s_v[ti])[lane];
                            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                            float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                            float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);
                            #pragma unroll
                            for (int t = 0; t < MR_SUB; ++t) {
                                int l = m_base + t;
                                if (l < seg_len) {
                                    int dist = cur_pos[t] - pos;
                                    if (!is_swa || dist < 1024) {
                                        float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                                        float score = b_warp_allreduce(dot) + b_eval_rel_bias(rel_bias, r_cur, rel_proj_t, sinks, seg_start + l, qh, dist);
                                        float new_m = fmaxf(m_run[t], score);
                                        float exp_old = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - new_m);
                                        float exp_cur = __expf(score - new_m);
                                        o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                                        o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                                        o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                                        o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                                        l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                                        m_run[t] = new_m;
                                    }
                                }
                            }
                        }
                    }
                } else
                for (int ti = ti_start; ti < tile_len; ti += ti_step) {
                    int pos = t_base + ti;
                    uint2 kp = reinterpret_cast<const uint2*>(s_k[ti])[lane];
                    uint2 vp = reinterpret_cast<const uint2*>(s_v[ti])[lane];
                    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                    float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                    float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

                    #pragma unroll
                    for (int t = 0; t < MR_SUB; ++t) {
                        int l = m_base + t;
                        if (l < seg_len) {
                            int dist = cur_pos[t] - pos;
                            if (!is_swa || dist < 1024) {
                                float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                                float score = b_warp_allreduce(dot) + b_eval_rel_bias(rel_bias, r_cur, rel_proj_t, sinks, seg_start + l, qh, dist);
                                float new_m = fmaxf(m_run[t], score);
                                float exp_old = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - new_m);
                                float exp_cur = __expf(score - new_m);
                                o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                                o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                                o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                                o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                                l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                                m_run[t] = new_m;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if constexpr (collab_seq) {
        static_assert(MR_SUB == 4, "warp-collab SWA merge assumes MR_SUB==4");
        float* sm_k = reinterpret_cast<float*>(s_k);
        float* sm_v = reinterpret_cast<float*>(s_v);
        if (warp_helper) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                int base = ((t * 3 + g) * 32 + lane) * 4;
                sm_k[base + 0] = o0[t]; sm_k[base + 1] = o1[t];
                sm_k[base + 2] = o2[t]; sm_k[base + 3] = o3[t];
            }
            #pragma unroll
            for (int t = 2; t < 4; ++t) {
                int base = (((t - 2) * 3 + g) * 32 + lane) * 4;
                sm_v[base + 0] = o0[t]; sm_v[base + 1] = o1[t];
                sm_v[base + 2] = o2[t]; sm_v[base + 3] = o3[t];
            }
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    sm_v[768 + t * 6 + g * 2 + 0] = m_run[t];
                    sm_v[768 + t * 6 + g * 2 + 1] = l_run[t];
                }
            }
        }
        __syncthreads();
        if (warp_owner) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < seg_len) {
                    float m2 = sm_v[768 + t * 6 + g * 2 + 0];
                    float l2 = sm_v[768 + t * 6 + g * 2 + 1];
                    if (l2 > 0.0f) {
                        const float* sp = (t < 2) ? sm_k : sm_v;
                        int tt = (t < 2) ? t : (t - 2);
                        int base = ((tt * 3 + g) * 32 + lane) * 4;
                        float nm = fmaxf(m_run[t], m2);
                        float eo = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - nm);
                        float eh = __expf(m2 - nm);
                        o0[t] = fmaf(o0[t], eo, eh * sp[base + 0]);
                        o1[t] = fmaf(o1[t], eo, eh * sp[base + 1]);
                        o2[t] = fmaf(o2[t], eo, eh * sp[base + 2]);
                        o3[t] = fmaf(o3[t], eo, eh * sp[base + 3]);
                        l_run[t] = fmaf(l_run[t], eo, eh * l2);
                        m_run[t] = nm;
                    }
                }
            }
        }
        __syncthreads();
    }

    // Phase 2: Own-sequence private staged tokens j in [0, seg_len) inside their true page split
    int s0 = (pos_base >> 7) % seq_splits;
    int s1 = ((pos_base + seg_len - 1) >> 7) % seq_splits;
    if (seg_len > 0 && (split == s0 || split == s1)) {
        int total_vec = seg_len * 16;
        for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
            bool is_v = idx >= total_vec;
            int idx2 = is_v ? (idx - total_vec) : idx;
            int ti = idx2 >> 4;
            int vi = idx2 & 15;
            const __nv_bfloat16* base_ptr = (is_v ? v_stage : k_stage) + (((size_t)(seg_start + ti) * B_KV_HEADS) + kvh) * B_HEAD_DIM;
            uint4 val = __ldg(reinterpret_cast<const uint4*>(base_ptr) + vi);
            if (is_v) s_v[ti][vi] = val;
            else s_k[ti][vi] = val;
        }
        __syncthreads();

        if (warp_owner) {
            for (int j = 0; j < seg_len; ++j) {
                int pos_j = pos_base + j;
                if (((pos_j >> 7) % seq_splits) != split) continue;
                uint2 kp = reinterpret_cast<const uint2*>(s_k[j])[lane];
                uint2 vp = reinterpret_cast<const uint2*>(s_v[j])[lane];
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

                #pragma unroll
                for (int t = 0; t < MR_SUB; ++t) {
                    int l = m_base + t;
                    if (l < seg_len && j <= l) {
                        int dist = l - j;
                        float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                        float score = b_warp_allreduce(dot) + b_eval_rel_bias(rel_bias, r_cur, rel_proj_t, sinks, seg_start + l, qh, dist);
                        float new_m = fmaxf(m_run[t], score);
                        float exp_old = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - new_m);
                        float exp_cur = __expf(score - new_m);
                        o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                        o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                        o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                        o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                        l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                        m_run[t] = new_m;
                    }
                }
            }
        }
    }

    if (warp_owner) {
        #pragma unroll
        for (int t = 0; t < MR_SUB; ++t) {
            int l = m_base + t;
            if (l < seg_len) {
                size_t base = ((size_t)(seg_start + l) * B_Q_HEADS + qh) * max_splits + split;
                float* dst = partial_out + base * B_HEAD_DIM + lane * 4;
                dst[0] = o0[t]; dst[1] = o1[t]; dst[2] = o2[t]; dst[3] = o3[t];
                if (lane == 0) {
                    partial_m[base] = m_run[t];
                    partial_l[base] = l_run[t];
                }
            }
        }
    }
}

template <int MR_SUB, bool MAX_L_GT4 = true, bool PIPE_KV12S = false, bool FAR2 = false, bool PINGPONG = false>
__global__ __launch_bounds__(256, 2) void multiseq_spec_attn_kv12s_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,              // [T, 24, 128]
    const float* __restrict__ rel_bias,               // [T, 24, 1025] or nullptr (on-the-fly)
    const __nv_bfloat16* __restrict__ r_cur,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const __nv_bfloat16* __restrict__ sinks,
    const Kv12sHead* __restrict__ k_heads,
    const Kv12sSpill* __restrict__ k_spills,
    const Kv12sHead* __restrict__ v_heads,
    const Kv12sSpill* __restrict__ v_spills,
    const __nv_bfloat16* __restrict__ k_stage,        // private staging [T, 8, 128]
    const __nv_bfloat16* __restrict__ v_stage,
    const int32_t* __restrict__ d_seq_block_tables,
    int max_global_pages,
    const int32_t* __restrict__ d_b_seq_slots,
    const int32_t* __restrict__ d_b_seg_start,
    const int32_t* __restrict__ d_b_seg_len,
    const int32_t* __restrict__ d_b_pos_base,
    int max_splits,
    int B,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l
) {
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    int b = blockIdx.z;
    if (b >= B) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int subwarp_id = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int g = warp_id % 3;
    int w_grp = warp_id / 3; // 0, 1, or 2 (warps 6,7 unused for compute)
    int qh = kvh * 3 + g;

    int seq = d_b_seq_slots[b];
    int seg_start = d_b_seg_start[b];
    int seg_len = d_b_seg_len[b];
    int pos_base = d_b_pos_base[b];
    // R235a/R250/R255-p1fix (Astra C4 P1-1): Disable even/odd collab_seq warp merge so
    // speculative attention preserves exact sequential online-softmax order matching direct attention.
    constexpr bool collab_seq = false;
    int m_base = collab_seq ? 0 : (w_grp * MR_SUB);
    int seq_splits = multiseq_splits_for_pos(pos_base, 0);
    if (seq_splits > max_splits) seq_splits = max_splits;
    if (split >= seq_splits) {
        if ((collab_seq ? (w_grp == 0) : (m_base < seg_len)) && lane == 0) {
            #pragma unroll
            for (int t = 0; t < MR_SUB; ++t) {
                int l = m_base + t;
                if (l < seg_len) {
                    size_t base = ((size_t)(seg_start + l) * B_Q_HEADS + qh) * max_splits + split;
                    partial_m[base] = -INFINITY;
                    partial_l[base] = 0.0f;
                }
            }
        }
        return;
    }

    int win_end = pos_base;
    int num_pages = (win_end + 127) >> 7;
    float inv_sqrt_d = rsqrtf((float)B_HEAD_DIM);
    float q0[MR_SUB], q1[MR_SUB], q2[MR_SUB], q3[MR_SUB];
    float neg_sink_hoist[MR_SUB];
    float m_run[MR_SUB], l_run[MR_SUB];
    float o0[MR_SUB], o1[MR_SUB], o2[MR_SUB], o3[MR_SUB];
    int cur_pos[MR_SUB];
    const bool warp_active = collab_seq ? (w_grp < 2) : (m_base < seg_len);
    const bool warp_owner = collab_seq ? (w_grp == 0) : warp_active;
    const bool warp_helper = collab_seq && (w_grp == 1);
    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int l = m_base + t;
        m_run[t] = -INFINITY;
        l_run[t] = 0.0f;
        o0[t] = o1[t] = o2[t] = o3[t] = 0.0f;
        if (warp_active && l < seg_len) {
            int tok = seg_start + l;
            cur_pos[t] = pos_base + l;
            uint2 qp = *reinterpret_cast<const uint2*>(q + ((size_t)tok * B_Q_HEADS + qh) * B_HEAD_DIM + lane * 4);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
            float2 qa = __bfloat1622float2(qb[0]), qc = __bfloat1622float2(qb[1]);
            q0[t] = qa.x * inv_sqrt_d; q1[t] = qa.y * inv_sqrt_d;
            q2[t] = qc.x * inv_sqrt_d; q3[t] = qc.y * inv_sqrt_d;
            if constexpr (FAR2) {
                neg_sink_hoist[t] = -__bfloat162float(__ldg(sinks + (size_t)tok * B_Q_HEADS + qh));
            } else {
                neg_sink_hoist[t] = 0.0f;
            }
        } else {
            cur_pos[t] = pos_base;
            q0[t] = q1[t] = q2[t] = q3[t] = 0.0f;
            neg_sink_hoist[t] = 0.0f;
        }
    }

    const int32_t* bt = d_seq_block_tables + (size_t)seq * max_global_pages;
    __shared__ uint4 s_k_buf[PINGPONG ? 2 : 1][16][16];
    __shared__ uint4 s_v_buf[PINGPONG ? 2 : 1][16][16];
    auto& s_k = s_k_buf[0];
    auto& s_v = s_v_buf[0];
    const uint64_t l2_pol = l2_policy_evict_first();
    const int num_subwarps = blockDim.x >> 4; // 16 half-warps -> 2 rounds for 32 K+V heads

    // Phase 1: Live KV12S prefix pages (pos < pos_base), zero spill mutation
    auto compute_tile_buf = [&](const uint4 (&sk)[16][16], const uint4 (&sv)[16][16], int t_base, int tile_len) {
        if (warp_active) {
            // Bit-exact: multiseq_compute_rel_bias_kernel sets rel_bias[..., 1024] == -sinks[tok, qh].
            const bool tile_all_far = (pos_base - (t_base + tile_len - 1)) >= 1024;
            float neg_sink[MR_SUB];
            if constexpr (!FAR2) {
                if (tile_all_far) {
                    #pragma unroll
                    for (int t = 0; t < MR_SUB; ++t) {
                        int l = m_base + t;
                        neg_sink[t] = (l < seg_len)
                            ? -__bfloat162float(__ldg(sinks + (size_t)(seg_start + l) * B_Q_HEADS + qh))
                            : 0.0f;
                    }
                }
            }
            const int ti_start = collab_seq ? w_grp : 0;
            const int ti_step  = collab_seq ? 2 : 1;
            if constexpr (FAR2) {
                if (tile_all_far) {
                    for (int ti = ti_start; ti < tile_len; ti += ti_step) {
                        uint2 kp = reinterpret_cast<const uint2*>(sk[ti])[lane];
                        uint2 vp = reinterpret_cast<const uint2*>(sv[ti])[lane];
                        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                        float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                        float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);
                        #pragma unroll
                        for (int t0 = 0; t0 < MR_SUB; t0 += 2) {
                            bool v0 = (m_base + t0) < seg_len;
                            bool v1 = (t0 + 1 < MR_SUB) && ((m_base + t0 + 1) < seg_len);
                            float d0 = v0 ? fmaf(q0[t0], ka.x, fmaf(q1[t0], ka.y, fmaf(q2[t0], kc.x, q3[t0] * kc.y))) : 0.0f;
                            float d1 = v1 ? fmaf(q0[t0 + 1], ka.x, fmaf(q1[t0 + 1], ka.y, fmaf(q2[t0 + 1], kc.x, q3[t0 + 1] * kc.y))) : 0.0f;
                            #pragma unroll
                            for (int mask = 16; mask > 0; mask >>= 1) {
                                d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, mask);
                                d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, mask);
                            }
                            if (v0) {
                                float score = d0 + neg_sink_hoist[t0];
                                float new_m = fmaxf(m_run[t0], score);
                                float exp_old = (m_run[t0] == -INFINITY) ? 0.0f : __expf(m_run[t0] - new_m);
                                float exp_cur = __expf(score - new_m);
                                o0[t0] = fmaf(o0[t0], exp_old, exp_cur * va.x);
                                o1[t0] = fmaf(o1[t0], exp_old, exp_cur * va.y);
                                o2[t0] = fmaf(o2[t0], exp_old, exp_cur * vc.x);
                                o3[t0] = fmaf(o3[t0], exp_old, exp_cur * vc.y);
                                l_run[t0] = fmaf(l_run[t0], exp_old, exp_cur);
                                m_run[t0] = new_m;
                            }
                            if (v1) {
                                float score = d1 + neg_sink_hoist[t0 + 1];
                                float new_m = fmaxf(m_run[t0 + 1], score);
                                float exp_old = (m_run[t0 + 1] == -INFINITY) ? 0.0f : __expf(m_run[t0 + 1] - new_m);
                                float exp_cur = __expf(score - new_m);
                                o0[t0 + 1] = fmaf(o0[t0 + 1], exp_old, exp_cur * va.x);
                                o1[t0 + 1] = fmaf(o1[t0 + 1], exp_old, exp_cur * va.y);
                                o2[t0 + 1] = fmaf(o2[t0 + 1], exp_old, exp_cur * vc.x);
                                o3[t0 + 1] = fmaf(o3[t0 + 1], exp_old, exp_cur * vc.y);
                                l_run[t0 + 1] = fmaf(l_run[t0 + 1], exp_old, exp_cur);
                                m_run[t0 + 1] = new_m;
                            }
                        }
                    }
                    return;
                }
            }
            for (int ti = ti_start; ti < tile_len; ti += ti_step) {
                int pos = t_base + ti;
                uint2 kp = reinterpret_cast<const uint2*>(sk[ti])[lane];
                uint2 vp = reinterpret_cast<const uint2*>(sv[ti])[lane];
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

                #pragma unroll
                for (int t = 0; t < MR_SUB; ++t) {
                    int l = m_base + t;
                    if (l < seg_len) {
                        float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                        float rb = tile_all_far
                            ? (FAR2 ? neg_sink_hoist[t] : neg_sink[t])
                            : b_eval_rel_bias(rel_bias, r_cur, rel_proj_t, sinks, seg_start + l, qh, cur_pos[t] - pos);
                        float score = b_warp_allreduce(dot) + rb;
                        float new_m = fmaxf(m_run[t], score);
                        float exp_old = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - new_m);
                        float exp_cur = __expf(score - new_m);
                        o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                        o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                        o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                        o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                        l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                        m_run[t] = new_m;
                    }
                }
            }
        }
    };
    auto compute_tile = [&](int t_base, int tile_len) {
        compute_tile_buf(s_k_buf[0], s_v_buf[0], t_base, tile_len);
    };

    for (int page = split; page < num_pages; page += seq_splits) {
        int p_start = page << 7;
        int p_end = min(win_end, (page + 1) << 7);
        const size_t phys_page_base = FAR2 ? ((size_t)bt[page] << 7) : 0;
        if constexpr (PIPE_KV12S && PINGPONG) {
            int full_end = p_start + (((p_end - p_start) >> 4) << 4);
            if (full_end > p_start) {
                int p0 = p_start + subwarp_id;
                size_t slot0 = phys_page_base | (size_t)(p0 & 127);
                size_t h0 = slot0 * B_KV_HEADS + kvh;
                uint4 raw_k = kv12s_fetch_raw16(k_heads, h0, l2_pol);
                uint4 raw_v = kv12s_fetch_raw16(v_heads, h0, l2_pol);
                s_k_buf[0][subwarp_id][lane16] = kv12s_decode_raw16(raw_k, k_spills, l2_pol);
                s_v_buf[0][subwarp_id][lane16] = kv12s_decode_raw16(raw_v, v_spills, l2_pol);
                int buf = 0;
                for (int t_base = p_start; t_base < full_end; t_base += 16) {
                    __syncthreads();
                    uint4 next_raw_k, next_raw_v;
                    bool has_next = (t_base + 16 < full_end);
                    if (has_next) {
                        int pn = (t_base + 16) + subwarp_id;
                        size_t slotn = phys_page_base | (size_t)(pn & 127);
                        size_t hn = slotn * B_KV_HEADS + kvh;
                        next_raw_k = kv12s_fetch_raw16(k_heads, hn, l2_pol);
                        next_raw_v = kv12s_fetch_raw16(v_heads, hn, l2_pol);
                    }
                    compute_tile_buf(s_k_buf[buf], s_v_buf[buf], t_base, 16);
                    if (has_next) {
                        int nbuf = buf ^ 1;
                        s_k_buf[nbuf][subwarp_id][lane16] = kv12s_decode_raw16(next_raw_k, k_spills, l2_pol);
                        s_v_buf[nbuf][subwarp_id][lane16] = kv12s_decode_raw16(next_raw_v, v_spills, l2_pol);
                        buf = nbuf;
                    }
                }
                __syncthreads();
            }
            if (full_end < p_end) {
                int t_base = full_end;
                int tile_len = p_end - t_base;
                int total_heads = 2 * tile_len;
                for (int h_idx = subwarp_id; h_idx < total_heads; h_idx += num_subwarps) {
                    bool is_v = h_idx >= tile_len;
                    int ti = is_v ? (h_idx - tile_len) : h_idx;
                    int pos = t_base + ti;
                    size_t slot = phys_page_base | (size_t)(pos & 127);
                    size_t head_idx = slot * B_KV_HEADS + kvh;
                    uint4 dec = is_v
                        ? kv12s_load8_subwarp16_stream(v_heads, v_spills, head_idx, l2_pol)
                        : kv12s_load8_subwarp16_stream(k_heads, k_spills, head_idx, l2_pol);
                    if (is_v) s_v[ti][lane16] = dec;
                    else s_k[ti][lane16] = dec;
                }
                __syncthreads();
                compute_tile(t_base, tile_len);
                __syncthreads();
            }
        } else if constexpr (PIPE_KV12S) {
            int full_end = p_start + (((p_end - p_start) >> 4) << 4);
            if (full_end > p_start) {
                int p0 = p_start + subwarp_id;
                size_t slot0 = FAR2 ? (phys_page_base | (size_t)(p0 & 127)) : (((size_t)bt[p0 >> 7] << 7) | (size_t)(p0 & 127));
                size_t h0 = slot0 * B_KV_HEADS + kvh;
                uint4 raw_k = kv12s_fetch_raw16(k_heads, h0, l2_pol);
                uint4 raw_v = kv12s_fetch_raw16(v_heads, h0, l2_pol);
                for (int t_base = p_start; t_base < full_end; t_base += 16) {
                    s_k[subwarp_id][lane16] = kv12s_decode_raw16(raw_k, k_spills, l2_pol);
                    s_v[subwarp_id][lane16] = kv12s_decode_raw16(raw_v, v_spills, l2_pol);
                    __syncthreads();

                    uint4 next_raw_k, next_raw_v;
                    bool has_next = (t_base + 16 < full_end);
                    if (has_next) {
                        int pn = (t_base + 16) + subwarp_id;
                        size_t slotn = FAR2 ? (phys_page_base | (size_t)(pn & 127)) : (((size_t)bt[pn >> 7] << 7) | (size_t)(pn & 127));
                        size_t hn = slotn * B_KV_HEADS + kvh;
                        next_raw_k = kv12s_fetch_raw16(k_heads, hn, l2_pol);
                        next_raw_v = kv12s_fetch_raw16(v_heads, hn, l2_pol);
                    }
                    compute_tile(t_base, 16);
                    __syncthreads();
                    if (has_next) {
                        raw_k = next_raw_k;
                        raw_v = next_raw_v;
                    }
                }
            }
            if (full_end < p_end) {
                int t_base = full_end;
                int tile_len = p_end - t_base;
                int total_heads = 2 * tile_len;
                for (int h_idx = subwarp_id; h_idx < total_heads; h_idx += num_subwarps) {
                    bool is_v = h_idx >= tile_len;
                    int ti = is_v ? (h_idx - tile_len) : h_idx;
                    int pos = t_base + ti;
                    size_t slot = ((size_t)bt[pos >> 7] << 7) | (size_t)(pos & 127);
                    size_t head_idx = slot * B_KV_HEADS + kvh;
                    uint4 dec = is_v
                        ? kv12s_load8_subwarp16_stream(v_heads, v_spills, head_idx, l2_pol)
                        : kv12s_load8_subwarp16_stream(k_heads, k_spills, head_idx, l2_pol);
                    if (is_v) s_v[ti][lane16] = dec;
                    else s_k[ti][lane16] = dec;
                }
                __syncthreads();
                compute_tile(t_base, tile_len);
                __syncthreads();
            }
        } else {
            for (int t_base = p_start; t_base < p_end; t_base += 16) {
                int tile_len = min(16, p_end - t_base);
                int total_heads = 2 * tile_len;
                for (int h_idx = subwarp_id; h_idx < total_heads; h_idx += num_subwarps) {
                    bool is_v = h_idx >= tile_len;
                    int ti = is_v ? (h_idx - tile_len) : h_idx;
                    int pos = t_base + ti;
                    size_t slot = ((size_t)bt[pos >> 7] << 7) | (size_t)(pos & 127);
                    size_t head_idx = slot * B_KV_HEADS + kvh;
                    uint4 dec = is_v
                        ? kv12s_load8_subwarp16_stream(v_heads, v_spills, head_idx, l2_pol)
                        : kv12s_load8_subwarp16_stream(k_heads, k_spills, head_idx, l2_pol);
                    if (is_v) s_v[ti][lane16] = dec;
                    else s_k[ti][lane16] = dec;
                }
                __syncthreads();
                compute_tile(t_base, tile_len);
                __syncthreads();
            }
        }
    }

    // R234b/R235a: Merge helper warps (3..5) into owner warps (0..2) once after Phase 1 via dead s_k/s_v SMEM (0 extra SMEM!).
    if constexpr (collab_seq) {
        static_assert(MR_SUB == 4, "warp-collab KV12S merge assumes MR_SUB==4");
        float* sm_k = reinterpret_cast<float*>(s_k); // 1024 floats (holds t=0,1: 2*3*32*4 = 768 floats)
        float* sm_v = reinterpret_cast<float*>(s_v); // 1024 floats (holds t=2,3: 768 floats + m,l: 24 floats)
        if (warp_helper) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                int base = ((t * 3 + g) * 32 + lane) * 4;
                sm_k[base + 0] = o0[t]; sm_k[base + 1] = o1[t];
                sm_k[base + 2] = o2[t]; sm_k[base + 3] = o3[t];
            }
            #pragma unroll
            for (int t = 2; t < 4; ++t) {
                int base = (((t - 2) * 3 + g) * 32 + lane) * 4;
                sm_v[base + 0] = o0[t]; sm_v[base + 1] = o1[t];
                sm_v[base + 2] = o2[t]; sm_v[base + 3] = o3[t];
            }
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    sm_v[768 + t * 6 + g * 2 + 0] = m_run[t];
                    sm_v[768 + t * 6 + g * 2 + 1] = l_run[t];
                }
            }
        }
        __syncthreads();
        if (warp_owner) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < seg_len) {
                    float m2 = sm_v[768 + t * 6 + g * 2 + 0];
                    float l2 = sm_v[768 + t * 6 + g * 2 + 1];
                    if (l2 > 0.0f) {
                        const float* sp = (t < 2) ? sm_k : sm_v;
                        int tt = (t < 2) ? t : (t - 2);
                        int base = ((tt * 3 + g) * 32 + lane) * 4;
                        float nm = fmaxf(m_run[t], m2);
                        float eo = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - nm);
                        float eh = __expf(m2 - nm);
                        o0[t] = fmaf(o0[t], eo, eh * sp[base + 0]);
                        o1[t] = fmaf(o1[t], eo, eh * sp[base + 1]);
                        o2[t] = fmaf(o2[t], eo, eh * sp[base + 2]);
                        o3[t] = fmaf(o3[t], eo, eh * sp[base + 3]);
                        l_run[t] = fmaf(l_run[t], eo, eh * l2);
                        m_run[t] = nm;
                    }
                }
            }
        }
        __syncthreads();
    }

    // Phase 2: Own-sequence private staged BF16 tokens inside their true page split
    int s0 = (pos_base >> 7) % seq_splits;
    int s1 = ((pos_base + seg_len - 1) >> 7) % seq_splits;
    if (seg_len > 0 && (split == s0 || split == s1)) {
        int total_vec = seg_len * 16;
        for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
            bool is_v = idx >= total_vec;
            int idx2 = is_v ? (idx - total_vec) : idx;
            int ti = idx2 >> 4;
            int vi = idx2 & 15;
            const __nv_bfloat16* base_ptr = (is_v ? v_stage : k_stage) + (((size_t)(seg_start + ti) * B_KV_HEADS) + kvh) * B_HEAD_DIM;
            uint4 val = __ldg(reinterpret_cast<const uint4*>(base_ptr) + vi);
            if (is_v) s_v[ti][vi] = val;
            else s_k[ti][vi] = val;
        }
        __syncthreads();

        if (warp_owner) {
            for (int j = 0; j < seg_len; ++j) {
                int pos_j = pos_base + j;
                if (((pos_j >> 7) % seq_splits) != split) continue;
                uint2 kp = reinterpret_cast<const uint2*>(s_k[j])[lane];
                uint2 vp = reinterpret_cast<const uint2*>(s_v[j])[lane];
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
                float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
                float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);

                #pragma unroll
                for (int t = 0; t < MR_SUB; ++t) {
                    int l = m_base + t;
                    if (l < seg_len && j <= l) {
                        int dist = l - j;
                        int r_idx = (dist < 1024) ? dist : 1024;
                        float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                        float score = b_warp_allreduce(dot) + b_eval_rel_bias(rel_bias, r_cur, rel_proj_t, sinks, seg_start + l, qh, dist);
                        float new_m = fmaxf(m_run[t], score);
                        float exp_old = (m_run[t] == -INFINITY) ? 0.0f : __expf(m_run[t] - new_m);
                        float exp_cur = __expf(score - new_m);
                        o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                        o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                        o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                        o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                        l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                        m_run[t] = new_m;
                    }
                }
            }
        }
    }

    if (warp_owner) {
        #pragma unroll
        for (int t = 0; t < MR_SUB; ++t) {
            int l = m_base + t;
            if (l < seg_len) {
                size_t base = ((size_t)(seg_start + l) * B_Q_HEADS + qh) * max_splits + split;
                float* dst = partial_out + base * B_HEAD_DIM + lane * 4;
                dst[0] = o0[t]; dst[1] = o1[t]; dst[2] = o2[t]; dst[3] = o3[t];
                if (lane == 0) {
                    partial_m[base] = m_run[t];
                    partial_l[base] = l_run[t];
                }
            }
        }
    }
}

void launch_multiseq_spec_attn_bf16_stage1(
    const __nv_bfloat16* q, const float* rel_bias,
    const __nv_bfloat16* r_cur, const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* k_stage, const __nv_bfloat16* v_stage,
    const int32_t* d_seq_block_tables, int max_global_pages, size_t swa_seq_stride,
    const int32_t* d_b_seq_slots, const int32_t* d_b_seg_start,
    const int32_t* d_b_seg_len, const int32_t* d_b_pos_base,
    int is_swa, int max_splits, int max_l_gt4, int B,
    float* partial_out, float* partial_m, float* partial_l,
    cudaStream_t stream
) {
    static const bool swa_int = []() {
        const char* ev = getenv("INKLING_SWA_INT");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    dim3 grid(B_KV_HEADS, max_splits, B);
    static const bool swa_mr2 = []() {
        const char* ev = getenv("INKLING_SWA_MR2");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    // R256: Exact-order MR_SUB=2 query parallelism when all L<=4 (warps 0..2 own q0..1, 3..5 own q2..3).
    if (!max_l_gt4 && swa_mr2) {
        if (swa_int) {
            multiseq_spec_attn_bf16_stage1_kernel<2, true><<<grid, 192, 0, stream>>>(
                q, rel_bias, r_cur, rel_proj_t, sinks, k_cache, v_cache, k_stage, v_stage, d_seq_block_tables, max_global_pages,
                swa_seq_stride, d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
                is_swa, max_splits, B, partial_out, partial_m, partial_l);
        } else {
            multiseq_spec_attn_bf16_stage1_kernel<2, false><<<grid, 192, 0, stream>>>(
                q, rel_bias, r_cur, rel_proj_t, sinks, k_cache, v_cache, k_stage, v_stage, d_seq_block_tables, max_global_pages,
                swa_seq_stride, d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
                is_swa, max_splits, B, partial_out, partial_m, partial_l);
        }
    } else if (swa_int) {
        multiseq_spec_attn_bf16_stage1_kernel<4, true><<<grid, 192, 0, stream>>>(
            q, rel_bias, r_cur, rel_proj_t, sinks, k_cache, v_cache, k_stage, v_stage, d_seq_block_tables, max_global_pages,
            swa_seq_stride, d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
            is_swa, max_splits, B, partial_out, partial_m, partial_l);
    } else {
        multiseq_spec_attn_bf16_stage1_kernel<4, false><<<grid, 192, 0, stream>>>(
            q, rel_bias, r_cur, rel_proj_t, sinks, k_cache, v_cache, k_stage, v_stage, d_seq_block_tables, max_global_pages,
            swa_seq_stride, d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
            is_swa, max_splits, B, partial_out, partial_m, partial_l);
    }
}

void launch_multiseq_spec_attn_kv12s_stage1(
    const __nv_bfloat16* q, const float* rel_bias,
    const __nv_bfloat16* r_cur, const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const Kv12sHead* k_heads, const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads, const Kv12sSpill* v_spills,
    const __nv_bfloat16* k_stage, const __nv_bfloat16* v_stage,
    const int32_t* d_seq_block_tables, int max_global_pages,
    const int32_t* d_b_seq_slots, const int32_t* d_b_seg_start,
    const int32_t* d_b_seg_len, const int32_t* d_b_pos_base,
    int max_splits, int max_l_gt4, int B,
    float* partial_out, float* partial_m, float* partial_l,
    cudaStream_t stream
) {
    static const bool pipe_kv12s = []() {
        const char* ev = getenv("INKLING_KV12S_PIPE");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    static const bool far2_kv12s = []() {
        const char* ev = getenv("INKLING_KV12S_FAR2");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    static const bool pingpong_kv12s = []() {
        const char* ev = getenv("INKLING_KV12S_PINGPONG");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    dim3 grid(B_KV_HEADS, max_splits, B);
    if (pipe_kv12s && far2_kv12s && pingpong_kv12s) {
        static const bool mr2_kv12s = []() {
            const char* ev = getenv("INKLING_KV12S_MR2");
            return !(ev && ev[0] == '0' && ev[1] == '\0');
        }();
        if (max_l_gt4) {
            multiseq_spec_attn_kv12s_stage1_kernel<4, true, true, true, true><<<grid, 256, 0, stream>>>(
                q, rel_bias, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills, k_stage, v_stage,
                d_seq_block_tables, max_global_pages,
                d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
                max_splits, B, partial_out, partial_m, partial_l);
        } else if (mr2_kv12s) {
            // R256 (Astra C5 #2): Exact-order MR_SUB=2 query parallelism when all L<=4 (warps 0..2 own q0..1, 3..5 own q2..3).
            multiseq_spec_attn_kv12s_stage1_kernel<2, false, true, true, true><<<grid, 256, 0, stream>>>(
                q, rel_bias, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills, k_stage, v_stage,
                d_seq_block_tables, max_global_pages,
                d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
                max_splits, B, partial_out, partial_m, partial_l);
        } else {
            multiseq_spec_attn_kv12s_stage1_kernel<4, false, true, true, true><<<grid, 256, 0, stream>>>(
                q, rel_bias, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills, k_stage, v_stage,
                d_seq_block_tables, max_global_pages,
                d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
                max_splits, B, partial_out, partial_m, partial_l);
        }
    } else if (pipe_kv12s && far2_kv12s) {
        if (max_l_gt4) {
            multiseq_spec_attn_kv12s_stage1_kernel<4, true, true, true><<<grid, 256, 0, stream>>>(
                q, rel_bias, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills, k_stage, v_stage,
                d_seq_block_tables, max_global_pages,
                d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
                max_splits, B, partial_out, partial_m, partial_l);
        } else {
            multiseq_spec_attn_kv12s_stage1_kernel<4, false, true, true><<<grid, 256, 0, stream>>>(
                q, rel_bias, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills, k_stage, v_stage,
                d_seq_block_tables, max_global_pages,
                d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
                max_splits, B, partial_out, partial_m, partial_l);
        }
    } else if (pipe_kv12s) {
        if (max_l_gt4) {
            multiseq_spec_attn_kv12s_stage1_kernel<4, true, true><<<grid, 256, 0, stream>>>(
                q, rel_bias, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills, k_stage, v_stage,
                d_seq_block_tables, max_global_pages,
                d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
                max_splits, B, partial_out, partial_m, partial_l);
        } else {
            multiseq_spec_attn_kv12s_stage1_kernel<4, false, true><<<grid, 256, 0, stream>>>(
                q, rel_bias, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills, k_stage, v_stage,
                d_seq_block_tables, max_global_pages,
                d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
                max_splits, B, partial_out, partial_m, partial_l);
        }
    } else if (max_l_gt4) {
        multiseq_spec_attn_kv12s_stage1_kernel<4, true, false><<<grid, 256, 0, stream>>>(
            q, rel_bias, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills, k_stage, v_stage,
            d_seq_block_tables, max_global_pages,
            d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
            max_splits, B, partial_out, partial_m, partial_l);
    } else {
        multiseq_spec_attn_kv12s_stage1_kernel<4, false, false><<<grid, 256, 0, stream>>>(
            q, rel_bias, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills, k_stage, v_stage,
            d_seq_block_tables, max_global_pages,
            d_b_seq_slots, d_b_seg_start, d_b_seg_len, d_b_pos_base,
            max_splits, B, partial_out, partial_m, partial_l);
    }
}

// Accepted-only global KV12S commit: ZERO rejected tokens ever touch KV12S or spill counters!
__global__ void multiseq_commit_kv12s_kernel(
    const __nv_bfloat16* __restrict__ k_stage, // [T, 8, 128]
    const __nv_bfloat16* __restrict__ v_stage,
    Kv12sHead* __restrict__ k_heads,
    Kv12sSpill* __restrict__ k_spill_pool,
    int32_t* __restrict__ k_spill_cnt,
    int32_t* __restrict__ k_spill_overflow,
    Kv12sHead* __restrict__ v_heads,
    Kv12sSpill* __restrict__ v_spill_pool,
    int32_t* __restrict__ v_spill_cnt,
    int32_t* __restrict__ v_spill_overflow,
    int max_spill_slots,
    const int32_t* __restrict__ d_seq_block_tables,
    int max_global_pages,
    const int32_t* __restrict__ d_b_seq_slots,
    const int32_t* __restrict__ d_b_seg_start,
    const int32_t* __restrict__ d_b_pos_base,
    const int32_t* __restrict__ d_b_accepted,
    int B
) {
    int kvh = blockIdx.x;
    int a = blockIdx.y;
    int b = blockIdx.z;
    if (b >= B || a >= d_b_accepted[b]) return;
    int is_v = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int seq = d_b_seq_slots[b];
    int src_tok = d_b_seg_start[b] + a;
    int pos = d_b_pos_base[b] + a;
    const int32_t* bt = d_seq_block_tables + (size_t)seq * max_global_pages;
    size_t slot = ((size_t)bt[pos >> 7] << 7) | (size_t)(pos & 127);
    size_t head_idx = slot * B_KV_HEADS + kvh;
    const __nv_bfloat16* src = (is_v ? v_stage : k_stage) + ((size_t)src_tok * B_KV_HEADS + kvh) * B_HEAD_DIM;
    uint2 bits = *reinterpret_cast<const uint2*>(src + lane * 4);
    if (is_v) kv12s_pack4_warp(bits, v_heads[head_idx], v_spill_pool, v_spill_cnt, v_spill_overflow, max_spill_slots);
    else kv12s_pack4_warp(bits, k_heads[head_idx], k_spill_pool, k_spill_cnt, k_spill_overflow, max_spill_slots);
}

// Accepted-only global BF16 KV commit (fallback when !use_kv12s)
__global__ void multiseq_commit_kv_global_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_stage, // [T, 1024]
    const __nv_bfloat16* __restrict__ v_stage,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_seq_block_tables,
    int max_global_pages,
    const int32_t* __restrict__ d_b_seq_slots,
    const int32_t* __restrict__ d_b_seg_start,
    const int32_t* __restrict__ d_b_pos_base,
    const int32_t* __restrict__ d_b_accepted,
    int B
) {
    int b = blockIdx.x;
    int a = blockIdx.y;
    if (b >= B || a >= d_b_accepted[b]) return;
    int tid = threadIdx.x; // 128 threads x uint4 (8 BF16) = 1024 BF16
    if (tid >= (B_KV_DIM / 8)) return;
    int seq = d_b_seq_slots[b];
    int src_tok = d_b_seg_start[b] + a;
    int pos = d_b_pos_base[b] + a;
    const int32_t* bt = d_seq_block_tables + (size_t)seq * max_global_pages;
    size_t dst_slot = ((size_t)bt[pos >> 7] << 7) | (size_t)(pos & 127);
    reinterpret_cast<uint4*>(k_cache + dst_slot * B_KV_DIM)[tid] =
        reinterpret_cast<const uint4*>(k_stage + (size_t)src_tok * B_KV_DIM)[tid];
    reinterpret_cast<uint4*>(v_cache + dst_slot * B_KV_DIM)[tid] =
        reinterpret_cast<const uint4*>(v_stage + (size_t)src_tok * B_KV_DIM)[tid];
}

// 1-launch accepted-only SWA-2048 ring commit across ALL 40 local visits
__global__ void multiseq_commit_kv_swa_all40_kernel(
    const __nv_bfloat16* const* __restrict__ k_stage_ptrs, // [40]
    const __nv_bfloat16* const* __restrict__ v_stage_ptrs, // [40]
    __nv_bfloat16* const* __restrict__ swa_k_ptrs,         // [40]
    __nv_bfloat16* const* __restrict__ swa_v_ptrs,         // [40]
    size_t swa_seq_stride,                                 // RT_SWA_RING * RT_KV_DIM (elements)
    const int32_t* __restrict__ d_b_seq_slots,
    const int32_t* __restrict__ d_b_seg_start,
    const int32_t* __restrict__ d_b_pos_base,
    const int32_t* __restrict__ d_b_accepted,
    int B
) {
    int b = blockIdx.x;
    int a = blockIdx.y;
    int l_slot = blockIdx.z; // 0..39
    if (b >= B || l_slot >= 40 || a >= d_b_accepted[b]) return;
    int tid = threadIdx.x; // 128 threads x uint4 (8 BF16) = 1024 BF16
    if (tid >= (B_KV_DIM / 8)) return;
    int seq = d_b_seq_slots[b];
    int src_tok = d_b_seg_start[b] + a;
    int pos = d_b_pos_base[b] + a;
    size_t dst_slot = (size_t)seq * (swa_seq_stride / B_KV_DIM) + (size_t)(pos & B_SWA_MASK);
    reinterpret_cast<uint4*>(swa_k_ptrs[l_slot] + dst_slot * B_KV_DIM)[tid] =
        reinterpret_cast<const uint4*>(k_stage_ptrs[l_slot] + (size_t)src_tok * B_KV_DIM)[tid];
    reinterpret_cast<uint4*>(swa_v_ptrs[l_slot] + dst_slot * B_KV_DIM)[tid] =
        reinterpret_cast<const uint4*>(v_stage_ptrs[l_slot] + (size_t)src_tok * B_KV_DIM)[tid];
}

// 1-launch accepted-only SConv4 state commit across ALL 48 visits for ALL B sequences
__global__ void multiseq_commit_sconv_all48_kernel(
    float* const* __restrict__ state_dst_ptrs,       // [48] -> [max_seqs, 6656 * 3] AoS
    const float* const* __restrict__ hist_src_ptrs,  // [48] -> SoA K|V|A|M
    size_t st_seq_stride,                            // 6656 * 3
    const int32_t* __restrict__ d_b_seq_slots,
    const int32_t* __restrict__ d_b_seg_start,
    const int32_t* __restrict__ d_b_accepted,
    int T,
    int B
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x; // [0, 6656)
    int v = blockIdx.y;                             // [0, 48)
    int b = blockIdx.z;                             // [0, B)
    if (b >= B || v >= 48 || ch >= 6656) return;
    int acc = d_b_accepted[b];
    if (acc <= 0) return;
    int seq = d_b_seq_slots[b];
    int step_tok = d_b_seg_start[b] + acc - 1;
    float* dst = state_dst_ptrs[v] + (size_t)seq * st_seq_stride + (size_t)ch * 3;
    const float* hist = hist_src_ptrs[v];
    int seg_c, local_c;
    const float* seg_base;
    if (ch < 1024) {
        seg_c = 1024; local_c = ch;
        seg_base = hist;
    } else if (ch < 2048) {
        seg_c = 1024; local_c = ch - 1024;
        seg_base = hist + (size_t)T * 1024 * 3;
    } else if (ch < 4352) {
        seg_c = 2304; local_c = ch - 2048;
        seg_base = hist + (size_t)T * 2048 * 3;
    } else {
        seg_c = 2304; local_c = ch - 4352;
        seg_base = hist + (size_t)T * 4352 * 3;
    }
    const float* sh = seg_base + (size_t)step_tok * 3 * seg_c;
    dst[0] = sh[0 * seg_c + local_c];
    dst[1] = sh[1 * seg_c + local_c];
    dst[2] = sh[2 * seg_c + local_c];
}

void launch_multiseq_commit_kv12s(
    const __nv_bfloat16* k_stage, const __nv_bfloat16* v_stage,
    Kv12sHead* k_heads, Kv12sSpill* k_spill_pool, int32_t* k_spill_cnt, int32_t* k_spill_overflow,
    Kv12sHead* v_heads, Kv12sSpill* v_spill_pool, int32_t* v_spill_cnt, int32_t* v_spill_overflow,
    int max_spill_slots, const int32_t* d_seq_block_tables, int max_global_pages,
    const int32_t* d_b_seq_slots, const int32_t* d_b_seg_start,
    const int32_t* d_b_pos_base, const int32_t* d_b_accepted,
    int B, int max_acc, cudaStream_t stream
) {
    if (B <= 0 || max_acc <= 0) return;
    multiseq_commit_kv12s_kernel<<<dim3(B_KV_HEADS, max_acc, B), 64, 0, stream>>>(
        k_stage, v_stage, k_heads, k_spill_pool, k_spill_cnt, k_spill_overflow,
        v_heads, v_spill_pool, v_spill_cnt, v_spill_overflow, max_spill_slots,
        d_seq_block_tables, max_global_pages, d_b_seq_slots, d_b_seg_start, d_b_pos_base, d_b_accepted, B);
}

void launch_multiseq_commit_kv_global_bf16(
    const __nv_bfloat16* k_stage, const __nv_bfloat16* v_stage,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    const int32_t* d_seq_block_tables, int max_global_pages,
    const int32_t* d_b_seq_slots, const int32_t* d_b_seg_start,
    const int32_t* d_b_pos_base, const int32_t* d_b_accepted,
    int B, int max_acc, cudaStream_t stream
) {
    if (B <= 0 || max_acc <= 0) return;
    multiseq_commit_kv_global_bf16_kernel<<<dim3(B, max_acc), 128, 0, stream>>>(
        k_stage, v_stage, k_cache, v_cache, d_seq_block_tables, max_global_pages,
        d_b_seq_slots, d_b_seg_start, d_b_pos_base, d_b_accepted, B);
}

void launch_multiseq_commit_kv_swa_all40(
    const __nv_bfloat16* const* k_stage_ptrs, const __nv_bfloat16* const* v_stage_ptrs,
    __nv_bfloat16* const* swa_k_ptrs, __nv_bfloat16* const* swa_v_ptrs,
    size_t swa_seq_stride,
    const int32_t* d_b_seq_slots, const int32_t* d_b_seg_start,
    const int32_t* d_b_pos_base, const int32_t* d_b_accepted,
    int B, int max_acc, cudaStream_t stream
) {
    if (B <= 0 || max_acc <= 0) return;
    multiseq_commit_kv_swa_all40_kernel<<<dim3(B, max_acc, 40), 128, 0, stream>>>(
        k_stage_ptrs, v_stage_ptrs, swa_k_ptrs, swa_v_ptrs, swa_seq_stride,
        d_b_seq_slots, d_b_seg_start, d_b_pos_base, d_b_accepted, B);
}

void launch_multiseq_commit_sconv_all48(
    float* const* state_dst_ptrs, const float* const* hist_src_ptrs,
    size_t st_seq_stride,
    const int32_t* d_b_seq_slots, const int32_t* d_b_seg_start, const int32_t* d_b_accepted,
    int T, int B, cudaStream_t stream
) {
    if (B <= 0 || T <= 0) return;
    multiseq_commit_sconv_all48_kernel<<<dim3((6656 + 255) / 256, 48, B), 256, 0, stream>>>(
        state_dst_ptrs, hist_src_ptrs, st_seq_stride, d_b_seq_slots, d_b_seg_start, d_b_accepted, T, B);
}

} // namespace inkling
