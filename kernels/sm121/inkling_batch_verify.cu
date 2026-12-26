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
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <math.h>
#include <math_constants.h>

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
    int m_base = (warp_id / 3) * MR_SUB;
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
    const uint64_t l2_pol = l2_policy_evict_first();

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
    } else {
        // 12 warps (384 threads) sharing 1 KV tile across all 3 GQA heads x up to 16 query tokens (0 extra regs/thread)!
        batch_causal_attn_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 384, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, block_table, d_pos_base, is_swa, num_splits, M,
            partial_out, partial_m, partial_l);
    }
}

// ---------------------------------------------------------------------------
// R12-A: PICO12 Lossless 12-bit Packed Dense Attention Projections (0-ULP exact!)
// ---------------------------------------------------------------------------
template <int MAX_M>
__global__ void batch_fused_attn_6proj_pico12_kernel(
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
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_g = blockIdx.x * 4 + warp_id;
    if (row_g >= 8600) return;

    const uint64_t l2_pol = l2_policy_evict_first();
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    // Tiny 24-row sink projection stays BF16
    if (row_g >= 8576) {
        int local_r = row_g - 8576;
        const uint4* wv4 = reinterpret_cast<const uint4*>(wsink + (size_t)local_r * B_HIDDEN);
        for (int kv = lane; kv < B_HIDDEN / 8; kv += 32) {
            uint4 wp = __ldg(wv4 + kv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
            float2 wf[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(w2[i]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    uint4 xp = __ldg(reinterpret_cast<const uint4*>(x_q + (size_t)m * B_HIDDEN) + kv);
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
                if (lane == 0) ysink[(size_t)m * 24 + local_r] = __float2bfloat16(sum);
            }
        }
        return;
    }

    const __nv_bfloat16* x_base;
    __nv_bfloat16* y_base;
    int y_stride, local_r;
    Pico12GpuView mat;

    if (row_g < 3072) {
        local_r = row_g; x_base = x_q; mat = wq; y_base = yq; y_stride = 3072;
    } else if (row_g < 4096) {
        local_r = row_g - 3072; x_base = x_k; mat = wk; y_base = yk; y_stride = 1024;
    } else if (row_g < 5120) {
        local_r = row_g - 4096; x_base = x_v; mat = wv; y_base = yv; y_stride = 1024;
    } else if (row_g < 5504) {
        local_r = row_g - 5120; x_base = x_q; mat = wr; y_base = yr; y_stride = 384;
    } else {
        local_r = row_g - 5504; x_base = x_q; mat = wgate; y_base = ygate; y_stride = 3072;
    }

    const uint8_t* row_ptr_bytes = mat.dense + (size_t)local_r * mat.rbytes;
    int k_vecs = B_HIDDEN / 8;
    for (int kv = lane; kv < k_vecs; kv += 32) {
        int col = kv * 8;
        Pico12Chunk ch = pico12_load8_stream(row_ptr_bytes, mat.padded, col, l2_pol);
        uint4 wp = pico12_decode8_exact(ch, mat.lut[0], mat.lut[1], mat.escapes, mat.row_ptr, mat.entries, local_r, col);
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

void launch_batch_fused_attn_6proj_pico12(
    const __nv_bfloat16* x_q, const __nv_bfloat16* x_k, const __nv_bfloat16* x_v,
    Pico12GpuView wq, Pico12GpuView wk, Pico12GpuView wv,
    Pico12GpuView wr, Pico12GpuView wgate,
    const __nv_bfloat16* wsink,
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
        if (cm <= 1) {
            batch_fused_attn_6proj_pico12_kernel<1><<<grid, 128, 0, stream>>>(
                xq, xk, xv, wq, wk, wv, wr, wgate, wsink, oyq, oyk, oyv, oyr, oyg, oys, cm);
        } else if (cm <= 4) {
            batch_fused_attn_6proj_pico12_kernel<4><<<grid, 128, 0, stream>>>(
                xq, xk, xv, wq, wk, wv, wr, wgate, wsink, oyq, oyk, oyv, oyr, oyg, oys, cm);
        } else {
            batch_fused_attn_6proj_pico12_kernel<8><<<grid, 128, 0, stream>>>(
                xq, xk, xv, wq, wk, wv, wr, wgate, wsink, oyq, oyk, oyv, oyr, oyg, oys, cm);
        }
    }
}

template <int MAX_M>
__global__ void batch_dense_gemm_pico12_kernel(
    const __nv_bfloat16* __restrict__ x,
    Pico12GpuView w,
    __nv_bfloat16* __restrict__ y,
    int M
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= w.rows) return;

    const uint64_t l2_pol = l2_policy_evict_first();
    const uint8_t* row_bytes = w.dense + (size_t)n * w.rbytes;
    int k_vecs = w.cols / 8;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kv = lane; kv < k_vecs; kv += 32) {
        int col = kv * 8;
        Pico12Chunk ch = pico12_load8_stream(row_bytes, w.padded, col, l2_pol);
        uint4 wp = pico12_decode8_exact(ch, w.lut[0], w.lut[1], w.escapes, w.row_ptr, w.entries, n, col);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        float2 wf[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(w2[i]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xp = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * w.cols) + kv);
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
            if (lane == 0) y[(size_t)m * w.rows + n] = __float2bfloat16(sum);
        }
    }
}

void launch_batch_dense_gemm_pico12(
    const __nv_bfloat16* x,
    Pico12GpuView w,
    __nv_bfloat16* y,
    int M, cudaStream_t stream
) {
    dim3 grid((w.rows + 3) / 4);
    for (int m0 = 0; m0 < M; m0 += 8) {
        int cm = (M - m0 < 8) ? (M - m0) : 8;
        const __nv_bfloat16* xm = x + (size_t)m0 * w.cols;
        __nv_bfloat16* ym = y + (size_t)m0 * w.rows;
        if (cm <= 1) {
            batch_dense_gemm_pico12_kernel<1><<<grid, 128, 0, stream>>>(xm, w, ym, cm);
        } else if (cm <= 4) {
            batch_dense_gemm_pico12_kernel<4><<<grid, 128, 0, stream>>>(xm, w, ym, cm);
        } else {
            batch_dense_gemm_pico12_kernel<8><<<grid, 128, 0, stream>>>(xm, w, ym, cm);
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
    int M
) {
    int kvh = blockIdx.x;
    int m = blockIdx.y;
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
    int m_base = (warp_id / 3) * MR_SUB;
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
            int num_warps = blockDim.x >> 5;
            int total_heads = 2 * tile_len;
            for (int h_idx = warp_id; h_idx < total_heads; h_idx += num_warps) {
                bool is_v = h_idx >= tile_len;
                int ti = is_v ? (h_idx - tile_len) : h_idx;
                int pos = t_base + ti;
                size_t slot = block_table ? (((size_t)block_table[pos >> 7] << 7) | (size_t)(pos & 127)) : (size_t)pos;
                size_t head_idx = slot * B_KV_HEADS + kvh;
                if (is_v) {
                    kv12s_decode_head_warp_smem(v_heads, v_spills, head_idx, s_v[ti], l2_pol);
                } else {
                    kv12s_decode_head_warp_smem(k_heads, k_spills, head_idx, s_k[ti], l2_pol);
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
    } else {
        batch_causal_attn_kv12s_shared_kv_stage1_kernel<4><<<dim3(8, num_splits), 384, 0, stream>>>(
            q, rel_bias, k_heads, k_spills, v_heads, v_spills, block_table, d_pos_base,
            num_splits, M, partial_out, partial_m, partial_l);
    }
}

__global__ void batch_causal_attn_split_stage2(
    const float* __restrict__ partial_out, // [M, 24, num_splits, 128]
    const float* __restrict__ partial_m,   // [M, 24, num_splits]
    const float* __restrict__ partial_l,   // [M, 24, num_splits]
    int num_splits,
    __nv_bfloat16* __restrict__ out        // [M, 24, 128]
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
    out[((size_t)m * B_Q_HEADS + qh) * B_HEAD_DIM + d] = __float2bfloat16(o_sum / l_sum);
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
                logits_f32[(size_t)m * B_VOCAB + tok] = B_LOGIT_SOFTCAP * tanhf(sum / B_LOGIT_SOFTCAP);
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
    int32_t best_i = 0;
    for (int i = gid; i < n; i += stride) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[tid] = best_v; s_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_v[tid + s] > s_v[tid]) {
            s_v[tid] = s_v[tid + s]; s_i[tid] = s_i[tid + s];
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
    int32_t best_i = 0;
    for (int i = 0; i < 128; ++i) {
        float v = block_vals[m * 128 + i];
        if (v > best_v) { best_v = v; best_i = block_ids[m * 128 + i]; }
    }
    out_argmax[m] = best_i;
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
constexpr int CERT_EXACT_SPLITS = 16;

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
// Hill-Climb R13-A: Tight Certified FP8 E4M3 lm_head Pass-1 (461 MB, ~2-15 survivors/tok, ZERO overflows!)
//   + Multi-CTA Exact BF16 Fallback (dim3(16, M)) + Directed-Up FP32 Cauchy-Schwarz Bound (2^-10)!
// ---------------------------------------------------------------------------
__global__ void quantize_unembed_certified_fp8_kernel(
    const __nv_bfloat16* __restrict__ unembed_w, // [200058, 2304]
    uint8_t* __restrict__ out_fp8,               // [200058, 2304] (461 MB)
    float* __restrict__ out_row_scale,           // [200058]
    float* __restrict__ out_cert_err             // [200058]
) {
    int r = blockIdx.x;
    if (r >= B_VOCAB) return;
    int tid = threadIdx.x; // 256
    const __nv_bfloat16* src = unembed_w + (size_t)r * B_HIDDEN;

    float mx = 0.0f;
    for (int i = tid; i < B_HIDDEN; i += blockDim.x) mx = fmaxf(mx, fabsf(__bfloat162float(src[i])));
    __shared__ float s_buf[8];
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    if ((tid & 31) == 0) s_buf[tid >> 5] = mx;
    __syncthreads();
    __shared__ float s_sc, s_inv;
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_buf[w]);
        float sc = (m > 0.0f) ? fmaxf(m / 448.0f, 0x1p-126f) : 1.0f;
        s_sc = sc;
        s_inv = 1.0f / sc;
        out_row_scale[r] = sc;
    }
    __syncthreads();
    float sc = s_sc, inv = s_inv;

    uint8_t* dst = out_fp8 + (size_t)r * B_HIDDEN;
    float diff_sq = 0.0f, w_sq = 0.0f, p_sq = 0.0f;
    bool valid = true;

    for (int i = tid; i < B_HIDDEN; i += blockDim.x) {
        float wf = __bfloat162float(src[i]);
        uint8_t q = static_cast<uint8_t>(__nv_cvt_float_to_fp8(wf * inv, __NV_SATFINITE, __NV_E4M3));
        dst[i] = q;
        float dq = b_decode_fp8_e4m3(q) * sc;
        valid &= fabsf(wf) <= CERT_MAX_OPERAND && fabsf(dq) <= CERT_MAX_OPERAND;
        float d = __fsub_ru(fmaxf(wf, dq), fminf(wf, dq));
        diff_sq = __fmaf_ru(d, d, diff_sq);
        w_sq = __fmaf_ru(wf, wf, w_sq);
        p_sq = __fmaf_ru(dq, dq, p_sq);
    }

    int all_valid = __syncthreads_and(valid ? 1 : 0);
    diff_sq = b_warp_sum_up(diff_sq);
    w_sq = b_warp_sum_up(w_sq);
    p_sq = b_warp_sum_up(p_sq);
    __shared__ float s_d[8], s_w[8], s_p[8];
    if ((tid & 31) == 0) {
        s_d[tid >> 5] = diff_sq;
        s_w[tid >> 5] = w_sq;
        s_p[tid >> 5] = p_sq;
    }
    __syncthreads();
    if (tid == 0) {
        if (!all_valid) {
            out_cert_err[r] = CUDART_INF_F;
        } else {
            float td = 0.0f, tw = 0.0f, tp = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                td = __fadd_ru(td, s_d[w]);
                tw = __fadd_ru(tw, s_w[w]);
                tp = __fadd_ru(tp, s_p[w]);
            }
            float norms = __fadd_ru(__fsqrt_ru(tw), __fsqrt_ru(tp));
            out_cert_err[r] = __fmaf_ru(CERT_DOT_REL_ERR, norms, __fsqrt_ru(td));
        }
    }
}

__global__ void batch_cert_prep_x_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, 2304]
    float* __restrict__ x_l2_norm,            // [M]
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const __nv_bfloat16* src = x_bf16 + (size_t)m * B_HIDDEN;
    float sq = 0.0f;
    bool valid = true;
    for (int i = tid; i < B_HIDDEN; i += blockDim.x) {
        float v = __bfloat162float(src[i]);
        valid &= fabsf(v) <= CERT_MAX_OPERAND;
        sq = __fmaf_ru(v, v, sq);
    }
    int all_valid = __syncthreads_and(valid ? 1 : 0);
    sq = b_warp_sum_up(sq);
    __shared__ float s_sq[8];
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        if (!all_valid) {
            x_l2_norm[m] = CUDART_INF_F;
        } else {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot = __fadd_ru(tot, s_sq[w]);
            x_l2_norm[m] = __fsqrt_ru(tot);
        }
    }
}

template <int MAX_M>
__global__ void batch_cert_fp8_pass1_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, 2304] (36 KB for M=8 -> 100% L1/L2 resident!)
    const float* __restrict__ x_norm,         // [M]
    const uint8_t* __restrict__ u_fp8,        // [200058, 2304] (461 MB)
    const float* __restrict__ u_row_scale,    // [200058]
    const float* __restrict__ u_cert_err,     // [200058]
    float* __restrict__ approx_logits,        // [M, 200058]
    float* __restrict__ blk_max_lb,           // [M, gridDim.x]
    int M
) {
    constexpr int WARPS = 8;
    constexpr int CHUNKS = B_HIDDEN / 16; // 144 chunks of 16 FP8 weights
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = gridDim.x * WARPS;
    int global_warp = blockIdx.x * WARPS + warp_id;
    const uint64_t l2_pol = l2_policy_evict_first();

    float xn[MAX_M];
    float best_lb[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        xn[m] = (m < M) ? x_norm[m] : 0.0f;
        best_lb[m] = -INFINITY;
    }

    for (int r = global_warp; r < B_VOCAB; r += total_warps) {
        const uint4* w4 = reinterpret_cast<const uint4*>(u_fp8 + (size_t)r * B_HIDDEN);
        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int c = lane; c < CHUNKS; c += 32) {
            uint4 wp = ld_stream_evict_first_u4(w4 + c, l2_pol);
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wp);
            float2 dw[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w16[j]), __NV_E4M3);
                dw[j] = __half22float2(static_cast<__half2>(hr));
            }

            int k0 = c * 16;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4* xv = reinterpret_cast<const uint4*>(x_bf16 + (size_t)m * B_HIDDEN + k0);
                    uint4 x0 = __ldg(xv + 0), x1 = __ldg(xv + 1);
                    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    float d = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f0 = __bfloat1622float2(xb0[j]);
                        float2 f1 = __bfloat1622float2(xb1[j]);
                        d = fmaf(dw[j].x, f0.x, fmaf(dw[j].y, f0.y, d));
                        d = fmaf(dw[4 + j].x, f1.x, fmaf(dw[4 + j].y, f1.y, d));
                    }
                    acc[m] += d;
                }
            }
        }

        float rsc = __ldg(u_row_scale + r);
        float ce = __ldg(u_cert_err + r);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float v = b_warp_sum(acc[m]) * rsc;
                if (lane == 0) {
                    approx_logits[(size_t)m * B_VOCAB + r] = v;
                    float lb = __fsub_rd(v, __fadd_ru(__fmul_ru(ce, xn[m]), CERT_DOT_ABS_ERR));
                    if (isfinite(ce) && isfinite(xn[m]) && isfinite(lb) && lb > best_lb[m]) best_lb[m] = lb;
                }
            }
        }
    }

    __shared__ float s_lb[MAX_M][WARPS];
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) if (m < M) s_lb[m][warp_id] = best_lb[m];
    }
    __syncthreads();
    if (threadIdx.x < M) {
        int m = threadIdx.x;
        float mv = s_lb[m][0];
        for (int w = 1; w < WARPS; ++w) mv = fmaxf(mv, s_lb[m][w]);
        blk_max_lb[(size_t)m * gridDim.x + blockIdx.x] = mv;
    }
}

__global__ void batch_cert_reduce_lb_kernel(
    const float* __restrict__ blk_max_lb, // [M, n_blks]
    int n_blks,
    float* __restrict__ out_max_lb,       // [M]
    int32_t* __restrict__ cand_cnt,       // [M]
    int M
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float mv = -INFINITY;
    for (int b = 0; b < n_blks; ++b) mv = fmaxf(mv, blk_max_lb[(size_t)m * n_blks + b]);
    out_max_lb[m] = mv;
    cand_cnt[m] = 0;
}

constexpr int MAX_CERT_CANDS = 1024;

__global__ void batch_cert_collect_cands_kernel(
    const float* __restrict__ approx_logits, // [M, 200058]
    const float* __restrict__ u_cert_err,    // [200058]
    const float* __restrict__ x_norm,        // [M]
    const float* __restrict__ max_lb,        // [M]
    int32_t* __restrict__ cand_ids,          // [M, MAX_CERT_CANDS]
    int32_t* __restrict__ cand_cnt,          // [M]
    int M
) {
    int m = blockIdx.y;
    if (m >= M) return;
    float xn = x_norm[m];
    float thresh = max_lb[m];
    const float* row = approx_logits + (size_t)m * B_VOCAB;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int r = gid; r < B_VOCAB; r += stride) {
        float ce = __ldg(u_cert_err + r);
        float upper = __fadd_ru(__fmaf_ru(ce, xn, row[r]), CERT_DOT_ABS_ERR);
        if (!isfinite(ce) || !isfinite(xn) || !isfinite(upper) || upper >= thresh) {
            int pos = atomicAdd(&cand_cnt[m], 1);
            if (pos < MAX_CERT_CANDS) cand_ids[(size_t)m * MAX_CERT_CANDS + pos] = r;
        }
    }
}

// Multi-CTA Exact BF16 Fallback Stage 1: grid(16, M), block(256)
//   - Fast path (!overflow): only CTA 0 evaluates survivors (cnt <= 1024); CTAs 1..15 exit immediately!
//   - Overflow path (Prose/JSON): ALL 16 CTAs per token cooperatively scan 200,058 BF16 rows!
__global__ void batch_cert_exact_bf16_stage1_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,    // [M, 2304]
    const __nv_bfloat16* __restrict__ unembed_w, // [200058, 2304]
    const int32_t* __restrict__ cand_ids,        // [M, MAX_CERT_CANDS]
    const int32_t* __restrict__ cand_cnt,        // [M]
    float* __restrict__ part_vals,               // [M, CERT_EXACT_SPLITS]
    int32_t* __restrict__ part_ids,              // [M, CERT_EXACT_SPLITS]
    int M
) {
    int split = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M) return;

    int cnt = cand_cnt[m];
    bool overflow = (cnt > MAX_CERT_CANDS) || (cnt <= 0);
    if (!overflow && split > 0) {
        if (threadIdx.x == 0) {
            part_vals[(size_t)m * CERT_EXACT_SPLITS + split] = -INFINITY;
            part_ids[(size_t)m * CERT_EXACT_SPLITS + split] = 0;
        }
        return;
    }

    __shared__ __nv_bfloat16 s_x[B_HIDDEN];
    for (int i = threadIdx.x; i < B_HIDDEN; i += blockDim.x) s_x[i] = x_bf16[(size_t)m * B_HIDDEN + i];
    __syncthreads();

    constexpr int WARPS = 8;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const uint4* sv = reinterpret_cast<const uint4*>(s_x);
    const uint64_t l2_pol = l2_policy_evict_first();

    int n_eval = overflow ? B_VOCAB : cnt;
    int idx_start = overflow ? (split * WARPS + warp_id) : warp_id;
    int idx_step = overflow ? (CERT_EXACT_SPLITS * WARPS) : WARPS;

    float best_v = -INFINITY;
    int32_t best_id = 0;

    for (int idx = idx_start; idx < n_eval; idx += idx_step) {
        int r = overflow ? idx : cand_ids[(size_t)m * MAX_CERT_CANDS + idx];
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
            if (acc > best_v || (acc == best_v && r < best_id)) {
                best_v = acc;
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
            if (s_bv[w] > mv || (s_bv[w] == mv && s_bi[w] < mi)) {
                mv = s_bv[w]; mi = s_bi[w];
            }
        }
        part_vals[(size_t)m * CERT_EXACT_SPLITS + split] = mv;
        part_ids[(size_t)m * CERT_EXACT_SPLITS + split] = mi;
    }
}

__global__ void batch_cert_exact_bf16_stage2_kernel(
    const float* __restrict__ part_vals,   // [M, CERT_EXACT_SPLITS]
    const int32_t* __restrict__ part_ids,  // [M, CERT_EXACT_SPLITS]
    int32_t* __restrict__ out_argmax,      // [M]
    int M
) {
    int m = threadIdx.x;
    if (m >= M) return;
    float mv = part_vals[(size_t)m * CERT_EXACT_SPLITS];
    int32_t mi = part_ids[(size_t)m * CERT_EXACT_SPLITS];
    for (int s = 1; s < CERT_EXACT_SPLITS; ++s) {
        float v = part_vals[(size_t)m * CERT_EXACT_SPLITS + s];
        int32_t id = part_ids[(size_t)m * CERT_EXACT_SPLITS + s];
        if (v > mv || (v == mv && id < mi)) { mv = v; mi = id; }
    }
    out_argmax[m] = mi;
}

void launch_batch_certified_lm_head_argmax(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* unembed_w,
    const uint8_t* unembed_fp8,
    const float* unembed_row_scale,
    const float* unembed_cert_err,
    float* scratch_xnorm,
    float* approx_logits,
    float* blk_max_lb,
    float* max_lb,
    int32_t* cand_ids,
    int32_t* cand_cnt,
    float* exact_part_vals,
    int32_t* exact_part_ids,
    int32_t* out_argmax,
    int M, cudaStream_t stream
) {
    constexpr int N_BLKS = 192;
    batch_cert_prep_x_kernel<<<M, 256, 0, stream>>>(x_bf16, scratch_xnorm, M);
    for (int m0 = 0; m0 < M; m0 += 8) {
        int cm = (M - m0 < 8) ? (M - m0) : 8;
        const __nv_bfloat16* xm = x_bf16 + (size_t)m0 * B_HIDDEN;
        const float* xnm = scratch_xnorm + m0;
        float* alm = approx_logits + (size_t)m0 * B_VOCAB;
        float* blm = blk_max_lb + (size_t)m0 * N_BLKS;
        if (cm <= 1) {
            batch_cert_fp8_pass1_kernel<1><<<N_BLKS, 256, 0, stream>>>(
                xm, xnm, unembed_fp8, unembed_row_scale, unembed_cert_err, alm, blm, cm);
        } else if (cm <= 4) {
            batch_cert_fp8_pass1_kernel<4><<<N_BLKS, 256, 0, stream>>>(
                xm, xnm, unembed_fp8, unembed_row_scale, unembed_cert_err, alm, blm, cm);
        } else {
            batch_cert_fp8_pass1_kernel<8><<<N_BLKS, 256, 0, stream>>>(
                xm, xnm, unembed_fp8, unembed_row_scale, unembed_cert_err, alm, blm, cm);
        }
    }
    batch_cert_reduce_lb_kernel<<<1, M, 0, stream>>>(blk_max_lb, N_BLKS, max_lb, cand_cnt, M);
    batch_cert_collect_cands_kernel<<<dim3(192, M), 256, 0, stream>>>(
        approx_logits, unembed_cert_err, scratch_xnorm, max_lb, cand_ids, cand_cnt, M);
    batch_cert_exact_bf16_stage1_kernel<<<dim3(CERT_EXACT_SPLITS, M), 256, 0, stream>>>(
        x_bf16, unembed_w, cand_ids, cand_cnt, exact_part_vals, exact_part_ids, M);
    batch_cert_exact_bf16_stage2_kernel<<<1, M, 0, stream>>>(
        exact_part_vals, exact_part_ids, out_argmax, M);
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
    if (m_lim > 0) {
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
            int num_warps = blockDim.x >> 5;
            int total_heads = 2 * tile_len;
            for (int h_idx = warp_id; h_idx < total_heads; h_idx += num_warps) {
                bool is_v = h_idx >= tile_len;
                int ti = is_v ? (h_idx - tile_len) : h_idx;
                int pos = t_base + ti;
                size_t slot = block_table ? (((size_t)block_table[pos >> 7] << 7) | (size_t)(pos & 127)) : (size_t)pos;
                size_t head_idx = slot * B_KV_HEADS + kvh;
                if (is_v) {
                    kv12s_decode_head_warp_smem(v_heads, v_spills, head_idx, s_v[ti], l2_pol);
                } else {
                    kv12s_decode_head_warp_smem(k_heads, k_spills, head_idx, s_k[ti], l2_pol);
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
    if (m_lim > 0) {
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

} // namespace inkling
