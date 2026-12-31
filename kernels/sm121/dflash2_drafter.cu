// Native 3-Layer Inkling-2-Mini DFlash2 / DSpark Speculative Drafter + Hot-Vocab FP8 Head (sm_121a)
//
// Exact architecture matching `~/inkling2/hf/mtp.safetensors` & `config.json:mtp_config`:
//   - 3 BF16 Transformer layers (hidden=2304, Q=24, KV=8, head_dim=128, MLP=9216, RoPE theta=1e6)
//   - Target feature taps at logical visits {5, 23, 41, 48} mixed via softmax(fuse_weight) [4, 4]
//   - Per-layer context KV injection (k_proj_ctx + k_norm_ctx + RoPE, v_proj_ctx)
//   - Block-8 parallel drafting ([anchor_embed_norm, mask_embed x 7]) + Markov RNN head (rank=256)
//   - Hot-Vocab FP8 E4M3 draft lm_head (49,152 BPE tokens + 58 special tokens = 49,210 rows = 113 MiB)
//     -> ~0.55 ms per draft position, ~5.5 ms total for 7 draft tokens!
//   - Target verification ALWAYS uses exact 200,058 BF16 unembed -> 100% LOSSLESS greedy parity!

#include "inkling_sm121.h"
#include "inkling_l2.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <atomic>
#include <type_traits>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <vector>

namespace inkling {

constexpr int D_HIDDEN = 2304;
constexpr int D_INTER = 9216;
constexpr int D_Q_HEADS = 24;
constexpr int D_KV_HEADS = 8;
constexpr int D_HEAD_DIM = 128;
constexpr int D_Q_DIM = 3072;
constexpr int D_KV_DIM = 1024;
constexpr int D_LAYERS = 3;
constexpr int D_BLOCK = 8;
constexpr int D_MARKOV_RANK = 256;
constexpr int D_FULL_VOCAB = 200058;
constexpr float D_RMS_EPS = 1e-6f;
constexpr float D_ROPE_THETA = 1000000.0f;

void launch_dense_gemm_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    int M, int N, int K, int variant, cudaStream_t stream
);

__device__ __forceinline__ float d_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float d_warp_allreduce(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    return v;
}

__device__ __forceinline__ float d_decode_fp8(uint8_t raw) {
    return __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3));
}

// Quantize frequency-sorted hot-vocab subset of unembed BF16 -> FP8 E4M3 + per-row FP32 scale ONCE at load time
__global__ void quantize_hot_vocab_fp8_kernel(
    const __nv_bfloat16* __restrict__ unembed, // [201024, 2304]
    const int32_t* __restrict__ hot_to_vocab,  // [hot_vocab_n]
    int hot_vocab_n,
    uint8_t* __restrict__ hot_fp8,             // [hot_vocab_n, 2304]
    float* __restrict__ hot_scale              // [hot_vocab_n]
) {
    int r = blockIdx.x;
    if (r >= hot_vocab_n) return;
    int tid = threadIdx.x; // 256
    int v_id = hot_to_vocab[r];

    const __nv_bfloat16* src = unembed + (size_t)v_id * D_HIDDEN;
    float mx = 0.0f;
    for (int i = tid; i < D_HIDDEN; i += blockDim.x) {
        mx = fmaxf(mx, fabsf(__bfloat162float(src[i])));
    }
    __shared__ float s_mx[8];
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float m = 1e-6f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_mx[w]);
        float sc = m / 448.0f;
        hot_scale[r] = sc;
        s_inv = 1.0f / sc;
    }
    __syncthreads();
    float inv = s_inv;
    uint8_t* dst = hot_fp8 + (size_t)r * D_HIDDEN;
    for (int i = tid; i < D_HIDDEN; i += blockDim.x) {
        float v = __bfloat162float(src[i]) * inv;
        dst[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }
}

// Mix 4 target features with softmax(fuse_weight)[row, 0..4] + RMSNorm * gamma
// Strided variant for R13-B M=256 prefill chunks (t_feats laid out as [4, src_stride, 2304])
__global__ void dflash_mix_ctx_strided_kernel(
    const float* __restrict__ t_feats,
    const float* __restrict__ alpha4,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_f32,
    int M, int src_stride, int src_off
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    float a0 = alpha4[0], a1 = alpha4[1], a2 = alpha4[2], a3 = alpha4[3];
    __shared__ float s_sq[8];
    float sq = 0.0f;
    for (int i = tid; i < D_HIDDEN; i += blockDim.x) {
        float v = a0 * t_feats[((size_t)0 * src_stride + src_off + m) * D_HIDDEN + i]
                + a1 * t_feats[((size_t)1 * src_stride + src_off + m) * D_HIDDEN + i]
                + a2 * t_feats[((size_t)2 * src_stride + src_off + m) * D_HIDDEN + i]
                + a3 * t_feats[((size_t)3 * src_stride + src_off + m) * D_HIDDEN + i];
        sq = fmaf(v, v, sq);
    }
    sq = d_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)D_HIDDEN + D_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < D_HIDDEN; i += blockDim.x) {
        float v = a0 * t_feats[((size_t)0 * src_stride + src_off + m) * D_HIDDEN + i]
                + a1 * t_feats[((size_t)1 * src_stride + src_off + m) * D_HIDDEN + i]
                + a2 * t_feats[((size_t)2 * src_stride + src_off + m) * D_HIDDEN + i]
                + a3 * t_feats[((size_t)3 * src_stride + src_off + m) * D_HIDDEN + i];
        float o = v * inv * __bfloat162float(gamma[i]);
        if (dst_bf16) dst_bf16[(size_t)m * D_HIDDEN + i] = __float2bfloat16(o);
        if (dst_f32)  dst_f32[(size_t)m * D_HIDDEN + i] = o;
    }
}

__global__ void dflash_mix_ctx_kernel(
    const float* __restrict__ t_feats,       // [4, M, 2304]
    const float* __restrict__ alpha4,        // [4]
    const __nv_bfloat16* __restrict__ gamma, // [2304]
    __nv_bfloat16* __restrict__ dst_bf16,    // [M, 2304] (may be null)
    float* __restrict__ dst_f32,             // [M, 2304] (may be null)
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    float a0 = alpha4[0], a1 = alpha4[1], a2 = alpha4[2], a3 = alpha4[3];

    __shared__ float s_sq[8];
    float sq = 0.0f;
    for (int i = tid; i < D_HIDDEN; i += blockDim.x) {
        float v = a0 * t_feats[((size_t)0 * M + m) * D_HIDDEN + i]
                + a1 * t_feats[((size_t)1 * M + m) * D_HIDDEN + i]
                + a2 * t_feats[((size_t)2 * M + m) * D_HIDDEN + i]
                + a3 * t_feats[((size_t)3 * M + m) * D_HIDDEN + i];
        sq = fmaf(v, v, sq);
    }
    sq = d_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)D_HIDDEN + D_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < D_HIDDEN; i += blockDim.x) {
        float v = a0 * t_feats[((size_t)0 * M + m) * D_HIDDEN + i]
                + a1 * t_feats[((size_t)1 * M + m) * D_HIDDEN + i]
                + a2 * t_feats[((size_t)2 * M + m) * D_HIDDEN + i]
                + a3 * t_feats[((size_t)3 * M + m) * D_HIDDEN + i];
        float o = v * inv * __bfloat162float(gamma[i]);
        if (dst_bf16) dst_bf16[(size_t)m * D_HIDDEN + i] = __float2bfloat16(o);
        if (dst_f32)  dst_f32[(size_t)m * D_HIDDEN + i] = o;
    }
}

// Per-head RMSNorm + NeoX RoPE (theta = 1e6) in-place on [M, n_heads, 128]
__global__ void dflash_head_rmsnorm_rope_kernel(
    __nv_bfloat16* __restrict__ x,          // [M, n_heads, 128]
    const __nv_bfloat16* __restrict__ norm, // [128]
    int pos_base,
    int M, int n_heads
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x; // 64 threads -> handles pairs (tid, tid+64)
    if (h >= n_heads || m >= M) return;

    __nv_bfloat16* row = x + ((size_t)m * n_heads + h) * D_HEAD_DIM;
    float v0 = __bfloat162float(row[tid]);
    float v1 = __bfloat162float(row[tid + 64]);

    __shared__ float s_sq[2];
    float sq = v0 * v0 + v1 * v1;
    sq = d_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((s_sq[0] + s_sq[1]) / (float)D_HEAD_DIM + D_RMS_EPS);

    v0 = v0 * inv * __bfloat162float(norm[tid]);
    v1 = v1 * inv * __bfloat162float(norm[tid + 64]);

    float pos = (float)(pos_base + m);
    float freq = powf(D_ROPE_THETA, -2.0f * (float)tid / (float)D_HEAD_DIM);
    float angle = pos * freq;
    float c = cosf(angle), s = sinf(angle);

    row[tid]      = __float2bfloat16(v0 * c - v1 * s);
    row[tid + 64] = __float2bfloat16(v1 * c + v0 * s);
}

// Build block-8 input: row 0 = embed_norm(embed[anchor_tok]), rows 1..7 = mask_embed
__global__ void dflash_build_block_input_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ embed_norm,
    const __nv_bfloat16* __restrict__ mask_embed,
    int anchor_tok,
    float* __restrict__ out_f32 // [8, 2304]
) {
    int m = blockIdx.x; // 0..7
    int tid = threadIdx.x;
    float* dst = out_f32 + (size_t)m * D_HIDDEN;
    if (m > 0) {
        for (int i = tid; i < D_HIDDEN; i += blockDim.x) dst[i] = __bfloat162float(mask_embed[i]);
        return;
    }
    const __nv_bfloat16* row = embed_table + (size_t)anchor_tok * D_HIDDEN;
    __shared__ float s_sq[8];
    float sq = 0.0f;
    for (int i = tid; i < D_HIDDEN; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        sq = fmaf(v, v, sq);
    }
    sq = d_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)D_HIDDEN + D_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < D_HIDDEN; i += blockDim.x) {
        dst[i] = __bfloat162float(row[i]) * inv * __bfloat162float(embed_norm[i]);
    }
}

// Draft Layer Attention over [ctx_KV (0..ctx_len-1) ; block_KV (0..7)] (bidirectional within block-8!)
// Grid: (8 KV heads, 8 block queries), Block: 32 threads (1 warp, GQA-3 shared KV!)
__global__ void dflash_block8_attn_kernel(
    const __nv_bfloat16* __restrict__ q_blk,    // [8, 24, 128]
    const __nv_bfloat16* __restrict__ k_blk,    // [8, 8, 128]
    const __nv_bfloat16* __restrict__ v_blk,    // [8, 8, 128]
    const __nv_bfloat16* __restrict__ k_ctx,    // [ctx_cap, 8, 128]
    const __nv_bfloat16* __restrict__ v_ctx,    // [ctx_cap, 8, 128]
    int ctx_len,
    int is_swa,
    __nv_bfloat16* __restrict__ out_blk         // [8, 24, 128]
) {
    int kvh = blockIdx.x;
    int m = blockIdx.y; // [0, 8)
    int lane = threadIdx.x;
    float inv_sqrt_d = 1.0f / sqrtf((float)D_HEAD_DIM);

    float q0[3], q1[3], q2[3], q3[3];
    float m_run[3], l_run[3];
    float o0[3], o1[3], o2[3], o3[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int qh = kvh * 3 + g;
        uint2 qp = *reinterpret_cast<const uint2*>(q_blk + ((size_t)m * D_Q_HEADS + qh) * D_HEAD_DIM + lane * 4);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
        float2 qa = __bfloat1622float2(qb[0]), qc = __bfloat1622float2(qb[1]);
        q0[g] = qa.x * inv_sqrt_d; q1[g] = qa.y * inv_sqrt_d;
        q2[g] = qc.x * inv_sqrt_d; q3[g] = qc.y * inv_sqrt_d;
        m_run[g] = -INFINITY; l_run[g] = 0.0f;
        o0[g] = o1[g] = o2[g] = o3[g] = 0.0f;
    }

    int ctx_start = (is_swa && ctx_len > 1024) ? (ctx_len - 1024) : 0;
    // 1. Attend to context KV [ctx_start .. ctx_len)
    for (int t = ctx_start; t < ctx_len; ++t) {
        size_t kv_off = ((size_t)t * D_KV_HEADS + kvh) * D_HEAD_DIM + lane * 4;
        uint2 kp = __ldg(reinterpret_cast<const uint2*>(k_ctx + kv_off));
        uint2 vp = __ldg(reinterpret_cast<const uint2*>(v_ctx + kv_off));
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
        float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
        float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot = fmaf(q0[g], ka.x, fmaf(q1[g], ka.y, fmaf(q2[g], kc.x, q3[g] * kc.y)));
            float sc = d_warp_allreduce(dot);
            float nm = fmaxf(m_run[g], sc);
            float eo = (m_run[g] == -INFINITY) ? 0.0f : __expf(m_run[g] - nm);
            float ec = __expf(sc - nm);
            o0[g] = fmaf(o0[g], eo, ec * va.x); o1[g] = fmaf(o1[g], eo, ec * va.y);
            o2[g] = fmaf(o2[g], eo, ec * vc.x); o3[g] = fmaf(o3[g], eo, ec * vc.y);
            l_run[g] = fmaf(l_run[g], eo, ec); m_run[g] = nm;
        }
    }
    // 2. Attend bidirectionally to all 8 block tokens [0..8)
    for (int b = 0; b < D_BLOCK; ++b) {
        size_t kv_off = ((size_t)b * D_KV_HEADS + kvh) * D_HEAD_DIM + lane * 4;
        uint2 kp = __ldg(reinterpret_cast<const uint2*>(k_blk + kv_off));
        uint2 vp = __ldg(reinterpret_cast<const uint2*>(v_blk + kv_off));
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
        float2 ka = __bfloat1622float2(k2[0]), kc = __bfloat1622float2(k2[1]);
        float2 va = __bfloat1622float2(v2[0]), vc = __bfloat1622float2(v2[1]);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot = fmaf(q0[g], ka.x, fmaf(q1[g], ka.y, fmaf(q2[g], kc.x, q3[g] * kc.y)));
            float sc = d_warp_allreduce(dot);
            float nm = fmaxf(m_run[g], sc);
            float eo = (m_run[g] == -INFINITY) ? 0.0f : __expf(m_run[g] - nm);
            float ec = __expf(sc - nm);
            o0[g] = fmaf(o0[g], eo, ec * va.x); o1[g] = fmaf(o1[g], eo, ec * va.y);
            o2[g] = fmaf(o2[g], eo, ec * vc.x); o3[g] = fmaf(o3[g], eo, ec * vc.y);
            l_run[g] = fmaf(l_run[g], eo, ec); m_run[g] = nm;
        }
    }

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int qh = kvh * 3 + g;
        float inv_l = 1.0f / l_run[g];
        __nv_bfloat16* dst = out_blk + ((size_t)m * D_Q_HEADS + qh) * D_HEAD_DIM + lane * 4;
        dst[0] = __float2bfloat16(o0[g] * inv_l);
        dst[1] = __float2bfloat16(o1[g] * inv_l);
        dst[2] = __float2bfloat16(o2[g] * inv_l);
        dst[3] = __float2bfloat16(o3[g] * inv_l);
    }
}

__global__ void dflash_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ dst,
    int n,
    __half* __restrict__ dst_h = nullptr
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        __nv_bfloat16 v = __float2bfloat16((g / (1.0f + expf(-g))) * u);
        dst[i] = v;
        if (dst_h) dst_h[i] = __float2half(__bfloat162float(v));
    }
}

__global__ void dflash_add_bf16_to_f32_kernel(float* __restrict__ acc, const __nv_bfloat16* __restrict__ delta, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] += __bfloat162float(delta[i]);
}

// Hill-Climb R8.5: Multi-SM Parallel Markov RNN Step (20x faster than 1-block!)
// Step 1: Pack joint [5120] BF16 = [state(256), w1[prev](256), hidden_i(2304), f_rnn(2304)]
__global__ void dflash_pack_joint_bf16_kernel(
    const float* __restrict__ rnn_state,
    const __nv_bfloat16* __restrict__ markov_w1,
    const int32_t* __restrict__ prev_tok_ptr,
    const __nv_bfloat16* __restrict__ hidden_i,
    const float* __restrict__ f_rnn,
    __nv_bfloat16* __restrict__ out_joint5120
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 5120) return;
    if (i < 256) {
        out_joint5120[i] = __float2bfloat16(rnn_state[i]);
    } else if (i < 512) {
        int prev = *prev_tok_ptr;
        out_joint5120[i] = markov_w1[(size_t)prev * D_MARKOV_RANK + (i - 256)];
    } else if (i < 512 + D_HIDDEN) {
        out_joint5120[i] = hidden_i[i - 512];
    } else {
        out_joint5120[i] = __float2bfloat16(f_rnn[i - (512 + D_HIDDEN)]);
    }
}

// Step 2: Apply bias + gate/cand/markov activations -> update rnn_state & write markov [256] BF16
__global__ void dflash_rnn_gates_kernel(
    const __nv_bfloat16* __restrict__ proj768,
    const __nv_bfloat16* __restrict__ bias768,
    float* __restrict__ rnn_state,
    __nv_bfloat16* __restrict__ out_markov256
) {
    int r = threadIdx.x; // 256
    float g = __bfloat162float(proj768[r])       + __bfloat162float(bias768[r]);
    float c = __bfloat162float(proj768[256 + r]) + __bfloat162float(bias768[256 + r]);
    float m = __bfloat162float(proj768[512 + r]) + __bfloat162float(bias768[512 + r]);
    float gate = 1.0f / (1.0f + expf(-g));
    float cand = tanhf(c);
    rnn_state[r] = gate * rnn_state[r] + (1.0f - gate) * cand;
    out_markov256[r] = __float2bfloat16(tanhf(m));
}

// Step 3: Add hidden_i + hidden_out_b to hidden_out @ markov
__global__ void dflash_add_hidden_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ h_eff,
    const __nv_bfloat16* __restrict__ hidden_i,
    const __nv_bfloat16* __restrict__ bias,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        h_eff[i] = __float2bfloat16(__bfloat162float(h_eff[i]) + __bfloat162float(hidden_i[i]) + __bfloat162float(bias[i]));
    }
}

__device__ __forceinline__ __half2 d_decode_fp8x2_h2(uint16_t packed) {
    __half2_raw h2raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3);
    return static_cast<__half2>(h2raw);
}

// Fast Hot-Vocab FP8 Draft Head (`hot_vocab_n` rows x `2304` FP8) with Blackwell FP8x2->__hfma2 + 8 warps/block!
__global__ void dflash_hot_vocab_fp8_argmax_stage1_kernel(
    const __nv_bfloat16* __restrict__ h_eff,  // [2304]
    const uint8_t* __restrict__ hot_fp8,      // [hot_vocab_n, 2304]
    const float* __restrict__ hot_scale,      // [hot_vocab_n]
    const int32_t* __restrict__ hot_to_vocab, // [hot_vocab_n]
    int hot_vocab_n,
    float* __restrict__ blk_vals,             // [gridDim.x]
    int32_t* __restrict__ blk_ids             // [gridDim.x]
) {
    __shared__ __half s_xh[D_HIDDEN];
    for (int i = threadIdx.x; i < D_HIDDEN; i += blockDim.x) {
        s_xh[i] = __float2half(__bfloat162float(h_eff[i]));
    }
    __syncthreads();

    constexpr int WARPS = 8;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = gridDim.x * WARPS;
    int global_warp = blockIdx.x * WARPS + warp_id;

    float best_v = -INFINITY;
    int32_t best_id = 0;

    for (int r = global_warp; r < hot_vocab_n; r += total_warps) {
        const uint4* w4 = reinterpret_cast<const uint4*>(hot_fp8 + (size_t)r * D_HIDDEN);
        float acc = 0.0f;
        // 2304 / 16 = 144 chunks -> 4.5 iters/lane; per-chunk __hfma2 -> float prevents any FP16 overflow!
        for (int c = lane; c < D_HIDDEN / 16; c += 32) {
            uint4 wp = __ldg(w4 + c);
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wp);
            const __half2* xh = reinterpret_cast<const __half2*>(s_xh + c * 16);
            __half2 h0 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                h0 = __hfma2(d_decode_fp8x2_h2(w16[j]), xh[j], h0);
            }
            float2 fh = __half22float2(h0);
            acc += fh.x + fh.y;
        }
        acc = d_warp_sum(acc) * hot_scale[r];
        if (lane == 0 && acc > best_v) {
            best_v = acc;
            best_id = hot_to_vocab[r];
        }
    }

    __shared__ float s_bv[WARPS];
    __shared__ int32_t s_bi[WARPS];
    if (lane == 0) { s_bv[warp_id] = best_v; s_bi[warp_id] = best_id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mv = s_bv[0]; int32_t mi = s_bi[0];
        for (int w = 1; w < WARPS; ++w) if (s_bv[w] > mv) { mv = s_bv[w]; mi = s_bi[w]; }
        blk_vals[blockIdx.x] = mv;
        blk_ids[blockIdx.x] = mi;
    }
}

__global__ void dflash_hot_vocab_argmax_stage2_kernel(
    const float* __restrict__ blk_vals,
    const int32_t* __restrict__ blk_ids,
    int n_blks,
    int32_t* __restrict__ out_tok
) {
    float mv = -INFINITY;
    int32_t mi = 0;
    for (int i = 0; i < n_blks; ++i) {
        if (blk_vals[i] > mv) { mv = blk_vals[i]; mi = blk_ids[i]; }
    }
    *out_tok = mi;
}

// ---------------------------------------------------------------------------
// DFlash2 Drafter Handle
// ---------------------------------------------------------------------------
struct DFlashLayerGpu {
    __nv_bfloat16* dflare_norm;
    __nv_bfloat16* input_ln;
    __nv_bfloat16* post_attn_ln;
    __nv_bfloat16* q_proj;
    __nv_bfloat16* k_proj;
    __nv_bfloat16* v_proj;
    __nv_bfloat16* o_proj;
    __nv_bfloat16* k_proj_ctx;
    __nv_bfloat16* v_proj_ctx;
    __nv_bfloat16* q_norm;
    __nv_bfloat16* k_norm;
    __nv_bfloat16* k_norm_ctx;
    __nv_bfloat16* gate_proj;
    __nv_bfloat16* up_proj;
    __nv_bfloat16* down_proj;
};

// ===========================================================================
// R11: 5-Layer `incoai/Inkling-2-Mini-DFlash2` Drafter
//   - Quantized FP8 E4M3 linears (fc, q/k/v/o, gate/up/down) -> 2x less DRAM!
//   - Exact 2-tap GroupedDynamicCausalConv (group_size=16, kernel_size=2, G=144)
//   - 32Q / 8KV attention (G=4): layers [1,3] global (theta=1e6), [0,2,4] SWA-2048 (theta=1e4)
//   - Batched 1-read 64K FP8 hot-vocab head (all 7 positions in ONE pass!)
//   - Exact Top-16 + Rank-256 Markov candidate_selector (after_correction softcap 30.0)
//   - Returns mean top1-top2 confidence margin for adaptive verify-width M!
// ===========================================================================
constexpr int D5_LAYERS = 5;
constexpr int D5_HIDDEN = 2304;
constexpr int D5_INTER = 6912;
constexpr int D5_Q_HEADS = 32;
constexpr int D5_KV_HEADS = 8;
constexpr int D5_HEAD_DIM = 128;
constexpr int D5_Q_DIM = 4096;
constexpr int D5_KV_DIM = 1024;
constexpr int D5_CONV_G = 144;       // 2304 / 16
constexpr int D5_CONV_PROJ = 576;    // 2 * 2 * 144
constexpr int D5_SWA_WIN = 2048;
constexpr int D5_SWA_RING = 4096; // 2x logical window for alias-free prefix-cache restore (Theorem 09)
constexpr int D5_SEL_RANK = 256;
constexpr int D5_SEL_TOPK = 16;
constexpr int D5_CODEBOOK_VOCAB = 201024;
constexpr int D5_MAX_ATTN_SPLITS = 16;
constexpr int D5_TOPK_CHUNKS = 96;  // R211: exact 2 waves across 48 GB10 SMs (eliminates 3rd partial tail wave!)
constexpr int D5_DRAFT_POS = 7;      // block positions 1..7 (legacy v5/v7/v8)
constexpr int D5_MAX_BLOCK = 16;     // Looped-DFlash2 block_size=16 (1 anchor + 15 draft slots)
constexpr int D5_MAX_DRAFT_POS = 15; // max draft slots across v5/v7/v8 (7) & Looped-DFlash2 (15)
constexpr int D5_LOOP_RANK = 64;     // Looped-DFlash2 gated_hidden_recurrence rank
constexpr int D5_LOOP_MAX_STEPS = 3; // Looped-DFlash2 step_emb rows [3, 2304]
constexpr float D5_DLOOP_THRESH = 0.94f; // matches spark-plug dactyl_dflash2_bridge.cu:3455
constexpr int D5_DLOOP_MIN_P = 6;
constexpr int D5_DLOOP_MAX_P = 11;

static float d5_dloop_thresh_env() {
    static float cached = -1.0f;
    if (cached < 0.0f) {
        const char* env = getenv("INKLING_D5_DLOOP_THRESH");
        float v = (env && env[0]) ? static_cast<float>(atof(env)) : D5_DLOOP_THRESH;
        if (!isfinite(v) || v < 0.0f || v > 1.0f) v = D5_DLOOP_THRESH;
        cached = v;
    }
    return cached;
}

static int d5_dloop_min_p_env() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("INKLING_D5_DLOOP_MIN_P");
        int v = (env && env[0]) ? atoi(env) : D5_DLOOP_MIN_P;
        if (v < 1) v = 1;
        if (v > D5_MAX_DRAFT_POS - 1) v = D5_MAX_DRAFT_POS - 1;
        cached = v;
    }
    return cached;
}

static int d5_dloop_max_p_env() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("INKLING_D5_DLOOP_MAX_P");
        int v = (env && env[0]) ? atoi(env) : D5_DLOOP_MAX_P;
        if (v < 1) v = 1;
        if (v > D5_MAX_DRAFT_POS - 1) v = D5_MAX_DRAFT_POS - 1;
        cached = v;
    }
    return cached;
}
constexpr int D5_PREFILL_CHUNK = 1024; // R15A batched cublasGemmEx chunk for dflash_inject_context
constexpr int D5_GRAPH_BUCKETS = 4;    // (g_splits, s_splits): (4,2), (4,4), (8,4), (16,4)
constexpr int D5_RECENT_CAP = 256;     // R246b: opt-in request-local cold vocab (1536 + 256 = 1792 <= 2048!)

// Dynamic per-step parameters read from device memory inside captured draft CUDA Graphs.
struct D5DraftDynState {
    int32_t anchor_tok;
    int32_t anchor_pos; // also ctx_len
    int32_t seq_slot;   // R222: sequence slot in [0, max_seqs)
    int32_t ms_mode;    // R222: 0 = solo full ctx_cap, 1 = multi-seq partitioned ms_global_cap
};

// Packed single-D2H output struct (92 bytes): zero extra cudaStreamSynchronize!
struct D5DraftOutput {
    int32_t tokens[D_BLOCK];         // [8]: [anchor_tok, d1..d7]
    float mean_margin;               // mean (top1 - top2) margin across draft positions
    float pos_probs[D5_DRAFT_POS];   // [7]: Top-16 softmax prob of chosen token per position
    float pos_margins[D5_DRAFT_POS]; // [7]: (top1 - top2) margin per position
};

// R16: Dynamic Best-First Markov Draft Tree (B <= 16, max depth 7 <= block_size - 1)
constexpr int D5_TREE_MAX_NODES = 16;
constexpr int D5_TREE_PQ_CAP = 64;

struct D5TreeDraftOutput {
    int32_t tokens[D5_TREE_MAX_NODES];    // [16]: tokens[0] = anchor_tok, tokens[m] = draft token at node m
    int8_t parent[D5_TREE_MAX_NODES];     // [16]: parent[0] = -1, 0 <= parent[m] < m
    int8_t depth[D5_TREE_MAX_NODES];      // [16]: depth[0] = 0, depth[m] = depth[parent[m]] + 1 <= 7
    uint16_t anc_mask[D5_TREE_MAX_NODES]; // [16]: anc_mask[0] = 1, anc_mask[m] = anc_mask[parent[m]] | (1u << m)
    float node_prob[D5_TREE_MAX_NODES];   // [16]: cumulative path probability (node_prob[0] = 1.0f)
    int32_t node_count;                   // optimal SpecDec++ prefix B in [1..max_nodes] (<= 16)
    float mean_margin;                    // mean (top1 - top2) margin across expanded evaluations
};

struct D5GraphEntry {
    bool valid;
    cudaGraphExec_t exec;
    const __nv_bfloat16* target_embed;
    const __nv_bfloat16* target_embed_norm;
    int g_splits;
    int s_splits;
    int draft_pos;
};

struct DFlashFp8Linear {
    uint8_t* w_fp8;   // [N, K]
    float* row_scale; // [N]
    int N;
    int K;
};

struct DFlashNvfp4Linear {
    uint8_t* w_fp4;     // [N, K / 2] (E2M1x2 packed)
    uint8_t* w_scale;   // [N, K / 16] (FP8 E4M3 block-16 scale)
    float* row_outer;   // [N] (per-row outer FP32 scale)
    int N;
    int K;
};

struct DFlash2V5LayerGpu {
    __nv_bfloat16* input_ln;
    __nv_bfloat16* post_attn_ln;
    DFlashFp8Linear q_proj;      // [4096, 2304] (when !all_nvfp4)
    DFlashFp8Linear k_proj;      // [1024, 2304]
    DFlashFp8Linear v_proj;      // [1024, 2304]
    DFlashFp8Linear o_proj;      // [2304, 4096]
    DFlashNvfp4Linear q_fp4;     // [4096, 2304] (when all_nvfp4)
    DFlashNvfp4Linear k_fp4;     // [1024, 2304]
    DFlashNvfp4Linear v_fp4;     // [1024, 2304]
    DFlashNvfp4Linear o_fp4;     // [2304, 4096]
    __nv_bfloat16* q_norm;       // [128]
    __nv_bfloat16* k_norm;       // [128]
    __nv_bfloat16* attn_conv_base; // [2, 2, 2304]
    __nv_bfloat16* attn_conv_proj; // [576, 2304] (when !all_nvfp4)
    DFlashFp8Linear attn_conv_proj_fp8; // [576, 2304] (when all_nvfp4)
    __nv_bfloat16* mlp_conv_base;  // [2, 2, 2304]
    __nv_bfloat16* mlp_conv_proj;  // [576, 2304] (when !all_nvfp4)
    DFlashFp8Linear mlp_conv_proj_fp8;  // [576, 2304] (when all_nvfp4)
    DFlashFp8Linear gate_proj;   // [6912, 2304] (when !use_nvfp4)
    DFlashFp8Linear up_proj;     // [6912, 2304]
    DFlashFp8Linear down_proj;   // [2304, 6912]
    DFlashNvfp4Linear gate_fp4;  // [6912, 2304] (when use_nvfp4)
    DFlashNvfp4Linear up_fp4;    // [6912, 2304]
    DFlashNvfp4Linear down_fp4;  // [2304, 6912]
    bool is_global;
    float rope_theta;
    int kv_cap;
    __nv_bfloat16* ctx_k;        // [kv_cap, 1024]
    __nv_bfloat16* ctx_v;        // [kv_cap, 1024]
    __nv_bfloat16* k_bf16_cache; // optional immutable [1024, 2304] cache (INKLING_D5_KVW_CACHE=1)
    __nv_bfloat16* v_bf16_cache; // optional immutable [1024, 2304] cache (INKLING_D5_KVW_CACHE=1)
};

struct DFlashDrafterGpu {
    bool loaded;
    bool is_v5;
    // --- Legacy v3 fields ---
    float* d_fuse_alpha;       // [4, 4] (softmaxed)
    __nv_bfloat16* mask_embed; // [2304]
    __nv_bfloat16* final_norm; // [2304]
    DFlashLayerGpu layers[D_LAYERS];
    __nv_bfloat16* mkv_dflare_norm;
    __nv_bfloat16* mkv_w1;
    __nv_bfloat16* mkv_rnn_proj_w;
    __nv_bfloat16* mkv_rnn_proj_b;
    __nv_bfloat16* mkv_hidden_out_w;
    __nv_bfloat16* mkv_hidden_out_b;
    // Hot-vocab FP8 / NVFP4 draft head (shared between v3 & v5)
    int hot_vocab_n;
    bool use_nvfp4;
    bool all_nvfp4;
    bool kvw_cache_enabled;
    uint8_t* hot_fp8;
    float* hot_scale;
    uint8_t* hot_fp4;
    uint8_t* hot_fp4_scale;
    float* hot_fp4_outer;
    int32_t* hot_to_vocab;
    __half* v5_x_h; // [8, 6912] FP16 scratch for Blackwell cvt.rn.f16x2.e2m1x2 + __hfma2
    // v3 KV cache
    int ctx_cap;
    int max_seqs;
    int ms_global_cap;
    __nv_bfloat16* ctx_k[D_LAYERS]; // [ctx_cap, 8, 128]
    __nv_bfloat16* ctx_v[D_LAYERS];
    // v3 scratchpads
    float* d_cur;            // [8, 2304]
    __nv_bfloat16* d_norm;   // [8, 2304]
    __nv_bfloat16* d_q;      // [8, 4096] (sized for v5 too!)
    __nv_bfloat16* d_k;      // [8, 1024]
    __nv_bfloat16* d_v;      // [8, 1024]
    __nv_bfloat16* d_attn;   // [8, 4096] (sized for v5 too!)
    __nv_bfloat16* d_wo;     // [8, 2304]
    __nv_bfloat16* d_gate;   // [8, 9216]
    __nv_bfloat16* d_up;     // [8, 9216]
    __nv_bfloat16* d_mlp;    // [8, 2304]
    float* d_f_rnn;          // [8, 2304]
    float* d_rnn_state;      // [256]
    __nv_bfloat16* d_joint5120; // [5120]
    __nv_bfloat16* d_proj768;   // [768]
    __nv_bfloat16* d_markov256; // [256]
    __nv_bfloat16* d_h_eff;  // [2304]
    float* d_blk_vals;       // [192]
    int32_t* d_blk_ids;      // [192]
    int32_t* d_draft_toks;   // [8]
    // --- R11 5-layer DFlash2 v5 fields ---
    __nv_bfloat16* v5_fc_bf16; // [2304, 9216] kept in BF16 (only runs in inject_context; preserves cross-tap scale fidelity!)
    __nv_bfloat16* v5_hidden_norm; // [2304]
    DFlash2V5LayerGpu v5_layers[D5_LAYERS];
    __nv_bfloat16* v5_sel_hidden_proj; // [256, 2304]
    __nv_bfloat16* v5_sel_pred_cb;     // [201024, 256]
    __nv_bfloat16* v5_sel_succ_cb;     // [201024, 256]
    float v5_softcap;
    int v5_mask_token_id;
    // v5 scratchpads
    __nv_bfloat16* v5_cat9216;   // [8, 9216]
    __nv_bfloat16* v5_ctx_hid;   // [8, 2304]
    __nv_bfloat16* v5_delta_w;   // [8, 576]
    __nv_bfloat16* v5_conv_out;  // [8, 2304]
    float* v5_part_out;          // [8, 32, 16, 128]
    float* v5_part_m;            // [8, 32, 16]
    float* v5_part_l;            // [8, 32, 16]
    float* v5_hot_logits;        // [7, hot_vocab_n]
    float* v5_topk_s1_vals;      // [7, 128, 16]
    int32_t* v5_topk_s1_ids;     // [7, 128, 16]
    float* v5_topk_vals;         // [7, 16]
    int32_t* v5_topk_ids;        // [7, 16]
    __nv_bfloat16* v5_h_proj;    // [7, 256]
    float* v5_mean_margin;       // [1]
    // --- R15A: cuBLAS batched inject_context + Draft CUDA Graphs + Per-Position Confidence ---
    cublasHandle_t cublas;
    bool pf_scratch_ready;
    __nv_bfloat16* pf_cat9216;   // [D5_PREFILL_CHUNK, 9216]
    __nv_bfloat16* pf_ctx_hid;   // [D5_PREFILL_CHUNK, 2304]
    __nv_bfloat16* pf_norm;      // [D5_PREFILL_CHUNK, 2304]
    __nv_bfloat16* pf_k;         // [D5_PREFILL_CHUNK, 1024]
    __nv_bfloat16* pf_v;         // [D5_PREFILL_CHUNK, 1024]
    __nv_bfloat16* pf_w_bf16;    // [1024, 2304] staging for FP8->BF16 K/V dequant
    D5DraftDynState* d_v5_state;
    D5DraftDynState* h_v5_state; // pinned host
    D5DraftOutput* d_v5_out;
    D5DraftOutput* h_v5_out;     // pinned host
    D5TreeDraftOutput* d_v5_tree_out;
    D5TreeDraftOutput* h_v5_tree_out; // pinned host
    const __nv_bfloat16* last_target_embed;
    const __nv_bfloat16* last_target_embed_norm;
    D5GraphEntry v5_graphs[D5_GRAPH_BUCKETS];
    float last_pos_probs[D5_DRAFT_POS];
    float last_pos_margins[D5_DRAFT_POS];
    bool last_conf_valid;
    // R246b: opt-in request-local 256-token cold vocab (INKLING_DFLASH2_RECENT_VOCAB=1)
    bool recent_vocab_enabled;
    // r258 (Apache-2.0, chafreaky/spark-plug@4d9ee1bf): opt-in batched recent-256 cold vocab (INKLING_D5_HOT_RECENT=1)
    bool batch_recent_enabled;
    const __nv_bfloat16* target_unembed_bf16;
    uint8_t* hot_vocab_mask;         // host [D_FULL_VOCAB]
    uint8_t* recent_seen_mask;       // host [D_FULL_VOCAB] O(n) dedup scratch
    int32_t* h_recent_ids;           // pinned host [D5_RECENT_CAP]
    int32_t* d_recent_ids;           // device [D5_RECENT_CAP]
    int32_t* h_recent_n;             // pinned host [1]
    int32_t* d_recent_n;             // device [1]
    float* d_recent_vals;            // device [D5_DRAFT_POS, D5_RECENT_CAP]
    int last_recent_n;
    int32_t last_recent_ids[D5_RECENT_CAP];

    // --- Apache-2.0 Looped-DFlash2 runtime config & weights (see THIRD_PARTY_NOTICES.md) ---
    int block_size;                  // 8 (legacy v5/v7/v8) or 16 (Looped-DFlash2)
    int draft_pos;                   // block_size - 1 (7 or 15)
    bool all_swa;                    // true => all 5 layers sliding_attention theta=1e4
    int swa_window;                  // 2048 default
    bool has_loop_ctrl;              // true when 86-tensor loop_controller.* loaded
    int loop_rank;                   // 64
    int loop_max_loops;              // 3
    float loop_h_blend;              // 0.5
    int dloop_passes;                // 0/1 => single-pass; 2 => 2-pass DLOOP + tree stitch
    __nv_bfloat16* loop_msg_norm;    // [2304] BF16
    __nv_bfloat16* loop_down;        // [64, 4608] BF16
    __nv_bfloat16* loop_forget_T;    // [64, 2304] BF16 transposed on load
    __nv_bfloat16* loop_gain_T;      // [64, 2304] BF16 transposed on load
    __nv_bfloat16* loop_step_emb;    // [3, 2304] BF16
    int32_t* d_loop_r;               // [1]
    int32_t* d_loop_pfx_len;         // [1]
    int32_t* d_loop_pfx_ids;         // [D5_MAX_DRAFT_POS]
    __nv_bfloat16* d_loop_prev_normed; // [D5_MAX_BLOCK, D5_HIDDEN] (post-final_norm for h_blend)
    __nv_bfloat16* d_loop_prev_x;      // [D5_MAX_BLOCK, D5_HIDDEN] (un-normed layer-5 residual for LoopController!)
    D5GraphEntry v5_loop_graphs[2][D5_GRAPH_BUCKETS]; // per-pass CUDA graphs (Pass-0 / Pass-1)
    float* d_loop_s1_tmp_vals;       // [7, D5_TOPK_CHUNKS, 16] tail staging for draft_pos=15
    int32_t* d_loop_s1_tmp_ids;      // [7, D5_TOPK_CHUNKS, 16]
    int32_t* d_loop_p0_tokens;       // [D5_MAX_BLOCK]
    float* d_loop_p0_probs;          // [D5_MAX_DRAFT_POS]
    float* d_loop_p0_margins;        // [D5_MAX_DRAFT_POS]
    float* d_loop_p0_mean_margin;    // [1]
    int32_t* d_loop_p0_topk_ids;     // [D5_MAX_DRAFT_POS, 16]
    float* d_loop_p0_topk_vals;      // [D5_MAX_DRAFT_POS, 16]
    __nv_bfloat16* d_loop_p0_h_proj; // [D5_MAX_DRAFT_POS, 256]
    float* d_loop_p1_mean_margin;    // [1]
    int32_t* d_loop_p1_topk_ids;     // [D5_MAX_DRAFT_POS, 16]
    float* d_loop_p1_topk_vals;      // [D5_MAX_DRAFT_POS, 16]
    __nv_bfloat16* d_loop_p1_h_proj; // [D5_MAX_DRAFT_POS, 256]
    int32_t* d_loop_p1_tokens;       // [D5_MAX_BLOCK]
    float* d_loop_p1_probs;          // [D5_MAX_DRAFT_POS]
    float* d_loop_p1_margins;        // [D5_MAX_DRAFT_POS]
    float loop_last_pos_probs[D5_MAX_DRAFT_POS];
    float loop_last_pos_margins[D5_MAX_DRAFT_POS];
    int32_t loop_last_tokens[D5_MAX_BLOCK];

    // R225: Batched multi-sequence DFlash2 proposal & context-append scratch (max_seqs <= 8)
    static constexpr int MAX_BATCH_SEQS = 8;
    int32_t* h_b_recent_ids;         // pinned host [MAX_BATCH_SEQS * D5_RECENT_CAP]
    int32_t* d_b_recent_ids;         // device [MAX_BATCH_SEQS * D5_RECENT_CAP]
    int32_t* h_b_recent_n;           // pinned host [MAX_BATCH_SEQS]
    int32_t* d_b_recent_n;           // device [MAX_BATCH_SEQS]
    float* b_recent_vals;            // device [MAX_BATCH_SEQS * D5_DRAFT_POS * D5_RECENT_CAP]
    int last_b_recent_n[MAX_BATCH_SEQS];
    int32_t last_b_recent_ids[MAX_BATCH_SEQS][D5_RECENT_CAP];
    bool b_ready;
    D5DraftDynState* d_b_state;      // [MAX_BATCH_SEQS]
    D5DraftDynState* h_b_state;      // pinned [MAX_BATCH_SEQS]
    D5DraftOutput* d_b_out;          // [MAX_BATCH_SEQS]
    D5DraftOutput* h_b_out;          // pinned [MAX_BATCH_SEQS]
    float* b_cur;                    // [MAX_BATCH_SEQS * 8, 2304]
    __nv_bfloat16* b_norm;           // [MAX_BATCH_SEQS * 8, 2304]
    __nv_bfloat16* b_conv_out;       // [MAX_BATCH_SEQS * 8, 2304]
    __nv_bfloat16* b_delta_w;        // [MAX_BATCH_SEQS * 8, D5_CONV_PROJ]
    __half* b_x_h;                   // [MAX_BATCH_SEQS * 8, 6912]
    __nv_bfloat16* b_q;              // [MAX_BATCH_SEQS * 8, 4096]
    __nv_bfloat16* b_k;              // [MAX_BATCH_SEQS * 8, 1024]
    __nv_bfloat16* b_v;              // [MAX_BATCH_SEQS * 8, 1024]
    __nv_bfloat16* b_attn;           // [MAX_BATCH_SEQS * 8, 4096]
    __nv_bfloat16* b_wo;             // [MAX_BATCH_SEQS * 8, 2304]
    __nv_bfloat16* b_gate;           // [MAX_BATCH_SEQS * 8, 9216]
    __nv_bfloat16* b_up;             // [MAX_BATCH_SEQS * 8, 9216]
    __nv_bfloat16* b_mlp;            // [MAX_BATCH_SEQS * 8, 2304]
    __nv_bfloat16* b_h_draft;        // [MAX_BATCH_SEQS * 7, 2304]
    __half* b_h_draft_h;             // [MAX_BATCH_SEQS * 7, 2304]
    float* b_part_out;               // [MAX_BATCH_SEQS * 8 * 32 * D5_MAX_ATTN_SPLITS * 128]
    float* b_part_m;                 // [MAX_BATCH_SEQS * 8 * 32 * D5_MAX_ATTN_SPLITS]
    float* b_part_l;                 // [MAX_BATCH_SEQS * 8 * 32 * D5_MAX_ATTN_SPLITS]
    float* b_topk_s1_vals;           // [MAX_BATCH_SEQS * 7 * D5_TOPK_CHUNKS * 16]
    int32_t* b_topk_s1_ids;          // [MAX_BATCH_SEQS * 7 * D5_TOPK_CHUNKS * 16]
    float* b_topk_vals;              // [MAX_BATCH_SEQS * 7 * 16]
    int32_t* b_topk_ids;             // [MAX_BATCH_SEQS * 7 * 16]
    __nv_bfloat16* b_h_proj;         // [MAX_BATCH_SEQS * 7, 256]
    // Batched context-append gather/scatter scratch (total_acc <= 64)
    __nv_bfloat16* b_inj_cat9216;    // [64, 9216]
    __nv_bfloat16* b_inj_hid;        // [64, 2304]
    __nv_bfloat16* b_inj_norm;       // [64, 2304]
    __half* b_inj_x_h;               // [64, 2304]
    __nv_bfloat16* b_inj_k;          // [64, 1024]
    __nv_bfloat16* b_inj_v;          // [64, 1024]
    int32_t* d_inj_src_tok;          // [64]
    int32_t* h_inj_src_tok;          // pinned [64]
    int32_t* d_inj_seq_slot;         // [64]
    int32_t* h_inj_seq_slot;         // pinned [64]
    int32_t* d_inj_pos;              // [64]
    int32_t* h_inj_pos;              // pinned [64]
    D5GraphEntry b_graphs[MAX_BATCH_SEQS][D5_GRAPH_BUCKETS];
};

static void* df_alloc_copy(const void* src, size_t nbytes, cudaStream_t stream) {
    if (nbytes == 0) return nullptr;
    void* p = nullptr;
    if (cudaMalloc(&p, nbytes) != cudaSuccess || !p) return nullptr;
    cudaError_t err = src
        ? cudaMemcpyAsync(p, src, nbytes, cudaMemcpyHostToDevice, stream)
        : cudaMemsetAsync(p, 0, nbytes, stream);
    if (err != cudaSuccess) {
        cudaFree(p);
        return nullptr;
    }
    return p;
}

extern __global__ void batch_rms_norm_f32_to_bf16_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ g,
    __nv_bfloat16* __restrict__ dst, int M, int hidden);

// ---------------------------------------------------------------------------
// R11 Kernels: 5-Layer DFlash2 FP8 Linears + DynConv + 32Q/8KV Attn + Selector
// ---------------------------------------------------------------------------
__global__ void d5_quantize_bf16_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ src, // [N, K]
    uint8_t* __restrict__ dst_fp8,         // [N, K]
    float* __restrict__ dst_scale,         // [N]
    int N, int K
) {
    int r = blockIdx.x;
    if (r >= N) return;
    int tid = threadIdx.x; // 256
    const __nv_bfloat16* row = src + (size_t)r * K;
    float mx = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        mx = fmaxf(mx, fabsf(__bfloat162float(row[i])));
    }
    __shared__ float s_mx[8];
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float m = 1e-6f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_mx[w]);
        float sc = m / 448.0f;
        dst_scale[r] = sc;
        s_inv = 1.0f / sc;
    }
    __syncthreads();
    float inv = s_inv;
    uint8_t* out = dst_fp8 + (size_t)r * K;
    for (int i = tid; i < K; i += blockDim.x) {
        out[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(__bfloat162float(row[i]) * inv, __NV_SATFINITE, __NV_E4M3));
    }
}

static DFlashFp8Linear d5_upload_quant_fp8(
    const void* host_bf16, int N, int K,
    __nv_bfloat16* d_tmp_bf16, cudaStream_t stream
) {
    DFlashFp8Linear out{};
    out.N = N;
    out.K = K;
    size_t n_elems = (size_t)N * K;
    cudaMalloc(&out.w_fp8, n_elems);
    cudaMalloc(&out.row_scale, (size_t)N * sizeof(float));
    cudaMemcpyAsync(d_tmp_bf16, host_bf16, n_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream);
    d5_quantize_bf16_to_fp8_kernel<<<N, 256, 0, stream>>>(d_tmp_bf16, out.w_fp8, out.row_scale, N, K);
    return out;
}

// ---------------------------------------------------------------------------
// R20.5: NVFP4 (E2M1 + block-16 FP8 E4M3 + per-row outer scale) Draft Kernels
//        100% lossless because target verifies every token in exact BF16/PICO12/KV12S.
// ---------------------------------------------------------------------------
__device__ __constant__ float kD5E2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ __half2 d5_decode_e2m1x2_h2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2raw = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed), __NV_E2M1);
    return static_cast<__half2>(h2raw);
#else
    return __floats2half2_rn(kD5E2M1Lut[packed & 0x0F], kD5E2M1Lut[(packed >> 4) & 0x0F]);
#endif
}

__device__ __forceinline__ uint8_t d5_encode_e2m1_rn(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    // Exact round-to-nearest-even midpoints for {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    uint8_t code;
    if (a <= 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a <= 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a <= 2.5f) code = 4u;
    else if (a < 3.5f) code = 5u;
    else if (a <= 5.0f) code = 6u;
    else code = 7u;
    return sign | code;
}

__global__ void d5_quantize_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_map, // nullable (for hot-vocab indexing into target_unembed)
    uint8_t* __restrict__ dst_fp4,       // [N, K / 2]
    uint8_t* __restrict__ dst_scale,     // [N, K / 16]
    float* __restrict__ dst_outer,       // [N]
    int N, int K
) {
    int r = blockIdx.x;
    if (r >= N) return;
    int tid = threadIdx.x; // 256
    int src_row = row_map ? row_map[r] : r;
    const __nv_bfloat16* row = src + (size_t)src_row * K;

    float mx = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        mx = fmaxf(mx, fabsf(__bfloat162float(row[i])));
    }
    __shared__ float s_mx[8];
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    __syncthreads();
    __shared__ float s_outer;
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_mx[w]);
        float outer = fmaxf(m / (6.0f * 448.0f), 1e-12f);
        dst_outer[r] = outer;
        s_outer = outer;
    }
    __syncthreads();

    float outer = s_outer;
    float inv_6outer = 1.0f / (6.0f * outer);
    int n_blks = K / 16;
    uint8_t* out_p = dst_fp4 + (size_t)r * (K / 2);
    uint8_t* out_s = dst_scale + (size_t)r * n_blks;

    for (int b = tid; b < n_blks; b += blockDim.x) {
        int k0 = b * 16;
        float vals[16];
        float bmx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = __bfloat162float(row[k0 + j]);
            vals[j] = v;
            bmx = fmaxf(bmx, fabsf(v));
        }
        uint8_t sc_raw = static_cast<uint8_t>(__nv_cvt_float_to_fp8(bmx * inv_6outer, __NV_SATFINITE, __NV_E4M3));
        out_s[b] = sc_raw;
        float sc = d_decode_fp8(sc_raw) * outer;
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = d5_encode_e2m1_rn(vals[2 * j] * inv_sc);
            uint8_t hi = d5_encode_e2m1_rn(vals[2 * j + 1] * inv_sc);
            out_p[b * 8 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

static DFlashNvfp4Linear d5_upload_quant_nvfp4(
    const void* host_bf16, int N, int K,
    __nv_bfloat16* d_tmp_bf16, cudaStream_t stream
) {
    DFlashNvfp4Linear out{};
    out.N = N;
    out.K = K;
    size_t n_elems = (size_t)N * K;
    if (cudaMalloc(&out.w_fp4, n_elems / 2) != cudaSuccess ||
        cudaMalloc(&out.w_scale, n_elems / 16) != cudaSuccess ||
        cudaMalloc(&out.row_outer, (size_t)N * sizeof(float)) != cudaSuccess ||
        cudaMemcpyAsync(d_tmp_bf16, host_bf16, n_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: NVFP4 alloc/copy failed for [%d, %d]\n", N, K);
        if (out.w_fp4) cudaFree(out.w_fp4);
        if (out.w_scale) cudaFree(out.w_scale);
        if (out.row_outer) cudaFree(out.row_outer);
        return DFlashNvfp4Linear{};
    }
    d5_quantize_bf16_to_nvfp4_kernel<<<N, 256, 0, stream>>>(
        d_tmp_bf16, nullptr, out.w_fp4, out.w_scale, out.row_outer, N, K);
    return out;
}

__device__ __forceinline__ float d5_dot16_nvfp4_h2_fast(
    const __half2 (&dw)[8],
    const __half* __restrict__ x_row
) {
    const uint4* xv = reinterpret_cast<const uint4*>(x_row);
    __half2 hacc = __float2half2_rn(0.0f);
    uint4 x0 = __ldg(xv + 0);
    const __half2* xh0 = reinterpret_cast<const __half2*>(&x0);
    #pragma unroll
    for (int j = 0; j < 4; ++j) hacc = __hfma2(dw[j], xh0[j], hacc);
    uint4 x1 = __ldg(xv + 1);
    const __half2* xh1 = reinterpret_cast<const __half2*>(&x1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) hacc = __hfma2(dw[4 + j], xh1[j], hacc);
    float2 f = __half22float2(hacc);
    return f.x + f.y;
}

__device__ __forceinline__ float d5_recompute_row_nvfp4_fp32(
    const uint2* __restrict__ w2,
    const uint8_t* __restrict__ ws,
    int n_blks,
    const __half* __restrict__ x_row,
    int lane
) {
    float acc32 = 0.0f;
    for (int b = lane; b < n_blks; b += 32) {
        uint2 wp = __ldg(w2 + b);
        float sc = d_decode_fp8(__ldg(ws + b));
        const uint4* xv = reinterpret_cast<const uint4*>(x_row + (b << 4));
        const __half2* xh0 = reinterpret_cast<const __half2*>(xv + 0);
        const __half2* xh1 = reinterpret_cast<const __half2*>(xv + 1);
        float blk = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t byte_w = static_cast<uint8_t>(wp.x >> (8 * j));
            float2 wf = __half22float2(d5_decode_e2m1x2_h2(byte_w));
            float2 xf = __half22float2(__ldg(xh0 + j));
            if (!isfinite(xf.x)) xf.x = 0.0f;
            if (!isfinite(xf.y)) xf.y = 0.0f;
            blk = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, blk));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t byte_w = static_cast<uint8_t>(wp.y >> (8 * j));
            float2 wf = __half22float2(d5_decode_e2m1x2_h2(byte_w));
            float2 xf = __half22float2(__ldg(xh1 + j));
            if (!isfinite(xf.x)) xf.x = 0.0f;
            if (!isfinite(xf.y)) xf.y = 0.0f;
            blk = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, blk));
        }
        acc32 = fmaf(blk, sc, acc32);
    }
    return d_warp_sum(acc32);
}

__global__ void d5_bf16_to_fp16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__bfloat162float(src[i]));
}

template <int MAX_M, int MIN_BLOCKS = 4>
__global__ __launch_bounds__(128, MIN_BLOCKS) void d5_linear_nvfp4_batched_kernel(
    const __half* __restrict__ x_h,        // [M, K] FP16 (100% L1/L2 resident!)
    const uint8_t* __restrict__ w_fp4,     // [N, K / 2]
    const uint8_t* __restrict__ w_scale,   // [N, K / 16]
    const float* __restrict__ row_outer,   // [N]
    int M, int N, int K,
    __nv_bfloat16* __restrict__ out_bf16   // [M, N]
) {
    constexpr int WARPS = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + warp_id;
    if (row >= N) return;

    int n_blks = K >> 4;
    const uint2* w2 = reinterpret_cast<const uint2*>(w_fp4 + (size_t)row * (K >> 1));
    const uint8_t* ws = w_scale + (size_t)row * n_blks;
    const uint64_t l2_pol = l2_policy_evict_first();

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = lane; b < n_blks; b += 32) {
        uint2 wp = ld_stream_evict_first_u2(w2 + b, l2_pol);
        float sc = d_decode_fp8(__ldg(ws + b));
        __half2 dw[8];
        dw[0] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x));
        dw[1] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> 8));
        dw[2] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> 16));
        dw[3] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> 24));
        dw[4] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y));
        dw[5] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> 8));
        dw[6] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> 16));
        dw[7] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> 24));

        int k0 = b << 4;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float blk_sum = d5_dot16_nvfp4_h2_fast(dw, x_h + (size_t)m * K + k0);
                acc[m] = fmaf(blk_sum, sc, acc[m]);
            }
        }
    }

    float outer = __ldg(row_outer + row);
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = d_warp_sum(acc[m]) * outer;
            if (__any_sync(0xFFFFFFFFu, !isfinite(v))) {
                v = d5_recompute_row_nvfp4_fp32(w2, ws, n_blks, x_h + (size_t)m * K, lane) * outer;
            }
            if (lane == 0) out_bf16[(size_t)m * N + row] = __float2bfloat16(v);
        }
    }
}

// R247a: Fused SwiGLU BF16 -> FP16 for M>16 single-pass drafter MLP (saves 2x weight DRAM read!).
__global__ void d5_swiglu_bf16_to_fp16_kernel(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __half* __restrict__ out_h,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = __bfloat162float(g[i]);
    if (!isfinite(gv)) gv = 0.0f;
    float uv = __bfloat162float(u[i]);
    if (!isfinite(uv)) uv = 0.0f;
    float sw = __bfloat162float(__float2bfloat16((gv / (1.0f + expf(-gv))) * uv));
    if (!isfinite(sw)) sw = 0.0f;
    sw = fminf(fmaxf(sw, -65504.0f), 65504.0f);
    out_h[i] = __float2half(sw);
}

__device__ __forceinline__ void d5_mma_m16n8k16_f16_f32(
    float (&acc)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1])
    );
#else
    (void)acc; (void)a; (void)b;
#endif
}

// R249b: Tensor Core m16n8k16 NVFP4 batched linear kernel (4 warps = 32 N-rows/CTA, M_tile = MT * 16).
// Safe FP16 scale fold: d_decode_fp8 <= 448.0, |e2m1| <= 6.0 => |e2m1 * sc| <= 2688.0 << 65504.0.
template <int MT>
__global__ __launch_bounds__(128, 4) void d5_linear_nvfp4_mma_kernel(
    const __half* __restrict__ x_h,        // [M, K] FP16
    const uint8_t* __restrict__ w_fp4,     // [N, K / 2]
    const uint8_t* __restrict__ w_scale,   // [N, K / 16]
    const float* __restrict__ row_outer,   // [N]
    int M, int N, int K,
    __nv_bfloat16* __restrict__ out_bf16   // [M, N]
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int n0 = (blockIdx.x * 4 + warp_id) * 8;
    int m0 = blockIdx.y * (MT * 16);
    if (n0 >= N || m0 >= M) return;

    int rn = n0 + g;
    bool rn_ok = (rn < N);
    int n_blks = K >> 4;
    const uint8_t* w_row = rn_ok ? (w_fp4 + (size_t)rn * (K >> 1)) : nullptr;
    const uint8_t* ws_row = rn_ok ? (w_scale + (size_t)rn * n_blks) : nullptr;

    float acc[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    for (int k_blk = 0; k_blk < n_blks; ++k_blk) {
        uint32_t b_frag[2] = {0u, 0u};
        if (rn_ok) {
            uint8_t byte0 = __ldg(w_row + k_blk * 8 + t);
            uint8_t byte1 = __ldg(w_row + k_blk * 8 + 4 + t);
            __half2 sc2 = __float2half2_rn(d_decode_fp8(__ldg(ws_row + k_blk)));
            __half2 h0 = __hmul2(d5_decode_e2m1x2_h2(byte0), sc2);
            __half2 h1 = __hmul2(d5_decode_e2m1x2_h2(byte1), sc2);
            b_frag[0] = *reinterpret_cast<const uint32_t*>(&h0);
            b_frag[1] = *reinterpret_cast<const uint32_t*>(&h1);
        }
        int k_off = k_blk << 4;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int rm0 = m0 + mt * 16 + g;
            int rm1 = rm0 + 8;
            uint32_t a_frag[4] = {0u, 0u, 0u, 0u};
            if (rm0 < M) {
                const __half* xp0 = x_h + (size_t)rm0 * K + k_off + t * 2;
                a_frag[0] = __ldg(reinterpret_cast<const uint32_t*>(xp0));
                a_frag[2] = __ldg(reinterpret_cast<const uint32_t*>(xp0 + 8));
            }
            if (rm1 < M) {
                const __half* xp1 = x_h + (size_t)rm1 * K + k_off + t * 2;
                a_frag[1] = __ldg(reinterpret_cast<const uint32_t*>(xp1));
                a_frag[3] = __ldg(reinterpret_cast<const uint32_t*>(xp1 + 8));
            }
            d5_mma_m16n8k16_f16_f32(acc[mt], a_frag, b_frag);
        }
    }

    int c0 = n0 + t * 2;
    int c1 = c0 + 1;
    float outer0 = (c0 < N) ? __ldg(row_outer + c0) : 0.0f;
    float outer1 = (c1 < N) ? __ldg(row_outer + c1) : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r0 = m0 + mt * 16 + g;
        int r1 = r0 + 8;
        if (r0 < M) {
            if (c0 < N) {
                float v = acc[mt][0] * outer0;
                if (!isfinite(v)) v = 0.0f;
                out_bf16[(size_t)r0 * N + c0] = __float2bfloat16(v);
            }
            if (c1 < N) {
                float v = acc[mt][1] * outer1;
                if (!isfinite(v)) v = 0.0f;
                out_bf16[(size_t)r0 * N + c1] = __float2bfloat16(v);
            }
        }
        if (r1 < M) {
            if (c0 < N) {
                float v = acc[mt][2] * outer0;
                if (!isfinite(v)) v = 0.0f;
                out_bf16[(size_t)r1 * N + c0] = __float2bfloat16(v);
            }
            if (c1 < N) {
                float v = acc[mt][3] * outer1;
                if (!isfinite(v)) v = 0.0f;
                out_bf16[(size_t)r1 * N + c1] = __float2bfloat16(v);
            }
        }
    }
}

static bool d5_mma_enabled() {
    static const bool en = []() {
        const char* ev = getenv("INKLING_D5_MMA");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    return en;
}

static bool d5_head_mma_enabled() {
    static const bool en = []() {
        const char* ev = getenv("INKLING_D5_HEAD_MMA");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    return en;
}

static void d5_launch_nvfp4_bf16(
    const __half* x_h, const DFlashNvfp4Linear& W, __nv_bfloat16* out, int M, cudaStream_t stream
) {
    if (d5_mma_enabled() && M >= 16 && (W.K & 15) == 0) {
        if (M <= 16) {
            dim3 grid((W.N + 31) / 32, 1);
            d5_linear_nvfp4_mma_kernel<1><<<grid, 128, 0, stream>>>(x_h, W.w_fp4, W.w_scale, W.row_outer, M, W.N, W.K, out);
        } else {
            static const bool mt4_en = []() {
                const char* ev = getenv("INKLING_D5_MT4");
                return !(ev && ev[0] == '0' && ev[1] == '\0');
            }();
            if (mt4_en && M > 32 && M <= 64) {
                dim3 grid((W.N + 31) / 32, 1);
                d5_linear_nvfp4_mma_kernel<4><<<grid, 128, 0, stream>>>(x_h, W.w_fp4, W.w_scale, W.row_outer, M, W.N, W.K, out);
            } else {
                dim3 grid((W.N + 31) / 32, (M + 31) / 32);
                d5_linear_nvfp4_mma_kernel<2><<<grid, 128, 0, stream>>>(x_h, W.w_fp4, W.w_scale, W.row_outer, M, W.N, W.K, out);
            }
        }
        return;
    }
    dim3 grid((W.N + 3) / 4);
    if (M <= 1) {
        d5_linear_nvfp4_batched_kernel<1, 4><<<grid, 128, 0, stream>>>(x_h, W.w_fp4, W.w_scale, W.row_outer, M, W.N, W.K, out);
    } else if (M <= 4) {
        d5_linear_nvfp4_batched_kernel<4, 4><<<grid, 128, 0, stream>>>(x_h, W.w_fp4, W.w_scale, W.row_outer, M, W.N, W.K, out);
    } else if (M <= 8) {
        d5_linear_nvfp4_batched_kernel<8, 4><<<grid, 128, 0, stream>>>(x_h, W.w_fp4, W.w_scale, W.row_outer, M, W.N, W.K, out);
    } else if (M <= 16) {
        d5_linear_nvfp4_batched_kernel<16, 4><<<grid, 128, 0, stream>>>(x_h, W.w_fp4, W.w_scale, W.row_outer, M, W.N, W.K, out);
    } else {
        // R247a: Single-pass 32-row tile halves DRAM reads vs 16-row loops (critical for B=4 C4 draft!).
        static const bool batch32_en = []() {
            const char* ev = getenv("INKLING_D5_BATCH32");
            return !(ev && ev[0] == '0' && ev[1] == '\0');
        }();
        if (batch32_en) {
            for (int m0 = 0; m0 < M; m0 += 32) {
                int ch = (M - m0 < 32) ? (M - m0) : 32;
                const __half* xp = x_h + (size_t)m0 * W.K;
                __nv_bfloat16* op = out + (size_t)m0 * W.N;
                if (ch <= 16) {
                    d5_linear_nvfp4_batched_kernel<16, 4><<<grid, 128, 0, stream>>>(xp, W.w_fp4, W.w_scale, W.row_outer, ch, W.N, W.K, op);
                } else {
                    d5_linear_nvfp4_batched_kernel<32, 2><<<grid, 128, 0, stream>>>(xp, W.w_fp4, W.w_scale, W.row_outer, ch, W.N, W.K, op);
                }
            }
        } else {
            for (int m0 = 0; m0 < M; m0 += 16) {
                int ch = (M - m0 < 16) ? (M - m0) : 16;
                const __half* xp = x_h + (size_t)m0 * W.K;
                __nv_bfloat16* op = out + (size_t)m0 * W.N;
                if (ch <= 8) {
                    d5_linear_nvfp4_batched_kernel<8, 4><<<grid, 128, 0, stream>>>(xp, W.w_fp4, W.w_scale, W.row_outer, ch, W.N, W.K, op);
                } else {
                    d5_linear_nvfp4_batched_kernel<16, 4><<<grid, 128, 0, stream>>>(xp, W.w_fp4, W.w_scale, W.row_outer, ch, W.N, W.K, op);
                }
            }
        }
    }
}

// R211: Fused NVFP4 gate + up + SwiGLU kernel (reads v5_x_h ONCE, writes FP16 directly to out_h!).
// Saves 10 launches/draft + eliminates d_up writes & dflash_swiglu_bf16_kernel.
template <int MAX_M>
__global__ __launch_bounds__(128, 2) void d5_mlp_gate_up_swiglu_nvfp4_kernel(
    const __half* __restrict__ x_h,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_scale, const float* __restrict__ g_outer,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_scale, const float* __restrict__ u_outer,
    int M, int N, int K,
    __half* __restrict__ out_h
) {
    constexpr int WARPS = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + warp_id;
    if (row >= N) return;

    int n_blks = K >> 4;
    const uint2* gw2 = reinterpret_cast<const uint2*>(wg_fp4 + (size_t)row * (K >> 1));
    const uint8_t* gws = wg_scale + (size_t)row * n_blks;
    const uint2* uw2 = reinterpret_cast<const uint2*>(wu_fp4 + (size_t)row * (K >> 1));
    const uint8_t* uws = wu_scale + (size_t)row * n_blks;
    const uint64_t l2_pol = l2_policy_evict_first();

    float acc_g[MAX_M], acc_u[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (int b = lane; b < n_blks; b += 32) {
        uint2 gp = ld_stream_evict_first_u2(gw2 + b, l2_pol);
        uint2 up = ld_stream_evict_first_u2(uw2 + b, l2_pol);
        float sg = d_decode_fp8(__ldg(gws + b));
        float su = d_decode_fp8(__ldg(uws + b));

        __half2 dgw[8], duw[8];
        dgw[0] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(gp.x));
        dgw[1] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(gp.x >> 8));
        dgw[2] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(gp.x >> 16));
        dgw[3] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(gp.x >> 24));
        dgw[4] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(gp.y));
        dgw[5] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(gp.y >> 8));
        dgw[6] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(gp.y >> 16));
        dgw[7] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(gp.y >> 24));

        duw[0] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(up.x));
        duw[1] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(up.x >> 8));
        duw[2] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(up.x >> 16));
        duw[3] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(up.x >> 24));
        duw[4] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(up.y));
        duw[5] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(up.y >> 8));
        duw[6] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(up.y >> 16));
        duw[7] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(up.y >> 24));

        int k0 = b << 4;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xv = reinterpret_cast<const uint4*>(x_h + (size_t)m * K + k0);
                uint4 x0 = __ldg(xv + 0), x1 = __ldg(xv + 1);
                const __half2* xh0 = reinterpret_cast<const __half2*>(&x0);
                const __half2* xh1 = reinterpret_cast<const __half2*>(&x1);
                __half2 hg = __float2half2_rn(0.0f), hu = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hg = __hfma2(dgw[j], xh0[j], hg);
                    hu = __hfma2(duw[j], xh0[j], hu);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hg = __hfma2(dgw[4 + j], xh1[j], hg);
                    hu = __hfma2(duw[4 + j], xh1[j], hu);
                }
                float2 fg = __half22float2(hg), fu = __half22float2(hu);
                acc_g[m] = fmaf(fg.x + fg.y, sg, acc_g[m]);
                acc_u[m] = fmaf(fu.x + fu.y, su, acc_u[m]);
            }
        }
    }

    float og = __ldg(g_outer + row);
    float ou = __ldg(u_outer + row);
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float vg = d_warp_sum(acc_g[m]) * og;
            float vu = d_warp_sum(acc_u[m]) * ou;
            if (__any_sync(0xFFFFFFFFu, !isfinite(vg))) {
                vg = d5_recompute_row_nvfp4_fp32(gw2, gws, n_blks, x_h + (size_t)m * K, lane) * og;
            }
            if (__any_sync(0xFFFFFFFFu, !isfinite(vu))) {
                vu = d5_recompute_row_nvfp4_fp32(uw2, uws, n_blks, x_h + (size_t)m * K, lane) * ou;
            }
            if (lane == 0) {
                float gv = isfinite(vg) ? __bfloat162float(__float2bfloat16(vg)) : 0.0f;
                float uv = isfinite(vu) ? __bfloat162float(__float2bfloat16(vu)) : 0.0f;
                float sw = __bfloat162float(__float2bfloat16((gv / (1.0f + expf(-gv))) * uv));
                if (!isfinite(sw)) sw = 0.0f;
                sw = fminf(fmaxf(sw, -65504.0f), 65504.0f);
                out_h[(size_t)m * N + row] = __float2half(sw);
            }
        }
    }
}

static void d5_launch_mlp_gate_up_swiglu_nvfp4(
    const __half* x_h, const DFlashNvfp4Linear& Wg, const DFlashNvfp4Linear& Wu,
    __half* out_h, int M, cudaStream_t stream
) {
    dim3 grid((Wg.N + 3) / 4);
    if (M <= 1) {
        d5_mlp_gate_up_swiglu_nvfp4_kernel<1><<<grid, 128, 0, stream>>>(
            x_h, Wg.w_fp4, Wg.w_scale, Wg.row_outer, Wu.w_fp4, Wu.w_scale, Wu.row_outer, M, Wg.N, Wg.K, out_h);
    } else if (M <= 4) {
        d5_mlp_gate_up_swiglu_nvfp4_kernel<4><<<grid, 128, 0, stream>>>(
            x_h, Wg.w_fp4, Wg.w_scale, Wg.row_outer, Wu.w_fp4, Wu.w_scale, Wu.row_outer, M, Wg.N, Wg.K, out_h);
    } else if (M <= 8) {
        d5_mlp_gate_up_swiglu_nvfp4_kernel<8><<<grid, 128, 0, stream>>>(
            x_h, Wg.w_fp4, Wg.w_scale, Wg.row_outer, Wu.w_fp4, Wu.w_scale, Wu.row_outer, M, Wg.N, Wg.K, out_h);
    } else {
        for (int m0 = 0; m0 < M; m0 += 16) {
            int ch = (M - m0 < 16) ? (M - m0) : 16;
            const __half* xp = x_h + (size_t)m0 * Wg.K;
            __half* op = out_h + (size_t)m0 * Wg.N;
            if (ch <= 8) {
                d5_mlp_gate_up_swiglu_nvfp4_kernel<8><<<grid, 128, 0, stream>>>(
                    xp, Wg.w_fp4, Wg.w_scale, Wg.row_outer, Wu.w_fp4, Wu.w_scale, Wu.row_outer, ch, Wg.N, Wg.K, op);
            } else {
                d5_mlp_gate_up_swiglu_nvfp4_kernel<16><<<grid, 128, 0, stream>>>(
                    xp, Wg.w_fp4, Wg.w_scale, Wg.row_outer, Wu.w_fp4, Wu.w_scale, Wu.row_outer, ch, Wg.N, Wg.K, op);
            }
        }
    }
}

// R20.5: Fused NVFP4 Hot-Vocab GEMV + Per-CTA Top-16 Extraction (FP32 cross-block accumulation!)
// Cuts 64K hot-vocab DRAM from 151 MB (FP8) -> 94.4 MB (NVFP4, -37.5%) with 2x __hfma2 ALU!
__device__ __forceinline__ void d5_warp_reduce_argmax(float& val, int32_t& idx);

__global__ __launch_bounds__(256, 2) void d5_hot_vocab_nvfp4_topk16_stage1_kernel(
    const __half* __restrict__ x_h,           // [7, K] FP16 (32 KiB, 100% L1/L2 hit!)
    const uint8_t* __restrict__ hot_fp4,      // [hot_vocab_n, K / 2]
    const uint8_t* __restrict__ hot_scale_blk,// [hot_vocab_n, K / 16]
    const float* __restrict__ hot_outer,      // [hot_vocab_n]
    const int32_t* __restrict__ hot_to_vocab, // [hot_vocab_n]
    int hot_vocab_n,
    int K,
    float* __restrict__ s1_vals,              // [7, num_chunks, 16]
    int32_t* __restrict__ s1_ids              // [7, num_chunks, 16]
) {
    constexpr int WARPS = 8;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_chunks = gridDim.x;
    int total_warps = num_chunks * WARPS;
    int global_warp = blockIdx.x * WARPS + warp_id;
    int warp_base = warp_id * D5_SEL_TOPK;

    __shared__ float s_wv[D5_DRAFT_POS][WARPS * D5_SEL_TOPK];
    __shared__ int32_t s_wi[D5_DRAFT_POS][WARPS * D5_SEL_TOPK];

    if (lane < D5_SEL_TOPK) {
        #pragma unroll
        for (int m = 0; m < D5_DRAFT_POS; ++m) {
            s_wv[m][warp_base + lane] = -INFINITY;
            s_wi[m][warp_base + lane] = INT32_MAX;
        }
    }
    __syncwarp();

    float min_v[D5_DRAFT_POS];
    int32_t min_id[D5_DRAFT_POS];
    int min_s[D5_DRAFT_POS];
    #pragma unroll
    for (int m = 0; m < D5_DRAFT_POS; ++m) {
        min_v[m] = -INFINITY;
        min_id[m] = INT32_MAX;
        min_s[m] = 0;
    }

    const uint64_t l2_pol = l2_policy_evict_first();
    const int n_blks = K >> 4;

    for (int row = global_warp; row < hot_vocab_n; row += total_warps) {
        const uint2* w2 = reinterpret_cast<const uint2*>(hot_fp4 + (size_t)row * (K >> 1));
        const uint8_t* ws = hot_scale_blk + (size_t)row * n_blks;
        float acc[D5_DRAFT_POS];
        #pragma unroll
        for (int m = 0; m < D5_DRAFT_POS; ++m) acc[m] = 0.0f;

        for (int b = lane; b < n_blks; b += 32) {
            uint2 wp = ld_stream_evict_first_u2(w2 + b, l2_pol);
            float sc = d_decode_fp8(__ldg(ws + b));
            __half2 dw[8];
            dw[0] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x));
            dw[1] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> 8));
            dw[2] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> 16));
            dw[3] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> 24));
            dw[4] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y));
            dw[5] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> 8));
            dw[6] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> 16));
            dw[7] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> 24));
            int k0 = b << 4;
            #pragma unroll
            for (int m = 0; m < D5_DRAFT_POS; ++m) {
                float blk_sum = d5_dot16_nvfp4_h2_fast(dw, x_h + (size_t)m * K + k0);
                acc[m] = fmaf(blk_sum, sc, acc[m]);
            }
        }

        float outer = __ldg(hot_outer + row);
        int32_t gid = __ldg(hot_to_vocab + row);
        #pragma unroll
        for (int m = 0; m < D5_DRAFT_POS; ++m) {
            float v = d_warp_sum(acc[m]) * outer;
            if (__any_sync(0xFFFFFFFFu, !isfinite(v))) {
                v = d5_recompute_row_nvfp4_fp32(w2, ws, n_blks, x_h + (size_t)m * K, lane) * outer;
            }
            if (lane == 0) {
                v = isfinite(v) ? v : (v > 0.0f ? INFINITY : -INFINITY);
                if (v > min_v[m] || (v == min_v[m] && gid < min_id[m])) {
                    int slot = warp_base + min_s[m];
                    s_wv[m][slot] = v;
                    s_wi[m][slot] = gid;
                    float nv = s_wv[m][warp_base];
                    int32_t ni = s_wi[m][warp_base];
                    int ns = 0;
                    #pragma unroll
                    for (int s = 1; s < D5_SEL_TOPK; ++s) {
                        float cv = s_wv[m][warp_base + s];
                        int32_t ci = s_wi[m][warp_base + s];
                        if (cv < nv || (cv == nv && ci > ni)) {
                            nv = cv; ni = ci; ns = s;
                        }
                    }
                    min_v[m] = nv;
                    min_id[m] = ni;
                    min_s[m] = ns;
                }
            }
        }
    }
    __syncthreads();

    if (warp_id < D5_DRAFT_POS) {
        int p = warp_id;
        float lv[4];
        int32_t li[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = lane + c * 32;
            lv[c] = s_wv[p][idx];
            li[c] = s_wi[p][idx];
        }
        int obase = (p * num_chunks + blockIdx.x) * D5_SEL_TOPK;
        for (int k = 0; k < D5_SEL_TOPK; ++k) {
            float bv = lv[0];
            int32_t bi = li[0];
            #pragma unroll
            for (int c = 1; c < 4; ++c) {
                if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) {
                    bv = lv[c];
                    bi = li[c];
                }
            }
            d5_warp_reduce_argmax(bv, bi);
            int32_t wi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if (lane == 0) {
                s1_vals[obase + k] = bv;
                s1_ids[obase + k] = wi;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (li[c] == wi) { lv[c] = -INFINITY; li[c] = INT32_MAX; }
            }
        }
    }
}

static bool d5_draft_nvfp4_enabled() {
    const char* env = getenv("INKLING_DRAFT_NVFP4");
    if (!env || !env[0]) return true;
    return !(strcmp(env, "0") == 0 || strcasecmp(env, "off") == 0 ||
             strcasecmp(env, "false") == 0 || strcasecmp(env, "no") == 0);
}

static bool d5_draft_all_nvfp4_enabled() {
    const char* env = getenv("INKLING_DFLASH2_ALL_NVFP4");
    if (!env || !env[0]) return true;
    return !(strcmp(env, "0") == 0 || strcasecmp(env, "off") == 0 ||
             strcasecmp(env, "false") == 0 || strcasecmp(env, "no") == 0);
}

static int d5_hot_vocab_cap() {
    const char* env = getenv("INKLING_DFLASH2_HOT_VOCAB_CAP");
    if (!env || !env[0]) return 0;
    int v = atoi(env);
    return (v > 0) ? v : 0;
}

__global__ void d5_dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ row_outer,
    __nv_bfloat16* __restrict__ w_bf16,
    int N, int K
) {
    int r = blockIdx.x;
    if (r >= N) return;
    float outer = __ldg(row_outer + r);
    int n_blks = K >> 4;
    const uint2* src = reinterpret_cast<const uint2*>(w_fp4 + (size_t)r * (K >> 1));
    const uint8_t* scs = w_scale + (size_t)r * n_blks;
    __nv_bfloat16* dst = w_bf16 + (size_t)r * K;
    for (int b = threadIdx.x; b < n_blks; b += blockDim.x) {
        uint2 wp = __ldg(src + b);
        float sc = d_decode_fp8(__ldg(scs + b)) * outer;
        int k0 = b << 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> (8 * j))));
            dst[k0 + 2 * j + 0] = __float2bfloat16(f.x * sc);
            dst[k0 + 2 * j + 1] = __float2bfloat16(f.y * sc);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> (8 * j))));
            dst[k0 + 8 + 2 * j + 0] = __float2bfloat16(f.x * sc);
            dst[k0 + 8 + 2 * j + 1] = __float2bfloat16(f.y * sc);
        }
    }
}

// Batched FP8 E4M3 linear: reads each FP8 weight row ONCE across all M tokens!
// Uses uint4 (16 FP8 weights) + L2::evict_first streaming + __nv_cvt_fp8x2_to_halfraw2 + __hfma2
// with per-chunk FP32 accumulation (zero FP16 overflow!).
template <int MAX_M, bool OUT_F32>
__global__ void d5_linear_fp8_batched_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, K]
    const uint8_t* __restrict__ w_fp8,         // [N, K]
    const float* __restrict__ row_scale,       // [N]
    int M, int N, int K,
    __nv_bfloat16* __restrict__ out_bf16,      // [M, N] if !OUT_F32
    float* __restrict__ out_f32                // [M, N] if OUT_F32
) {
    constexpr int WARPS = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + warp_id;
    if (row >= N) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_fp8 + (size_t)row * K);
    const uint64_t l2_pol = l2_policy_evict_first();
    int chunks = K / 16;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int c = lane; c < chunks; c += 32) {
        uint4 wp = ld_stream_evict_first_u4(w4 + c, l2_pol);
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wp);
        float2 dw[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dw[j] = __half22float2(static_cast<__half2>(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(w16[j]), __NV_E4M3)));
        }

        int k0 = c * 16;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)m * K + k0);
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

    float sc = __ldg(row_scale + row);
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = d_warp_sum(acc[m]) * sc;
            if (lane == 0) {
                if constexpr (OUT_F32) out_f32[(size_t)m * N + row] = v;
                else out_bf16[(size_t)m * N + row] = __float2bfloat16(v);
            }
        }
    }
}

static void d5_launch_fp8_bf16(
    const __nv_bfloat16* x, const DFlashFp8Linear& W, __nv_bfloat16* out, int M, cudaStream_t stream
) {
    dim3 grid((W.N + 3) / 4);
    if (M <= 1) {
        d5_linear_fp8_batched_kernel<1, false><<<grid, 128, 0, stream>>>(x, W.w_fp8, W.row_scale, M, W.N, W.K, out, nullptr);
    } else if (M <= 4) {
        d5_linear_fp8_batched_kernel<4, false><<<grid, 128, 0, stream>>>(x, W.w_fp8, W.row_scale, M, W.N, W.K, out, nullptr);
    } else if (M <= 8) {
        d5_linear_fp8_batched_kernel<8, false><<<grid, 128, 0, stream>>>(x, W.w_fp8, W.row_scale, M, W.N, W.K, out, nullptr);
    } else {
        static const int conv_m = []() {
            const char* ev = getenv("INKLING_D5_CONV_M32");
            if (ev && ev[0] == '0' && ev[1] == '\0') return 0;
            if (ev && ev[0] == '1' && ev[1] == '\0') return 1;
            return 2;
        }();
        if (conv_m == 2 && M <= 64) {
            if (M <= 32) {
                d5_linear_fp8_batched_kernel<32, false><<<grid, 128, 0, stream>>>(x, W.w_fp8, W.row_scale, M, W.N, W.K, out, nullptr);
            } else {
                d5_linear_fp8_batched_kernel<64, false><<<grid, 128, 0, stream>>>(x, W.w_fp8, W.row_scale, M, W.N, W.K, out, nullptr);
            }
        } else if (conv_m >= 1 && M <= 64) {
            for (int m0 = 0; m0 < M; m0 += 32) {
                int ch = (M - m0 < 32) ? (M - m0) : 32;
                const __nv_bfloat16* xp = x + (size_t)m0 * W.K;
                __nv_bfloat16* op = out + (size_t)m0 * W.N;
                if (ch <= 16) {
                    d5_linear_fp8_batched_kernel<16, false><<<grid, 128, 0, stream>>>(xp, W.w_fp8, W.row_scale, ch, W.N, W.K, op, nullptr);
                } else {
                    d5_linear_fp8_batched_kernel<32, false><<<grid, 128, 0, stream>>>(xp, W.w_fp8, W.row_scale, ch, W.N, W.K, op, nullptr);
                }
            }
        } else {
            for (int m0 = 0; m0 < M; m0 += 16) {
                int ch = (M - m0 < 16) ? (M - m0) : 16;
                const __nv_bfloat16* xp = x + (size_t)m0 * W.K;
                __nv_bfloat16* op = out + (size_t)m0 * W.N;
                if (ch <= 8) {
                    d5_linear_fp8_batched_kernel<8, false><<<grid, 128, 0, stream>>>(xp, W.w_fp8, W.row_scale, ch, W.N, W.K, op, nullptr);
                } else {
                    d5_linear_fp8_batched_kernel<16, false><<<grid, 128, 0, stream>>>(xp, W.w_fp8, W.row_scale, ch, W.N, W.K, op, nullptr);
                }
            }
        }
    }
}

// R210b: Exact-FP32 fused Q/K/V FP8 E4M3 kernel matching d5_linear_fp8_batched_kernel math bit-for-bit.
// Preserves full draft alpha while fusing 3 launches into 1 (1536 CTAs, -10 launches/draft).
template <int MAX_M>
__global__ __launch_bounds__(128, 2) void d5_linear_qkv_fp8_f32_kernel(
    const __nv_bfloat16* __restrict__ x,   // [M, D5_HIDDEN] BF16
    const uint8_t* __restrict__ wq_fp8, const float* __restrict__ sq,
    const uint8_t* __restrict__ wk_fp8, const float* __restrict__ sk,
    const uint8_t* __restrict__ wv_fp8, const float* __restrict__ sv,
    int M,
    __nv_bfloat16* __restrict__ out_q,     // [M, D5_Q_DIM]
    __nv_bfloat16* __restrict__ out_k,     // [M, D5_KV_DIM]
    __nv_bfloat16* __restrict__ out_v      // [M, D5_KV_DIM]
) {
    constexpr int WARPS = 4;
    constexpr int K = D5_HIDDEN;
    constexpr int CHUNKS = K / 16;
    constexpr int TOTAL_N = D5_Q_DIM + D5_KV_DIM + D5_KV_DIM; // 6144
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * WARPS + warp_id;
    if (g_row >= TOTAL_N) return;

    const uint8_t* w_base;
    const float* s_base;
    __nv_bfloat16* out_base;
    int out_stride;
    int r;
    if (g_row < D5_Q_DIM) {
        w_base = wq_fp8; s_base = sq; out_base = out_q; out_stride = D5_Q_DIM; r = g_row;
    } else if (g_row < D5_Q_DIM + D5_KV_DIM) {
        w_base = wk_fp8; s_base = sk; out_base = out_k; out_stride = D5_KV_DIM; r = g_row - D5_Q_DIM;
    } else {
        w_base = wv_fp8; s_base = sv; out_base = out_v; out_stride = D5_KV_DIM; r = g_row - (D5_Q_DIM + D5_KV_DIM);
    }

    const uint4* w4 = reinterpret_cast<const uint4*>(w_base + (size_t)r * K);
    const uint64_t l2_pol = l2_policy_evict_first();

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int c = lane; c < CHUNKS; c += 32) {
        uint4 wp = ld_stream_evict_first_u4(w4 + c, l2_pol);
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wp);
        float2 dw[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dw[j] = __half22float2(static_cast<__half2>(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(w16[j]), __NV_E4M3)));
        }

        int k0 = c * 16;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)m * K + k0);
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

    float sc = __ldg(s_base + r);
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = d_warp_sum(acc[m]) * sc;
            if (lane == 0) out_base[(size_t)m * out_stride + r] = __float2bfloat16(v);
        }
    }
}

static void d5_launch_qkv_fp8_f32(
    const __nv_bfloat16* x,
    const DFlashFp8Linear& Wq, const DFlashFp8Linear& Wk, const DFlashFp8Linear& Wv,
    __nv_bfloat16* out_q, __nv_bfloat16* out_k, __nv_bfloat16* out_v,
    int M, cudaStream_t stream
) {
    dim3 grid((D5_Q_DIM + D5_KV_DIM + D5_KV_DIM + 3) / 4); // 1536 CTAs
    if (M <= 1) {
        d5_linear_qkv_fp8_f32_kernel<1><<<grid, 128, 0, stream>>>(x, Wq.w_fp8, Wq.row_scale, Wk.w_fp8, Wk.row_scale, Wv.w_fp8, Wv.row_scale, M, out_q, out_k, out_v);
    } else if (M <= 4) {
        d5_linear_qkv_fp8_f32_kernel<4><<<grid, 128, 0, stream>>>(x, Wq.w_fp8, Wq.row_scale, Wk.w_fp8, Wk.row_scale, Wv.w_fp8, Wv.row_scale, M, out_q, out_k, out_v);
    } else if (M <= 8) {
        d5_linear_qkv_fp8_f32_kernel<8><<<grid, 128, 0, stream>>>(x, Wq.w_fp8, Wq.row_scale, Wk.w_fp8, Wk.row_scale, Wv.w_fp8, Wv.row_scale, M, out_q, out_k, out_v);
    } else {
        for (int m0 = 0; m0 < M; m0 += 16) {
            int ch = (M - m0 < 16) ? (M - m0) : 16;
            const __nv_bfloat16* xp = x + (size_t)m0 * Wq.K;
            __nv_bfloat16* oq = out_q + (size_t)m0 * D5_Q_DIM;
            __nv_bfloat16* ok = out_k + (size_t)m0 * D5_KV_DIM;
            __nv_bfloat16* ov = out_v + (size_t)m0 * D5_KV_DIM;
            if (ch <= 8) {
                d5_linear_qkv_fp8_f32_kernel<8><<<grid, 128, 0, stream>>>(xp, Wq.w_fp8, Wq.row_scale, Wk.w_fp8, Wk.row_scale, Wv.w_fp8, Wv.row_scale, ch, oq, ok, ov);
            } else {
                d5_linear_qkv_fp8_f32_kernel<16><<<grid, 128, 0, stream>>>(xp, Wq.w_fp8, Wq.row_scale, Wk.w_fp8, Wk.row_scale, Wv.w_fp8, Wv.row_scale, ch, oq, ok, ov);
            }
        }
    }
}

// Concatenate 4 target feature taps [4, count, 2304] -> [count, 9216] BF16
__global__ void d5_pack_4taps_bf16_kernel(
    const float* __restrict__ t_feats, // [4, count, 2304]
    __nv_bfloat16* __restrict__ out,   // [count, 9216]
    int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    int tap = blockIdx.z;
    if (m >= count || tap >= 4 || i >= D5_HIDDEN) return;
    float v = t_feats[((size_t)tap * count + m) * D5_HIDDEN + i];
    out[((size_t)m * 4 + tap) * D5_HIDDEN + i] = __float2bfloat16(v);
}

// RMSNorm BF16 -> BF16 (grid M, block 256)
__global__ void d5_rms_norm_bf16_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ dst,
    int M, int hidden
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)m * hidden;
    __nv_bfloat16* dr = dst + (size_t)m * hidden;
    __shared__ float s_sq[8];
    float sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sq = fmaf(v, v, sq);
    }
    sq = d_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)hidden + D_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < hidden; i += blockDim.x) {
        dr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * __bfloat162float(gamma[i]));
    }
}

// GroupedDynamicCausalConv (kernel_size = 2, group_size = 16, G = 144)
__global__ void d5_dyn_conv_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_kernel, // [2, 2, D]
    const __nv_bfloat16* __restrict__ delta_w,     // [N, 2, 2, G]
    int N, int D, int G, int group_size, int stage,
    __half* __restrict__ out_h = nullptr
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (d >= D || i >= N) return;
    int g = d / group_size;
    float w0 = __bfloat162float(base_kernel[(stage * 2 + 0) * D + d])
             + __bfloat162float(delta_w[((i * 2 + stage) * 2 + 0) * G + g]);
    float acc = w0 * __bfloat162float(x[(size_t)i * D + d]);
    if (i > 0) {
        float w1 = __bfloat162float(base_kernel[(stage * 2 + 1) * D + d])
                 + __bfloat162float(delta_w[((i * 2 + stage) * 2 + 1) * G + g]);
        acc += w1 * __bfloat162float(x[(size_t)(i - 1) * D + d]);
    }
    __nv_bfloat16 v = __float2bfloat16(acc);
    out[(size_t)i * D + d] = v;
    if (out_h) out_h[(size_t)i * D + d] = __float2half(__bfloat162float(v));
}

// Dequantize per-row-scaled FP8 E4M3 [N, K] -> BF16 [N, K] once per prefill chunk for cublasGemmEx.
__global__ void d5_dequant_fp8_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale,
    __nv_bfloat16* __restrict__ w_bf16,
    int N, int K
) {
    int r = blockIdx.x;
    if (r >= N) return;
    float sc = __ldg(row_scale + r);
    const uint8_t* src = w_fp8 + (size_t)r * K;
    __nv_bfloat16* dst = w_bf16 + (size_t)r * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        dst[i] = __float2bfloat16(d_decode_fp8(src[i]) * sc);
    }
}

static inline cublasStatus_t d5_cublas_gemm_bf16(
    cublasHandle_t cublas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M, int N, int K
) {
    float alpha = 1.0f, beta = 0.0f;
    return cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta,
        y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
    );
}

static bool d5_ensure_prefill_scratch(DFlashDrafterGpu* df) {
    if (df->pf_scratch_ready) return true;
    if (!df->cublas) {
        if (cublasCreate(&df->cublas) != CUBLAS_STATUS_SUCCESS) {
            df->cublas = nullptr;
            return false;
        }
    }
    cudaError_t err = cudaSuccess;
    if (!df->pf_cat9216) err = cudaMalloc(&df->pf_cat9216, (size_t)D5_PREFILL_CHUNK * 9216 * sizeof(__nv_bfloat16));
    if (err == cudaSuccess && !df->pf_ctx_hid) err = cudaMalloc(&df->pf_ctx_hid, (size_t)D5_PREFILL_CHUNK * D5_HIDDEN * sizeof(__nv_bfloat16));
    if (err == cudaSuccess && !df->pf_norm) err = cudaMalloc(&df->pf_norm, (size_t)D5_PREFILL_CHUNK * D5_HIDDEN * sizeof(__nv_bfloat16));
    if (err == cudaSuccess && !df->pf_k) err = cudaMalloc(&df->pf_k, (size_t)D5_PREFILL_CHUNK * D5_KV_DIM * sizeof(__nv_bfloat16));
    if (err == cudaSuccess && !df->pf_v) err = cudaMalloc(&df->pf_v, (size_t)D5_PREFILL_CHUNK * D5_KV_DIM * sizeof(__nv_bfloat16));
    if (err == cudaSuccess && !df->pf_w_bf16) err = cudaMalloc(&df->pf_w_bf16, (size_t)D5_KV_DIM * D5_HIDDEN * sizeof(__nv_bfloat16));
    if (err != cudaSuccess) {
        if (df->pf_cat9216) { cudaFree(df->pf_cat9216); df->pf_cat9216 = nullptr; }
        if (df->pf_ctx_hid) { cudaFree(df->pf_ctx_hid); df->pf_ctx_hid = nullptr; }
        if (df->pf_norm)    { cudaFree(df->pf_norm);    df->pf_norm = nullptr; }
        if (df->pf_k)       { cudaFree(df->pf_k);       df->pf_k = nullptr; }
        if (df->pf_v)       { cudaFree(df->pf_v);       df->pf_v = nullptr; }
        if (df->pf_w_bf16)  { cudaFree(df->pf_w_bf16);  df->pf_w_bf16 = nullptr; }
        cudaGetLastError();
        return false;
    }
    df->pf_scratch_ready = true;
    return true;
}

// Per-head RMSNorm + NeoX RoPE with configurable rope_theta (1e6 global / 1e4 sliding)
__device__ __forceinline__ void d5_head_rmsnorm_rope_body(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm,
    int pos_base,
    int M, int n_heads, float rope_theta
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x; // 64
    if (h >= n_heads || m >= M) return;
    __nv_bfloat16* row = x + ((size_t)m * n_heads + h) * D5_HEAD_DIM;
    float v0 = __bfloat162float(row[tid]);
    float v1 = __bfloat162float(row[tid + 64]);
    __shared__ float s_sq[2];
    float sq = d_warp_sum(v0 * v0 + v1 * v1);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((s_sq[0] + s_sq[1]) / (float)D5_HEAD_DIM + D_RMS_EPS);
    v0 = v0 * inv * __bfloat162float(norm[tid]);
    v1 = v1 * inv * __bfloat162float(norm[tid + 64]);
    float angle = (float)(pos_base + m) * powf(rope_theta, -2.0f * (float)tid / (float)D5_HEAD_DIM);
    float s, c;
    sincosf(angle, &s, &c);
    row[tid]      = __float2bfloat16(v0 * c - v1 * s);
    row[tid + 64] = __float2bfloat16(v1 * c + v0 * s);
}

__global__ void d5_head_rmsnorm_rope_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm,
    int pos_base,
    int M, int n_heads, float rope_theta
) {
    d5_head_rmsnorm_rope_body(x, norm, pos_base, M, n_heads, rope_theta);
}

__global__ void d5_head_rmsnorm_rope_dyn_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm,
    const D5DraftDynState* __restrict__ d_state,
    int M, int n_heads, float rope_theta
) {
    d5_head_rmsnorm_rope_body(x, norm, d_state->anchor_pos, M, n_heads, rope_theta);
}

__global__ void d5_write_ctx_kv_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int pos_base, int count, int kv_cap
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= D5_KV_DIM || t >= count) return;
    if (t < count - kv_cap) return;
    int slot = (pos_base + t) % kv_cap;
    k_cache[(size_t)slot * D5_KV_DIM + i] = k[(size_t)t * D5_KV_DIM + i];
    v_cache[(size_t)slot * D5_KV_DIM + i] = v[(size_t)t * D5_KV_DIM + i];
}

// Block-8 input: embed_norm(embed[anchor]) at row 0, embed_norm(embed[mask_token_id]) at rows 1..7
__device__ __forceinline__ void d5_build_block_input_body(
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ embed_norm,
    int anchor_tok,
    int mask_tok,
    float* __restrict__ out_f32 // [8, 2304]
) {
    int m = blockIdx.x; // 0..7
    int tid = threadIdx.x;
    int tok = (m == 0) ? anchor_tok : mask_tok;
    const __nv_bfloat16* row = embed_table + (size_t)tok * D5_HIDDEN;
    float* dst = out_f32 + (size_t)m * D5_HIDDEN;
    __shared__ float s_sq[8];
    float sq = 0.0f;
    for (int i = tid; i < D5_HIDDEN; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        sq = fmaf(v, v, sq);
    }
    sq = d_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)D5_HIDDEN + D_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < D5_HIDDEN; i += blockDim.x) {
        dst[i] = __bfloat162float(row[i]) * inv * __bfloat162float(embed_norm[i]);
    }
}

__global__ void d5_build_block_input_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ embed_norm,
    int anchor_tok,
    int mask_tok,
    float* __restrict__ out_f32 // [8, 2304]
) {
    d5_build_block_input_body(embed_table, embed_norm, anchor_tok, mask_tok, out_f32);
}

__global__ void d5_build_block_input_dyn_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ embed_norm,
    const D5DraftDynState* __restrict__ d_state,
    int mask_tok,
    float* __restrict__ out_f32 // [8, 2304]
) {
    d5_build_block_input_body(embed_table, embed_norm, d_state->anchor_tok, mask_tok, out_f32);
}

// 32Q / 8KV (G=4) Flash Split-K Attention over [ctx_KV ; blk_KV] (bidirectional within block-8,
// per-query sliding window 2048 for layers [0, 2, 4], global for [1, 3]).
// Grid: (8 KV heads, num_splits, 4 token-pairs), Block: 256 (8 warps = 4 Q-heads x 2 tokens/CTA)
__device__ __forceinline__ void d5_attn_split_stage1_body(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    int ctx_len,
    int window_size,
    int num_splits,
    int kv_cap,
    int is_global,
    float* __restrict__ part_out, // [blk_len, 32, num_splits, 128]
    float* __restrict__ part_m,   // [blk_len, 32, num_splits]
    float* __restrict__ part_l,   // [blk_len, 32, num_splits]
    int blk_len = D_BLOCK
) {
    constexpr int G = 4;
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = warp_id % G;
    int t_tok = blockIdx.z * 2 + (warp_id / G);
    bool valid_tok = (t_tok < blk_len);
    int h = kvh * G + g;
    float inv_sqrt_d = rsqrtf((float)D5_HEAD_DIM);

    float qr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_tok) {
        uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + ((size_t)t_tok * D5_Q_HEADS + h) * D5_HEAD_DIM) + lane);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 q0 = __bfloat1622float2(qp[0]), q1 = __bfloat1622float2(qp[1]);
        qr[0] = q0.x * inv_sqrt_d;
        qr[1] = q0.y * inv_sqrt_d;
        qr[2] = q1.x * inv_sqrt_d;
        qr[3] = q1.y * inv_sqrt_d;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int ctx_start = (window_size > 0 && ctx_len > window_size) ? (ctx_len - window_size) : 0;
    int ctx_start_mod = (kv_cap > 0) ? (ctx_start % kv_cap) : 0;
    int ctx_count = is_global ? min(ctx_len, kv_cap) : (ctx_len - ctx_start);
    int total_kv = ctx_count + blk_len;
    int chunk = (total_kv + num_splits - 1) / num_splits;
    int t_begin = split * chunk;
    int t_end = min(total_kv, t_begin + chunk);
    float m_run = -INFINITY, l_run = 0.0f;

    __shared__ uint4 smem_k[16][16];
    __shared__ uint4 smem_v[16][16];
    const uint64_t l2_pol = l2_policy_evict_first();

    for (int t_tile = t_begin; t_tile < t_end; t_tile += 16) {
        int tile_len = min(16, t_end - t_tile);
        int total_vec = tile_len * 16;
        for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
            bool is_v = idx >= total_vec;
            int idx2 = is_v ? (idx - total_vec) : idx;
            int ti = idx2 >> 4;
            int vi = idx2 & 15;
            int kv_idx = t_tile + ti;
            const __nv_bfloat16* base_ptr;
            uint4 val;
            if (kv_idx < ctx_count) {
                int t = ctx_start_mod + kv_idx;
                if (t >= kv_cap) t -= kv_cap;
                base_ptr = (is_v ? v_ctx : k_ctx) + (size_t)t * D5_KV_DIM + kvh * D5_HEAD_DIM;
                const uint4* src = reinterpret_cast<const uint4*>(base_ptr) + vi;
                val = is_global ? ld_stream_evict_first_u4(src, l2_pol) : __ldg(src);
            } else {
                int b = kv_idx - ctx_count;
                base_ptr = (is_v ? v_blk : k_blk) + (size_t)b * D5_KV_DIM + kvh * D5_HEAD_DIM;
                val = __ldg(reinterpret_cast<const uint4*>(base_ptr) + vi);
            }
            if (is_v) smem_v[ti][vi] = val;
            else smem_k[ti][vi] = val;
        }
        __syncthreads();

        for (int ti = 0; ti < tile_len; ++ti) {
            if (window_size > 0 && (ctx_len + t_tok - (ctx_start + t_tile + ti)) >= window_size) continue;
            uint2 kv = reinterpret_cast<const uint2*>(smem_k[ti])[lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
            float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
            float dot = fmaf(qr[0], k0.x, fmaf(qr[1], k0.y, fmaf(qr[2], k1.x, qr[3] * k1.y)));
            float sc = d_warp_allreduce(dot);
            float m_new = fmaxf(m_run, sc);
            float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
            float p = __expf(sc - m_new);
            l_run = l_run * alpha + p;
            m_run = m_new;
            uint2 vv = reinterpret_cast<const uint2*>(smem_v[ti])[lane];
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
            float2 v0 = __bfloat1622float2(vp[0]), v1 = __bfloat1622float2(vp[1]);
            acc[0] = fmaf(acc[0], alpha, p * v0.x);
            acc[1] = fmaf(acc[1], alpha, p * v0.y);
            acc[2] = fmaf(acc[2], alpha, p * v1.x);
            acc[3] = fmaf(acc[3], alpha, p * v1.y);
        }
        __syncthreads();
    }

    if (valid_tok) {
        size_t pidx = ((size_t)t_tok * D5_Q_HEADS + h) * num_splits + split;
        reinterpret_cast<float4*>(part_out + pidx * D5_HEAD_DIM)[lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        if (lane == 0) {
            part_m[pidx] = m_run;
            part_l[pidx] = l_run;
        }
    }
}

__global__ void d5_attn_split_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    int ctx_len,
    int window_size,
    int num_splits,
    int kv_cap,
    int is_global,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l
) {
    d5_attn_split_stage1_body(q, k_ctx, v_ctx, k_blk, v_blk, ctx_len, window_size, num_splits, kv_cap, is_global, part_out, part_m, part_l);
}

__global__ void d5_attn_split_stage1_dyn_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const D5DraftDynState* __restrict__ d_state,
    int window_size,
    int num_splits,
    int kv_cap,
    int ms_global_cap,
    int is_global,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int blk_len = D_BLOCK
) {
    int seq_slot = d_state->seq_slot;
    int ms_mode = d_state->ms_mode;
    int eff_cap = (is_global && ms_mode != 0) ? ms_global_cap : kv_cap;
    size_t base_off = (is_global && ms_mode == 0) ? 0 : ((size_t)seq_slot * (size_t)eff_cap * (size_t)D5_KV_DIM);
    d5_attn_split_stage1_body(
        q, k_ctx + base_off, v_ctx + base_off, k_blk, v_blk,
        d_state->anchor_pos, window_size, num_splits, eff_cap, is_global,
        part_out, part_m, part_l, blk_len);
}

// One CTA per KV head and split. Each warp owns four even or four odd queries.
struct D5SoloArgs {
    const __nv_bfloat16 *q, *kc, *vc, *kb, *vb;
    const D5DraftDynState* state;
    int win, splits, cap, ms_cap;
    float *out, *m, *l;
};

__device__ __forceinline__ float4 d5_solo_f4(uint2 x) {
    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&x);
    float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

template <bool IS_GLOBAL>
__global__ void d5_attn_split_stage1_dyn_reuse_kernel(D5SoloArgs a) {
    __shared__ uint4 kv[2][2][16][16]; // K/V, buffer, row, vector
    static_assert(sizeof(kv) == 16384 && D_BLOCK == 8 && D5_HEAD_DIM == 128);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kvh = blockIdx.x, split = blockIdx.y;
    const int h = 4 * kvh + warp % 4, q0 = warp / 4;
    const D5DraftDynState st = *a.state;
    const int L = st.anchor_pos;
    const int eff_cap = IS_GLOBAL && st.ms_mode ? a.ms_cap : a.cap;
    const size_t physical_base = IS_GLOBAL && !st.ms_mode ? 0 : size_t(st.seq_slot) * eff_cap;
    const int start = a.win > 0 && L > a.win ? L - a.win : 0;
    const int mod = eff_cap > 0 ? start % eff_cap : 0;
    const int n = IS_GLOBAL ? min(L, eff_cap) : L - start;
    const int chunk = (n + D_BLOCK + a.splits - 1) / a.splits;
    const int lo = split * chunk, hi = min(n + D_BLOCK, lo + chunk);

    float4 q[4], acc[4];
    float m[4], l[4];
    const float scale = rsqrtf(float(D5_HEAD_DIM));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t row = size_t(q0 + 2 * i) * D5_Q_HEADS + h;
        float4 x = d5_solo_f4(__ldg(reinterpret_cast<const uint2*>(a.q + row * D5_HEAD_DIM) + lane));
        q[i] = make_float4(x.x * scale, x.y * scale, x.z * scale, x.w * scale);
        acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        m[i] = -INFINITY;
        l[i] = 0.f;
    }

    auto issue = [&](int b, int t) {
        const int r = tid >> 4, v = tid & 15, j = t + r;
        if (j < hi) {
            const bool hist = j < n;
            int pos = mod + j;
            if (pos >= eff_cap) pos -= eff_cap;
            const size_t row = hist ? physical_base + pos : size_t(j - n);
            const size_t off = (row * D5_KV_HEADS + kvh) * 16 + v;
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                const auto* p = hist ? (f ? a.vc : a.kc) : (f ? a.vb : a.kb);
                const uint4* src = reinterpret_cast<const uint4*>(p) + off;
                unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(&kv[f][b][r][v]));
                if (IS_GLOBAL && hist)
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
                else
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        // Tail threads commit empty groups too.
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (lo < hi) issue(0, lo);
    for (int t = lo, b = 0; t < hi; t += 16, b ^= 1) {
        if (t + 16 < hi) {
            issue(b ^ 1, t + 16);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const int len = min(16, hi - t);
        for (int u = 0; u < len; ++u) {
            float4 k = d5_solo_f4(reinterpret_cast<const uint2*>(kv[0][b][u])[lane]);
            float4 v = d5_solo_f4(reinterpret_cast<const uint2*>(kv[1][b][u])[lane]);
            float d[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                d[i] = fmaf(q[i].x, k.x, fmaf(q[i].y, k.y, fmaf(q[i].z, k.z, q[i].w * k.w)));
            if constexpr (IS_GLOBAL) {
                #pragma unroll
                for (int off = 16; off; off >>= 1) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        d[i] += __shfl_xor_sync(0xffffffffu, d[i], off);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (!IS_GLOBAL) {
                    if (a.win > 0 && L + q0 + 2 * i - (start + t + u) >= a.win) continue;
                    d[i] = d_warp_allreduce(d[i]);
                }
                float nm = fmaxf(m[i], d[i]);
                float alpha = l[i] > 0.f ? __expf(m[i] - nm) : 0.f;
                float p = __expf(d[i] - nm);
                l[i] = l[i] * alpha + p;
                m[i] = nm;
                acc[i].x = fmaf(acc[i].x, alpha, p * v.x);
                acc[i].y = fmaf(acc[i].y, alpha, p * v.y);
                acc[i].z = fmaf(acc[i].z, alpha, p * v.z);
                acc[i].w = fmaf(acc[i].w, alpha, p * v.w);
            }
        }
        if (t + 16 < hi) __syncthreads(); // All readers finish before buffer reuse.
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t ix = (size_t(q0 + 2 * i) * D5_Q_HEADS + h) * a.splits + split;
        reinterpret_cast<float4*>(a.out + ix * D5_HEAD_DIM)[lane] = acc[i];
        if (!lane) {
            a.m[ix] = m[i];
            a.l[ix] = l[i];
        }
    }
}

__global__ void d5_attn_split_stage2_kernel(
    const float* __restrict__ part_out,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    int num_splits,
    __nv_bfloat16* __restrict__ out,
    __half* __restrict__ out_h = nullptr
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x; // 128
    size_t row = ((size_t)t * D5_Q_HEADS + h) * num_splits;
    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) m_max = fmaxf(m_max, part_m[row + s]);
    float l_sum = 0.0f, o_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = part_m[row + s];
        if (ms > -INFINITY) {
            float w = __expf(ms - m_max);
            l_sum += part_l[row + s] * w;
            o_sum += part_out[(row + s) * D5_HEAD_DIM + d] * w;
        }
    }
    __nv_bfloat16 v = __float2bfloat16(l_sum > 0.0f ? (o_sum / l_sum) : 0.0f);
    size_t idx = ((size_t)t * D5_Q_HEADS + h) * D5_HEAD_DIM + d;
    out[idx] = v;
    if (out_h) out_h[idx] = __float2half(__bfloat162float(v));
}

__device__ __forceinline__ void d5_warp_reduce_argmax(float& val, int32_t& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, val, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
    }
}

// R15A: Fused Hot-Vocab FP8 GEMV + Per-CTA Top-16 Extraction!
// Eliminates writing & re-reading the 1.84 MB `v5_hot_logits` buffer AND `d5_topk16_stage1_kernel`.
// CRITICAL PRECISION INVARIANT: Exact FP32 `fmaf` accumulation (NO __hfma2 FP16 accum!).
// Grid: (D5_TOPK_CHUNKS = 128), Block: 256 (8 warps)
__global__ void d5_hot_vocab_fp8_topk16_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,       // [7, K]
    const uint8_t* __restrict__ hot_fp8,       // [hot_vocab_n, K]
    const float* __restrict__ hot_scale,       // [hot_vocab_n]
    const int32_t* __restrict__ hot_to_vocab,  // [hot_vocab_n]
    int hot_vocab_n,
    int K,
    float* __restrict__ s1_vals,               // [7, num_chunks, 16]
    int32_t* __restrict__ s1_ids               // [7, num_chunks, 16]
) {
    constexpr int WARPS = 8;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_chunks = gridDim.x;
    int total_warps = num_chunks * WARPS;
    int global_warp = blockIdx.x * WARPS + warp_id;
    int warp_base = warp_id * D5_SEL_TOPK;

    __shared__ float s_wv[D5_DRAFT_POS][WARPS * D5_SEL_TOPK];
    __shared__ int32_t s_wi[D5_DRAFT_POS][WARPS * D5_SEL_TOPK];

    if (lane < D5_SEL_TOPK) {
        #pragma unroll
        for (int m = 0; m < D5_DRAFT_POS; ++m) {
            s_wv[m][warp_base + lane] = -INFINITY;
            s_wi[m][warp_base + lane] = INT32_MAX;
        }
    }
    __syncwarp();

    float min_v[D5_DRAFT_POS];
    int32_t min_id[D5_DRAFT_POS];
    int min_s[D5_DRAFT_POS];
    #pragma unroll
    for (int m = 0; m < D5_DRAFT_POS; ++m) {
        min_v[m] = -INFINITY;
        min_id[m] = INT32_MAX;
        min_s[m] = 0;
    }

    const uint64_t l2_pol = l2_policy_evict_first();
    const int chunks = K / 16;

    for (int row = global_warp; row < hot_vocab_n; row += total_warps) {
        const uint4* w4 = reinterpret_cast<const uint4*>(hot_fp8 + (size_t)row * K);
        float acc[D5_DRAFT_POS];
        #pragma unroll
        for (int m = 0; m < D5_DRAFT_POS; ++m) acc[m] = 0.0f;

        for (int c = lane; c < chunks; c += 32) {
            uint4 wp = ld_stream_evict_first_u4(w4 + c, l2_pol);
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wp);
            float2 dw[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dw[j] = __half22float2(static_cast<__half2>(__nv_cvt_fp8x2_to_halfraw2(
                    static_cast<__nv_fp8x2_storage_t>(w16[j]), __NV_E4M3)));
            }
            int k0 = c * 16;
            #pragma unroll
            for (int m = 0; m < D5_DRAFT_POS; ++m) {
                const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)m * K + k0);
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

        float sc = __ldg(hot_scale + row);
        int32_t gid = __ldg(hot_to_vocab + row);
        #pragma unroll
        for (int m = 0; m < D5_DRAFT_POS; ++m) {
            float v = d_warp_sum(acc[m]) * sc;
            if (lane == 0) {
                v = isfinite(v) ? v : (v > 0.0f ? INFINITY : -INFINITY);
                if (v > min_v[m] || (v == min_v[m] && gid < min_id[m])) {
                    int slot = warp_base + min_s[m];
                    s_wv[m][slot] = v;
                    s_wi[m][slot] = gid;
                    float nv = s_wv[m][warp_base];
                    int32_t ni = s_wi[m][warp_base];
                    int ns = 0;
                    #pragma unroll
                    for (int s = 1; s < D5_SEL_TOPK; ++s) {
                        float cv = s_wv[m][warp_base + s];
                        int32_t ci = s_wi[m][warp_base + s];
                        if (cv < nv || (cv == nv && ci > ni)) {
                            nv = cv; ni = ci; ns = s;
                        }
                    }
                    min_v[m] = nv;
                    min_id[m] = ni;
                    min_s[m] = ns;
                }
            }
        }
    }
    __syncthreads();

    // Merge 8 warps * 16 candidates = 128 candidates per position (warps 0..6 run in parallel!).
    if (warp_id < D5_DRAFT_POS) {
        int p = warp_id;
        float lv[4];
        int32_t li[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = lane + c * 32;
            lv[c] = s_wv[p][idx];
            li[c] = s_wi[p][idx];
        }
        int obase = (p * num_chunks + blockIdx.x) * D5_SEL_TOPK;
        for (int k = 0; k < D5_SEL_TOPK; ++k) {
            float bv = lv[0];
            int32_t bi = li[0];
            #pragma unroll
            for (int c = 1; c < 4; ++c) {
                if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) {
                    bv = lv[c];
                    bi = li[c];
                }
            }
            d5_warp_reduce_argmax(bv, bi);
            int32_t wi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if (lane == 0) {
                s1_vals[obase + k] = bv;
                s1_ids[obase + k] = wi;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (li[c] == wi) { lv[c] = -INFINITY; li[c] = INT32_MAX; }
            }
        }
    }
}

// Stage 1 Top-16 over [7, hot_vocab_n] FP32 logits (maps local index -> global vocab ID via hot_to_vocab!)
__global__ void d5_topk16_stage1_kernel(
    float* __restrict__ s1_vals,
    int32_t* __restrict__ s1_ids,
    const float* __restrict__ logits,
    const int32_t* __restrict__ hot_to_vocab,
    int V,
    int num_chunks
) {
    int chunk = blockIdx.x;
    int row = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    constexpr int MAX_LOCAL = 8; // 128 * 256 * 8 = 262,144 >= 200,058!
    float lv[MAX_LOCAL];
    int32_t li[MAX_LOCAL];
    int csize = (V + num_chunks - 1) / num_chunks;
    int start = chunk * csize;
    int end = min(V, start + csize);
    const float* rptr = logits + (size_t)row * V;
    int count = 0;
    for (int idx = start + tid; idx < end && count < MAX_LOCAL; idx += blockDim.x) {
        float v = rptr[idx];
        lv[count] = isfinite(v) ? v : (v > 0 ? INFINITY : -INFINITY);
        li[count] = hot_to_vocab[idx];
        count++;
    }
    for (int c = count; c < MAX_LOCAL; ++c) { lv[c] = -INFINITY; li[c] = INT32_MAX; }

    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ int32_t chosen_id;
    int obase = (row * num_chunks + chunk) * D5_SEL_TOPK;

    for (int k = 0; k < D5_SEL_TOPK; ++k) {
        float bv = -INFINITY; int32_t bi = INT32_MAX;
        for (int c = 0; c < count; ++c) {
            if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; }
        }
        d5_warp_reduce_argmax(bv, bi);
        if (lane == 0) { smem_v[warp] = bv; smem_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? smem_i[lane] : INT32_MAX;
            d5_warp_reduce_argmax(wv, wi);
            if (lane == 0) {
                s1_vals[obase + k] = wv;
                s1_ids[obase + k] = wi;
                chosen_id = wi;
            }
        }
        __syncthreads();
        int32_t tgt = chosen_id;
        for (int c = 0; c < count; ++c) if (li[c] == tgt) { lv[c] = -INFINITY; li[c] = INT32_MAX; }
    }
}

static bool d5_recent_vocab_enabled() {
    static const bool en = []() {
        const char* env = getenv("INKLING_DFLASH2_RECENT_VOCAB");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return en;
}

// r258 (Apache-2.0, chafreaky/spark-plug@4d9ee1bf): batched recent-256 cold vocab (default 1, =0 kill-switch).
static bool d5_batch_hot_recent_enabled() {
    static const bool en = []() {
        const char* env = getenv("INKLING_D5_HOT_RECENT");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return en;
}

// r258 (Apache-2.0, chafreaky/spark-plug@4d9ee1bf): batched recent-256 BF16 scorer.
// Grid: (ceil(D5_RECENT_CAP / 8), B), Block: 256 (8 warps = 8 cold rows/CTA).
// Reads each cold unembed row ONCE across all draft_pos positions for batch item b.
__global__ void d5_recent_vocab_bf16_score_batch_kernel(
    const __nv_bfloat16* __restrict__ h_draft,        // [B * draft_pos, D5_HIDDEN]
    const __nv_bfloat16* __restrict__ target_unembed, // [D_FULL_VOCAB, D5_HIDDEN]
    const int32_t* __restrict__ slot_recent_ids,      // [MAX_BATCH_SEQS, D5_RECENT_CAP]
    const int32_t* __restrict__ slot_recent_n,        // [MAX_BATCH_SEQS]
    const D5DraftDynState* __restrict__ d_b_state,    // [B]
    int draft_pos,
    int max_slots,
    float* __restrict__ out_vals                      // [B * draft_pos, D5_RECENT_CAP]
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_idx = blockIdx.x * 8 + warp;
    int b = blockIdx.y;
    if (row_idx >= D5_RECENT_CAP) return;
    int slot = d_b_state[b].seq_slot;
    int n = (slot >= 0 && slot < max_slots) ? __ldg(slot_recent_n + slot) : 0;
    int32_t tok = (row_idx < n) ? __ldg(slot_recent_ids + (size_t)slot * D5_RECENT_CAP + row_idx) : -1;
    size_t row_base = (size_t)b * draft_pos;
    if (tok < 0 || tok >= D_FULL_VOCAB) {
        if (lane == 0) {
            for (int p = 0; p < draft_pos; ++p) {
                out_vals[(row_base + p) * D5_RECENT_CAP + row_idx] = -INFINITY;
            }
        }
        return;
    }
    float acc[D5_DRAFT_POS];
    #pragma unroll
    for (int p = 0; p < D5_DRAFT_POS; ++p) acc[p] = 0.0f;
    const uint4* wv = reinterpret_cast<const uint4*>(target_unembed + (size_t)tok * D5_HIDDEN);
    for (int kv = lane; kv < D5_HIDDEN / 8; kv += 32) {
        uint4 wp = __ldg(wv + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        for (int p = 0; p < draft_pos; ++p) {
            uint4 hp = __ldg(reinterpret_cast<const uint4*>(h_draft + (row_base + p) * D5_HIDDEN) + kv);
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hp);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(w2[j]);
                float2 hf = __bfloat1622float2(h2[j]);
                acc[p] = fmaf(wf.x, hf.x, fmaf(wf.y, hf.y, acc[p]));
            }
        }
    }
    for (int p = 0; p < draft_pos; ++p) {
        float s = d_warp_sum(acc[p]);
        if (lane == 0) {
            out_vals[(row_base + p) * D5_RECENT_CAP + row_idx] = s;
        }
    }
}

// r258: Batched Top-16 Stage 2 merging hot stage-1 candidates with per-slot recent-256 cold scores.
__global__ void d5_topk16_stage2_batch_kernel(
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const float* __restrict__ s1_vals,
    const int32_t* __restrict__ s1_ids,
    int num_cands,
    const float* __restrict__ cold_vals,              // [B * draft_pos, D5_RECENT_CAP]
    const int32_t* __restrict__ slot_recent_ids,      // [MAX_BATCH_SEQS, D5_RECENT_CAP]
    const int32_t* __restrict__ slot_recent_n,        // [MAX_BATCH_SEQS]
    const D5DraftDynState* __restrict__ d_b_state,    // [B]
    int draft_pos,
    int max_slots
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int b = row / draft_pos;
    int slot = d_b_state[b].seq_slot;
    constexpr int MAX_LOCAL = 8; // 96*16 + 256 = 1792 <= 2048
    float lv[MAX_LOCAL];
    int32_t li[MAX_LOCAL];
    const float* iv = s1_vals + (size_t)row * num_cands;
    const int32_t* ii = s1_ids + (size_t)row * num_cands;
    int count = 0;
    for (int idx = tid; idx < num_cands && count < MAX_LOCAL; idx += blockDim.x) {
        lv[count] = iv[idx]; li[count] = ii[idx]; count++;
    }
    int live_cold = 0;
    if (cold_vals && slot_recent_ids && slot_recent_n && slot >= 0 && slot < max_slots) {
        int raw_n = __ldg(slot_recent_n + slot);
        live_cold = (raw_n > 0) ? ((raw_n < D5_RECENT_CAP) ? raw_n : D5_RECENT_CAP) : 0;
    }
    if (tid < live_cold && count < MAX_LOCAL) {
        int32_t cid = __ldg(slot_recent_ids + (size_t)slot * D5_RECENT_CAP + tid);
        float cv = cold_vals[(size_t)row * D5_RECENT_CAP + tid];
        if (cid >= 0 && cid < D_FULL_VOCAB && isfinite(cv)) {
            lv[count] = cv;
            li[count] = cid;
            count++;
        }
    }
    for (int c = count; c < MAX_LOCAL; ++c) { lv[c] = -INFINITY; li[c] = INT32_MAX; }

    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ int32_t chosen_id;
    int obase = row * D5_SEL_TOPK;

    for (int k = 0; k < D5_SEL_TOPK; ++k) {
        float bv = -INFINITY; int32_t bi = INT32_MAX;
        for (int c = 0; c < count; ++c) {
            if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; }
        }
        d5_warp_reduce_argmax(bv, bi);
        if (lane == 0) { smem_v[warp] = bv; smem_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? smem_i[lane] : INT32_MAX;
            d5_warp_reduce_argmax(wv, wi);
            if (lane == 0) {
                top_vals[obase + k] = wv;
                top_ids[obase + k] = wi;
                chosen_id = wi;
            }
        }
        __syncthreads();
        int32_t tgt = chosen_id;
        for (int c = 0; c < count; ++c) if (li[c] == tgt) { lv[c] = -INFINITY; li[c] = INT32_MAX; }
    }
}

// R246b: 1 warp per cold row (32 CTAs x 8 warps = 256 rows), reads each BF16 unembed row ONCE across all 7 draft positions.
__global__ void d5_recent_vocab_bf16_score_kernel(
    const __nv_bfloat16* __restrict__ h_draft,        // [D5_DRAFT_POS, D5_HIDDEN]
    const __nv_bfloat16* __restrict__ target_unembed, // [D_FULL_VOCAB, D5_HIDDEN]
    const int32_t* __restrict__ recent_ids,           // [D5_RECENT_CAP]
    const int32_t* __restrict__ recent_n,             // [1]
    const D5DraftDynState* __restrict__ state,        // gate off in ms_mode inside captured graph!
    float* __restrict__ out_vals                      // [D5_DRAFT_POS, D5_RECENT_CAP]
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_idx = blockIdx.x * 8 + warp;
    if (row_idx >= D5_RECENT_CAP) return;
    int n = (state && state->ms_mode) ? 0 : __ldg(recent_n);
    int32_t tok = (row_idx < n) ? __ldg(recent_ids + row_idx) : -1;
    if (tok < 0 || tok >= D_FULL_VOCAB) {
        if (lane == 0) {
            #pragma unroll
            for (int p = 0; p < D5_DRAFT_POS; ++p) {
                out_vals[(size_t)p * D5_RECENT_CAP + row_idx] = -INFINITY;
            }
        }
        return;
    }
    float acc[D5_DRAFT_POS];
    #pragma unroll
    for (int p = 0; p < D5_DRAFT_POS; ++p) acc[p] = 0.0f;
    const uint4* wv = reinterpret_cast<const uint4*>(target_unembed + (size_t)tok * D5_HIDDEN);
    for (int kv = lane; kv < D5_HIDDEN / 8; kv += 32) {
        uint4 wp = __ldg(wv + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        #pragma unroll
        for (int p = 0; p < D5_DRAFT_POS; ++p) {
            uint4 hp = __ldg(reinterpret_cast<const uint4*>(h_draft + (size_t)p * D5_HIDDEN) + kv);
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hp);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(w2[j]);
                float2 hf = __bfloat1622float2(h2[j]);
                acc[p] = fmaf(wf.x, hf.x, fmaf(wf.y, hf.y, acc[p]));
            }
        }
    }
    #pragma unroll
    for (int p = 0; p < D5_DRAFT_POS; ++p) {
        float s = d_warp_sum(acc[p]);
        if (lane == 0) {
            out_vals[(size_t)p * D5_RECENT_CAP + row_idx] = s;
        }
    }
}

__global__ void d5_topk16_stage2_kernel(
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const float* __restrict__ s1_vals,
    const int32_t* __restrict__ s1_ids,
    int num_cands,
    const float* __restrict__ cold_vals = nullptr,
    const int32_t* __restrict__ cold_ids = nullptr,
    int cold_n = 0,
    const int32_t* __restrict__ cold_n_ptr = nullptr,
    const D5DraftDynState* __restrict__ state = nullptr
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    constexpr int MAX_LOCAL = 8; // 256 * 8 = 2048 == 128 * 16; 96*16 + 256 = 1792 <= 2048!
    float lv[MAX_LOCAL];
    int32_t li[MAX_LOCAL];
    const float* iv = s1_vals + (size_t)row * num_cands;
    const int32_t* ii = s1_ids + (size_t)row * num_cands;
    int count = 0;
    for (int idx = tid; idx < num_cands && count < MAX_LOCAL; idx += blockDim.x) {
        lv[count] = iv[idx]; li[count] = ii[idx]; count++;
    }
    int live_cold = 0;
    if (cold_vals && cold_ids && cold_n > 0) {
        if (state && state->ms_mode) {
            live_cold = 0;
        } else if (cold_n_ptr) {
            int raw_n = __ldg(cold_n_ptr);
            live_cold = (raw_n > 0) ? ((raw_n < cold_n) ? raw_n : cold_n) : 0;
        } else {
            live_cold = cold_n;
        }
    }
    if (tid < live_cold && count < MAX_LOCAL) {
        int32_t cid = cold_ids[tid];
        float cv = cold_vals[(size_t)row * cold_n + tid];
        if (cid >= 0 && cid < D_FULL_VOCAB && isfinite(cv)) {
            lv[count] = cv;
            li[count] = cid;
            count++;
        }
    }
    for (int c = count; c < MAX_LOCAL; ++c) { lv[c] = -INFINITY; li[c] = INT32_MAX; }

    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ int32_t chosen_id;
    int obase = row * D5_SEL_TOPK;

    for (int k = 0; k < D5_SEL_TOPK; ++k) {
        float bv = -INFINITY; int32_t bi = INT32_MAX;
        for (int c = 0; c < count; ++c) {
            if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; }
        }
        d5_warp_reduce_argmax(bv, bi);
        if (lane == 0) { smem_v[warp] = bv; smem_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? smem_i[lane] : INT32_MAX;
            d5_warp_reduce_argmax(wv, wi);
            if (lane == 0) {
                top_vals[obase + k] = wv;
                top_ids[obase + k] = wi;
                chosen_id = wi;
            }
        }
        __syncthreads();
        int32_t tgt = chosen_id;
        for (int c = 0; c < count; ++c) if (li[c] == tgt) { lv[c] = -INFINITY; li[c] = INT32_MAX; }
    }
}

// Sequential Rank-256 Markov CandidateSelector (selector_softcap_mode="after_correction", softcap=30.0)
// Also writes mean top1-top2 confidence margin and optional per-position softmax probs & margins for SpecDec++!
__device__ __forceinline__ void d5_select_step_f32_body(
    int32_t* __restrict__ out_tokens,     // [M + 1]
    float* __restrict__ out_mean_margin,  // [1] (optional)
    float* __restrict__ out_pos_probs,    // [M] (optional)
    float* __restrict__ out_pos_margins,  // [M] (optional)
    const int32_t* __restrict__ top_ids,  // [M, 16]
    const float* __restrict__ top_vals,   // [M, 16]
    const __nv_bfloat16* __restrict__ h_proj,  // [M, 256] BF16
    const __nv_bfloat16* __restrict__ pred_cb, // [201024, 256] BF16
    const __nv_bfloat16* __restrict__ succ_cb, // [201024, 256] BF16
    float softcap,
    int anchor_tok,
    int M, int vocab_valid,
    float sel_scale = 1.0f
) {
    int tid = threadIdx.x; // 256
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_q[256];
    __shared__ float cand_scores[16];
    __shared__ int32_t prev_token;
    __shared__ float margin_sum;

    if (tid == 0) {
        prev_token = anchor_tok;
        out_tokens[0] = anchor_tok;
        margin_sum = 0.0f;
    }
    __syncthreads();

    for (int p = 0; p < M; ++p) {
        int32_t prev = prev_token;
        bool valid_prev = (prev >= 0 && prev < D5_CODEBOOK_VOCAB);
        smem_q[tid] = valid_prev
            ? (__bfloat162float(pred_cb[(size_t)prev * D5_SEL_RANK + tid]) *
               __bfloat162float(h_proj[(size_t)p * D5_SEL_RANK + tid]))
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int j = warp + pass * 8;
            int32_t cand = top_ids[p * 16 + j];
            if (cand < 0 || cand >= vocab_valid || cand >= D5_CODEBOOK_VOCAB) {
                if (lane == 0) cand_scores[j] = -INFINITY;
                continue;
            }
            float dot = 0.0f;
            if (sel_scale != 0.0f) {
                const __nv_bfloat16* s_row = succ_cb + (size_t)cand * D5_SEL_RANK;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int r = lane + k * 32;
                    dot = fmaf(smem_q[r], __bfloat162float(s_row[r]), dot);
                }
                dot = d_warp_sum(dot) * sel_scale;
            }
            if (lane == 0) {
                float score = top_vals[p * 16 + j] + dot;
                if (softcap > 0.0f && isfinite(score)) {
                    score = softcap * tanhf(score / softcap);
                }
                cand_scores[j] = score;
            }
        }
        __syncthreads();

        if (warp == 0) {
            float v = (lane < 16) ? cand_scores[lane] : -INFINITY;
            int32_t id = (lane < 16) ? top_ids[p * 16 + lane] : INT32_MAX;
            float bv = v; int32_t bi = id;
            d5_warp_reduce_argmax(bv, bi);
            bv = __shfl_sync(0xFFFFFFFFu, bv, 0);
            bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            float v2 = (lane < 16 && id != bi) ? v : -INFINITY;
            int32_t i2 = (lane < 16 && id != bi) ? id : INT32_MAX;
            d5_warp_reduce_argmax(v2, i2);
            float e = (lane < 16 && isfinite(v) && isfinite(bv)) ? expf(v - bv) : 0.0f;
            float denom = d_warp_sum(e);
            if (lane == 0) {
                int32_t pick = (bi >= 0 && bi < vocab_valid) ? bi : anchor_tok;
                prev_token = pick;
                out_tokens[p + 1] = pick;
                float marg = (isfinite(bv) && isfinite(v2)) ? (bv - v2) : 0.0f;
                float prob = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                if (out_pos_probs) out_pos_probs[p] = prob;
                if (out_pos_margins) out_pos_margins[p] = marg;
                margin_sum += marg;
            }
        }
        __syncthreads();
    }

    if (tid == 0 && out_mean_margin != nullptr) {
        *out_mean_margin = (M > 0) ? (margin_sum / (float)M) : 0.0f;
    }
}

__global__ void d5_select_step_f32_kernel(
    int32_t* __restrict__ out_tokens,     // [M + 1]
    float* __restrict__ out_mean_margin,  // [1]
    const int32_t* __restrict__ top_ids,  // [M, 16]
    const float* __restrict__ top_vals,   // [M, 16]
    const __nv_bfloat16* __restrict__ h_proj,  // [M, 256] BF16
    const __nv_bfloat16* __restrict__ pred_cb, // [201024, 256] BF16
    const __nv_bfloat16* __restrict__ succ_cb, // [201024, 256] BF16
    float softcap,
    int anchor_tok,
    int M, int vocab_valid
) {
    d5_select_step_f32_body(
        out_tokens, out_mean_margin, nullptr, nullptr,
        top_ids, top_vals, h_proj, pred_cb, succ_cb, softcap, anchor_tok, M, vocab_valid);
}

static float d5_sel_scale() {
    static const float s = []() {
        const char* ev = getenv("INKLING_DFLASH2_SEL_SCALE");
        if (!ev || !ev[0]) return 1.0f;
        char* end = nullptr;
        float v = strtof(ev, &end);
        if (end == ev || *end != '\0' || !isfinite(v)) return 1.0f;
        return (v < 0.0f) ? 0.0f : ((v > 2.0f) ? 2.0f : v);
    }();
    return s;
}

__global__ void d5_select_step_f32_dyn_kernel(
    D5DraftOutput* __restrict__ out,
    const int32_t* __restrict__ top_ids,       // [M, 16]
    const float* __restrict__ top_vals,        // [M, 16]
    const __nv_bfloat16* __restrict__ h_proj,  // [M, 256] BF16
    const __nv_bfloat16* __restrict__ pred_cb, // [201024, 256] BF16
    const __nv_bfloat16* __restrict__ succ_cb, // [201024, 256] BF16
    float softcap,
    const D5DraftDynState* __restrict__ d_state,
    int M, int vocab_valid,
    float sel_scale
) {
    d5_select_step_f32_body(
        out->tokens, &out->mean_margin, out->pos_probs, out->pos_margins,
        top_ids, top_vals, h_proj, pred_cb, succ_cb, softcap, d_state->anchor_tok, M, vocab_valid, sel_scale);
}

// ---------------------------------------------------------------------------
// R16: Best-First DDTree Builder (<<<1, 256>>>, ~0.02 ms right after v5 Top-16!)
// Reuses parent-independent (v5_topk_ids[7,16], v5_topk_vals[7,16], v5_h_proj[7,256])
// with the exact Rank-256 Markov selector (softcap = 30.0) and SpecDec++ cost-aware
// prefix sizing over B in {1,2,3,4,5,6,8,12,16}.
// ---------------------------------------------------------------------------
static float d5_ddtree_temp() {
    static float cached = -1.0f;
    if (cached < 0.0f) {
        const char* env = getenv("INKLING_DDTREE_TEMP");
        float t = (env && env[0]) ? static_cast<float>(atof(env)) : 1.0f;
        if (!isfinite(t) || t <= 0.0f) t = 1.0f;
        if (t < 0.25f) t = 0.25f;
        if (t > 4.0f) t = 4.0f;
        cached = t;
    }
    return cached;
}

// Portions of the opt-in LiteTree V2 logic (`INKLING_LITETREE_V2=1`) below are
// adapted from `chafreaky/spark-plug` (`4d9ee1bf`, Apache License 2.0),
// `kernels/dactyl_dflash2_bridge.cu`. See `THIRD_PARTY_NOTICES.md`.
// Modifications: wired into `d5_build_ddtree_dyn_kernel` with defaulted ABI
// parameters so `INKLING_LITETREE_V2=0` (default) preserves exact legacy behavior.
static int d5_litetree_v2_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("INKLING_LITETREE_V2");
        cached = (env && (env[0] == '1' || env[0] == 't' || env[0] == 'T')) ? 1 : 0;
    }
    return cached;
}

static float d5_env_float_clamped(const char* name, float def_val, float lo, float hi) {
    const char* env = getenv(name);
    float v = (env && env[0]) ? static_cast<float>(atof(env)) : def_val;
    if (!isfinite(v)) v = def_val;
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return v;
}

static float d5_litetree_branch_thr() {
    static float cached = -1.0f;
    if (cached < 0.0f) cached = d5_env_float_clamped("INKLING_TREE_BRANCH_THR", 0.93f, 0.50f, 1.01f);
    return cached;
}

static float d5_litetree_conf_pow() {
    static float cached = -1.0f;
    if (cached < 0.0f) cached = d5_env_float_clamped("INKLING_TREE_CONF_POW", 1.3f, 0.25f, 4.0f);
    return cached;
}

static float d5_litetree_t0() {
    static float cached = -1.0f;
    if (cached < 0.0f) cached = d5_env_float_clamped("INKLING_TREE_T0", 11.0f, 0.1f, 200.0f);
    return cached;
}

static float d5_litetree_alpha() {
    static float cached = -1.0f;
    if (cached < 0.0f) cached = d5_env_float_clamped("INKLING_TREE_ALPHA", 0.40f, 0.0f, 10.0f);
    return cached;
}

__global__ void d5_build_ddtree_dyn_kernel(
    D5TreeDraftOutput* __restrict__ out,
    const int32_t* __restrict__ top_ids,       // [7, 16]
    const float* __restrict__ top_vals,        // [7, 16]
    const __nv_bfloat16* __restrict__ h_proj,  // [7, 256] BF16
    const __nv_bfloat16* __restrict__ pred_cb, // [201024, 256] BF16
    const __nv_bfloat16* __restrict__ succ_cb, // [201024, 256] BF16
    float softcap,
    const D5DraftDynState* __restrict__ d_state,
    int max_nodes,
    int vocab_valid,
    float dd_temp = 1.0f,
    float sel_scale = 1.0f,
    int litetree_v2 = 0,
    float branch_thr = 0.93f,
    float conf_pow = 1.3f,
    float cost_t0 = 11.0f,
    float cost_alpha = 0.40f
) {
    int tid = threadIdx.x; // 256
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_q[D5_SEL_RANK];
    __shared__ float cand_scores[D5_SEL_TOPK];
    __shared__ float cand_probs[D5_SEL_TOPK];

    __shared__ int32_t s_tokens[D5_TREE_MAX_NODES];
    __shared__ int8_t s_parent[D5_TREE_MAX_NODES];
    __shared__ int8_t s_depth[D5_TREE_MAX_NODES];
    __shared__ uint16_t s_anc_mask[D5_TREE_MAX_NODES];
    __shared__ float s_node_prob[D5_TREE_MAX_NODES];

    __shared__ int32_t pq_parent[D5_TREE_PQ_CAP];
    __shared__ int8_t pq_p[D5_TREE_PQ_CAP];
    __shared__ int32_t pq_tok[D5_TREE_PQ_CAP];
    __shared__ float pq_prob[D5_TREE_PQ_CAP];

    __shared__ int pq_len;
    __shared__ int admitted;
    __shared__ int cap_nodes;
    __shared__ int cur_par;
    __shared__ int cur_p;
    __shared__ int32_t cur_prev;
    __shared__ float cur_prob;
    __shared__ int cur_is_root;
    __shared__ int loop_done;
    __shared__ float margin_sum;
    __shared__ int margin_cnt;

    if (tid == 0) {
        int cap = max_nodes;
        if (cap < 1) cap = 1;
        if (cap > D5_TREE_MAX_NODES) cap = D5_TREE_MAX_NODES;
        cap_nodes = cap;

        int32_t anchor_tok = d_state->anchor_tok;
        s_tokens[0] = anchor_tok;
        s_parent[0] = -1;
        s_depth[0] = 0;
        s_anc_mask[0] = 1u;
        s_node_prob[0] = 1.0f;
        for (int i = 1; i < D5_TREE_MAX_NODES; ++i) {
            s_tokens[i] = 0;
            s_parent[i] = -1;
            s_depth[i] = 0;
            s_anc_mask[i] = 0u;
            s_node_prob[i] = 0.0f;
        }
        admitted = 1;
        pq_len = 0;
        margin_sum = 0.0f;
        margin_cnt = 0;

        if (cap > 1) {
            cur_par = 0;
            cur_p = 0;
            cur_prev = anchor_tok;
            cur_prob = 1.0f;
            cur_is_root = 1;
            loop_done = 0;
        } else {
            loop_done = 1;
        }
    }
    __syncthreads();

    while (!loop_done) {
        int p = cur_p;
        int32_t prev = cur_prev;
        bool valid_prev = (prev >= 0 && prev < D5_CODEBOOK_VOCAB);
        smem_q[tid] = valid_prev
            ? (__bfloat162float(pred_cb[(size_t)prev * D5_SEL_RANK + tid]) *
               __bfloat162float(h_proj[(size_t)p * D5_SEL_RANK + tid]))
            : 0.0f;
        __syncthreads();

        // 8 warps x 2 passes evaluate all 16 candidates at position p in parallel
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int j = warp + pass * 8;
            int32_t cand = top_ids[p * D5_SEL_TOPK + j];
            if (cand < 0 || cand >= vocab_valid || cand >= D5_CODEBOOK_VOCAB) {
                if (lane == 0) cand_scores[j] = -INFINITY;
                continue;
            }
            float dot = 0.0f;
            if (sel_scale != 0.0f) {
                const __nv_bfloat16* s_row = succ_cb + (size_t)cand * D5_SEL_RANK;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int r = lane + k * 32;
                    dot = fmaf(smem_q[r], __bfloat162float(s_row[r]), dot);
                }
                dot = d_warp_sum(dot) * sel_scale;
            }
            if (lane == 0) {
                float score = top_vals[p * D5_SEL_TOPK + j] + dot;
                if (softcap > 0.0f && isfinite(score)) {
                    score = softcap * tanhf(score / softcap);
                }
                cand_scores[j] = score;
            }
        }
        __syncthreads();

        // Warp 0 computes exact Top-16 softmax probabilities + (top1 - top2) margin
        if (warp == 0) {
            float v = (lane < D5_SEL_TOPK) ? cand_scores[lane] : -INFINITY;
            int32_t id = (lane < D5_SEL_TOPK) ? top_ids[p * D5_SEL_TOPK + lane] : INT32_MAX;
            float bv = v;
            int32_t bi = id;
            d5_warp_reduce_argmax(bv, bi);
            bv = __shfl_sync(0xFFFFFFFFu, bv, 0);
            bi = __shfl_sync(0xFFFFFFFFu, bi, 0);

            float v2 = (lane < D5_SEL_TOPK && id != bi) ? v : -INFINITY;
            int32_t i2 = (lane < D5_SEL_TOPK && id != bi) ? id : INT32_MAX;
            d5_warp_reduce_argmax(v2, i2);

            float inv_temp = (dd_temp > 0.0f) ? (1.0f / dd_temp) : 1.0f;
            float e = (lane < D5_SEL_TOPK && isfinite(v) && isfinite(bv)) ? expf((v - bv) * inv_temp) : 0.0f;
            float denom = d_warp_sum(e);
            denom = __shfl_sync(0xFFFFFFFFu, denom, 0);
            if (lane < D5_SEL_TOPK) {
                cand_probs[lane] = (denom > 0.0f) ? (e / denom) : 0.0f;
            }
            if (lane == 0) {
                if (isfinite(bv) && isfinite(v2)) {
                    margin_sum += (bv - v2);
                    margin_cnt += 1;
                } else if (isfinite(bv)) {
                    margin_cnt += 1;
                }
            }
        }
        __syncthreads();

        // Thread 0 pushes top-4 (root / shallow) or top-3 (deeper) children & pops best-first edge
        if (tid == 0) {
            int k_branch = (cur_is_root || p <= 2) ? 4 : 3;
            uint16_t picked_mask = 0u;
            float top1_prob = 0.0f;
            for (int r = 0; r < k_branch; ++r) {
                float best_s = -INFINITY;
                int32_t best_id = INT32_MAX;
                int best_j = -1;
                for (int j = 0; j < D5_SEL_TOPK; ++j) {
                    if ((picked_mask >> j) & 1u) continue;
                    float sc = cand_scores[j];
                    int32_t id = top_ids[p * D5_SEL_TOPK + j];
                    if (id < 0 || id >= vocab_valid || id >= D5_CODEBOOK_VOCAB || !isfinite(sc)) continue;
                    if (best_j < 0 || sc > best_s || (sc == best_s && id < best_id)) {
                        best_s = sc;
                        best_id = id;
                        best_j = j;
                    }
                }
                if (best_j < 0) break;
                picked_mask |= (uint16_t)(1u << best_j);
                float p_edge = cand_probs[best_j];
                if (r == 0) top1_prob = p_edge;
                // LiteTree V2: skip secondary branches when top-1 already meets branch_thr.
                if (litetree_v2 && r > 0 && top1_prob >= branch_thr) break;
                float p_child;
                if (litetree_v2) {
                    if (!(r == 0 || p_edge >= 0.06f)) continue;
                    float p_cal = (conf_pow > 0.0f && conf_pow != 1.0f)
                        ? powf(fminf(fmaxf(p_edge, 0.0f), 1.0f), conf_pow)
                        : p_edge;
                    p_child = cur_prob * p_cal;
                } else {
                    p_child = cur_prob * p_edge;
                    if (!((cur_is_root && r == 0) || p_child >= 0.03f)) continue;
                }

                // Push into bounded 64-entry PQ (replace minimum if full and strictly better)
                if (pq_len < D5_TREE_PQ_CAP) {
                    int idx = pq_len++;
                    pq_parent[idx] = cur_par;
                    pq_p[idx] = (int8_t)p;
                    pq_tok[idx] = best_id;
                    pq_prob[idx] = p_child;
                } else {
                    int min_i = 0;
                    float min_p = pq_prob[0];
                    for (int i = 1; i < D5_TREE_PQ_CAP; ++i) {
                        if (pq_prob[i] < min_p) {
                            min_p = pq_prob[i];
                            min_i = i;
                        }
                    }
                    if (p_child > min_p) {
                        pq_parent[min_i] = cur_par;
                        pq_p[min_i] = (int8_t)p;
                        pq_tok[min_i] = best_id;
                        pq_prob[min_i] = p_child;
                    }
                }
            }

            // Pop highest-probability edges until we find one to expand or reach cap_nodes / empty PQ
            bool expanded = false;
            while (admitted < cap_nodes && pq_len > 0) {
                int best_i = 0;
                float best_p = pq_prob[0];
                int8_t best_pos = pq_p[0];
                int32_t best_par = pq_parent[0];
                int32_t best_tok = pq_tok[0];
                for (int i = 1; i < pq_len; ++i) {
                    float cp = pq_prob[i];
                    int8_t cpos = pq_p[i];
                    int32_t cpar = pq_parent[i];
                    int32_t ctok = pq_tok[i];
                    bool better = (cp > best_p) ||
                        (cp == best_p && (cpos < best_pos ||
                        (cpos == best_pos && (cpar < best_par ||
                        (cpar == best_par && ctok < best_tok)))));
                    if (better) {
                        best_i = i;
                        best_p = cp;
                        best_pos = cpos;
                        best_par = cpar;
                        best_tok = ctok;
                    }
                }
                int last = --pq_len;
                if (best_i != last) {
                    pq_parent[best_i] = pq_parent[last];
                    pq_p[best_i] = pq_p[last];
                    pq_tok[best_i] = pq_tok[last];
                    pq_prob[best_i] = pq_prob[last];
                }

                int m = admitted++;
                s_tokens[m] = best_tok;
                s_parent[m] = (int8_t)best_par;
                s_depth[m] = (int8_t)(best_pos + 1);
                s_anc_mask[m] = (uint16_t)(s_anc_mask[best_par] | (uint16_t)(1u << m));
                s_node_prob[m] = best_p;

                int p_next = (int)best_pos + 1;
                if (p_next < D5_DRAFT_POS && admitted < cap_nodes) {
                    cur_par = m;
                    cur_p = p_next;
                    cur_prev = best_tok;
                    cur_prob = best_p;
                    cur_is_root = 0;
                    expanded = true;
                    break;
                }
            }
            if (!expanded) {
                loop_done = 1;
            }
        }
        __syncthreads();
    }

    // R210: Restore r209e's proven SpecDec++ cost curve over 9-width tree CUDA-Graph set
    if (tid == 0) {
        constexpr int N_CANDS = 9;
        const int b_cands[N_CANDS] = {1, 2, 3, 4, 5, 6, 8, 12, 16};
        const float verify_ms[N_CANDS] = {23.8f, 28.5f, 32.5f, 36.0f, 39.5f, 43.0f, 48.0f, 55.0f, 65.0f};

        int best_b = 1;
        float best_rate = -1.0f;
        float pref = 0.0f;
        int acc_idx = 0;
        for (int k = 0; k < N_CANDS; ++k) {
            int b = b_cands[k];
            if (b > admitted) break;
            while (acc_idx < b) {
                pref += s_node_prob[acc_idx++];
            }
            float denom_ms;
            if (litetree_v2) {
                // MoE saturation cost model: T0 + alpha * 128 * (1 - (120/128)^b)
                float u_m = 128.0f * (1.0f - powf(120.0f / 128.0f, (float)b));
                denom_ms = fmaxf(cost_t0 + cost_alpha * u_m, 1.0f);
            } else {
                denom_ms = 3.1f + verify_ms[k];
            }
            float rate = pref / denom_ms;
            if (rate > best_rate) {
                best_rate = rate;
                best_b = b;
            }
        }

        for (int i = 0; i < D5_TREE_MAX_NODES; ++i) {
            if (i < best_b) {
                out->tokens[i] = s_tokens[i];
                out->parent[i] = s_parent[i];
                out->depth[i] = s_depth[i];
                out->anc_mask[i] = s_anc_mask[i];
                out->node_prob[i] = s_node_prob[i];
            } else {
                out->tokens[i] = 0;
                out->parent[i] = -1;
                out->depth[i] = 0;
                out->anc_mask[i] = 0u;
                out->node_prob[i] = 0.0f;
            }
        }
        out->node_count = best_b;
        out->mean_margin = (margin_cnt > 0) ? (margin_sum / (float)margin_cnt) : 0.0f;
    }
}

// ===========================================================================
// Apache-2.0 Looped-DFlash2 Support (cfkydev/Inkling-2-Mini-Looped-DFlash2 &
// chafreaky/spark-plug commit 4d9ee1bf; see THIRD_PARTY_NOTICES.md).
// Modifications: adapted to inkling-gb10's FP32 residual stream + D5DraftDynState,
// backward-compatible behind auto-detection & INKLING_D5_DLOOP_PASSES=0/1/2.
// ===========================================================================
// ===========================================================================
// P0 Fix (r258):
//   1. Save un-normed layer-5 residual (`d_loop_prev_x`) for LoopController
//      (matches spark-plug `d.x` at dflash2.cu:2576,2820; NOT post-final_norm).
//   2. Templated NP hot-vocab stage-1 kernels (`NP=8` + `NP=7`) cut dp=15
//      hot-vocab DRAM reads 3x -> 2x and remove the D2D tail copy.
//   3. Per-pass CUDA-Graph capture for `d5_emit_looped_pass_body`.
//   4. Expose `dflash_draft_block_size` & `dflash_draft_block16_conf` so all
//      15 draft slots (and Pass-1's refined `[lp+1..16)` tail) reach verify.
// ===========================================================================
__global__ void d5_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

template <int NP>
__global__ __launch_bounds__(256, 2) void d5_hot_vocab_nvfp4_topk16_stage1_np_kernel(
    const __half* __restrict__ x_h,
    const uint8_t* __restrict__ hot_fp4,
    const uint8_t* __restrict__ hot_scale_blk,
    const float* __restrict__ hot_outer,
    const int32_t* __restrict__ hot_to_vocab,
    int hot_vocab_n,
    int K,
    float* __restrict__ s1_vals,
    int32_t* __restrict__ s1_ids
) {
    constexpr int WARPS = 8;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_chunks = gridDim.x;
    int total_warps = num_chunks * WARPS;
    int global_warp = blockIdx.x * WARPS + warp_id;
    int warp_base = warp_id * D5_SEL_TOPK;

    __shared__ float s_wv[NP][WARPS * D5_SEL_TOPK];
    __shared__ int32_t s_wi[NP][WARPS * D5_SEL_TOPK];

    if (lane < D5_SEL_TOPK) {
        #pragma unroll
        for (int m = 0; m < NP; ++m) {
            s_wv[m][warp_base + lane] = -INFINITY;
            s_wi[m][warp_base + lane] = INT32_MAX;
        }
    }
    __syncwarp();

    float min_v[NP];
    int32_t min_id[NP];
    int min_s[NP];
    #pragma unroll
    for (int m = 0; m < NP; ++m) {
        min_v[m] = -INFINITY;
        min_id[m] = INT32_MAX;
        min_s[m] = 0;
    }

    const uint64_t l2_pol = l2_policy_evict_first();
    const int n_blks = K >> 4;
    for (int row = global_warp; row < hot_vocab_n; row += total_warps) {
        const uint2* w2 = reinterpret_cast<const uint2*>(hot_fp4 + (size_t)row * (K >> 1));
        const uint8_t* ws = hot_scale_blk + (size_t)row * n_blks;
        float acc[NP];
        #pragma unroll
        for (int m = 0; m < NP; ++m) acc[m] = 0.0f;

        for (int b = lane; b < n_blks; b += 32) {
            uint2 wp = ld_stream_evict_first_u2(w2 + b, l2_pol);
            float sc = d_decode_fp8(__ldg(ws + b));
            __half2 dw[8];
            dw[0] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x));
            dw[1] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> 8));
            dw[2] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> 16));
            dw[3] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> 24));
            dw[4] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y));
            dw[5] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> 8));
            dw[6] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> 16));
            dw[7] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> 24));
            int k0 = b << 4;
            #pragma unroll
            for (int m = 0; m < NP; ++m) {
                float blk_sum = d5_dot16_nvfp4_h2_fast(dw, x_h + (size_t)m * K + k0);
                acc[m] = fmaf(blk_sum, sc, acc[m]);
            }
        }
        float outer = __ldg(hot_outer + row);
        int32_t gid = __ldg(hot_to_vocab + row);
        #pragma unroll
        for (int m = 0; m < NP; ++m) {
            float v = d_warp_sum(acc[m]) * outer;
            if (__any_sync(0xFFFFFFFFu, !isfinite(v))) {
                v = d5_recompute_row_nvfp4_fp32(w2, ws, n_blks, x_h + (size_t)m * K, lane) * outer;
            }
            if (lane == 0) {
                v = isfinite(v) ? v : (v > 0.0f ? INFINITY : -INFINITY);
                if (v > min_v[m] || (v == min_v[m] && gid < min_id[m])) {
                    int slot = warp_base + min_s[m];
                    s_wv[m][slot] = v;
                    s_wi[m][slot] = gid;
                    float nv = s_wv[m][warp_base];
                    int32_t ni = s_wi[m][warp_base];
                    int ns = 0;
                    #pragma unroll
                    for (int s = 1; s < D5_SEL_TOPK; ++s) {
                        float cv = s_wv[m][warp_base + s];
                        int32_t ci = s_wi[m][warp_base + s];
                        if (cv < nv || (cv == nv && ci > ni)) { nv = cv; ni = ci; ns = s; }
                    }
                    min_v[m] = nv; min_id[m] = ni; min_s[m] = ns;
                }
            }
        }
    }
    __syncthreads();

    if (warp_id < NP) {
        int p = warp_id;
        float lv[4];
        int32_t li[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = lane + c * 32;
            lv[c] = s_wv[p][idx];
            li[c] = s_wi[p][idx];
        }
        int obase = (p * num_chunks + blockIdx.x) * D5_SEL_TOPK;
        for (int k = 0; k < D5_SEL_TOPK; ++k) {
            float bv = lv[0]; int32_t bi = li[0];
            #pragma unroll
            for (int c = 1; c < 4; ++c) {
                if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; }
            }
            d5_warp_reduce_argmax(bv, bi);
            int32_t wi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if (lane == 0) { s1_vals[obase + k] = bv; s1_ids[obase + k] = wi; }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (li[c] == wi) { lv[c] = -INFINITY; li[c] = INT32_MAX; }
            }
        }
    }
}

template <int NP>
__global__ void d5_hot_vocab_fp8_topk16_stage1_np_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ hot_fp8,
    const float* __restrict__ hot_scale,
    const int32_t* __restrict__ hot_to_vocab,
    int hot_vocab_n,
    int K,
    float* __restrict__ s1_vals,
    int32_t* __restrict__ s1_ids
) {
    constexpr int WARPS = 8;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_chunks = gridDim.x;
    int total_warps = num_chunks * WARPS;
    int global_warp = blockIdx.x * WARPS + warp_id;
    int warp_base = warp_id * D5_SEL_TOPK;

    __shared__ float s_wv[NP][WARPS * D5_SEL_TOPK];
    __shared__ int32_t s_wi[NP][WARPS * D5_SEL_TOPK];

    if (lane < D5_SEL_TOPK) {
        #pragma unroll
        for (int m = 0; m < NP; ++m) {
            s_wv[m][warp_base + lane] = -INFINITY;
            s_wi[m][warp_base + lane] = INT32_MAX;
        }
    }
    __syncwarp();

    float min_v[NP];
    int32_t min_id[NP];
    int min_s[NP];
    #pragma unroll
    for (int m = 0; m < NP; ++m) {
        min_v[m] = -INFINITY;
        min_id[m] = INT32_MAX;
        min_s[m] = 0;
    }

    const uint64_t l2_pol = l2_policy_evict_first();
    const int chunks = K / 16;
    for (int row = global_warp; row < hot_vocab_n; row += total_warps) {
        const uint4* w4 = reinterpret_cast<const uint4*>(hot_fp8 + (size_t)row * K);
        float acc[NP];
        #pragma unroll
        for (int m = 0; m < NP; ++m) acc[m] = 0.0f;

        for (int c = lane; c < chunks; c += 32) {
            uint4 wp = ld_stream_evict_first_u4(w4 + c, l2_pol);
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wp);
            float2 dw[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dw[j] = __half22float2(static_cast<__half2>(__nv_cvt_fp8x2_to_halfraw2(
                    static_cast<__nv_fp8x2_storage_t>(w16[j]), __NV_E4M3)));
            }
            int k0 = c * 16;
            #pragma unroll
            for (int m = 0; m < NP; ++m) {
                const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)m * K + k0);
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
        float sc = __ldg(hot_scale + row);
        int32_t gid = __ldg(hot_to_vocab + row);
        #pragma unroll
        for (int m = 0; m < NP; ++m) {
            float v = d_warp_sum(acc[m]) * sc;
            if (lane == 0) {
                v = isfinite(v) ? v : (v > 0.0f ? INFINITY : -INFINITY);
                if (v > min_v[m] || (v == min_v[m] && gid < min_id[m])) {
                    int slot = warp_base + min_s[m];
                    s_wv[m][slot] = v;
                    s_wi[m][slot] = gid;
                    float nv = s_wv[m][warp_base];
                    int32_t ni = s_wi[m][warp_base];
                    int ns = 0;
                    #pragma unroll
                    for (int s = 1; s < D5_SEL_TOPK; ++s) {
                        float cv = s_wv[m][warp_base + s];
                        int32_t ci = s_wi[m][warp_base + s];
                        if (cv < nv || (cv == nv && ci > ni)) { nv = cv; ni = ci; ns = s; }
                    }
                    min_v[m] = nv; min_id[m] = ni; min_s[m] = ns;
                }
            }
        }
    }
    __syncthreads();

    if (warp_id < NP) {
        int p = warp_id;
        float lv[4];
        int32_t li[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = lane + c * 32;
            lv[c] = s_wv[p][idx];
            li[c] = s_wi[p][idx];
        }
        int obase = (p * num_chunks + blockIdx.x) * D5_SEL_TOPK;
        for (int k = 0; k < D5_SEL_TOPK; ++k) {
            float bv = lv[0]; int32_t bi = li[0];
            #pragma unroll
            for (int c = 1; c < 4; ++c) {
                if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; }
            }
            d5_warp_reduce_argmax(bv, bi);
            int32_t wi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if (lane == 0) { s1_vals[obase + k] = bv; s1_ids[obase + k] = wi; }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (li[c] == wi) { lv[c] = -INFINITY; li[c] = INT32_MAX; }
            }
        }
    }
}

__global__ void d5_transpose_bf16_2d_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int rows,
    int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int r = idx / cols;
    int c = idx % cols;
    dst[(size_t)c * rows + r] = src[idx];
}

__global__ void d5_blend_bf16_kernel(
    const __nv_bfloat16* __restrict__ prev,
    __nv_bfloat16* __restrict__ cur,
    float beta,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float va = __bfloat162float(prev[i]);
        float vb = __bfloat162float(cur[i]);
        cur[i] = __float2bfloat16_rn((1.0f - beta) * va + beta * vb);
    }
}

__global__ void d5_build_block_input_dloop_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ embed_norm,
    const D5DraftDynState* __restrict__ d_state,
    int mask_tok,
    const int32_t* __restrict__ pfx_ids,
    const int32_t* __restrict__ pfx_len_dev,
    float* __restrict__ out_f32
) {
    int m = blockIdx.x;
    int plen = pfx_len_dev ? *pfx_len_dev : 0;
    int tok = (m == 0) ? d_state->anchor_tok : ((m <= plen && pfx_ids) ? pfx_ids[m - 1] : mask_tok);
    if (tok < 0 || tok >= D_FULL_VOCAB) tok = mask_tok;
    int tid = threadIdx.x;
    const __nv_bfloat16* row = embed_table + (size_t)tok * D5_HIDDEN;
    float* dst = out_f32 + (size_t)m * D5_HIDDEN;
    __shared__ float s_sq[8];
    float sq = 0.0f;
    for (int i = tid; i < D5_HIDDEN; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        sq = fmaf(v, v, sq);
    }
    sq = d_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)D5_HIDDEN + D_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < D5_HIDDEN; i += blockDim.x) {
        dst[i] = __bfloat162float(row[i]) * inv * __bfloat162float(embed_norm[i]);
    }
}

// Exact FP32 gated_hidden_recurrence matching LoopController (rank=64, max_loops=3).
__global__ void d5_loop_embed_gate_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ embed_norm,
    const D5DraftDynState* __restrict__ d_state,
    int mask_tok,
    const int32_t* __restrict__ pfx_ids,
    const int32_t* __restrict__ pfx_len_dev,
    const __nv_bfloat16* __restrict__ prev_h_bf16, // [blk, D5_HIDDEN]
    const __nv_bfloat16* __restrict__ msg_norm,    // [D5_HIDDEN]
    const __nv_bfloat16* __restrict__ down_w,      // [64, 2*D5_HIDDEN]
    const __nv_bfloat16* __restrict__ forget_w_T,  // [64, D5_HIDDEN]
    const __nv_bfloat16* __restrict__ gain_w_T,    // [64, D5_HIDDEN]
    const __nv_bfloat16* __restrict__ step_emb,    // [3, D5_HIDDEN]
    const int32_t* __restrict__ loop_r_dev,
    float* __restrict__ out_f32                    // [blk, D5_HIDDEN]
) {
    constexpr int NT = 256;
    constexpr int R = D5_LOOP_RANK;
    constexpr int CH = D5_HIDDEN / NT; // 2304 / 256 = 9
    static_assert(D5_HIDDEN % NT == 0, "D5_HIDDEN must be divisible by 256");

    __shared__ float s_e[D5_HIDDEN];
    __shared__ float s_m[D5_HIDDEN];
    __shared__ float s_z[R];
    __shared__ float s_warp[NT / 32];
    __shared__ float s_inv;

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int plen = pfx_len_dev ? *pfx_len_dev : 0;
    int tok = (row == 0) ? d_state->anchor_tok : ((row <= plen && pfx_ids) ? pfx_ids[row - 1] : mask_tok);
    if (tok < 0 || tok >= D_FULL_VOCAB) tok = mask_tok;

    // 1. RMSNorm token embedding -> BF16 rounded -> s_e
    const __nv_bfloat16* emb_row = embed_table + (size_t)tok * D5_HIDDEN;
    float e_raw[CH];
    float sq_e = 0.0f;
    #pragma unroll
    for (int k = 0; k < CH; ++k) {
        int c = tid + k * NT;
        float v = __bfloat162float(emb_row[c]);
        e_raw[k] = v;
        sq_e = fmaf(v, v, sq_e);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq_e += __shfl_down_sync(0xffffffffu, sq_e, d);
    if (lane == 0) s_warp[warp] = sq_e;
    __syncthreads();
    if (tid < 8) {
        float v = s_warp[tid];
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffu, v, d);
        if (tid == 0) s_inv = rsqrtf(v * (1.0f / (float)D5_HIDDEN) + D_RMS_EPS);
    }
    __syncthreads();
    float inv_e = s_inv;
    #pragma unroll
    for (int k = 0; k < CH; ++k) {
        int c = tid + k * NT;
        __nv_bfloat16 eb = __float2bfloat16_rn(e_raw[k] * inv_e * __bfloat162float(embed_norm[c]));
        s_e[c] = __bfloat162float(eb);
    }

    // 2. Load h_prev and compute msg = rms_norm(h_prev, msg_norm) -> s_m
    const __nv_bfloat16* hp_row = prev_h_bf16 + (size_t)row * D5_HIDDEN;
    float h_raw[CH];
    float sq_h = 0.0f;
    #pragma unroll
    for (int k = 0; k < CH; ++k) {
        int c = tid + k * NT;
        float v = __bfloat162float(hp_row[c]);
        h_raw[k] = v;
        sq_h = fmaf(v, v, sq_h);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq_h += __shfl_down_sync(0xffffffffu, sq_h, d);
    if (lane == 0) s_warp[warp] = sq_h;
    __syncthreads();
    if (tid < 8) {
        float v = s_warp[tid];
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffu, v, d);
        if (tid == 0) s_inv = rsqrtf(v * (1.0f / (float)D5_HIDDEN) + D_RMS_EPS);
    }
    __syncthreads();
    float inv_h = s_inv;
    #pragma unroll
    for (int k = 0; k < CH; ++k) {
        int c = tid + k * NT;
        s_m[c] = h_raw[k] * inv_h * __bfloat162float(msg_norm[c]);
    }
    __syncthreads();

    // 3. Rank-64 down projection: z = silu(cat([s_e, s_m]) @ down_w.T)
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int r = warp * 8 + k;
        const __nv_bfloat16* row_e = down_w + (size_t)r * (2 * D5_HIDDEN);
        const __nv_bfloat16* row_m = row_e + D5_HIDDEN;
        float acc = 0.0f;
        for (int i = lane; i < D5_HIDDEN; i += 32) {
            acc = fmaf(s_e[i], __bfloat162float(row_e[i]), acc);
            acc = fmaf(s_m[i], __bfloat162float(row_m[i]), acc);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, d);
        if (lane == 0) s_z[r] = acc / (1.0f + expf(-acc));
    }
    __syncthreads();

    // 4. Gated residual mixing + step_emb[loop_r] -> out_f32
    int lr = loop_r_dev ? *loop_r_dev : 1;
    if (lr < 0) lr = 0;
    if (lr >= D5_LOOP_MAX_STEPS) lr = D5_LOOP_MAX_STEPS - 1;
    const __nv_bfloat16* step_row = step_emb + (size_t)lr * D5_HIDDEN;
    float df[CH]{};
    float dg[CH]{};
    #pragma unroll 4
    for (int r = 0; r < R; ++r) {
        float zv = s_z[r];
        const __nv_bfloat16* wf_r = forget_w_T + (size_t)r * D5_HIDDEN;
        const __nv_bfloat16* wg_r = gain_w_T + (size_t)r * D5_HIDDEN;
        #pragma unroll
        for (int k = 0; k < CH; ++k) {
            int c = tid + k * NT;
            df[k] = fmaf(zv, __bfloat162float(wf_r[c]), df[k]);
            dg[k] = fmaf(zv, __bfloat162float(wg_r[c]), dg[k]);
        }
    }
    float* dst_row = out_f32 + (size_t)row * D5_HIDDEN;
    #pragma unroll
    for (int k = 0; k < CH; ++k) {
        int c = tid + k * NT;
        float g_keep = 1.0f - tanhf(df[k]);
        float g_msg  = tanhf(dg[k]);
        dst_row[c] = g_keep * s_e[c] + g_msg * s_m[c] + __bfloat162float(step_row[c]);
    }
}

__global__ void d5_patch_loop_boundary_pred_kernel(
    int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ pfx_ids,
    const int32_t* __restrict__ pfx_len_dev,
    int draft_pos
) {
    int plen = pfx_len_dev ? *pfx_len_dev : 0;
    if (plen > 0 && plen < draft_pos && pfx_ids) {
        top_ids[(size_t)(plen - 1) * D5_SEL_TOPK + 0] = pfx_ids[plen - 1];
    }
}

__global__ void d5_select_step_f32_buf_kernel(
    int32_t* __restrict__ out_tokens,
    float* __restrict__ out_mean_margin,
    float* __restrict__ out_pos_probs,
    float* __restrict__ out_pos_margins,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_vals,
    const __nv_bfloat16* __restrict__ h_proj,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    float softcap,
    const D5DraftDynState* __restrict__ d_state,
    int M, int vocab_valid,
    float sel_scale
) {
    d5_select_step_f32_body(
        out_tokens, out_mean_margin, out_pos_probs, out_pos_margins,
        top_ids, top_vals, h_proj, pred_cb, succ_cb, softcap, d_state->anchor_tok, M, vocab_valid, sel_scale);
}

// 2-Pass DLOOP tree stitch: Pass-0 supplies calibrated backup branches at interior depths
// 0..locked_p-1; Pass-1 supplies exact tip continuation from locked_p (after boundary patch).
__global__ void d5_build_ddtree_dloop_kernel(
    D5TreeDraftOutput* __restrict__ out,
    const int32_t* __restrict__ p0_top_ids,
    const float* __restrict__ p0_top_vals,
    const __nv_bfloat16* __restrict__ p0_h_proj,
    const int32_t* __restrict__ p1_top_ids,
    const float* __restrict__ p1_top_vals,
    const __nv_bfloat16* __restrict__ p1_h_proj,
    const int32_t* __restrict__ locked_toks,
    const float* __restrict__ locked_probs,
    int locked_p,
    int draft_pos,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    float softcap,
    const D5DraftDynState* __restrict__ d_state,
    int max_nodes,
    int vocab_valid,
    float dd_temp = 1.0f,
    float sel_scale = 1.0f
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_q[D5_SEL_RANK];
    __shared__ float cand_scores[D5_SEL_TOPK];
    __shared__ float cand_probs[D5_SEL_TOPK];

    __shared__ int32_t s_tokens[D5_TREE_MAX_NODES];
    __shared__ int8_t s_parent[D5_TREE_MAX_NODES];
    __shared__ int8_t s_depth[D5_TREE_MAX_NODES];
    __shared__ uint16_t s_anc_mask[D5_TREE_MAX_NODES];
    __shared__ float s_node_prob[D5_TREE_MAX_NODES];
    __shared__ uint8_t s_node_p1[D5_TREE_MAX_NODES];
    __shared__ uint8_t s_node_expanded[D5_TREE_MAX_NODES];

    __shared__ int32_t pq_parent[D5_TREE_PQ_CAP];
    __shared__ int8_t pq_p[D5_TREE_PQ_CAP];
    __shared__ int32_t pq_tok[D5_TREE_PQ_CAP];
    __shared__ float pq_prob[D5_TREE_PQ_CAP];
    __shared__ uint8_t pq_p1[D5_TREE_PQ_CAP];

    __shared__ int pq_len;
    __shared__ int admitted;
    __shared__ int cap_nodes;
    __shared__ int cur_par;
    __shared__ int cur_p;
    __shared__ int32_t cur_prev;
    __shared__ float cur_prob;
    __shared__ int cur_use_p1;
    __shared__ int cur_is_root;
    __shared__ int loop_done;
    __shared__ float margin_sum;
    __shared__ int margin_cnt;

    if (tid == 0) {
        int cap = max_nodes;
        if (cap < 1) cap = 1;
        if (cap > D5_TREE_MAX_NODES) cap = D5_TREE_MAX_NODES;
        cap_nodes = cap;

        int32_t anchor_tok = d_state->anchor_tok;
        s_tokens[0] = anchor_tok;
        s_parent[0] = -1;
        s_depth[0] = 0;
        s_anc_mask[0] = 1u;
        s_node_prob[0] = 1.0f;
        s_node_p1[0] = 0u;
        s_node_expanded[0] = 0u;
        for (int i = 1; i < D5_TREE_MAX_NODES; ++i) {
            s_tokens[i] = 0;
            s_parent[i] = -1;
            s_depth[i] = 0;
            s_anc_mask[i] = 0u;
            s_node_prob[i] = 0.0f;
            s_node_p1[i] = 0u;
            s_node_expanded[i] = 0u;
        }
        admitted = 1;
        pq_len = 0;
        margin_sum = 0.0f;
        margin_cnt = 0;

        int lp = (p1_top_ids && p1_top_vals && p1_h_proj && locked_toks && locked_probs) ? locked_p : 0;
        if (lp < 0) lp = 0;
        if (lp >= draft_pos) lp = draft_pos - 1;
        if (lp >= cap) lp = cap - 1;
        if (lp > 0) {
            float jp = 1.0f;
            for (int i = 0; i < lp; ++i) {
                float pc = locked_probs[i];
                if (!isfinite(pc) || pc < 0.0f) pc = 0.0f;
                if (pc > 1.0f) pc = 1.0f;
                jp *= pc;
                int m = admitted++;
                s_tokens[m] = locked_toks[i];
                s_parent[m] = (int8_t)(m - 1);
                s_depth[m] = (int8_t)(i + 1);
                s_anc_mask[m] = (uint16_t)(s_anc_mask[m - 1] | (uint16_t)(1u << m));
                s_node_prob[m] = jp;
                s_node_p1[m] = (i == lp - 1) ? 1u : 0u;
            }
        }
        if (cap > 1) {
            cur_par = 0;
            cur_p = 0;
            cur_prev = anchor_tok;
            cur_prob = 1.0f;
            cur_use_p1 = 0;
            cur_is_root = 1;
            s_node_expanded[0] = 1u;
            loop_done = 0;
        } else {
            loop_done = 1;
        }
    }
    __syncthreads();

    while (!loop_done) {
        int p = cur_p;
        int32_t prev = cur_prev;
        const int32_t* top_ids = cur_use_p1 ? p1_top_ids : p0_top_ids;
        const float* top_vals = cur_use_p1 ? p1_top_vals : p0_top_vals;
        const __nv_bfloat16* h_proj = cur_use_p1 ? p1_h_proj : p0_h_proj;

        bool valid_prev = (prev >= 0 && prev < D5_CODEBOOK_VOCAB);
        smem_q[tid] = valid_prev
            ? (__bfloat162float(pred_cb[(size_t)prev * D5_SEL_RANK + tid]) *
               __bfloat162float(h_proj[(size_t)p * D5_SEL_RANK + tid]))
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int j = warp + pass * 8;
            int32_t cand = top_ids[(size_t)p * D5_SEL_TOPK + j];
            if (cand < 0 || cand >= vocab_valid || cand >= D5_CODEBOOK_VOCAB) {
                if (lane == 0) cand_scores[j] = -INFINITY;
                continue;
            }
            float dot = 0.0f;
            if (sel_scale != 0.0f) {
                const __nv_bfloat16* s_row = succ_cb + (size_t)cand * D5_SEL_RANK;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int r = lane + k * 32;
                    dot = fmaf(smem_q[r], __bfloat162float(s_row[r]), dot);
                }
                dot = d_warp_sum(dot) * sel_scale;
            }
            if (lane == 0) {
                float score = top_vals[(size_t)p * D5_SEL_TOPK + j] + dot;
                if (softcap > 0.0f && isfinite(score)) {
                    score = softcap * tanhf(score / softcap);
                }
                cand_scores[j] = score;
            }
        }
        __syncthreads();

        if (warp == 0) {
            float v = (lane < D5_SEL_TOPK) ? cand_scores[lane] : -INFINITY;
            int32_t id = (lane < D5_SEL_TOPK) ? top_ids[(size_t)p * D5_SEL_TOPK + lane] : INT32_MAX;
            float bv = v;
            int32_t bi = id;
            d5_warp_reduce_argmax(bv, bi);
            bv = __shfl_sync(0xFFFFFFFFu, bv, 0);
            bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            float v2 = (lane < D5_SEL_TOPK && id != bi) ? v : -INFINITY;
            int32_t i2 = (lane < D5_SEL_TOPK && id != bi) ? id : INT32_MAX;
            d5_warp_reduce_argmax(v2, i2);
            float inv_temp = (dd_temp > 0.0f) ? (1.0f / dd_temp) : 1.0f;
            float e = (lane < D5_SEL_TOPK && isfinite(v) && isfinite(bv)) ? expf((v - bv) * inv_temp) : 0.0f;
            float denom = d_warp_sum(e);
            denom = __shfl_sync(0xFFFFFFFFu, denom, 0);
            if (lane < D5_SEL_TOPK) {
                cand_probs[lane] = (denom > 0.0f) ? (e / denom) : 0.0f;
            }
            if (lane == 0) {
                if (isfinite(bv) && isfinite(v2)) {
                    margin_sum += (bv - v2);
                    margin_cnt += 1;
                } else if (isfinite(bv)) {
                    margin_cnt += 1;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int k_branch = (cur_is_root || p <= 2) ? 4 : 3;
            uint16_t picked_mask = 0u;
            for (int r = 0; r < k_branch; ++r) {
                float best_s = -INFINITY;
                int32_t best_id = INT32_MAX;
                int best_j = -1;
                for (int j = 0; j < D5_SEL_TOPK; ++j) {
                    if ((picked_mask >> j) & 1u) continue;
                    float sc = cand_scores[j];
                    int32_t id = top_ids[(size_t)p * D5_SEL_TOPK + j];
                    if (id < 0 || id >= vocab_valid || id >= D5_CODEBOOK_VOCAB || !isfinite(sc)) continue;
                    if (best_j < 0 || sc > best_s || (sc == best_s && id < best_id)) {
                        best_s = sc;
                        best_id = id;
                        best_j = j;
                    }
                }
                if (best_j < 0) break;
                picked_mask |= (uint16_t)(1u << best_j);
                float p_child = cur_prob * cand_probs[best_j];
                if (!((cur_is_root && r == 0) || p_child >= 0.03f)) continue;
                // Skip exact duplicate sibling already locked under cur_par.
                bool dup = false;
                for (int i = 1; i < admitted; ++i) {
                    if (s_parent[i] == cur_par && s_tokens[i] == best_id) { dup = true; break; }
                }
                if (dup) continue;
                if (pq_len < D5_TREE_PQ_CAP) {
                    int idx = pq_len++;
                    pq_parent[idx] = cur_par;
                    pq_p[idx] = (int8_t)p;
                    pq_tok[idx] = best_id;
                    pq_prob[idx] = p_child;
                    pq_p1[idx] = (uint8_t)cur_use_p1;
                } else {
                    int min_i = 0;
                    float min_p = pq_prob[0];
                    for (int i = 1; i < D5_TREE_PQ_CAP; ++i) {
                        if (pq_prob[i] < min_p) { min_p = pq_prob[i]; min_i = i; }
                    }
                    if (p_child > min_p) {
                        pq_parent[min_i] = cur_par;
                        pq_p[min_i] = (int8_t)p;
                        pq_tok[min_i] = best_id;
                        pq_prob[min_i] = p_child;
                        pq_p1[min_i] = (uint8_t)cur_use_p1;
                    }
                }
            }

            // Expand any unexpanded pre-locked nodes first (Pass-0 interior backups + Pass-1 tip).
            bool expanded = false;
            for (int u = 1; u < admitted; ++u) {
                if (!s_node_expanded[u] && s_depth[u] < draft_pos) {
                    s_node_expanded[u] = 1u;
                    cur_par = u;
                    cur_p = (int)s_depth[u];
                    cur_prev = s_tokens[u];
                    cur_prob = s_node_prob[u];
                    cur_use_p1 = (int)s_node_p1[u];
                    cur_is_root = 0;
                    expanded = true;
                    break;
                }
            }
            if (!expanded) {
                while (admitted < cap_nodes && pq_len > 0) {
                    int best_i = 0;
                    float best_p = pq_prob[0];
                    for (int i = 1; i < pq_len; ++i) {
                        if (pq_prob[i] > best_p) { best_p = pq_prob[i]; best_i = i; }
                    }
                    int last = --pq_len;
                    int32_t b_par = pq_parent[best_i];
                    int8_t b_pos = pq_p[best_i];
                    int32_t b_tok = pq_tok[best_i];
                    float b_prob = pq_prob[best_i];
                    uint8_t b_p1 = pq_p1[best_i];
                    if (best_i != last) {
                        pq_parent[best_i] = pq_parent[last];
                        pq_p[best_i] = pq_p[last];
                        pq_tok[best_i] = pq_tok[last];
                        pq_prob[best_i] = pq_prob[last];
                        pq_p1[best_i] = pq_p1[last];
                    }
                    int m = admitted++;
                    s_tokens[m] = b_tok;
                    s_parent[m] = (int8_t)b_par;
                    s_depth[m] = (int8_t)(b_pos + 1);
                    s_anc_mask[m] = (uint16_t)(s_anc_mask[b_par] | (uint16_t)(1u << m));
                    s_node_prob[m] = b_prob;
                    s_node_p1[m] = b_p1;
                    s_node_expanded[m] = 1u;
                    int p_next = (int)b_pos + 1;
                    if (p_next < draft_pos && admitted < cap_nodes) {
                        cur_par = m;
                        cur_p = p_next;
                        cur_prev = b_tok;
                        cur_prob = b_prob;
                        cur_use_p1 = (int)b_p1;
                        cur_is_root = 0;
                        expanded = true;
                        break;
                    }
                }
            }
            if (!expanded) loop_done = 1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        constexpr int N_CANDS = 9;
        const int b_cands[N_CANDS] = {1, 2, 3, 4, 5, 6, 8, 12, 16};
        const float verify_ms[N_CANDS] = {23.8f, 28.5f, 32.5f, 36.0f, 39.5f, 43.0f, 48.0f, 55.0f, 65.0f};
        int best_b = 1;
        float best_rate = -1.0f;
        float pref = 0.0f;
        int acc_idx = 0;
        for (int k = 0; k < N_CANDS; ++k) {
            int b = b_cands[k];
            if (b > admitted) break;
            while (acc_idx < b) pref += s_node_prob[acc_idx++];
            float rate = pref / (3.1f + verify_ms[k]);
            if (rate > best_rate) { best_rate = rate; best_b = b; }
        }
        for (int i = 0; i < D5_TREE_MAX_NODES; ++i) {
            if (i < best_b) {
                out->tokens[i] = s_tokens[i];
                out->parent[i] = s_parent[i];
                out->depth[i] = s_depth[i];
                out->anc_mask[i] = s_anc_mask[i];
                out->node_prob[i] = s_node_prob[i];
            } else {
                out->tokens[i] = 0;
                out->parent[i] = -1;
                out->depth[i] = 0;
                out->anc_mask[i] = 0u;
                out->node_prob[i] = 0.0f;
            }
        }
        out->node_count = best_b;
        out->mean_margin = (margin_cnt > 0) ? (margin_sum / (float)margin_cnt) : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Unified v3 / v5 Lifecycle & Inference Entrypoints
// ---------------------------------------------------------------------------
void dflash_init(
    DFlashDrafterGpu* df,
    const InklingDFlashUpload* up,
    const __nv_bfloat16* target_unembed,
    int ctx_cap,
    cudaStream_t stream
) {
    memset(df, 0, sizeof(*df));
    df->is_v5 = false;
    df->ctx_cap = ctx_cap;

    // Softmax each of the 4 rows of fuse_weight [4, 4] BF16 -> FP32
    float h_alpha[16];
    const uint16_t* fw = static_cast<const uint16_t*>(up->fuse_weight);
    for (int r = 0; r < 4; ++r) {
        float vals[4];
        float mx = -1e30f;
        for (int c = 0; c < 4; ++c) {
            uint32_t bits = static_cast<uint32_t>(fw[r * 4 + c]) << 16;
            float v; memcpy(&v, &bits, 4);
            vals[c] = v;
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int c = 0; c < 4; ++c) { vals[c] = expf(vals[c] - mx); sum += vals[c]; }
        for (int c = 0; c < 4; ++c) h_alpha[r * 4 + c] = vals[c] / sum;
    }
    df->d_fuse_alpha = static_cast<float*>(df_alloc_copy(h_alpha, 16 * sizeof(float), stream));
    df->mask_embed = static_cast<__nv_bfloat16*>(df_alloc_copy(up->mask_embed, D_HIDDEN * 2, stream));
    df->final_norm = static_cast<__nv_bfloat16*>(df_alloc_copy(up->final_norm, D_HIDDEN * 2, stream));

    for (int l = 0; l < D_LAYERS; ++l) {
        auto& L = df->layers[l];
        const auto& S = up->layers[l];
        L.dflare_norm  = static_cast<__nv_bfloat16*>(df_alloc_copy(S.dflare_norm, D_HIDDEN * 2, stream));
        L.input_ln     = static_cast<__nv_bfloat16*>(df_alloc_copy(S.input_ln, D_HIDDEN * 2, stream));
        L.post_attn_ln = static_cast<__nv_bfloat16*>(df_alloc_copy(S.post_attn_ln, D_HIDDEN * 2, stream));
        L.q_proj       = static_cast<__nv_bfloat16*>(df_alloc_copy(S.q_proj, (size_t)D_Q_DIM * D_HIDDEN * 2, stream));
        L.k_proj       = static_cast<__nv_bfloat16*>(df_alloc_copy(S.k_proj, (size_t)D_KV_DIM * D_HIDDEN * 2, stream));
        L.v_proj       = static_cast<__nv_bfloat16*>(df_alloc_copy(S.v_proj, (size_t)D_KV_DIM * D_HIDDEN * 2, stream));
        L.o_proj       = static_cast<__nv_bfloat16*>(df_alloc_copy(S.o_proj, (size_t)D_HIDDEN * D_Q_DIM * 2, stream));
        L.k_proj_ctx   = static_cast<__nv_bfloat16*>(df_alloc_copy(S.k_proj_ctx, (size_t)D_KV_DIM * D_HIDDEN * 2, stream));
        L.v_proj_ctx   = static_cast<__nv_bfloat16*>(df_alloc_copy(S.v_proj_ctx, (size_t)D_KV_DIM * D_HIDDEN * 2, stream));
        L.q_norm       = static_cast<__nv_bfloat16*>(df_alloc_copy(S.q_norm, D_HEAD_DIM * 2, stream));
        L.k_norm       = static_cast<__nv_bfloat16*>(df_alloc_copy(S.k_norm, D_HEAD_DIM * 2, stream));
        L.k_norm_ctx   = static_cast<__nv_bfloat16*>(df_alloc_copy(S.k_norm_ctx, D_HEAD_DIM * 2, stream));
        L.gate_proj    = static_cast<__nv_bfloat16*>(df_alloc_copy(S.gate_proj, (size_t)D_INTER * D_HIDDEN * 2, stream));
        L.up_proj      = static_cast<__nv_bfloat16*>(df_alloc_copy(S.up_proj, (size_t)D_INTER * D_HIDDEN * 2, stream));
        L.down_proj    = static_cast<__nv_bfloat16*>(df_alloc_copy(S.down_proj, (size_t)D_HIDDEN * D_INTER * 2, stream));
        cudaMalloc(&df->ctx_k[l], (size_t)ctx_cap * D_KV_DIM * 2);
        cudaMalloc(&df->ctx_v[l], (size_t)ctx_cap * D_KV_DIM * 2);
    }

    df->mkv_dflare_norm  = static_cast<__nv_bfloat16*>(df_alloc_copy(up->mkv_dflare_norm, D_HIDDEN * 2, stream));
    df->mkv_w1           = static_cast<__nv_bfloat16*>(df_alloc_copy(up->mkv_w1, (size_t)201024 * D_MARKOV_RANK * 2, stream));
    df->mkv_rnn_proj_w   = static_cast<__nv_bfloat16*>(df_alloc_copy(up->mkv_rnn_proj_w, (size_t)768 * 5120 * 2, stream));
    df->mkv_rnn_proj_b   = static_cast<__nv_bfloat16*>(df_alloc_copy(up->mkv_rnn_proj_b, 768 * 2, stream));
    df->mkv_hidden_out_w = static_cast<__nv_bfloat16*>(df_alloc_copy(up->mkv_hidden_out_w, (size_t)D_HIDDEN * D_MARKOV_RANK * 2, stream));
    df->mkv_hidden_out_b = static_cast<__nv_bfloat16*>(df_alloc_copy(up->mkv_hidden_out_b, D_HIDDEN * 2, stream));

    // Quantize frequency-sorted hot-vocab FP8 draft head ONCE
    std::vector<int32_t> h_hot;
    if (up->hot_vocab_ids && up->hot_vocab_n > 0) {
        h_hot.assign(up->hot_vocab_ids, up->hot_vocab_ids + up->hot_vocab_n);
    } else {
        h_hot.resize(D_FULL_VOCAB);
        for (int i = 0; i < D_FULL_VOCAB; ++i) h_hot[i] = i;
    }
    int hv_cap = d5_hot_vocab_cap();
    if (hv_cap > 0 && static_cast<size_t>(hv_cap) < h_hot.size()) {
        h_hot.resize(static_cast<size_t>(hv_cap));
    }
    df->hot_vocab_n = static_cast<int>(h_hot.size());
    fprintf(stderr, "[DFLASH2-V5] Effective hot-vocab size: %d (cap=%d)\n", df->hot_vocab_n, hv_cap);
    cudaMalloc(&df->hot_fp8, (size_t)df->hot_vocab_n * D_HIDDEN);
    cudaMalloc(&df->hot_scale, df->hot_vocab_n * sizeof(float));
    df->hot_to_vocab = static_cast<int32_t*>(df_alloc_copy(h_hot.data(), h_hot.size() * sizeof(int32_t), stream));
    quantize_hot_vocab_fp8_kernel<<<df->hot_vocab_n, 256, 0, stream>>>(
        target_unembed, df->hot_to_vocab, df->hot_vocab_n, df->hot_fp8, df->hot_scale);

    // Scratchpads
    cudaMalloc(&df->d_cur, D_BLOCK * D_HIDDEN * sizeof(float));
    cudaMalloc(&df->d_norm, D_BLOCK * D_HIDDEN * 2);
    cudaMalloc(&df->d_q, D_BLOCK * D_Q_DIM * 2);
    cudaMalloc(&df->d_k, D_BLOCK * D_KV_DIM * 2);
    cudaMalloc(&df->d_v, D_BLOCK * D_KV_DIM * 2);
    cudaMalloc(&df->d_attn, D_BLOCK * D_Q_DIM * 2);
    cudaMalloc(&df->d_wo, D_BLOCK * D_HIDDEN * 2);
    cudaMalloc(&df->d_gate, D_BLOCK * D_INTER * 2);
    cudaMalloc(&df->d_up, D_BLOCK * D_INTER * 2);
    cudaMalloc(&df->d_mlp, D_BLOCK * D_HIDDEN * 2);
    cudaMalloc(&df->d_f_rnn, D_BLOCK * D_HIDDEN * sizeof(float));
    cudaMalloc(&df->d_rnn_state, D_MARKOV_RANK * sizeof(float));
    cudaMalloc(&df->d_joint5120, 5120 * 2);
    cudaMalloc(&df->d_proj768, 768 * 2);
    cudaMalloc(&df->d_markov256, D_MARKOV_RANK * 2);
    cudaMalloc(&df->d_h_eff, D_HIDDEN * 2);
    cudaMalloc(&df->d_blk_vals, 192 * sizeof(float));
    cudaMalloc(&df->d_blk_ids, 192 * sizeof(int32_t));
    cudaMalloc(&df->d_draft_toks, D_BLOCK * sizeof(int32_t));

    df->loaded = true;
    cudaStreamSynchronize(stream);
}

void dflash_destroy(DFlashDrafterGpu* df);

DFlashDrafterGpu* dflash_create_and_init(
    const InklingDFlashUpload* up,
    const __nv_bfloat16* target_unembed,
    int ctx_cap,
    cudaStream_t stream
) {
    auto* df = new DFlashDrafterGpu();
    dflash_init(df, up, target_unembed, ctx_cap, stream);
    return df;
}

DFlashDrafterGpu* dflash2_v5_create_and_init(
    const InklingDFlash2V5Upload* up,
    const __nv_bfloat16* target_unembed,
    int ctx_cap,
    int max_seqs,
    cudaStream_t stream
) {
    if (!up || up->mask_token_id < 0 || up->mask_token_id >= D_FULL_VOCAB) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: invalid mask_token_id=%d (expected [0, %d))\n",
                up ? up->mask_token_id : -1, D_FULL_VOCAB);
        return nullptr;
    }
    // Check block_size & Looped-DFlash2 configuration (zero/null => legacy v5/v7/v8 path).
    int blk_cfg = (up->block_size == 0) ? D_BLOCK : up->block_size;
    if (blk_cfg != 8 && blk_cfg != 16) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: unsupported block_size=%d (expected 8 or 16)\n", blk_cfg);
        return nullptr;
    }
    if (up->has_loop_ctrl != 0 &&
        (!up->loop_msg_norm || !up->loop_down || !up->loop_forget || !up->loop_gain || !up->loop_step_emb)) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: has_loop_ctrl=1 but one or more loop_controller pointers are null\n");
        return nullptr;
    }
    auto* df = new DFlashDrafterGpu();
    memset(df, 0, sizeof(*df));
    df->is_v5 = true;
    df->block_size = blk_cfg;
    df->draft_pos = blk_cfg - 1;
    df->all_swa = (up->all_swa != 0);
    if (up->swa_window < 0 || up->swa_window > 262144) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: invalid swa_window=%d\n", up->swa_window);
        delete df;
        return nullptr;
    }
    df->swa_window = (up->swa_window > 0) ? up->swa_window : D5_SWA_WIN;
    df->has_loop_ctrl = (up->has_loop_ctrl != 0);
    if (up->loop_rank < 0 || up->loop_rank > 4096 || up->loop_max_loops < 0 || up->loop_max_loops > 16) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: invalid loop config rank=%d max_loops=%d\n",
                up->loop_rank, up->loop_max_loops);
        delete df;
        return nullptr;
    }
    df->loop_rank = (up->loop_rank > 0) ? up->loop_rank : D5_LOOP_RANK;
    df->loop_max_loops = (up->loop_max_loops > 0) ? up->loop_max_loops : D5_LOOP_MAX_STEPS;
    df->loop_h_blend = (up->loop_h_blend >= 0.0f && up->loop_h_blend <= 1.0f && df->has_loop_ctrl)
        ? up->loop_h_blend : 1.0f;
    int max_passes = (df->loop_max_loops < 2) ? df->loop_max_loops : 2;
    df->dloop_passes = df->has_loop_ctrl
        ? ((up->dloop_passes < 0) ? 0 : ((up->dloop_passes > max_passes) ? max_passes : up->dloop_passes))
        : 0;
    const int blk = df->block_size;
    const int dp = df->draft_pos;
    df->use_nvfp4 = d5_draft_nvfp4_enabled();
    df->all_nvfp4 = df->use_nvfp4 && d5_draft_all_nvfp4_enabled();
    {
        const char* ev = getenv("INKLING_D5_KVW_CACHE");
        df->kvw_cache_enabled = !(ev && ev[0] == '0' && ev[1] == '\0');
    }
    df->ctx_cap = ctx_cap;
    df->max_seqs = (max_seqs > 0) ? max_seqs : 1;
    df->ms_global_cap = (df->max_seqs > 1) ? (ctx_cap / df->max_seqs) : ctx_cap;
    df->v5_softcap = (up->final_logit_softcap > 0.0f) ? up->final_logit_softcap : 30.0f;
    df->v5_mask_token_id = up->mask_token_id;
    fprintf(stderr, "[DFLASH2-V5] Quant mode: MLP+hot=%s | QKVO=%s | conv_proj=%s | blk=%d | all_swa=%d | W=%d | loop=%d (h_blend=%.3f, passes=%d) | max_seqs=%d | ms_global_cap=%d\n",
            df->use_nvfp4 ? "NVFP4" : "FP8",
            df->all_nvfp4 ? "NVFP4" : "FP8",
            df->all_nvfp4 ? "FP8" : "BF16",
            df->block_size, df->all_swa ? 1 : 0, df->swa_window,
            df->has_loop_ctrl ? 1 : 0, df->loop_h_blend, df->dloop_passes,
            df->max_seqs, df->ms_global_cap);

    // Temporary BF16 staging buffer for on-load FP8/NVFP4 quantization (largest matrix: gate/up [6912, 2304] = 31.8 MB)
    __nv_bfloat16* d_stage = nullptr;
    if (cudaMalloc(&d_stage, (size_t)D5_INTER * D5_HIDDEN * sizeof(__nv_bfloat16)) != cudaSuccess || !d_stage) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: failed to allocate quantization staging buffer\n");
        delete df;
        return nullptr;
    }

    df->v5_fc_bf16 = static_cast<__nv_bfloat16*>(df_alloc_copy(up->fc_weight, (size_t)D5_HIDDEN * 9216 * sizeof(__nv_bfloat16), stream));
    df->v5_hidden_norm = static_cast<__nv_bfloat16*>(df_alloc_copy(up->hidden_norm, D5_HIDDEN * 2, stream));
    df->final_norm = static_cast<__nv_bfloat16*>(df_alloc_copy(up->final_norm, D5_HIDDEN * 2, stream));

    const int64_t swa_ring_i64 = (static_cast<int64_t>(df->swa_window) * 2 > D5_SWA_RING)
        ? (static_cast<int64_t>(df->swa_window) * 2) : static_cast<int64_t>(D5_SWA_RING);
    if (swa_ring_i64 <= 0 || swa_ring_i64 > 524288) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: invalid derived swa_ring=%lld\n", (long long)swa_ring_i64);
        cudaFree(d_stage);
        dflash_destroy(df);
        return nullptr;
    }
    const int swa_ring = static_cast<int>(swa_ring_i64);
    for (int l = 0; l < D5_LAYERS; ++l) {
        auto& L = df->v5_layers[l];
        const auto& S = up->layers[l];
        L.is_global = df->all_swa ? false : (l == 1 || l == 3);
        L.rope_theta = L.is_global ? 1000000.0f : 10000.0f;
        L.kv_cap = L.is_global ? ctx_cap : swa_ring;

        L.input_ln     = static_cast<__nv_bfloat16*>(df_alloc_copy(S.input_ln, D5_HIDDEN * 2, stream));
        L.post_attn_ln = static_cast<__nv_bfloat16*>(df_alloc_copy(S.post_attn_ln, D5_HIDDEN * 2, stream));
        if (df->all_nvfp4) {
            L.q_fp4 = d5_upload_quant_nvfp4(S.q_proj, D5_Q_DIM, D5_HIDDEN, d_stage, stream);
            L.k_fp4 = d5_upload_quant_nvfp4(S.k_proj, D5_KV_DIM, D5_HIDDEN, d_stage, stream);
            L.v_fp4 = d5_upload_quant_nvfp4(S.v_proj, D5_KV_DIM, D5_HIDDEN, d_stage, stream);
            L.o_fp4 = d5_upload_quant_nvfp4(S.o_proj, D5_HIDDEN, D5_Q_DIM, d_stage, stream);
            L.attn_conv_proj_fp8 = d5_upload_quant_fp8(S.attn_conv_proj, D5_CONV_PROJ, D5_HIDDEN, d_stage, stream);
            L.mlp_conv_proj_fp8  = d5_upload_quant_fp8(S.mlp_conv_proj, D5_CONV_PROJ, D5_HIDDEN, d_stage, stream);
        } else {
            L.q_proj       = d5_upload_quant_fp8(S.q_proj, D5_Q_DIM, D5_HIDDEN, d_stage, stream);
            L.k_proj       = d5_upload_quant_fp8(S.k_proj, D5_KV_DIM, D5_HIDDEN, d_stage, stream);
            L.v_proj       = d5_upload_quant_fp8(S.v_proj, D5_KV_DIM, D5_HIDDEN, d_stage, stream);
            L.o_proj       = d5_upload_quant_fp8(S.o_proj, D5_HIDDEN, D5_Q_DIM, d_stage, stream);
            L.attn_conv_proj = static_cast<__nv_bfloat16*>(df_alloc_copy(S.attn_conv_proj, (size_t)D5_CONV_PROJ * D5_HIDDEN * 2, stream));
            L.mlp_conv_proj  = static_cast<__nv_bfloat16*>(df_alloc_copy(S.mlp_conv_proj, (size_t)D5_CONV_PROJ * D5_HIDDEN * 2, stream));
        }
        L.q_norm       = static_cast<__nv_bfloat16*>(df_alloc_copy(S.q_norm, D5_HEAD_DIM * 2, stream));
        L.k_norm       = static_cast<__nv_bfloat16*>(df_alloc_copy(S.k_norm, D5_HEAD_DIM * 2, stream));
        L.attn_conv_base = static_cast<__nv_bfloat16*>(df_alloc_copy(S.attn_conv_base, 2 * 2 * D5_HIDDEN * 2, stream));
        L.mlp_conv_base  = static_cast<__nv_bfloat16*>(df_alloc_copy(S.mlp_conv_base, 2 * 2 * D5_HIDDEN * 2, stream));
        if (df->use_nvfp4) {
            L.gate_fp4 = d5_upload_quant_nvfp4(S.gate_proj, D5_INTER, D5_HIDDEN, d_stage, stream);
            L.up_fp4   = d5_upload_quant_nvfp4(S.up_proj, D5_INTER, D5_HIDDEN, d_stage, stream);
            L.down_fp4 = d5_upload_quant_nvfp4(S.down_proj, D5_HIDDEN, D5_INTER, d_stage, stream);
            if (!L.gate_fp4.w_fp4 || !L.up_fp4.w_fp4 || !L.down_fp4.w_fp4) {
                cudaFree(d_stage);
                dflash_destroy(df);
                return nullptr;
            }
        } else {
            L.gate_proj = d5_upload_quant_fp8(S.gate_proj, D5_INTER, D5_HIDDEN, d_stage, stream);
            L.up_proj   = d5_upload_quant_fp8(S.up_proj, D5_INTER, D5_HIDDEN, d_stage, stream);
            L.down_proj = d5_upload_quant_fp8(S.down_proj, D5_HIDDEN, D5_INTER, d_stage, stream);
        }
        size_t kv_slots = L.is_global ? (size_t)L.kv_cap : ((size_t)df->max_seqs * (size_t)L.kv_cap);
        if (cudaMalloc(&L.ctx_k, kv_slots * D5_KV_DIM * 2) != cudaSuccess || !L.ctx_k ||
            cudaMalloc(&L.ctx_v, kv_slots * D5_KV_DIM * 2) != cudaSuccess || !L.ctx_v) {
            fprintf(stderr, "[DFLASH2-V5] ERROR: failed to allocate drafter context KV cache for layer %d\n", l);
            cudaFree(d_stage);
            dflash_destroy(df);
            return nullptr;
        }
    }
    cudaStreamSynchronize(stream);
    cudaFree(d_stage);

    df->v5_sel_hidden_proj = static_cast<__nv_bfloat16*>(df_alloc_copy(up->sel_hidden_proj, (size_t)D5_SEL_RANK * D5_HIDDEN * 2, stream));
    df->v5_sel_pred_cb     = static_cast<__nv_bfloat16*>(df_alloc_copy(up->sel_pred_cb, (size_t)D5_CODEBOOK_VOCAB * D5_SEL_RANK * 2, stream));
    df->v5_sel_succ_cb     = static_cast<__nv_bfloat16*>(df_alloc_copy(up->sel_succ_cb, (size_t)D5_CODEBOOK_VOCAB * D5_SEL_RANK * 2, stream));

    // Quantize 64K NVFP4 or FP8 hot-vocab head (or fallback full 200,058)
    std::vector<int32_t> h_hot;
    if (up->hot_vocab_ids && up->hot_vocab_n > 0) {
        h_hot.assign(up->hot_vocab_ids, up->hot_vocab_ids + up->hot_vocab_n);
    } else {
        h_hot.resize(D_FULL_VOCAB);
        for (int i = 0; i < D_FULL_VOCAB; ++i) h_hot[i] = i;
    }
    int hv_cap = d5_hot_vocab_cap();
    if (hv_cap > 0 && static_cast<size_t>(hv_cap) < h_hot.size()) {
        h_hot.resize(static_cast<size_t>(hv_cap));
    }
    df->hot_vocab_n = static_cast<int>(h_hot.size());
    fprintf(stderr, "[DFLASH2-V5] Effective hot-vocab size: %d (cap=%d)\n", df->hot_vocab_n, hv_cap);
    df->hot_to_vocab = static_cast<int32_t*>(df_alloc_copy(h_hot.data(), h_hot.size() * sizeof(int32_t), stream));
    if (df->use_nvfp4) {
        if (cudaMalloc(&df->hot_fp4, (size_t)df->hot_vocab_n * (D5_HIDDEN / 2)) != cudaSuccess ||
            cudaMalloc(&df->hot_fp4_scale, (size_t)df->hot_vocab_n * (D5_HIDDEN / 16)) != cudaSuccess ||
            cudaMalloc(&df->hot_fp4_outer, (size_t)df->hot_vocab_n * sizeof(float)) != cudaSuccess) {
            fprintf(stderr, "[DFLASH2-V5] ERROR: NVFP4 hot-vocab allocation failed\n");
            dflash_destroy(df);
            return nullptr;
        }
        d5_quantize_bf16_to_nvfp4_kernel<<<df->hot_vocab_n, 256, 0, stream>>>(
            target_unembed, df->hot_to_vocab, df->hot_fp4, df->hot_fp4_scale, df->hot_fp4_outer,
            df->hot_vocab_n, D5_HIDDEN);
    } else {
        if (cudaMalloc(&df->hot_fp8, (size_t)df->hot_vocab_n * D5_HIDDEN) != cudaSuccess ||
            cudaMalloc(&df->hot_scale, (size_t)df->hot_vocab_n * sizeof(float)) != cudaSuccess) {
            fprintf(stderr, "[DFLASH2-V5] ERROR: FP8 hot-vocab allocation failed\n");
            dflash_destroy(df);
            return nullptr;
        }
        quantize_hot_vocab_fp8_kernel<<<df->hot_vocab_n, 256, 0, stream>>>(
            target_unembed, df->hot_to_vocab, df->hot_vocab_n, df->hot_fp8, df->hot_scale);
    }
    if (cudaMalloc(&df->v5_x_h, (size_t)blk * D5_INTER * sizeof(__half)) != cudaSuccess) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: v5_x_h allocation failed\n");
        dflash_destroy(df);
        return nullptr;
    }

    // Scratchpads (checked allocations before host memset!)
    cudaError_t alloc_err = cudaSuccess;
    #define D5_CHECK_ALLOC(call) do { cudaError_t _e = (call); if (_e != cudaSuccess && alloc_err == cudaSuccess) alloc_err = _e; } while (0)
    D5_CHECK_ALLOC(cudaMalloc(&df->d_cur, (size_t)blk * D5_HIDDEN * sizeof(float)));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_norm, (size_t)blk * D5_HIDDEN * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_q, (size_t)blk * D5_Q_DIM * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_k, (size_t)blk * D5_KV_DIM * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_v, (size_t)blk * D5_KV_DIM * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_attn, (size_t)blk * D5_Q_DIM * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_wo, (size_t)blk * D5_HIDDEN * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_gate, (size_t)blk * D5_INTER * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_up, (size_t)blk * D5_INTER * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_mlp, (size_t)blk * D5_HIDDEN * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_draft_toks, (size_t)blk * sizeof(int32_t)));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_cat9216, (size_t)blk * 9216 * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_ctx_hid, (size_t)blk * D5_HIDDEN * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_delta_w, (size_t)blk * D5_CONV_PROJ * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_conv_out, (size_t)blk * D5_HIDDEN * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_part_out, (size_t)blk * D5_Q_HEADS * D5_MAX_ATTN_SPLITS * D5_HEAD_DIM * sizeof(float)));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_part_m, (size_t)blk * D5_Q_HEADS * D5_MAX_ATTN_SPLITS * sizeof(float)));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_part_l, (size_t)blk * D5_Q_HEADS * D5_MAX_ATTN_SPLITS * sizeof(float)));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_hot_logits, (size_t)dp * df->hot_vocab_n * sizeof(float)));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_topk_s1_vals, (size_t)dp * D5_TOPK_CHUNKS * D5_SEL_TOPK * sizeof(float)));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_topk_s1_ids, (size_t)dp * D5_TOPK_CHUNKS * D5_SEL_TOPK * sizeof(int32_t)));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_topk_vals, (size_t)dp * D5_SEL_TOPK * sizeof(float)));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_topk_ids, (size_t)dp * D5_SEL_TOPK * sizeof(int32_t)));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_h_proj, (size_t)dp * D5_SEL_RANK * 2));
    D5_CHECK_ALLOC(cudaMalloc(&df->v5_mean_margin, sizeof(float)));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_v5_state, sizeof(D5DraftDynState)));
    D5_CHECK_ALLOC(cudaMallocHost(&df->h_v5_state, sizeof(D5DraftDynState)));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_v5_out, sizeof(D5DraftOutput)));
    D5_CHECK_ALLOC(cudaMallocHost(&df->h_v5_out, sizeof(D5DraftOutput)));
    D5_CHECK_ALLOC(cudaMalloc(&df->d_v5_tree_out, sizeof(D5TreeDraftOutput)));
    D5_CHECK_ALLOC(cudaMallocHost(&df->h_v5_tree_out, sizeof(D5TreeDraftOutput)));
    #undef D5_CHECK_ALLOC
    if (alloc_err != cudaSuccess || !df->h_v5_state || !df->h_v5_out || !df->h_v5_tree_out) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: scratch allocation failed: %s\n", cudaGetErrorString(alloc_err));
        df->loaded = false;
        dflash_destroy(df);
        return nullptr;
    }
    memset(df->h_v5_state, 0, sizeof(D5DraftDynState));
    memset(df->h_v5_out, 0, sizeof(D5DraftOutput));
    memset(df->h_v5_tree_out, 0, sizeof(D5TreeDraftOutput));

    df->recent_vocab_enabled = d5_recent_vocab_enabled() && (target_unembed != nullptr) && (df->hot_vocab_n < D_FULL_VOCAB);
    df->batch_recent_enabled = d5_batch_hot_recent_enabled() && (target_unembed != nullptr) && (df->hot_vocab_n < D_FULL_VOCAB);
    df->target_unembed_bf16 = target_unembed;
    df->last_recent_n = -1;
    for (int b = 0; b < DFlashDrafterGpu::MAX_BATCH_SEQS; ++b) {
        df->last_b_recent_n[b] = -1;
    }
    if (df->recent_vocab_enabled || df->batch_recent_enabled) {
        df->hot_vocab_mask = static_cast<uint8_t*>(calloc(D_FULL_VOCAB, 1));
        df->recent_seen_mask = static_cast<uint8_t*>(calloc(D_FULL_VOCAB, 1));
        if (df->hot_vocab_mask) {
            for (int32_t tid : h_hot) {
                if (tid >= 0 && tid < D_FULL_VOCAB) df->hot_vocab_mask[tid] = 1u;
            }
        }
        if (!df->hot_vocab_mask || !df->recent_seen_mask) {
            df->recent_vocab_enabled = false;
            df->batch_recent_enabled = false;
            if (df->hot_vocab_mask) { free(df->hot_vocab_mask); df->hot_vocab_mask = nullptr; }
            if (df->recent_seen_mask) { free(df->recent_seen_mask); df->recent_seen_mask = nullptr; }
        }
    }
    if (df->recent_vocab_enabled) {
        if (!df->hot_vocab_mask || !df->recent_seen_mask ||
            cudaMallocHost(&df->h_recent_ids, D5_RECENT_CAP * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&df->d_recent_ids, D5_RECENT_CAP * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(&df->h_recent_n, sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&df->d_recent_n, sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&df->d_recent_vals, (size_t)D5_DRAFT_POS * D5_RECENT_CAP * sizeof(float)) != cudaSuccess) {
            fprintf(stderr, "[WARN] recent-256 cold vocab alloc failed; disabling\n");
            df->recent_vocab_enabled = false;
            if (!df->batch_recent_enabled) {
                if (df->hot_vocab_mask) { free(df->hot_vocab_mask); df->hot_vocab_mask = nullptr; }
                if (df->recent_seen_mask) { free(df->recent_seen_mask); df->recent_seen_mask = nullptr; }
            }
            cudaGetLastError();
        } else {
            for (int i = 0; i < D5_RECENT_CAP; ++i) {
                df->h_recent_ids[i] = INT32_MAX;
                df->last_recent_ids[i] = INT32_MAX;
            }
            *df->h_recent_n = 0;
            df->last_recent_n = 0;
            cudaMemsetAsync(df->d_recent_ids, 0xFF, D5_RECENT_CAP * sizeof(int32_t), stream);
            cudaMemsetAsync(df->d_recent_n, 0, sizeof(int32_t), stream);
            fprintf(stderr, "[DFLASH2-V5] Enabled request-local recent-%d cold vocab (hot=%d, full=%d)\n",
                    D5_RECENT_CAP, df->hot_vocab_n, D_FULL_VOCAB);
        }
    }

    // Allocate Looped-DFlash2 controller weights & scratch when enabled (Apache-2.0).
    if (df->has_loop_ctrl || dp > D5_DRAFT_POS) {
        cudaError_t lerr = cudaSuccess;
        #define D5L_ALLOC(call) do { cudaError_t _e = (call); if (_e != cudaSuccess && lerr == cudaSuccess) lerr = _e; } while (0)
        D5L_ALLOC(cudaMalloc(&df->d_loop_s1_tmp_vals, (size_t)D5_DRAFT_POS * D5_TOPK_CHUNKS * D5_SEL_TOPK * sizeof(float)));
        D5L_ALLOC(cudaMalloc(&df->d_loop_s1_tmp_ids, (size_t)D5_DRAFT_POS * D5_TOPK_CHUNKS * D5_SEL_TOPK * sizeof(int32_t)));
        D5L_ALLOC(cudaMalloc(&df->d_loop_p0_tokens, (size_t)D5_MAX_BLOCK * sizeof(int32_t)));
        D5L_ALLOC(cudaMalloc(&df->d_loop_p0_probs, (size_t)D5_MAX_DRAFT_POS * sizeof(float)));
        D5L_ALLOC(cudaMalloc(&df->d_loop_p0_margins, (size_t)D5_MAX_DRAFT_POS * sizeof(float)));
        D5L_ALLOC(cudaMalloc(&df->d_loop_p0_mean_margin, sizeof(float)));
        D5L_ALLOC(cudaMalloc(&df->d_loop_p0_topk_ids, (size_t)D5_MAX_DRAFT_POS * D5_SEL_TOPK * sizeof(int32_t)));
        D5L_ALLOC(cudaMalloc(&df->d_loop_p0_topk_vals, (size_t)D5_MAX_DRAFT_POS * D5_SEL_TOPK * sizeof(float)));
        D5L_ALLOC(cudaMalloc(&df->d_loop_p0_h_proj, (size_t)D5_MAX_DRAFT_POS * D5_SEL_RANK * sizeof(__nv_bfloat16)));
        if (df->has_loop_ctrl) {
            df->loop_msg_norm = static_cast<__nv_bfloat16*>(df_alloc_copy(up->loop_msg_norm, (size_t)D5_HIDDEN * 2, stream));
            df->loop_down     = static_cast<__nv_bfloat16*>(df_alloc_copy(up->loop_down, (size_t)D5_LOOP_RANK * (2 * D5_HIDDEN) * 2, stream));
            df->loop_step_emb = static_cast<__nv_bfloat16*>(df_alloc_copy(up->loop_step_emb, (size_t)D5_LOOP_MAX_STEPS * D5_HIDDEN * 2, stream));
            if (!df->loop_msg_norm || !df->loop_down || !df->loop_step_emb) {
                lerr = cudaErrorMemoryAllocation;
            }
            __nv_bfloat16* tmp_fg = nullptr;
            D5L_ALLOC(cudaMalloc(&tmp_fg, (size_t)D5_HIDDEN * D5_LOOP_RANK * 2));
            D5L_ALLOC(cudaMalloc(&df->loop_forget_T, (size_t)D5_LOOP_RANK * D5_HIDDEN * 2));
            D5L_ALLOC(cudaMalloc(&df->loop_gain_T, (size_t)D5_LOOP_RANK * D5_HIDDEN * 2));
            if (lerr == cudaSuccess) {
                int total_fg = D5_HIDDEN * D5_LOOP_RANK;
                int tb = (total_fg + 255) / 256;
                D5L_ALLOC(cudaMemcpyAsync(tmp_fg, up->loop_forget, (size_t)total_fg * 2, cudaMemcpyHostToDevice, stream));
                if (lerr == cudaSuccess) {
                    d5_transpose_bf16_2d_kernel<<<tb, 256, 0, stream>>>(tmp_fg, df->loop_forget_T, D5_HIDDEN, D5_LOOP_RANK);
                    D5L_ALLOC(cudaGetLastError());
                }
                D5L_ALLOC(cudaMemcpyAsync(tmp_fg, up->loop_gain, (size_t)total_fg * 2, cudaMemcpyHostToDevice, stream));
                if (lerr == cudaSuccess) {
                    d5_transpose_bf16_2d_kernel<<<tb, 256, 0, stream>>>(tmp_fg, df->loop_gain_T, D5_HIDDEN, D5_LOOP_RANK);
                    D5L_ALLOC(cudaGetLastError());
                }
                D5L_ALLOC(cudaStreamSynchronize(stream));
            }
            if (tmp_fg) cudaFree(tmp_fg);
            D5L_ALLOC(cudaMalloc(&df->d_loop_r, sizeof(int32_t)));
            D5L_ALLOC(cudaMalloc(&df->d_loop_pfx_len, sizeof(int32_t)));
            D5L_ALLOC(cudaMalloc(&df->d_loop_pfx_ids, (size_t)D5_MAX_DRAFT_POS * sizeof(int32_t)));
            D5L_ALLOC(cudaMalloc(&df->d_loop_prev_normed, (size_t)D5_MAX_BLOCK * D5_HIDDEN * 2));
            D5L_ALLOC(cudaMalloc(&df->d_loop_prev_x, (size_t)D5_MAX_BLOCK * D5_HIDDEN * 2));
            D5L_ALLOC(cudaMalloc(&df->d_loop_p1_mean_margin, sizeof(float)));
            D5L_ALLOC(cudaMalloc(&df->d_loop_p1_topk_ids, (size_t)D5_MAX_DRAFT_POS * D5_SEL_TOPK * sizeof(int32_t)));
            D5L_ALLOC(cudaMalloc(&df->d_loop_p1_topk_vals, (size_t)D5_MAX_DRAFT_POS * D5_SEL_TOPK * sizeof(float)));
            D5L_ALLOC(cudaMalloc(&df->d_loop_p1_h_proj, (size_t)D5_MAX_DRAFT_POS * D5_SEL_RANK * sizeof(__nv_bfloat16)));
            D5L_ALLOC(cudaMalloc(&df->d_loop_p1_tokens, (size_t)D5_MAX_BLOCK * sizeof(int32_t)));
            D5L_ALLOC(cudaMalloc(&df->d_loop_p1_probs, (size_t)D5_MAX_DRAFT_POS * sizeof(float)));
            D5L_ALLOC(cudaMalloc(&df->d_loop_p1_margins, (size_t)D5_MAX_DRAFT_POS * sizeof(float)));
        }
        #undef D5L_ALLOC
        if (lerr != cudaSuccess) {
            fprintf(stderr, "[DFLASH2-V5] ERROR: Looped-DFlash2 allocation failed: %s\n", cudaGetErrorString(lerr));
            df->loaded = false;
            dflash_destroy(df);
            return nullptr;
        }
    }

    cudaError_t sync_err = cudaStreamSynchronize(stream);
    if (sync_err != cudaSuccess) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: init sync failed: %s\n", cudaGetErrorString(sync_err));
        df->loaded = false;
        dflash_destroy(df);
        return nullptr;
    }
    df->loaded = true;
    return df;
}

__global__ void d5_pack_4taps_bf16_strided_kernel(
    const float* __restrict__ t_feats, // [4, src_stride, 2304]
    __nv_bfloat16* __restrict__ out,   // [count, 4 * 2304]
    int count,
    int src_stride,
    int src_off
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    int tap = blockIdx.z;
    if (m >= count || tap >= 4 || i >= D5_HIDDEN) return;
    float v = t_feats[((size_t)tap * src_stride + src_off + m) * D5_HIDDEN + i];
    out[((size_t)m * 4 + tap) * D5_HIDDEN + i] = __float2bfloat16(v);
}

int dflash_ms_global_cap(const DFlashDrafterGpu* df) {
    if (!df || !df->loaded || !df->is_v5) return 0;
    return df->ms_global_cap;
}

// R222: Inject `count` accepted tokens' target features `t_feats [4, src_stride, 2304]`
// starting at token offset `src_off` into sequence `seq_slot`'s drafter KV cache at `pos_base`.
// When `ms_mode != 0`, global layers [1, 3] use the disjoint slice of size `ms_global_cap`.
int dflash_inject_context_seq_strided(
    DFlashDrafterGpu* df,
    int seq_slot,
    int ms_mode,
    const float* t_feats,
    int count,
    int src_stride,
    int src_off,
    int pos_base,
    cudaStream_t stream
) {
    if (!df || !df->loaded || count <= 0 || src_stride < count || src_off < 0 || src_off + count > src_stride) return -1;
    if (ms_mode == 0 && seq_slot != 0) return -1;
    if (df->is_v5) {
        if (seq_slot < 0 || seq_slot >= df->max_seqs) return -1;
        // R15A: Batched cublasGemmEx prefill path (up to M=1024 chunks, ~256x less DRAM at 32K!).
        // Threshold at count > 32 so SAM/spec commits (<=16) stay on the direct FP8/NVFP4 GEMV path without 47 MB dequant.
        if (count > 32 && d5_ensure_prefill_scratch(df)) {
            cublasSetStream(df->cublas, stream);
            for (int off = 0; off < count; off += D5_PREFILL_CHUNK) {
                int ch = (count - off < D5_PREFILL_CHUNK) ? (count - off) : D5_PREFILL_CHUNK;
                int pb = pos_base + off;
                bool any_layer_active = false;
                for (int l = 0; l < D5_LAYERS; ++l) {
                    const auto& L = df->v5_layers[l];
                    int eff_cap = (L.is_global && ms_mode != 0) ? df->ms_global_cap : L.kv_cap;
                    if (L.is_global) {
                        if (pb < eff_cap) { any_layer_active = true; break; }
                    } else {
                        int swa_keep_start = (count > eff_cap) ? (count - eff_cap) : 0;
                        if (off + ch > swa_keep_start) { any_layer_active = true; break; }
                    }
                }
                if (!any_layer_active) continue;
                d5_pack_4taps_bf16_strided_kernel<<<dim3((D5_HIDDEN + 255) / 256, ch, 4), 256, 0, stream>>>(
                    t_feats, df->pf_cat9216, ch, src_stride, src_off + off);
                if (d5_cublas_gemm_bf16(df->cublas, df->pf_cat9216, df->v5_fc_bf16, df->pf_ctx_hid, ch, D5_HIDDEN, 9216) != CUBLAS_STATUS_SUCCESS) {
                    return -30;
                }
                d5_rms_norm_bf16_to_bf16_kernel<<<ch, 256, 0, stream>>>(
                    df->pf_ctx_hid, df->v5_hidden_norm, df->pf_norm, ch, D5_HIDDEN);
                for (int l = 0; l < D5_LAYERS; ++l) {
                    auto& L = df->v5_layers[l];
                    int eff_cap = (L.is_global && ms_mode != 0) ? df->ms_global_cap : L.kv_cap;
                    size_t base_off = (L.is_global && ms_mode == 0) ? 0 : ((size_t)seq_slot * (size_t)eff_cap * (size_t)D5_KV_DIM);
                    int local_start = 0;
                    int ch_eff = ch;
                    if (L.is_global) {
                        if (pb >= eff_cap) continue;
                        if (pb + ch_eff > eff_cap) ch_eff = eff_cap - pb;
                    } else {
                        // Sliding-window layers [0, 2, 4] overwrite ring slots < count - kv_cap.
                        int swa_keep_start = (count > eff_cap) ? (count - eff_cap) : 0;
                        if (off + ch <= swa_keep_start) continue;
                        if (off < swa_keep_start) {
                            local_start = swa_keep_start - off;
                            ch_eff = ch - local_start;
                        }
                    }
                    int pb_eff = pb + local_start;
                    const __nv_bfloat16* x_eff = df->pf_norm + (size_t)local_start * D5_HIDDEN;
                    if (ch_eff > D_BLOCK) {
                        const int kn = df->all_nvfp4 ? L.k_fp4.N : L.k_proj.N;
                        const int kk = df->all_nvfp4 ? L.k_fp4.K : L.k_proj.K;
                        const int vn = df->all_nvfp4 ? L.v_fp4.N : L.v_proj.N;
                        const int vk = df->all_nvfp4 ? L.v_fp4.K : L.v_proj.K;
                        if (df->kvw_cache_enabled && (!L.k_bf16_cache || !L.v_bf16_cache)) {
                            const size_t k_bytes = (size_t)kn * (size_t)kk * sizeof(__nv_bfloat16);
                            const size_t v_bytes = (size_t)vn * (size_t)vk * sizeof(__nv_bfloat16);
                            __nv_bfloat16* kc = nullptr;
                            __nv_bfloat16* vc = nullptr;
                            if (cudaMalloc(&kc, k_bytes) == cudaSuccess && kc &&
                                cudaMalloc(&vc, v_bytes) == cudaSuccess && vc) {
                                if (df->all_nvfp4) {
                                    d5_dequant_nvfp4_to_bf16_kernel<<<L.k_fp4.N, 256, 0, stream>>>(
                                        L.k_fp4.w_fp4, L.k_fp4.w_scale, L.k_fp4.row_outer, kc, L.k_fp4.N, L.k_fp4.K);
                                    d5_dequant_nvfp4_to_bf16_kernel<<<L.v_fp4.N, 256, 0, stream>>>(
                                        L.v_fp4.w_fp4, L.v_fp4.w_scale, L.v_fp4.row_outer, vc, L.v_fp4.N, L.v_fp4.K);
                                } else {
                                    d5_dequant_fp8_to_bf16_kernel<<<L.k_proj.N, 256, 0, stream>>>(
                                        L.k_proj.w_fp8, L.k_proj.row_scale, kc, L.k_proj.N, L.k_proj.K);
                                    d5_dequant_fp8_to_bf16_kernel<<<L.v_proj.N, 256, 0, stream>>>(
                                        L.v_proj.w_fp8, L.v_proj.row_scale, vc, L.v_proj.N, L.v_proj.K);
                                }
                                L.k_bf16_cache = kc;
                                L.v_bf16_cache = vc;
                            } else {
                                cudaGetLastError();
                                if (kc) cudaFree(kc);
                                if (vc) cudaFree(vc);
                            }
                        }
                        if (L.k_bf16_cache && L.v_bf16_cache) {
                            if (d5_cublas_gemm_bf16(df->cublas, x_eff, L.k_bf16_cache, df->pf_k, ch_eff, kn, kk) != CUBLAS_STATUS_SUCCESS ||
                                d5_cublas_gemm_bf16(df->cublas, x_eff, L.v_bf16_cache, df->pf_v, ch_eff, vn, vk) != CUBLAS_STATUS_SUCCESS) {
                                return -30;
                            }
                        } else if (df->all_nvfp4) {
                            d5_dequant_nvfp4_to_bf16_kernel<<<L.k_fp4.N, 256, 0, stream>>>(
                                L.k_fp4.w_fp4, L.k_fp4.w_scale, L.k_fp4.row_outer, df->pf_w_bf16, L.k_fp4.N, L.k_fp4.K);
                            if (d5_cublas_gemm_bf16(df->cublas, x_eff, df->pf_w_bf16, df->pf_k, ch_eff, L.k_fp4.N, L.k_fp4.K) != CUBLAS_STATUS_SUCCESS) return -30;
                            d5_dequant_nvfp4_to_bf16_kernel<<<L.v_fp4.N, 256, 0, stream>>>(
                                L.v_fp4.w_fp4, L.v_fp4.w_scale, L.v_fp4.row_outer, df->pf_w_bf16, L.v_fp4.N, L.v_fp4.K);
                            if (d5_cublas_gemm_bf16(df->cublas, x_eff, df->pf_w_bf16, df->pf_v, ch_eff, L.v_fp4.N, L.v_fp4.K) != CUBLAS_STATUS_SUCCESS) return -30;
                        } else {
                            d5_dequant_fp8_to_bf16_kernel<<<L.k_proj.N, 256, 0, stream>>>(
                                L.k_proj.w_fp8, L.k_proj.row_scale, df->pf_w_bf16, L.k_proj.N, L.k_proj.K);
                            if (d5_cublas_gemm_bf16(df->cublas, x_eff, df->pf_w_bf16, df->pf_k, ch_eff, L.k_proj.N, L.k_proj.K) != CUBLAS_STATUS_SUCCESS) return -30;
                            d5_dequant_fp8_to_bf16_kernel<<<L.v_proj.N, 256, 0, stream>>>(
                                L.v_proj.w_fp8, L.v_proj.row_scale, df->pf_w_bf16, L.v_proj.N, L.v_proj.K);
                            if (d5_cublas_gemm_bf16(df->cublas, x_eff, df->pf_w_bf16, df->pf_v, ch_eff, L.v_proj.N, L.v_proj.K) != CUBLAS_STATUS_SUCCESS) return -30;
                        }
                    } else {
                        if (df->all_nvfp4) {
                            // Fix Bug #1: v5_x_h holds at most D_BLOCK rows; always convert only ch_eff rows from x_eff.
                            int n_e = ch_eff * D5_HIDDEN;
                            d5_bf16_to_fp16_kernel<<<(n_e + 255) / 256, 256, 0, stream>>>(x_eff, df->v5_x_h, n_e);
                            d5_launch_nvfp4_bf16(df->v5_x_h, L.k_fp4, df->pf_k, ch_eff, stream);
                            d5_launch_nvfp4_bf16(df->v5_x_h, L.v_fp4, df->pf_v, ch_eff, stream);
                        } else {
                            d5_launch_fp8_bf16(x_eff, L.k_proj, df->pf_k, ch_eff, stream);
                            d5_launch_fp8_bf16(x_eff, L.v_proj, df->pf_v, ch_eff, stream);
                        }
                    }
                    d5_head_rmsnorm_rope_kernel<<<dim3(D5_KV_HEADS, ch_eff), 64, 0, stream>>>(
                        df->pf_k, L.k_norm, pb_eff, ch_eff, D5_KV_HEADS, L.rope_theta);
                    d5_write_ctx_kv_kernel<<<dim3((D5_KV_DIM + 255) / 256, ch_eff), 256, 0, stream>>>(
                        df->pf_k, df->pf_v, L.ctx_k + base_off, L.ctx_v + base_off, pb_eff, ch_eff, eff_cap);
                }
            }
            return static_cast<int>(cudaPeekAtLastError());
        }

        // Small-batch decode commit path (count <= 32) or fallback if scratch allocation failed.
        for (int off = 0; off < count; off += D_BLOCK) {
            int ch = (count - off < D_BLOCK) ? (count - off) : D_BLOCK;
            int pb = pos_base + off;
            d5_pack_4taps_bf16_strided_kernel<<<dim3((D5_HIDDEN + 255) / 256, ch, 4), 256, 0, stream>>>(
                t_feats, df->v5_cat9216, ch, src_stride, src_off + off);
            launch_dense_gemm_bf16(df->v5_cat9216, df->v5_fc_bf16, df->v5_ctx_hid, ch, D5_HIDDEN, 9216, 1, stream);
            d5_rms_norm_bf16_to_bf16_kernel<<<ch, 256, 0, stream>>>(
                df->v5_ctx_hid, df->v5_hidden_norm, df->d_norm, ch, D5_HIDDEN);
            if (df->all_nvfp4) {
                int n_full = ch * D5_HIDDEN;
                d5_bf16_to_fp16_kernel<<<(n_full + 255) / 256, 256, 0, stream>>>(df->d_norm, df->v5_x_h, n_full);
            }
            for (int l = 0; l < D5_LAYERS; ++l) {
                const auto& L = df->v5_layers[l];
                int eff_cap = (L.is_global && ms_mode != 0) ? df->ms_global_cap : L.kv_cap;
                size_t base_off = (L.is_global && ms_mode == 0) ? 0 : ((size_t)seq_slot * (size_t)eff_cap * (size_t)D5_KV_DIM);
                int ch_eff = ch;
                if (L.is_global) {
                    if (pb >= eff_cap) continue;
                    if (pb + ch_eff > eff_cap) ch_eff = eff_cap - pb;
                } else if (count > eff_cap && off + ch <= count - eff_cap) {
                    continue;
                }
                if (df->all_nvfp4) {
                    d5_launch_nvfp4_bf16(df->v5_x_h, L.k_fp4, df->d_k, ch_eff, stream);
                    d5_launch_nvfp4_bf16(df->v5_x_h, L.v_fp4, df->d_v, ch_eff, stream);
                } else {
                    d5_launch_fp8_bf16(df->d_norm, L.k_proj, df->d_k, ch_eff, stream);
                    d5_launch_fp8_bf16(df->d_norm, L.v_proj, df->d_v, ch_eff, stream);
                }
                d5_head_rmsnorm_rope_kernel<<<dim3(D5_KV_HEADS, ch_eff), 64, 0, stream>>>(
                    df->d_k, L.k_norm, pb, ch_eff, D5_KV_HEADS, L.rope_theta);
                d5_write_ctx_kv_kernel<<<dim3((D5_KV_DIM + 255) / 256, ch_eff), 256, 0, stream>>>(
                    df->d_k, df->d_v, L.ctx_k + base_off, L.ctx_v + base_off, pb, ch_eff, eff_cap);
            }
        }
        return static_cast<int>(cudaPeekAtLastError());
    }

    if (ms_mode != 0) return -1;
    if (pos_base + count > df->ctx_cap) return 0;

    // Legacy 3-layer MTP/DFlash2 path (solo only, safe for count > D_BLOCK by chunking!)
    for (int off = 0; off < count; off += D_BLOCK) {
        int ch = (count - off < D_BLOCK) ? (count - off) : D_BLOCK;
        int pb = pos_base + off;
        dflash_mix_ctx_strided_kernel<<<ch, 256, 0, stream>>>(
            t_feats, df->d_fuse_alpha + 12, df->mkv_dflare_norm, nullptr, df->d_f_rnn, ch, src_stride, src_off + off);
        for (int l = 0; l < D_LAYERS; ++l) {
            const auto& L = df->layers[l];
            dflash_mix_ctx_strided_kernel<<<ch, 256, 0, stream>>>(
                t_feats, df->d_fuse_alpha + l * 4, L.dflare_norm, df->d_norm, nullptr, ch, src_stride, src_off + off);
            __nv_bfloat16* kd = df->ctx_k[l] + (size_t)pb * D_KV_DIM;
            __nv_bfloat16* vd = df->ctx_v[l] + (size_t)pb * D_KV_DIM;
            launch_dense_gemm_bf16(df->d_norm, L.k_proj_ctx, kd, ch, D_KV_DIM, D_HIDDEN, 1, stream);
            launch_dense_gemm_bf16(df->d_norm, L.v_proj_ctx, vd, ch, D_KV_DIM, D_HIDDEN, 1, stream);
            dflash_head_rmsnorm_rope_kernel<<<dim3(D_KV_HEADS, ch), 64, 0, stream>>>(
                kd, L.k_norm_ctx, pb, ch, D_KV_HEADS);
        }
    }
    return static_cast<int>(cudaPeekAtLastError());
}

int dflash_inject_context(
    DFlashDrafterGpu* df,
    const float* t_feats,
    int count,
    int pos_base,
    cudaStream_t stream
) {
    return dflash_inject_context_seq_strided(df, 0, 0, t_feats, count, count, 0, pos_base, stream);
}

// Helper: run exact 7-row hot-vocab Top-16 stage-1 kernel over dp in {7, 15}.
static void d5_run_topk16_stage1_chunked(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* h_draft,
    int dp,
    float* s1_vals,
    int32_t* s1_ids,
    cudaStream_t stream
) {
    const size_t s1_row_stride = (size_t)D5_TOPK_CHUNKS * D5_SEL_TOPK;
    auto launch7 = [&](const __nv_bfloat16* hp, float* ov, int32_t* oi) {
        if (df->use_nvfp4) {
            d5_bf16_to_fp16_kernel<<<(D5_DRAFT_POS * D5_HIDDEN + 255) / 256, 256, 0, stream>>>(
                hp, df->v5_x_h, D5_DRAFT_POS * D5_HIDDEN);
            d5_hot_vocab_nvfp4_topk16_stage1_kernel<<<D5_TOPK_CHUNKS, 256, 0, stream>>>(
                df->v5_x_h, df->hot_fp4, df->hot_fp4_scale, df->hot_fp4_outer, df->hot_to_vocab,
                df->hot_vocab_n, D5_HIDDEN, ov, oi);
        } else {
            d5_hot_vocab_fp8_topk16_stage1_kernel<<<D5_TOPK_CHUNKS, 256, 0, stream>>>(
                hp, df->hot_fp8, df->hot_scale, df->hot_to_vocab,
                df->hot_vocab_n, D5_HIDDEN, ov, oi);
        }
    };
    if (dp <= D5_DRAFT_POS) {
        launch7(h_draft, s1_vals, s1_ids);
        return;
    }
    // dp == 15: NP=8 ([0..7]) + NP=7 ([8..14]) -> 2 reads instead of 3 (-33% hot-vocab DRAM, zero D2D copy!).
    if (df->use_nvfp4) {
        d5_bf16_to_fp16_kernel<<<(dp * D5_HIDDEN + 255) / 256, 256, 0, stream>>>(
            h_draft, df->v5_x_h, dp * D5_HIDDEN);
        d5_hot_vocab_nvfp4_topk16_stage1_np_kernel<8><<<D5_TOPK_CHUNKS, 256, 0, stream>>>(
            df->v5_x_h, df->hot_fp4, df->hot_fp4_scale, df->hot_fp4_outer, df->hot_to_vocab,
            df->hot_vocab_n, D5_HIDDEN, s1_vals, s1_ids);
        d5_hot_vocab_nvfp4_topk16_stage1_np_kernel<7><<<D5_TOPK_CHUNKS, 256, 0, stream>>>(
            df->v5_x_h + (size_t)8 * D5_HIDDEN, df->hot_fp4, df->hot_fp4_scale, df->hot_fp4_outer, df->hot_to_vocab,
            df->hot_vocab_n, D5_HIDDEN, s1_vals + 8 * s1_row_stride, s1_ids + 8 * s1_row_stride);
    } else {
        d5_hot_vocab_fp8_topk16_stage1_np_kernel<8><<<D5_TOPK_CHUNKS, 256, 0, stream>>>(
            h_draft, df->hot_fp8, df->hot_scale, df->hot_to_vocab,
            df->hot_vocab_n, D5_HIDDEN, s1_vals, s1_ids);
        d5_hot_vocab_fp8_topk16_stage1_np_kernel<7><<<D5_TOPK_CHUNKS, 256, 0, stream>>>(
            h_draft + (size_t)8 * D5_HIDDEN, df->hot_fp8, df->hot_scale, df->hot_to_vocab,
            df->hot_vocab_n, D5_HIDDEN, s1_vals + 8 * s1_row_stride, s1_ids + 8 * s1_row_stride);
    }
}

// Looped-DFlash2 / block_size=16 single forward pass (loop_r == 0 for initial draft,
// loop_r == 1 for gated_hidden_recurrence refinement with optional h_blend + boundary patch).
static void d5_emit_looped_pass_body(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* target_embed,
    const __nv_bfloat16* target_embed_norm,
    int loop_r,
    int g_splits,
    int s_splits,
    int32_t* out_topk_ids,
    float* out_topk_vals,
    __nv_bfloat16* out_h_proj,
    cudaStream_t stream
) {
    const int blk = df->block_size;
    const int dp = df->draft_pos;
    if (loop_r == 0) {
        d5_build_block_input_dyn_kernel<<<blk, 256, 0, stream>>>(
            target_embed, target_embed_norm, df->d_v5_state, df->v5_mask_token_id, df->d_cur);
    } else if (df->has_loop_ctrl && df->d_loop_prev_x) {
        // P0 fix: feed UN-NORMED layer-5 residual `d_loop_prev_x` (matches spark-plug `d.x` at dflash2.cu:2576,2820!).
        d5_loop_embed_gate_kernel<<<blk, 256, 0, stream>>>(
            target_embed, target_embed_norm, df->d_v5_state, df->v5_mask_token_id,
            df->d_loop_pfx_ids, df->d_loop_pfx_len,
            df->d_loop_prev_x, df->loop_msg_norm, df->loop_down,
            df->loop_forget_T, df->loop_gain_T, df->loop_step_emb, df->d_loop_r, df->d_cur);
    } else {
        d5_build_block_input_dloop_kernel<<<blk, 256, 0, stream>>>(
            target_embed, target_embed_norm, df->d_v5_state, df->v5_mask_token_id,
            df->d_loop_pfx_ids, df->d_loop_pfx_len, df->d_cur);
    }

    for (int l = 0; l < D5_LAYERS; ++l) {
        const auto& L = df->v5_layers[l];
        batch_rms_norm_f32_to_bf16_kernel<<<blk, 256, 0, stream>>>(
            df->d_cur, L.input_ln, df->d_norm, blk, D5_HIDDEN);
        if (df->all_nvfp4) {
            d5_launch_fp8_bf16(df->d_norm, L.attn_conv_proj_fp8, df->v5_delta_w, blk, stream);
            d5_dyn_conv_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, blk), 256, 0, stream>>>(
                df->v5_conv_out, df->d_norm, L.attn_conv_base, df->v5_delta_w, blk, D5_HIDDEN, D5_CONV_G, 16, 0, df->v5_x_h);
            d5_launch_nvfp4_bf16(df->v5_x_h, L.q_fp4, df->d_q, blk, stream);
            d5_launch_nvfp4_bf16(df->v5_x_h, L.k_fp4, df->d_k, blk, stream);
            d5_launch_nvfp4_bf16(df->v5_x_h, L.v_fp4, df->d_v, blk, stream);
        } else {
            launch_dense_gemm_bf16(df->d_norm, L.attn_conv_proj, df->v5_delta_w, blk, D5_CONV_PROJ, D5_HIDDEN, 1, stream);
            d5_dyn_conv_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, blk), 256, 0, stream>>>(
                df->v5_conv_out, df->d_norm, L.attn_conv_base, df->v5_delta_w, blk, D5_HIDDEN, D5_CONV_G, 16, 0);
            d5_launch_qkv_fp8_f32(df->v5_conv_out, L.q_proj, L.k_proj, L.v_proj, df->d_q, df->d_k, df->d_v, blk, stream);
        }
        d5_head_rmsnorm_rope_dyn_kernel<<<dim3(D5_Q_HEADS, blk), 64, 0, stream>>>(
            df->d_q, L.q_norm, df->d_v5_state, blk, D5_Q_HEADS, L.rope_theta);
        d5_head_rmsnorm_rope_dyn_kernel<<<dim3(D5_KV_HEADS, blk), 64, 0, stream>>>(
            df->d_k, L.k_norm, df->d_v5_state, blk, D5_KV_HEADS, L.rope_theta);

        int win = L.is_global ? 0 : df->swa_window;
        int splits = L.is_global ? g_splits : s_splits;
        d5_attn_split_stage1_dyn_kernel<<<dim3(D5_KV_HEADS, splits, (blk + 1) / 2), 256, 0, stream>>>(
            df->d_q, L.ctx_k, L.ctx_v, df->d_k, df->d_v,
            df->d_v5_state, win, splits, L.kv_cap, df->ms_global_cap, L.is_global ? 1 : 0,
            df->v5_part_out, df->v5_part_m, df->v5_part_l, blk);
        if (df->all_nvfp4) {
            d5_attn_split_stage2_kernel<<<dim3(D5_Q_HEADS, blk), D5_HEAD_DIM, 0, stream>>>(
                df->v5_part_out, df->v5_part_m, df->v5_part_l, splits, df->d_attn, df->v5_x_h);
            d5_launch_nvfp4_bf16(df->v5_x_h, L.o_fp4, df->d_wo, blk, stream);
        } else {
            d5_attn_split_stage2_kernel<<<dim3(D5_Q_HEADS, blk), D5_HEAD_DIM, 0, stream>>>(
                df->v5_part_out, df->v5_part_m, df->v5_part_l, splits, df->d_attn);
            d5_launch_fp8_bf16(df->d_attn, L.o_proj, df->d_wo, blk, stream);
        }
        d5_dyn_conv_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, blk), 256, 0, stream>>>(
            df->v5_conv_out, df->d_wo, L.attn_conv_base, df->v5_delta_w, blk, D5_HIDDEN, D5_CONV_G, 16, 1);
        dflash_add_bf16_to_f32_kernel<<<(blk * D5_HIDDEN + 255) / 256, 256, 0, stream>>>(
            df->d_cur, df->v5_conv_out, blk * D5_HIDDEN);

        batch_rms_norm_f32_to_bf16_kernel<<<blk, 256, 0, stream>>>(
            df->d_cur, L.post_attn_ln, df->d_norm, blk, D5_HIDDEN);
        if (df->all_nvfp4) {
            d5_launch_fp8_bf16(df->d_norm, L.mlp_conv_proj_fp8, df->v5_delta_w, blk, stream);
            d5_dyn_conv_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, blk), 256, 0, stream>>>(
                df->v5_conv_out, df->d_norm, L.mlp_conv_base, df->v5_delta_w, blk, D5_HIDDEN, D5_CONV_G, 16, 0, df->v5_x_h);
        } else {
            launch_dense_gemm_bf16(df->d_norm, L.mlp_conv_proj, df->v5_delta_w, blk, D5_CONV_PROJ, D5_HIDDEN, 1, stream);
            d5_dyn_conv_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, blk), 256, 0, stream>>>(
                df->v5_conv_out, df->d_norm, L.mlp_conv_base, df->v5_delta_w, blk, D5_HIDDEN, D5_CONV_G, 16, 0,
                df->use_nvfp4 ? df->v5_x_h : nullptr);
        }
        if (df->use_nvfp4) {
            __half* inter_h = reinterpret_cast<__half*>(df->d_gate);
            d5_launch_mlp_gate_up_swiglu_nvfp4(df->v5_x_h, L.gate_fp4, L.up_fp4, inter_h, blk, stream);
            d5_launch_nvfp4_bf16(inter_h, L.down_fp4, df->d_mlp, blk, stream);
        } else {
            d5_launch_fp8_bf16(df->v5_conv_out, L.gate_proj, df->d_gate, blk, stream);
            d5_launch_fp8_bf16(df->v5_conv_out, L.up_proj, df->d_up, blk, stream);
            dflash_swiglu_bf16_kernel<<<(blk * D5_INTER + 255) / 256, 256, 0, stream>>>(
                df->d_gate, df->d_up, df->d_gate, blk * D5_INTER);
            d5_launch_fp8_bf16(df->d_gate, L.down_proj, df->d_mlp, blk, stream);
        }
        d5_dyn_conv_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, blk), 256, 0, stream>>>(
            df->v5_conv_out, df->d_mlp, L.mlp_conv_base, df->v5_delta_w, blk, D5_HIDDEN, D5_CONV_G, 16, 1);
        dflash_add_bf16_to_f32_kernel<<<(blk * D5_HIDDEN + 255) / 256, 256, 0, stream>>>(
            df->d_cur, df->v5_conv_out, blk * D5_HIDDEN);
    }

    if (loop_r == 0 && df->d_loop_prev_x) {
        // Snapshot un-normed layer-5 residual (BF16 rounded to match spark-plug `d.x`) BEFORE final_norm!
        int n_x = blk * D5_HIDDEN;
        d5_f32_to_bf16_kernel<<<(n_x + 255) / 256, 256, 0, stream>>>(df->d_cur, df->d_loop_prev_x, n_x);
    }

    batch_rms_norm_f32_to_bf16_kernel<<<blk, 256, 0, stream>>>(
        df->d_cur, df->final_norm, df->d_norm, blk, D5_HIDDEN);

    if (loop_r == 0 && df->d_loop_prev_normed) {
        cudaMemcpyAsync(df->d_loop_prev_normed, df->d_norm, (size_t)blk * D5_HIDDEN * 2, cudaMemcpyDeviceToDevice, stream);
    } else if (loop_r >= 1 && df->has_loop_ctrl && df->loop_h_blend < 0.999f && df->d_loop_prev_normed) {
        int tot = dp * D5_HIDDEN;
        d5_blend_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            df->d_loop_prev_normed + D5_HIDDEN, df->d_norm + D5_HIDDEN, df->loop_h_blend, tot);
    }

    __nv_bfloat16* h_draft = df->d_norm + D5_HIDDEN;
    d5_run_topk16_stage1_chunked(df, h_draft, dp, df->v5_topk_s1_vals, df->v5_topk_s1_ids, stream);
    d5_topk16_stage2_kernel<<<dp, 256, 0, stream>>>(
        out_topk_vals, out_topk_ids, df->v5_topk_s1_vals, df->v5_topk_s1_ids, D5_TOPK_CHUNKS * D5_SEL_TOPK);
    if (loop_r >= 1) {
        d5_patch_loop_boundary_pred_kernel<<<1, 1, 0, stream>>>(
            out_topk_ids, df->d_loop_pfx_ids, df->d_loop_pfx_len, dp);
    }
    launch_dense_gemm_bf16(h_draft, df->v5_sel_hidden_proj, out_h_proj, dp, D5_SEL_RANK, D5_HIDDEN, 1, stream);
}

// Compute Pass-0 (+ optional Pass-1 DLOOP refinement) and return locked_p in [0..D5_DLOOP_MAX_P].
static int d5_run_looped_dloop_passes(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* target_embed,
    const __nv_bfloat16* target_embed_norm,
    int anchor_tok,
    int anchor_pos,
    int seq_slot,
    int ms_mode,
    cudaStream_t stream
) {
    const int blk = df->block_size;
    const int dp = df->draft_pos;
    df->h_v5_state->anchor_tok = anchor_tok;
    df->h_v5_state->anchor_pos = anchor_pos;
    df->h_v5_state->seq_slot = seq_slot;
    df->h_v5_state->ms_mode = (ms_mode != 0) ? 1 : 0;
    cudaError_t st_err = cudaMemcpyAsync(df->d_v5_state, df->h_v5_state, sizeof(D5DraftDynState), cudaMemcpyHostToDevice, stream);
    if (st_err != cudaSuccess) return -100 - static_cast<int>(st_err);

    int g_splits = (anchor_pos <= 1024) ? 4 : ((anchor_pos <= 8192) ? 8 : 16);
    int s_splits = (anchor_pos <= 256) ? 2 : 4;
    int bucket = (anchor_pos <= 256) ? 0 : ((anchor_pos <= 1024) ? 1 : ((anchor_pos <= 8192) ? 2 : 3));

    auto run_pass_graphed = [&](int loop_r, int32_t* t_ids, float* t_vals, __nv_bfloat16* hp,
                                int32_t* o_toks, float* o_mm, float* o_probs, float* o_margs) -> cudaError_t {
        auto emit = [&]() {
            d5_emit_looped_pass_body(df, target_embed, target_embed_norm, loop_r, g_splits, s_splits,
                                     t_ids, t_vals, hp, stream);
            d5_select_step_f32_buf_kernel<<<1, 256, 0, stream>>>(
                o_toks, o_mm, o_probs, o_margs,
                t_ids, t_vals, hp,
                df->v5_sel_pred_cb, df->v5_sel_succ_cb, df->v5_softcap, df->d_v5_state, dp, D_FULL_VOCAB, d5_sel_scale());
        };
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        if (cap_st == cudaStreamCaptureStatusNone) {
            D5GraphEntry& ge = df->v5_loop_graphs[loop_r][bucket];
            if (ge.valid &&
                ge.target_embed == target_embed &&
                ge.target_embed_norm == target_embed_norm &&
                ge.g_splits == g_splits &&
                ge.s_splits == s_splits &&
                ge.draft_pos == dp) {
                return cudaGraphLaunch(ge.exec, stream);
            }
            if (ge.valid && ge.exec) {
                cudaGraphExecDestroy(ge.exec);
                ge.exec = nullptr;
                ge.valid = false;
            }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                emit();
                cudaError_t ce = cudaStreamEndCapture(stream, &graph);
                if (ce == cudaSuccess && graph != nullptr) {
                    cudaError_t ie = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                    if (ie == cudaSuccess && exec != nullptr) {
                        ge.valid = true;
                        ge.exec = exec;
                        ge.target_embed = target_embed;
                        ge.target_embed_norm = target_embed_norm;
                        ge.g_splits = g_splits;
                        ge.s_splits = s_splits;
                        ge.draft_pos = dp;
                        return cudaGraphLaunch(ge.exec, stream);
                    }
                } else if (graph) {
                    cudaGraphDestroy(graph);
                }
                cudaGetLastError();
            } else {
                cudaGetLastError();
            }
        }
        emit();
        return cudaPeekAtLastError();
    };

    cudaError_t run_err = run_pass_graphed(
        0, df->d_loop_p0_topk_ids, df->d_loop_p0_topk_vals, df->d_loop_p0_h_proj,
        df->d_loop_p0_tokens, df->d_loop_p0_mean_margin, df->d_loop_p0_probs, df->d_loop_p0_margins);
    if (run_err != cudaSuccess) return -100 - static_cast<int>(run_err);

    cudaError_t d2h_t = cudaMemcpyAsync(df->loop_last_tokens, df->d_loop_p0_tokens, (size_t)blk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaError_t d2h_p = cudaMemcpyAsync(df->loop_last_pos_probs, df->d_loop_p0_probs, (size_t)dp * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaError_t d2h_m = cudaMemcpyAsync(df->loop_last_pos_margins, df->d_loop_p0_margins, (size_t)dp * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (d2h_t != cudaSuccess) return -100 - static_cast<int>(d2h_t);
    if (d2h_p != cudaSuccess) return -100 - static_cast<int>(d2h_p);
    if (d2h_m != cudaSuccess) return -100 - static_cast<int>(d2h_m);
    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return -100 - static_cast<int>(err);

    if (!df->has_loop_ctrl || df->dloop_passes < 2 || df->loop_max_loops < 2) {
        return 0;
    }

    const float thresh = d5_dloop_thresh_env();
    const int min_p = d5_dloop_min_p_env();
    const int max_p_lim = d5_dloop_max_p_env();
    int pfx_len = 0;
    int max_p = (dp - 1 < max_p_lim) ? (dp - 1) : max_p_lim;
    for (int i = 0; i < max_p; ++i) {
        if (df->loop_last_pos_probs[i] >= thresh) {
            pfx_len = i + 1;
        } else {
            break;
        }
    }
    if (pfx_len < min_p) {
        return 0;
    }

    int32_t h_lr = 1;
    int32_t h_pl = pfx_len;
    cudaError_t p1_e1 = cudaMemcpyAsync(df->d_loop_r, &h_lr, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaError_t p1_e2 = cudaMemcpyAsync(df->d_loop_pfx_len, &h_pl, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaError_t p1_e3 = cudaMemcpyAsync(df->d_loop_pfx_ids, df->loop_last_tokens + 1, (size_t)pfx_len * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (p1_e1 != cudaSuccess) return -100 - static_cast<int>(p1_e1);
    if (p1_e2 != cudaSuccess) return -100 - static_cast<int>(p1_e2);
    if (p1_e3 != cudaSuccess) return -100 - static_cast<int>(p1_e3);

    run_err = run_pass_graphed(
        1, df->d_loop_p1_topk_ids, df->d_loop_p1_topk_vals, df->d_loop_p1_h_proj,
        df->d_loop_p1_tokens, df->d_loop_p1_mean_margin, df->d_loop_p1_probs, df->d_loop_p1_margins);
    if (run_err != cudaSuccess) return -100 - static_cast<int>(run_err);
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return -100 - static_cast<int>(err);
    return pfx_len;
}

// R15A: Pure-CUDA-kernel body for 5-layer DFlash2 draft (100% CUDA-Graph capture safe!).
// Dynamic anchor_tok and anchor_pos (ctx_len) are read from device memory `df->d_v5_state`.
static void d5_emit_draft_graph_body(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* target_embed,
    const __nv_bfloat16* target_embed_norm,
    int g_splits,
    int s_splits,
    cudaStream_t stream
) {
    static const bool reuse = [] {
        const char* p = getenv("INKLING_D5_SOLO_KV_REUSE");
        return !(p && strcmp(p, "0") == 0);
    }();
    // 1. Build block-8 input [embed_norm(anchor), embed_norm(mask_token_id) x 7]
    d5_build_block_input_dyn_kernel<<<D_BLOCK, 256, 0, stream>>>(
        target_embed, target_embed_norm, df->d_v5_state, df->v5_mask_token_id, df->d_cur);

    // 2. Run 5 FP8-linear DFlash2 layers with 2-tap GroupedDynamicCausalConv & 32Q/8KV attention
    for (int l = 0; l < D5_LAYERS; ++l) {
        const auto& L = df->v5_layers[l];
        batch_rms_norm_f32_to_bf16_kernel<<<D_BLOCK, 256, 0, stream>>>(
            df->d_cur, L.input_ln, df->d_norm, D_BLOCK, D5_HIDDEN);
        if (df->all_nvfp4) {
            d5_launch_fp8_bf16(df->d_norm, L.attn_conv_proj_fp8, df->v5_delta_w, D_BLOCK, stream);
            d5_dyn_conv_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, D_BLOCK), 256, 0, stream>>>(
                df->v5_conv_out, df->d_norm, L.attn_conv_base, df->v5_delta_w, D_BLOCK, D5_HIDDEN, D5_CONV_G, 16, 0, df->v5_x_h);
            d5_launch_nvfp4_bf16(df->v5_x_h, L.q_fp4, df->d_q, D_BLOCK, stream);
            d5_launch_nvfp4_bf16(df->v5_x_h, L.k_fp4, df->d_k, D_BLOCK, stream);
            d5_launch_nvfp4_bf16(df->v5_x_h, L.v_fp4, df->d_v, D_BLOCK, stream);
        } else {
            launch_dense_gemm_bf16(df->d_norm, L.attn_conv_proj, df->v5_delta_w, D_BLOCK, D5_CONV_PROJ, D5_HIDDEN, 1, stream);
            d5_dyn_conv_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, D_BLOCK), 256, 0, stream>>>(
                df->v5_conv_out, df->d_norm, L.attn_conv_base, df->v5_delta_w, D_BLOCK, D5_HIDDEN, D5_CONV_G, 16, 0);
            d5_launch_qkv_fp8_f32(df->v5_conv_out, L.q_proj, L.k_proj, L.v_proj, df->d_q, df->d_k, df->d_v, D_BLOCK, stream);
        }
        d5_head_rmsnorm_rope_dyn_kernel<<<dim3(D5_Q_HEADS, D_BLOCK), 64, 0, stream>>>(
            df->d_q, L.q_norm, df->d_v5_state, D_BLOCK, D5_Q_HEADS, L.rope_theta);
        d5_head_rmsnorm_rope_dyn_kernel<<<dim3(D5_KV_HEADS, D_BLOCK), 64, 0, stream>>>(
            df->d_k, L.k_norm, df->d_v5_state, D_BLOCK, D5_KV_HEADS, L.rope_theta);

        int win = L.is_global ? 0 : D5_SWA_WIN;
        int splits = L.is_global ? g_splits : s_splits;
        if (reuse) {
            const D5SoloArgs a{df->d_q, L.ctx_k, L.ctx_v, df->d_k, df->d_v,
                df->d_v5_state, win, splits, L.kv_cap, df->ms_global_cap,
                df->v5_part_out, df->v5_part_m, df->v5_part_l};
            const dim3 grid(D5_KV_HEADS, splits, 1);
            if (L.is_global)
                d5_attn_split_stage1_dyn_reuse_kernel<true><<<grid, 256, 0, stream>>>(a);
            else
                d5_attn_split_stage1_dyn_reuse_kernel<false><<<grid, 256, 0, stream>>>(a);
        } else {
            d5_attn_split_stage1_dyn_kernel<<<dim3(D5_KV_HEADS, splits, 4), 256, 0, stream>>>(
                df->d_q, L.ctx_k, L.ctx_v, df->d_k, df->d_v,
                df->d_v5_state, win, splits, L.kv_cap, df->ms_global_cap, L.is_global ? 1 : 0,
                df->v5_part_out, df->v5_part_m, df->v5_part_l);
        }
        if (df->all_nvfp4) {
            d5_attn_split_stage2_kernel<<<dim3(D5_Q_HEADS, D_BLOCK), D5_HEAD_DIM, 0, stream>>>(
                df->v5_part_out, df->v5_part_m, df->v5_part_l, splits, df->d_attn, df->v5_x_h);
            d5_launch_nvfp4_bf16(df->v5_x_h, L.o_fp4, df->d_wo, D_BLOCK, stream);
        } else {
            d5_attn_split_stage2_kernel<<<dim3(D5_Q_HEADS, D_BLOCK), D5_HEAD_DIM, 0, stream>>>(
                df->v5_part_out, df->v5_part_m, df->v5_part_l, splits, df->d_attn);
            d5_launch_fp8_bf16(df->d_attn, L.o_proj, df->d_wo, D_BLOCK, stream);
        }
        d5_dyn_conv_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, D_BLOCK), 256, 0, stream>>>(
            df->v5_conv_out, df->d_wo, L.attn_conv_base, df->v5_delta_w, D_BLOCK, D5_HIDDEN, D5_CONV_G, 16, 1);
        dflash_add_bf16_to_f32_kernel<<<(D_BLOCK * D5_HIDDEN + 255) / 256, 256, 0, stream>>>(
            df->d_cur, df->v5_conv_out, D_BLOCK * D5_HIDDEN);

        // MLP block
        batch_rms_norm_f32_to_bf16_kernel<<<D_BLOCK, 256, 0, stream>>>(
            df->d_cur, L.post_attn_ln, df->d_norm, D_BLOCK, D5_HIDDEN);
        if (df->all_nvfp4) {
            d5_launch_fp8_bf16(df->d_norm, L.mlp_conv_proj_fp8, df->v5_delta_w, D_BLOCK, stream);
            d5_dyn_conv_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, D_BLOCK), 256, 0, stream>>>(
                df->v5_conv_out, df->d_norm, L.mlp_conv_base, df->v5_delta_w, D_BLOCK, D5_HIDDEN, D5_CONV_G, 16, 0, df->v5_x_h);
        } else {
            launch_dense_gemm_bf16(df->d_norm, L.mlp_conv_proj, df->v5_delta_w, D_BLOCK, D5_CONV_PROJ, D5_HIDDEN, 1, stream);
            d5_dyn_conv_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, D_BLOCK), 256, 0, stream>>>(
                df->v5_conv_out, df->d_norm, L.mlp_conv_base, df->v5_delta_w, D_BLOCK, D5_HIDDEN, D5_CONV_G, 16, 0,
                df->use_nvfp4 ? df->v5_x_h : nullptr);
        }

        if (df->use_nvfp4) {
            __half* inter_h = reinterpret_cast<__half*>(df->d_gate);
            d5_launch_mlp_gate_up_swiglu_nvfp4(df->v5_x_h, L.gate_fp4, L.up_fp4, inter_h, D_BLOCK, stream);
            d5_launch_nvfp4_bf16(inter_h, L.down_fp4, df->d_mlp, D_BLOCK, stream);
        } else {
            d5_launch_fp8_bf16(df->v5_conv_out, L.gate_proj, df->d_gate, D_BLOCK, stream);
            d5_launch_fp8_bf16(df->v5_conv_out, L.up_proj, df->d_up, D_BLOCK, stream);
            dflash_swiglu_bf16_kernel<<<(D_BLOCK * D5_INTER + 255) / 256, 256, 0, stream>>>(
                df->d_gate, df->d_up, df->d_gate, D_BLOCK * D5_INTER);
            d5_launch_fp8_bf16(df->d_gate, L.down_proj, df->d_mlp, D_BLOCK, stream);
        }
        d5_dyn_conv_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, D_BLOCK), 256, 0, stream>>>(
            df->v5_conv_out, df->d_mlp, L.mlp_conv_base, df->v5_delta_w, D_BLOCK, D5_HIDDEN, D5_CONV_G, 16, 1);
        dflash_add_bf16_to_f32_kernel<<<(D_BLOCK * D5_HIDDEN + 255) / 256, 256, 0, stream>>>(
            df->d_cur, df->v5_conv_out, D_BLOCK * D5_HIDDEN);
    }

    // 3. Final norm -> hidden [8, 2304]
    batch_rms_norm_f32_to_bf16_kernel<<<D_BLOCK, 256, 0, stream>>>(
        df->d_cur, df->final_norm, df->d_norm, D_BLOCK, D5_HIDDEN);

    // 4. FUSED 64K NVFP4 / FP8 hot-vocab GEMV + per-CTA Top-16 (zero v5_hot_logits DRAM!)
    const __nv_bfloat16* h_draft = df->d_norm + D5_HIDDEN;
    if (df->use_nvfp4) {
        int n_d = D5_DRAFT_POS * D5_HIDDEN;
        d5_bf16_to_fp16_kernel<<<(n_d + 255) / 256, 256, 0, stream>>>(h_draft, df->v5_x_h, n_d);
        d5_hot_vocab_nvfp4_topk16_stage1_kernel<<<D5_TOPK_CHUNKS, 256, 0, stream>>>(
            df->v5_x_h, df->hot_fp4, df->hot_fp4_scale, df->hot_fp4_outer, df->hot_to_vocab,
            df->hot_vocab_n, D5_HIDDEN, df->v5_topk_s1_vals, df->v5_topk_s1_ids);
    } else {
        d5_hot_vocab_fp8_topk16_stage1_kernel<<<D5_TOPK_CHUNKS, 256, 0, stream>>>(
            h_draft, df->hot_fp8, df->hot_scale, df->hot_to_vocab,
            df->hot_vocab_n, D5_HIDDEN, df->v5_topk_s1_vals, df->v5_topk_s1_ids);
    }

    // 5. Stage-2 Top-16 merge -> [7, 16] (optionally merging request-local recent-256 cold vocab;
    //    gated off dynamically in ms_mode inside the captured graph for strict request isolation!)
    if (df->recent_vocab_enabled && df->d_recent_vals && df->d_recent_ids && df->d_recent_n && df->target_unembed_bf16) {
        d5_recent_vocab_bf16_score_kernel<<<(D5_RECENT_CAP + 7) / 8, 256, 0, stream>>>(
            h_draft, df->target_unembed_bf16, df->d_recent_ids, df->d_recent_n, df->d_v5_state, df->d_recent_vals);
        d5_topk16_stage2_kernel<<<D5_DRAFT_POS, 256, 0, stream>>>(
            df->v5_topk_vals, df->v5_topk_ids,
            df->v5_topk_s1_vals, df->v5_topk_s1_ids, D5_TOPK_CHUNKS * D5_SEL_TOPK,
            df->d_recent_vals, df->d_recent_ids, D5_RECENT_CAP, df->d_recent_n, df->d_v5_state);
    } else {
        d5_topk16_stage2_kernel<<<D5_DRAFT_POS, 256, 0, stream>>>(
            df->v5_topk_vals, df->v5_topk_ids,
            df->v5_topk_s1_vals, df->v5_topk_s1_ids, D5_TOPK_CHUNKS * D5_SEL_TOPK);
    }

    // 6. candidate_selector.hidden_projection [7, 256] + sequential Rank-256 Markov selector
    //    Writes tokens[8], mean_margin, pos_probs[7], pos_margins[7] to contiguous df->d_v5_out!
    launch_dense_gemm_bf16(h_draft, df->v5_sel_hidden_proj, df->v5_h_proj, D5_DRAFT_POS, D5_SEL_RANK, D5_HIDDEN, 1, stream);
    d5_select_step_f32_dyn_kernel<<<1, 256, 0, stream>>>(
        df->d_v5_out,
        df->v5_topk_ids, df->v5_topk_vals,
        df->v5_h_proj, df->v5_sel_pred_cb, df->v5_sel_succ_cb,
        df->v5_softcap, df->d_v5_state, D5_DRAFT_POS, D_FULL_VOCAB, d5_sel_scale());
}

// R222: Draft 7 speculative tokens for sequence `seq_slot` (ms_mode=0 for solo, 1 for multi-seq partitioned)
// Returns 0 on success, negative/CUDA error on failure (never returns stale anchor/draft bytes silently).
int dflash_draft_block8_conf_seq(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* target_embed,
    const __nv_bfloat16* target_embed_norm,
    int seq_slot,
    int ms_mode,
    int anchor_tok,
    int anchor_pos,
    int last_f_rnn_idx,
    int32_t* out_draft_host,    // [8]: [anchor_tok, d1..d7]
    float* out_mean_margin_host,// optional [1]
    cudaStream_t stream
) {
    if (!df || !df->loaded || !out_draft_host) return -1;
    if (anchor_tok < 0 || anchor_tok >= D_FULL_VOCAB) return -1;
    if (ms_mode == 0 && seq_slot != 0) return -1;
    if (df->is_v5) {
        if (seq_slot < 0 || seq_slot >= df->max_seqs ||
            anchor_pos < 0 ||
            (ms_mode != 0 && anchor_pos >= df->ms_global_cap)) {
            df->last_conf_valid = false;
            return -2;
        }
        // Cache latest target embedding pointers so dflash_draft_tree_v5 can reuse the exact graph.
        df->last_target_embed = target_embed;
        df->last_target_embed_norm = target_embed_norm;
        if (df->block_size != D_BLOCK || df->has_loop_ctrl) {
            int lp = d5_run_looped_dloop_passes(df, target_embed, target_embed_norm, anchor_tok, anchor_pos, seq_slot, ms_mode, stream);
            if (lp < 0) {
                df->last_conf_valid = false;
                return lp;
            }
            if (lp > 0) {
                // Keep locked prefix [0..lp] from Pass-0 and fill [lp+1..blk-1] from Pass-1.
                int32_t p1_toks[D5_MAX_BLOCK];
                float p1_probs[D5_MAX_DRAFT_POS];
                float p1_margs[D5_MAX_DRAFT_POS];
                cudaError_t c1 = cudaMemcpyAsync(p1_toks, df->d_loop_p1_tokens, (size_t)df->block_size * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
                cudaError_t c2 = cudaMemcpyAsync(p1_probs, df->d_loop_p1_probs, (size_t)df->draft_pos * sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaError_t c3 = cudaMemcpyAsync(p1_margs, df->d_loop_p1_margins, (size_t)df->draft_pos * sizeof(float), cudaMemcpyDeviceToHost, stream);
                if (c1 != cudaSuccess || c2 != cudaSuccess || c3 != cudaSuccess) {
                    df->last_conf_valid = false;
                    return -100 - static_cast<int>(c1 != cudaSuccess ? c1 : (c2 != cudaSuccess ? c2 : c3));
                }
                cudaError_t c_err = cudaStreamSynchronize(stream);
                if (c_err != cudaSuccess) {
                    df->last_conf_valid = false;
                    return -100 - static_cast<int>(c_err);
                }
                for (int i = lp; i < df->draft_pos; ++i) {
                    df->loop_last_tokens[i + 1] = p1_toks[i + 1];
                    df->loop_last_pos_probs[i] = p1_probs[i];
                    df->loop_last_pos_margins[i] = p1_margs[i];
                }
            }
            if (df->loop_last_tokens[0] != anchor_tok) {
                df->last_conf_valid = false;
                return -4;
            }
            memcpy(out_draft_host, df->loop_last_tokens, D_BLOCK * sizeof(int32_t));
            memcpy(df->last_pos_probs, df->loop_last_pos_probs, D5_DRAFT_POS * sizeof(float));
            memcpy(df->last_pos_margins, df->loop_last_pos_margins, D5_DRAFT_POS * sizeof(float));
            if (out_mean_margin_host) {
                float ms = 0.0f;
                for (int i = 0; i < D5_DRAFT_POS; ++i) ms += df->last_pos_margins[i];
                *out_mean_margin_host = ms / (float)D5_DRAFT_POS;
            }
            df->last_conf_valid = true;
            return 0;
        }
        // Update dynamic state (anchor_tok, anchor_pos, seq_slot, ms_mode) before graph launch (zero re-capture!).
        df->h_v5_state->anchor_tok = anchor_tok;
        df->h_v5_state->anchor_pos = anchor_pos;
        df->h_v5_state->seq_slot = seq_slot;
        df->h_v5_state->ms_mode = (ms_mode != 0) ? 1 : 0;
        cudaError_t h2d_err = cudaMemcpyAsync(df->d_v5_state, df->h_v5_state, sizeof(D5DraftDynState), cudaMemcpyHostToDevice, stream);
        if (h2d_err != cudaSuccess) {
            df->last_conf_valid = false;
            return static_cast<int>(h2d_err);
        }

        int g_splits = (anchor_pos <= 1024) ? 4 : ((anchor_pos <= 8192) ? 8 : 16);
        int s_splits = (anchor_pos <= 256) ? 2 : 4;
        int bucket = (anchor_pos <= 256) ? 0 : ((anchor_pos <= 1024) ? 1 : ((anchor_pos <= 8192) ? 2 : 3));

        cudaError_t run_err = cudaSuccess;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        if (cap_st == cudaStreamCaptureStatusNone) {
            D5GraphEntry& ge = df->v5_graphs[bucket];
            if (ge.valid &&
                ge.target_embed == target_embed &&
                ge.target_embed_norm == target_embed_norm &&
                ge.g_splits == g_splits &&
                ge.s_splits == s_splits) {
                run_err = cudaGraphLaunch(ge.exec, stream);
            } else {
                if (ge.valid && ge.exec) {
                    cudaGraphExecDestroy(ge.exec);
                    ge.exec = nullptr;
                    ge.valid = false;
                }
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                cudaError_t begin_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
                if (begin_err == cudaSuccess) {
                    d5_emit_draft_graph_body(df, target_embed, target_embed_norm, g_splits, s_splits, stream);
                    cudaError_t cap_err = cudaStreamEndCapture(stream, &graph);
                    if (cap_err == cudaSuccess && graph != nullptr) {
                        cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                        cudaGraphDestroy(graph);
                        if (inst_err == cudaSuccess && exec != nullptr) {
                            ge.valid = true;
                            ge.exec = exec;
                            ge.target_embed = target_embed;
                            ge.target_embed_norm = target_embed_norm;
                            ge.g_splits = g_splits;
                            ge.s_splits = s_splits;
                            run_err = cudaGraphLaunch(ge.exec, stream);
                        } else {
                            cudaGetLastError();
                            d5_emit_draft_graph_body(df, target_embed, target_embed_norm, g_splits, s_splits, stream);
                            run_err = cudaPeekAtLastError();
                        }
                    } else {
                        if (graph) cudaGraphDestroy(graph);
                        cudaGetLastError();
                        d5_emit_draft_graph_body(df, target_embed, target_embed_norm, g_splits, s_splits, stream);
                        run_err = cudaPeekAtLastError();
                    }
                } else {
                    cudaGetLastError();
                    d5_emit_draft_graph_body(df, target_embed, target_embed_norm, g_splits, s_splits, stream);
                    run_err = cudaPeekAtLastError();
                }
            }
        } else {
            d5_emit_draft_graph_body(df, target_embed, target_embed_norm, g_splits, s_splits, stream);
            run_err = cudaPeekAtLastError();
        }
        if (run_err != cudaSuccess) {
            df->last_conf_valid = false;
            return static_cast<int>(run_err);
        }

        // Single 92-byte D2H copy + single sync returns tokens, mean_margin, pos_probs[7], pos_margins[7].
        cudaError_t cpy_err = cudaMemcpyAsync(df->h_v5_out, df->d_v5_out, sizeof(D5DraftOutput), cudaMemcpyDeviceToHost, stream);
        cudaError_t sync_err = (cpy_err == cudaSuccess) ? cudaStreamSynchronize(stream) : cpy_err;
        if (sync_err != cudaSuccess) {
            fprintf(stderr, "[DFLASH2-V5] ERROR: draft sync/copy failed: %s\n", cudaGetErrorString(sync_err));
            df->last_conf_valid = false;
            return static_cast<int>(sync_err);
        }
        if (df->h_v5_out->tokens[0] != anchor_tok) {
            fprintf(stderr, "[DFLASH2-V5] ERROR: draft anchor mismatch (got=%d expected=%d)\n",
                    df->h_v5_out->tokens[0], anchor_tok);
            df->last_conf_valid = false;
            return -4;
        }
        for (int i = 0; i < D_BLOCK; ++i) {
            if (df->h_v5_out->tokens[i] < 0 || df->h_v5_out->tokens[i] >= D_FULL_VOCAB) {
                df->last_conf_valid = false;
                return -4;
            }
        }

        memcpy(out_draft_host, df->h_v5_out->tokens, D_BLOCK * sizeof(int32_t));
        if (out_mean_margin_host) {
            *out_mean_margin_host = df->h_v5_out->mean_margin;
        }
        memcpy(df->last_pos_probs, df->h_v5_out->pos_probs, D5_DRAFT_POS * sizeof(float));
        memcpy(df->last_pos_margins, df->h_v5_out->pos_margins, D5_DRAFT_POS * sizeof(float));
        df->last_conf_valid = true;
        return 0;
    }

    if (ms_mode != 0) return -1;
    // Legacy 3-layer MTP/DFlash2 draft path: fail safe before launching attention if anchor_pos exceeds ctx_cap!
    if (anchor_pos < 0 || anchor_pos >= df->ctx_cap) {
        df->last_conf_valid = false;
        return -2;
    }
    dflash_build_block_input_kernel<<<D_BLOCK, 256, 0, stream>>>(
        target_embed, target_embed_norm, df->mask_embed, anchor_tok, df->d_cur);

    for (int l = 0; l < D_LAYERS; ++l) {
        const auto& L = df->layers[l];
        batch_rms_norm_f32_to_bf16_kernel<<<D_BLOCK, 256, 0, stream>>>(df->d_cur, L.input_ln, df->d_norm, D_BLOCK, D_HIDDEN);
        launch_dense_gemm_bf16(df->d_norm, L.q_proj, df->d_q, D_BLOCK, D_Q_DIM, D_HIDDEN, 1, stream);
        launch_dense_gemm_bf16(df->d_norm, L.k_proj, df->d_k, D_BLOCK, D_KV_DIM, D_HIDDEN, 1, stream);
        launch_dense_gemm_bf16(df->d_norm, L.v_proj, df->d_v, D_BLOCK, D_KV_DIM, D_HIDDEN, 1, stream);

        dflash_head_rmsnorm_rope_kernel<<<dim3(D_Q_HEADS, D_BLOCK), 64, 0, stream>>>(df->d_q, L.q_norm, anchor_pos, D_BLOCK, D_Q_HEADS);
        dflash_head_rmsnorm_rope_kernel<<<dim3(D_KV_HEADS, D_BLOCK), 64, 0, stream>>>(df->d_k, L.k_norm, anchor_pos, D_BLOCK, D_KV_HEADS);

        int is_swa = (l == 0 || l == 2) ? 1 : 0;
        dflash_block8_attn_kernel<<<dim3(D_KV_HEADS, D_BLOCK), 32, 0, stream>>>(
            df->d_q, df->d_k, df->d_v, df->ctx_k[l], df->ctx_v[l], anchor_pos, is_swa, df->d_attn);

        launch_dense_gemm_bf16(df->d_attn, L.o_proj, df->d_wo, D_BLOCK, D_HIDDEN, D_Q_DIM, 1, stream);
        dflash_add_bf16_to_f32_kernel<<<(D_BLOCK * D_HIDDEN + 255) / 256, 256, 0, stream>>>(df->d_cur, df->d_wo, D_BLOCK * D_HIDDEN);

        batch_rms_norm_f32_to_bf16_kernel<<<D_BLOCK, 256, 0, stream>>>(df->d_cur, L.post_attn_ln, df->d_norm, D_BLOCK, D_HIDDEN);
        launch_dense_gemm_bf16(df->d_norm, L.gate_proj, df->d_gate, D_BLOCK, D_INTER, D_HIDDEN, 1, stream);
        launch_dense_gemm_bf16(df->d_norm, L.up_proj, df->d_up, D_BLOCK, D_INTER, D_HIDDEN, 1, stream);
        dflash_swiglu_bf16_kernel<<<(D_BLOCK * D_INTER + 255) / 256, 256, 0, stream>>>(df->d_gate, df->d_up, df->d_gate, D_BLOCK * D_INTER);
        launch_dense_gemm_bf16(df->d_gate, L.down_proj, df->d_mlp, D_BLOCK, D_HIDDEN, D_INTER, 1, stream);
        dflash_add_bf16_to_f32_kernel<<<(D_BLOCK * D_HIDDEN + 255) / 256, 256, 0, stream>>>(df->d_cur, df->d_mlp, D_BLOCK * D_HIDDEN);
    }

    batch_rms_norm_f32_to_bf16_kernel<<<D_BLOCK, 256, 0, stream>>>(df->d_cur, df->final_norm, df->d_norm, D_BLOCK, D_HIDDEN);

    cudaMemsetAsync(df->d_rnn_state, 0, D_MARKOV_RANK * sizeof(float), stream);
    cudaMemcpyAsync(df->d_draft_toks, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    const float* f_rnn_anchor = df->d_f_rnn + (size_t)last_f_rnn_idx * D_HIDDEN;

    for (int i = 1; i < D_BLOCK; ++i) {
        const __nv_bfloat16* hidden_i = df->d_norm + (size_t)i * D_HIDDEN;
        dflash_pack_joint_bf16_kernel<<<(5120 + 255) / 256, 256, 0, stream>>>(
            df->d_rnn_state, df->mkv_w1, df->d_draft_toks + (i - 1), hidden_i, f_rnn_anchor, df->d_joint5120);
        launch_dense_gemm_bf16(df->d_joint5120, df->mkv_rnn_proj_w, df->d_proj768, 1, 768, 5120, 1, stream);
        dflash_rnn_gates_kernel<<<1, 256, 0, stream>>>(
            df->d_proj768, df->mkv_rnn_proj_b, df->d_rnn_state, df->d_markov256);
        launch_dense_gemm_bf16(df->d_markov256, df->mkv_hidden_out_w, df->d_h_eff, 1, D_HIDDEN, D_MARKOV_RANK, 1, stream);
        dflash_add_hidden_bias_bf16_kernel<<<(D_HIDDEN + 255) / 256, 256, 0, stream>>>(
            df->d_h_eff, hidden_i, df->mkv_hidden_out_b, D_HIDDEN);

        dflash_hot_vocab_fp8_argmax_stage1_kernel<<<192, 256, 0, stream>>>(
            df->d_h_eff, df->hot_fp8, df->hot_scale, df->hot_to_vocab, df->hot_vocab_n, df->d_blk_vals, df->d_blk_ids);
        dflash_hot_vocab_argmax_stage2_kernel<<<1, 1, 0, stream>>>(
            df->d_blk_vals, df->d_blk_ids, 192, df->d_draft_toks + i);
    }

    if (out_mean_margin_host) *out_mean_margin_host = 0.0f;
    df->last_conf_valid = false;
    cudaMemcpyAsync(out_draft_host, df->d_draft_toks, D_BLOCK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaError_t l_err = cudaStreamSynchronize(stream);
    return (l_err == cudaSuccess) ? 0 : static_cast<int>(l_err);
}

int dflash_draft_block_size(const DFlashDrafterGpu* df) {
    if (!df || !df->loaded) return 0;
    return df->is_v5 ? df->block_size : D_BLOCK;
}

int dflash_draft_block16_conf(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* target_embed,
    const __nv_bfloat16* target_embed_norm,
    int anchor_tok,
    int anchor_pos,
    int last_f_rnn_idx,
    int32_t* out_draft16_host,
    float* out_probs15_host,
    float* out_margins15_host,
    float* out_mean_margin_host,
    cudaStream_t stream
) {
    if (!df || !df->loaded || !df->is_v5 || !out_draft16_host || !out_probs15_host || !out_margins15_host) return -1;
    if (df->block_size != D5_MAX_BLOCK) return -1;
    if (anchor_tok < 0 || anchor_tok >= D_FULL_VOCAB || anchor_pos < 0) {
        df->last_conf_valid = false;
        return -2;
    }
    df->last_target_embed = target_embed;
    df->last_target_embed_norm = target_embed_norm;
    int lp = d5_run_looped_dloop_passes(df, target_embed, target_embed_norm, anchor_tok, anchor_pos, 0, 0, stream);
    if (lp < 0) {
        df->last_conf_valid = false;
        return lp;
    }
    if (lp > 0) {
        int32_t p1_toks[D5_MAX_BLOCK];
        float p1_probs[D5_MAX_DRAFT_POS];
        float p1_margs[D5_MAX_DRAFT_POS];
        cudaError_t c1 = cudaMemcpyAsync(p1_toks, df->d_loop_p1_tokens, (size_t)df->block_size * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaError_t c2 = cudaMemcpyAsync(p1_probs, df->d_loop_p1_probs, (size_t)df->draft_pos * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaError_t c3 = cudaMemcpyAsync(p1_margs, df->d_loop_p1_margins, (size_t)df->draft_pos * sizeof(float), cudaMemcpyDeviceToHost, stream);
        if (c1 != cudaSuccess || c2 != cudaSuccess || c3 != cudaSuccess) {
            df->last_conf_valid = false;
            return -100 - static_cast<int>(c1 != cudaSuccess ? c1 : (c2 != cudaSuccess ? c2 : c3));
        }
        cudaError_t c_err = cudaStreamSynchronize(stream);
        if (c_err != cudaSuccess) {
            df->last_conf_valid = false;
            return -100 - static_cast<int>(c_err);
        }
        for (int i = lp; i < df->draft_pos; ++i) {
            df->loop_last_tokens[i + 1] = p1_toks[i + 1];
            df->loop_last_pos_probs[i] = p1_probs[i];
            df->loop_last_pos_margins[i] = p1_margs[i];
        }
    }
    if (df->loop_last_tokens[0] != anchor_tok) {
        df->last_conf_valid = false;
        return -4;
    }
    for (int i = 0; i < D5_MAX_BLOCK; ++i) {
        if (df->loop_last_tokens[i] < 0 || df->loop_last_tokens[i] >= D_FULL_VOCAB) {
            df->last_conf_valid = false;
            return -4;
        }
    }
    memcpy(out_draft16_host, df->loop_last_tokens, D5_MAX_BLOCK * sizeof(int32_t));
    memcpy(out_probs15_host, df->loop_last_pos_probs, D5_MAX_DRAFT_POS * sizeof(float));
    memcpy(out_margins15_host, df->loop_last_pos_margins, D5_MAX_DRAFT_POS * sizeof(float));
    memcpy(df->last_pos_probs, df->loop_last_pos_probs, D5_DRAFT_POS * sizeof(float));
    memcpy(df->last_pos_margins, df->loop_last_pos_margins, D5_DRAFT_POS * sizeof(float));
    if (out_mean_margin_host) {
        float ms = 0.0f;
        for (int i = 0; i < D5_MAX_DRAFT_POS; ++i) ms += df->loop_last_pos_margins[i];
        *out_mean_margin_host = ms / (float)D5_MAX_DRAFT_POS;
    }
    df->last_conf_valid = true;
    (void)last_f_rnn_idx;
    return 0;
}

int dflash_draft_block8_conf(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* target_embed,
    const __nv_bfloat16* target_embed_norm,
    int anchor_tok,
    int anchor_pos,
    int last_f_rnn_idx,
    int32_t* out_draft_host,
    float* out_mean_margin_host,
    cudaStream_t stream
) {
    int rc = dflash_draft_block8_conf_seq(
        df, target_embed, target_embed_norm, 0, 0, anchor_tok, anchor_pos, last_f_rnn_idx,
        out_draft_host, out_mean_margin_host, stream);
    if (rc != 0) {
        if (out_mean_margin_host) *out_mean_margin_host = 0.0f;
        return rc;
    }
    return 0;
}

// ===========================================================================
// R225: Truly Batched Multi-Sequence DFlash2 Proposals & Context Append
//   - Shares weight reads across all B_req concurrent sequences (2x fewer hot-vocab reads!)
//   - Per-sequence causal dyn_conv boundary (i & 7), RoPE anchor_pos, and disjoint KV slot slices
//   - Single contiguous D2H copy + single cudaStreamSynchronize per batch
// ===========================================================================

static void d5_batch_free_scratch(DFlashDrafterGpu* df) {
    if (!df) return;
    for (int b = 0; b < DFlashDrafterGpu::MAX_BATCH_SEQS; ++b) {
        for (int k = 0; k < D5_GRAPH_BUCKETS; ++k) {
            if (df->b_graphs[b][k].valid && df->b_graphs[b][k].exec) {
                cudaGraphExecDestroy(df->b_graphs[b][k].exec);
                df->b_graphs[b][k].exec = nullptr;
                df->b_graphs[b][k].valid = false;
            }
        }
    }
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto cfh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    cf(df->d_b_state); cfh(df->h_b_state);
    cf(df->d_b_out); cfh(df->h_b_out);
    cf(df->b_cur); cf(df->b_norm); cf(df->b_conv_out); cf(df->b_delta_w);
    cf(df->b_x_h); cf(df->b_q); cf(df->b_k); cf(df->b_v); cf(df->b_attn);
    cf(df->b_wo); cf(df->b_gate); cf(df->b_up); cf(df->b_mlp);
    cf(df->b_h_draft); cf(df->b_h_draft_h);
    cf(df->b_part_out); cf(df->b_part_m); cf(df->b_part_l);
    cf(df->b_topk_s1_vals); cf(df->b_topk_s1_ids);
    cf(df->b_topk_vals); cf(df->b_topk_ids); cf(df->b_h_proj);
    cf(df->b_inj_cat9216); cf(df->b_inj_hid); cf(df->b_inj_norm);
    cf(df->b_inj_x_h); cf(df->b_inj_k); cf(df->b_inj_v);
    cf(df->d_inj_src_tok); cfh(df->h_inj_src_tok);
    cf(df->d_inj_seq_slot); cfh(df->h_inj_seq_slot);
    cf(df->d_inj_pos); cfh(df->h_inj_pos);
    cfh(df->h_b_recent_ids); cf(df->d_b_recent_ids);
    cfh(df->h_b_recent_n); cf(df->d_b_recent_n);
    cf(df->b_recent_vals);
    for (int l = 0; l < D5_LAYERS; ++l) {
        cf(df->v5_layers[l].k_bf16_cache);
        cf(df->v5_layers[l].v_bf16_cache);
    }
    df->b_ready = false;
}

void dflash_free_batch_scratch(DFlashDrafterGpu* df) {
    d5_batch_free_scratch(df);
}

void dflash_destroy(DFlashDrafterGpu* df) {
    if (!df) return;
    d5_batch_free_scratch(df);
    for (int k = 0; k < D5_GRAPH_BUCKETS; ++k) {
        if (df->v5_graphs[k].valid && df->v5_graphs[k].exec) {
            cudaGraphExecDestroy(df->v5_graphs[k].exec);
            df->v5_graphs[k].exec = nullptr;
            df->v5_graphs[k].valid = false;
        }
        for (int r = 0; r < 2; ++r) {
            if (df->v5_loop_graphs[r][k].valid && df->v5_loop_graphs[r][k].exec) {
                cudaGraphExecDestroy(df->v5_loop_graphs[r][k].exec);
                df->v5_loop_graphs[r][k].exec = nullptr;
                df->v5_loop_graphs[r][k].valid = false;
            }
        }
    }
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto cfh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    auto cf_fp8 = [&](DFlashFp8Linear& m) { cf(m.w_fp8); cf(m.row_scale); };
    auto cf_fp4 = [&](DFlashNvfp4Linear& m) { cf(m.w_fp4); cf(m.w_scale); cf(m.row_outer); };

    cf(df->loop_msg_norm); cf(df->loop_down); cf(df->loop_forget_T); cf(df->loop_gain_T); cf(df->loop_step_emb);
    cf(df->d_loop_r); cf(df->d_loop_pfx_len); cf(df->d_loop_pfx_ids);
    cf(df->d_loop_prev_normed); cf(df->d_loop_prev_x);
    cf(df->d_loop_s1_tmp_vals); cf(df->d_loop_s1_tmp_ids);
    cf(df->d_loop_p0_tokens); cf(df->d_loop_p0_probs); cf(df->d_loop_p0_margins); cf(df->d_loop_p0_mean_margin);
    cf(df->d_loop_p0_topk_ids); cf(df->d_loop_p0_topk_vals); cf(df->d_loop_p0_h_proj);
    cf(df->d_loop_p1_mean_margin); cf(df->d_loop_p1_topk_ids); cf(df->d_loop_p1_topk_vals); cf(df->d_loop_p1_h_proj);
    cf(df->d_loop_p1_tokens); cf(df->d_loop_p1_probs); cf(df->d_loop_p1_margins);

    for (int l = 0; l < D5_LAYERS; ++l) {
        auto& L = df->v5_layers[l];
        cf(L.input_ln); cf(L.post_attn_ln);
        cf_fp8(L.q_proj); cf_fp8(L.k_proj); cf_fp8(L.v_proj); cf_fp8(L.o_proj);
        cf_fp4(L.q_fp4); cf_fp4(L.k_fp4); cf_fp4(L.v_fp4); cf_fp4(L.o_fp4);
        cf(L.q_norm); cf(L.k_norm);
        cf(L.attn_conv_base); cf(L.attn_conv_proj); cf_fp8(L.attn_conv_proj_fp8);
        cf(L.mlp_conv_base); cf(L.mlp_conv_proj); cf_fp8(L.mlp_conv_proj_fp8);
        cf_fp8(L.gate_proj); cf_fp8(L.up_proj); cf_fp8(L.down_proj);
        cf_fp4(L.gate_fp4); cf_fp4(L.up_fp4); cf_fp4(L.down_fp4);
        cf(L.ctx_k); cf(L.ctx_v);
    }
    cf(df->v5_fc_bf16); cf(df->v5_hidden_norm);
    cf(df->v5_sel_hidden_proj); cf(df->v5_sel_pred_cb); cf(df->v5_sel_succ_cb);
    cf(df->v5_cat9216); cf(df->v5_ctx_hid); cf(df->v5_delta_w); cf(df->v5_conv_out);
    cf(df->v5_part_out); cf(df->v5_part_m); cf(df->v5_part_l);
    cf(df->v5_hot_logits); cf(df->v5_topk_s1_vals); cf(df->v5_topk_s1_ids);
    cf(df->v5_topk_vals); cf(df->v5_topk_ids); cf(df->v5_h_proj); cf(df->v5_mean_margin);
    cf(df->v5_x_h);
    cf(df->pf_cat9216); cf(df->pf_ctx_hid); cf(df->pf_norm); cf(df->pf_k); cf(df->pf_v); cf(df->pf_w_bf16);
    if (df->cublas) { cublasDestroy(df->cublas); df->cublas = nullptr; }
    cf(df->d_v5_state); cfh(df->h_v5_state);
    cf(df->d_v5_out); cfh(df->h_v5_out);
    cf(df->d_v5_tree_out); cfh(df->h_v5_tree_out);

    for (int l = 0; l < D_LAYERS; ++l) {
        auto& L = df->layers[l];
        cf(L.dflare_norm); cf(L.input_ln); cf(L.post_attn_ln);
        cf(L.q_proj); cf(L.k_proj); cf(L.v_proj); cf(L.o_proj);
        cf(L.k_proj_ctx); cf(L.v_proj_ctx);
        cf(L.q_norm); cf(L.k_norm); cf(L.k_norm_ctx);
        cf(L.gate_proj); cf(L.up_proj); cf(L.down_proj);
        cf(df->ctx_k[l]); cf(df->ctx_v[l]);
    }
    cf(df->d_fuse_alpha); cf(df->mask_embed); cf(df->final_norm);
    cf(df->mkv_dflare_norm); cf(df->mkv_w1); cf(df->mkv_rnn_proj_w); cf(df->mkv_rnn_proj_b);
    cf(df->mkv_hidden_out_w); cf(df->mkv_hidden_out_b);
    cf(df->hot_fp8); cf(df->hot_scale);
    cf(df->hot_fp4); cf(df->hot_fp4_scale); cf(df->hot_fp4_outer);
    cf(df->hot_to_vocab);
    cf(df->d_cur); cf(df->d_norm); cf(df->d_q); cf(df->d_k); cf(df->d_v); cf(df->d_attn);
    cf(df->d_wo); cf(df->d_gate); cf(df->d_up); cf(df->d_mlp);
    cf(df->d_f_rnn); cf(df->d_rnn_state); cf(df->d_joint5120); cf(df->d_proj768); cf(df->d_markov256);
    cf(df->d_h_eff); cf(df->d_blk_vals); cf(df->d_blk_ids); cf(df->d_draft_toks);

    if (df->hot_vocab_mask) { free(df->hot_vocab_mask); df->hot_vocab_mask = nullptr; }
    if (df->recent_seen_mask) { free(df->recent_seen_mask); df->recent_seen_mask = nullptr; }
    cfh(df->h_recent_ids); cf(df->d_recent_ids);
    cfh(df->h_recent_n); cf(df->d_recent_n);
    cf(df->d_recent_vals);
    df->loaded = false;
    delete df;
}

static bool d5_batch_ensure_scratch(DFlashDrafterGpu* df) {
    if (!df || !df->is_v5) return false;
    if (df->b_ready) return true;
    constexpr int MB = DFlashDrafterGpu::MAX_BATCH_SEQS;
    constexpr int M_MAX = MB * D_BLOCK;      // 64
    constexpr int MD_MAX = MB * D5_DRAFT_POS; // 56
    bool ok = true;
    auto mk = [&](auto** p, size_t nbytes) {
        if (!ok) return;
        if (cudaMalloc(reinterpret_cast<void**>(p), nbytes) != cudaSuccess || !*p) ok = false;
    };
    auto mkh = [&](auto** p, size_t nbytes) {
        if (!ok) return;
        if (cudaMallocHost(reinterpret_cast<void**>(p), nbytes) != cudaSuccess || !*p) ok = false;
    };
    mk(&df->d_b_state, MB * sizeof(D5DraftDynState));
    mkh(&df->h_b_state, MB * sizeof(D5DraftDynState));
    mk(&df->d_b_out, MB * sizeof(D5DraftOutput));
    mkh(&df->h_b_out, MB * sizeof(D5DraftOutput));
    mk(&df->b_cur, (size_t)M_MAX * D5_HIDDEN * sizeof(float));
    mk(&df->b_norm, (size_t)M_MAX * D5_HIDDEN * sizeof(__nv_bfloat16));
    mk(&df->b_conv_out, (size_t)M_MAX * D5_HIDDEN * sizeof(__nv_bfloat16));
    mk(&df->b_delta_w, (size_t)M_MAX * D5_CONV_PROJ * sizeof(__nv_bfloat16));
    mk(&df->b_x_h, (size_t)M_MAX * D5_INTER * sizeof(__half));
    mk(&df->b_q, (size_t)M_MAX * D5_Q_DIM * sizeof(__nv_bfloat16));
    mk(&df->b_k, (size_t)M_MAX * D5_KV_DIM * sizeof(__nv_bfloat16));
    mk(&df->b_v, (size_t)M_MAX * D5_KV_DIM * sizeof(__nv_bfloat16));
    mk(&df->b_attn, (size_t)M_MAX * D5_Q_DIM * sizeof(__nv_bfloat16));
    mk(&df->b_wo, (size_t)M_MAX * D5_HIDDEN * sizeof(__nv_bfloat16));
    mk(&df->b_gate, (size_t)M_MAX * D5_INTER * sizeof(__nv_bfloat16));
    mk(&df->b_up, (size_t)M_MAX * D5_INTER * sizeof(__nv_bfloat16));
    mk(&df->b_mlp, (size_t)M_MAX * D5_HIDDEN * sizeof(__nv_bfloat16));
    mk(&df->b_h_draft, (size_t)MD_MAX * D5_HIDDEN * sizeof(__nv_bfloat16));
    mk(&df->b_h_draft_h, (size_t)MD_MAX * D5_HIDDEN * sizeof(__half));
    mk(&df->b_part_out, (size_t)M_MAX * D5_Q_HEADS * D5_MAX_ATTN_SPLITS * D5_HEAD_DIM * sizeof(float));
    mk(&df->b_part_m, (size_t)M_MAX * D5_Q_HEADS * D5_MAX_ATTN_SPLITS * sizeof(float));
    mk(&df->b_part_l, (size_t)M_MAX * D5_Q_HEADS * D5_MAX_ATTN_SPLITS * sizeof(float));
    mk(&df->b_topk_s1_vals, (size_t)MD_MAX * D5_TOPK_CHUNKS * D5_SEL_TOPK * sizeof(float));
    mk(&df->b_topk_s1_ids, (size_t)MD_MAX * D5_TOPK_CHUNKS * D5_SEL_TOPK * sizeof(int32_t));
    mk(&df->b_topk_vals, (size_t)MD_MAX * D5_SEL_TOPK * sizeof(float));
    mk(&df->b_topk_ids, (size_t)MD_MAX * D5_SEL_TOPK * sizeof(int32_t));
    mk(&df->b_h_proj, (size_t)MD_MAX * D5_SEL_RANK * sizeof(__nv_bfloat16));
    mk(&df->b_inj_cat9216, (size_t)M_MAX * 9216 * sizeof(__nv_bfloat16));
    mk(&df->b_inj_hid, (size_t)M_MAX * D5_HIDDEN * sizeof(__nv_bfloat16));
    mk(&df->b_inj_norm, (size_t)M_MAX * D5_HIDDEN * sizeof(__nv_bfloat16));
    mk(&df->b_inj_x_h, (size_t)M_MAX * D5_HIDDEN * sizeof(__half));
    mk(&df->b_inj_k, (size_t)M_MAX * D5_KV_DIM * sizeof(__nv_bfloat16));
    mk(&df->b_inj_v, (size_t)M_MAX * D5_KV_DIM * sizeof(__nv_bfloat16));
    mk(&df->d_inj_src_tok, (size_t)M_MAX * sizeof(int32_t));
    mkh(&df->h_inj_src_tok, (size_t)M_MAX * sizeof(int32_t));
    mk(&df->d_inj_seq_slot, (size_t)M_MAX * sizeof(int32_t));
    mkh(&df->h_inj_seq_slot, (size_t)M_MAX * sizeof(int32_t));
    mk(&df->d_inj_pos, (size_t)M_MAX * sizeof(int32_t));
    mkh(&df->h_inj_pos, (size_t)M_MAX * sizeof(int32_t));
    if (df->batch_recent_enabled) {
        mkh(&df->h_b_recent_ids, (size_t)MB * D5_RECENT_CAP * sizeof(int32_t));
        mk(&df->d_b_recent_ids, (size_t)MB * D5_RECENT_CAP * sizeof(int32_t));
        mkh(&df->h_b_recent_n, (size_t)MB * sizeof(int32_t));
        mk(&df->d_b_recent_n, (size_t)MB * sizeof(int32_t));
        mk(&df->b_recent_vals, (size_t)MD_MAX * D5_RECENT_CAP * sizeof(float));
        if (ok) {
            for (int i = 0; i < MB * D5_RECENT_CAP; ++i) df->h_b_recent_ids[i] = INT32_MAX;
            for (int b = 0; b < MB; ++b) {
                df->h_b_recent_n[b] = 0;
                df->last_b_recent_n[b] = 0;
                for (int i = 0; i < D5_RECENT_CAP; ++i) df->last_b_recent_ids[b][i] = INT32_MAX;
            }
            cudaMemset(df->d_b_recent_ids, 0xFF, (size_t)MB * D5_RECENT_CAP * sizeof(int32_t));
            cudaMemset(df->d_b_recent_n, 0, (size_t)MB * sizeof(int32_t));
        }
    }
    if (!ok) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: failed to allocate batched multi-seq scratch!\n");
        d5_batch_free_scratch(df);
        cudaGetLastError();
        return false;
    }
    memset(df->b_graphs, 0, sizeof(df->b_graphs));
    df->b_ready = true;
    return true;
}

__global__ void d5_pack_4taps_gather_bf16_kernel(
    const float* __restrict__ t_feats,
    const int32_t* __restrict__ src_tok,
    __nv_bfloat16* __restrict__ out,
    int total,
    int src_stride
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    int tap = blockIdx.z;
    if (r >= total || tap >= 4 || i >= D5_HIDDEN) return;
    int tok = src_tok[r];
    float v = t_feats[((size_t)tap * src_stride + tok) * D5_HIDDEN + i];
    out[((size_t)r * 4 + tap) * D5_HIDDEN + i] = __float2bfloat16(v);
}

__global__ void d5_head_rmsnorm_rope_scatter_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm,
    const int32_t* __restrict__ pos_arr,
    int total, int n_heads, float rope_theta
) {
    int h = blockIdx.x;
    int r = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_heads || r >= total) return;
    int pos = pos_arr[r];
    __nv_bfloat16* row = x + ((size_t)r * n_heads + h) * D5_HEAD_DIM;
    float v0 = __bfloat162float(row[tid]);
    float v1 = __bfloat162float(row[tid + 64]);
    __shared__ float s_sq[2];
    float sq = d_warp_sum(v0 * v0 + v1 * v1);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((s_sq[0] + s_sq[1]) / (float)D5_HEAD_DIM + D_RMS_EPS);
    v0 = v0 * inv * __bfloat162float(norm[tid]);
    v1 = v1 * inv * __bfloat162float(norm[tid + 64]);
    float angle = (float)pos * powf(rope_theta, -2.0f * (float)tid / (float)D5_HEAD_DIM);
    float s, c;
    sincosf(angle, &s, &c);
    row[tid]      = __float2bfloat16(v0 * c - v1 * s);
    row[tid + 64] = __float2bfloat16(v1 * c + v0 * s);
}

__global__ void d5_write_ctx_kv_scatter_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ pos_arr,
    int total, int kv_cap, int max_seqs, int is_global
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (i >= D5_KV_DIM || r >= total) return;
    int slot = seq_slots[r];
    int pos = pos_arr[r];
    if (slot < 0 || slot >= max_seqs || pos < 0) return;
    if (is_global && pos >= kv_cap) return;
    int ring = pos % kv_cap;
    size_t dst_idx = ((size_t)slot * (size_t)kv_cap + (size_t)ring) * D5_KV_DIM + i;
    size_t src_idx = (size_t)r * D5_KV_DIM + i;
    k_cache[dst_idx] = k[src_idx];
    v_cache[dst_idx] = v[src_idx];
}

int dflash_inject_context_batch_strided(
    DFlashDrafterGpu* df,
    int B,
    const int32_t* seq_slots_host,
    const int32_t* src_offs_host,
    const int32_t* pos_bases_host,
    const int32_t* counts_host,
    int src_stride,
    const float* t_feats,
    cudaStream_t stream
) {
    if (!df || !df->loaded || !df->is_v5 || !t_feats) return -1;
    if (B <= 0 || B > df->max_seqs || B > DFlashDrafterGpu::MAX_BATCH_SEQS) return -1;
    if (!d5_batch_ensure_scratch(df)) return -2;

    int total = 0;
    for (int b = 0; b < B; ++b) {
        int c = counts_host[b];
        if (c < 0) return -1;
        if (c == 0) continue;
        int slot = seq_slots_host[b];
        int soff = src_offs_host[b];
        int pb = pos_bases_host[b];
        if (slot < 0 || slot >= df->max_seqs || soff < 0 || soff + c > src_stride || pb < 0) return -1;
        if (total + c > DFlashDrafterGpu::MAX_BATCH_SEQS * D_BLOCK) return -1;
        for (int j = 0; j < c; ++j) {
            df->h_inj_src_tok[total] = soff + j;
            df->h_inj_seq_slot[total] = slot;
            df->h_inj_pos[total] = pb + j;
            total++;
        }
    }
    if (total == 0) return 0;

    cudaError_t ce = cudaMemcpyAsync(df->d_inj_src_tok, df->h_inj_src_tok, (size_t)total * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return static_cast<int>(ce);
    ce = cudaMemcpyAsync(df->d_inj_seq_slot, df->h_inj_seq_slot, (size_t)total * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return static_cast<int>(ce);
    ce = cudaMemcpyAsync(df->d_inj_pos, df->h_inj_pos, (size_t)total * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return static_cast<int>(ce);

    d5_pack_4taps_gather_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, total, 4), 256, 0, stream>>>(
        t_feats, df->d_inj_src_tok, df->b_inj_cat9216, total, src_stride);
    // R225/Astra P1#1: Use launch_dense_gemm_bf16 (no lazy df->cublas handle dependency; exact R222 path).
    launch_dense_gemm_bf16(
        df->b_inj_cat9216, df->v5_fc_bf16, df->b_inj_hid, total, D5_HIDDEN, 9216, 1, stream);
    d5_rms_norm_bf16_to_bf16_kernel<<<total, 256, 0, stream>>>(
        df->b_inj_hid, df->v5_hidden_norm, df->b_inj_norm, total, D5_HIDDEN);
    if (df->all_nvfp4) {
        int n_e = total * D5_HIDDEN;
        d5_bf16_to_fp16_kernel<<<(n_e + 255) / 256, 256, 0, stream>>>(df->b_inj_norm, df->b_inj_x_h, n_e);
    }

    for (int l = 0; l < D5_LAYERS; ++l) {
        const auto& L = df->v5_layers[l];
        int eff_cap = L.is_global ? df->ms_global_cap : L.kv_cap;
        if (df->all_nvfp4) {
            d5_launch_nvfp4_bf16(df->b_inj_x_h, L.k_fp4, df->b_inj_k, total, stream);
            d5_launch_nvfp4_bf16(df->b_inj_x_h, L.v_fp4, df->b_inj_v, total, stream);
        } else {
            d5_launch_fp8_bf16(df->b_inj_norm, L.k_proj, df->b_inj_k, total, stream);
            d5_launch_fp8_bf16(df->b_inj_norm, L.v_proj, df->b_inj_v, total, stream);
        }
        d5_head_rmsnorm_rope_scatter_kernel<<<dim3(D5_KV_HEADS, total), 64, 0, stream>>>(
            df->b_inj_k, L.k_norm, df->d_inj_pos, total, D5_KV_HEADS, L.rope_theta);
        d5_write_ctx_kv_scatter_kernel<<<dim3((D5_KV_DIM + 255) / 256, total), 256, 0, stream>>>(
            df->b_inj_k, df->b_inj_v, L.ctx_k, L.ctx_v,
            df->d_inj_seq_slot, df->d_inj_pos, total, eff_cap, df->max_seqs, L.is_global ? 1 : 0);
    }
    return static_cast<int>(cudaPeekAtLastError());
}

__global__ void d5_build_block_input_batch_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ embed_norm,
    const D5DraftDynState* __restrict__ d_b_state,
    int mask_tok,
    float* __restrict__ out_f32
) {
    int b = blockIdx.x >> 3;
    int m = blockIdx.x & 7;
    int tid = threadIdx.x;
    int tok = (m == 0) ? d_b_state[b].anchor_tok : mask_tok;
    const __nv_bfloat16* row = embed_table + (size_t)tok * D5_HIDDEN;
    float* dst = out_f32 + (size_t)blockIdx.x * D5_HIDDEN;
    __shared__ float s_sq[8];
    float sq = 0.0f;
    for (int i = tid; i < D5_HIDDEN; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        sq = fmaf(v, v, sq);
    }
    sq = d_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)D5_HIDDEN + D_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < D5_HIDDEN; i += blockDim.x) {
        dst[i] = __bfloat162float(row[i]) * inv * __bfloat162float(embed_norm[i]);
    }
}

__global__ void d5_dyn_conv_batch_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ delta_w,
    int N_total, int D, int G, int group_size, int stage,
    __half* __restrict__ out_h = nullptr
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (d >= D || i >= N_total) return;
    int g = d / group_size;
    float w0 = __bfloat162float(base_kernel[(stage * 2 + 0) * D + d])
             + __bfloat162float(delta_w[((i * 2 + stage) * 2 + 0) * G + g]);
    float acc = w0 * __bfloat162float(x[(size_t)i * D + d]);
    if ((i & 7) > 0) {
        float w1 = __bfloat162float(base_kernel[(stage * 2 + 1) * D + d])
                 + __bfloat162float(delta_w[((i * 2 + stage) * 2 + 1) * G + g]);
        acc += w1 * __bfloat162float(x[(size_t)(i - 1) * D + d]);
    }
    __nv_bfloat16 v = __float2bfloat16(acc);
    out[(size_t)i * D + d] = v;
    if (out_h) out_h[(size_t)i * D + d] = __float2half(__bfloat162float(v));
}

__global__ void d5_head_rmsnorm_rope_batch_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm,
    const D5DraftDynState* __restrict__ d_b_state,
    int N_total, int n_heads, float rope_theta
) {
    int h = blockIdx.x;
    int gm = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_heads || gm >= N_total) return;
    int b = gm >> 3;
    int local_m = gm & 7;
    int pos = d_b_state[b].anchor_pos + local_m;
    __nv_bfloat16* row = x + ((size_t)gm * n_heads + h) * D5_HEAD_DIM;
    float v0 = __bfloat162float(row[tid]);
    float v1 = __bfloat162float(row[tid + 64]);
    __shared__ float s_sq[2];
    float sq = d_warp_sum(v0 * v0 + v1 * v1);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((s_sq[0] + s_sq[1]) / (float)D5_HEAD_DIM + D_RMS_EPS);
    v0 = v0 * inv * __bfloat162float(norm[tid]);
    v1 = v1 * inv * __bfloat162float(norm[tid + 64]);
    float angle = (float)pos * powf(rope_theta, -2.0f * (float)tid / (float)D5_HEAD_DIM);
    float s, c;
    sincosf(angle, &s, &c);
    row[tid]      = __float2bfloat16(v0 * c - v1 * s);
    row[tid + 64] = __float2bfloat16(v1 * c + v0 * s);
}

template <bool IS_GLOBAL = false>
__global__ void d5_attn_split_stage1_batch_kernel_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const D5DraftDynState* __restrict__ d_b_state,
    int window_size,
    int num_splits,
    int kv_cap,
    int ms_global_cap,
    int is_global,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l
) {
    constexpr int G = 4;
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    // R234: grid.z = B (was B*4!) — processes all 4 tp=0..3 token pairs (8 draft query tokens)
    // in ONE pass over ctx_k/ctx_v, cutting evict_first global DRAM reads by 4.0x (100% bit-exact!).
    int b = blockIdx.z;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = warp_id % G;
    int w_tok = warp_id / G; // 0 or 1
    int h = kvh * G + g;

    D5DraftDynState st = d_b_state[b];
    int ctx_len = st.anchor_pos;
    // R225/Astra P2#8: Match each sequence's exact scalar split bucket so unrelated longer
    // sequences in the batch never perturb FP32 online-softmax reduction order.
    int seq_splits = is_global
        ? ((ctx_len <= 1024) ? 4 : ((ctx_len <= 8192) ? 8 : 16))
        : ((ctx_len <= 256) ? 2 : 4);
    if (seq_splits > num_splits) seq_splits = num_splits;
    if (split >= seq_splits) {
        #pragma unroll
        for (int tp = 0; tp < 4; ++tp) {
            int t_tok = tp * 2 + w_tok;
            int gt = b * D_BLOCK + t_tok;
            size_t pidx = ((size_t)gt * D5_Q_HEADS + h) * num_splits + split;
            reinterpret_cast<float4*>(part_out + pidx * D5_HEAD_DIM)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (lane == 0) {
                part_m[pidx] = -INFINITY;
                part_l[pidx] = 0.0f;
            }
        }
        return;
    }
    int eff_cap = is_global ? ms_global_cap : kv_cap;
    size_t base_off = (size_t)st.seq_slot * (size_t)eff_cap * (size_t)D5_KV_DIM;
    const __nv_bfloat16* k_c = k_ctx + base_off;
    const __nv_bfloat16* v_c = v_ctx + base_off;
    const __nv_bfloat16* q_seq = q + (size_t)b * D_BLOCK * D5_Q_DIM;
    const __nv_bfloat16* k_b = k_blk + (size_t)b * D_BLOCK * D5_KV_DIM;
    const __nv_bfloat16* v_b = v_blk + (size_t)b * D_BLOCK * D5_KV_DIM;

    float inv_sqrt_d = rsqrtf((float)D5_HEAD_DIM);
    float qr[4][4];
    float acc[4][4];
    float m_run[4];
    float l_run[4];
    #pragma unroll
    for (int tp = 0; tp < 4; ++tp) {
        int t_tok = tp * 2 + w_tok;
        uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_seq + ((size_t)t_tok * D5_Q_HEADS + h) * D5_HEAD_DIM) + lane);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 q0 = __bfloat1622float2(qp[0]), q1 = __bfloat1622float2(qp[1]);
        qr[tp][0] = q0.x * inv_sqrt_d;
        qr[tp][1] = q0.y * inv_sqrt_d;
        qr[tp][2] = q1.x * inv_sqrt_d;
        qr[tp][3] = q1.y * inv_sqrt_d;
        acc[tp][0] = acc[tp][1] = acc[tp][2] = acc[tp][3] = 0.0f;
        m_run[tp] = -INFINITY;
        l_run[tp] = 0.0f;
    }

    int ctx_start = (window_size > 0 && ctx_len > window_size) ? (ctx_len - window_size) : 0;
    int ctx_start_mod = (eff_cap > 0) ? (ctx_start % eff_cap) : 0;
    int ctx_count = is_global ? min(ctx_len, eff_cap) : (ctx_len - ctx_start);
    int total_kv = ctx_count + D_BLOCK;
    int chunk = (total_kv + seq_splits - 1) / seq_splits;
    int t_begin = split * chunk;
    int t_end = min(total_kv, t_begin + chunk);

    __shared__ uint4 smem_k[2][16][16];
    __shared__ uint4 smem_v[2][16][16];
    auto issue_tile = [&](int buf, int tile_start) {
        int tile_len = min(16, t_end - tile_start);
        int total_vec = tile_len * 16;
        for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
            bool is_v = idx >= total_vec;
            int idx2 = is_v ? (idx - total_vec) : idx;
            int ti = idx2 >> 4;
            int vi = idx2 & 15;
            int kv_idx = tile_start + ti;
            const __nv_bfloat16* base_ptr;
            if (kv_idx < ctx_count) {
                // Exact fast ring wrap: 0 <= ctx_start_mod < eff_cap and 0 <= kv_idx < ctx_count <= eff_cap.
                int t = ctx_start_mod + kv_idx;
                if (t >= eff_cap) t -= eff_cap;
                base_ptr = (is_v ? v_c : k_c) + (size_t)t * D5_KV_DIM + kvh * D5_HEAD_DIM;
            } else {
                int bk = kv_idx - ctx_count;
                base_ptr = (is_v ? v_b : k_b) + (size_t)bk * D5_KV_DIM + kvh * D5_HEAD_DIM;
            }
            const void* src = static_cast<const void*>(reinterpret_cast<const uint4*>(base_ptr) + vi);
            uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(is_v ? &smem_v[buf][ti][vi] : &smem_k[buf][ti][vi]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if (is_global && kv_idx < ctx_count) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_ptr), "l"(src));
            } else {
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_ptr), "l"(src));
            }
#else
            (void)smem_ptr;
            if (is_v) smem_v[buf][ti][vi] = *reinterpret_cast<const uint4*>(src);
            else smem_k[buf][ti][vi] = *reinterpret_cast<const uint4*>(src);
#endif
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    if (t_begin < t_end) {
        issue_tile(0, t_begin);
    }
    int tile_idx = 0;
    for (int t_tile = t_begin; t_tile < t_end; t_tile += 16, ++tile_idx) {
        int buf = tile_idx & 1;
        int next_tile = t_tile + 16;
        if (next_tile < t_end) {
            issue_tile(buf ^ 1, next_tile);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
        }
        __syncthreads();

        int tile_len = min(16, t_end - t_tile);
        for (int ti = 0; ti < tile_len; ++ti) {
            int pos_dist_base = IS_GLOBAL ? 0 : (ctx_len - (ctx_start + t_tile + ti));
            uint2 kv = reinterpret_cast<const uint2*>(smem_k[buf][ti])[lane];
            uint2 vv = reinterpret_cast<const uint2*>(smem_v[buf][ti])[lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
            float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
            float2 v0 = __bfloat1622float2(vp[0]), v1 = __bfloat1622float2(vp[1]);
            if constexpr (IS_GLOBAL) {
                // R247a: Interleaved 4-dot warp butterfly cuts shuffle latency 4x vs 4 serialized calls!
                float d0 = fmaf(qr[0][0], k0.x, fmaf(qr[0][1], k0.y, fmaf(qr[0][2], k1.x, qr[0][3] * k1.y)));
                float d1 = fmaf(qr[1][0], k0.x, fmaf(qr[1][1], k0.y, fmaf(qr[1][2], k1.x, qr[1][3] * k1.y)));
                float d2 = fmaf(qr[2][0], k0.x, fmaf(qr[2][1], k0.y, fmaf(qr[2][2], k1.x, qr[2][3] * k1.y)));
                float d3 = fmaf(qr[3][0], k0.x, fmaf(qr[3][1], k0.y, fmaf(qr[3][2], k1.x, qr[3][3] * k1.y)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, off);
                    d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, off);
                    d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, off);
                    d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, off);
                }
                float ds[4] = {d0, d1, d2, d3};
                #pragma unroll
                for (int tp = 0; tp < 4; ++tp) {
                    float sc = ds[tp];
                    float m_new = fmaxf(m_run[tp], sc);
                    float alpha = (l_run[tp] > 0.0f) ? __expf(m_run[tp] - m_new) : 0.0f;
                    float p = __expf(sc - m_new);
                    l_run[tp] = l_run[tp] * alpha + p;
                    m_run[tp] = m_new;
                    acc[tp][0] = fmaf(acc[tp][0], alpha, p * v0.x);
                    acc[tp][1] = fmaf(acc[tp][1], alpha, p * v0.y);
                    acc[tp][2] = fmaf(acc[tp][2], alpha, p * v1.x);
                    acc[tp][3] = fmaf(acc[tp][3], alpha, p * v1.y);
                }
            } else {
                #pragma unroll
                for (int tp = 0; tp < 4; ++tp) {
                    int t_tok = tp * 2 + w_tok;
                    if (window_size > 0 && (pos_dist_base + t_tok) >= window_size) continue;
                    float dot = fmaf(qr[tp][0], k0.x, fmaf(qr[tp][1], k0.y, fmaf(qr[tp][2], k1.x, qr[tp][3] * k1.y)));
                    float sc = d_warp_allreduce(dot);
                    float m_new = fmaxf(m_run[tp], sc);
                    float alpha = (l_run[tp] > 0.0f) ? __expf(m_run[tp] - m_new) : 0.0f;
                    float p = __expf(sc - m_new);
                    l_run[tp] = l_run[tp] * alpha + p;
                    m_run[tp] = m_new;
                    acc[tp][0] = fmaf(acc[tp][0], alpha, p * v0.x);
                    acc[tp][1] = fmaf(acc[tp][1], alpha, p * v0.y);
                    acc[tp][2] = fmaf(acc[tp][2], alpha, p * v1.x);
                    acc[tp][3] = fmaf(acc[tp][3], alpha, p * v1.y);
                }
            }
        }
        if (next_tile < t_end) __syncthreads();
    }

    #pragma unroll
    for (int tp = 0; tp < 4; ++tp) {
        int t_tok = tp * 2 + w_tok;
        int gt = b * D_BLOCK + t_tok;
        size_t pidx = ((size_t)gt * D5_Q_HEADS + h) * num_splits + split;
        reinterpret_cast<float4*>(part_out + pidx * D5_HEAD_DIM)[lane] = make_float4(acc[tp][0], acc[tp][1], acc[tp][2], acc[tp][3]);
        if (lane == 0) {
            part_m[pidx] = m_run[tp];
            part_l[pidx] = l_run[tp];
        }
    }
}

__global__ void d5_gather_draft_hidden_batch_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_bf16,
    __half* __restrict__ dst_h,
    int B,
    int draft_pos
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= B * draft_pos || i >= D5_HIDDEN) return;
    int b = row / draft_pos;
    int p = row % draft_pos;
    __nv_bfloat16 v = src[(size_t)(b * D_BLOCK + 1 + p) * D5_HIDDEN + i];
    dst_bf16[(size_t)row * D5_HIDDEN + i] = v;
    if (dst_h) dst_h[(size_t)row * D5_HIDDEN + i] = __float2half(__bfloat162float(v));
}

template <int B_TILE>
__global__ __launch_bounds__(256, 2) void d5_hot_vocab_nvfp4_topk16_batch_stage1_kernel(
    const __half* __restrict__ x_h,
    int B_act,
    const uint8_t* __restrict__ hot_fp4,
    const uint8_t* __restrict__ hot_scale_blk,
    const float* __restrict__ hot_outer,
    const int32_t* __restrict__ hot_to_vocab,
    int hot_vocab_n,
    int K,
    float* __restrict__ s1_vals,
    int32_t* __restrict__ s1_ids
) {
    constexpr int WARPS = 8;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_chunks = gridDim.x;
    int total_warps = num_chunks * WARPS;
    int global_warp = blockIdx.x * WARPS + warp_id;
    int warp_base = warp_id * D5_SEL_TOPK;

    __shared__ float s_wv[B_TILE][D5_DRAFT_POS][WARPS * D5_SEL_TOPK];
    __shared__ int32_t s_wi[B_TILE][D5_DRAFT_POS][WARPS * D5_SEL_TOPK];
    // R247a: Move per-warp min trackers out of registers (drops B_TILE=4 from REG:210 -> ~120, 1->2 CTAs/SM!).
    __shared__ float s_min_v[B_TILE][D5_DRAFT_POS][WARPS];
    __shared__ int32_t s_min_id[B_TILE][D5_DRAFT_POS][WARPS];
    __shared__ int32_t s_min_s[B_TILE][D5_DRAFT_POS][WARPS];

    if (lane < D5_SEL_TOPK) {
        #pragma unroll
        for (int bi = 0; bi < B_TILE; ++bi) {
            #pragma unroll
            for (int m = 0; m < D5_DRAFT_POS; ++m) {
                s_wv[bi][m][warp_base + lane] = -INFINITY;
                s_wi[bi][m][warp_base + lane] = INT32_MAX;
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int bi = 0; bi < B_TILE; ++bi) {
            #pragma unroll
            for (int m = 0; m < D5_DRAFT_POS; ++m) {
                s_min_v[bi][m][warp_id] = -INFINITY;
                s_min_id[bi][m][warp_id] = INT32_MAX;
                s_min_s[bi][m][warp_id] = 0;
            }
        }
    }
    __syncwarp();

    const uint64_t l2_pol = l2_policy_evict_first();
    const int n_blks = K >> 4;

    for (int row = global_warp; row < hot_vocab_n; row += total_warps) {
        const uint2* w2 = reinterpret_cast<const uint2*>(hot_fp4 + (size_t)row * (K >> 1));
        const uint8_t* ws = hot_scale_blk + (size_t)row * n_blks;
        float acc[B_TILE][D5_DRAFT_POS];
        #pragma unroll
        for (int bi = 0; bi < B_TILE; ++bi)
            #pragma unroll
            for (int m = 0; m < D5_DRAFT_POS; ++m) acc[bi][m] = 0.0f;

        for (int b = lane; b < n_blks; b += 32) {
            uint2 wp = ld_stream_evict_first_u2(w2 + b, l2_pol);
            float sc = d_decode_fp8(__ldg(ws + b));
            __half2 dw[8];
            dw[0] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x));
            dw[1] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> 8));
            dw[2] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> 16));
            dw[3] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.x >> 24));
            dw[4] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y));
            dw[5] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> 8));
            dw[6] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> 16));
            dw[7] = d5_decode_e2m1x2_h2(static_cast<uint8_t>(wp.y >> 24));
            int k0 = b << 4;
            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                if (bi < B_act) {
                    const __half* xb = x_h + (size_t)bi * D5_DRAFT_POS * K + k0;
                    #pragma unroll
                    for (int m = 0; m < D5_DRAFT_POS; ++m) {
                        float blk_sum = d5_dot16_nvfp4_h2_fast(dw, xb + (size_t)m * K);
                        acc[bi][m] = fmaf(blk_sum, sc, acc[bi][m]);
                    }
                }
            }
        }

        float outer = __ldg(hot_outer + row);
        int32_t gid = __ldg(hot_to_vocab + row);
        #pragma unroll
        for (int bi = 0; bi < B_TILE; ++bi) {
            if (bi >= B_act) continue;
            const __half* xb = x_h + (size_t)bi * D5_DRAFT_POS * K;
            #pragma unroll
            for (int m = 0; m < D5_DRAFT_POS; ++m) {
                float v = d_warp_sum(acc[bi][m]) * outer;
                if (__any_sync(0xFFFFFFFFu, !isfinite(v))) {
                    v = d5_recompute_row_nvfp4_fp32(w2, ws, n_blks, xb + (size_t)m * K, lane) * outer;
                }
                if (lane == 0) {
                    v = isfinite(v) ? v : (v > 0.0f ? INFINITY : -INFINITY);
                    if (v > s_min_v[bi][m][warp_id] || (v == s_min_v[bi][m][warp_id] && gid < s_min_id[bi][m][warp_id])) {
                        int slot = warp_base + s_min_s[bi][m][warp_id];
                        s_wv[bi][m][slot] = v;
                        s_wi[bi][m][slot] = gid;
                        float nv = s_wv[bi][m][warp_base];
                        int32_t ni = s_wi[bi][m][warp_base];
                        int ns = 0;
                        #pragma unroll
                        for (int s = 1; s < D5_SEL_TOPK; ++s) {
                            float cv = s_wv[bi][m][warp_base + s];
                            int32_t ci = s_wi[bi][m][warp_base + s];
                            if (cv < nv || (cv == nv && ci > ni)) {
                                nv = cv; ni = ci; ns = s;
                            }
                        }
                        s_min_v[bi][m][warp_id] = nv;
                        s_min_id[bi][m][warp_id] = ni;
                        s_min_s[bi][m][warp_id] = ns;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (warp_id < D5_DRAFT_POS) {
        int p = warp_id;
        for (int bi = 0; bi < B_act; ++bi) {
            float lv[4];
            int32_t li[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int idx = lane + c * 32;
                lv[c] = s_wv[bi][p][idx];
                li[c] = s_wi[bi][p][idx];
            }
            int obase = ((bi * D5_DRAFT_POS + p) * num_chunks + blockIdx.x) * D5_SEL_TOPK;
            for (int k = 0; k < D5_SEL_TOPK; ++k) {
                float bv = lv[0];
                int32_t bi_id = li[0];
                #pragma unroll
                for (int c = 1; c < 4; ++c) {
                    if (lv[c] > bv || (lv[c] == bv && li[c] < bi_id)) {
                        bv = lv[c];
                        bi_id = li[c];
                    }
                }
                d5_warp_reduce_argmax(bv, bi_id);
                int32_t wi = __shfl_sync(0xFFFFFFFFu, bi_id, 0);
                if (lane == 0) {
                    s1_vals[obase + k] = bv;
                    s1_ids[obase + k] = wi;
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (li[c] == wi) { lv[c] = -INFINITY; li[c] = INT32_MAX; }
                }
            }
        }
    }
}

// R249b/R253D: Tensor Core m16n8k16 hot-vocab Top-16 stage1 kernel (4 warps/CTA, MD <= MT * 16 <= 64).
template <int MT>
__global__ __launch_bounds__(128, (MT >= 4) ? 1 : 2) void d5_hot_vocab_nvfp4_mma_stage1_kernel(
    const __half* __restrict__ x_h,
    int MD,
    const uint8_t* __restrict__ hot_fp4,
    const uint8_t* __restrict__ hot_scale_blk,
    const float* __restrict__ hot_outer,
    const int32_t* __restrict__ hot_to_vocab,
    int hot_vocab_n,
    int K,
    float* __restrict__ s1_vals,
    int32_t* __restrict__ s1_ids
) {
    constexpr int WARPS = 4;
    constexpr int M_MAX = MT * 16;
    constexpr int ROW_PASSES = (M_MAX + 31) / 32;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    if (MD > M_MAX) MD = M_MAX;
    int num_chunks = gridDim.x;
    int stride_rows = num_chunks * WARPS * 8;
    int n_blks = K >> 4;

    __shared__ float s_tile[WARPS][M_MAX][8];
    __shared__ int32_t s_gids[WARPS][8];
    __shared__ float s_wv[WARPS][M_MAX][D5_SEL_TOPK];
    __shared__ int32_t s_wi[WARPS][M_MAX][D5_SEL_TOPK];

    #pragma unroll
    for (int rp = 0; rp < ROW_PASSES; ++rp) {
        int m_init = rp * 32 + lane;
        if (m_init < M_MAX) {
            #pragma unroll
            for (int s = 0; s < D5_SEL_TOPK; ++s) {
                s_wv[warp_id][m_init][s] = -INFINITY;
                s_wi[warp_id][m_init][s] = INT32_MAX;
            }
        }
    }
    float min_v[ROW_PASSES];
    int32_t min_id[ROW_PASSES];
    int min_s[ROW_PASSES];
    #pragma unroll
    for (int rp = 0; rp < ROW_PASSES; ++rp) {
        min_v[rp] = -INFINITY;
        min_id[rp] = INT32_MAX;
        min_s[rp] = 0;
    }
    __syncwarp();

    for (int row_base = (blockIdx.x * WARPS + warp_id) * 8; row_base < hot_vocab_n; row_base += stride_rows) {
        int rn = row_base + g;
        bool rn_ok = (rn < hot_vocab_n);
        const uint8_t* w_row = rn_ok ? (hot_fp4 + (size_t)rn * (K >> 1)) : nullptr;
        const uint8_t* ws_row = rn_ok ? (hot_scale_blk + (size_t)rn * n_blks) : nullptr;

        float acc[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
        }
        for (int k_blk = 0; k_blk < n_blks; ++k_blk) {
            uint32_t b_frag[2] = {0u, 0u};
            if (rn_ok) {
                uint8_t byte0 = __ldg(w_row + k_blk * 8 + t);
                uint8_t byte1 = __ldg(w_row + k_blk * 8 + 4 + t);
                __half2 sc2 = __float2half2_rn(d_decode_fp8(__ldg(ws_row + k_blk)));
                __half2 h0 = __hmul2(d5_decode_e2m1x2_h2(byte0), sc2);
                __half2 h1 = __hmul2(d5_decode_e2m1x2_h2(byte1), sc2);
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&h0);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&h1);
            }
            int k_off = k_blk << 4;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int rm0 = mt * 16 + g;
                int rm1 = rm0 + 8;
                uint32_t a_frag[4] = {0u, 0u, 0u, 0u};
                if (rm0 < MD) {
                    const __half* xp0 = x_h + (size_t)rm0 * K + k_off + t * 2;
                    a_frag[0] = __ldg(reinterpret_cast<const uint32_t*>(xp0));
                    a_frag[2] = __ldg(reinterpret_cast<const uint32_t*>(xp0 + 8));
                }
                if (rm1 < MD) {
                    const __half* xp1 = x_h + (size_t)rm1 * K + k_off + t * 2;
                    a_frag[1] = __ldg(reinterpret_cast<const uint32_t*>(xp1));
                    a_frag[3] = __ldg(reinterpret_cast<const uint32_t*>(xp1 + 8));
                }
                d5_mma_m16n8k16_f16_f32(acc[mt], a_frag, b_frag);
            }
        }

        int c0 = t * 2;
        int c1 = c0 + 1;
        float outer0 = (row_base + c0 < hot_vocab_n) ? __ldg(hot_outer + row_base + c0) : 0.0f;
        float outer1 = (row_base + c1 < hot_vocab_n) ? __ldg(hot_outer + row_base + c1) : 0.0f;
        if (lane < 8) {
            s_gids[warp_id][lane] = (row_base + lane < hot_vocab_n) ? __ldg(hot_to_vocab + row_base + lane) : INT32_MAX;
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r0 = mt * 16 + g;
            int r1 = r0 + 8;
            if (r0 < MD) {
                float v0 = acc[mt][0] * outer0;
                float v1 = acc[mt][1] * outer1;
                s_tile[warp_id][r0][c0] = isfinite(v0) ? v0 : (v0 > 0.0f ? INFINITY : -INFINITY);
                s_tile[warp_id][r0][c1] = isfinite(v1) ? v1 : (v1 > 0.0f ? INFINITY : -INFINITY);
            }
            if (r1 < MD) {
                float v2 = acc[mt][2] * outer0;
                float v3 = acc[mt][3] * outer1;
                s_tile[warp_id][r1][c0] = isfinite(v2) ? v2 : (v2 > 0.0f ? INFINITY : -INFINITY);
                s_tile[warp_id][r1][c1] = isfinite(v3) ? v3 : (v3 > 0.0f ? INFINITY : -INFINITY);
            }
        }
        __syncwarp();

        #pragma unroll
        for (int rp = 0; rp < ROW_PASSES; ++rp) {
            int m = rp * 32 + lane;
            if (m < MD) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int32_t gid = s_gids[warp_id][j];
                    if (gid == INT32_MAX) continue;
                    float v = s_tile[warp_id][m][j];
                    if (v > min_v[rp] || (v == min_v[rp] && gid < min_id[rp])) {
                        s_wv[warp_id][m][min_s[rp]] = v;
                        s_wi[warp_id][m][min_s[rp]] = gid;
                        float nv = s_wv[warp_id][m][0];
                        int32_t ni = s_wi[warp_id][m][0];
                        int ns = 0;
                        #pragma unroll
                        for (int s = 1; s < D5_SEL_TOPK; ++s) {
                            float cv = s_wv[warp_id][m][s];
                            int32_t ci = s_wi[warp_id][m][s];
                            if (cv < nv || (cv == nv && ci > ni)) {
                                nv = cv; ni = ci; ns = s;
                            }
                        }
                        min_v[rp] = nv; min_id[rp] = ni; min_s[rp] = ns;
                    }
                }
            }
        }
        __syncwarp();
    }
    __syncthreads();

    for (int m = warp_id; m < MD; m += WARPS) {
        float lv[2];
        int32_t li[2];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            int idx = lane + c * 32;
            int w_src = idx >> 4;
            int s_src = idx & 15;
            lv[c] = s_wv[w_src][m][s_src];
            li[c] = s_wi[w_src][m][s_src];
        }
        int obase = (m * num_chunks + blockIdx.x) * D5_SEL_TOPK;
        for (int k = 0; k < D5_SEL_TOPK; ++k) {
            float bv = lv[0];
            int32_t bi_id = li[0];
            if (lv[1] > bv || (lv[1] == bv && li[1] < bi_id)) {
                bv = lv[1];
                bi_id = li[1];
            }
            d5_warp_reduce_argmax(bv, bi_id);
            int32_t wi = __shfl_sync(0xFFFFFFFFu, bi_id, 0);
            if (lane == 0) {
                s1_vals[obase + k] = bv;
                s1_ids[obase + k] = wi;
            }
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                if (li[c] == wi) { lv[c] = -INFINITY; li[c] = INT32_MAX; }
            }
        }
    }
}

static int d5_head_trim_k_for_batch(const DFlashDrafterGpu* df, int B) {
    static const int trim_k = []() {
        const char* ev = getenv("INKLING_D5_HEAD_TRIM_K");
        return (ev && ev[0] == '3' && ev[1] == '\0') ? 3 : 0;
    }();
    if (trim_k == 3 && B >= 6 && df->use_nvfp4 && d5_head_mma_enabled()) {
        return 3;
    }
    return D5_DRAFT_POS;
}

__global__ void d5_select_step_f32_batch_kernel(
    D5DraftOutput* __restrict__ outs,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_vals,
    const __nv_bfloat16* __restrict__ h_proj,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    float softcap,
    const D5DraftDynState* __restrict__ d_b_state,
    int M, int vocab_valid,
    float sel_scale
) {
    int b = blockIdx.x;
    D5DraftOutput* out = outs + b;
    int32_t anchor = d_b_state[b].anchor_tok;
    d5_select_step_f32_body(
        out->tokens, &out->mean_margin, out->pos_probs, out->pos_margins,
        top_ids + (size_t)b * M * D5_SEL_TOPK,
        top_vals + (size_t)b * M * D5_SEL_TOPK,
        h_proj + (size_t)b * M * D5_SEL_RANK,
        pred_cb, succ_cb, softcap, anchor, M, vocab_valid, sel_scale);
    if (threadIdx.x == 0) {
        for (int p = M; p < D5_DRAFT_POS; ++p) {
            out->tokens[p + 1] = anchor;
            out->pos_probs[p] = 0.0f;
            out->pos_margins[p] = 0.0f;
        }
    }
}

// =========================================================================
// R257 (Cycle 8): B4-8 NVFP4 W4A4 Tensor Core draft MLP (lossless: target verifies)
// Opt-in via INKLING_D5_W4A4_MLP=1 (max/6) or 2 (FourOverSix); 0 = off.
// =========================================================================
struct D5A4 {
    uint8_t* q;
    uint8_t* s;
    float* outer;
};

template<int K>
static D5A4 d5_a4_view(void* storage) {
    static_assert(K % 64 == 0);
    constexpr size_t rows = 64;
    constexpr size_t qbytes = rows * K / 2;
    constexpr size_t sbytes = rows * K / 16;
    auto* p = static_cast<uint8_t*>(storage);
    return {p, p + qbytes, reinterpret_cast<float*>(p + qbytes + sbytes)};
}

template<int K, bool SWIGLU, bool FOUR_OVER_SIX>
__global__ void d5_pack_a4_kernel(
    const __half* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    D5A4 out,
    int M
) {
    static_assert(K % 64 == 0);
    const int r = blockIdx.x;
    if (r >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    extern __shared__ __align__(16) unsigned char raw[];
    auto* row = reinterpret_cast<__half*>(raw);
    auto* maxima = reinterpret_cast<float*>(raw + K * sizeof(__half));

    float mx = 0.0f;
    for (int k = tid; k < K; k += 256) {
        const size_t i = size_t(r) * K + k;
        float z;
        if constexpr (SWIGLU) {
            float g = __bfloat162float(gate[i]);
            float u = __bfloat162float(up[i]);
            if (!isfinite(g)) g = 0.0f;
            if (!isfinite(u)) u = 0.0f;
            z = __bfloat162float(__float2bfloat16((g / (1.0f + expf(-g))) * u));
        } else {
            z = __half2float(x[i]);
        }
        if (!isfinite(z)) z = 0.0f;
        z = fminf(65504.0f, fmaxf(-65504.0f, z));
        __half zh = __float2half_rn(z);
        row[k] = zh;
        mx = fmaxf(mx, fabsf(__half2float(zh)));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    if (lane == 0) maxima[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float amax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) amax = fmaxf(amax, maxima[w]);
        constexpr float denom = FOUR_OVER_SIX ? 1536.0f : 2688.0f;
        maxima[0] = fmaxf(amax, 1e-12f) / denom;
        out.outer[r] = maxima[0];
    }
    __syncthreads();
    const float outer = maxima[0];

    for (int b = tid; b < K / 16; b += 256) {
        float block_max = 0.0f;
        float vals[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = __half2float(row[16 * b + j]);
            vals[j] = v;
            block_max = fmaxf(block_max, fabsf(v));
        }
        float best_error = INFINITY;
        uint64_t best_bits = 0;
        uint8_t best_scale = 0;
        #pragma unroll
        for (int cand = 0; cand < (FOUR_OVER_SIX ? 2 : 1); ++cand) {
            const float top = (cand == 0) ? 6.0f : 4.0f;
            const uint8_t enc = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(block_max / (top * outer), __NV_SATFINITE, __NV_E4M3));
            const float scale = d_decode_fp8(enc) * outer;
            const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            float err = 0.0f;
            uint64_t bits = 0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t code = d5_encode_e2m1_rn(vals[j] * inv);
                bits |= uint64_t(code) << (4 * j);
                if constexpr (FOUR_OVER_SIX) err += fabsf(vals[j] - kD5E2M1Lut[code] * scale);
            }
            if (err < best_error) {
                best_error = err;
                best_bits = bits;
                best_scale = enc;
            }
        }
        const size_t grp = size_t(r) * (K / 16) + b;
        reinterpret_cast<uint64_t*>(out.q)[grp] = best_bits;
        out.s[grp] = best_scale;
    }
}

__device__ __forceinline__ void d5_mma_nvfp4_m16n8k64(
    float (&acc)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
#else
    (void)acc; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

// BK=128 (64 payload bytes/row = 4 x 16B chunks, 8 scale bytes/row), BN=64 per plane, 2-stage smem.
template<int BM, int PLANES>
__global__ __launch_bounds__(256, 2) void d5_w4a4_tc_kernel(
    D5A4 A,
    DFlashNvfp4Linear W0,
    DFlashNvfp4Linear W1,
    __nv_bfloat16* __restrict__ Y0,
    __nv_bfloat16* __restrict__ Y1,
    int M
) {
    static_assert(BM == 32 || BM == 64);
    static_assert(PLANES == 1 || PLANES == 2);
    constexpr int BK = 128;
    constexpr int Q_BYTES = BK / 2;   // 64
    constexpr int S_BYTES = BK / 16;  // 8
    constexpr int WN = (BM == 64) ? 32 : 16;
    constexpr int WARPS_N = 64 / WN;  // 2 for BM=64, 4 for BM=32

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp / WARPS_N;
    const int warp_n = warp % WARPS_N;
    const int m_base = blockIdx.y * BM;
    const int n_base = blockIdx.x * 64;
    const int K = W0.K;
    const int K_q = K >> 1;
    const int K_s = K >> 4;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint8_t* sx_q = smem_raw;                                          // [2][BM][64]
    uint8_t* sw_q = sx_q + 2 * BM * Q_BYTES;                           // [2][PLANES][64][64]
    uint8_t* sx_s = sw_q + 2 * PLANES * 64 * Q_BYTES;                  // [2][BM][8]
    uint8_t* sw_s = sx_s + 2 * BM * S_BYTES;                           // [2][PLANES][64][8]

    auto load_stage = [&](int buf, int k0) {
        const int kq0 = k0 >> 1;
        const int ks0 = k0 >> 4;
        // Load A payload (BM * 4 uint4 chunks)
        uint8_t* aq_dst = sx_q + buf * BM * Q_BYTES;
        const int a_chunks = BM * 4;
        for (int idx = tid; idx < a_chunks; idx += 256) {
            int row = idx >> 2;
            int c = idx & 3;
            int gr = m_base + row;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (gr < M) {
                val = __ldg(reinterpret_cast<const uint4*>(A.q + size_t(gr) * K_q + kq0 + c * 16));
            }
            int sc = c ^ (row & 3);
            *reinterpret_cast<uint4*>(aq_dst + row * Q_BYTES + (sc << 4)) = val;
        }
        // Load A scales (BM * 2 uint32)
        uint8_t* as_dst = sx_s + buf * BM * S_BYTES;
        for (int idx = tid; idx < BM * 2; idx += 256) {
            int row = idx >> 1;
            int w = idx & 1;
            int gr = m_base + row;
            uint32_t sv = 0u;
            if (gr < M) {
                sv = __ldg(reinterpret_cast<const uint32_t*>(A.s + size_t(gr) * K_s + ks0 + w * 4));
            }
            *reinterpret_cast<uint32_t*>(as_dst + row * S_BYTES + w * 4) = sv;
        }
        // Load W planes (PLANES * 64 * 4 uint4 chunks)
        #pragma unroll
        for (int p = 0; p < PLANES; ++p) {
            const DFlashNvfp4Linear& Wp = (p == 0) ? W0 : W1;
            uint8_t* wq_dst = sw_q + (buf * PLANES + p) * 64 * Q_BYTES;
            for (int idx = tid; idx < 256; idx += 256) {
                int row = idx >> 2;
                int c = idx & 3;
                int gn = n_base + row;
                uint4 val = __ldg(reinterpret_cast<const uint4*>(Wp.w_fp4 + size_t(gn) * K_q + kq0 + c * 16));
                int sc = c ^ (row & 3);
                *reinterpret_cast<uint4*>(wq_dst + row * Q_BYTES + (sc << 4)) = val;
            }
            uint8_t* ws_dst = sw_s + (buf * PLANES + p) * 64 * S_BYTES;
            for (int idx = tid; idx < 128; idx += 256) {
                int row = idx >> 1;
                int w = idx & 1;
                int gn = n_base + row;
                uint32_t sv = __ldg(reinterpret_cast<const uint32_t*>(Wp.w_scale + size_t(gn) * K_s + ks0 + w * 4));
                *reinterpret_cast<uint32_t*>(ws_dst + row * S_BYTES + w * 4) = sv;
            }
        }
    };

    float acc[PLANES][WN / 8][4];
    #pragma unroll
    for (int p = 0; p < PLANES; ++p)
        #pragma unroll
        for (int nt = 0; nt < WN / 8; ++nt)
            acc[p][nt][0] = acc[p][nt][1] = acc[p][nt][2] = acc[p][nt][3] = 0.0f;

    load_stage(0, 0);
    __syncthreads();

    const int r0 = warp_m * 16 + g;
    const int r1 = r0 + 8;
    const int a_sc_row = r0 + ((t & 1) << 3);

    for (int k0 = 0; k0 < K; k0 += BK) {
        int buf = (k0 / BK) & 1;
        int nbuf = buf ^ 1;
        int nk = k0 + BK;
        if (nk < K) load_stage(nbuf, nk);

        const uint8_t* aq_b = sx_q + buf * BM * Q_BYTES;
        const uint8_t* as_b = sx_s + buf * BM * S_BYTES;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int c0 = ks * 2;
            int c1 = c0 + 1;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(aq_b + r0 * Q_BYTES + ((c0 ^ (r0 & 3)) << 4) + t * 4);
            a[1] = *reinterpret_cast<const uint32_t*>(aq_b + r1 * Q_BYTES + ((c0 ^ (r1 & 3)) << 4) + t * 4);
            a[2] = *reinterpret_cast<const uint32_t*>(aq_b + r0 * Q_BYTES + ((c1 ^ (r0 & 3)) << 4) + t * 4);
            a[3] = *reinterpret_cast<const uint32_t*>(aq_b + r1 * Q_BYTES + ((c1 ^ (r1 & 3)) << 4) + t * 4);
            uint32_t sa = *reinterpret_cast<const uint32_t*>(as_b + a_sc_row * S_BYTES + ks * 4);

            #pragma unroll
            for (int p = 0; p < PLANES; ++p) {
                const uint8_t* wq_b = sw_q + (buf * PLANES + p) * 64 * Q_BYTES;
                const uint8_t* ws_b = sw_s + (buf * PLANES + p) * 64 * S_BYTES;
                #pragma unroll
                for (int nt = 0; nt < WN / 8; ++nt) {
                    int col = warp_n * WN + nt * 8 + g;
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(wq_b + col * Q_BYTES + ((c0 ^ (col & 3)) << 4) + t * 4);
                    b[1] = *reinterpret_cast<const uint32_t*>(wq_b + col * Q_BYTES + ((c1 ^ (col & 3)) << 4) + t * 4);
                    uint32_t sb = *reinterpret_cast<const uint32_t*>(ws_b + col * S_BYTES + ks * 4);
                    d5_mma_nvfp4_m16n8k64(acc[p][nt], a, b, sa, sb);
                }
            }
        }
        if (nk < K) __syncthreads();
    }

    const int m0 = m_base + r0;
    const int m1 = m0 + 8;
    const float ao0 = (m0 < M) ? __ldg(A.outer + m0) : 0.0f;
    const float ao1 = (m1 < M) ? __ldg(A.outer + m1) : 0.0f;

    #pragma unroll
    for (int p = 0; p < PLANES; ++p) {
        const DFlashNvfp4Linear& Wp = (p == 0) ? W0 : W1;
        __nv_bfloat16* Yp = (p == 0) ? Y0 : Y1;
        #pragma unroll
        for (int nt = 0; nt < WN / 8; ++nt) {
            const int gn0 = n_base + warp_n * WN + nt * 8 + 2 * t;
            const int gn1 = gn0 + 1;
            const float wo0 = __ldg(Wp.row_outer + gn0);
            const float wo1 = __ldg(Wp.row_outer + gn1);
            if (m0 < M) {
                float v0 = acc[p][nt][0] * (ao0 * wo0);
                float v1 = acc[p][nt][1] * (ao0 * wo1);
                if (!isfinite(v0)) v0 = 0.0f;
                if (!isfinite(v1)) v1 = 0.0f;
                Yp[size_t(m0) * Wp.N + gn0] = __float2bfloat16_rn(v0);
                Yp[size_t(m0) * Wp.N + gn1] = __float2bfloat16_rn(v1);
            }
            if (m1 < M) {
                float v2 = acc[p][nt][2] * (ao1 * wo0);
                float v3 = acc[p][nt][3] * (ao1 * wo1);
                if (!isfinite(v2)) v2 = 0.0f;
                if (!isfinite(v3)) v3 = 0.0f;
                Yp[size_t(m1) * Wp.N + gn0] = __float2bfloat16_rn(v2);
                Yp[size_t(m1) * Wp.N + gn1] = __float2bfloat16_rn(v3);
            }
        }
    }
}

template<int BM, int P>
static void d5_launch_a4_tc(
    D5A4 A, const DFlashNvfp4Linear& W0, const DFlashNvfp4Linear& W1,
    __nv_bfloat16* Y0, __nv_bfloat16* Y1, int M, cudaStream_t stream
) {
    constexpr int sm = 2 * (BM + P * 64) * (128 / 2 + 128 / 16);
    static_assert(sm <= 48 * 1024);
    dim3 grid(W0.N / 64, (M + BM - 1) / BM);
    d5_w4a4_tc_kernel<BM, P><<<grid, 256, sm, stream>>>(A, W0, W1, Y0, Y1, M);
}

template<int BM, bool F46>
static void d5_launch_w4a4_mlp(
    DFlashDrafterGpu* df, const DFlash2V5LayerGpu& L, int M, cudaStream_t stream
) {
    auto x = d5_a4_view<2304>(df->b_wo);
    auto mid = d5_a4_view<6912>(df->b_x_h);
    d5_pack_a4_kernel<2304, false, F46><<<M, 256, 2304 * sizeof(__half) + 8 * sizeof(float), stream>>>(
        df->b_x_h, nullptr, nullptr, x, M);
    d5_launch_a4_tc<BM, 2>(x, L.gate_fp4, L.up_fp4, df->b_gate, df->b_up, M, stream);
    d5_pack_a4_kernel<6912, true, F46><<<M, 256, 6912 * sizeof(__half) + 8 * sizeof(float), stream>>>(
        nullptr, df->b_gate, df->b_up, mid, M);
    d5_launch_a4_tc<BM, 1>(mid, L.down_fp4, L.down_fp4, df->b_mlp, nullptr, M, stream);
}

// =========================================================================
// R257 (Cycle 15b): Padded Top-16 SMEM + coalesced s1 + native mxf4nvf4 W4A4 hot head
// INKLING_D5_HEAD_W4A4=0 (legacy), 1 (W4A4 + padded SMEM), 2 (FP16 MMA + padded SMEM)
// =========================================================================
__device__ __forceinline__ uint32_t d5_head_ld32(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint32_t*>(p));
}

template <int MT, bool USE_W4A4>
__global__ __launch_bounds__(128, 2) void d5_hot_vocab_fast_stage1_kernel(
    const void* __restrict__ x_a,      // FP16 [MD, 2304] if !USE_W4A4 else packed E2M1 [MD, 1152]
    const uint8_t* __restrict__ xs,    // UE4M3 [MD, 144] (if USE_W4A4)
    const float* __restrict__ xr,      // outer [MD] (if USE_W4A4)
    int MD,
    const uint8_t* __restrict__ hot_fp4,
    const uint8_t* __restrict__ hot_scale_blk,
    const float* __restrict__ hot_outer,
    const int32_t* __restrict__ hot_to_vocab,
    int hot_vocab_n,
    float* __restrict__ s1_vals,
    int32_t* __restrict__ s1_ids
) {
    static_assert(MT == 1 || MT == 2 || MT == 4);
    static_assert(D5_HIDDEN == 2304 && (D5_HIDDEN % 64 == 0));
    constexpr int WARPS = 4;
    constexpr int M_MAX = MT * 16;
    constexpr int ROW_PASSES = (M_MAX + 31) / 32;
    constexpr int K4 = D5_HIDDEN / 2;   // 1152
    constexpr int KS = D5_HIDDEN / 16;  // 144
    constexpr int K64 = D5_HIDDEN / 64; // 36

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int num_chunks = gridDim.x;
    const int stride_rows = num_chunks * WARPS * 8;

    // Padded strides 9 / 17 eliminate 32-bank conflicts; MT4 = 44,160 B <= 48 KiB (2 CTAs/SM!).
    __shared__ float s_tile[WARPS][M_MAX][9];
    __shared__ int32_t s_gids[WARPS][8];
    __shared__ float s_wv[WARPS][M_MAX][D5_SEL_TOPK + 1];
    __shared__ int32_t s_wi[WARPS][M_MAX][D5_SEL_TOPK + 1];

    #pragma unroll
    for (int rp = 0; rp < ROW_PASSES; ++rp) {
        int m_init = rp * 32 + lane;
        if (m_init < M_MAX) {
            #pragma unroll
            for (int s = 0; s < D5_SEL_TOPK; ++s) {
                s_wv[warp_id][m_init][s] = -INFINITY;
                s_wi[warp_id][m_init][s] = INT32_MAX;
            }
        }
    }
    float min_v[ROW_PASSES];
    int32_t min_id[ROW_PASSES];
    int min_s[ROW_PASSES];
    #pragma unroll
    for (int rp = 0; rp < ROW_PASSES; ++rp) {
        min_v[rp] = -INFINITY;
        min_id[rp] = INT32_MAX;
        min_s[rp] = 0;
    }
    __syncwarp();

    for (int row_base = (blockIdx.x * WARPS + warp_id) * 8; row_base < hot_vocab_n; row_base += stride_rows) {
        const int rn = row_base + g;
        const bool rn_ok = (rn < hot_vocab_n);
        const uint8_t* w_row = rn_ok ? (hot_fp4 + (size_t)rn * K4) : nullptr;
        const uint8_t* ws_row = rn_ok ? (hot_scale_blk + (size_t)rn * KS) : nullptr;

        float acc[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
        }

        if constexpr (USE_W4A4) {
            const uint8_t* x4 = static_cast<const uint8_t*>(x_a);
            #pragma unroll 1
            for (int q = 0; q < K64; ++q) {
                const int po = q * 32 + t * 4;
                const int so = q * 4;
                uint32_t b[2] = {0u, 0u};
                uint32_t sb = 0u;
                if (rn_ok) {
                    b[0] = d5_head_ld32(w_row + po);
                    b[1] = d5_head_ld32(w_row + po + 16);
                    sb = d5_head_ld32(ws_row + so);
                }
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int r0 = mt * 16 + g;
                    const int r1 = r0 + 8;
                    const int rs = r0 + ((t & 1) << 3);
                    uint32_t a[4] = {0u, 0u, 0u, 0u};
                    uint32_t sa = 0u;
                    if (r0 < MD) {
                        const uint8_t* p = x4 + (size_t)r0 * K4 + po;
                        a[0] = d5_head_ld32(p);
                        a[2] = d5_head_ld32(p + 16);
                    }
                    if (r1 < MD) {
                        const uint8_t* p = x4 + (size_t)r1 * K4 + po;
                        a[1] = d5_head_ld32(p);
                        a[3] = d5_head_ld32(p + 16);
                    }
                    if (rs < MD) {
                        sa = d5_head_ld32(xs + (size_t)rs * KS + so);
                    }
                    d5_mma_nvfp4_m16n8k64(acc[mt], a, b, sa, sb);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r0 = mt * 16 + g;
                const int r1 = r0 + 8;
                if (r0 < MD) {
                    const float rs0 = __ldg(xr + r0);
                    acc[mt][0] *= rs0;
                    acc[mt][1] *= rs0;
                }
                if (r1 < MD) {
                    const float rs1 = __ldg(xr + r1);
                    acc[mt][2] *= rs1;
                    acc[mt][3] *= rs1;
                }
            }
        } else {
            const __half* x_h = static_cast<const __half*>(x_a);
            for (int k_blk = 0; k_blk < KS; ++k_blk) {
                uint32_t b_frag[2] = {0u, 0u};
                if (rn_ok) {
                    uint8_t byte0 = __ldg(w_row + k_blk * 8 + t);
                    uint8_t byte1 = __ldg(w_row + k_blk * 8 + 4 + t);
                    __half2 sc2 = __float2half2_rn(d_decode_fp8(__ldg(ws_row + k_blk)));
                    __half2 h0 = __hmul2(d5_decode_e2m1x2_h2(byte0), sc2);
                    __half2 h1 = __hmul2(d5_decode_e2m1x2_h2(byte1), sc2);
                    b_frag[0] = *reinterpret_cast<const uint32_t*>(&h0);
                    b_frag[1] = *reinterpret_cast<const uint32_t*>(&h1);
                }
                int k_off = k_blk << 4;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int rm0 = mt * 16 + g;
                    int rm1 = rm0 + 8;
                    uint32_t a_frag[4] = {0u, 0u, 0u, 0u};
                    if (rm0 < MD) {
                        const __half* xp0 = x_h + (size_t)rm0 * D5_HIDDEN + k_off + t * 2;
                        a_frag[0] = __ldg(reinterpret_cast<const uint32_t*>(xp0));
                        a_frag[2] = __ldg(reinterpret_cast<const uint32_t*>(xp0 + 8));
                    }
                    if (rm1 < MD) {
                        const __half* xp1 = x_h + (size_t)rm1 * D5_HIDDEN + k_off + t * 2;
                        a_frag[1] = __ldg(reinterpret_cast<const uint32_t*>(xp1));
                        a_frag[3] = __ldg(reinterpret_cast<const uint32_t*>(xp1 + 8));
                    }
                    d5_mma_m16n8k16_f16_f32(acc[mt], a_frag, b_frag);
                }
            }
        }

        const int c0 = t * 2;
        const int c1 = c0 + 1;
        const float outer0 = (row_base + c0 < hot_vocab_n) ? __ldg(hot_outer + row_base + c0) : 0.0f;
        const float outer1 = (row_base + c1 < hot_vocab_n) ? __ldg(hot_outer + row_base + c1) : 0.0f;
        if (lane < 8) {
            s_gids[warp_id][lane] = (row_base + lane < hot_vocab_n) ? __ldg(hot_to_vocab + row_base + lane) : INT32_MAX;
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int r0 = mt * 16 + g;
            const int r1 = r0 + 8;
            if (r0 < MD) {
                float v0 = acc[mt][0] * outer0;
                float v1 = acc[mt][1] * outer1;
                s_tile[warp_id][r0][c0] = isfinite(v0) ? v0 : (v0 > 0.0f ? INFINITY : -INFINITY);
                s_tile[warp_id][r0][c1] = isfinite(v1) ? v1 : (v1 > 0.0f ? INFINITY : -INFINITY);
            }
            if (r1 < MD) {
                float v2 = acc[mt][2] * outer0;
                float v3 = acc[mt][3] * outer1;
                s_tile[warp_id][r1][c0] = isfinite(v2) ? v2 : (v2 > 0.0f ? INFINITY : -INFINITY);
                s_tile[warp_id][r1][c1] = isfinite(v3) ? v3 : (v3 > 0.0f ? INFINITY : -INFINITY);
            }
        }
        __syncwarp();

        #pragma unroll
        for (int rp = 0; rp < ROW_PASSES; ++rp) {
            int m = rp * 32 + lane;
            if (m < MD) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int32_t gid = s_gids[warp_id][j];
                    if (gid == INT32_MAX) continue;
                    float v = s_tile[warp_id][m][j];
                    if (v > min_v[rp] || (v == min_v[rp] && gid < min_id[rp])) {
                        s_wv[warp_id][m][min_s[rp]] = v;
                        s_wi[warp_id][m][min_s[rp]] = gid;
                        float nv = s_wv[warp_id][m][0];
                        int32_t ni = s_wi[warp_id][m][0];
                        int ns = 0;
                        #pragma unroll
                        for (int s = 1; s < D5_SEL_TOPK; ++s) {
                            float cv = s_wv[warp_id][m][s];
                            int32_t ci = s_wi[warp_id][m][s];
                            if (cv < nv || (cv == nv && ci > ni)) {
                                nv = cv; ni = ci; ns = s;
                            }
                        }
                        min_v[rp] = nv; min_id[rp] = ni; min_s[rp] = ns;
                    }
                }
            }
        }
        __syncwarp();
    }
    __syncthreads();

    // Coalesced stage-1 output write across lanes 0..15!
    for (int m = warp_id; m < MD; m += WARPS) {
        float lv[2];
        int32_t li[2];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            int idx = lane + c * 32;
            int w_src = idx >> 4;
            int s_src = idx & 15;
            lv[c] = s_wv[w_src][m][s_src];
            li[c] = s_wi[w_src][m][s_src];
        }
        float emit_v = -INFINITY;
        int32_t emit_i = INT32_MAX;
        for (int k = 0; k < D5_SEL_TOPK; ++k) {
            float bv = lv[0];
            int32_t bi_id = li[0];
            if (lv[1] > bv || (lv[1] == bv && li[1] < bi_id)) {
                bv = lv[1];
                bi_id = li[1];
            }
            d5_warp_reduce_argmax(bv, bi_id);
            float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
            int32_t win_i = __shfl_sync(0xFFFFFFFFu, bi_id, 0);
            if (lane == k) {
                emit_v = win_v;
                emit_i = win_i;
            }
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                if (li[c] == win_i) { lv[c] = -INFINITY; li[c] = INT32_MAX; }
            }
        }
        if (lane < D5_SEL_TOPK) {
            int obase = (m * num_chunks + blockIdx.x) * D5_SEL_TOPK;
            s1_vals[obase + lane] = emit_v;
            s1_ids[obase + lane] = emit_i;
        }
    }
}

static void d5_emit_draft_batch_graph_body(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* target_embed,
    const __nv_bfloat16* target_embed_norm,
    int B,
    int g_splits,
    int s_splits,
    cudaStream_t stream,
    bool do_kprof = false
) {
    int M_tot = B * D_BLOCK;
    int draft_pos = d5_head_trim_k_for_batch(df, B);
    int MD_tot = B * draft_pos;
    cudaEvent_t ev[6] = {};
    float attn_ms = 0.0f;
    if (do_kprof) {
        for (int i = 0; i < 6; ++i) cudaEventCreate(&ev[i]);
        cudaEventRecord(ev[0], stream);
    }

    d5_build_block_input_batch_kernel<<<M_tot, 256, 0, stream>>>(
        target_embed, target_embed_norm, df->d_b_state, df->v5_mask_token_id, df->b_cur);

    static const int w4a4_attn_mode = []() {
        const char* s = getenv("INKLING_D5_W4A4_ATTN");
        if (!s || !s[0]) return 3;
        if (strcmp(s, "0") == 0 || strcmp(s, "off") == 0) return 0;
        if (strcmp(s, "1") == 0) return 3;
        if (strcmp(s, "wo") == 0) return 1;
        if (strcmp(s, "qkv") == 0) return 2;
        return 0;
    }();
    for (int l = 0; l < D5_LAYERS; ++l) {
        const auto& L = df->v5_layers[l];
        batch_rms_norm_f32_to_bf16_kernel<<<M_tot, 256, 0, stream>>>(
            df->b_cur, L.input_ln, df->b_norm, M_tot, D5_HIDDEN);
        if (df->all_nvfp4) {
            d5_launch_fp8_bf16(df->b_norm, L.attn_conv_proj_fp8, df->b_delta_w, M_tot, stream);
            d5_dyn_conv_batch_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, M_tot), 256, 0, stream>>>(
                df->b_conv_out, df->b_norm, L.attn_conv_base, df->b_delta_w, M_tot, D5_HIDDEN, D5_CONV_G, 16, 0, df->b_x_h);
            auto valid_qkv = [](const DFlashNvfp4Linear& w, int n, int k) {
                return w.w_fp4 && w.w_scale && w.row_outer && w.N == n && w.K == k && (n % 64 == 0) && (k % 128 == 0);
            };
            if ((w4a4_attn_mode & 2) && B >= 4 && B <= 8 && M_tot == B * 8 &&
                valid_qkv(L.q_fp4, D5_Q_DIM, D5_HIDDEN) &&
                valid_qkv(L.k_fp4, D5_KV_DIM, D5_HIDDEN) &&
                valid_qkv(L.v_fp4, D5_KV_DIM, D5_HIDDEN)) {
                auto xq = d5_a4_view<2304>(df->b_wo);
                d5_pack_a4_kernel<2304, false, false><<<M_tot, 256, 2304 * sizeof(__half) + 8 * sizeof(float), stream>>>(
                    df->b_x_h, nullptr, nullptr, xq, M_tot);
                if (M_tot <= 48) {
                    d5_launch_a4_tc<32, 1>(xq, L.q_fp4, L.q_fp4, df->b_q, nullptr, M_tot, stream);
                    d5_launch_a4_tc<32, 1>(xq, L.k_fp4, L.k_fp4, df->b_k, nullptr, M_tot, stream);
                    d5_launch_a4_tc<32, 1>(xq, L.v_fp4, L.v_fp4, df->b_v, nullptr, M_tot, stream);
                } else {
                    d5_launch_a4_tc<64, 1>(xq, L.q_fp4, L.q_fp4, df->b_q, nullptr, M_tot, stream);
                    d5_launch_a4_tc<64, 1>(xq, L.k_fp4, L.k_fp4, df->b_k, nullptr, M_tot, stream);
                    d5_launch_a4_tc<64, 1>(xq, L.v_fp4, L.v_fp4, df->b_v, nullptr, M_tot, stream);
                }
            } else {
                d5_launch_nvfp4_bf16(df->b_x_h, L.q_fp4, df->b_q, M_tot, stream);
                d5_launch_nvfp4_bf16(df->b_x_h, L.k_fp4, df->b_k, M_tot, stream);
                d5_launch_nvfp4_bf16(df->b_x_h, L.v_fp4, df->b_v, M_tot, stream);
            }
        } else {
            launch_dense_gemm_bf16(df->b_norm, L.attn_conv_proj, df->b_delta_w, M_tot, D5_CONV_PROJ, D5_HIDDEN, 1, stream);
            d5_dyn_conv_batch_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, M_tot), 256, 0, stream>>>(
                df->b_conv_out, df->b_norm, L.attn_conv_base, df->b_delta_w, M_tot, D5_HIDDEN, D5_CONV_G, 16, 0);
            d5_launch_qkv_fp8_f32(df->b_conv_out, L.q_proj, L.k_proj, L.v_proj, df->b_q, df->b_k, df->b_v, M_tot, stream);
        }
        d5_head_rmsnorm_rope_batch_kernel<<<dim3(D5_Q_HEADS, M_tot), 64, 0, stream>>>(
            df->b_q, L.q_norm, df->d_b_state, M_tot, D5_Q_HEADS, L.rope_theta);
        d5_head_rmsnorm_rope_batch_kernel<<<dim3(D5_KV_HEADS, M_tot), 64, 0, stream>>>(
            df->b_k, L.k_norm, df->d_b_state, M_tot, D5_KV_HEADS, L.rope_theta);

        // r258 (Apache-2.0, chafreaky/spark-plug@4d9ee1bf): batched drafter local KV window cap.
        // Default 512 (set INKLING_D5_BATCH_WINDOW=0 to restore D5_SWA_WIN=2048). Target verification always uses full context.
        static const int batch_swa_win = []() {
            const char* e = getenv("INKLING_D5_BATCH_WINDOW");
            if (!e || !e[0]) return 512;
            int v = atoi(e);
            if (v <= 0) return 0;
            return (v < 64) ? 64 : ((v > D5_SWA_WIN) ? D5_SWA_WIN : v);
        }();
        int win = L.is_global ? 0 : ((batch_swa_win > 0) ? batch_swa_win : D5_SWA_WIN);
        int splits = L.is_global ? g_splits : s_splits;
        if (do_kprof) cudaEventRecord(ev[4], stream);
        if (L.is_global) {
            d5_attn_split_stage1_batch_kernel_impl<true><<<dim3(D5_KV_HEADS, splits, B), 256, 0, stream>>>(
                df->b_q, L.ctx_k, L.ctx_v, df->b_k, df->b_v,
                df->d_b_state, win, splits, L.kv_cap, df->ms_global_cap, 1,
                df->b_part_out, df->b_part_m, df->b_part_l);
        } else {
            d5_attn_split_stage1_batch_kernel_impl<false><<<dim3(D5_KV_HEADS, splits, B), 256, 0, stream>>>(
                df->b_q, L.ctx_k, L.ctx_v, df->b_k, df->b_v,
                df->d_b_state, win, splits, L.kv_cap, df->ms_global_cap, 0,
                df->b_part_out, df->b_part_m, df->b_part_l);
        }
        if (do_kprof) {
            cudaEventRecord(ev[5], stream);
            cudaEventSynchronize(ev[5]);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev[4], ev[5]);
            attn_ms += ms;
        }
        if (df->all_nvfp4) {
            d5_attn_split_stage2_kernel<<<dim3(D5_Q_HEADS, M_tot), D5_HEAD_DIM, 0, stream>>>(
                df->b_part_out, df->b_part_m, df->b_part_l, splits, df->b_attn, df->b_x_h);
            if ((w4a4_attn_mode & 1) && B >= 4 && B <= 8 && M_tot == B * 8 &&
                L.o_fp4.w_fp4 && L.o_fp4.w_scale && L.o_fp4.row_outer &&
                L.o_fp4.N == D5_HIDDEN && L.o_fp4.K == D5_Q_DIM) {
                auto xo = d5_a4_view<4096>(df->b_gate);
                d5_pack_a4_kernel<4096, false, false><<<M_tot, 256, 4096 * sizeof(__half) + 8 * sizeof(float), stream>>>(
                    df->b_x_h, nullptr, nullptr, xo, M_tot);
                if (M_tot <= 48) {
                    d5_launch_a4_tc<32, 1>(xo, L.o_fp4, L.o_fp4, df->b_wo, nullptr, M_tot, stream);
                } else {
                    d5_launch_a4_tc<64, 1>(xo, L.o_fp4, L.o_fp4, df->b_wo, nullptr, M_tot, stream);
                }
            } else {
                d5_launch_nvfp4_bf16(df->b_x_h, L.o_fp4, df->b_wo, M_tot, stream);
            }
        } else {
            d5_attn_split_stage2_kernel<<<dim3(D5_Q_HEADS, M_tot), D5_HEAD_DIM, 0, stream>>>(
                df->b_part_out, df->b_part_m, df->b_part_l, splits, df->b_attn);
            d5_launch_fp8_bf16(df->b_attn, L.o_proj, df->b_wo, M_tot, stream);
        }
        d5_dyn_conv_batch_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, M_tot), 256, 0, stream>>>(
            df->b_conv_out, df->b_wo, L.attn_conv_base, df->b_delta_w, M_tot, D5_HIDDEN, D5_CONV_G, 16, 1);
        dflash_add_bf16_to_f32_kernel<<<(M_tot * D5_HIDDEN + 255) / 256, 256, 0, stream>>>(
            df->b_cur, df->b_conv_out, M_tot * D5_HIDDEN);

        batch_rms_norm_f32_to_bf16_kernel<<<M_tot, 256, 0, stream>>>(
            df->b_cur, L.post_attn_ln, df->b_norm, M_tot, D5_HIDDEN);
        if (df->all_nvfp4) {
            d5_launch_fp8_bf16(df->b_norm, L.mlp_conv_proj_fp8, df->b_delta_w, M_tot, stream);
            d5_dyn_conv_batch_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, M_tot), 256, 0, stream>>>(
                df->b_conv_out, df->b_norm, L.mlp_conv_base, df->b_delta_w, M_tot, D5_HIDDEN, D5_CONV_G, 16, 0, df->b_x_h);
        } else {
            launch_dense_gemm_bf16(df->b_norm, L.mlp_conv_proj, df->b_delta_w, M_tot, D5_CONV_PROJ, D5_HIDDEN, 1, stream);
            d5_dyn_conv_batch_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, M_tot), 256, 0, stream>>>(
                df->b_conv_out, df->b_norm, L.mlp_conv_base, df->b_delta_w, M_tot, D5_HIDDEN, D5_CONV_G, 16, 0,
                df->use_nvfp4 ? df->b_x_h : nullptr);
        }
        static const int w4a4_mlp_mode = []() {
            const char* s = getenv("INKLING_D5_W4A4_MLP");
            if (s && s[0] == '0' && s[1] == '\0') return 0;
            if (s && s[0] == '2' && s[1] == '\0') return 2;
            return 1;
        }();
        auto d5_valid_nv = [](const DFlashNvfp4Linear& w, int n, int k) {
            return w.w_fp4 && w.w_scale && w.row_outer && w.N == n && w.K == k && (n % 64 == 0) && (k % 128 == 0);
        };
        const bool use_a4_mlp = (w4a4_mlp_mode > 0) && df->use_nvfp4 && B >= 4 && B <= 8 && M_tot == B * 8 &&
            d5_valid_nv(L.gate_fp4, 6912, 2304) && d5_valid_nv(L.up_fp4, 6912, 2304) && d5_valid_nv(L.down_fp4, 2304, 6912);
        if (use_a4_mlp) {
            if (w4a4_mlp_mode == 2) {
                if (M_tot <= 48) d5_launch_w4a4_mlp<32, true>(df, L, M_tot, stream);
                else             d5_launch_w4a4_mlp<64, true>(df, L, M_tot, stream);
            } else {
                if (M_tot <= 48) d5_launch_w4a4_mlp<32, false>(df, L, M_tot, stream);
                else             d5_launch_w4a4_mlp<64, false>(df, L, M_tot, stream);
            }
        } else if (df->use_nvfp4) {
            __half* inter_h = reinterpret_cast<__half*>(df->b_gate);
            static const bool mlp32_en = []() {
                const char* ev = getenv("INKLING_D5_BATCH32");
                return !(ev && ev[0] == '0' && ev[1] == '\0');
            }();
            if ((mlp32_en && M_tot > 16) || (d5_mma_enabled() && M_tot >= 16)) {
                d5_launch_nvfp4_bf16(df->b_x_h, L.gate_fp4, df->b_gate, M_tot, stream);
                d5_launch_nvfp4_bf16(df->b_x_h, L.up_fp4, df->b_up, M_tot, stream);
                // Input b_x_h is dead after gate+up; avoids __restrict__ aliasing with b_gate.
                inter_h = df->b_x_h;
                d5_swiglu_bf16_to_fp16_kernel<<<(M_tot * D5_INTER + 255) / 256, 256, 0, stream>>>(
                    df->b_gate, df->b_up, inter_h, M_tot * D5_INTER);
            } else {
                d5_launch_mlp_gate_up_swiglu_nvfp4(df->b_x_h, L.gate_fp4, L.up_fp4, inter_h, M_tot, stream);
            }
            d5_launch_nvfp4_bf16(inter_h, L.down_fp4, df->b_mlp, M_tot, stream);
        } else {
            d5_launch_fp8_bf16(df->b_conv_out, L.gate_proj, df->b_gate, M_tot, stream);
            d5_launch_fp8_bf16(df->b_conv_out, L.up_proj, df->b_up, M_tot, stream);
            dflash_swiglu_bf16_kernel<<<(M_tot * D5_INTER + 255) / 256, 256, 0, stream>>>(
                df->b_gate, df->b_up, df->b_gate, M_tot * D5_INTER);
            d5_launch_fp8_bf16(df->b_gate, L.down_proj, df->b_mlp, M_tot, stream);
        }
        d5_dyn_conv_batch_bf16_kernel<<<dim3((D5_HIDDEN + 255) / 256, M_tot), 256, 0, stream>>>(
            df->b_conv_out, df->b_mlp, L.mlp_conv_base, df->b_delta_w, M_tot, D5_HIDDEN, D5_CONV_G, 16, 1);
        dflash_add_bf16_to_f32_kernel<<<(M_tot * D5_HIDDEN + 255) / 256, 256, 0, stream>>>(
            df->b_cur, df->b_conv_out, M_tot * D5_HIDDEN);
    }

    batch_rms_norm_f32_to_bf16_kernel<<<M_tot, 256, 0, stream>>>(
        df->b_cur, df->final_norm, df->b_norm, M_tot, D5_HIDDEN);
    d5_gather_draft_hidden_batch_kernel<<<dim3((D5_HIDDEN + 255) / 256, MD_tot), 256, 0, stream>>>(
        df->b_norm, df->b_h_draft, df->use_nvfp4 ? df->b_h_draft_h : nullptr, B, draft_pos);
    if (do_kprof) cudaEventRecord(ev[1], stream);

    if (df->use_nvfp4) {
        static std::atomic<int> btile_a{-1};
        int btile = btile_a.load(std::memory_order_relaxed);
        if (btile < 0) {
            const char* ev = getenv("INKLING_D5_HEAD_BTILE");
            btile = (ev && ev[0] == '2' && ev[1] == '\0') ? 2 : 4;
            btile_a.store(btile, std::memory_order_relaxed);
        }
        if (d5_head_mma_enabled() && B >= 2) {
            static const bool head_mt4 = []() {
                const char* ev = getenv("INKLING_D5_HEAD_MT4");
                return !(ev && ev[0] == '0' && ev[1] == '\0');
            }();
            static const int head_w4a4_mode = []() {
                const char* ev = getenv("INKLING_D5_HEAD_W4A4");
                if (ev && ev[0] == '0' && ev[1] == '\0') return 0;
                if (ev && ev[0] == '2' && ev[1] == '\0') return 2;
                return 1;
            }();
            if (head_w4a4_mode > 0 && MD_tot > 0 && MD_tot <= 64 && D5_HIDDEN == 2304) {
                D5A4 hx = {};
                if (head_w4a4_mode == 1) {
                    hx = d5_a4_view<2304>(df->b_wo);
                    d5_pack_a4_kernel<2304, false, false><<<MD_tot, 256, 2304 * sizeof(__half) + 8 * sizeof(float), stream>>>(
                        df->b_h_draft_h, nullptr, nullptr, hx, MD_tot);
                }
                auto launch_h = [&](auto mt_tag) {
                    constexpr int MT_ = decltype(mt_tag)::value;
                    if (head_w4a4_mode == 1) {
                        d5_hot_vocab_fast_stage1_kernel<MT_, true><<<D5_TOPK_CHUNKS, 128, 0, stream>>>(
                            hx.q, hx.s, hx.outer, MD_tot,
                            df->hot_fp4, df->hot_fp4_scale, df->hot_fp4_outer, df->hot_to_vocab,
                            df->hot_vocab_n, df->b_topk_s1_vals, df->b_topk_s1_ids);
                    } else {
                        d5_hot_vocab_fast_stage1_kernel<MT_, false><<<D5_TOPK_CHUNKS, 128, 0, stream>>>(
                            df->b_h_draft_h, nullptr, nullptr, MD_tot,
                            df->hot_fp4, df->hot_fp4_scale, df->hot_fp4_outer, df->hot_to_vocab,
                            df->hot_vocab_n, df->b_topk_s1_vals, df->b_topk_s1_ids);
                    }
                };
                if (MD_tot <= 16) launch_h(std::integral_constant<int, 1>{});
                else if (MD_tot <= 32) launch_h(std::integral_constant<int, 2>{});
                else launch_h(std::integral_constant<int, 4>{});
            } else if (head_mt4 && MD_tot > 32 && MD_tot <= 64) {
                d5_hot_vocab_nvfp4_mma_stage1_kernel<4><<<D5_TOPK_CHUNKS, 128, 0, stream>>>(
                    df->b_h_draft_h, MD_tot,
                    df->hot_fp4, df->hot_fp4_scale, df->hot_fp4_outer, df->hot_to_vocab,
                    df->hot_vocab_n, D5_HIDDEN,
                    df->b_topk_s1_vals,
                    df->b_topk_s1_ids);
            } else {
                for (int m0 = 0; m0 < MD_tot; m0 += 32) {
                    int ch_m = (MD_tot - m0 < 32) ? (MD_tot - m0) : 32;
                    if (ch_m <= 16) {
                        d5_hot_vocab_nvfp4_mma_stage1_kernel<1><<<D5_TOPK_CHUNKS, 128, 0, stream>>>(
                            df->b_h_draft_h + (size_t)m0 * D5_HIDDEN, ch_m,
                            df->hot_fp4, df->hot_fp4_scale, df->hot_fp4_outer, df->hot_to_vocab,
                            df->hot_vocab_n, D5_HIDDEN,
                            df->b_topk_s1_vals + (size_t)m0 * D5_TOPK_CHUNKS * D5_SEL_TOPK,
                            df->b_topk_s1_ids + (size_t)m0 * D5_TOPK_CHUNKS * D5_SEL_TOPK);
                    } else {
                        d5_hot_vocab_nvfp4_mma_stage1_kernel<2><<<D5_TOPK_CHUNKS, 128, 0, stream>>>(
                            df->b_h_draft_h + (size_t)m0 * D5_HIDDEN, ch_m,
                            df->hot_fp4, df->hot_fp4_scale, df->hot_fp4_outer, df->hot_to_vocab,
                            df->hot_vocab_n, D5_HIDDEN,
                            df->b_topk_s1_vals + (size_t)m0 * D5_TOPK_CHUNKS * D5_SEL_TOPK,
                            df->b_topk_s1_ids + (size_t)m0 * D5_TOPK_CHUNKS * D5_SEL_TOPK);
                    }
                }
            }
        } else if (btile == 4 && B >= 3) {
            for (int b0 = 0; b0 < B; b0 += 4) {
                int ch = (B - b0 < 4) ? (B - b0) : 4;
                d5_hot_vocab_nvfp4_topk16_batch_stage1_kernel<4><<<D5_TOPK_CHUNKS, 256, 0, stream>>>(
                    df->b_h_draft_h + (size_t)b0 * D5_DRAFT_POS * D5_HIDDEN, ch,
                    df->hot_fp4, df->hot_fp4_scale, df->hot_fp4_outer, df->hot_to_vocab,
                    df->hot_vocab_n, D5_HIDDEN,
                    df->b_topk_s1_vals + (size_t)b0 * D5_DRAFT_POS * D5_TOPK_CHUNKS * D5_SEL_TOPK,
                    df->b_topk_s1_ids + (size_t)b0 * D5_DRAFT_POS * D5_TOPK_CHUNKS * D5_SEL_TOPK);
            }
        } else {
            for (int b0 = 0; b0 < B; b0 += 2) {
                int ch = (B - b0 < 2) ? (B - b0) : 2;
                d5_hot_vocab_nvfp4_topk16_batch_stage1_kernel<2><<<D5_TOPK_CHUNKS, 256, 0, stream>>>(
                    df->b_h_draft_h + (size_t)b0 * D5_DRAFT_POS * D5_HIDDEN, ch,
                    df->hot_fp4, df->hot_fp4_scale, df->hot_fp4_outer, df->hot_to_vocab,
                    df->hot_vocab_n, D5_HIDDEN,
                    df->b_topk_s1_vals + (size_t)b0 * D5_DRAFT_POS * D5_TOPK_CHUNKS * D5_SEL_TOPK,
                    df->b_topk_s1_ids + (size_t)b0 * D5_DRAFT_POS * D5_TOPK_CHUNKS * D5_SEL_TOPK);
            }
        }
    } else {
        for (int b0 = 0; b0 < B; ++b0) {
            d5_hot_vocab_fp8_topk16_stage1_kernel<<<D5_TOPK_CHUNKS, 256, 0, stream>>>(
                df->b_h_draft + (size_t)b0 * D5_DRAFT_POS * D5_HIDDEN,
                df->hot_fp8, df->hot_scale, df->hot_to_vocab,
                df->hot_vocab_n, D5_HIDDEN,
                df->b_topk_s1_vals + (size_t)b0 * D5_DRAFT_POS * D5_TOPK_CHUNKS * D5_SEL_TOPK,
                df->b_topk_s1_ids + (size_t)b0 * D5_DRAFT_POS * D5_TOPK_CHUNKS * D5_SEL_TOPK);
        }
    }

    if (df->batch_recent_enabled && df->b_recent_vals && df->d_b_recent_ids && df->d_b_recent_n && df->target_unembed_bf16) {
        d5_recent_vocab_bf16_score_batch_kernel<<<dim3((D5_RECENT_CAP + 7) / 8, B), 256, 0, stream>>>(
            df->b_h_draft, df->target_unembed_bf16,
            df->d_b_recent_ids, df->d_b_recent_n, df->d_b_state,
            draft_pos, DFlashDrafterGpu::MAX_BATCH_SEQS, df->b_recent_vals);
        d5_topk16_stage2_batch_kernel<<<MD_tot, 256, 0, stream>>>(
            df->b_topk_vals, df->b_topk_ids,
            df->b_topk_s1_vals, df->b_topk_s1_ids, D5_TOPK_CHUNKS * D5_SEL_TOPK,
            df->b_recent_vals, df->d_b_recent_ids, df->d_b_recent_n,
            df->d_b_state, draft_pos, DFlashDrafterGpu::MAX_BATCH_SEQS);
    } else {
        d5_topk16_stage2_kernel<<<MD_tot, 256, 0, stream>>>(
            df->b_topk_vals, df->b_topk_ids,
            df->b_topk_s1_vals, df->b_topk_s1_ids, D5_TOPK_CHUNKS * D5_SEL_TOPK);
    }
    if (do_kprof) cudaEventRecord(ev[2], stream);
    launch_dense_gemm_bf16(df->b_h_draft, df->v5_sel_hidden_proj, df->b_h_proj, MD_tot, D5_SEL_RANK, D5_HIDDEN, 1, stream);
    d5_select_step_f32_batch_kernel<<<B, 256, 0, stream>>>(
        df->d_b_out, df->b_topk_ids, df->b_topk_vals, df->b_h_proj,
        df->v5_sel_pred_cb, df->v5_sel_succ_cb, df->v5_softcap, df->d_b_state, draft_pos, D_FULL_VOCAB, d5_sel_scale());
    if (do_kprof) {
        cudaEventRecord(ev[3], stream);
        cudaEventSynchronize(ev[3]);
        float body_ms = 0.0f, head_ms = 0.0f, sel_ms = 0.0f;
        cudaEventElapsedTime(&body_ms, ev[0], ev[1]);
        cudaEventElapsedTime(&head_ms, ev[1], ev[2]);
        cudaEventElapsedTime(&sel_ms, ev[2], ev[3]);
        fprintf(stderr, "[MSDKPROF] B=%d g_sp=%d s_sp=%d body=%.2fms (attn_s1=%.2fms) head=%.2fms sel=%.2fms total=%.2fms\n",
                B, g_splits, s_splits, body_ms, attn_ms, head_ms, sel_ms, body_ms + head_ms + sel_ms);
        for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
    }
}

int dflash_draft_block8_batch_seq(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* target_embed,
    const __nv_bfloat16* target_embed_norm,
    int B,
    const int32_t* seq_slots_host,
    const int32_t* anchor_toks_host,
    const int32_t* anchor_pos_host,
    int32_t* out_drafts8_host,
    float* out_pos_probs_host,
    float* out_pos_margins_host,
    float* out_mean_margins_host,
    cudaStream_t stream
) {
    if (!df || !df->loaded || !df->is_v5 || !out_drafts8_host) return -1;
    if (B <= 0 || B > df->max_seqs || B > DFlashDrafterGpu::MAX_BATCH_SEQS) return -1;
    // R225/Astra P2#9: Reject active stream capture before any allocation, H2D, or sync.
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_st);
    if (cap_err != cudaSuccess) return static_cast<int>(cap_err);
    if (cap_st != cudaStreamCaptureStatusNone) return -5;
    if (!d5_batch_ensure_scratch(df)) return -2;

    int max_pos = 0;
    for (int b = 0; b < B; ++b) {
        int slot = seq_slots_host[b];
        int atok = anchor_toks_host[b];
        int apos = anchor_pos_host[b];
        if (slot < 0 || slot >= df->max_seqs || atok < 0 || atok >= D_FULL_VOCAB || apos < 0 || apos >= df->ms_global_cap) {
            return -2;
        }
        for (int b2 = b + 1; b2 < B; ++b2) {
            if (seq_slots_host[b2] == slot) return -3;
        }
        df->h_b_state[b].anchor_tok = atok;
        df->h_b_state[b].anchor_pos = apos;
        df->h_b_state[b].seq_slot = slot;
        df->h_b_state[b].ms_mode = 1;
        if (apos > max_pos) max_pos = apos;
    }

    cudaError_t h2d = cudaMemcpyAsync(df->d_b_state, df->h_b_state, (size_t)B * sizeof(D5DraftDynState), cudaMemcpyHostToDevice, stream);
    if (h2d != cudaSuccess) return static_cast<int>(h2d);

    int g_splits = (max_pos <= 1024) ? 4 : ((max_pos <= 8192) ? 8 : 16);
    int s_splits = (max_pos <= 256) ? 2 : 4;
    int bucket = (max_pos <= 256) ? 0 : ((max_pos <= 1024) ? 1 : ((max_pos <= 8192) ? 2 : 3));

    cudaError_t run_err = cudaSuccess;
    static const int s_d5_kprof_mode = []() {
        const char* e = getenv("INKLING_MS_KERNEL_PROF");
        if (e && e[0] == '2' && e[1] == '\0') return 2;
        if (e && e[0] == '1' && e[1] == '\0') return 1;
        return 0;
    }();
    static std::atomic<int> s_d5_kprof_cnt{0};
    if (((s_d5_kprof_mode == 1 && B == 4 && max_pos >= 8192) ||
         (s_d5_kprof_mode == 2 && B == 8)) &&
        s_d5_kprof_cnt.fetch_add(1) < 3) {
        d5_emit_draft_batch_graph_body(df, target_embed, target_embed_norm, B, g_splits, s_splits, stream, true);
        run_err = cudaPeekAtLastError();
    } else {
        int draft_pos = d5_head_trim_k_for_batch(df, B);
        D5GraphEntry& ge = df->b_graphs[B - 1][bucket];
        if (ge.valid && ge.target_embed == target_embed && ge.target_embed_norm == target_embed_norm &&
            ge.g_splits == g_splits && ge.s_splits == s_splits && ge.draft_pos == draft_pos) {
            run_err = cudaGraphLaunch(ge.exec, stream);
        } else {
            if (ge.valid && ge.exec) {
                cudaGraphExecDestroy(ge.exec);
                ge.exec = nullptr;
                ge.valid = false;
            }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                d5_emit_draft_batch_graph_body(df, target_embed, target_embed_norm, B, g_splits, s_splits, stream);
                if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                        cudaGraphDestroy(graph);
                        ge.valid = true; ge.exec = exec;
                        ge.target_embed = target_embed; ge.target_embed_norm = target_embed_norm;
                        ge.g_splits = g_splits; ge.s_splits = s_splits; ge.draft_pos = draft_pos;
                        run_err = cudaGraphLaunch(ge.exec, stream);
                    } else {
                        cudaGraphDestroy(graph);
                        cudaGetLastError();
                        d5_emit_draft_batch_graph_body(df, target_embed, target_embed_norm, B, g_splits, s_splits, stream);
                        run_err = cudaPeekAtLastError();
                    }
                } else {
                    if (graph) cudaGraphDestroy(graph);
                    cudaGetLastError();
                    d5_emit_draft_batch_graph_body(df, target_embed, target_embed_norm, B, g_splits, s_splits, stream);
                    run_err = cudaPeekAtLastError();
                }
            } else {
                cudaGetLastError();
                d5_emit_draft_batch_graph_body(df, target_embed, target_embed_norm, B, g_splits, s_splits, stream);
                run_err = cudaPeekAtLastError();
            }
        }
    }
    if (run_err != cudaSuccess) return static_cast<int>(run_err);

    cudaError_t cpy = cudaMemcpyAsync(df->h_b_out, df->d_b_out, (size_t)B * sizeof(D5DraftOutput), cudaMemcpyDeviceToHost, stream);
    cudaError_t sync_err = (cpy == cudaSuccess) ? cudaStreamSynchronize(stream) : cpy;
    if (sync_err != cudaSuccess) return static_cast<int>(sync_err);

    for (int b = 0; b < B; ++b) {
        const D5DraftOutput& o = df->h_b_out[b];
        if (o.tokens[0] != anchor_toks_host[b]) return -4;
        for (int i = 0; i < D_BLOCK; ++i) {
            if (o.tokens[i] < 0 || o.tokens[i] >= D_FULL_VOCAB) return -4;
        }
        memcpy(out_drafts8_host + (size_t)b * D_BLOCK, o.tokens, D_BLOCK * sizeof(int32_t));
        if (out_pos_probs_host) memcpy(out_pos_probs_host + (size_t)b * D5_DRAFT_POS, o.pos_probs, D5_DRAFT_POS * sizeof(float));
        if (out_pos_margins_host) memcpy(out_pos_margins_host + (size_t)b * D5_DRAFT_POS, o.pos_margins, D5_DRAFT_POS * sizeof(float));
        if (out_mean_margins_host) out_mean_margins_host[b] = o.mean_margin;
    }
    return 0;
}

int dflash_draft_block8(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* target_embed,
    const __nv_bfloat16* target_embed_norm,
    int anchor_tok,
    int anchor_pos,
    int last_f_rnn_idx,
    int32_t* out_draft_host,
    cudaStream_t stream
) {
    return dflash_draft_block8_conf(df, target_embed, target_embed_norm, anchor_tok, anchor_pos, last_f_rnn_idx, out_draft_host, nullptr, stream);
}

// R16: Draft a dynamic best-first Markov tree (B <= max_nodes <= 16) reusing the exact same
// CUDA-graphed 5-layer transformer + fused Top-16 + v5_h_proj body!
// Returns chosen SpecDec++ prefix node_count in [1..max_nodes], or negative on error.
int dflash_draft_tree_v5(
    DFlashDrafterGpu* df,
    int anchor_tok,
    int anchor_pos,
    int max_nodes,
    D5TreeDraftOutput* out_host,
    cudaStream_t stream
) {
    if (!df || !df->loaded || !df->is_v5 || !out_host) return -1;
    int cap = max_nodes;
    if (cap < 1) cap = 1;
    if (cap > D5_TREE_MAX_NODES) cap = D5_TREE_MAX_NODES;

    // Looped-DFlash2 / block_size=16 path: 2-pass DLOOP + tree stitch (Pass-0 backup + Pass-1 tip).
    if (df->block_size != D_BLOCK || df->has_loop_ctrl) {
        const __nv_bfloat16* t_emb_l = df->last_target_embed;
        const __nv_bfloat16* t_emb_norm_l = df->last_target_embed_norm;
        if (!t_emb_l || !t_emb_norm_l) return -2;
        int lp = d5_run_looped_dloop_passes(df, t_emb_l, t_emb_norm_l, anchor_tok, anchor_pos, 0, 0, stream);
        if (lp < 0) {
            df->last_conf_valid = false;
            return lp;
        }
        if (!df->d_v5_tree_out && cudaMalloc(&df->d_v5_tree_out, sizeof(D5TreeDraftOutput)) != cudaSuccess) {
            df->last_conf_valid = false;
            return -10;
        }
        if (!df->h_v5_tree_out && cudaMallocHost(&df->h_v5_tree_out, sizeof(D5TreeDraftOutput)) != cudaSuccess) {
            df->last_conf_valid = false;
            return -11;
        }
        d5_build_ddtree_dloop_kernel<<<1, 256, 0, stream>>>(
            df->d_v5_tree_out,
            df->d_loop_p0_topk_ids, df->d_loop_p0_topk_vals, df->d_loop_p0_h_proj,
            (lp > 0) ? df->d_loop_p1_topk_ids : nullptr,
            (lp > 0) ? df->d_loop_p1_topk_vals : nullptr,
            (lp > 0) ? df->d_loop_p1_h_proj : nullptr,
            (lp > 0) ? df->d_loop_pfx_ids : nullptr,
            (lp > 0) ? df->d_loop_p0_probs : nullptr,
            lp, df->draft_pos,
            df->v5_sel_pred_cb, df->v5_sel_succ_cb,
            df->v5_softcap, df->d_v5_state, cap, D_FULL_VOCAB, d5_ddtree_temp(), d5_sel_scale());
        cudaError_t cpy_l = cudaMemcpyAsync(df->h_v5_tree_out, df->d_v5_tree_out, sizeof(D5TreeDraftOutput), cudaMemcpyDeviceToHost, stream);
        cudaError_t sync_l = (cpy_l == cudaSuccess) ? cudaStreamSynchronize(stream) : cpy_l;
        if (sync_l != cudaSuccess) {
            df->last_conf_valid = false;
            return -100 - static_cast<int>(sync_l);
        }
        memcpy(out_host, df->h_v5_tree_out, sizeof(D5TreeDraftOutput));
        if (out_host->node_count < 1 || out_host->node_count > cap ||
            out_host->tokens[0] != anchor_tok ||
            out_host->parent[0] != -1 || out_host->depth[0] != 0 || out_host->anc_mask[0] != 1) {
            df->last_conf_valid = false;
            return -4;
        }
        return out_host->node_count;
    }

    // Update dynamic state (anchor_tok, anchor_pos, seq_slot=0, ms_mode=0) before graph launch (zero re-capture!).
    df->h_v5_state->anchor_tok = anchor_tok;
    df->h_v5_state->anchor_pos = anchor_pos;
    df->h_v5_state->seq_slot = 0;
    df->h_v5_state->ms_mode = 0;
    cudaError_t st_err = cudaMemcpyAsync(df->d_v5_state, df->h_v5_state, sizeof(D5DraftDynState), cudaMemcpyHostToDevice, stream);
    if (st_err != cudaSuccess) {
        df->last_conf_valid = false;
        return -100 - static_cast<int>(st_err);
    }

    int g_splits = (anchor_pos <= 1024) ? 4 : ((anchor_pos <= 8192) ? 8 : 16);
    int s_splits = (anchor_pos <= 256) ? 2 : 4;
    int bucket = (anchor_pos <= 256) ? 0 : ((anchor_pos <= 1024) ? 1 : ((anchor_pos <= 8192) ? 2 : 3));

    const __nv_bfloat16* t_emb = df->last_target_embed;
    const __nv_bfloat16* t_emb_norm = df->last_target_embed_norm;
    if (!t_emb || !t_emb_norm) {
        for (int b = 0; b < D5_GRAPH_BUCKETS; ++b) {
            if (df->v5_graphs[b].valid && df->v5_graphs[b].target_embed && df->v5_graphs[b].target_embed_norm) {
                t_emb = df->v5_graphs[b].target_embed;
                t_emb_norm = df->v5_graphs[b].target_embed_norm;
                break;
            }
        }
    }

    D5GraphEntry& ge = df->v5_graphs[bucket];
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap_st);

    if (cap_st == cudaStreamCaptureStatusNone &&
        ge.valid &&
        ge.g_splits == g_splits &&
        ge.s_splits == s_splits &&
        (!t_emb || (ge.target_embed == t_emb && ge.target_embed_norm == t_emb_norm))) {
        cudaError_t launch_err = cudaGraphLaunch(ge.exec, stream);
        if (launch_err != cudaSuccess) {
            df->last_conf_valid = false;
            return -100 - static_cast<int>(launch_err);
        }
    } else {
        if (!t_emb || !t_emb_norm) return -2;
        if (cap_st == cudaStreamCaptureStatusNone) {
            if (ge.valid && ge.exec) {
                cudaGraphExecDestroy(ge.exec);
                ge.exec = nullptr;
                ge.valid = false;
            }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cudaError_t begin_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            if (begin_err == cudaSuccess) {
                d5_emit_draft_graph_body(df, t_emb, t_emb_norm, g_splits, s_splits, stream);
                cudaError_t cap_err = cudaStreamEndCapture(stream, &graph);
                if (cap_err == cudaSuccess && graph != nullptr) {
                    cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                    if (inst_err == cudaSuccess && exec != nullptr) {
                        ge.valid = true;
                        ge.exec = exec;
                        ge.target_embed = t_emb;
                        ge.target_embed_norm = t_emb_norm;
                        ge.g_splits = g_splits;
                        ge.s_splits = s_splits;
                        cudaError_t launch_err = cudaGraphLaunch(ge.exec, stream);
                        if (launch_err != cudaSuccess) {
                            df->last_conf_valid = false;
                            return -100 - static_cast<int>(launch_err);
                        }
                    } else {
                        cudaGetLastError();
                        d5_emit_draft_graph_body(df, t_emb, t_emb_norm, g_splits, s_splits, stream);
                    }
                } else {
                    if (graph) cudaGraphDestroy(graph);
                    cudaGetLastError();
                    d5_emit_draft_graph_body(df, t_emb, t_emb_norm, g_splits, s_splits, stream);
                }
            } else {
                cudaGetLastError();
                d5_emit_draft_graph_body(df, t_emb, t_emb_norm, g_splits, s_splits, stream);
            }
        } else {
            d5_emit_draft_graph_body(df, t_emb, t_emb_norm, g_splits, s_splits, stream);
        }
    }

    if (!df->d_v5_tree_out && cudaMalloc(&df->d_v5_tree_out, sizeof(D5TreeDraftOutput)) != cudaSuccess) {
        df->last_conf_valid = false;
        return -10;
    }
    if (!df->h_v5_tree_out && cudaMallocHost(&df->h_v5_tree_out, sizeof(D5TreeDraftOutput)) != cudaSuccess) {
        df->last_conf_valid = false;
        return -11;
    }

    // Build best-first DDTree immediately in the same stream using (v5_topk_ids, v5_topk_vals, v5_h_proj)
    d5_build_ddtree_dyn_kernel<<<1, 256, 0, stream>>>(
        df->d_v5_tree_out,
        df->v5_topk_ids, df->v5_topk_vals,
        df->v5_h_proj, df->v5_sel_pred_cb, df->v5_sel_succ_cb,
        df->v5_softcap, df->d_v5_state, cap, D_FULL_VOCAB, d5_ddtree_temp(), d5_sel_scale(),
        d5_litetree_v2_enabled(), d5_litetree_branch_thr(), d5_litetree_conf_pow(),
        d5_litetree_t0(), d5_litetree_alpha());
    cudaError_t build_err = cudaGetLastError();
    if (build_err != cudaSuccess) {
        df->last_conf_valid = false;
        return -100 - static_cast<int>(build_err);
    }

    cudaError_t cpy_err = cudaMemcpyAsync(df->h_v5_tree_out, df->d_v5_tree_out, sizeof(D5TreeDraftOutput), cudaMemcpyDeviceToHost, stream);
    cudaError_t sync_err = (cpy_err == cudaSuccess) ? cudaStreamSynchronize(stream) : cpy_err;
    if (sync_err != cudaSuccess) {
        fprintf(stderr, "[DFLASH2-V5] ERROR: tree draft sync/copy failed: %s\n", cudaGetErrorString(sync_err));
        df->last_conf_valid = false;
        return -100 - static_cast<int>(sync_err);
    }
    memcpy(out_host, df->h_v5_tree_out, sizeof(D5TreeDraftOutput));
    if (out_host->node_count < 1 || out_host->node_count > cap ||
        out_host->tokens[0] != anchor_tok ||
        out_host->parent[0] != -1 || out_host->depth[0] != 0 || out_host->anc_mask[0] != 1) {
        df->last_conf_valid = false;
        return -4;
    }
    return out_host->node_count;
}

int dflash_draft_tree_v5_ex(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* target_embed,
    const __nv_bfloat16* target_embed_norm,
    int anchor_tok,
    int anchor_pos,
    int max_nodes,
    D5TreeDraftOutput* out_host,
    cudaStream_t stream
) {
    if (!df || !df->loaded || !df->is_v5 || !target_embed || !target_embed_norm || !out_host) return -1;
    df->last_target_embed = target_embed;
    df->last_target_embed_norm = target_embed_norm;
    return dflash_draft_tree_v5(df, anchor_tok, anchor_pos, max_nodes, out_host, stream);
}

// R246b: Update request-local recent-256 cold vocab from accepted/prompt history tail.
// Walks backwards so the most recent distinct tokens outside hot_to_vocab fill [0..n).
int dflash_set_recent_vocab(DFlashDrafterGpu* df, const int32_t* tokens_host, int count, cudaStream_t stream) {
    if (!df || !df->loaded || !df->recent_vocab_enabled) return 0;
    if (!df->hot_vocab_mask || !df->h_recent_ids || !df->d_recent_ids || !df->h_recent_n || !df->d_recent_n) return 0;
    int out_n = 0;
    int32_t buf[D5_RECENT_CAP];
    for (int i = 0; i < D5_RECENT_CAP; ++i) buf[i] = INT32_MAX;
    if (tokens_host && count > 0) {
        int lim = (count > 2048) ? (count - 2048) : 0;
        uint8_t* seen = df->recent_seen_mask;
        if (seen) {
            for (int idx = count - 1; idx >= lim && out_n < D5_RECENT_CAP; --idx) {
                int32_t t = tokens_host[idx];
                if (t < 0 || t >= D_FULL_VOCAB) continue;
                if (df->hot_vocab_mask[t] || seen[t]) continue;
                seen[t] = 1u;
                buf[out_n++] = t;
            }
            for (int i = 0; i < out_n; ++i) seen[buf[i]] = 0u;
        } else {
            for (int idx = count - 1; idx >= lim && out_n < D5_RECENT_CAP; --idx) {
                int32_t t = tokens_host[idx];
                if (t < 0 || t >= D_FULL_VOCAB) continue;
                if (df->hot_vocab_mask[t]) continue;
                bool dup = false;
                for (int j = 0; j < out_n; ++j) {
                    if (buf[j] == t) { dup = true; break; }
                }
                if (!dup) buf[out_n++] = t;
            }
        }
    }
    bool changed = (out_n != df->last_recent_n);
    if (!changed) {
        for (int i = 0; i < out_n; ++i) {
            if (buf[i] != df->last_recent_ids[i]) { changed = true; break; }
        }
    }
    if (!changed) return out_n;
    memcpy(df->h_recent_ids, buf, D5_RECENT_CAP * sizeof(int32_t));
    cudaError_t e1 = cudaMemcpyAsync(df->d_recent_ids, df->h_recent_ids, D5_RECENT_CAP * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (e1 != cudaSuccess) {
        (void)cudaMemsetAsync(df->d_recent_n, 0, sizeof(int32_t), stream);
        df->last_recent_n = -1;
        return -1;
    }
    *df->h_recent_n = out_n;
    cudaError_t e2 = cudaMemcpyAsync(df->d_recent_n, df->h_recent_n, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (e2 != cudaSuccess) {
        (void)cudaMemsetAsync(df->d_recent_n, 0, sizeof(int32_t), stream);
        df->last_recent_n = -1;
        return -1;
    }
    memcpy(df->last_recent_ids, buf, D5_RECENT_CAP * sizeof(int32_t));
    df->last_recent_n = out_n;
    return out_n;
}

// r258 (Apache-2.0, chafreaky/spark-plug@4d9ee1bf): per-slot batched recent-256 cold vocab setter.
// Walks backwards so the most recent distinct cold tokens fill [0..out_n) for `seq_slot`.
int dflash_set_recent_vocab_slot(DFlashDrafterGpu* df, int seq_slot, const int32_t* tokens_host, int count, cudaStream_t stream) {
    if (!df || !df->loaded || !df->batch_recent_enabled) return 0;
    if (seq_slot < 0 || seq_slot >= DFlashDrafterGpu::MAX_BATCH_SEQS) return 0;
    if (!d5_batch_ensure_scratch(df)) return 0;
    if (!df->hot_vocab_mask || !df->h_b_recent_ids || !df->d_b_recent_ids || !df->h_b_recent_n || !df->d_b_recent_n) return 0;
    int out_n = 0;
    int32_t buf[D5_RECENT_CAP];
    for (int i = 0; i < D5_RECENT_CAP; ++i) buf[i] = INT32_MAX;
    if (tokens_host && count > 0) {
        int lim = (count > 2048) ? (count - 2048) : 0;
        uint8_t* seen = df->recent_seen_mask;
        if (seen) {
            for (int idx = count - 1; idx >= lim && out_n < D5_RECENT_CAP; --idx) {
                int32_t t = tokens_host[idx];
                if (t < 0 || t >= D_FULL_VOCAB) continue;
                if (df->hot_vocab_mask[t] || seen[t]) continue;
                seen[t] = 1u;
                buf[out_n++] = t;
            }
            for (int i = 0; i < out_n; ++i) seen[buf[i]] = 0u;
        } else {
            for (int idx = count - 1; idx >= lim && out_n < D5_RECENT_CAP; --idx) {
                int32_t t = tokens_host[idx];
                if (t < 0 || t >= D_FULL_VOCAB) continue;
                if (df->hot_vocab_mask[t]) continue;
                bool dup = false;
                for (int j = 0; j < out_n; ++j) {
                    if (buf[j] == t) { dup = true; break; }
                }
                if (!dup) buf[out_n++] = t;
            }
        }
    }
    bool changed = (out_n != df->last_b_recent_n[seq_slot]);
    if (!changed) {
        for (int i = 0; i < out_n; ++i) {
            if (buf[i] != df->last_b_recent_ids[seq_slot][i]) { changed = true; break; }
        }
    }
    if (!changed) return out_n;
    int32_t* h_dst = df->h_b_recent_ids + (size_t)seq_slot * D5_RECENT_CAP;
    int32_t* d_dst = df->d_b_recent_ids + (size_t)seq_slot * D5_RECENT_CAP;
    memcpy(h_dst, buf, D5_RECENT_CAP * sizeof(int32_t));
    cudaError_t e1 = cudaMemcpyAsync(d_dst, h_dst, D5_RECENT_CAP * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (e1 != cudaSuccess) {
        (void)cudaMemsetAsync(df->d_b_recent_n + seq_slot, 0, sizeof(int32_t), stream);
        df->last_b_recent_n[seq_slot] = -1;
        return -1;
    }
    df->h_b_recent_n[seq_slot] = out_n;
    cudaError_t e2 = cudaMemcpyAsync(df->d_b_recent_n + seq_slot, df->h_b_recent_n + seq_slot, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (e2 != cudaSuccess) {
        (void)cudaMemsetAsync(df->d_b_recent_n + seq_slot, 0, sizeof(int32_t), stream);
        df->last_b_recent_n[seq_slot] = -1;
        return -1;
    }
    memcpy(df->last_b_recent_ids[seq_slot], buf, D5_RECENT_CAP * sizeof(int32_t));
    df->last_b_recent_n[seq_slot] = out_n;
    return out_n;
}

// R15A: Copy cached per-position Top-16 softmax probabilities from the last v5 draft step (zero sync!).
// Returns the number of probabilities written (7 for v5 after a draft, 0 otherwise).
int dflash_last_draft_confidences(const DFlashDrafterGpu* df, float* out_probs, int max_n) {
    if (!df || !df->last_conf_valid || !out_probs || max_n <= 0) return 0;
    int n = (max_n < D5_DRAFT_POS) ? max_n : D5_DRAFT_POS;
    memcpy(out_probs, df->last_pos_probs, (size_t)n * sizeof(float));
    return n;
}

// R15A: Copy cached per-position (top1 - top2) margins from the last v5 draft step (zero sync!).
// Returns the number of margins written (7 for v5 after a draft, 0 otherwise).
int dflash_last_draft_margins(const DFlashDrafterGpu* df, float* out_margins, int max_n) {
    if (!df || !df->last_conf_valid || !out_margins || max_n <= 0) return 0;
    int n = (max_n < D5_DRAFT_POS) ? max_n : D5_DRAFT_POS;
    memcpy(out_margins, df->last_pos_margins, (size_t)n * sizeof(float));
    return n;
}

} // namespace inkling

extern "C" int inkling_dflash_last_draft_confidences(void* h, float* out_probs, int max_n) {
    return inkling::dflash_last_draft_confidences(static_cast<const inkling::DFlashDrafterGpu*>(h), out_probs, max_n);
}

extern "C" int inkling_dflash_last_draft_margins(void* h, float* out_margins, int max_n) {
    return inkling::dflash_last_draft_margins(static_cast<const inkling::DFlashDrafterGpu*>(h), out_margins, max_n);
}
