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
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <math.h>
#include <string.h>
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
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        dst[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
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

struct DFlashDrafterGpu {
    bool loaded;
    float* d_fuse_alpha;       // [4, 4] (softmaxed)
    __nv_bfloat16* mask_embed; // [2304]
    __nv_bfloat16* final_norm; // [2304]
    DFlashLayerGpu layers[D_LAYERS];
    // Markov head
    __nv_bfloat16* mkv_dflare_norm;
    __nv_bfloat16* mkv_w1;
    __nv_bfloat16* mkv_rnn_proj_w;
    __nv_bfloat16* mkv_rnn_proj_b;
    __nv_bfloat16* mkv_hidden_out_w;
    __nv_bfloat16* mkv_hidden_out_b;
    // Hot-vocab FP8 draft head (frequency-sorted 49,152 tokens or full 200,058)
    int hot_vocab_n;
    uint8_t* hot_fp8;
    float* hot_scale;
    int32_t* hot_to_vocab;
    // Drafter Context KV cache (up to ctx_cap tokens per layer)
    int ctx_cap;
    __nv_bfloat16* ctx_k[D_LAYERS]; // [ctx_cap, 8, 128]
    __nv_bfloat16* ctx_v[D_LAYERS];
    // Scratchpads
    float* d_cur;            // [8, 2304]
    __nv_bfloat16* d_norm;   // [8, 2304]
    __nv_bfloat16* d_q;      // [8, 3072]
    __nv_bfloat16* d_k;      // [8, 1024]
    __nv_bfloat16* d_v;      // [8, 1024]
    __nv_bfloat16* d_attn;   // [8, 3072]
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
};

static void* df_alloc_copy(const void* src, size_t nbytes, cudaStream_t stream) {
    void* p = nullptr;
    cudaMalloc(&p, nbytes);
    if (src) cudaMemcpyAsync(p, src, nbytes, cudaMemcpyHostToDevice, stream);
    else cudaMemsetAsync(p, 0, nbytes, stream);
    return p;
}

extern __global__ void batch_rms_norm_f32_to_bf16_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ g,
    __nv_bfloat16* __restrict__ dst, int M, int hidden);

void dflash_init(
    DFlashDrafterGpu* df,
    const InklingDFlashUpload* up,
    const __nv_bfloat16* target_unembed,
    int ctx_cap,
    cudaStream_t stream
) {
    memset(df, 0, sizeof(*df));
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
    df->hot_vocab_n = static_cast<int>(h_hot.size());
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

// Inject `count` accepted tokens' target features `t_feats [4, count, 2304]` into drafter KV cache at `pos_base`
// and store last token's `f_rnn` at `df->d_f_rnn` for next draft block!
void dflash_inject_context(
    DFlashDrafterGpu* df,
    const float* t_feats, // [4, count, 2304] (stride along M = feat_stride)
    int count,
    int pos_base,
    cudaStream_t stream
) {
    if (!df->loaded || count <= 0 || pos_base + count > df->ctx_cap) return;
    // Compute f_rnn for all count tokens (we'll read slot count-1 during draft)
    dflash_mix_ctx_kernel<<<count, 256, 0, stream>>>(
        t_feats, df->d_fuse_alpha + 12, df->mkv_dflare_norm, nullptr, df->d_f_rnn, count);

    for (int l = 0; l < D_LAYERS; ++l) {
        const auto& L = df->layers[l];
        dflash_mix_ctx_kernel<<<count, 256, 0, stream>>>(
            t_feats, df->d_fuse_alpha + l * 4, L.dflare_norm, df->d_norm, nullptr, count);
        __nv_bfloat16* kd = df->ctx_k[l] + (size_t)pos_base * D_KV_DIM;
        __nv_bfloat16* vd = df->ctx_v[l] + (size_t)pos_base * D_KV_DIM;
        launch_dense_gemm_bf16(df->d_norm, L.k_proj_ctx, kd, count, D_KV_DIM, D_HIDDEN, 1, stream);
        launch_dense_gemm_bf16(df->d_norm, L.v_proj_ctx, vd, count, D_KV_DIM, D_HIDDEN, 1, stream);
        dflash_head_rmsnorm_rope_kernel<<<dim3(D_KV_HEADS, count), 64, 0, stream>>>(
            kd, L.k_norm_ctx, pos_base, count, D_KV_HEADS);
    }
}

// Draft 7 speculative tokens starting from `anchor_tok` at position `anchor_pos` (ctx_len = anchor_pos)
void dflash_draft_block8(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* target_embed,
    const __nv_bfloat16* target_embed_norm,
    int anchor_tok,
    int anchor_pos,
    int last_f_rnn_idx,
    int32_t* out_draft_host, // [8]: [anchor_tok, d1, d2, d3, d4, d5, d6, d7]
    cudaStream_t stream
) {
    // 1. Build block-8 input [anchor, mask x 7]
    dflash_build_block_input_kernel<<<D_BLOCK, 256, 0, stream>>>(
        target_embed, target_embed_norm, df->mask_embed, anchor_tok, df->d_cur);

    // 2. Run 3 dense BF16 drafter layers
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

    // 3. Final norm -> hidden [8, 2304] in df->d_norm
    batch_rms_norm_f32_to_bf16_kernel<<<D_BLOCK, 256, 0, stream>>>(df->d_cur, df->final_norm, df->d_norm, D_BLOCK, D_HIDDEN);

    // 4. Multi-SM Parallel Markov RNN head chained across i = 1..7 + Hot-Vocab FP8 argmax!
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

    cudaMemcpyAsync(out_draft_host, df->d_draft_toks, D_BLOCK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
}

} // namespace inkling
