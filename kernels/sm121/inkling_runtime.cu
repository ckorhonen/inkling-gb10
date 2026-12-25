// Full End-to-End 48-Visit Inkling-2-Mini (inkling2_loop) GPU Runtime for NVIDIA GB10 (sm_121a)
//
// Executes the EXACT mathematical forward pass of Thinking Machines Inkling-2-Mini:
//   - 24 physical layers -> 48 logical visits (prelude 0..6, core 6..18 x3 passes, postlude 18..24)
//   - 8 logical Global Attention visits (Paged BF16 KV up to 1M tokens) + 40 SWA-1024 ring-buffer visits
//   - Causal SConv4 (static + dynamic per-head taps on global K/V) across all 48 visits
//   - Attention Residuals DepthMix (n_layers_per_attn_res_block = 6)
//   - Inkling2LoopMessageGate cross-pass control on core passes 1 & 2
//   - 128 NVFP4 MoE experts (top-8, sigmoid router + bias, route_scale=8.0, SiTU softcap 4.0/25.0)
//   - Multi-LoRA across all 264 ToggleLoRALinear modules (120 attn r=64 + 144 loop gates r=16):
//     both live per-request Multi-LoRA SGMV AND 12ms in-place BF16 delta swap!
//   - Final logit softcapping (30.0 * tanh(x / 30.0)) over unpadded_vocab_size = 200,058

#include "inkling_sm121.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <vector>

namespace inkling {

constexpr int RT_HIDDEN = 2304;
constexpr int RT_HEAD_DIM = 128;
constexpr int RT_Q_HEADS = 24;
constexpr int RT_KV_HEADS = 8;
constexpr int RT_Q_DIM = 3072;
constexpr int RT_KV_DIM = 1024;
constexpr int RT_D_REL = 16;
constexpr int RT_REL_DIM = 384;      // 24 * 16
constexpr int RT_REL_EXT = 1024;
constexpr int RT_VOCAB_UNPADDED = 200058;
constexpr int RT_PHYS_LAYERS = 24;
constexpr int RT_VISITS = 48;
constexpr int RT_GLOBAL_VISITS = 8;
constexpr int RT_LOCAL_VISITS = 40;
constexpr int RT_PAGE_SIZE = 128;
constexpr int RT_SWA_WIN = 1024;
constexpr int RT_SCONV_CH = 6656;    // 1024 K + 1024 V + 2304 attn + 2304 mlp
constexpr int RT_NUM_EXPERTS = 128;
constexpr int RT_TOP_K = 8;
constexpr int RT_LORA_MODS = 264;
constexpr float RT_RMS_EPS = 1e-6f;
constexpr float RT_QK_CLIP = 22.627416997969522f;
constexpr float RT_REL_CLIP = 8.0f;
constexpr float RT_ROUTE_SCALE = 8.0f;
constexpr float RT_LOGIT_SOFTCAP = 30.0f;
constexpr float RT_LOG_FLOOR = 8192.0f;
constexpr float RT_LOG_ALPHA = 0.1f;

// Forward declarations from sibling .cu files
void launch_dense_gemm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M, int N, int K,
    int variant,
    cudaStream_t stream
);

__global__ void paged_global_attn_split_stage1(
    const __nv_bfloat16* __restrict__ q,
    const float* __restrict__ rel_bias,
    const __nv_bfloat16* __restrict__ k_pages,
    const __nv_bfloat16* __restrict__ v_pages,
    const int32_t* __restrict__ block_table,
    int seq_len, int num_splits,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l
);

__global__ void paged_global_attn_split_stage2(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    int num_splits,
    __nv_bfloat16* __restrict__ out
);

__global__ void swa1024_attn_split_stage1(
    const __nv_bfloat16* __restrict__ q,
    const float* __restrict__ rel_bias,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    int cur_pos, int num_splits,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l
);

__global__ void sconv4_decode_step_kernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ w_stat,
    const float* __restrict__ dyn_taps,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ dst,
    int C, int n_heads, float inv_sqrt_scale
);

__global__ void depth_mix_decode_kernel(
    const float* __restrict__ block_stack,
    const float* __restrict__ cur,
    const float* __restrict__ query,
    float* __restrict__ dst,
    int B, int Q, int hidden
);

// ---------------------------------------------------------------------------
// Utility Elementwise & Norm Kernels (exact Inkling-2-Mini math)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float rt_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__global__ void embed_lookup_rmsnorm_f32_kernel(
    const __nv_bfloat16* __restrict__ embed_table, // [vocab, 2304]
    const __nv_bfloat16* __restrict__ embed_norm,  // [2304]
    int token_id,
    float* __restrict__ out_f32                    // [2304]
) {
    const __nv_bfloat16* row = embed_table + (size_t)token_id * RT_HIDDEN;
    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < RT_HIDDEN; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        sq = fmaf(v, v, sq);
    }
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)RT_HIDDEN + RT_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < RT_HIDDEN; i += blockDim.x) {
        out_f32[i] = __bfloat162float(row[i]) * inv * __bfloat162float(embed_norm[i]);
    }
}

__global__ void rms_norm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma, // may be nullptr
    __nv_bfloat16* __restrict__ dst_bf16,
    int hidden
) {
    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[i];
        sq = fmaf(v, v, sq);
    }
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)hidden + RT_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float g = gamma ? __bfloat162float(gamma[i]) : 1.0f;
        dst_bf16[i] = __float2bfloat16(x[i] * inv * g);
    }
}

__global__ void rms_norm_f32_to_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ dst_f32,
    int hidden
) {
    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[i];
        sq = fmaf(v, v, sq);
    }
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)hidden + RT_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < hidden; i += blockDim.x) {
        dst_f32[i] = x[i] * inv;
    }
}

// Per-head L2 clip with optional per-channel scale and optional tau multiplier (Q, K, R)
__global__ void head_scale_l2_clip_bf16_kernel(
    __nv_bfloat16* __restrict__ x,            // [n_heads, dim]
    const __nv_bfloat16* __restrict__ scale,  // [n_heads, dim] or nullptr
    float threshold,
    float tau,
    int n_heads,
    int dim
) {
    int h = blockIdx.x;
    int tid = threadIdx.x; // blockDim.x == 32 or 128
    if (h >= n_heads) return;

    __nv_bfloat16* row = x + h * dim;
    const __nv_bfloat16* srow = scale ? (scale + h * dim) : nullptr;

    __shared__ float s_sq[4];
    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (srow) v *= __bfloat162float(srow[i]);
        sq = fmaf(v, v, sq);
    }
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();

    __shared__ float s_mult;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        float norm = sqrtf(tot);
        float clip_s = (norm > threshold) ? (threshold / norm) : 1.0f;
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

// Per-head V RMSNorm without gamma (`use_value_norm_no_gamma = true`)
__global__ void head_rmsnorm_no_gamma_bf16_kernel(
    __nv_bfloat16* __restrict__ v, // [8, 128]
    int n_heads,
    int dim
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (h >= n_heads) return;
    __nv_bfloat16* row = v + h * dim;
    __shared__ float s_sq[4];
    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float x = __bfloat162float(row[i]);
        sq = fmaf(x, x, sq);
    }
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)dim + RT_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < dim; i += blockDim.x) {
        row[i] = __float2bfloat16(__bfloat162float(row[i]) * inv);
    }
}

// Compute rel_bias [24, 1025]:
//   rel_bias[h, d] = (d < 1024 ? sum_k R[h, k] * rel_proj[k, d] : 0.0f) - sinks[h]
__global__ void compute_rel_bias_kernel(
    const __nv_bfloat16* __restrict__ r_cur,    // [24, 16]
    const __nv_bfloat16* __restrict__ rel_proj, // [16, 1024]
    const __nv_bfloat16* __restrict__ sinks,    // [24]
    float* __restrict__ rel_bias                // [24, 1025]
) {
    int h = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= RT_Q_HEADS || d >= 1025) return;

    float sink_val = __bfloat162float(sinks[h]);
    if (d == 1024) {
        rel_bias[h * 1025 + 1024] = -sink_val;
        return;
    }
    float acc = 0.0f;
    const __nv_bfloat16* rh = r_cur + h * RT_D_REL;
    #pragma unroll
    for (int k = 0; k < RT_D_REL; ++k) {
        acc = fmaf(__bfloat162float(rh[k]), __bfloat162float(rel_proj[k * RT_REL_EXT + d]), acc);
    }
    rel_bias[h * 1025 + d] = acc - sink_val;
}

// Write K & V into either Paged Global KV or SWA-1024 Ring Buffer
__global__ void write_kv_slot_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_cur, // [1024]
    const __nv_bfloat16* __restrict__ v_cur, // [1024]
    __nv_bfloat16* __restrict__ k_dst,       // [1024] target slot
    __nv_bfloat16* __restrict__ v_dst        // [1024] target slot
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < RT_KV_DIM) {
        k_dst[i] = k_cur[i];
        v_dst[i] = v_cur[i];
    }
}

// Sigmoid attention gate: out[i] = out[i] * sigmoid(gate[i])
__global__ void mul_sigmoid_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(gate[i]);
        float sig = 1.0f / (1.0f + expf(-g));
        out[i] = __float2bfloat16(__bfloat162float(out[i]) * sig);
    }
}

// Residual add: dst_f32[i] = a_f32[i] + b_bf16[i] (or just copy b_bf16 -> dst_f32 if add_a==0)
__global__ void residual_add_bf16_to_f32_kernel(
    const float* __restrict__ a_f32,
    const __nv_bfloat16* __restrict__ b_bf16,
    float* __restrict__ dst_f32,
    int add_a,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float b = __bfloat162float(b_bf16[i]);
        dst_f32[i] = add_a ? (a_f32[i] + b) : b;
    }
}

// Inkling2LoopMessageGate: combine [rms_norm(cur); rms_norm(msg)] -> BF16 [4608]
__global__ void concat_two_rmsnorm_bf16_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out4608
) {
    int which = blockIdx.x; // 0 = a, 1 = b
    const float* src = (which == 0) ? a : b;
    __nv_bfloat16* dst = out4608 + which * RT_HIDDEN;

    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < RT_HIDDEN; i += blockDim.x) {
        float v = src[i];
        sq = fmaf(v, v, sq);
    }
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)RT_HIDDEN + RT_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < RT_HIDDEN; i += blockDim.x) {
        dst[i] = __float2bfloat16(src[i] * inv);
    }
}

// Apply gated cross-pass control: out = (1 - tanh(forget)) * cur + tanh(gain) * msg
__global__ void apply_loop_control_f32_kernel(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const __nv_bfloat16* __restrict__ forget_bf16,
    const __nv_bfloat16* __restrict__ gain_bf16,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float f = tanhf(__bfloat162float(forget_bf16[i]));
        float g = tanhf(__bfloat162float(gain_bf16[i]));
        float c = cur[i];
        out[i] = (c - f * c) + g * msg[i];
    }
}

// Hill-Climb R6: Vectorized Multi-SM MoE Router (32 blocks x 4 warps = 128 warps, uint4 loads!)
__global__ void moe_router_logits_fast_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ gate_w,
    const float* __restrict__ gate_bias,
    float* __restrict__ out_sig,
    float* __restrict__ out_sel
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 4 + warp_id;
    if (e >= RT_NUM_EXPERTS) return;

    const uint4* wv = reinterpret_cast<const uint4*>(gate_w + (size_t)e * RT_HIDDEN);
    const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
    float acc = 0.0f;
    for (int kv = lane; kv < RT_HIDDEN / 8; kv += 32) {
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
    acc = rt_warp_sum(acc);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc));
        out_sig[e] = sig;
        out_sel[e] = sig + gate_bias[e];
    }
}

__global__ void moe_router_select_top8_kernel(
    const float* __restrict__ sig,
    const float* __restrict__ sel,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights
) {
    bool used[RT_NUM_EXPERTS];
    for (int i = 0; i < RT_NUM_EXPERTS; ++i) used[i] = false;
    float wsum = 0.0f;
    for (int k = 0; k < RT_TOP_K; ++k) {
        int best = -1;
        float best_val = -INFINITY;
        for (int i = 0; i < RT_NUM_EXPERTS; ++i) {
            if (!used[i] && sel[i] > best_val) {
                best_val = sel[i];
                best = i;
            }
        }
        used[best] = true;
        out_ids[k] = best;
        out_weights[k] = sig[best];
        wsum += sig[best];
    }
    float inv = RT_ROUTE_SCALE / (wsum + 1e-20f);
    for (int k = 0; k < RT_TOP_K; ++k) out_weights[k] *= inv;
}

// Hill-Climb R6: 2-Stage GPU Argmax over 200,058 logits (returns 4 bytes instead of copying 800 KB!)
__global__ void argmax_stage1_kernel(
    const float* __restrict__ logits,
    int n,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_ids
) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = gid; i < n; i += stride) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_v[tid + s] > s_v[tid]) {
            s_v[tid] = s_v[tid + s];
            s_i[tid] = s_i[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_vals[blockIdx.x] = s_v[0];
        block_ids[blockIdx.x] = s_i[0];
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_ids,
    int num_blocks,
    int32_t* __restrict__ out_argmax
) {
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = 0; i < num_blocks; ++i) {
        if (block_vals[i] > best_v) {
            best_v = block_vals[i];
            best_i = block_ids[i];
        }
    }
    *out_argmax = best_i;
}

// Hill-Climb R6: Zero-Host-Copy Direct Single-Token Multi-LoRA SGMV (Shrink + Expand in 2 tiny launches, 0 H2D copies!)
__global__ void lora_direct_shrink_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ a,
    float* __restrict__ mid,
    int K, int R
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= R) return;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* a4 = reinterpret_cast<const uint4*>(a + (size_t)r * K);
    float acc = 0.0f;
    for (int kv = lane; kv < K / 8; kv += 32) {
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
    acc = rt_warp_sum(acc);
    if (lane == 0) mid[r] = acc;
}

__global__ void lora_direct_expand_kernel(
    const float* __restrict__ mid,
    const __nv_bfloat16* __restrict__ b,
    float scale,
    __nv_bfloat16* __restrict__ y,
    int N, int R
) {
    __shared__ float s_mid[64];
    for (int r = threadIdx.x; r < R; r += blockDim.x) s_mid[r] = mid[r];
    __syncthreads();
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const uint4* b4 = reinterpret_cast<const uint4*>(b + (size_t)n * R);
    float acc = 0.0f;
    for (int rv = 0; rv < R / 8; ++rv) {
        uint4 bp = __ldg(b4 + rv);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bp);
        int base = rv * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 bf = __bfloat1622float2(b2[i]);
            acc = fmaf(bf.x, s_mid[base + 2 * i], fmaf(bf.y, s_mid[base + 2 * i + 1], acc));
        }
    }
    y[n] = __float2bfloat16(__bfloat162float(y[n]) + acc * scale);
}

// Hill-Climb R6: Fused 6-Projection Dense BF16 GEMV (Q[3072]+K[1024]+V[1024]+R[384]+Gate[3072]+Sink[24] = 8600 rows!)
// Reads shared input x [2304] into shared memory ONCE and eliminates 5 kernel launches per visit!
__global__ void fused_attn_6proj_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_q,
    const __nv_bfloat16* __restrict__ x_k,
    const __nv_bfloat16* __restrict__ x_v,
    const __nv_bfloat16* __restrict__ wq,
    const __nv_bfloat16* __restrict__ wk,
    const __nv_bfloat16* __restrict__ wv,
    const __nv_bfloat16* __restrict__ wr,
    const __nv_bfloat16* __restrict__ wgate,
    const __nv_bfloat16* __restrict__ wsink,
    __nv_bfloat16* __restrict__ yq,
    __nv_bfloat16* __restrict__ yk,
    __nv_bfloat16* __restrict__ yv,
    __nv_bfloat16* __restrict__ yr,
    __nv_bfloat16* __restrict__ ygate,
    __nv_bfloat16* __restrict__ ysink
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_g = blockIdx.x * 4 + warp_id; // [0, 8600)
    if (row_g >= 8600) return;

    const __nv_bfloat16* x_src;
    const __nv_bfloat16* w_row;
    __nv_bfloat16* y_dst;

    if (row_g < 3072) {
        x_src = x_q; w_row = wq + (size_t)row_g * RT_HIDDEN; y_dst = yq + row_g;
    } else if (row_g < 4096) {
        int r = row_g - 3072;
        x_src = x_k; w_row = wk + (size_t)r * RT_HIDDEN; y_dst = yk + r;
    } else if (row_g < 5120) {
        int r = row_g - 4096;
        x_src = x_v; w_row = wv + (size_t)r * RT_HIDDEN; y_dst = yv + r;
    } else if (row_g < 5504) {
        int r = row_g - 5120;
        x_src = x_q; w_row = wr + (size_t)r * RT_HIDDEN; y_dst = yr + r;
    } else if (row_g < 8576) {
        int r = row_g - 5504;
        x_src = x_q; w_row = wgate + (size_t)r * RT_HIDDEN; y_dst = ygate + r;
    } else {
        int r = row_g - 8576;
        x_src = x_q; w_row = wsink + (size_t)r * RT_HIDDEN; y_dst = ysink + r;
    }

    const uint4* wv4 = reinterpret_cast<const uint4*>(w_row);
    const uint4* xv4 = reinterpret_cast<const uint4*>(x_src);
    float acc = 0.0f;
    for (int kv = lane; kv < RT_HIDDEN / 8; kv += 32) {
        uint4 wp = __ldg(wv4 + kv);
        uint4 xp = __ldg(xv4 + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(w2[i]);
            float2 xf = __bfloat1622float2(x2[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = rt_warp_sum(acc);
    if (lane == 0) *y_dst = __float2bfloat16(acc);
}

// Unembed (lm_head) + Softcap 30.0 * tanh(x / 30.0) over 200,058 tokens (vectorized uint4)
__global__ void lm_head_softcap_f32_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,     // [2304]
    const __nv_bfloat16* __restrict__ unembed_w,  // [201024, 2304]
    float* __restrict__ logits_f32                // [200058]
) {
    __shared__ __nv_bfloat16 s_x[RT_HIDDEN];
    const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
    uint4* sv = reinterpret_cast<uint4*>(s_x);
    for (int i = threadIdx.x; i < RT_HIDDEN / 8; i += blockDim.x) sv[i] = xv[i];
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tok = blockIdx.x * 4 + warp_id;
    if (tok >= RT_VOCAB_UNPADDED) return;

    const uint4* wv = reinterpret_cast<const uint4*>(unembed_w + (size_t)tok * RT_HIDDEN);
    float acc = 0.0f;
    for (int kv = lane; kv < RT_HIDDEN / 8; kv += 32) {
        uint4 wp = __ldg(wv + kv);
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
    acc = rt_warp_sum(acc);
    if (lane == 0) {
        logits_f32[tok] = RT_LOGIT_SOFTCAP * tanhf(acc / RT_LOGIT_SOFTCAP);
    }
}

// Convert dynamic taps from BF16 [32] -> FP32 [32]
__global__ void bf16_to_f32_kernel(const __nv_bfloat16* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// ---------------------------------------------------------------------------
// Full Resident GPU Runtime State
// ---------------------------------------------------------------------------
struct LayerWeightsGpu {
    bool is_global;
    // Norms
    __nv_bfloat16* attn_norm;
    __nv_bfloat16* q_input_norm;
    __nv_bfloat16* k_input_norm;
    __nv_bfloat16* v_input_norm;
    __nv_bfloat16* mlp_norm;
    // Attention BF16 projections
    __nv_bfloat16* wq;
    __nv_bfloat16* wk;
    __nv_bfloat16* wv;
    __nv_bfloat16* wr;
    __nv_bfloat16* gate_attn;
    __nv_bfloat16* wo;
    __nv_bfloat16* attn_sink_proj;
    __nv_bfloat16* q_l2_clip;
    __nv_bfloat16* rel_l2_clip;
    __nv_bfloat16* rel_logits_proj;
    // SConv4 weights (k_sconv/v_sconv stored as [1024, 4], attn/mlp as [2304, 4])
    __nv_bfloat16* k_sconv;
    __nv_bfloat16* v_sconv;
    __nv_bfloat16* k_sconv_proj; // global only [32, 2304]
    __nv_bfloat16* v_sconv_proj; // global only [32, 2304]
    __nv_bfloat16* attn_sconv;
    __nv_bfloat16* mlp_sconv;
    // Loop controllers (core layers 6..18 only: 4 controllers x {down, forget, gain})
    __nv_bfloat16* ctrl_down[4];
    __nv_bfloat16* ctrl_forget[4];
    __nv_bfloat16* ctrl_gain[4];
    // MoE router & NVFP4/MXFP8 experts
    bool is_mxfp8;
    __nv_bfloat16* mlp_gate_w;
    float* mlp_gate_bias;
    uint8_t* w13_fp4;
    uint8_t* w13_scale;
    float* w13_amax;
    float w13_outer_denom;
    uint8_t* w2_fp4;
    uint8_t* w2_scale;
    float* w2_amax;
    float w2_outer_denom;
};

struct LoraSlotGpu {
    bool loaded;
    int attn_rank;
    int ctrl_rank;
    float attn_scale;
    float ctrl_scale;
    // 24 layers x 5 attn projs: [0]=q, [1]=k, [2]=v, [3]=gate, [4]=o
    __nv_bfloat16* attn_a[24][5];
    __nv_bfloat16* attn_b[24][5];
    // 12 core layers (l - 6) x 4 ctrls x 3 projs: [0]=down, [1]=forget, [2]=gain
    __nv_bfloat16* ctrl_a[12][4][3];
    __nv_bfloat16* ctrl_b[12][4][3];
};

struct InklingRuntimeHandle {
    cudaStream_t stream;
    // Global root weights
    __nv_bfloat16* embed;
    __nv_bfloat16* embed_norm;
    __nv_bfloat16* final_norm;
    __nv_bfloat16* unembed;
    float* attn_res_attn_q[23]; // attn_queries.0..22 (idx = phys - 1)
    float* attn_res_mlp_q[24];  // mlp_queries.0..23
    float* attn_res_output_q;   // [2304]
    float* loop_msg_q[12];      // [4, 2304] stacked [q[2i], kv[2i], kv[2i+1], q[2i+1]]
    LayerWeightsGpu layers[RT_PHYS_LAYERS];

    // Multi-LoRA resident pool
    int max_lora_slots;
    LoraSlotGpu* lora_slots;
    int inplace_merged_slot; // -1 = clean base, >=0 = merged slot
    // Device pointer arrays for single-token SGMV dispatch
    void** d_a_ptrs;
    void** d_b_ptrs;
    float* d_scales;
    int32_t* d_token_slot;

    // KV Cache & SConv4 state (1 active sequence context for direct verification & single-stream bench,
    // extensible to multi-seq via HybridKvAllocator offsets!)
    int max_global_pages;
    __nv_bfloat16* global_k_pages[RT_GLOBAL_VISITS]; // [max_pages, 128, 8, 128]
    __nv_bfloat16* global_v_pages[RT_GLOBAL_VISITS];
    int32_t* d_block_table;                          // [max_pages]
    __nv_bfloat16* swa_k_ring[RT_LOCAL_VISITS];      // [1024, 8, 128]
    __nv_bfloat16* swa_v_ring[RT_LOCAL_VISITS];
    float* sconv_state[RT_VISITS];                   // [6656, 3]

    // Activation scratchpads
    float* d_cur;
    float* d_prelude;
    float* d_blocks;       // [8, 2304] (normalized block outputs)
    float* d_prelude_blk;  // [2, 2304]
    float* d_bank;         // [4, 2304]
    float* d_bank_out;     // [2304]
    float* d_msgs;         // [4, 2304]
    float* d_mixed;        // [3, 2304]
    float* d_inp_sa;       // [2304]
    float* d_ffn_inp;      // [2304]
    __nv_bfloat16* d_norm_q;
    __nv_bfloat16* d_norm_k;
    __nv_bfloat16* d_norm_v;
    __nv_bfloat16* d_q;
    __nv_bfloat16* d_k;
    __nv_bfloat16* d_v;
    __nv_bfloat16* d_k_conv;
    __nv_bfloat16* d_v_conv;
    __nv_bfloat16* d_r;
    __nv_bfloat16* d_gate_attn;
    __nv_bfloat16* d_sinks;
    __nv_bfloat16* d_dyn_bf16;
    float* d_dyn_f32;
    float* d_rel_bias;     // [24, 1025]
    __nv_bfloat16* d_attn_out;
    __nv_bfloat16* d_wo_out;
    __nv_bfloat16* d_wo_conv;
    __nv_bfloat16* d_ctrl_in;   // [4608]
    __nv_bfloat16* d_ctrl_mid;  // [64]
    __nv_bfloat16* d_ctrl_f;    // [2304]
    __nv_bfloat16* d_ctrl_g;    // [2304]
    __nv_bfloat16* d_moe_out;   // [2304]
    __nv_bfloat16* d_moe_conv;  // [2304]
    int32_t* d_top8_ids;
    float* d_top8_w;
    float* d_router_sig;   // [128]
    float* d_router_sel;   // [128]
    float* d_lora_mid;     // [64]
    float* d_argmax_vals;  // [128]
    int32_t* d_argmax_ids; // [128]
    int32_t* d_argmax_out; // [1]
    float* d_partial_out;  // [24, 64, 128]
    float* d_partial_m;    // [24, 64]
    float* d_partial_l;    // [24, 64]
    float* d_logits;       // [200058]
};

static void* gpu_alloc_copy(const void* host_ptr, size_t nbytes, cudaStream_t stream) {
    void* p = nullptr;
    if (cudaMalloc(&p, nbytes) != cudaSuccess) return nullptr;
    if (host_ptr) {
        cudaMemcpyAsync(p, host_ptr, nbytes, cudaMemcpyHostToDevice, stream);
    } else {
        cudaMemsetAsync(p, 0, nbytes, stream);
    }
    return p;
}

// Helper: zero-host-copy direct Multi-LoRA SGMV if active_slot >= 0 and not already merged in-place
static void apply_lora_if_active(
    InklingRuntimeHandle* rt,
    int active_slot,
    const __nv_bfloat16* x_bf16,
    __nv_bfloat16* y_bf16,
    __nv_bfloat16* a_ptr,
    __nv_bfloat16* b_ptr,
    float scale,
    int in_f, int out_f, int rank
) {
    if (active_slot < 0 || rt->inplace_merged_slot == active_slot || !a_ptr || !b_ptr) return;
    lora_direct_shrink_kernel<<<(rank + 3) / 4, 128, 0, rt->stream>>>(
        x_bf16, a_ptr, rt->d_lora_mid, in_f, rank);
    lora_direct_expand_kernel<<<(out_f + 127) / 128, 128, 0, rt->stream>>>(
        rt->d_lora_mid, b_ptr, scale, y_bf16, out_f, rank);
}

static void run_loop_control(
    InklingRuntimeHandle* rt,
    int phys_layer,
    int ctrl_idx,
    int active_slot,
    const float* cur_f32,
    const float* msg_f32,
    float* out_f32
) {
    const auto& L = rt->layers[phys_layer];
    int core_i = phys_layer - 6;
    const LoraSlotGpu* ls = (active_slot >= 0) ? &rt->lora_slots[active_slot] : nullptr;

    concat_two_rmsnorm_bf16_kernel<<<2, 256, 0, rt->stream>>>(cur_f32, msg_f32, rt->d_ctrl_in);
    launch_dense_gemm_bf16(rt->d_ctrl_in, L.ctrl_down[ctrl_idx], rt->d_ctrl_mid, 1, 64, 4608, 1, rt->stream);
    if (ls && ls->loaded) {
        apply_lora_if_active(rt, active_slot, rt->d_ctrl_in, rt->d_ctrl_mid,
            ls->ctrl_a[core_i][ctrl_idx][0], ls->ctrl_b[core_i][ctrl_idx][0], ls->ctrl_scale, 4608, 64, ls->ctrl_rank);
    }

    launch_dense_gemm_bf16(rt->d_ctrl_mid, L.ctrl_forget[ctrl_idx], rt->d_ctrl_f, 1, RT_HIDDEN, 64, 1, rt->stream);
    if (ls && ls->loaded) {
        apply_lora_if_active(rt, active_slot, rt->d_ctrl_mid, rt->d_ctrl_f,
            ls->ctrl_a[core_i][ctrl_idx][1], ls->ctrl_b[core_i][ctrl_idx][1], ls->ctrl_scale, 64, RT_HIDDEN, ls->ctrl_rank);
    }

    launch_dense_gemm_bf16(rt->d_ctrl_mid, L.ctrl_gain[ctrl_idx], rt->d_ctrl_g, 1, RT_HIDDEN, 64, 1, rt->stream);
    if (ls && ls->loaded) {
        apply_lora_if_active(rt, active_slot, rt->d_ctrl_mid, rt->d_ctrl_g,
            ls->ctrl_a[core_i][ctrl_idx][2], ls->ctrl_b[core_i][ctrl_idx][2], ls->ctrl_scale, 64, RT_HIDDEN, ls->ctrl_rank);
    }

    apply_loop_control_f32_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        cur_f32, msg_f32, rt->d_ctrl_f, rt->d_ctrl_g, out_f32, RT_HIDDEN);
}

static void run_visit(
    InklingRuntimeHandle* rt,
    int visit,
    int phys,
    int pass_idx,
    int pos,
    int active_slot,
    int& num_blocks
) {
    const auto& L = rt->layers[phys];
    const LoraSlotGpu* ls = (active_slot >= 0) ? &rt->lora_slots[active_slot] : nullptr;
    bool is_global = L.is_global;

    // Save inpSA = cur
    cudaMemcpyAsync(rt->d_inp_sa, rt->d_cur, RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);

    // 1. Attention Residuals mix (if phys > 0)
    float* inp_q = rt->d_cur;
    float* inp_k = rt->d_cur;
    float* inp_v = rt->d_cur;
    if (phys > 0) {
        int q_cnt = is_global ? 3 : 1;
        depth_mix_decode_kernel<<<q_cnt, 256, 0, rt->stream>>>(
            rt->d_blocks, rt->d_cur, rt->attn_res_attn_q[phys - 1], rt->d_mixed,
            num_blocks, q_cnt, RT_HIDDEN);
        inp_q = rt->d_mixed;
        inp_k = is_global ? (rt->d_mixed + RT_HIDDEN) : rt->d_mixed;
        inp_v = is_global ? (rt->d_mixed + 2 * RT_HIDDEN) : rt->d_mixed;
    }

    // 2. Cross-pass loop control (if pass_idx > 0)
    if (pass_idx > 0) {
        // Need distinct buffers for Q, K, V after control!
        float* c_q = rt->d_mixed;
        float* c_k = rt->d_mixed + RT_HIDDEN;
        float* c_v = rt->d_mixed + 2 * RT_HIDDEN;
        // Note: if SWA, inp_q == inp_k == inp_v == rt->d_mixed; run K and V first before overwriting c_q!
        run_loop_control(rt, phys, 1, active_slot, inp_k, rt->d_msgs + RT_HIDDEN, c_k);
        run_loop_control(rt, phys, 2, active_slot, inp_v, rt->d_msgs + 2 * RT_HIDDEN, c_v);
        run_loop_control(rt, phys, 0, active_slot, inp_q, rt->d_msgs, c_q);
        inp_q = c_q; inp_k = c_k; inp_v = c_v;
    }

    // 3. Input RMSNorm
    if (!is_global) {
        rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(inp_q, L.attn_norm, rt->d_norm_q, RT_HIDDEN);
        if (pass_idx > 0) {
            rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(inp_k, L.attn_norm, rt->d_norm_k, RT_HIDDEN);
            rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(inp_v, L.attn_norm, rt->d_norm_v, RT_HIDDEN);
        } else {
            cudaMemcpyAsync(rt->d_norm_k, rt->d_norm_q, RT_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(rt->d_norm_v, rt->d_norm_q, RT_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, rt->stream);
        }
    } else {
        rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(inp_q, L.q_input_norm, rt->d_norm_q, RT_HIDDEN);
        rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(inp_k, L.k_input_norm, rt->d_norm_k, RT_HIDDEN);
        rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(inp_v, L.v_input_norm, rt->d_norm_v, RT_HIDDEN);
    }

    // 4. Fused Q, K, V, R, Gate, Sink projections (1 launch instead of 6!) (+ Multi-LoRA on Q, K, V, Gate!)
    fused_attn_6proj_gemv_bf16_kernel<<<(8600 + 3) / 4, 128, 0, rt->stream>>>(
        rt->d_norm_q, rt->d_norm_k, rt->d_norm_v,
        L.wq, L.wk, L.wv, L.wr, L.gate_attn, L.attn_sink_proj,
        rt->d_q, rt->d_k, rt->d_v, rt->d_r, rt->d_gate_attn, rt->d_sinks);

    if (ls && ls->loaded) {
        apply_lora_if_active(rt, active_slot, rt->d_norm_q, rt->d_q, ls->attn_a[phys][0], ls->attn_b[phys][0], ls->attn_scale, RT_HIDDEN, RT_Q_DIM, ls->attn_rank);
        apply_lora_if_active(rt, active_slot, rt->d_norm_k, rt->d_k, ls->attn_a[phys][1], ls->attn_b[phys][1], ls->attn_scale, RT_HIDDEN, RT_KV_DIM, ls->attn_rank);
        apply_lora_if_active(rt, active_slot, rt->d_norm_v, rt->d_v, ls->attn_a[phys][2], ls->attn_b[phys][2], ls->attn_scale, RT_HIDDEN, RT_KV_DIM, ls->attn_rank);
        apply_lora_if_active(rt, active_slot, rt->d_norm_q, rt->d_gate_attn, ls->attn_a[phys][3], ls->attn_b[phys][3], ls->attn_scale, RT_HIDDEN, RT_Q_DIM, ls->attn_rank);
    }

    // 5. Causal SConv4 on K & V (with dynamic per-head taps on global layers!)
    float* st_visit = rt->sconv_state[visit];
    if (is_global) {
        launch_dense_gemm_bf16(rt->d_norm_k, L.k_sconv_proj, rt->d_dyn_bf16, 1, 32, RT_HIDDEN, 1, rt->stream);
        bf16_to_f32_kernel<<<1, 32, 0, rt->stream>>>(rt->d_dyn_bf16, rt->d_dyn_f32, 32);
        sconv4_decode_step_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_k, L.k_sconv, rt->d_dyn_f32, st_visit, rt->d_k_conv, RT_KV_DIM, RT_KV_HEADS, 1.0f / 3.0f);

        launch_dense_gemm_bf16(rt->d_norm_v, L.v_sconv_proj, rt->d_dyn_bf16, 1, 32, RT_HIDDEN, 1, rt->stream);
        bf16_to_f32_kernel<<<1, 32, 0, rt->stream>>>(rt->d_dyn_bf16, rt->d_dyn_f32, 32);
        sconv4_decode_step_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_v, L.v_sconv, rt->d_dyn_f32, st_visit + RT_KV_DIM * 3, rt->d_v_conv, RT_KV_DIM, RT_KV_HEADS, 1.0f / 3.0f);
    } else {
        const float inv_s5 = 1.0f / sqrtf(5.0f);
        sconv4_decode_step_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_k, L.k_sconv, nullptr, st_visit, rt->d_k_conv, RT_KV_DIM, RT_KV_HEADS, inv_s5);
        sconv4_decode_step_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_v, L.v_sconv, nullptr, st_visit + RT_KV_DIM * 3, rt->d_v_conv, RT_KV_DIM, RT_KV_HEADS, inv_s5);
    }

    // 6. QK L2-Clip, V RMSNorm (no gamma), R L2-Clip, and Global Log-Scaling tau
    float tau = 1.0f;
    if (is_global) {
        float ratio = ((float)(pos + 1)) / RT_LOG_FLOOR;
        if (ratio > 1.0f) tau = 1.0f + RT_LOG_ALPHA * logf(ratio);
    }
    head_scale_l2_clip_bf16_kernel<<<RT_Q_HEADS, 128, 0, rt->stream>>>(rt->d_q, L.q_l2_clip, RT_QK_CLIP, tau, RT_Q_HEADS, RT_HEAD_DIM);
    head_scale_l2_clip_bf16_kernel<<<RT_KV_HEADS, 128, 0, rt->stream>>>(rt->d_k_conv, nullptr, RT_QK_CLIP, 1.0f, RT_KV_HEADS, RT_HEAD_DIM);
    head_rmsnorm_no_gamma_bf16_kernel<<<RT_KV_HEADS, 128, 0, rt->stream>>>(rt->d_v_conv, RT_KV_HEADS, RT_HEAD_DIM);
    head_scale_l2_clip_bf16_kernel<<<RT_Q_HEADS, 32, 0, rt->stream>>>(rt->d_r, L.rel_l2_clip, RT_REL_CLIP, tau, RT_Q_HEADS, RT_D_REL);

    // 7. Relative-position bias minus per-query sink logit
    compute_rel_bias_kernel<<<dim3((1025 + 127) / 128, RT_Q_HEADS), 128, 0, rt->stream>>>(
        rt->d_r, L.rel_logits_proj, rt->d_sinks, rt->d_rel_bias);

    // 8. Write KV & Run GQA-3 Split Attention
    if (is_global) {
        int g_slot = visit / 6; // {5,11,17,23,29,35,41,47} -> 0..7
        int p_idx = pos / RT_PAGE_SIZE;
        int p_off = pos % RT_PAGE_SIZE;
        size_t kv_off = ((size_t)p_idx * RT_PAGE_SIZE + p_off) * RT_KV_DIM;
        write_kv_slot_bf16_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_k_conv, rt->d_v_conv, rt->global_k_pages[g_slot] + kv_off, rt->global_v_pages[g_slot] + kv_off);

        int seq_len = pos + 1;
        int splits = (seq_len <= 1024) ? 8 : ((seq_len <= 16384) ? 24 : ((seq_len <= 131072) ? 48 : 64));
        paged_global_attn_split_stage1<<<dim3(8, splits), 32, 0, rt->stream>>>(
            rt->d_q, rt->d_rel_bias, rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
            rt->d_block_table, seq_len, splits, rt->d_partial_out, rt->d_partial_m, rt->d_partial_l);
        paged_global_attn_split_stage2<<<24, 128, 0, rt->stream>>>(
            rt->d_partial_out, rt->d_partial_m, rt->d_partial_l, splits, rt->d_attn_out);
    } else {
        int l_slot = (visit / 6) * 5 + (visit % 6);
        int ring_off = pos & 1023;
        size_t kv_off = (size_t)ring_off * RT_KV_DIM;
        write_kv_slot_bf16_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_k_conv, rt->d_v_conv, rt->swa_k_ring[l_slot] + kv_off, rt->swa_v_ring[l_slot] + kv_off);

        int splits = (pos + 1 < 256) ? 4 : 16;
        swa1024_attn_split_stage1<<<dim3(8, splits), 32, 0, rt->stream>>>(
            rt->d_q, rt->d_rel_bias, rt->swa_k_ring[l_slot], rt->swa_v_ring[l_slot],
            pos, splits, rt->d_partial_out, rt->d_partial_m, rt->d_partial_l);
        paged_global_attn_split_stage2<<<24, 128, 0, rt->stream>>>(
            rt->d_partial_out, rt->d_partial_m, rt->d_partial_l, splits, rt->d_attn_out);
    }

    // 9. Sigmoid Output Gate + Wo (+ Multi-LoRA AttnO) + Post-Attn SConv4
    mul_sigmoid_bf16_kernel<<<(RT_Q_DIM + 255) / 256, 256, 0, rt->stream>>>(rt->d_attn_out, rt->d_gate_attn, RT_Q_DIM);
    launch_dense_gemm_bf16(rt->d_attn_out, L.wo, rt->d_wo_out, 1, RT_HIDDEN, RT_Q_DIM, 1, rt->stream);
    if (ls && ls->loaded) {
        apply_lora_if_active(rt, active_slot, rt->d_attn_out, rt->d_wo_out, ls->attn_a[phys][4], ls->attn_b[phys][4], ls->attn_scale, RT_Q_DIM, RT_HIDDEN, ls->attn_rank);
    }
    const float inv_s5 = 1.0f / sqrtf(5.0f);
    sconv4_decode_step_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_wo_out, L.attn_sconv, nullptr, st_visit + (2 * RT_KV_DIM) * 3, rt->d_wo_conv, RT_HIDDEN, 1, inv_s5);

    // 10. AttnRes block boundary or residual add
    if (phys % 6 == 0) {
        // Push RMS-normalized inpSA onto blocks stack; cur starts fresh from attn_out!
        rms_norm_f32_to_f32_kernel<<<1, 256, 0, rt->stream>>>(
            rt->d_inp_sa, rt->d_blocks + (size_t)num_blocks * RT_HIDDEN, RT_HIDDEN);
        num_blocks++;
        residual_add_bf16_to_f32_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_inp_sa, rt->d_wo_conv, rt->d_cur, 0, RT_HIDDEN);
    } else {
        residual_add_bf16_to_f32_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_inp_sa, rt->d_wo_conv, rt->d_cur, 1, RT_HIDDEN);
    }

    // 11. MoE FFN
    cudaMemcpyAsync(rt->d_ffn_inp, rt->d_cur, RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
    depth_mix_decode_kernel<<<1, 256, 0, rt->stream>>>(
        rt->d_blocks, rt->d_cur, rt->attn_res_mlp_q[phys], rt->d_mixed,
        num_blocks, 1, RT_HIDDEN);
    float* ffn_in_f32 = rt->d_mixed;
    if (pass_idx > 0) {
        run_loop_control(rt, phys, 3, active_slot, rt->d_mixed, rt->d_msgs + 3 * RT_HIDDEN, rt->d_mixed + RT_HIDDEN);
        ffn_in_f32 = rt->d_mixed + RT_HIDDEN;
    }
    rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(ffn_in_f32, L.mlp_norm, rt->d_norm_q, RT_HIDDEN);

    moe_router_logits_fast_kernel<<<32, 128, 0, rt->stream>>>(
        rt->d_norm_q, L.mlp_gate_w, L.mlp_gate_bias, rt->d_router_sig, rt->d_router_sel);
    moe_router_select_top8_kernel<<<1, 1, 0, rt->stream>>>(
        rt->d_router_sig, rt->d_router_sel, rt->d_top8_ids, rt->d_top8_w);

    if (L.is_mxfp8) {
        inkling_cuda_mxfp8_moe_layer(
            rt->d_norm_q, rt->d_top8_ids, rt->d_top8_w,
            L.w13_fp4, L.w13_scale, L.w2_fp4, L.w2_scale,
            rt->d_moe_out, 1, rt->stream);
    } else {
        inkling_cuda_nvfp4_moe_layer(
            rt->d_norm_q, rt->d_top8_ids, rt->d_top8_w,
            L.w13_fp4, L.w13_scale, L.w13_amax, L.w13_outer_denom,
            L.w2_fp4, L.w2_scale, L.w2_amax, L.w2_outer_denom,
            rt->d_moe_out, 1, 2, rt->stream);
    }

    sconv4_decode_step_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_moe_out, L.mlp_sconv, nullptr, st_visit + (2 * RT_KV_DIM + RT_HIDDEN) * 3, rt->d_moe_conv, RT_HIDDEN, 1, inv_s5);

    residual_add_bf16_to_f32_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_ffn_inp, rt->d_moe_conv, rt->d_cur, 1, RT_HIDDEN);
}

} // namespace inkling

using namespace inkling;

extern "C" void* inkling_runtime_create(int max_global_pages, int max_lora_slots) {
    auto* rt = new InklingRuntimeHandle();
    memset(rt, 0, sizeof(*rt));
    cudaStreamCreate(&rt->stream);
    rt->max_global_pages = max_global_pages;
    rt->max_lora_slots = max_lora_slots;
    rt->inplace_merged_slot = -1;
    rt->lora_slots = new LoraSlotGpu[max_lora_slots]();

    // Allocate KV & SConv pools
    size_t kv_visit_bytes = (size_t)max_global_pages * RT_PAGE_SIZE * RT_KV_DIM * sizeof(__nv_bfloat16);
    for (int g = 0; g < RT_GLOBAL_VISITS; ++g) {
        cudaMalloc(&rt->global_k_pages[g], kv_visit_bytes);
        cudaMalloc(&rt->global_v_pages[g], kv_visit_bytes);
    }
    std::vector<int32_t> h_bt(max_global_pages);
    for (int i = 0; i < max_global_pages; ++i) h_bt[i] = i;
    rt->d_block_table = static_cast<int32_t*>(gpu_alloc_copy(h_bt.data(), max_global_pages * sizeof(int32_t), rt->stream));

    size_t swa_bytes = (size_t)RT_SWA_WIN * RT_KV_DIM * sizeof(__nv_bfloat16);
    for (int l = 0; l < RT_LOCAL_VISITS; ++l) {
        cudaMalloc(&rt->swa_k_ring[l], swa_bytes);
        cudaMalloc(&rt->swa_v_ring[l], swa_bytes);
    }
    for (int v = 0; v < RT_VISITS; ++v) {
        rt->sconv_state[v] = static_cast<float*>(gpu_alloc_copy(nullptr, RT_SCONV_CH * 3 * sizeof(float), rt->stream));
    }

    // Scratchpads
    cudaMalloc(&rt->d_cur, RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_prelude, RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_blocks, 8 * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_prelude_blk, 2 * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_bank, 4 * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_bank_out, RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_msgs, 4 * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_mixed, 3 * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_inp_sa, RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_ffn_inp, RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_norm_q, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_norm_k, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_norm_v, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_q, RT_Q_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_k, RT_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_v, RT_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_k_conv, RT_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_v_conv, RT_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_r, RT_REL_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_gate_attn, RT_Q_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_sinks, RT_Q_HEADS * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_dyn_bf16, 32 * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_dyn_f32, 32 * sizeof(float));
    cudaMalloc(&rt->d_rel_bias, RT_Q_HEADS * 1025 * sizeof(float));
    cudaMalloc(&rt->d_attn_out, RT_Q_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_wo_out, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_wo_conv, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_ctrl_in, 2 * RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_ctrl_mid, 64 * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_ctrl_f, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_ctrl_g, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_moe_out, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_moe_conv, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_top8_ids, RT_TOP_K * sizeof(int32_t));
    cudaMalloc(&rt->d_top8_w, RT_TOP_K * sizeof(float));
    cudaMalloc(&rt->d_router_sig, RT_NUM_EXPERTS * sizeof(float));
    cudaMalloc(&rt->d_router_sel, RT_NUM_EXPERTS * sizeof(float));
    cudaMalloc(&rt->d_lora_mid, 64 * sizeof(float));
    cudaMalloc(&rt->d_argmax_vals, 128 * sizeof(float));
    cudaMalloc(&rt->d_argmax_ids, 128 * sizeof(int32_t));
    cudaMalloc(&rt->d_argmax_out, sizeof(int32_t));
    cudaMalloc(&rt->d_partial_out, 24 * 64 * 128 * sizeof(float));
    cudaMalloc(&rt->d_partial_m, 24 * 64 * sizeof(float));
    cudaMalloc(&rt->d_partial_l, 24 * 64 * sizeof(float));
    cudaMalloc(&rt->d_logits, RT_VOCAB_UNPADDED * sizeof(float));
    cudaMalloc(&rt->d_a_ptrs, 8 * sizeof(void*));
    cudaMalloc(&rt->d_b_ptrs, 8 * sizeof(void*));
    cudaMalloc(&rt->d_scales, 8 * sizeof(float));
    cudaMalloc(&rt->d_token_slot, 8 * sizeof(int32_t));
    cudaStreamSynchronize(rt->stream);
    return rt;
}

extern "C" int inkling_runtime_reset_kv(void* handle) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    for (int v = 0; v < RT_VISITS; ++v) {
        cudaMemsetAsync(rt->sconv_state[v], 0, RT_SCONV_CH * 3 * sizeof(float), rt->stream);
    }
    cudaStreamSynchronize(rt->stream);
    return 0;
}

extern "C" int inkling_runtime_upload_root(
    void* handle,
    const void* embed, size_t embed_bytes,
    const void* embed_norm,
    const void* final_norm,
    const void* unembed, size_t unembed_bytes,
    const void* output_q,
    const void* cross_pass_q,
    const void* cross_pass_kv_q
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    rt->embed = static_cast<__nv_bfloat16*>(gpu_alloc_copy(embed, embed_bytes, rt->stream));
    rt->embed_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(embed_norm, RT_HIDDEN * 2, rt->stream));
    rt->final_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(final_norm, RT_HIDDEN * 2, rt->stream));
    rt->unembed = static_cast<__nv_bfloat16*>(gpu_alloc_copy(unembed, unembed_bytes, rt->stream));
    rt->attn_res_output_q = static_cast<float*>(gpu_alloc_copy(output_q, RT_HIDDEN * 4, rt->stream));

    // Stack cross-pass queries per core layer i in 0..12: [q[2i], kv[2i], kv[2i+1], q[2i+1]]
    const float* fq = static_cast<const float*>(cross_pass_q);
    const float* fkv = static_cast<const float*>(cross_pass_kv_q);
    std::vector<float> tmp(4 * RT_HIDDEN);
    for (int i = 0; i < 12; ++i) {
        memcpy(tmp.data() + 0 * RT_HIDDEN, fq  + (2 * i)     * RT_HIDDEN, RT_HIDDEN * 4);
        memcpy(tmp.data() + 1 * RT_HIDDEN, fkv + (2 * i)     * RT_HIDDEN, RT_HIDDEN * 4);
        memcpy(tmp.data() + 2 * RT_HIDDEN, fkv + (2 * i + 1) * RT_HIDDEN, RT_HIDDEN * 4);
        memcpy(tmp.data() + 3 * RT_HIDDEN, fq  + (2 * i + 1) * RT_HIDDEN, RT_HIDDEN * 4);
        rt->loop_msg_q[i] = static_cast<float*>(gpu_alloc_copy(tmp.data(), 4 * RT_HIDDEN * 4, rt->stream));
    }
    cudaStreamSynchronize(rt->stream);
    return 0;
}

extern "C" int inkling_runtime_upload_attn_res_query(
    void* handle, int is_mlp, int idx, const void* data, size_t nbytes
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    float* p = static_cast<float*>(gpu_alloc_copy(data, nbytes, rt->stream));
    if (is_mlp) rt->attn_res_mlp_q[idx] = p;
    else rt->attn_res_attn_q[idx] = p;
    return 0;
}

extern "C" int inkling_runtime_upload_layer(
    void* handle,
    int phys,
    int is_global,
    const InklingLayerUpload* up
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    auto& L = rt->layers[phys];
    L.is_global = (is_global != 0);

    if (!is_global) {
        L.attn_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->attn_norm, RT_HIDDEN * 2, rt->stream));
    } else {
        L.q_input_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->q_input_norm, RT_HIDDEN * 2, rt->stream));
        L.k_input_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->k_input_norm, RT_HIDDEN * 2, rt->stream));
        L.v_input_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->v_input_norm, RT_HIDDEN * 2, rt->stream));
    }
    L.mlp_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->mlp_norm, RT_HIDDEN * 2, rt->stream));

    L.wq = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->wq, (size_t)RT_Q_DIM * RT_HIDDEN * 2, rt->stream));
    L.wk = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->wk, (size_t)RT_KV_DIM * RT_HIDDEN * 2, rt->stream));
    L.wv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->wv, (size_t)RT_KV_DIM * RT_HIDDEN * 2, rt->stream));
    L.wr = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->wr, (size_t)RT_REL_DIM * RT_HIDDEN * 2, rt->stream));
    L.gate_attn = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->gate_attn, (size_t)RT_Q_DIM * RT_HIDDEN * 2, rt->stream));
    L.wo = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->wo, (size_t)RT_HIDDEN * RT_Q_DIM * 2, rt->stream));
    L.attn_sink_proj = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->attn_sink_proj, (size_t)RT_Q_HEADS * RT_HIDDEN * 2, rt->stream));
    L.q_l2_clip = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->q_l2_clip, (size_t)RT_Q_DIM * 2, rt->stream));
    L.rel_l2_clip = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->rel_l2_clip, (size_t)RT_REL_DIM * 2, rt->stream));
    L.rel_logits_proj = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->rel_logits_proj, (size_t)RT_D_REL * RT_REL_EXT * 2, rt->stream));

    // SConv4: on global layers, k_sconv / v_sconv are stored as [4, 1024] (lag 0..3) -> flip(0).T to [1024, 4] (oldest..newest)
    if (is_global) {
        std::vector<uint16_t> kt(RT_KV_DIM * 4), vt(RT_KV_DIM * 4);
        const uint16_t* ks = static_cast<const uint16_t*>(up->k_sconv);
        const uint16_t* vs = static_cast<const uint16_t*>(up->v_sconv);
        for (int c = 0; c < RT_KV_DIM; ++c) {
            for (int lag = 0; lag < 4; ++lag) {
                kt[c * 4 + (3 - lag)] = ks[lag * RT_KV_DIM + c];
                vt[c * 4 + (3 - lag)] = vs[lag * RT_KV_DIM + c];
            }
        }
        L.k_sconv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(kt.data(), RT_KV_DIM * 4 * 2, rt->stream));
        L.v_sconv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(vt.data(), RT_KV_DIM * 4 * 2, rt->stream));
        L.k_sconv_proj = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->k_sconv_proj, 32 * RT_HIDDEN * 2, rt->stream));
        L.v_sconv_proj = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->v_sconv_proj, 32 * RT_HIDDEN * 2, rt->stream));
    } else {
        L.k_sconv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->k_sconv, RT_KV_DIM * 4 * 2, rt->stream));
        L.v_sconv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->v_sconv, RT_KV_DIM * 4 * 2, rt->stream));
    }
    L.attn_sconv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->attn_sconv, RT_HIDDEN * 4 * 2, rt->stream));
    L.mlp_sconv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->mlp_sconv, RT_HIDDEN * 4 * 2, rt->stream));

    if (phys >= 6 && phys < 18) {
        for (int c = 0; c < 4; ++c) {
            L.ctrl_down[c] = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->ctrl_down[c], 64 * 4608 * 2, rt->stream));
            L.ctrl_forget[c] = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->ctrl_forget[c], RT_HIDDEN * 64 * 2, rt->stream));
            L.ctrl_gain[c] = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->ctrl_gain[c], RT_HIDDEN * 64 * 2, rt->stream));
        }
    }

    L.is_mxfp8 = (up->is_mxfp8 != 0);
    L.mlp_gate_w = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->mlp_gate_w, 128 * RT_HIDDEN * 2, rt->stream));
    L.mlp_gate_bias = static_cast<float*>(gpu_alloc_copy(up->mlp_gate_bias, 128 * 4, rt->stream));
    if (L.is_mxfp8) {
        L.w13_fp4 = static_cast<uint8_t*>(gpu_alloc_copy(up->w13_fp4, 128ull * 2304 * 2304, rt->stream));
        L.w13_scale = static_cast<uint8_t*>(gpu_alloc_copy(up->w13_scale, 128ull * 2304 * 72, rt->stream));
        L.w2_fp4 = static_cast<uint8_t*>(gpu_alloc_copy(up->w2_fp4, 128ull * 2304 * 1152, rt->stream));
        L.w2_scale = static_cast<uint8_t*>(gpu_alloc_copy(up->w2_scale, 128ull * 2304 * 36, rt->stream));
    } else {
        L.w13_fp4 = static_cast<uint8_t*>(gpu_alloc_copy(up->w13_fp4, 128ull * 2304 * 1152, rt->stream));
        L.w13_scale = static_cast<uint8_t*>(gpu_alloc_copy(up->w13_scale, 128ull * 2304 * 144, rt->stream));
        L.w13_amax = static_cast<float*>(gpu_alloc_copy(up->w13_amax, 128 * 4, rt->stream));
        L.w13_outer_denom = up->w13_outer_denom;
        L.w2_fp4 = static_cast<uint8_t*>(gpu_alloc_copy(up->w2_fp4, 128ull * 2304 * 576, rt->stream));
        L.w2_scale = static_cast<uint8_t*>(gpu_alloc_copy(up->w2_scale, 128ull * 2304 * 72, rt->stream));
        L.w2_amax = static_cast<float*>(gpu_alloc_copy(up->w2_amax, 128 * 4, rt->stream));
        L.w2_outer_denom = up->w2_outer_denom;
    }
    cudaStreamSynchronize(rt->stream);
    return 0;
}

extern "C" int inkling_runtime_upload_lora_module(
    void* handle,
    int slot,
    int is_ctrl,
    int phys_layer,
    int sub_idx,     // if !is_ctrl: 0..4 (q,k,v,gate,o); if is_ctrl: ctrl_idx*3 + proj (0..11)
    int rank,
    float scale,
    const void* a_bf16, size_t a_bytes,
    const void* b_bf16, size_t b_bytes
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (slot < 0 || slot >= rt->max_lora_slots) return -1;
    auto& ls = rt->lora_slots[slot];
    ls.loaded = true;
    __nv_bfloat16* da = static_cast<__nv_bfloat16*>(gpu_alloc_copy(a_bf16, a_bytes, rt->stream));
    __nv_bfloat16* db = static_cast<__nv_bfloat16*>(gpu_alloc_copy(b_bf16, b_bytes, rt->stream));
    if (!is_ctrl) {
        ls.attn_rank = rank;
        ls.attn_scale = scale;
        ls.attn_a[phys_layer][sub_idx] = da;
        ls.attn_b[phys_layer][sub_idx] = db;
    } else {
        ls.ctrl_rank = rank;
        ls.ctrl_scale = scale;
        int core_i = phys_layer - 6;
        int c = sub_idx / 3;
        int p = sub_idx % 3;
        ls.ctrl_a[core_i][c][p] = da;
        ls.ctrl_b[core_i][c][p] = db;
    }
    return 0;
}

extern "C" int inkling_runtime_swap_inplace_adapter(void* handle, int target_slot) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    auto apply_slot = [&](int slot, float sign) {
        const auto& ls = rt->lora_slots[slot];
        if (!ls.loaded) return;
        const int attn_out[5] = {3072, 1024, 1024, 3072, 2304};
        const int attn_in[5]  = {2304, 2304, 2304, 2304, 3072};
        for (int l = 0; l < 24; ++l) {
            __nv_bfloat16* wptrs[5] = {rt->layers[l].wq, rt->layers[l].wk, rt->layers[l].wv, rt->layers[l].gate_attn, rt->layers[l].wo};
            for (int p = 0; p < 5; ++p) {
                if (ls.attn_a[l][p] && ls.attn_b[l][p]) {
                    inkling_cuda_inplace_delta_apply_bf16(
                        wptrs[p], ls.attn_a[l][p], ls.attn_b[l][p], sign * ls.attn_scale,
                        attn_out[p], attn_in[p], ls.attn_rank, rt->stream);
                }
            }
        }
        const int c_out[3] = {64, 2304, 2304};
        const int c_in[3]  = {4608, 64, 64};
        for (int i = 0; i < 12; ++i) {
            auto& L = rt->layers[6 + i];
            for (int c = 0; c < 4; ++c) {
                __nv_bfloat16* cw[3] = {L.ctrl_down[c], L.ctrl_forget[c], L.ctrl_gain[c]};
                for (int p = 0; p < 3; ++p) {
                    if (ls.ctrl_a[i][c][p] && ls.ctrl_b[i][c][p]) {
                        inkling_cuda_inplace_delta_apply_bf16(
                            cw[p], ls.ctrl_a[i][c][p], ls.ctrl_b[i][c][p], sign * ls.ctrl_scale,
                            c_out[p], c_in[p], ls.ctrl_rank, rt->stream);
                    }
                }
            }
        }
    };

    if (rt->inplace_merged_slot == target_slot) return 0;
    if (rt->inplace_merged_slot >= 0) {
        apply_slot(rt->inplace_merged_slot, -1.0f);
        rt->inplace_merged_slot = -1;
    }
    if (target_slot >= 0) {
        apply_slot(target_slot, +1.0f);
        rt->inplace_merged_slot = target_slot;
    }
    cudaStreamSynchronize(rt->stream);
    return 0;
}

extern "C" int inkling_runtime_forward_token(
    void* handle,
    int token_id,
    int pos,
    int adapter_slot,
    int compute_logits,
    int32_t* out_argmax_token,
    float* out_logits_host // optional [200058] if non-null
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (pos >= rt->max_global_pages * RT_PAGE_SIZE) return -2;

    // 1. Embed + embed_norm
    embed_lookup_rmsnorm_f32_kernel<<<1, 256, 0, rt->stream>>>(rt->embed, rt->embed_norm, token_id, rt->d_cur);

    int num_blocks = 0;
    int visit = 0;

    // 2. Prelude: layers 0..6
    for (int il = 0; il < 6; ++il) {
        run_visit(rt, visit++, il, 0, pos, adapter_slot, num_blocks);
    }

    // Save prelude state & prelude blocks (num_blocks == 1)
    cudaMemcpyAsync(rt->d_prelude, rt->d_cur, RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
    int prelude_nblk = num_blocks;
    cudaMemcpyAsync(rt->d_prelude_blk, rt->d_blocks, (size_t)prelude_nblk * RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);

    // 3. Looped Core: 3 passes over physical layers 6..18 (36 visits)
    for (int pass = 0; pass < 3; ++pass) {
        int bank_n = 0;
        if (pass > 0) {
            // bank = blocks[prelude_nblk + 1 .. num_blocks], bank_out = cur
            bank_n = num_blocks - (prelude_nblk + 1);
            if (bank_n > 0) {
                cudaMemcpyAsync(rt->d_bank, rt->d_blocks + (size_t)(prelude_nblk + 1) * RT_HIDDEN,
                    (size_t)bank_n * RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
            }
            cudaMemcpyAsync(rt->d_bank_out, rt->d_cur, RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
            // Reset cur & blocks to prelude
            cudaMemcpyAsync(rt->d_cur, rt->d_prelude, RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(rt->d_blocks, rt->d_prelude_blk, (size_t)prelude_nblk * RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
            num_blocks = prelude_nblk;
        }
        for (int ip = 6; ip < 18; ++ip) {
            if (pass > 0) {
                // Mix 4 cross-pass messages [Q, K, V, FFN] from (bank, bank_out)
                depth_mix_decode_kernel<<<4, 256, 0, rt->stream>>>(
                    rt->d_bank, rt->d_bank_out, rt->loop_msg_q[ip - 6], rt->d_msgs,
                    bank_n, 4, RT_HIDDEN);
            }
            run_visit(rt, visit++, ip, pass, pos, adapter_slot, num_blocks);
        }
    }

    // 4. Postlude: layers 18..24
    for (int il = 18; il < 24; ++il) {
        run_visit(rt, visit++, il, 0, pos, adapter_slot, num_blocks);
    }

    if (!compute_logits) {
        return 0;
    }

    // 5. Final DepthMix -> Norm -> Unembed -> Logit Softcap 30.0
    depth_mix_decode_kernel<<<1, 256, 0, rt->stream>>>(
        rt->d_blocks, rt->d_cur, rt->attn_res_output_q, rt->d_mixed,
        num_blocks, 1, RT_HIDDEN);
    rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(rt->d_mixed, rt->final_norm, rt->d_norm_q, RT_HIDDEN);
    lm_head_softcap_f32_kernel<<<(RT_VOCAB_UNPADDED + 3) / 4, 128, 0, rt->stream>>>(
        rt->d_norm_q, rt->unembed, rt->d_logits);

    if (out_logits_host) {
        cudaMemcpyAsync(out_logits_host, rt->d_logits, RT_VOCAB_UNPADDED * sizeof(float), cudaMemcpyDeviceToHost, rt->stream);
    }
    if (out_argmax_token) {
        argmax_stage1_kernel<<<128, 256, 0, rt->stream>>>(
            rt->d_logits, RT_VOCAB_UNPADDED, rt->d_argmax_vals, rt->d_argmax_ids);
        argmax_stage2_kernel<<<1, 1, 0, rt->stream>>>(
            rt->d_argmax_vals, rt->d_argmax_ids, 128, rt->d_argmax_out);
        cudaMemcpyAsync(out_argmax_token, rt->d_argmax_out, sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
    }
    if (out_logits_host || out_argmax_token) {
        cudaStreamSynchronize(rt->stream);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" void inkling_runtime_destroy(void* handle) {
    if (!handle) return;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    cudaStreamSynchronize(rt->stream);
    cudaStreamDestroy(rt->stream);
    delete[] rt->lora_slots;
    delete rt;
}
