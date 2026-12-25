// Inkling-2-Mini Specialized Attention & State Kernels for GB10 (sm_121a) — Hill-Climb Round 2:
//   1. GQA-3 Shared-KV FlashDecoding Split-KV Paged Global Attention (256K-1M context!):
//      - 1 warp (32 lanes) per KV head, each lane holds 4 elements of head_dim=128 (loaded in ONE 64-bit uint2!)
//      - Computes ALL 3 GQA Q-heads simultaneously in registers while streaming K & V from LPDDR5X ONCE (3x less DRAM traffic!)
//      - ZERO `__syncthreads()` inside the KV token loop — pure register warp `__shfl_xor_sync` reductions!
//   2. GQA-3 Shared-KV SWA-1024 Ring-Buffer Attention (40 local visits, zero `__syncthreads()`)
//   3. Causal SConv4 with static + dynamic per-head taps + residual scaling (48 visits)
//   4. Attention Residuals DepthMix over normalized block stack (48 visits)

#include "inkling_sm121.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>

namespace inkling {

constexpr int HEAD_DIM = 128;
constexpr int NUM_Q_HEADS = 24;
constexpr int NUM_KV_HEADS = 8;
constexpr int GQA_RATIO = NUM_Q_HEADS / NUM_KV_HEADS; // 3
constexpr int PAGE_SIZE = 128;

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

// ---------------------------------------------------------------------------
// 1. GQA-3 Shared-KV FlashDecoding Split-KV Paged Global Attention (ZERO __syncthreads()!)
//    Grid: (NUM_KV_HEADS = 8, num_splits), Block: 32 threads (1 warp = 128 head_dim via 4 elems/lane)
//    Reads K & V ONCE for all 3 Q-heads -> 3x bandwidth reduction!
// ---------------------------------------------------------------------------
__global__ void paged_global_attn_split_stage1(
    const __nv_bfloat16* __restrict__ q,          // [24, 128]
    const float* __restrict__ rel_bias,           // [24, 1025]
    const __nv_bfloat16* __restrict__ k_pages,    // [num_pages, 128, 8, 128]
    const __nv_bfloat16* __restrict__ v_pages,    // [num_pages, 128, 8, 128]
    const int32_t* __restrict__ block_table,      // [num_seq_pages]
    int seq_len,
    int num_splits,
    float* __restrict__ partial_out,              // [24, num_splits, 128]
    float* __restrict__ partial_m,                // [24, num_splits]
    float* __restrict__ partial_l                 // [24, num_splits]
) {
    int kvh = blockIdx.x;    // [0, 8)
    int split = blockIdx.y;  // [0, num_splits)
    int lane = threadIdx.x;  // [0, 32) -> owns elements [lane*4 .. lane*4+3]
    float inv_sqrt_d = 1.0f / sqrtf((float)HEAD_DIM);

    // Load all 3 GQA Q-heads into registers (each lane holds 4 floats x 3 heads = 12 regs)
    float q0[3], q1[3], q2[3], q3[3];
    float m_run[3], l_run[3];
    float o0[3], o1[3], o2[3], o3[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int qh = kvh * 3 + g;
        uint2 qp = *reinterpret_cast<const uint2*>(q + qh * HEAD_DIM + lane * 4);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
        float2 qa = __bfloat1622float2(qb[0]);
        float2 qc = __bfloat1622float2(qb[1]);
        q0[g] = qa.x * inv_sqrt_d;
        q1[g] = qa.y * inv_sqrt_d;
        q2[g] = qc.x * inv_sqrt_d;
        q3[g] = qc.y * inv_sqrt_d;
        m_run[g] = -INFINITY;
        l_run[g] = 0.0f;
        o0[g] = o1[g] = o2[g] = o3[g] = 0.0f;
    }

    int total_pages = (seq_len + PAGE_SIZE - 1) / PAGE_SIZE;
    int pages_per_split = (total_pages + num_splits - 1) / num_splits;
    int p_start = split * pages_per_split;
    int p_end = min(total_pages, p_start + pages_per_split);

    for (int lp = p_start; lp < p_end; ++lp) {
        int phys_blk = block_table[lp];
        int tok_base = lp * PAGE_SIZE;
        int tok_end = min(seq_len, tok_base + PAGE_SIZE);
        const __nv_bfloat16* kb = k_pages + ((size_t)phys_blk * PAGE_SIZE * NUM_KV_HEADS * HEAD_DIM);
        const __nv_bfloat16* vb = v_pages + ((size_t)phys_blk * PAGE_SIZE * NUM_KV_HEADS * HEAD_DIM);

        for (int t = tok_base; t < tok_end; ++t) {
            int off = t - tok_base;
            size_t kv_off = ((size_t)off * NUM_KV_HEADS + kvh) * HEAD_DIM + lane * 4;

            // ONE vectorized 64-bit load of K (4x bf16) and ONE of V shared across ALL 3 Q-heads!
            uint2 kp = __ldg(reinterpret_cast<const uint2*>(kb + kv_off));
            uint2 vp = __ldg(reinterpret_cast<const uint2*>(vb + kv_off));
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
            float2 ka = __bfloat1622float2(k2[0]);
            float2 kc = __bfloat1622float2(k2[1]);
            float2 va = __bfloat1622float2(v2[0]);
            float2 vc = __bfloat1622float2(v2[1]);

            int dist = (seq_len - 1) - t;
            int r_idx = (dist < 1024) ? dist : 1024;

            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                int qh = kvh * 3 + g;
                float dot = fmaf(q0[g], ka.x, fmaf(q1[g], ka.y, fmaf(q2[g], kc.x, q3[g] * kc.y)));
                float score = warp_allreduce_sum(dot) + rel_bias[qh * 1025 + r_idx];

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
        float* dst = partial_out + ((size_t)qh * num_splits + split) * HEAD_DIM + lane * 4;
        dst[0] = o0[g]; dst[1] = o1[g]; dst[2] = o2[g]; dst[3] = o3[g];
        if (lane == 0) {
            partial_m[qh * num_splits + split] = m_run[g];
            partial_l[qh * num_splits + split] = l_run[g];
        }
    }
}

__global__ void paged_global_attn_split_stage2(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    int num_splits,
    __nv_bfloat16* __restrict__ out
) {
    int qh = blockIdx.x;
    int d = threadIdx.x;

    float m_max = 0.0f; // zero-sink logit
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, partial_m[qh * num_splits + s]);
    }
    float l_sum = expf(0.0f - m_max);
    float o_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = partial_m[qh * num_splits + s];
        if (ms > -INFINITY) {
            float w = expf(ms - m_max);
            l_sum += partial_l[qh * num_splits + s] * w;
            o_sum += partial_out[((size_t)qh * num_splits + s) * HEAD_DIM + d] * w;
        }
    }
    out[qh * HEAD_DIM + d] = __float2bfloat16(o_sum / l_sum);
}

// ---------------------------------------------------------------------------
// 2. GQA-3 Shared-KV SWA-1024 Ring-Buffer Attention (40 local visits, Hill-Climb R3!)
//    Grid: (8 KV heads, 8 splits = 64 blocks saturating all 48 SMs!), Block: 32 threads (1 warp)
//    Stage 1 processes 128 ring-buffer tokens per split with ZERO __syncthreads(), then Stage 2 merges!
// ---------------------------------------------------------------------------
__global__ void swa1024_attn_split_stage1(
    const __nv_bfloat16* __restrict__ q,
    const float* __restrict__ rel_bias,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    int cur_pos,
    int num_splits,
    float* __restrict__ partial_out, // [24, num_splits, 128]
    float* __restrict__ partial_m,   // [24, num_splits]
    float* __restrict__ partial_l    // [24, num_splits]
) {
    int kvh = blockIdx.x;    // [0, 8)
    int split = blockIdx.y;  // [0, num_splits)
    int lane = threadIdx.x;  // [0, 32)
    float inv_sqrt_d = 1.0f / sqrtf((float)HEAD_DIM);

    float q0[3], q1[3], q2[3], q3[3];
    float m_run[3], l_run[3];
    float o0[3], o1[3], o2[3], o3[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int qh = kvh * 3 + g;
        uint2 qp = *reinterpret_cast<const uint2*>(q + qh * HEAD_DIM + lane * 4);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
        float2 qa = __bfloat1622float2(qb[0]);
        float2 qc = __bfloat1622float2(qb[1]);
        q0[g] = qa.x * inv_sqrt_d;
        q1[g] = qa.y * inv_sqrt_d;
        q2[g] = qc.x * inv_sqrt_d;
        q3[g] = qc.y * inv_sqrt_d;
        m_run[g] = -INFINITY;
        l_run[g] = 0.0f;
        o0[g] = o1[g] = o2[g] = o3[g] = 0.0f;
    }

    int win_len = (cur_pos + 1 < 1024) ? (cur_pos + 1) : 1024;
    int win_start = cur_pos + 1 - win_len;
    int chunk = (win_len + num_splits - 1) / num_splits;
    int i_start = split * chunk;
    int i_end = min(win_len, i_start + chunk);

    for (int i = i_start; i < i_end; ++i) {
        int pos = win_start + i;
        // Physical SWA ring buffer holds 2048 slots (& 2047) while logical window stays 1024
        // so M<=8 writes and speculative rollbacks never clobber live slots in [cur_pos-1023..cur_pos].
        int ring_slot = pos & 2047;
        size_t kv_off = ((size_t)ring_slot * NUM_KV_HEADS + kvh) * HEAD_DIM + lane * 4;

        uint2 kp = __ldg(reinterpret_cast<const uint2*>(k_ring + kv_off));
        uint2 vp = __ldg(reinterpret_cast<const uint2*>(v_ring + kv_off));
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
        float2 ka = __bfloat1622float2(k2[0]);
        float2 kc = __bfloat1622float2(k2[1]);
        float2 va = __bfloat1622float2(v2[0]);
        float2 vc = __bfloat1622float2(v2[1]);
        int dist = cur_pos - pos;

        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            int qh = kvh * 3 + g;
            float dot = fmaf(q0[g], ka.x, fmaf(q1[g], ka.y, fmaf(q2[g], kc.x, q3[g] * kc.y)));
            float score = warp_allreduce_sum(dot) + rel_bias[qh * 1025 + dist];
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

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int qh = kvh * 3 + g;
        float* dst = partial_out + ((size_t)qh * num_splits + split) * HEAD_DIM + lane * 4;
        dst[0] = o0[g]; dst[1] = o1[g]; dst[2] = o2[g]; dst[3] = o3[g];
        if (lane == 0) {
            partial_m[qh * num_splits + split] = m_run[g];
            partial_l[qh * num_splits + split] = l_run[g];
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Causal SConv4 Decode Step (static + optional dynamic taps + residual)
// ---------------------------------------------------------------------------
__global__ void sconv4_decode_step_kernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ w_stat,
    const float* __restrict__ dyn_taps,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ dst,
    int C,
    int n_heads,
    float inv_sqrt_scale
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float h0 = state[c * 3 + 0];
    float h1 = state[c * 3 + 1];
    float h2 = state[c * 3 + 2];
    float x3 = __bfloat162float(cur[c]);

    float y = h0 * __bfloat162float(w_stat[c * 4 + 0])
            + h1 * __bfloat162float(w_stat[c * 4 + 1])
            + h2 * __bfloat162float(w_stat[c * 4 + 2])
            + x3 * __bfloat162float(w_stat[c * 4 + 3]);

    if (dyn_taps != nullptr) {
        int h = c / (C / n_heads);
        const float* d = dyn_taps + h * 4;
        y += x3 * d[0] + h2 * d[1] + h1 * d[2] + h0 * d[3];
    }

    dst[c] = __float2bfloat16((x3 + y) * inv_sqrt_scale);
    state[c * 3 + 0] = h1;
    state[c * 3 + 1] = h2;
    state[c * 3 + 2] = x3;
}

// ---------------------------------------------------------------------------
// 4. Attention Residuals DepthMix over B normalized block outputs + current state
// ---------------------------------------------------------------------------
__global__ void depth_mix_decode_kernel(
    const float* __restrict__ block_stack,
    const float* __restrict__ cur,
    const float* __restrict__ query,
    float* __restrict__ dst,
    int B,
    int Q,
    int hidden
) {
    int q = blockIdx.x;
    int tid = threadIdx.x;
    const float* qv = query + (size_t)q * hidden;

    constexpr int MAX_B = 8;
    float dot[MAX_B + 1];
    #pragma unroll
    for (int b = 0; b <= MAX_B; ++b) dot[b] = 0.0f;
    float cur_sq = 0.0f;

    for (int i = tid; i < hidden; i += blockDim.x) {
        float qi = qv[i];
        float xi = cur[i];
        cur_sq = fmaf(xi, xi, cur_sq);
        dot[B] = fmaf(xi, qi, dot[B]);
        for (int b = 0; b < B; ++b) {
            dot[b] = fmaf(block_stack[(size_t)b * hidden + i], qi, dot[b]);
        }
    }

    __shared__ float s_dot[MAX_B + 2];
    if (tid <= B + 1) s_dot[tid] = 0.0f;
    __syncthreads();

    for (int b = 0; b <= B; ++b) {
        float v = dot[b];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if ((tid & 31) == 0) atomicAdd(&s_dot[b], v);
    }
    for (int off = 16; off > 0; off >>= 1) cur_sq += __shfl_down_sync(0xFFFFFFFFu, cur_sq, off);
    if ((tid & 31) == 0) atomicAdd(&s_dot[B + 1], cur_sq);
    __syncthreads();

    __shared__ float s_w[MAX_B + 1];
    __shared__ float s_cur_inv_rms;
    if (tid == 0) {
        float inv_rms = rsqrtf(s_dot[B + 1] / (float)hidden + 1e-6f);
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
    for (int i = tid; i < hidden; i += blockDim.x) {
        float acc = (cur[i] * inv_rms) * s_w[B];
        for (int b = 0; b < B; ++b) {
            acc = fmaf(block_stack[(size_t)b * hidden + i], s_w[b], acc);
        }
        dst[(size_t)q * hidden + i] = acc;
    }
}

} // namespace inkling
