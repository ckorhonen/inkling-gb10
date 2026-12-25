// Inkling-2-Mini Specialized Attention & State Kernels for GB10 (sm_121a):
//   1. Paged Global Attention (8 visits, GQA 24Q/8KV, head_dim=128, relative-position bias +
//      per-query learned sink logit + log-scaling tau, FlashDecoding Split-KV for 256K-1M context!)
//   2. SWA-1024 Ring-Buffer Attention (40 local visits, fixed 1024-token ring buffer)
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

// ---------------------------------------------------------------------------
// 1. FlashDecoding Split-KV Paged Global Attention (256K-1M context ready!)
//    Each block handles one (q_head, kv_split) partition over the paged KV cache
//    and computes online-softmax (m_i, l_i, o_i) with Inkling-2-Mini relative bias + sink logit.
// ---------------------------------------------------------------------------
__global__ void paged_global_attn_split_stage1(
    const __nv_bfloat16* __restrict__ q,          // [24, 128] (already clipped & tau-scaled)
    const float* __restrict__ rel_bias,           // [24, 1025] (last entry = clamp for dist >= 1024, already sink-shifted)
    const __nv_bfloat16* __restrict__ k_pages,    // [num_pages, 128, 8, 128]
    const __nv_bfloat16* __restrict__ v_pages,    // [num_pages, 128, 8, 128]
    const int32_t* __restrict__ block_table,      // [num_seq_pages]
    int seq_len,
    int num_splits,
    float* __restrict__ partial_out,              // [24, num_splits, 128]
    float* __restrict__ partial_m,                // [24, num_splits]
    float* __restrict__ partial_l                 // [24, num_splits]
) {
    // 1 block = 128 threads (1 thread per head_dim element!) for one (q_head, split)
    int qh = blockIdx.x;
    int split = blockIdx.y;
    int d = threadIdx.x; // [0, 128)
    int kvh = qh / GQA_RATIO;

    float q_val = __bfloat162float(q[qh * HEAD_DIM + d]) * (1.0f / sqrtf((float)HEAD_DIM));

    int total_pages = (seq_len + PAGE_SIZE - 1) / PAGE_SIZE;
    int pages_per_split = (total_pages + num_splits - 1) / num_splits;
    int p_start = split * pages_per_split;
    int p_end = min(total_pages, p_start + pages_per_split);

    float m_running = -INFINITY;
    float l_running = 0.0f;
    float o_acc = 0.0f;

    __shared__ float s_reduce[4]; // 4 warps

    for (int lp = p_start; lp < p_end; ++lp) {
        int phys_blk = block_table[lp];
        int tok_base = lp * PAGE_SIZE;
        int tok_end = min(seq_len, tok_base + PAGE_SIZE);
        const __nv_bfloat16* kb = k_pages + ((size_t)phys_blk * PAGE_SIZE * NUM_KV_HEADS * HEAD_DIM);
        const __nv_bfloat16* vb = v_pages + ((size_t)phys_blk * PAGE_SIZE * NUM_KV_HEADS * HEAD_DIM);

        for (int t = tok_base; t < tok_end; ++t) {
            int off = t - tok_base;
            size_t kv_off = ((size_t)off * NUM_KV_HEADS + kvh) * HEAD_DIM + d;
            float k_val = __bfloat162float(__ldg(kb + kv_off));
            float prod = q_val * k_val;

            // 128-thread block reduction -> dot product
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                prod += __shfl_down_sync(0xFFFFFFFFu, prod, delta);
            }
            if ((d & 31) == 0) s_reduce[d >> 5] = prod;
            __syncthreads();

            float score = s_reduce[0] + s_reduce[1] + s_reduce[2] + s_reduce[3];
            int dist = (seq_len - 1) - t;
            int r_idx = (dist < 1024) ? dist : 1024;
            score += rel_bias[qh * 1025 + r_idx];

            float new_m = fmaxf(m_running, score);
            float exp_old = (m_running == -INFINITY) ? 0.0f : expf(m_running - new_m);
            float exp_cur = expf(score - new_m);
            float v_val = __bfloat162float(__ldg(vb + kv_off));

            o_acc = o_acc * exp_old + exp_cur * v_val;
            l_running = l_running * exp_old + exp_cur;
            m_running = new_m;
            __syncthreads();
        }
    }

    partial_out[((size_t)qh * num_splits + split) * HEAD_DIM + d] = o_acc;
    if (d == 0) {
        partial_m[qh * num_splits + split] = m_running;
        partial_l[qh * num_splits + split] = l_running;
    }
}

// Stage 2: Merge Split-KV partials + apply zero-sink denominator `(1.0 + sum_exp)`
__global__ void paged_global_attn_split_stage2(
    const float* __restrict__ partial_out, // [24, num_splits, 128]
    const float* __restrict__ partial_m,   // [24, num_splits]
    const float* __restrict__ partial_l,   // [24, num_splits]
    int num_splits,
    __nv_bfloat16* __restrict__ out        // [24, 128]
) {
    int qh = blockIdx.x;
    int d = threadIdx.x;

    // Zero sink has logit = 0.0f (since rel_bias already subtracted per-query sink logit)
    float m_max = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, partial_m[qh * num_splits + s]);
    }

    float l_sum = expf(0.0f - m_max); // zero-sink contribution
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
// 2. SWA-1024 Ring-Buffer Attention (40 local visits, fixed 1024 window)
// ---------------------------------------------------------------------------
__global__ void swa1024_attn_decode_kernel(
    const __nv_bfloat16* __restrict__ q,       // [24, 128]
    const float* __restrict__ rel_bias,        // [24, 1025]
    const __nv_bfloat16* __restrict__ k_ring,  // [1024, 8, 128]
    const __nv_bfloat16* __restrict__ v_ring,  // [1024, 8, 128]
    int cur_pos,
    __nv_bfloat16* __restrict__ out            // [24, 128]
) {
    int qh = blockIdx.x;
    int d = threadIdx.x;
    int kvh = qh / GQA_RATIO;
    float q_val = __bfloat162float(q[qh * HEAD_DIM + d]) * (1.0f / sqrtf((float)HEAD_DIM));

    int win_len = (cur_pos + 1 < 1024) ? (cur_pos + 1) : 1024;
    int win_start = cur_pos + 1 - win_len;

    float m_running = 0.0f; // include zero-sink directly
    float l_running = 1.0f;
    float o_acc = 0.0f;
    __shared__ float s_reduce[4];

    for (int i = 0; i < win_len; ++i) {
        int pos = win_start + i;
        int ring_slot = pos & 1023;
        size_t kv_off = ((size_t)ring_slot * NUM_KV_HEADS + kvh) * HEAD_DIM + d;
        float k_val = __bfloat162float(__ldg(k_ring + kv_off));
        float prod = q_val * k_val;

        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            prod += __shfl_down_sync(0xFFFFFFFFu, prod, delta);
        }
        if ((d & 31) == 0) s_reduce[d >> 5] = prod;
        __syncthreads();

        float score = s_reduce[0] + s_reduce[1] + s_reduce[2] + s_reduce[3];
        int dist = cur_pos - pos;
        score += rel_bias[qh * 1025 + dist];

        float new_m = fmaxf(m_running, score);
        float exp_old = expf(m_running - new_m);
        float exp_cur = expf(score - new_m);
        float v_val = __bfloat162float(__ldg(v_ring + kv_off));

        o_acc = o_acc * exp_old + exp_cur * v_val;
        l_running = l_running * exp_old + exp_cur;
        m_running = new_m;
        __syncthreads();
    }
    out[qh * HEAD_DIM + d] = __float2bfloat16(o_acc / l_running);
}

// ---------------------------------------------------------------------------
// 3. Causal SConv4 Decode Step (static + optional dynamic taps + residual)
// ---------------------------------------------------------------------------
__global__ void sconv4_decode_step_kernel(
    const __nv_bfloat16* __restrict__ cur,     // [C]
    const __nv_bfloat16* __restrict__ w_stat,  // [C, 4]
    const float* __restrict__ dyn_taps,        // [8, 4] or nullptr
    float* __restrict__ state,                 // [C, 3] (in-place updated)
    __nv_bfloat16* __restrict__ dst,           // [C]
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
    const float* __restrict__ block_stack, // [B, 2304] (already RMS-normalized)
    const float* __restrict__ cur,         // [2304]
    const float* __restrict__ query,       // [Q, 2304]
    float* __restrict__ dst,               // [Q, 2304]
    int B,
    int Q,
    int hidden
) {
    int q = blockIdx.x;
    int tid = threadIdx.x; // 256 threads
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

    // Warp reduce + atomic add into shared memory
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
