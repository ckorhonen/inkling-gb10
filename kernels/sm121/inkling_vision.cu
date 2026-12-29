#include "inkling_vision.cuh"
#include <cmath>
#include <cstdio>
#include <cstring>

namespace inkling {

static inline void* vis_alloc_copy(const void* src, size_t bytes, cudaStream_t stream) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    if (cudaMemcpyAsync(p, src, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cudaFree(p);
        return nullptr;
    }
    return p;
}

static void vis_free_ws(VisionTowerGpu* vt) {
    if (!vt) return;
    cudaFree(vt->d_patches); vt->d_patches = nullptr;
    cudaFree(vt->d_hidden); vt->d_hidden = nullptr;
    cudaFree(vt->d_norm); vt->d_norm = nullptr;
    cudaFree(vt->d_q); vt->d_q = nullptr;
    cudaFree(vt->d_k); vt->d_k = nullptr;
    cudaFree(vt->d_v); vt->d_v = nullptr;
    cudaFree(vt->d_attn); vt->d_attn = nullptr;
    cudaFree(vt->d_proj); vt->d_proj = nullptr;
    cudaFree(vt->d_mlp); vt->d_mlp = nullptr;
    cudaFree(vt->d_merger_h); vt->d_merger_h = nullptr;
    cudaFree(vt->d_cos); vt->d_cos = nullptr;
    cudaFree(vt->d_sin); vt->d_sin = nullptr;
    cudaFree(vt->d_patches_f32); vt->d_patches_f32 = nullptr;
    vt->ws_max_s = 0;
}

static bool vis_ensure_ws(VisionTowerGpu* vt, int need_s) {
    if (vt->ws_max_s >= need_s) return true;
    int cap_s = (need_s < 1025) ? 1025 : need_s;
    int cap_tok = (cap_s - 1) / 4 + 1;
    vis_free_ws(vt);
    bool ok = true;
    ok = ok && (cudaMalloc(&vt->d_patches, (size_t)cap_s * VIS_PATCH_DIM * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok = ok && (cudaMalloc(&vt->d_hidden, (size_t)cap_s * VIS_HIDDEN * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok = ok && (cudaMalloc(&vt->d_norm, (size_t)cap_s * VIS_HIDDEN * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok = ok && (cudaMalloc(&vt->d_q, (size_t)cap_s * VIS_HIDDEN * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok = ok && (cudaMalloc(&vt->d_k, (size_t)cap_s * VIS_HIDDEN * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok = ok && (cudaMalloc(&vt->d_v, (size_t)cap_s * VIS_HIDDEN * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok = ok && (cudaMalloc(&vt->d_attn, (size_t)cap_s * VIS_HIDDEN * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok = ok && (cudaMalloc(&vt->d_proj, (size_t)cap_s * VIS_HIDDEN * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok = ok && (cudaMalloc(&vt->d_mlp, (size_t)cap_s * VIS_INTER * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok = ok && (cudaMalloc(&vt->d_merger_h, (size_t)cap_tok * VIS_PROJ_HIDDEN * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok = ok && (cudaMalloc(&vt->d_cos, (size_t)cap_s * VIS_HEAD_DIM * sizeof(float)) == cudaSuccess);
    ok = ok && (cudaMalloc(&vt->d_sin, (size_t)cap_s * VIS_HEAD_DIM * sizeof(float)) == cudaSuccess);
    ok = ok && (cudaMalloc(&vt->d_patches_f32, (size_t)cap_s * VIS_PATCH_DIM * sizeof(float)) == cudaSuccess);
    if (!ok) {
        vis_free_ws(vt);
        cudaGetLastError();
        return false;
    }
    vt->ws_max_s = cap_s;
    return true;
}

void vision_destroy(VisionTowerGpu* vt) {
    if (!vt) return;
    vis_free_ws(vt);
    cudaFree(vt->patch_embed_w);
    cudaFree(vt->pos_embed);
    cudaFree(vt->class_embed);
    cudaFree(vt->cls_pos_embed);
    cudaFree(vt->ln_pre_w);
    cudaFree(vt->ln_pre_b);
    for (int l = 0; l < VIS_LAYERS; ++l) {
        auto& L = vt->layers[l];
        cudaFree(L.ln1_w); cudaFree(L.ln1_b);
        cudaFree(L.q_w); cudaFree(L.q_b);
        cudaFree(L.k_w); cudaFree(L.k_b);
        cudaFree(L.v_w); cudaFree(L.v_b);
        cudaFree(L.o_w); cudaFree(L.o_b);
        cudaFree(L.ls1);
        cudaFree(L.ln2_w); cudaFree(L.ln2_b);
        cudaFree(L.fc1_w); cudaFree(L.fc1_b);
        cudaFree(L.fc2_w); cudaFree(L.fc2_b);
        cudaFree(L.ls2);
    }
    cudaFree(vt->proj_in_w);
    cudaFree(vt->proj_out_w);
    if (vt->cublas) cublasDestroy(vt->cublas);
    delete vt;
}

VisionTowerGpu* vision_create_and_init(const InklingVisionUploadRaw* up, cudaStream_t stream) {
    if (!up) return nullptr;
    auto* vt = new VisionTowerGpu();
    memset(vt, 0, sizeof(*vt));
    if (cublasCreate(&vt->cublas) != CUBLAS_STATUS_SUCCESS) {
        delete vt;
        return nullptr;
    }
    auto cp = [&](const void* src, size_t elems) -> __nv_bfloat16* {
        return static_cast<__nv_bfloat16*>(vis_alloc_copy(src, elems * sizeof(__nv_bfloat16), stream));
    };
    vt->patch_embed_w = cp(up->patch_embed_w, (size_t)VIS_HIDDEN * VIS_PATCH_DIM);
    vt->pos_embed = cp(up->pos_embed, (size_t)VIS_POS_GRID * VIS_POS_GRID * VIS_HIDDEN);
    vt->class_embed = cp(up->class_embed, VIS_HIDDEN);
    vt->cls_pos_embed = cp(up->cls_pos_embed, VIS_HIDDEN);
    vt->ln_pre_w = cp(up->ln_pre_w, VIS_HIDDEN);
    vt->ln_pre_b = cp(up->ln_pre_b, VIS_HIDDEN);
    vt->proj_in_w = cp(up->proj_in_w, (size_t)VIS_PROJ_HIDDEN * VIS_PROJ_HIDDEN);
    vt->proj_out_w = cp(up->proj_out_w, (size_t)VIS_OUT_HIDDEN * VIS_PROJ_HIDDEN);
    bool ok = vt->patch_embed_w && vt->pos_embed && vt->class_embed && vt->cls_pos_embed &&
              vt->ln_pre_w && vt->ln_pre_b && vt->proj_in_w && vt->proj_out_w;
    for (int l = 0; l < VIS_LAYERS && ok; ++l) {
        const auto& S = up->layers[l];
        auto& L = vt->layers[l];
        L.ln1_w = cp(S.ln1_w, VIS_HIDDEN); L.ln1_b = cp(S.ln1_b, VIS_HIDDEN);
        L.q_w = cp(S.q_w, (size_t)VIS_HIDDEN * VIS_HIDDEN); L.q_b = cp(S.q_b, VIS_HIDDEN);
        L.k_w = cp(S.k_w, (size_t)VIS_HIDDEN * VIS_HIDDEN); L.k_b = cp(S.k_b, VIS_HIDDEN);
        L.v_w = cp(S.v_w, (size_t)VIS_HIDDEN * VIS_HIDDEN); L.v_b = cp(S.v_b, VIS_HIDDEN);
        L.o_w = cp(S.o_w, (size_t)VIS_HIDDEN * VIS_HIDDEN); L.o_b = cp(S.o_b, VIS_HIDDEN);
        L.ls1 = cp(S.ls1, VIS_HIDDEN);
        L.ln2_w = cp(S.ln2_w, VIS_HIDDEN); L.ln2_b = cp(S.ln2_b, VIS_HIDDEN);
        L.fc1_w = cp(S.fc1_w, (size_t)VIS_INTER * VIS_HIDDEN); L.fc1_b = cp(S.fc1_b, VIS_INTER);
        L.fc2_w = cp(S.fc2_w, (size_t)VIS_HIDDEN * VIS_INTER); L.fc2_b = cp(S.fc2_b, VIS_HIDDEN);
        L.ls2 = cp(S.ls2, VIS_HIDDEN);
        ok = ok && L.ln1_w && L.ln1_b && L.q_w && L.q_b && L.k_w && L.k_b && L.v_w && L.v_b &&
             L.o_w && L.o_b && L.ls1 && L.ln2_w && L.ln2_b && L.fc1_w && L.fc1_b &&
             L.fc2_w && L.fc2_b && L.ls2;
    }
    if (!ok) {
        vision_destroy(vt);
        return nullptr;
    }
    vt->loaded = true;
    return vt;
}

static inline int vis_gemm_bf16(
    cublasHandle_t cublas,
    const __nv_bfloat16* x, // [M, K] row-major
    const __nv_bfloat16* w, // [N, K] row-major
    __nv_bfloat16* y,       // [M, N] row-major
    int M, int N, int K
) {
    const float alpha = 1.0f, beta = 0.0f;
    // Column-major C[N, M] = W^T[N, K] * X[K, M]
    cublasStatus_t st = cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta,
        y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -static_cast<int>(st);
}

__global__ void vis_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// Exact match to Inkling2VisionEmbeddings:
//   row 0: class_embed + cls_pos_embed
//   row 1+idx: patch_embed_out + bilinear(align_corners=False, padding="border") pos_embed in merge order
__global__ void vis_add_pos_and_cls_kernel(
    __nv_bfloat16* __restrict__ hidden, // [1 + n_patch, 1024]
    const __nv_bfloat16* __restrict__ pos_embed, // [32*32, 1024]
    const __nv_bfloat16* __restrict__ class_embed,
    const __nv_bfloat16* __restrict__ cls_pos_embed,
    int grid_h_tok, int grid_w_tok
) {
    int s = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= VIS_HIDDEN) return;
    if (s == 0) {
        float v = __bfloat162float(class_embed[c]) + __bfloat162float(cls_pos_embed[c]);
        hidden[c] = __float2bfloat16(v);
        return;
    }
    int within = s - 1;
    int in_col = within % VIS_MERGE;
    int in_row = (within / VIS_MERGE) % VIS_MERGE;
    int blk_col = (within / (VIS_MERGE * VIS_MERGE)) % grid_w_tok;
    int blk_row = within / (VIS_MERGE * VIS_MERGE * grid_w_tok);
    int row = blk_row * VIS_MERGE + in_row;
    int col = blk_col * VIS_MERGE + in_col;
    int ph = grid_h_tok * VIS_MERGE;
    int pw = grid_w_tok * VIS_MERGE;

    float src_h = ((float)row + 0.5f) * (float)VIS_POS_GRID / (float)ph - 0.5f;
    float src_w = ((float)col + 0.5f) * (float)VIS_POS_GRID / (float)pw - 0.5f;
    float fl_h = floorf(src_h);
    float fl_w = floorf(src_w);
    int h0 = max(0, min(VIS_POS_GRID - 1, (int)fl_h));
    int h1 = max(0, min(VIS_POS_GRID - 1, (int)fl_h + 1));
    int w0 = max(0, min(VIS_POS_GRID - 1, (int)fl_w));
    int w1 = max(0, min(VIS_POS_GRID - 1, (int)fl_w + 1));
    float wh0 = fmaxf(0.0f, 1.0f - fabsf(src_h - fl_h));
    float wh1 = fmaxf(0.0f, 1.0f - fabsf(src_h - fl_h - 1.0f));
    float ww0 = fmaxf(0.0f, 1.0f - fabsf(src_w - fl_w));
    float ww1 = fmaxf(0.0f, 1.0f - fabsf(src_w - fl_w - 1.0f));

    float p =
        (wh0 * ww0) * __bfloat162float(pos_embed[(h0 * VIS_POS_GRID + w0) * VIS_HIDDEN + c]) +
        (wh0 * ww1) * __bfloat162float(pos_embed[(h0 * VIS_POS_GRID + w1) * VIS_HIDDEN + c]) +
        (wh1 * ww0) * __bfloat162float(pos_embed[(h1 * VIS_POS_GRID + w0) * VIS_HIDDEN + c]) +
        (wh1 * ww1) * __bfloat162float(pos_embed[(h1 * VIS_POS_GRID + w1) * VIS_HIDDEN + c]);
    size_t off = (size_t)s * VIS_HIDDEN + c;
    hidden[off] = __float2bfloat16(__bfloat162float(hidden[off]) + p);
}

// Precompute 2D axial RoPE cos/sin [1 + n_patch, 64] matching Inkling2VisionRotaryEmbedding:
//   CLS at (h=0, w=0), patches at (h=row+1, w=col+1)
//   cat([freq_w, freq_h], dim=-1).repeat_interleave(2, dim=-1)
__global__ void vis_precompute_2d_rope_kernel(
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int grid_h_tok, int grid_w_tok
) {
    int s = blockIdx.x;
    int d = threadIdx.x; // 0..63
    if (d >= VIS_HEAD_DIM) return;
    int ph = 0, pw = 0;
    if (s > 0) {
        int within = s - 1;
        int in_col = within % VIS_MERGE;
        int in_row = (within / VIS_MERGE) % VIS_MERGE;
        int blk_col = (within / (VIS_MERGE * VIS_MERGE)) % grid_w_tok;
        int blk_row = within / (VIS_MERGE * VIS_MERGE * grid_w_tok);
        ph = blk_row * VIS_MERGE + in_row + 1;
        pw = blk_col * VIS_MERGE + in_col + 1;
    }
    int is_h = (d >= 32) ? 1 : 0;
    int k = (d & 31) >> 1; // 0..15 (interleaved pair index)
    float inv_freq = 1.0f / powf(VIS_ROPE_THETA, (float)(k * 2) / 32.0f);
    float angle = (float)(is_h ? ph : pw) * inv_freq;
    size_t off = (size_t)s * VIS_HEAD_DIM + d;
    cos_out[off] = cosf(angle);
    sin_out[off] = sinf(angle);
}

__global__ void vis_layernorm_bf16_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* y,
    int S
) {
    int s = blockIdx.x;
    if (s >= S) return;
    const __nv_bfloat16* xr = x + (size_t)s * VIS_HIDDEN;
    __nv_bfloat16* yr = y + (size_t)s * VIS_HIDDEN;
    __shared__ float sm[8];
    __shared__ float s_mean, s_inv;
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < VIS_HIDDEN; i += 256) sum += __bfloat162float(xr[i]);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, o);
    if ((tid & 31) == 0) sm[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
        if (tid == 0) s_mean = v / (float)VIS_HIDDEN;
    }
    __syncthreads();
    float mean = s_mean;
    float var = 0.0f;
    for (int i = tid; i < VIS_HIDDEN; i += 256) {
        float d = __bfloat162float(xr[i]) - mean;
        var += d * d;
    }
    for (int o = 16; o > 0; o >>= 1) var += __shfl_down_sync(0xFFFFFFFFu, var, o);
    if ((tid & 31) == 0) sm[tid >> 5] = var;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
        if (tid == 0) s_inv = rsqrtf(v / (float)VIS_HIDDEN + VIS_LN_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < VIS_HIDDEN; i += 256) {
        float norm = (__bfloat162float(xr[i]) - mean) * inv;
        yr[i] = __float2bfloat16(norm * __bfloat162float(w[i]) + __bfloat162float(b[i]));
    }
}

__global__ void vis_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ b,
    int M, int N
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (n < N && m < M) {
        size_t off = (size_t)m * N + n;
        y[off] = __float2bfloat16(__bfloat162float(y[off]) + __bfloat162float(b[n]));
    }
}

__global__ void vis_add_bias_gelu_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ b,
    int M, int N
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (n < N && m < M) {
        size_t off = (size_t)m * N + n;
        float x = __bfloat162float(y[off]) + (b ? __bfloat162float(b[n]) : 0.0f);
        float g = 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
        y[off] = __float2bfloat16(g);
    }
}

__global__ void vis_residual_ls_bias_kernel(
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ ls_gamma,
    int S
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int s = blockIdx.y;
    if (c < VIS_HIDDEN && s < S) {
        size_t off = (size_t)s * VIS_HIDDEN + c;
        float val = __bfloat162float(y[off]) + __bfloat162float(b[c]);
        res[off] = __float2bfloat16(__bfloat162float(res[off]) + __bfloat162float(ls_gamma[c]) * val);
    }
}

// Pairwise interleaved rotation (x1, x2) -> (-x2, x1) in FP32 matching rotate_pairwise()
__global__ void vis_apply_2d_rope_bias_kernel(
    __nv_bfloat16* __restrict__ x, // [S, 16, 64]
    const __nv_bfloat16* __restrict__ b, // [1024]
    const float* __restrict__ cos_t, // [S, 64]
    const float* __restrict__ sin_t, // [S, 64]
    int S
) {
    int s = blockIdx.x;
    int h = blockIdx.y;
    int p = threadIdx.x; // 0..31 (pair index)
    if (s >= S || h >= VIS_HEADS || p >= 32) return;
    int d0 = p * 2;
    int d1 = d0 + 1;
    size_t off = ((size_t)s * VIS_HEADS + h) * VIS_HEAD_DIM;
    float x0 = __bfloat162float(x[off + d0]) + __bfloat162float(b[h * VIS_HEAD_DIM + d0]);
    float x1 = __bfloat162float(x[off + d1]) + __bfloat162float(b[h * VIS_HEAD_DIM + d1]);
    float c0 = cos_t[(size_t)s * VIS_HEAD_DIM + d0];
    float s0 = sin_t[(size_t)s * VIS_HEAD_DIM + d0];
    float c1 = cos_t[(size_t)s * VIS_HEAD_DIM + d1];
    float s1 = sin_t[(size_t)s * VIS_HEAD_DIM + d1];
    x[off + d0] = __float2bfloat16(x0 * c0 - x1 * s0);
    x[off + d1] = __float2bfloat16(x1 * c1 + x0 * s1);
}

// Bidirectional 16-head SDPA (head_dim = 64, online FP32 softmax — works cleanly for ANY sequence length S)
__global__ void vis_bidir_attn_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int S
) {
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..63 (1 thread per head_dim element; warp-aligned across 2 warps)
    if (qi >= S || h >= VIS_HEADS) return;
    constexpr float SCALE = 0.125f; // 1/sqrt(64)
    __shared__ float sq[64];
    __shared__ float s_dot[64];
    __shared__ float s_state[2]; // [m, l]

    size_t qoff = ((size_t)qi * VIS_HEADS + h) * VIS_HEAD_DIM;
    float qv = __bfloat162float(q[qoff + tid]);
    sq[tid] = qv;
    if (tid == 0) { s_state[0] = -INFINITY; s_state[1] = 0.0f; }
    float acc = 0.0f;
    __syncthreads();

    for (int ki = 0; ki < S; ++ki) {
        size_t koff = ((size_t)ki * VIS_HEADS + h) * VIS_HEAD_DIM;
        float prod = sq[tid] * __bfloat162float(k[koff + tid]);
        // Reduce 64 elements across 2 warps
        for (int o = 16; o > 0; o >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, o);
        if ((tid & 31) == 0) s_dot[tid >> 5] = prod;
        __syncthreads();
        if (tid == 0) {
            float sc = (s_dot[0] + s_dot[1]) * SCALE;
            float m_old = s_state[0];
            float l_old = s_state[1];
            float m_new = fmaxf(m_old, sc);
            float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            float p = expf(sc - m_new);
            s_state[0] = m_new;
            s_state[1] = l_old * alpha + p;
            s_dot[2] = alpha;
            s_dot[3] = p;
        }
        __syncthreads();
        float alpha = s_dot[2];
        float p = s_dot[3];
        acc = acc * alpha + p * __bfloat162float(v[koff + tid]);
        __syncthreads();
    }
    out[qoff + tid] = __float2bfloat16(acc / s_state[1]);
}

int vision_encode_image_bf16(
    VisionTowerGpu* vt,
    const float* patches_host,
    int grid_h_tok,
    int grid_w_tok,
    __nv_bfloat16* out_dev,
    cudaStream_t stream
) {
    if (!vt || !vt->loaded || !patches_host || !out_dev || grid_h_tok <= 0 || grid_w_tok <= 0) return -1;
    int n_tok = grid_h_tok * grid_w_tok;
    int n_patch = n_tok * VIS_MERGE * VIS_MERGE;
    int S = 1 + n_patch;
    if (!vis_ensure_ws(vt, S)) return -2;

    cublasSetStream(vt->cublas, stream);
    cudaMemcpyAsync(vt->d_patches_f32, patches_host, (size_t)n_patch * VIS_PATCH_DIM * sizeof(float), cudaMemcpyHostToDevice, stream);
    size_t n_pf = (size_t)n_patch * VIS_PATCH_DIM;
    vis_f32_to_bf16_kernel<<<(n_pf + 255) / 256, 256, 0, stream>>>(vt->d_patches_f32, vt->d_patches, n_pf);

    // 1. Patch linear projection -> rows [1 .. n_patch] of d_hidden
    if (vis_gemm_bf16(vt->cublas, vt->d_patches, vt->patch_embed_w, vt->d_hidden + VIS_HIDDEN, n_patch, VIS_HIDDEN, VIS_PATCH_DIM) != 0) {
        return -3;
    }

    // 2. Class token + bilinear interpolated position embeddings + 2D axial RoPE cos/sin
    vis_add_pos_and_cls_kernel<<<dim3(S, (VIS_HIDDEN + 255) / 256), 256, 0, stream>>>(
        vt->d_hidden, vt->pos_embed, vt->class_embed, vt->cls_pos_embed, grid_h_tok, grid_w_tok);
    vis_precompute_2d_rope_kernel<<<S, VIS_HEAD_DIM, 0, stream>>>(vt->d_cos, vt->d_sin, grid_h_tok, grid_w_tok);

    // 3. ln_pre
    vis_layernorm_bf16_kernel<<<S, 256, 0, stream>>>(vt->d_hidden, vt->ln_pre_w, vt->ln_pre_b, vt->d_hidden, S);

    // 4. 23 ViT encoder blocks
    for (int l = 0; l < VIS_LAYERS; ++l) {
        const auto& L = vt->layers[l];
        vis_layernorm_bf16_kernel<<<S, 256, 0, stream>>>(vt->d_hidden, L.ln1_w, L.ln1_b, vt->d_norm, S);
        if (vis_gemm_bf16(vt->cublas, vt->d_norm, L.q_w, vt->d_q, S, VIS_HIDDEN, VIS_HIDDEN) != 0) return -4;
        if (vis_gemm_bf16(vt->cublas, vt->d_norm, L.k_w, vt->d_k, S, VIS_HIDDEN, VIS_HIDDEN) != 0) return -4;
        if (vis_gemm_bf16(vt->cublas, vt->d_norm, L.v_w, vt->d_v, S, VIS_HIDDEN, VIS_HIDDEN) != 0) return -4;

        vis_apply_2d_rope_bias_kernel<<<dim3(S, VIS_HEADS), 32, 0, stream>>>(vt->d_q, L.q_b, vt->d_cos, vt->d_sin, S);
        vis_apply_2d_rope_bias_kernel<<<dim3(S, VIS_HEADS), 32, 0, stream>>>(vt->d_k, L.k_b, vt->d_cos, vt->d_sin, S);
        vis_add_bias_bf16_kernel<<<dim3((VIS_HIDDEN + 255) / 256, S), 256, 0, stream>>>(vt->d_v, L.v_b, S, VIS_HIDDEN);

        vis_bidir_attn_kernel<<<dim3(S, VIS_HEADS), VIS_HEAD_DIM, 0, stream>>>(vt->d_q, vt->d_k, vt->d_v, vt->d_attn, S);
        if (vis_gemm_bf16(vt->cublas, vt->d_attn, L.o_w, vt->d_proj, S, VIS_HIDDEN, VIS_HIDDEN) != 0) return -4;
        vis_residual_ls_bias_kernel<<<dim3((VIS_HIDDEN + 255) / 256, S), 256, 0, stream>>>(vt->d_hidden, vt->d_proj, L.o_b, L.ls1, S);

        vis_layernorm_bf16_kernel<<<S, 256, 0, stream>>>(vt->d_hidden, L.ln2_w, L.ln2_b, vt->d_norm, S);
        if (vis_gemm_bf16(vt->cublas, vt->d_norm, L.fc1_w, vt->d_mlp, S, VIS_INTER, VIS_HIDDEN) != 0) return -4;
        vis_add_bias_gelu_bf16_kernel<<<dim3((VIS_INTER + 255) / 256, S), 256, 0, stream>>>(vt->d_mlp, L.fc1_b, S, VIS_INTER);
        if (vis_gemm_bf16(vt->cublas, vt->d_mlp, L.fc2_w, vt->d_proj, S, VIS_HIDDEN, VIS_INTER) != 0) return -4;
        vis_residual_ls_bias_kernel<<<dim3((VIS_HIDDEN + 255) / 256, S), 256, 0, stream>>>(vt->d_hidden, vt->d_proj, L.fc2_b, L.ls2, S);
    }

    // 5. Spatial 2x2 merge (patches are already in 2x2 merge-block order!) -> proj_in -> exact GELU -> proj_out
    const __nv_bfloat16* merged_ptr = vt->d_hidden + VIS_HIDDEN; // [n_tok, 4096]
    if (vis_gemm_bf16(vt->cublas, merged_ptr, vt->proj_in_w, vt->d_merger_h, n_tok, VIS_PROJ_HIDDEN, VIS_PROJ_HIDDEN) != 0) return -5;
    vis_add_bias_gelu_bf16_kernel<<<dim3((VIS_PROJ_HIDDEN + 255) / 256, n_tok), 256, 0, stream>>>(vt->d_merger_h, nullptr, n_tok, VIS_PROJ_HIDDEN);
    if (vis_gemm_bf16(vt->cublas, vt->d_merger_h, vt->proj_out_w, out_dev, n_tok, VIS_OUT_HIDDEN, VIS_PROJ_HIDDEN) != 0) return -5;

    cudaError_t err = cudaPeekAtLastError();
    return (err == cudaSuccess) ? 0 : -static_cast<int>(err);
}

} // namespace inkling
