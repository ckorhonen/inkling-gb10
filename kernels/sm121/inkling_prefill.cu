// Fast M=256 Chunked Prefill Kernels & cuBLAS Tensor Core Launchers for GB10 (sm_121a) — R13-B
//
// Keeps M<=8 decode/verify CUDA graphs 100% untouched. Used for chunks of 9..=256 tokens during
// prompt prefill before finishing the tail 1..=8 tokens with `inkling_runtime_forward_batch`.
//
// Key design:
//   - Dense BF16 projections (QKV+R+Gate+Sink, Wo, loop controllers, router, LoRA) call cuBLAS
//     Tensor Cores (`cublasGemmEx`, CUBLAS_COMPUTE_32F) directly on resident BF16 weights.
//   - MoE experts (44 NVFP4 + 4 MXFP8) dequantize one active expert at a time into reusable
//     L2-resident BF16 staging buffers (10.6 MB w13 / 5.3 MB w2 inside GB10's 24 MiB L2!) and
//     multiply via `cublasGemmEx`.
//   - Flash-style tiled causal attention (shared 16-token KV tiles in 8 KB SMEM, zero-sink online
//     softmax, exact SWA-2048 ring & KV12S global KV support) writes outputs directly with no
//     split-stage2 scratch buffer.

#include "inkling_pico12_kv12.cuh"
#include "inkling_prefill.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <vector>

namespace inkling {

__device__ __constant__ float kPfE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float pf_decode_fp8_e4m3(uint8_t raw) {
    __nv_fp8_storage_t s = raw;
    return __half2float(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));
}

__device__ __forceinline__ float pf_decode_ue8m0(uint8_t raw) {
    return __int_as_float(static_cast<uint32_t>(raw) << 23);
}

__device__ __forceinline__ float pf_warp_allreduce(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    return v;
}

__device__ __forceinline__ float pf_situ_softcap(float g, float u) {
    float act = PF_GATE_CAP * tanhf(g / PF_GATE_CAP);
    float sig = 1.0f / (1.0f + expf(-g));
    float lin = PF_UP_CAP * tanhf(u / PF_UP_CAP);
    return (act * sig) * lin;
}

PrefillScratch* prefill_scratch_create() {
    auto* pf = new PrefillScratch{};
    cudaMalloc(&pf->d_toks, PF_MAX * sizeof(int32_t));
    cudaMalloc(&pf->d_cur, (size_t)PF_MAX * PF_HIDDEN * sizeof(float));
    cudaMalloc(&pf->d_prelude, (size_t)PF_MAX * PF_HIDDEN * sizeof(float));
    cudaMalloc(&pf->d_blocks, (size_t)8 * PF_MAX * PF_HIDDEN * sizeof(float));
    cudaMalloc(&pf->d_prelude_blk, (size_t)2 * PF_MAX * PF_HIDDEN * sizeof(float));
    cudaMalloc(&pf->d_bank, (size_t)4 * PF_MAX * PF_HIDDEN * sizeof(float));
    cudaMalloc(&pf->d_bank_out, (size_t)PF_MAX * PF_HIDDEN * sizeof(float));
    cudaMalloc(&pf->d_msgs, (size_t)4 * PF_MAX * PF_HIDDEN * sizeof(float));
    cudaMalloc(&pf->d_mixed, (size_t)3 * PF_MAX * PF_HIDDEN * sizeof(float));
    cudaMalloc(&pf->d_norm_q, (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_norm_k, (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_norm_v, (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_q, (size_t)PF_MAX * PF_Q_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_k, (size_t)PF_MAX * PF_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_v, (size_t)PF_MAX * PF_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_k_conv, (size_t)PF_MAX * PF_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_v_conv, (size_t)PF_MAX * PF_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_r, (size_t)PF_MAX * PF_REL_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_gate, (size_t)PF_MAX * PF_Q_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_sinks, (size_t)PF_MAX * PF_Q_HEADS * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_dyn_bf16, (size_t)PF_MAX * 32 * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_dyn_f32, (size_t)PF_MAX * 32 * sizeof(float));
    cudaMalloc(&pf->d_rel_bias, (size_t)PF_MAX * PF_Q_HEADS * 1025 * sizeof(float));
    cudaMalloc(&pf->d_attn_out, (size_t)PF_MAX * PF_Q_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_wo_out, (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_wo_conv, (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_ctrl_in, (size_t)PF_MAX * 2 * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_ctrl_mid, (size_t)PF_MAX * 64 * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_ctrl_f, (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_ctrl_g, (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_lora_mid, (size_t)PF_MAX * 64 * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_router_logits, (size_t)PF_MAX * PF_NUM_EXPERTS * sizeof(float));
    cudaMalloc(&pf->d_top8_ids, (size_t)PF_MAX * PF_TOP_K * sizeof(int32_t));
    cudaMalloc(&pf->d_top8_w, (size_t)PF_MAX * PF_TOP_K * sizeof(float));
    cudaMalloc(&pf->d_exp_tokens, (size_t)PF_MAX * PF_TOP_K * sizeof(int32_t));
    cudaMalloc(&pf->d_exp_weights, (size_t)PF_MAX * PF_TOP_K * sizeof(float));
    cudaMalloc(&pf->d_stage_w13_bf16, (size_t)(2 * PF_INTER) * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_stage_w2_bf16, (size_t)PF_HIDDEN * PF_INTER * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_exp_x, (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_exp_gu, (size_t)PF_MAX * (2 * PF_INTER) * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_exp_act, (size_t)PF_MAX * PF_INTER * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_exp_out, (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_moe_f32, (size_t)PF_MAX * PF_HIDDEN * sizeof(float));
    cudaMalloc(&pf->d_moe_out, (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_moe_conv, (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&pf->d_t_feats, (size_t)4 * PF_MAX * PF_HIDDEN * sizeof(float));
    return pf;
}

void prefill_scratch_destroy(PrefillScratch* pf) {
    if (!pf) return;
    cudaFree(pf->d_toks);
    cudaFree(pf->d_cur);
    cudaFree(pf->d_prelude);
    cudaFree(pf->d_blocks);
    cudaFree(pf->d_prelude_blk);
    cudaFree(pf->d_bank);
    cudaFree(pf->d_bank_out);
    cudaFree(pf->d_msgs);
    cudaFree(pf->d_mixed);
    cudaFree(pf->d_norm_q);
    cudaFree(pf->d_norm_k);
    cudaFree(pf->d_norm_v);
    cudaFree(pf->d_q);
    cudaFree(pf->d_k);
    cudaFree(pf->d_v);
    cudaFree(pf->d_k_conv);
    cudaFree(pf->d_v_conv);
    cudaFree(pf->d_r);
    cudaFree(pf->d_gate);
    cudaFree(pf->d_sinks);
    cudaFree(pf->d_dyn_bf16);
    cudaFree(pf->d_dyn_f32);
    cudaFree(pf->d_rel_bias);
    cudaFree(pf->d_attn_out);
    cudaFree(pf->d_wo_out);
    cudaFree(pf->d_wo_conv);
    cudaFree(pf->d_ctrl_in);
    cudaFree(pf->d_ctrl_mid);
    cudaFree(pf->d_ctrl_f);
    cudaFree(pf->d_ctrl_g);
    cudaFree(pf->d_lora_mid);
    cudaFree(pf->d_router_logits);
    cudaFree(pf->d_top8_ids);
    cudaFree(pf->d_top8_w);
    cudaFree(pf->d_exp_tokens);
    cudaFree(pf->d_exp_weights);
    cudaFree(pf->d_stage_w13_bf16);
    cudaFree(pf->d_stage_w2_bf16);
    cudaFree(pf->d_exp_x);
    cudaFree(pf->d_exp_gu);
    cudaFree(pf->d_exp_act);
    cudaFree(pf->d_exp_out);
    cudaFree(pf->d_moe_f32);
    cudaFree(pf->d_moe_out);
    cudaFree(pf->d_moe_conv);
    cudaFree(pf->d_t_feats);
    delete pf;
}

// Row-major Y[M, N] = beta * Y + alpha * X[M, K] @ W[N, K]^T via cuBLAS Tensor Cores
void pf_cublas_gemm_bf16(
    cublasHandle_t cublas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M, int N, int K,
    float alpha, float beta
) {
    cublasGemmEx(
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

static void pf_cublas_gemm_bf16_to_f32(
    cublasHandle_t cublas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float* y,
    int M, int N, int K
) {
    float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta,
        y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
    );
}

void pf_lora_sgmv(
    cublasHandle_t cublas,
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* mid,
    float scale,
    int M, int K, int N, int R
) {
    pf_cublas_gemm_bf16(cublas, x, a, mid, M, R, K, 1.0f, 0.0f);
    pf_cublas_gemm_bf16(cublas, mid, b, y, M, N, R, scale, 1.0f);
}

// ---------------------------------------------------------------------------
// Router: sigmoid + bias + top-8 selection (1 thread/token, tiny M<=256)
// ---------------------------------------------------------------------------
__global__ void pf_router_bias_sig_top8_kernel(
    const float* __restrict__ logits,     // [M, 128]
    const float* __restrict__ gate_bias,  // [128]
    int32_t* __restrict__ out_ids,        // [M, 8]
    float* __restrict__ out_w,            // [M, 8]
    int M
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const float* lr = logits + (size_t)m * PF_NUM_EXPERTS;
    float sig[PF_NUM_EXPERTS];
    float sel[PF_NUM_EXPERTS];
    bool used[PF_NUM_EXPERTS];
    for (int i = 0; i < PF_NUM_EXPERTS; ++i) {
        float s = 1.0f / (1.0f + expf(-lr[i]));
        sig[i] = s;
        sel[i] = s + gate_bias[i];
        used[i] = false;
    }
    float wsum = 0.0f;
    for (int k = 0; k < PF_TOP_K; ++k) {
        int best = 0;
        float best_v = -INFINITY;
        for (int i = 0; i < PF_NUM_EXPERTS; ++i) {
            if (!used[i] && sel[i] > best_v) {
                best_v = sel[i];
                best = i;
            }
        }
        used[best] = true;
        out_ids[m * PF_TOP_K + k] = best;
        out_w[m * PF_TOP_K + k] = sig[best];
        wsum += sig[best];
    }
    float inv = PF_ROUTE_SCALE / (wsum + 1e-20f);
    for (int k = 0; k < PF_TOP_K; ++k) out_w[m * PF_TOP_K + k] *= inv;
}

// ---------------------------------------------------------------------------
// L2-Staged NVFP4 / MXFP8 -> BF16 Dequantization Kernels
// ---------------------------------------------------------------------------
__device__ __forceinline__ __half2 pf_decode_e2m1x2_h2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2raw = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed), __NV_E2M1);
    return static_cast<__half2>(h2raw);
#else
    return __floats2half2_rn(kPfE2M1Lut[packed & 0x0F], kPfE2M1Lut[(packed >> 4) & 0x0F]);
#endif
}

// Each thread unpacks 32 weights (2 block-16s = 1 uint4 FP4 + 1 uchar2 FP8 scale -> 4 uint4 = 64 B BF16!)
// Uses Blackwell hardware PTX cvt.rn.f16x2.e2m1x2 (~2.5-3x faster than scalar LUT!).
__global__ void pf_dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ fp4,     // [rows, cols / 2]
    const uint8_t* __restrict__ scale,   // [rows, cols / 16]
    const float* __restrict__ amax,      // [128]
    int exp_id,
    float outer_denom,
    __nv_bfloat16* __restrict__ out_bf16,// [rows, cols]
    int rows, int cols
) {
    int total_pairs = rows * (cols >> 5);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    float gscale = (outer_denom > 0.0f) ? (__ldg(amax + exp_id) / outer_denom) : 1.0f;
    uchar2 ps = __ldg(reinterpret_cast<const uchar2*>(scale) + idx);
    float sc0 = pf_decode_fp8_e4m3(ps.x) * gscale;
    float sc1 = pf_decode_fp8_e4m3(ps.y) * gscale;
    uint4 packed = __ldg(reinterpret_cast<const uint4*>(fp4) + idx);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed);
    __nv_bfloat162 out2[16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 f0 = __half22float2(pf_decode_e2m1x2_h2(bytes[j]));
        float2 f1 = __half22float2(pf_decode_e2m1x2_h2(bytes[8 + j]));
        out2[j]     = __floats2bfloat162_rn(f0.x * sc0, f0.y * sc0);
        out2[8 + j] = __floats2bfloat162_rn(f1.x * sc1, f1.y * sc1);
    }
    uint4* dst = reinterpret_cast<uint4*>(out_bf16 + (size_t)idx * 32);
    const uint4* src = reinterpret_cast<const uint4*>(out2);
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
    dst[3] = src[3];
}

// Each thread unpacks 16 FP8 E4M3 weights (half of a block-32 UE8M0 group -> 16 BF16!)
__global__ void pf_dequant_mxfp8_to_bf16_kernel(
    const uint8_t* __restrict__ fp8,     // [rows, cols]
    const uint8_t* __restrict__ ue8m0,   // [rows, cols / 32]
    __nv_bfloat16* __restrict__ out_bf16,// [rows, cols]
    int rows, int cols
) {
    int total_hblks = rows * (cols >> 4);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_hblks) return;
    float sc = pf_decode_ue8m0(ue8m0[idx >> 1]);
    uint4 packed = *reinterpret_cast<const uint4*>(fp8 + (size_t)idx * 16);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed);
    __nv_bfloat16 out[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        out[j] = __float2bfloat16(pf_decode_fp8_e4m3(bytes[j]) * sc);
    }
    uint4* dst = reinterpret_cast<uint4*>(out_bf16 + (size_t)idx * 16);
    const uint4* src = reinterpret_cast<const uint4*>(out);
    dst[0] = src[0];
    dst[1] = src[1];
}

__global__ void pf_gather_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, 2304]
    const int32_t* __restrict__ token_ids,     // [M_e]
    __nv_bfloat16* __restrict__ dst,           // [M_e, 2304]
    int M_e
) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x; // uint4 index [0, 2304/8)
    if (t >= M_e || i >= PF_HIDDEN / 8) return;
    int m = token_ids[t];
    reinterpret_cast<uint4*>(dst + (size_t)t * PF_HIDDEN)[i] =
        reinterpret_cast<const uint4*>(x + (size_t)m * PF_HIDDEN)[i];
}

__global__ void pf_situ_softcap_interleaved_kernel(
    const __nv_bfloat16* __restrict__ gu, // [M_e, 2304] (even=gate, odd=up)
    __nv_bfloat16* __restrict__ act,      // [M_e, 1152]
    int M_e
) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M_e || i >= PF_INTER) return;
    const __nv_bfloat16* row = gu + (size_t)t * (2 * PF_INTER);
    float g = __bfloat162float(row[2 * i]);
    float u = __bfloat162float(row[2 * i + 1]);
    act[(size_t)t * PF_INTER + i] = __float2bfloat16(pf_situ_softcap(g, u));
}

__global__ void pf_scatter_add_f32_kernel(
    const __nv_bfloat16* __restrict__ exp_out, // [M_e, 2304]
    const int32_t* __restrict__ token_ids,     // [M_e]
    const float* __restrict__ weights,         // [M_e]
    float* __restrict__ moe_f32,               // [M, 2304]
    int M_e
) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M_e || i >= PF_HIDDEN) return;
    int m = token_ids[t];
    float w = weights[t];
    moe_f32[(size_t)m * PF_HIDDEN + i] += __bfloat162float(exp_out[(size_t)t * PF_HIDDEN + i]) * w;
}

__global__ void pf_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

void pf_run_moe_layer(
    cublasHandle_t cublas,
    PrefillScratch* pf,
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* gate_w,
    const float* gate_bias,
    bool is_mxfp8,
    const uint8_t* w13_fp4,
    const uint8_t* w13_scale,
    const float* w13_amax,
    float w13_outer_denom,
    const uint8_t* w2_fp4,
    const uint8_t* w2_scale,
    const float* w2_amax,
    float w2_outer_denom,
    __nv_bfloat16* moe_out_bf16,
    int M,
    cudaStream_t stream
) {
    // 1. Router GEMM via Tensor Cores + bias + sigmoid + top-8
    pf_cublas_gemm_bf16_to_f32(cublas, x_bf16, gate_w, pf->d_router_logits, M, PF_NUM_EXPERTS, PF_HIDDEN);
    pf_router_bias_sig_top8_kernel<<<(M + 63) / 64, 64, 0, stream>>>(
        pf->d_router_logits, gate_bias, pf->d_top8_ids, pf->d_top8_w, M);

    // 2. Copy tiny [M, 8] routing decisions (<= 8 KB) to host & build exact CSR expert buckets
    size_t n_pairs = (size_t)M * PF_TOP_K;
    cudaMemcpyAsync(pf->h_top8_ids, pf->d_top8_ids, n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(pf->h_top8_w, pf->d_top8_w, n_pairs * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    int counts[PF_NUM_EXPERTS] = {};
    for (size_t p = 0; p < n_pairs; ++p) {
        int e = pf->h_top8_ids[p];
        if (e >= 0 && e < PF_NUM_EXPERTS) counts[e]++;
    }
    int offsets[PF_NUM_EXPERTS + 1];
    offsets[0] = 0;
    for (int e = 0; e < PF_NUM_EXPERTS; ++e) offsets[e + 1] = offsets[e] + counts[e];
    int cursor[PF_NUM_EXPERTS];
    for (int e = 0; e < PF_NUM_EXPERTS; ++e) cursor[e] = offsets[e];
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < PF_TOP_K; ++k) {
            int e = pf->h_top8_ids[m * PF_TOP_K + k];
            int dst = cursor[e]++;
            pf->h_exp_tokens[dst] = m;
            pf->h_exp_weights[dst] = pf->h_top8_w[m * PF_TOP_K + k];
        }
    }

    cudaMemcpyAsync(pf->d_exp_tokens, pf->h_exp_tokens, n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(pf->d_exp_weights, pf->h_exp_weights, n_pairs * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemsetAsync(pf->d_moe_f32, 0, (size_t)M * PF_HIDDEN * sizeof(float), stream);

    // 3. Process each active expert asynchronously with L2-staged Tensor Core GEMMs
    int w13_hblks = (2 * PF_INTER) * (PF_HIDDEN / 16);
    int w2_hblks  = PF_HIDDEN * (PF_INTER / 16);
    int w13_pairs = w13_hblks >> 1;
    int w2_pairs  = w2_hblks >> 1;
    for (int e = 0; e < PF_NUM_EXPERTS; ++e) {
        int off = offsets[e];
        int me = offsets[e + 1] - off;
        if (me <= 0) continue;

        if (is_mxfp8) {
            const uint8_t* ew13 = w13_fp4 + (size_t)e * (2 * PF_INTER) * PF_HIDDEN;
            const uint8_t* es13 = w13_scale + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN / 32);
            pf_dequant_mxfp8_to_bf16_kernel<<<(w13_hblks + 255) / 256, 256, 0, stream>>>(
                ew13, es13, pf->d_stage_w13_bf16, 2 * PF_INTER, PF_HIDDEN);
        } else {
            const uint8_t* ew13 = w13_fp4 + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN / 2);
            const uint8_t* es13 = w13_scale + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN / 16);
            pf_dequant_nvfp4_to_bf16_kernel<<<(w13_pairs + 255) / 256, 256, 0, stream>>>(
                ew13, es13, w13_amax, e, w13_outer_denom, pf->d_stage_w13_bf16, 2 * PF_INTER, PF_HIDDEN);
        }

        pf_gather_bf16_kernel<<<dim3((PF_HIDDEN / 8 + 127) / 128, me), 128, 0, stream>>>(
            x_bf16, pf->d_exp_tokens + off, pf->d_exp_x, me);
        pf_cublas_gemm_bf16(cublas, pf->d_exp_x, pf->d_stage_w13_bf16, pf->d_exp_gu, me, 2 * PF_INTER, PF_HIDDEN, 1.0f, 0.0f);
        pf_situ_softcap_interleaved_kernel<<<dim3((PF_INTER + 255) / 256, me), 256, 0, stream>>>(
            pf->d_exp_gu, pf->d_exp_act, me);

        if (is_mxfp8) {
            const uint8_t* ew2 = w2_fp4 + (size_t)e * PF_HIDDEN * PF_INTER;
            const uint8_t* es2 = w2_scale + (size_t)e * PF_HIDDEN * (PF_INTER / 32);
            pf_dequant_mxfp8_to_bf16_kernel<<<(w2_hblks + 255) / 256, 256, 0, stream>>>(
                ew2, es2, pf->d_stage_w2_bf16, PF_HIDDEN, PF_INTER);
        } else {
            const uint8_t* ew2 = w2_fp4 + (size_t)e * PF_HIDDEN * (PF_INTER / 2);
            const uint8_t* es2 = w2_scale + (size_t)e * PF_HIDDEN * (PF_INTER / 16);
            pf_dequant_nvfp4_to_bf16_kernel<<<(w2_pairs + 255) / 256, 256, 0, stream>>>(
                ew2, es2, w2_amax, e, w2_outer_denom, pf->d_stage_w2_bf16, PF_HIDDEN, PF_INTER);
        }

        pf_cublas_gemm_bf16(cublas, pf->d_exp_act, pf->d_stage_w2_bf16, pf->d_exp_out, me, PF_HIDDEN, PF_INTER, 1.0f, 0.0f);
        pf_scatter_add_f32_kernel<<<dim3((PF_HIDDEN + 255) / 256, me), 256, 0, stream>>>(
            pf->d_exp_out, pf->d_exp_tokens + off, pf->d_exp_weights + off, pf->d_moe_f32, me);
    }

    int total = M * PF_HIDDEN;
    pf_f32_to_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(pf->d_moe_f32, moe_out_bf16, total);
}

// ---------------------------------------------------------------------------
// Flash-Style Shared-KV Causal Attention for Chunked Prefill (M <= 256)
//   - Grid: (8 KV heads, ceil(M / 8)), Block: 192 threads (6 warps: 3 GQA x 2 token-groups x 4)
//   - Exact zero-sink online softmax (m_run = 0.0f, l_run = 1.0f) -> direct write, no stage2!
// ---------------------------------------------------------------------------
template <int MR_SUB>
__global__ void pf_causal_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_bias,           // [M, 24, 1025]
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    int pos_base,
    int is_swa,
    int M,
    __nv_bfloat16* __restrict__ out               // [M, 24, 128]
) {
    int kvh = blockIdx.x;
    int q_blk = blockIdx.y; // covers [q_blk*8 .. q_blk*8+8)
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = warp_id % 3;
    int m_base = q_blk * (2 * MR_SUB) + (warp_id / 3) * MR_SUB;
    int qh = kvh * 3 + g;

    float inv_sqrt_d = rsqrtf((float)PF_HEAD_DIM);
    int blk_q_start = q_blk * (2 * MR_SUB);
    int blk_q_end = min(M, blk_q_start + 2 * MR_SUB);
    int win_start_min = is_swa ? max(0, pos_base + blk_q_start + 1 - 1024) : 0;
    int win_end_max = pos_base + blk_q_end;
    int p_first = win_start_min >> 7;
    int p_last = (win_end_max - 1) >> 7;

    float q0[MR_SUB], q1[MR_SUB], q2[MR_SUB], q3[MR_SUB];
    float m_run[MR_SUB], l_run[MR_SUB];
    float o0[MR_SUB], o1[MR_SUB], o2[MR_SUB], o3[MR_SUB];
    int cur_pos[MR_SUB];
    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int m = m_base + t;
        cur_pos[t] = pos_base + m;
        m_run[t] = 0.0f; // zero-sink!
        l_run[t] = 1.0f;
        o0[t] = o1[t] = o2[t] = o3[t] = 0.0f;
        if (m < M) {
            uint2 qp = *reinterpret_cast<const uint2*>(q + ((size_t)m * PF_Q_HEADS + qh) * PF_HEAD_DIM + lane * 4);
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

    for (int page = p_first; page <= p_last; ++page) {
        int p_start = max(win_start_min, page << 7);
        int p_end = min(win_end_max, (page + 1) << 7);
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
                    ? (size_t)(pos & PF_SWA_MASK)
                    : (block_table ? (((size_t)block_table[pos >> 7] << 7) | (size_t)(pos & 127)) : (size_t)pos);
                size_t kv_off = (slot * PF_KV_HEADS + kvh) * PF_HEAD_DIM + vi * 8;
                uint4 val = is_v
                    ? (is_swa ? __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off)) : ld_stream_evict_first_u4(v_cache + kv_off, l2_pol))
                    : (is_swa ? __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off)) : ld_stream_evict_first_u4(k_cache + kv_off, l2_pol));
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
                    if (m >= M) continue;
                    int dist = cur_pos[t] - pos;
                    if (dist < 0 || (is_swa && dist >= 1024)) continue;
                    int r_idx = (dist < 1024) ? dist : 1024;
                    float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                    float score = pf_warp_allreduce(dot) + rel_bias[((size_t)m * PF_Q_HEADS + qh) * 1025 + r_idx];

                    float new_m = fmaxf(m_run[t], score);
                    float exp_old = __expf(m_run[t] - new_m);
                    float exp_cur = __expf(score - new_m);
                    o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                    o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                    o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                    o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                    l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                    m_run[t] = new_m;
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int m = m_base + t;
        if (m >= M) continue;
        float inv_l = 1.0f / l_run[t];
        __nv_bfloat16* dst = out + ((size_t)m * PF_Q_HEADS + qh) * PF_HEAD_DIM + lane * 4;
        dst[0] = __float2bfloat16(o0[t] * inv_l);
        dst[1] = __float2bfloat16(o1[t] * inv_l);
        dst[2] = __float2bfloat16(o2[t] * inv_l);
        dst[3] = __float2bfloat16(o3[t] * inv_l);
    }
}

template <int MR_SUB>
__global__ void pf_causal_attn_kv12s_kernel(
    const __nv_bfloat16* __restrict__ q,
    const float* __restrict__ rel_bias,
    const Kv12sHead* __restrict__ k_heads,
    const Kv12sSpill* __restrict__ k_spills,
    const Kv12sHead* __restrict__ v_heads,
    const Kv12sSpill* __restrict__ v_spills,
    const int32_t* __restrict__ block_table,
    int pos_base,
    int M,
    __nv_bfloat16* __restrict__ out
) {
    int kvh = blockIdx.x;
    int q_blk = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = warp_id % 3;
    int m_base = q_blk * (2 * MR_SUB) + (warp_id / 3) * MR_SUB;
    int qh = kvh * 3 + g;

    float inv_sqrt_d = rsqrtf((float)PF_HEAD_DIM);
    int blk_q_start = q_blk * (2 * MR_SUB);
    int blk_q_end = min(M, blk_q_start + 2 * MR_SUB);
    int win_end_max = pos_base + blk_q_end;
    int p_last = (win_end_max - 1) >> 7;

    float q0[MR_SUB], q1[MR_SUB], q2[MR_SUB], q3[MR_SUB];
    float m_run[MR_SUB], l_run[MR_SUB];
    float o0[MR_SUB], o1[MR_SUB], o2[MR_SUB], o3[MR_SUB];
    int cur_pos[MR_SUB];
    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int m = m_base + t;
        cur_pos[t] = pos_base + m;
        m_run[t] = 0.0f;
        l_run[t] = 1.0f;
        o0[t] = o1[t] = o2[t] = o3[t] = 0.0f;
        if (m < M) {
            uint2 qp = *reinterpret_cast<const uint2*>(q + ((size_t)m * PF_Q_HEADS + qh) * PF_HEAD_DIM + lane * 4);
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

    for (int page = 0; page <= p_last; ++page) {
        int p_start = page << 7;
        int p_end = min(win_end_max, (page + 1) << 7);
        for (int t_base = p_start; t_base < p_end; t_base += 16) {
            int tile_len = min(16, p_end - t_base);
            int total_vec = tile_len * 16;
            for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
                bool is_v = idx >= total_vec;
                int idx2 = is_v ? (idx - total_vec) : idx;
                int ti = idx2 >> 4;
                int vi = idx2 & 15;
                int pos = t_base + ti;
                size_t slot = block_table ? (((size_t)block_table[pos >> 7] << 7) | (size_t)(pos & 127)) : (size_t)pos;
                size_t head_idx = slot * PF_KV_HEADS + kvh;
                uint4 val = is_v ? kv12s_load8_stream(v_heads, v_spills, head_idx, vi, l2_pol)
                                 : kv12s_load8_stream(k_heads, k_spills, head_idx, vi, l2_pol);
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
                    if (m >= M) continue;
                    int dist = cur_pos[t] - pos;
                    if (dist < 0) continue;
                    int r_idx = (dist < 1024) ? dist : 1024;
                    float dot = fmaf(q0[t], ka.x, fmaf(q1[t], ka.y, fmaf(q2[t], kc.x, q3[t] * kc.y)));
                    float score = pf_warp_allreduce(dot) + rel_bias[((size_t)m * PF_Q_HEADS + qh) * 1025 + r_idx];

                    float new_m = fmaxf(m_run[t], score);
                    float exp_old = __expf(m_run[t] - new_m);
                    float exp_cur = __expf(score - new_m);
                    o0[t] = fmaf(o0[t], exp_old, exp_cur * va.x);
                    o1[t] = fmaf(o1[t], exp_old, exp_cur * va.y);
                    o2[t] = fmaf(o2[t], exp_old, exp_cur * vc.x);
                    o3[t] = fmaf(o3[t], exp_old, exp_cur * vc.y);
                    l_run[t] = fmaf(l_run[t], exp_old, exp_cur);
                    m_run[t] = new_m;
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int t = 0; t < MR_SUB; ++t) {
        int m = m_base + t;
        if (m >= M) continue;
        float inv_l = 1.0f / l_run[t];
        __nv_bfloat16* dst = out + ((size_t)m * PF_Q_HEADS + qh) * PF_HEAD_DIM + lane * 4;
        dst[0] = __float2bfloat16(o0[t] * inv_l);
        dst[1] = __float2bfloat16(o1[t] * inv_l);
        dst[2] = __float2bfloat16(o2[t] * inv_l);
        dst[3] = __float2bfloat16(o3[t] * inv_l);
    }
}

void launch_pf_attn_bf16(
    const __nv_bfloat16* q, const float* rel_bias,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* block_table, int pos_base, int is_swa, int M,
    __nv_bfloat16* out, cudaStream_t stream
) {
    dim3 grid(PF_KV_HEADS, (M + 7) / 8);
    pf_causal_attn_bf16_kernel<4><<<grid, 192, 0, stream>>>(
        q, rel_bias, k_cache, v_cache, block_table, pos_base, is_swa, M, out);
}

void launch_pf_attn_kv12s(
    const __nv_bfloat16* q, const float* rel_bias,
    const Kv12sHead* k_heads, const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads, const Kv12sSpill* v_spills,
    const int32_t* block_table, int pos_base, int M,
    __nv_bfloat16* out, cudaStream_t stream
) {
    dim3 grid(PF_KV_HEADS, (M + 7) / 8);
    pf_causal_attn_kv12s_kernel<4><<<grid, 192, 0, stream>>>(
        q, rel_bias, k_heads, k_spills, v_heads, v_spills, block_table, pos_base, M, out);
}

} // namespace inkling
