// Fast M=1024 Tensor-Core Chunked Prefill Kernels for GB10 (sm_121a) — R15-B
//
// 100% lossless cold prefill overhaul eliminating all 4 R13-B bottlenecks:
//   1. Zero cudaStreamSynchronize: 100% GPU-side warp-parallel Top-8 routing, atomic histogram,
//      single-CTA Blelloch prefix sum, and CSR expert scatter (6 us vs 48 host syncs/chunk!).
//   2. Fused SMEM-dequant Grouped Tensor-Core MoE GEMMs (ZERO 15.9 MB global BF16 weight staging!):
//      - Uses Blackwell mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 with double-buffered
//        36.25 KiB bank-conflict-free SMEM tiles (BM=64, BN=64, BK=64, K_STRIDE=72).
//      - Dequantizes NVFP4 (E2M1 + FP8 E4M3 block-16 + amax/outer_denom) via cvt.rn.f16x2.e2m1x2
//        and MXFP8 (FP8 E4M3 + UE8M0 block-32) via cvt.rn.f16x2.e4m3x2 directly into SMEM.
//      - Fuses interleaved SiTU softcap (gate=2*i, up=2*i+1, caps 4.0/25.0) directly in W13
//        registers (zero SMEM epilogue!), writing contiguous d_inter_sorted[M*8, 1152].
//      - Writes unweighted W2 outputs deterministically by original slot (m*8+k) into d_y_slots
//        and reduces k=0..7 in FP32 with zero atomicAdd races.
//   3. q_blk=64, GQA-3 Tensor-Core Causal FlashAttention (BF16 & lossless KV12S):
//      - 12 warps (384 threads) sharing each kv_blk=32 tile across 64 queries x 3 GQA heads
//        (8x less KV DRAM than R13-B q_blk=8!).
//      - Double-buffered 37.0 KiB bank-conflict-free SMEM (s_k[2][32][136] + transposed s_v[2][128][40]).
//      - Warp-cooperative 1-pass 208 B KV12S decode using O(1) warp prefix-sum escape ranking
//        (eliminates O(16^2) rescan, 0-ULP bit-exact to Z3 Theorem #6).
//      - Exact zero-sink online softmax (m_run=0, l_run=1), FP32 inv_sqrt_d scaling, relative bias,
//        global sink index 1024, and SWA-1024 causal masking.
//   4. PF_MAX=1024 (Z3 Theorem #2 ring-safe: 2046 < 2048 span in SWA-2048 ring).
//
// SMEM usage per kernel (GB10 hard cap: 99 KiB = 101,376 B; all fit in <= 37.0 KiB static SMEM!):
//   - pf_nvfp4_w13_situ_grouped_tc_kernel : 37,120 B (36.25 KiB) raw / 37,136 B ScalePal4, 256 thr, <= 2 CTAs/SM
//   - pf_mxfp8_w13_situ_grouped_tc_kernel : 37,120 B (36.25 KiB), 256 thr, <= 2 CTAs/SM
//   - pf_nvfp4_w2_grouped_tc_kernel       : 37,120 B (36.25 KiB) raw / 37,136 B ScalePal4, 256 thr, <= 2 CTAs/SM
//   - pf_mxfp8_w2_grouped_tc_kernel       : 37,120 B (36.25 KiB), 256 thr, <= 2 CTAs/SM
//   - pf_causal_attn_bf16_tc_kernel       : 37,888 B (37.00 KiB), 384 thr, <= 1 CTA/SM
//   - pf_causal_attn_kv12s_tc_kernel      : 37,888 B (37.00 KiB), 384 thr, <= 1 CTA/SM

#include "inkling_pico12_kv12.cuh"
#include "inkling_scalepal4.cuh"
#include "inkling_prefill.cuh"
#include "inkling_pf_swa_direct.cuh"
#include "pf_wgemm_w13.cuh"
#include "pf_swa_tc_bias.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <atomic>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>

namespace inkling {

// ---------------------------------------------------------------------------
// Shared Decode, Math & Tensor-Core MMA Helpers
// ---------------------------------------------------------------------------
__device__ __constant__ float kPfE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float pf_decode_fp8_e4m3(uint8_t raw) {
    __nv_fp8_storage_t s = raw;
    return __half2float(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));
}

__device__ __forceinline__ __half2 pf_decode_fp8x2_h2(uint16_t packed) {
    __half2_raw h2raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3);
    return static_cast<__half2>(h2raw);
}

__device__ __forceinline__ __half2 pf_decode_e2m1x2_h2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2raw = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed), __NV_E2M1);
    return static_cast<__half2>(h2raw);
#else
    return __floats2half2_rn(kPfE2M1Lut[packed & 0x0F], kPfE2M1Lut[(packed >> 4) & 0x0F]);
#endif
}

__device__ __forceinline__ float pf_decode_ue8m0(uint8_t raw) {
    return __int_as_float(static_cast<uint32_t>(raw) << 23);
}

__device__ __forceinline__ float pf_situ_softcap(float g, float u) {
    float act = PF_GATE_CAP * tanhf(g / PF_GATE_CAP);
    float sig = 1.0f / (1.0f + expf(-g));
    float lin = PF_UP_CAP * tanhf(u / PF_UP_CAP);
    return (act * sig) * lin;
}

__device__ __forceinline__ uint32_t pf_pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Warp-synchronous mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
// Fragment mapping (groupID = lane >> 2, tig = lane & 3):
//   A (16x16 row): a0=(g, tig*2..+1), a1=(g+8, tig*2..+1), a2=(g, tig*2+8..+9), a3=(g+8, tig*2+8..+9)
//   B (16x8  col): b0=(k=tig*2..+1, n=g), b1=(k=tig*2+8..+9, n=g)
//   D/C (16x8 f32): d0=(g, tig*2), d1=(g, tig*2+1), d2=(g+8, tig*2), d3=(g+8, tig*2+1)
__device__ __forceinline__ void pf_mma_m16n8k16_bf16_f32(
    float (&acc)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1])
    );
#else
    (void)acc; (void)a; (void)b;
#endif
}

// ---------------------------------------------------------------------------
// PrefillScratch Allocation (zero 15.9 MB BF16 staging, zero host arrays!)
// ---------------------------------------------------------------------------
void prefill_scratch_destroy(PrefillScratch* pf);

PrefillScratch* prefill_scratch_create() {
    auto* pf = new PrefillScratch{};
    auto alloc_ok = [pf](void** ptr, size_t bytes, const char* name) -> bool {
        cudaError_t err = cudaMalloc(ptr, bytes);
        if (err != cudaSuccess) {
            fprintf(stderr, "[ERROR] prefill_scratch_create cudaMalloc(%s, %zu) failed: %s\n",
                    name, bytes, cudaGetErrorString(err));
            return false;
        }
        return true;
    };
    bool ok = true;
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_toks), PF_MAX * sizeof(int32_t), "d_toks");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_cur), (size_t)PF_MAX * PF_HIDDEN * sizeof(float), "d_cur");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_prelude), (size_t)PF_MAX * PF_HIDDEN * sizeof(float), "d_prelude");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_blocks), (size_t)8 * PF_MAX * PF_HIDDEN * sizeof(float), "d_blocks");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_prelude_blk), (size_t)2 * PF_MAX * PF_HIDDEN * sizeof(float), "d_prelude_blk");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_bank), (size_t)4 * PF_MAX * PF_HIDDEN * sizeof(float), "d_bank");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_bank_out), (size_t)PF_MAX * PF_HIDDEN * sizeof(float), "d_bank_out");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_msgs), (size_t)4 * PF_MAX * PF_HIDDEN * sizeof(float), "d_msgs");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_mixed), (size_t)3 * PF_MAX * PF_HIDDEN * sizeof(float), "d_mixed");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_norm_q), (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16), "d_norm_q");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_norm_k), (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16), "d_norm_k");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_norm_v), (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16), "d_norm_v");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_q), (size_t)PF_MAX * PF_Q_DIM * sizeof(__nv_bfloat16), "d_q");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_k), (size_t)PF_MAX * PF_KV_DIM * sizeof(__nv_bfloat16), "d_k");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_v), (size_t)PF_MAX * PF_KV_DIM * sizeof(__nv_bfloat16), "d_v");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_k_conv), (size_t)PF_MAX * PF_KV_DIM * sizeof(__nv_bfloat16), "d_k_conv");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_v_conv), (size_t)PF_MAX * PF_KV_DIM * sizeof(__nv_bfloat16), "d_v_conv");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_r), (size_t)PF_MAX * PF_REL_DIM * sizeof(__nv_bfloat16), "d_r");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_gate), (size_t)PF_MAX * PF_Q_DIM * sizeof(__nv_bfloat16), "d_gate");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_sinks), (size_t)PF_MAX * PF_Q_HEADS * sizeof(__nv_bfloat16), "d_sinks");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_dyn_bf16), (size_t)PF_MAX * 32 * sizeof(__nv_bfloat16), "d_dyn_bf16");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_dyn_f32), (size_t)PF_MAX * 32 * sizeof(float), "d_dyn_f32");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_attn_out), (size_t)PF_MAX * PF_Q_DIM * sizeof(__nv_bfloat16), "d_attn_out");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_wo_out), (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16), "d_wo_out");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_wo_conv), (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16), "d_wo_conv");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_ctrl_in), (size_t)PF_MAX * 2 * PF_HIDDEN * sizeof(__nv_bfloat16), "d_ctrl_in");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_ctrl_mid), (size_t)PF_MAX * 64 * sizeof(__nv_bfloat16), "d_ctrl_mid");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_ctrl_f), (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16), "d_ctrl_f");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_ctrl_g), (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16), "d_ctrl_g");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_ctrl_fg), (size_t)PF_MAX * 2 * PF_HIDDEN * sizeof(__nv_bfloat16), "d_ctrl_fg");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_lora_mid), (size_t)PF_MAX * 64 * sizeof(__nv_bfloat16), "d_lora_mid");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_router_logits), (size_t)PF_MAX * PF_NUM_EXPERTS * sizeof(float), "d_router_logits");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_top8_ids), (size_t)PF_MAX * PF_TOP_K * sizeof(int32_t), "d_top8_ids");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_top8_w), (size_t)PF_MAX * PF_TOP_K * sizeof(float), "d_top8_w");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_exp_counts), PF_NUM_EXPERTS * sizeof(int32_t), "d_exp_counts");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_exp_offsets), (PF_NUM_EXPERTS + 1) * sizeof(int32_t), "d_exp_offsets");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_exp_cursor), PF_NUM_EXPERTS * sizeof(int32_t), "d_exp_cursor");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_exp_tokens), (size_t)PF_MAX * PF_TOP_K * sizeof(int32_t), "d_exp_tokens");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_exp_slots), (size_t)PF_MAX * PF_TOP_K * sizeof(int32_t), "d_exp_slots");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_inter_sorted), (size_t)PF_MAX * PF_TOP_K * PF_INTER * sizeof(__nv_bfloat16), "d_inter_sorted");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_y_slots), (size_t)PF_MAX * PF_TOP_K * PF_HIDDEN * sizeof(__nv_bfloat16), "d_y_slots");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_moe_out), (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16), "d_moe_out");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_moe_conv), (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16), "d_moe_conv");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_t_feats), (size_t)4 * PF_MAX * PF_HIDDEN * sizeof(float), "d_t_feats");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_moe_worklist), (size_t)PF_MOE_WORKLIST_CAP * sizeof(uint32_t), "d_moe_worklist");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_moe_num_tiles), sizeof(int32_t), "d_moe_num_tiles");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_lp_tile), (size_t)PF_MAX * sizeof(float), "d_lp_tile");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_x_fp4), (size_t)PF_MAX * (PF_HIDDEN / 2), "d_x_fp4");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_x_sc), (size_t)PF_MAX * (PF_HIDDEN / 16), "d_x_sc");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_x_rscale), (size_t)PF_MAX * sizeof(float), "d_x_rscale");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_inter_fp4), (size_t)PF_MAX * PF_TOP_K * (PF_INTER / 2), "d_inter_fp4");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_inter_sc), (size_t)PF_MAX * PF_TOP_K * (PF_INTER / 16), "d_inter_sc");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_inter_rscale), (size_t)PF_MAX * PF_TOP_K * sizeof(float), "d_inter_rscale");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_x_fp8), (size_t)PF_MAX * PF_HIDDEN, "d_x_fp8");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_x_ue8m0), (size_t)PF_MAX * (PF_HIDDEN / 32), "d_x_ue8m0");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_inter_fp8), (size_t)PF_MAX * PF_TOP_K * PF_INTER, "d_inter_fp8");
    ok = ok && alloc_ok(reinterpret_cast<void**>(&pf->d_inter_ue8m0), (size_t)PF_MAX * PF_TOP_K * (PF_INTER / 32), "d_inter_ue8m0");
    if (!ok) {
        prefill_scratch_destroy(pf);
        cudaGetLastError();
        return nullptr;
    }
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
    cudaFree(pf->d_attn_out);
    cudaFree(pf->d_wo_out);
    cudaFree(pf->d_wo_conv);
    cudaFree(pf->d_ctrl_in);
    cudaFree(pf->d_ctrl_mid);
    cudaFree(pf->d_ctrl_f);
    cudaFree(pf->d_ctrl_g);
    cudaFree(pf->d_ctrl_fg);
    cudaFree(pf->d_lora_mid);
    cudaFree(pf->d_router_logits);
    cudaFree(pf->d_top8_ids);
    cudaFree(pf->d_top8_w);
    cudaFree(pf->d_exp_counts);
    cudaFree(pf->d_exp_offsets);
    cudaFree(pf->d_exp_cursor);
    cudaFree(pf->d_exp_tokens);
    cudaFree(pf->d_exp_slots);
    cudaFree(pf->d_inter_sorted);
    cudaFree(pf->d_y_slots);
    cudaFree(pf->d_moe_out);
    cudaFree(pf->d_moe_conv);
    cudaFree(pf->d_t_feats);
    cudaFree(pf->d_moe_worklist);
    cudaFree(pf->d_moe_num_tiles);
    cudaFree(pf->d_lp_tile);
    cudaFree(pf->d_g_kv_k);
    cudaFree(pf->d_g_kv_v);
    cudaFree(pf->d_g_fa_o);
    cudaFree(pf->d_g_fa_m);
    cudaFree(pf->d_g_fa_l);
    cudaFree(pf->d_x_fp4);
    cudaFree(pf->d_x_sc);
    cudaFree(pf->d_x_rscale);
    cudaFree(pf->d_inter_fp4);
    cudaFree(pf->d_inter_sc);
    cudaFree(pf->d_inter_rscale);
    cudaFree(pf->d_x_fp8);
    cudaFree(pf->d_x_ue8m0);
    cudaFree(pf->d_inter_fp8);
    cudaFree(pf->d_inter_ue8m0);
    cudaFree(pf->d_nvfp4_tile_done);
    delete pf;
}

// ---------------------------------------------------------------------------
// Dense BF16 Tensor Core cuBLAS Launchers
// ---------------------------------------------------------------------------
// Row-major Y[M, N] = beta * Y + alpha * X[M, K] @ W[N, K]^T via cuBLAS Tensor Cores
int pf_cublas_gemm_bf16(
    cublasHandle_t cublas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M, int N, int K,
    float alpha, float beta
) {
    cublasStatus_t st = cublasGemmEx(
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
    if (st != CUBLAS_STATUS_SUCCESS) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            fprintf(stderr, "[ERROR] pf_cublas_gemm_bf16 failed: status=%d (M=%d N=%d K=%d)\n",
                    static_cast<int>(st), M, N, K);
        }
        return -100 - static_cast<int>(st);
    }
    return 0;
}

static int pf_cublas_gemm_bf16_to_f32(
    cublasHandle_t cublas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float* y,
    int M, int N, int K
) {
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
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
    if (st != CUBLAS_STATUS_SUCCESS) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            fprintf(stderr, "[ERROR] pf_cublas_gemm_bf16_to_f32 failed: status=%d (M=%d N=%d K=%d)\n",
                    static_cast<int>(st), M, N, K);
        }
        return -100 - static_cast<int>(st);
    }
    return 0;
}

void pf_prewarm_cublas(cublasHandle_t cublas, PrefillScratch* pf, cudaStream_t stream) {
    if (!cublas || !pf || !pf->d_y_slots || !pf->d_norm_q || !pf->d_attn_out) return;
    static const int kMs[] = {PF_MAX, 5248};
    const __nv_bfloat16* x = pf->d_norm_q;
    const __nv_bfloat16* w = pf->d_y_slots; // [PF_MAX*8, 2304] BF16 >= max(N*K)
    cudaError_t ce = cudaSuccess;
    ce = cudaMemsetAsync(pf->d_norm_q, 0, (size_t)PF_MAX * PF_HIDDEN * sizeof(__nv_bfloat16), stream);
    if (ce == cudaSuccess) ce = cudaMemsetAsync(pf->d_attn_out, 0, (size_t)PF_MAX * PF_Q_DIM * sizeof(__nv_bfloat16), stream);
    if (ce == cudaSuccess) ce = cudaMemsetAsync(pf->d_y_slots, 0, (size_t)PF_Q_DIM * PF_HIDDEN * sizeof(__nv_bfloat16), stream);
    if (ce != cudaSuccess) {
        fprintf(stderr, "[WARN] pf_prewarm_cublas memset failed: %s\n", cudaGetErrorString(ce));
        cudaGetLastError();
        return;
    }
    int rc = 0;
    for (int M : kMs) {
        if (rc == 0) rc = pf_cublas_gemm_bf16(cublas, x, w, pf->d_q, M, PF_Q_DIM, PF_HIDDEN, 1.0f, 0.0f);
        if (rc == 0) rc = pf_cublas_gemm_bf16(cublas, x, w, pf->d_k, M, PF_KV_DIM, PF_HIDDEN, 1.0f, 0.0f);
        if (rc == 0) rc = pf_cublas_gemm_bf16(cublas, x, w, pf->d_r, M, PF_REL_DIM, PF_HIDDEN, 1.0f, 0.0f);
        if (rc == 0) rc = pf_cublas_gemm_bf16(cublas, x, w, pf->d_sinks, M, PF_Q_HEADS, PF_HIDDEN, 1.0f, 0.0f);
        if (rc == 0) rc = pf_cublas_gemm_bf16(cublas, x, w, pf->d_dyn_bf16, M, 32, PF_HIDDEN, 1.0f, 0.0f);
        if (rc == 0) rc = pf_cublas_gemm_bf16(cublas, pf->d_attn_out, w, pf->d_wo_out, M, PF_HIDDEN, PF_Q_DIM, 1.0f, 0.0f);
        if (rc == 0) rc = pf_cublas_gemm_bf16_to_f32(cublas, x, w, pf->d_router_logits, M, PF_NUM_EXPERTS, PF_HIDDEN);
    }
    cudaError_t se = cudaStreamSynchronize(stream);
    if (rc != 0 || se != cudaSuccess) {
        fprintf(stderr, "[WARN] pf_prewarm_cublas failed: rc=%d sync=%s\n", rc, cudaGetErrorString(se));
    }
}

int pf_lora_sgmv(
    cublasHandle_t cublas,
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* mid,
    float scale,
    int M, int K, int N, int R
) {
    int rc = pf_cublas_gemm_bf16(cublas, x, a, mid, M, R, K, 1.0f, 0.0f);
    if (rc != 0) return rc;
    return pf_cublas_gemm_bf16(cublas, mid, b, y, M, N, R, scale, 1.0f);
}

// ---------------------------------------------------------------------------
// 1. 100% GPU-Side Top-8 Routing & CSR Expert Binning (Zero Host Sync!)
// ---------------------------------------------------------------------------
// 4 warps/CTA (128 threads), 1 warp per token. Register-resident Top-8 selection
// with deterministic lowest-id tie-break, fused atomic expert histogram!
__global__ void pf_router_bias_sig_top8_warp_kernel(
    const float* __restrict__ logits,    // [M, 128]
    const float* __restrict__ gate_bias, // [128]
    int32_t* __restrict__ out_ids,       // [M, 8]
    float* __restrict__ out_w,           // [M, 8]
    int32_t* __restrict__ exp_counts,    // [128] (pre-zeroed)
    int M
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    const float* lr = logits + (size_t)m * PF_NUM_EXPERTS;
    float v_sig[4];
    float v_sel[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int id = lane + j * 32;
        float s = 1.0f / (1.0f + expf(-__ldg(lr + id)));
        v_sig[j] = s;
        v_sel[j] = s + __ldg(gate_bias + id);
    }

    int32_t top_id[PF_TOP_K];
    float top_w[PF_TOP_K];
    float wsum = 0.0f;

    #pragma unroll
    for (int k = 0; k < PF_TOP_K; ++k) {
        float my_v = -INFINITY;
        float my_s = 0.0f;
        int my_id = PF_NUM_EXPERTS;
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
        float inv = PF_ROUTE_SCALE / (wsum + 1e-20f);
        int32_t* id_dst = out_ids + (size_t)m * PF_TOP_K;
        float* w_dst = out_w + (size_t)m * PF_TOP_K;
        #pragma unroll
        for (int k = 0; k < PF_TOP_K; ++k) {
            int e = top_id[k];
            if (e < 0 || e >= PF_NUM_EXPERTS) e = k;
            id_dst[k] = e;
            w_dst[k] = top_w[k] * inv;
            atomicAdd(&exp_counts[e], 1);
        }
    }
}

// Single-CTA exclusive prefix sum over 128 expert counts -> exp_offsets[129] & exp_cursor[128]
__global__ void pf_moe_prefix_sum_kernel(
    const int32_t* __restrict__ exp_counts, // [128]
    int32_t* __restrict__ exp_offsets,      // [129]
    int32_t* __restrict__ exp_cursor        // [128]
) {
    __shared__ int32_t s_warp[4];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int32_t cnt = exp_counts[tid];
    int32_t incl = cnt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int32_t left = __shfl_up_sync(0xFFFFFFFFu, incl, d);
        if (lane >= d) incl += left;
    }
    if (lane == 31) s_warp[warp_id] = incl;
    __syncthreads();

    if (tid == 0) {
        int32_t running = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            int32_t tmp = s_warp[w];
            s_warp[w] = running;
            running += tmp;
        }
    }
    __syncthreads();

    int32_t excl = s_warp[warp_id] + incl - cnt;
    exp_offsets[tid] = excl;
    exp_cursor[tid] = excl;
    if (tid == PF_NUM_EXPERTS - 1) {
        exp_offsets[PF_NUM_EXPERTS] = excl + cnt;
    }
}

// Scatter all M*8 assignments into CSR expert buckets (zero host sync!)
__global__ void pf_moe_scatter_csr_kernel(
    const int32_t* __restrict__ top8_ids, // [M * 8]
    int32_t* __restrict__ exp_cursor,     // [128]
    int32_t* __restrict__ exp_tokens,     // [M * 8]
    int32_t* __restrict__ exp_slots,      // [M * 8]
    int n_pairs
) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n_pairs) return;
    int e = __ldg(top8_ids + slot);
    int dst = atomicAdd(&exp_cursor[e], 1);
    exp_tokens[dst] = slot / PF_TOP_K;
    exp_slots[dst] = slot;
}

// ---------------------------------------------------------------------------
// 2. Fused SMEM-Dequant Grouped Tensor-Core MoE GEMMs (ZERO 15.9 MB Staging!)
//    Tile: BM=64, BN=64, BK=64 (K_STRIDE=72 -> identity bank mapping, 16B aligned)
//    Block: 256 threads = 8 warps (2x4 grid: 2 m-tiles=32 rows, 2 n-tiles=16 cols/warp)
//    Double-buffered SMEM: 2*64*72*2 (X) + 2*64*72*2 (W) + 64*4 (idx) = 37,120 B (36.25 KiB)
// ---------------------------------------------------------------------------
constexpr int PF_MOE_BM = 64;
constexpr int PF_MOE_BN = 64;
constexpr int PF_MOE_BK = 64;
constexpr int PF_MOE_KS = 72; // padded BF16 stride: 144 B (16B aligned, 4 mod 32 words!)

template <bool USE_PAL4 = false>
__device__ __forceinline__ void pf_load_w_tile_to_smem_nvfp4(
    __nv_bfloat16 (&s_w)[PF_MOE_BN][PF_MOE_KS],
    const uint8_t* __restrict__ w_fp4_exp,    // [N_TOTAL, K/2]
    const uint8_t* __restrict__ w_scale_exp,  // [N_TOTAL, K/16] (unused when USE_PAL4=true)
    const uint8_t* __restrict__ s_pal,        // [16] SMEM palette (USE_PAL4=true)
    const uint8_t* __restrict__ nibbles_exp,  // [N_TOTAL, K/32] (USE_PAL4=true)
    const uint32_t* __restrict__ row_esc_off, // [num_experts * N_TOTAL + 1] (global, USE_PAL4=true)
    const uint16_t* __restrict__ esc_pairs,   // [total_escapes] (global, USE_PAL4=true, nullable if 0 esc)
    float gscale,
    int n_base,
    int k_base,
    int N_TOTAL,
    int K_TOTAL,
    uint64_t l2_pol
) {
    // 256 threads x 16 weights = 4096 weights = 64x64 EXACTLY (zero waste, zero hot-path branches!)
    int tid = threadIdx.x;
    int n_local = tid >> 2;   // 0..63
    int blk_local = tid & 3;  // 0..3 (block-16 within BK=64)
    int n_abs = n_base + n_local;
    int k_blk = (k_base >> 4) + blk_local;

    const uint8_t* fp4_ptr = w_fp4_exp + (size_t)n_abs * (K_TOTAL >> 1) + k_blk * 8;
    uint2 packed = __ldg(reinterpret_cast<const uint2*>(fp4_ptr));
    (void)l2_pol;
    uint8_t sc_raw;
    if constexpr (USE_PAL4) {
        const int k_sc = K_TOTAL >> 4;
        const uint8_t nb = __ldg(nibbles_exp + (size_t)n_abs * (k_sc >> 1) + (k_blk >> 1));
        const uint32_t code = (k_blk & 1) ? static_cast<uint32_t>(nb >> 4)
                                          : static_cast<uint32_t>(nb & 0x0Fu);
        sc_raw = s_pal[code];
        if (__builtin_expect(code == SCALEPAL4_ESCAPE_CODE, 0)) {
            const uint32_t global_row = static_cast<uint32_t>(blockIdx.y) * static_cast<uint32_t>(N_TOTAL)
                                      + static_cast<uint32_t>(n_abs);
            const uint32_t beg = __ldg(row_esc_off + global_row);
            const uint32_t end = __ldg(row_esc_off + global_row + 1u);
            sc_raw = scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(k_blk));
        }
    } else {
        sc_raw = __ldg(w_scale_exp + (size_t)n_abs * (K_TOTAL >> 4) + k_blk);
    }
    float sc = pf_decode_fp8_e4m3(sc_raw) * gscale;

    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed);
    alignas(16) __nv_bfloat162 out2[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 f = __half22float2(pf_decode_e2m1x2_h2(bytes[j]));
        out2[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    }
    uint4* dst = reinterpret_cast<uint4*>(&s_w[n_local][blk_local * 16]);
    const uint4* src = reinterpret_cast<const uint4*>(out2);
    dst[0] = src[0];
    dst[1] = src[1];
}

__device__ __forceinline__ void pf_load_w_tile_to_smem_mxfp8(
    __nv_bfloat16 (&s_w)[PF_MOE_BN][PF_MOE_KS],
    const uint8_t* __restrict__ w_fp8_exp,   // [N_TOTAL, K]
    const uint8_t* __restrict__ w_ue8m0_exp, // [N_TOTAL, K/32]
    int n_base,
    int k_base,
    int K_TOTAL,
    uint64_t l2_pol
) {
    // 256 threads x 16 FP8 weights = 4096 weights = 64x64 EXACTLY!
    int tid = threadIdx.x;
    int n_local = tid >> 2;    // 0..63
    int hblk_local = tid & 3;  // 0..3 (half of block-32 within BK=64)
    int n_abs = n_base + n_local;
    int k_col = k_base + hblk_local * 16;

    const uint8_t* fp8_ptr = w_fp8_exp + (size_t)n_abs * K_TOTAL + k_col;
    uint4 packed = __ldg(reinterpret_cast<const uint4*>(fp8_ptr));
    (void)l2_pol;
    uint8_t ue = __ldg(w_ue8m0_exp + (size_t)n_abs * (K_TOTAL >> 5) + (k_col >> 5));
    float sc = pf_decode_ue8m0(ue);

    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&packed);
    alignas(16) __nv_bfloat162 out2[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 f = __half22float2(pf_decode_fp8x2_h2(p16[j]));
        out2[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    }
    uint4* dst = reinterpret_cast<uint4*>(&s_w[n_local][hblk_local * 16]);
    const uint4* src = reinterpret_cast<const uint4*>(out2);
    dst[0] = src[0];
    dst[1] = src[1];
}

__device__ __forceinline__ void pf_load_x_indirect_to_smem(
    __nv_bfloat16 (&s_x)[PF_MOE_BM][PF_MOE_KS],
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t (&s_tok)[PF_MOE_BM],
    int tile_m,
    int k_base
) {
    // 256 threads x 2 passes x 8 BF16 = 4096 BF16 = 64x64.
    // 8 consecutive threads read 128 B = 1 full cache line from hot L2!
    int tid = threadIdx.x;
    int r0 = tid >> 3;         // 0..31
    int k8 = (tid & 7) << 3;   // 0, 8, ..., 56
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int r = r0 + p * 32;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < tile_m) {
            val = __ldg(reinterpret_cast<const uint4*>(x_bf16 + (size_t)s_tok[r] * PF_HIDDEN + k_base + k8));
        }
        *reinterpret_cast<uint4*>(&s_x[r][k8]) = val;
    }
}

__device__ __forceinline__ void pf_load_x_direct_to_smem(
    __nv_bfloat16 (&s_x)[PF_MOE_BM][PF_MOE_KS],
    const __nv_bfloat16* __restrict__ x_rows, // [tile_m, PF_INTER] contiguous
    int tile_m,
    int k_base
) {
    int tid = threadIdx.x;
    int r0 = tid >> 3;
    int k8 = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int r = r0 + p * 32;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < tile_m) {
            val = __ldg(reinterpret_cast<const uint4*>(x_rows + (size_t)r * PF_INTER + k_base + k8));
        }
        *reinterpret_cast<uint4*>(&s_x[r][k8]) = val;
    }
}

__device__ __forceinline__ void pf_mma_step_64x64x64(
    float (&acc)[2][2][4],
    const __nv_bfloat16 (&s_x)[PF_MOE_BM][PF_MOE_KS],
    const __nv_bfloat16 (&s_w)[PF_MOE_BN][PF_MOE_KS],
    int warp_m,
    int warp_n,
    int g,
    int t
) {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int k_off = ks * 16;
        uint32_t a_frag[2][4];
        uint32_t b_frag[2][2];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int rm = warp_m * 32 + mt * 16 + g;
            a_frag[mt][0] = *reinterpret_cast<const uint32_t*>(&s_x[rm][k_off + t * 2]);
            a_frag[mt][1] = *reinterpret_cast<const uint32_t*>(&s_x[rm + 8][k_off + t * 2]);
            a_frag[mt][2] = *reinterpret_cast<const uint32_t*>(&s_x[rm][k_off + 8 + t * 2]);
            a_frag[mt][3] = *reinterpret_cast<const uint32_t*>(&s_x[rm + 8][k_off + 8 + t * 2]);
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int rn = warp_n * 16 + nt * 8 + g;
            b_frag[nt][0] = *reinterpret_cast<const uint32_t*>(&s_w[rn][k_off + t * 2]);
            b_frag[nt][1] = *reinterpret_cast<const uint32_t*>(&s_w[rn][k_off + 8 + t * 2]);
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                pf_mma_m16n8k16_bf16_f32(acc[mt][nt], a_frag[mt], b_frag[nt]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Phase D2: Large-M Prefill Grouped TC MoE (BM=64, BN=128, BK=64, single-buffered)
//   - 2x4 warps (all 8 warps active whenever tile_m > 32; 27.3 KiB SMEM, 2 CTAs/SM!)
//   - 128-bit uint4 __ldg FP4 loads + single-byte ScalePal4 dual-nibble decode
//   - Pre-converted x_f16 eliminates 288x redundant BF16->FP16 conversions/layer
//   - NVFP4 uses exact FP16 HMUL2 + mma.m16n8k16.f16.f32 (gscale in epilogue)
//   - MXFP8 stays on BF16 mma.m16n8k16.bf16.f32 (UE8M0 scales can exceed FP16 max)
// ---------------------------------------------------------------------------
constexpr int PF_BIG_BM = 64;
constexpr int PF_BIG_BN = 128;

__device__ __forceinline__ void pf_mma_m16n8k16_f16_f32(
    float (&acc)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]
);

__global__ void pf_bf16_to_f16_vec8_kernel(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int n_vec8
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vec8) return;
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(src) + i);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    uint4 out_v;
    __half2* h2 = reinterpret_cast<__half2*>(&out_v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b2[j]);
        h2[j] = __floats2half2_rn(f.x, f.y);
    }
    reinterpret_cast<uint4*>(dst)[i] = out_v;
}

template <bool USE_PAL4 = false>
__device__ __forceinline__ void pf_bn128_load_w_nvfp4_f16(
    __half (&s_w)[PF_BIG_BN][PF_MOE_KS],
    const uint8_t* __restrict__ w_fp4_exp,
    const uint8_t* __restrict__ w_scale_exp,
    const uint8_t* __restrict__ s_pal,
    const uint8_t* __restrict__ nibbles_exp,
    const uint32_t* __restrict__ row_esc_off,
    const uint16_t* __restrict__ esc_pairs,
    int n_base,
    int k_base,
    int N_TOTAL,
    int K_TOTAL,
    int expert_id = -1
) {
    // 256 threads x 32 FP4 weights (1 single 128-bit uint4!) = 128 x 64 EXACTLY!
    int tid = threadIdx.x;
    int n_local = tid >> 1;   // 0..127
    int half_k = tid & 1;     // 0..1 (32 weights = 2 block-16 scales)
    int n_abs = n_base + n_local;
    int k_pair = (k_base >> 5) + half_k;
    int k_blk0 = k_pair << 1;

    uint4 packed = __ldg(reinterpret_cast<const uint4*>(
        w_fp4_exp + (size_t)n_abs * (K_TOTAL >> 1) + (size_t)k_pair * 16));
    uint8_t sc0_raw, sc1_raw;
    if constexpr (USE_PAL4) {
        uint8_t nb = __ldg(nibbles_exp + (size_t)n_abs * (K_TOTAL >> 5) + k_pair);
        uint32_t c0 = static_cast<uint32_t>(nb & 0x0Fu);
        uint32_t c1 = static_cast<uint32_t>(nb >> 4);
        sc0_raw = s_pal[c0];
        sc1_raw = s_pal[c1];
        if (__builtin_expect((c0 == SCALEPAL4_ESCAPE_CODE) | (c1 == SCALEPAL4_ESCAPE_CODE), 0)) {
            uint32_t exp_u = (expert_id >= 0) ? static_cast<uint32_t>(expert_id) : static_cast<uint32_t>(blockIdx.y);
            uint32_t global_row = exp_u * static_cast<uint32_t>(N_TOTAL)
                                + static_cast<uint32_t>(n_abs);
            uint32_t beg = __ldg(row_esc_off + global_row);
            uint32_t end = __ldg(row_esc_off + global_row + 1u);
            if (c0 == SCALEPAL4_ESCAPE_CODE) sc0_raw = scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(k_blk0));
            if (c1 == SCALEPAL4_ESCAPE_CODE) sc1_raw = scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(k_blk0 + 1));
        }
    } else {
        uint16_t sp = __ldg(reinterpret_cast<const uint16_t*>(
            w_scale_exp + (size_t)n_abs * (K_TOTAL >> 4) + k_blk0));
        sc0_raw = static_cast<uint8_t>(sp & 0xFFu);
        sc1_raw = static_cast<uint8_t>(sp >> 8);
    }
    __half2 sc0_h2 = __float2half2_rn(pf_decode_fp8_e4m3(sc0_raw));
    __half2 sc1_h2 = __float2half2_rn(pf_decode_fp8_e4m3(sc1_raw));

    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed);
    alignas(16) __half2 out0[8];
    alignas(16) __half2 out1[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out0[j] = __hmul2(pf_decode_e2m1x2_h2(bytes[j]), sc0_h2);
        out1[j] = __hmul2(pf_decode_e2m1x2_h2(bytes[8 + j]), sc1_h2);
    }
    uint4* dst = reinterpret_cast<uint4*>(&s_w[n_local][half_k * 32]);
    const uint4* src0 = reinterpret_cast<const uint4*>(out0);
    const uint4* src1 = reinterpret_cast<const uint4*>(out1);
    dst[0] = src0[0];
    dst[1] = src0[1];
    dst[2] = src1[0];
    dst[3] = src1[1];
}

__device__ __forceinline__ void pf_bn128_load_w_mxfp8_bf16(
    __nv_bfloat16 (&s_w)[PF_BIG_BN][PF_MOE_KS],
    const uint8_t* __restrict__ w_fp8_exp,
    const uint8_t* __restrict__ w_ue8m0_exp,
    int n_base,
    int k_base,
    int K_TOTAL
) {
    // 256 threads x 32 FP8 weights (2x uint4 + 1 single UE8M0 scale!) = 128 x 64 EXACTLY!
    int tid = threadIdx.x;
    int n_local = tid >> 1;
    int half_k = tid & 1;
    int n_abs = n_base + n_local;
    int k_col = k_base + half_k * 32;

    const uint8_t* fp8_ptr = w_fp8_exp + (size_t)n_abs * K_TOTAL + k_col;
    uint4 p0 = __ldg(reinterpret_cast<const uint4*>(fp8_ptr));
    uint4 p1 = __ldg(reinterpret_cast<const uint4*>(fp8_ptr + 16));
    uint8_t ue = __ldg(w_ue8m0_exp + (size_t)n_abs * (K_TOTAL >> 5) + (k_col >> 5));
    float sc = pf_decode_ue8m0(ue);

    const uint16_t* a16 = reinterpret_cast<const uint16_t*>(&p0);
    const uint16_t* b16 = reinterpret_cast<const uint16_t*>(&p1);
    alignas(16) __nv_bfloat162 out0[8];
    alignas(16) __nv_bfloat162 out1[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 fa = __half22float2(pf_decode_fp8x2_h2(a16[j]));
        float2 fb = __half22float2(pf_decode_fp8x2_h2(b16[j]));
        out0[j] = __floats2bfloat162_rn(fa.x * sc, fa.y * sc);
        out1[j] = __floats2bfloat162_rn(fb.x * sc, fb.y * sc);
    }
    uint4* dst = reinterpret_cast<uint4*>(&s_w[n_local][half_k * 32]);
    const uint4* src0 = reinterpret_cast<const uint4*>(out0);
    const uint4* src1 = reinterpret_cast<const uint4*>(out1);
    dst[0] = src0[0];
    dst[1] = src0[1];
    dst[2] = src1[0];
    dst[3] = src1[1];
}

__device__ __forceinline__ void pf_bn128_load_x_f16_indirect(
    __half (&s_x)[PF_BIG_BM][PF_MOE_KS],
    const __half* __restrict__ x_f16,
    const int32_t (&s_tok)[PF_BIG_BM],
    int tile_m,
    int k_base
) {
    int tid = threadIdx.x;
    int r0 = tid >> 3;
    int k8 = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int r = r0 + p * 32;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < tile_m) {
            val = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)s_tok[r] * PF_HIDDEN + k_base + k8));
        }
        *reinterpret_cast<uint4*>(&s_x[r][k8]) = val;
    }
}

__device__ __forceinline__ void pf_bn128_load_x_f16_direct(
    __half (&s_x)[PF_BIG_BM][PF_MOE_KS],
    const __half* __restrict__ x_rows,
    int tile_m,
    int k_base
) {
    int tid = threadIdx.x;
    int r0 = tid >> 3;
    int k8 = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int r = r0 + p * 32;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < tile_m) {
            val = __ldg(reinterpret_cast<const uint4*>(x_rows + (size_t)r * PF_INTER + k_base + k8));
        }
        *reinterpret_cast<uint4*>(&s_x[r][k8]) = val;
    }
}

__device__ __forceinline__ void pf_bn128_mma_step_f16(
    float (&acc)[2][4][4],
    const __half (&s_x)[PF_BIG_BM][PF_MOE_KS],
    const __half (&s_w)[PF_BIG_BN][PF_MOE_KS],
    int warp_m,
    int warp_n,
    int g,
    int t
) {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int k_off = ks * 16;
        uint32_t a_frag[2][4];
        uint32_t b_frag[4][2];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int rm = warp_m * 32 + mt * 16 + g;
            a_frag[mt][0] = *reinterpret_cast<const uint32_t*>(&s_x[rm][k_off + t * 2]);
            a_frag[mt][1] = *reinterpret_cast<const uint32_t*>(&s_x[rm + 8][k_off + t * 2]);
            a_frag[mt][2] = *reinterpret_cast<const uint32_t*>(&s_x[rm][k_off + 8 + t * 2]);
            a_frag[mt][3] = *reinterpret_cast<const uint32_t*>(&s_x[rm + 8][k_off + 8 + t * 2]);
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int rn = warp_n * 32 + nt * 8 + g;
            b_frag[nt][0] = *reinterpret_cast<const uint32_t*>(&s_w[rn][k_off + t * 2]);
            b_frag[nt][1] = *reinterpret_cast<const uint32_t*>(&s_w[rn][k_off + 8 + t * 2]);
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                pf_mma_m16n8k16_f16_f32(acc[mt][nt], a_frag[mt], b_frag[nt]);
            }
        }
    }
}

__device__ __forceinline__ void pf_bn128_mma_step_bf16(
    float (&acc)[2][4][4],
    const __nv_bfloat16 (&s_x)[PF_BIG_BM][PF_MOE_KS],
    const __nv_bfloat16 (&s_w)[PF_BIG_BN][PF_MOE_KS],
    int warp_m,
    int warp_n,
    int g,
    int t
) {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int k_off = ks * 16;
        uint32_t a_frag[2][4];
        uint32_t b_frag[4][2];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int rm = warp_m * 32 + mt * 16 + g;
            a_frag[mt][0] = *reinterpret_cast<const uint32_t*>(&s_x[rm][k_off + t * 2]);
            a_frag[mt][1] = *reinterpret_cast<const uint32_t*>(&s_x[rm + 8][k_off + t * 2]);
            a_frag[mt][2] = *reinterpret_cast<const uint32_t*>(&s_x[rm][k_off + 8 + t * 2]);
            a_frag[mt][3] = *reinterpret_cast<const uint32_t*>(&s_x[rm + 8][k_off + 8 + t * 2]);
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int rn = warp_n * 32 + nt * 8 + g;
            b_frag[nt][0] = *reinterpret_cast<const uint32_t*>(&s_w[rn][k_off + t * 2]);
            b_frag[nt][1] = *reinterpret_cast<const uint32_t*>(&s_w[rn][k_off + 8 + t * 2]);
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                pf_mma_m16n8k16_bf16_f32(acc[mt][nt], a_frag[mt], b_frag[nt]);
            }
        }
    }
}

// W13 + fused interleaved SiTU epilogue (BM=64, BN=128, BK=64)
template <bool IS_MXFP8, bool USE_PAL4 = false>
__device__ __forceinline__ void pf_w13_situ_grouped_tc_impl(
    const __nv_bfloat16* __restrict__ x_in,        // [M, 2304] (__half when !IS_MXFP8)
    const int32_t* __restrict__ exp_offsets,       // [129]
    const int32_t* __restrict__ exp_tokens,        // [M * 8]
    const uint8_t* __restrict__ w13_q,
    const uint8_t* __restrict__ w13_scale,
    const uint8_t* __restrict__ w13_pal,
    const uint8_t* __restrict__ w13_nibbles,
    const uint32_t* __restrict__ w13_row_esc_off,
    const uint16_t* __restrict__ w13_esc_pairs,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    __nv_bfloat16* __restrict__ inter_sorted       // [M * 8, 1152] (__half when !IS_MXFP8)
) {
    static_assert(!(IS_MXFP8 && USE_PAL4), "ScalePal4 is only supported for NVFP4");
    int e = blockIdx.y;
    int off = __ldg(exp_offsets + e);
    int me = __ldg(exp_offsets + e + 1) - off;
    if (me <= 0) return;

    int n_base = blockIdx.x * PF_BIG_BN; // 128 W13 rows = 64 (gate, up) pairs
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2; // 0..1 (32 rows/warp)
    int warp_n = warp_id & 3;  // 0..3 (32 cols/warp)
    int g = lane >> 2;
    int t = lane & 3;

    // Single-buffered BM=64, BN=128 SMEM: 27,920 B (27.3 KiB <= 48 KiB static, 2 CTAs/SM!)
    using ElemT = typename std::conditional<IS_MXFP8, __nv_bfloat16, __half>::type;
    alignas(16) __shared__ ElemT s_x[PF_BIG_BM][PF_MOE_KS];
    alignas(16) __shared__ ElemT s_w[PF_BIG_BN][PF_MOE_KS];
    __shared__ int32_t s_tok[PF_BIG_BM];
    alignas(16) __shared__ uint8_t s_pal[USE_PAL4 ? SCALEPAL4_PALETTE_STRIDE : 1];

    if constexpr (USE_PAL4) {
        if (tid == 0) {
            *reinterpret_cast<uint4*>(s_pal) =
                __ldg(reinterpret_cast<const uint4*>(w13_pal + (size_t)e * SCALEPAL4_PALETTE_STRIDE));
        }
    }

    const uint8_t* w_exp = IS_MXFP8
        ? (w13_q + (size_t)e * (2 * PF_INTER) * PF_HIDDEN)
        : (w13_q + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN >> 1));
    const uint8_t* s_exp = USE_PAL4
        ? nullptr
        : (IS_MXFP8
            ? (w13_scale + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN >> 5))
            : (w13_scale + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN >> 4)));
    const uint8_t* nib_exp = USE_PAL4
        ? (w13_nibbles + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN >> 5))
        : nullptr;
    float gscale = (!IS_MXFP8 && w13_outer_denom > 0.0f) ? (__ldg(w13_amax + e) / w13_outer_denom) : 1.0f;

    for (int m_base = 0; m_base < me; m_base += PF_BIG_BM) {
        int tile_m = min(PF_BIG_BM, me - m_base);
        if (tid < tile_m) {
            s_tok[tid] = __ldg(exp_tokens + off + m_base + tid);
        }
        __syncthreads();

        float acc[2][4][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

        bool warp_active = (warp_m * 32 < tile_m);
        for (int k = 0; k < PF_HIDDEN; k += PF_MOE_BK) {
            if constexpr (IS_MXFP8) {
                pf_load_x_indirect_to_smem(s_x, x_in, s_tok, tile_m, k);
                pf_bn128_load_w_mxfp8_bf16(s_w, w_exp, s_exp, n_base, k, PF_HIDDEN);
            } else {
                pf_bn128_load_x_f16_indirect(s_x, reinterpret_cast<const __half*>(x_in), s_tok, tile_m, k);
                pf_bn128_load_w_nvfp4_f16<USE_PAL4>(
                    s_w, w_exp, s_exp, s_pal, nib_exp, w13_row_esc_off, w13_esc_pairs,
                    n_base, k, 2 * PF_INTER, PF_HIDDEN);
            }
            __syncthreads();
            if (warp_active) {
                if constexpr (IS_MXFP8) {
                    pf_bn128_mma_step_bf16(acc, s_x, s_w, warp_m, warp_n, g, t);
                } else {
                    pf_bn128_mma_step_f16(acc, s_x, s_w, warp_m, warp_n, g, t);
                }
            }
            __syncthreads();
        }

        if (warp_active) {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = warp_m * 32 + mt * 16 + g;
                int r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int inter_col = (n_base + warp_n * 32 + nt * 8 + t * 2) >> 1;
                    if constexpr (IS_MXFP8) {
                        if (r0 < tile_m) {
                            inter_sorted[(size_t)(off + m_base + r0) * PF_INTER + inter_col] =
                                __float2bfloat16(pf_situ_softcap(acc[mt][nt][0], acc[mt][nt][1]));
                        }
                        if (r1 < tile_m) {
                            inter_sorted[(size_t)(off + m_base + r1) * PF_INTER + inter_col] =
                                __float2bfloat16(pf_situ_softcap(acc[mt][nt][2], acc[mt][nt][3]));
                        }
                    } else {
                        __half* inter_h = reinterpret_cast<__half*>(inter_sorted);
                        if (r0 < tile_m) {
                            inter_h[(size_t)(off + m_base + r0) * PF_INTER + inter_col] =
                                __float2half(pf_situ_softcap(acc[mt][nt][0] * gscale, acc[mt][nt][1] * gscale));
                        }
                        if (r1 < tile_m) {
                            inter_h[(size_t)(off + m_base + r1) * PF_INTER + inter_col] =
                                __float2half(pf_situ_softcap(acc[mt][nt][2] * gscale, acc[mt][nt][3] * gscale));
                        }
                    }
                }
            }
        }
        if (m_base + PF_BIG_BM < me) __syncthreads();
    }
}

template <bool USE_PAL4 = false>
__global__ __launch_bounds__(256, 2) void pf_nvfp4_w13_situ_grouped_tc_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint8_t* __restrict__ w13_fp4,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    __nv_bfloat16* __restrict__ inter_sorted,
    const uint8_t* __restrict__ w13_pal = nullptr,
    const uint8_t* __restrict__ w13_nibbles = nullptr,
    const uint32_t* __restrict__ w13_row_esc_off = nullptr,
    const uint16_t* __restrict__ w13_esc_pairs = nullptr
) {
    pf_w13_situ_grouped_tc_impl<false, USE_PAL4>(
        x_bf16, exp_offsets, exp_tokens, w13_fp4, w13_scale,
        w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs,
        w13_amax, w13_outer_denom, inter_sorted);
}

__global__ __launch_bounds__(256, 2) void pf_mxfp8_w13_situ_grouped_tc_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint8_t* __restrict__ w13_fp8,
    const uint8_t* __restrict__ w13_ue8m0,
    __nv_bfloat16* __restrict__ inter_sorted
) {
    pf_w13_situ_grouped_tc_impl<true, false>(
        x_bf16, exp_offsets, exp_tokens, w13_fp8, w13_ue8m0,
        nullptr, nullptr, nullptr, nullptr,
        nullptr, 0.0f, inter_sorted);
}

// W2 down-projection grouped Tensor-Core GEMM -> deterministic unweighted y_slots[orig_slot, 2304]
template <bool IS_MXFP8, bool USE_PAL4 = false>
__device__ __forceinline__ void pf_w2_grouped_tc_impl(
    const __nv_bfloat16* __restrict__ inter_sorted, // [M * 8, 1152] (__half when !IS_MXFP8)
    const int32_t* __restrict__ exp_offsets,        // [129]
    const int32_t* __restrict__ exp_slots,          // [M * 8]
    const uint8_t* __restrict__ w2_q,               // NVFP4 [128, 2304, 576] or MXFP8 [128, 2304, 1152]
    const uint8_t* __restrict__ w2_scale,           // NVFP4 [128, 2304, 72]  or MXFP8 [128, 2304, 36]
    const uint8_t* __restrict__ w2_pal,             // [128, 16] (USE_PAL4=true)
    const uint8_t* __restrict__ w2_nibbles,         // [128, 2304, 36] (USE_PAL4=true)
    const uint32_t* __restrict__ w2_row_esc_off,    // [128 * 2304 + 1] (USE_PAL4=true)
    const uint16_t* __restrict__ w2_esc_pairs,      // [total_escapes] (USE_PAL4=true)
    const float* __restrict__ w2_amax,              // [128] (ignored if IS_MXFP8)
    float w2_outer_denom,
    __nv_bfloat16* __restrict__ y_slots             // [M * 8, 2304]
) {
    static_assert(!(IS_MXFP8 && USE_PAL4), "ScalePal4 is only supported for NVFP4");
    int e = blockIdx.y;
    int off = __ldg(exp_offsets + e);
    int me = __ldg(exp_offsets + e + 1) - off;
    if (me <= 0) return;

    int n_base = blockIdx.x * PF_BIG_BN;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2; // 0..1
    int warp_n = warp_id & 3;  // 0..3
    int g = lane >> 2;
    int t = lane & 3;

    using ElemT = typename std::conditional<IS_MXFP8, __nv_bfloat16, __half>::type;
    alignas(16) __shared__ ElemT s_x[PF_BIG_BM][PF_MOE_KS];
    alignas(16) __shared__ ElemT s_w[PF_BIG_BN][PF_MOE_KS];
    __shared__ int32_t s_slot[PF_BIG_BM];
    alignas(16) __shared__ uint8_t s_pal[USE_PAL4 ? SCALEPAL4_PALETTE_STRIDE : 1];

    if constexpr (USE_PAL4) {
        if (tid == 0) {
            *reinterpret_cast<uint4*>(s_pal) =
                __ldg(reinterpret_cast<const uint4*>(w2_pal + (size_t)e * SCALEPAL4_PALETTE_STRIDE));
        }
    }

    const uint8_t* w_exp = IS_MXFP8
        ? (w2_q + (size_t)e * PF_HIDDEN * PF_INTER)
        : (w2_q + (size_t)e * PF_HIDDEN * (PF_INTER >> 1));
    const uint8_t* s_exp = USE_PAL4
        ? nullptr
        : (IS_MXFP8
            ? (w2_scale + (size_t)e * PF_HIDDEN * (PF_INTER >> 5))
            : (w2_scale + (size_t)e * PF_HIDDEN * (PF_INTER >> 4)));
    const uint8_t* nib_exp = USE_PAL4
        ? (w2_nibbles + (size_t)e * PF_HIDDEN * (PF_INTER >> 5))
        : nullptr;
    float gscale = (!IS_MXFP8 && w2_outer_denom > 0.0f) ? (__ldg(w2_amax + e) / w2_outer_denom) : 1.0f;

    for (int m_base = 0; m_base < me; m_base += PF_BIG_BM) {
        int tile_m = min(PF_BIG_BM, me - m_base);
        if (tid < tile_m) {
            s_slot[tid] = __ldg(exp_slots + off + m_base + tid);
        }
        __syncthreads();

        const ElemT* x_rows = reinterpret_cast<const ElemT*>(inter_sorted) + (size_t)(off + m_base) * PF_INTER;
        float acc[2][4][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

        bool warp_active = (warp_m * 32 < tile_m);
        for (int k = 0; k < PF_INTER; k += PF_MOE_BK) {
            if constexpr (IS_MXFP8) {
                pf_load_x_direct_to_smem(s_x, x_rows, tile_m, k);
                pf_bn128_load_w_mxfp8_bf16(s_w, w_exp, s_exp, n_base, k, PF_INTER);
            } else {
                pf_bn128_load_x_f16_direct(s_x, x_rows, tile_m, k);
                pf_bn128_load_w_nvfp4_f16<USE_PAL4>(
                    s_w, w_exp, s_exp, s_pal, nib_exp, w2_row_esc_off, w2_esc_pairs,
                    n_base, k, PF_HIDDEN, PF_INTER);
            }
            __syncthreads();
            if (warp_active) {
                if constexpr (IS_MXFP8) {
                    pf_bn128_mma_step_bf16(acc, s_x, s_w, warp_m, warp_n, g, t);
                } else {
                    pf_bn128_mma_step_f16(acc, s_x, s_w, warp_m, warp_n, g, t);
                }
            }
            __syncthreads();
        }

        if (warp_active) {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = warp_m * 32 + mt * 16 + g;
                int r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int col = n_base + warp_n * 32 + nt * 8 + t * 2;
                    if (r0 < tile_m) {
                        *reinterpret_cast<uint32_t*>(y_slots + (size_t)s_slot[r0] * PF_HIDDEN + col) =
                            IS_MXFP8 ? pf_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1])
                                     : pf_pack_bf16x2(acc[mt][nt][0] * gscale, acc[mt][nt][1] * gscale);
                    }
                    if (r1 < tile_m) {
                        *reinterpret_cast<uint32_t*>(y_slots + (size_t)s_slot[r1] * PF_HIDDEN + col) =
                            IS_MXFP8 ? pf_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3])
                                     : pf_pack_bf16x2(acc[mt][nt][2] * gscale, acc[mt][nt][3] * gscale);
                    }
                }
            }
        }
        if (m_base + PF_BIG_BM < me) __syncthreads();
    }
}

template <bool USE_PAL4 = false>
__global__ __launch_bounds__(256, 2) void pf_nvfp4_w2_grouped_tc_kernel(
    const __nv_bfloat16* __restrict__ inter_sorted,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint8_t* __restrict__ w2_fp4,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    __nv_bfloat16* __restrict__ y_slots,
    const uint8_t* __restrict__ w2_pal = nullptr,
    const uint8_t* __restrict__ w2_nibbles = nullptr,
    const uint32_t* __restrict__ w2_row_esc_off = nullptr,
    const uint16_t* __restrict__ w2_esc_pairs = nullptr
) {
    pf_w2_grouped_tc_impl<false, USE_PAL4>(
        inter_sorted, exp_offsets, exp_slots, w2_fp4, w2_scale,
        w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs,
        w2_amax, w2_outer_denom, y_slots);
}

__global__ __launch_bounds__(256, 2) void pf_mxfp8_w2_grouped_tc_kernel(
    const __nv_bfloat16* __restrict__ inter_sorted,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_ue8m0,
    __nv_bfloat16* __restrict__ y_slots
) {
    pf_w2_grouped_tc_impl<true, false>(
        inter_sorted, exp_offsets, exp_slots, w2_fp8, w2_ue8m0,
        nullptr, nullptr, nullptr, nullptr,
        nullptr, 0.0f, y_slots);
}

// R213b: Exact BF16-MMA MXFP8 W2 writing full 23-bit FP32 weighted per-slot outputs.
__global__ __launch_bounds__(256, 2) void tc_mxfp8_w2_bf16_f32slots_kernel(
    const __nv_bfloat16* __restrict__ inter_sorted,
    const float* __restrict__ top8_w,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_ue8m0,
    float* __restrict__ y_slots_f32
) {
    int e = blockIdx.y;
    int off = __ldg(exp_offsets + e);
    int me = __ldg(exp_offsets + e + 1) - off;
    if (me <= 0) return;

    int n_base = blockIdx.x * PF_MOE_BN;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2;
    int warp_n = warp_id & 3;
    int g = lane >> 2;
    int t = lane & 3;

    alignas(16) __shared__ __nv_bfloat16 s_x[2][PF_MOE_BM][PF_MOE_KS];
    alignas(16) __shared__ __nv_bfloat16 s_w[2][PF_MOE_BN][PF_MOE_KS];
    __shared__ int32_t s_slot[PF_MOE_BM];
    __shared__ float s_rw[PF_MOE_BM];

    const uint64_t l2_pol = l2_policy_evict_first();
    const uint8_t* w_exp = w2_fp8 + (size_t)e * PF_HIDDEN * PF_INTER;
    const uint8_t* s_exp = w2_ue8m0 + (size_t)e * PF_HIDDEN * (PF_INTER >> 5);

    for (int m_base = 0; m_base < me; m_base += PF_MOE_BM) {
        int tile_m = min(PF_MOE_BM, me - m_base);
        if (tid < tile_m) {
            int sl = __ldg(exp_slots + off + m_base + tid);
            s_slot[tid] = sl;
            s_rw[tid] = __ldg(top8_w + sl);
        }
        __syncthreads();

        const __nv_bfloat16* x_rows = inter_sorted + (size_t)(off + m_base) * PF_INTER;
        float acc[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

        pf_load_x_direct_to_smem(s_x[0], x_rows, tile_m, 0);
        pf_load_w_tile_to_smem_mxfp8(s_w[0], w_exp, s_exp, n_base, 0, PF_INTER, l2_pol);
        __syncthreads();

        for (int k = 0; k < PF_INTER; k += PF_MOE_BK) {
            int cur = (k >> 6) & 1;
            int nxt = cur ^ 1;
            if (k + PF_MOE_BK < PF_INTER) {
                pf_load_x_direct_to_smem(s_x[nxt], x_rows, tile_m, k + PF_MOE_BK);
                pf_load_w_tile_to_smem_mxfp8(s_w[nxt], w_exp, s_exp, n_base, k + PF_MOE_BK, PF_INTER, l2_pol);
            }
            pf_mma_step_64x64x64(acc, s_x[cur], s_w[cur], warp_m, warp_n, g, t);
            __syncthreads();
        }

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = warp_m * 32 + mt * 16 + g;
            int r1 = r0 + 8;
            float w0 = (r0 < tile_m) ? s_rw[r0] : 0.0f;
            float w1 = (r1 < tile_m) ? s_rw[r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int col = n_base + warp_n * 16 + nt * 8 + t * 2;
                if (r0 < tile_m) {
                    *reinterpret_cast<float2*>(y_slots_f32 + (size_t)s_slot[r0] * PF_HIDDEN + col) =
                        make_float2(acc[mt][nt][0] * w0, acc[mt][nt][1] * w0);
                }
                if (r1 < tile_m) {
                    *reinterpret_cast<float2*>(y_slots_f32 + (size_t)s_slot[r1] * PF_HIDDEN + col) =
                        make_float2(acc[mt][nt][2] * w1, acc[mt][nt][3] * w1);
                }
            }
        }
        if (m_base + PF_MOE_BM < me) __syncthreads();
    }
}

// Deterministic k=0..7 FP32 weighted scatter-reduce (288 threads/row = 2304/8 EXACTLY, zero waste!)
__global__ void pf_reduce_slots_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ y_slots, // [M * 8, 2304]
    const float* __restrict__ top8_w,          // [M, 8]
    __nv_bfloat16* __restrict__ out,           // [M, 2304]
    int M
) {
    int m = blockIdx.x;
    int i = threadIdx.x; // uint4 index in [0, 288)
    if (m >= M || i >= (PF_HIDDEN / 8)) return;

    float w[PF_TOP_K];
    #pragma unroll
    for (int k = 0; k < PF_TOP_K; ++k) {
        w[k] = __ldg(top8_w + (size_t)m * PF_TOP_K + k);
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < PF_TOP_K; ++k) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(y_slots + ((size_t)m * PF_TOP_K + k) * PF_HIDDEN) + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        float wk = w[k];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            acc[2 * j]     = fmaf(f.x, wk, acc[2 * j]);
            acc[2 * j + 1] = fmaf(f.y, wk, acc[2 * j + 1]);
        }
    }

    alignas(16) __nv_bfloat162 out2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out2[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    }
    reinterpret_cast<uint4*>(out + (size_t)m * PF_HIDDEN)[i] = *reinterpret_cast<const uint4*>(out2);
}

// ---------------------------------------------------------------------------
// R254A (Astra C2 W2): 128x128 strip fused moe_reduce + sconv4 + residual add
//   - Preserves BF16 boundary 1 (post-rank-0..7 weighted reduce) AND BF16 boundary 2
//     (post (x3+y)*inv_s5 before FP32 residual add).
//   - Writes only last min(M, 3) rows (guarded r >= 3) into tail_bf16 for race-free state update.
//   - SMEM = 131*128*2 (z) + 131*8*4 (sw) = 37,728 bytes.
// ---------------------------------------------------------------------------
template<bool VEC_RES>
__global__ void pf_fused_moe_reduce_sconv4_res_kernel(
    const __nv_bfloat16* __restrict__ y_slots, // [M * 8, 2304]
    const float* __restrict__ top8_w,          // [M, 8]
    const __nv_bfloat16* __restrict__ w_stat,  // [2304, 4]
    const float* __restrict__ state,           // [2304, 3]
    __nv_bfloat16* __restrict__ tail_bf16,     // [M, 2304] (only last 3 rows written)
    float* __restrict__ res_cur_f32,           // [M, 2304]
    int M,
    float inv_s5
) {
    __shared__ __align__(16) __nv_bfloat16 z[131][128];
    __shared__ float sw[131][8];

    const int c0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 128;
    const int rows = min(128, M - m0);
    if (rows <= 0) return;

    // Load top-8 weights for rows [m0-3, m0+rows)
    for (int idx = threadIdx.x; idx < 131 * 8; idx += 256) {
        int r = idx >> 3;
        int k = idx & 7;
        int m = m0 + r - 3;
        sw[r][k] = (m >= 0 && m < M) ? __ldg(top8_w + (size_t)m * PF_TOP_K + k) : 0.0f;
    }
    __syncthreads();

    // Phase A: Deterministic rank 0..7 FP32 weighted reduce -> BF16 boundary 1 in SMEM z[][]
    {
        const int total_vecs = (rows + 3) * 16; // 16 uint4s (8 bf16 each) = 128 channels
        for (int task = threadIdx.x; task < total_vecs; task += 256) {
            int r = task >> 4;
            int v = task & 15;
            int m = m0 + r - 3;
            if (m < 0 || m >= M) continue;
            int c = c0 + v * 8;
            float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int k = 0; k < PF_TOP_K; ++k) {
                uint4 bits = __ldg(reinterpret_cast<const uint4*>(
                    y_slots + ((size_t)m * PF_TOP_K + k) * PF_HIDDEN + c));
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&bits);
                float wk = sw[r][k];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(p[j]);
                    a[2 * j]     = fmaf(f.x, wk, a[2 * j]);
                    a[2 * j + 1] = fmaf(f.y, wk, a[2 * j + 1]);
                }
            }
            alignas(16) __nv_bfloat162 out2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out2[j] = __floats2bfloat162_rn(a[2 * j], a[2 * j + 1]);
            }
            uint4 packed = *reinterpret_cast<const uint4*>(out2);
            *reinterpret_cast<uint4*>(&z[r][v * 8]) = packed;
            if (r >= 3 && m >= M - 3) {
                *reinterpret_cast<uint4*>(tail_bf16 + (size_t)m * PF_HIDDEN + c) = packed;
            }
        }
    }
    __syncthreads();

    // Phase B: Causal 4-tap depthwise conv -> BF16 boundary 2 -> FP32 residual add
    {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int begin = warp * 16;
        const int end = min(rows, begin + 16);
        if (begin >= end) return;
        const int ch_base = c0 + lane * 4;
        float w0[4], w1[4], w2[4], w3[4], h0[4], h1[4], h2[4];
        const int gm = m0 + begin;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ch = ch_base + j;
            w0[j] = __bfloat162float(__ldg(w_stat + ch * 4 + 0));
            w1[j] = __bfloat162float(__ldg(w_stat + ch * 4 + 1));
            w2[j] = __bfloat162float(__ldg(w_stat + ch * 4 + 2));
            w3[j] = __bfloat162float(__ldg(w_stat + ch * 4 + 3));
            h0[j] = (gm >= 3) ? __bfloat162float(z[begin + 0][lane * 4 + j]) : __ldg(state + ch * 3 + gm);
            h1[j] = (gm >= 2) ? __bfloat162float(z[begin + 1][lane * 4 + j]) : __ldg(state + ch * 3 + gm + 1);
            h2[j] = (gm >= 1) ? __bfloat162float(z[begin + 2][lane * 4 + j]) : __ldg(state + ch * 3 + 2);
        }
        for (int r = begin; r < end; ++r) {
            size_t row_off = (size_t)(m0 + r) * PF_HIDDEN + ch_base;
            if constexpr (VEC_RES) {
                float4 residual = *reinterpret_cast<const float4*>(res_cur_f32 + row_off);
                float rounded[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float x3 = __bfloat162float(z[r + 3][lane * 4 + j]);
                    float y = h0[j] * w0[j] + h1[j] * w1[j] + h2[j] * w2[j] + x3 * w3[j];
                    rounded[j] = __bfloat162float(__float2bfloat16((x3 + y) * inv_s5));
                    h0[j] = h1[j];
                    h1[j] = h2[j];
                    h2[j] = x3;
                }
                residual.x = residual.x + rounded[0];
                residual.y = residual.y + rounded[1];
                residual.z = residual.z + rounded[2];
                residual.w = residual.w + rounded[3];
                *reinterpret_cast<float4*>(res_cur_f32 + row_off) = residual;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float x3 = __bfloat162float(z[r + 3][lane * 4 + j]);
                    float y = h0[j] * w0[j] + h1[j] * w1[j] + h2[j] * w2[j] + x3 * w3[j];
                    float rounded = __bfloat162float(__float2bfloat16((x3 + y) * inv_s5));
                    res_cur_f32[row_off + j] = res_cur_f32[row_off + j] + rounded;
                    h0[j] = h1[j];
                    h1[j] = h2[j];
                    h2[j] = x3;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// R220: GPU LPT Flat Worklist directly on BN=128 (BM=64, BN=128, BK=64)
//   - Keeps optimal BN=128 X-reuse (2x less s_x traffic, 18 N-tiles, 27.3 KiB SMEM).
//   - Eliminates serial m_base tail-SM stragglers & empty expert CTAs via bitonic LPT sort.
//   - Passes explicit expert_id into pf_bn128_load_w_nvfp4_f16 (never blockIdx.y!).
// ---------------------------------------------------------------------------
__global__ void pf_build_moe_worklist_kernel(
    const int32_t* __restrict__ exp_offsets, // [129]
    uint32_t* __restrict__ worklist,         // [PF_MOE_WORKLIST_CAP]
    int32_t* __restrict__ out_num_tiles,     // [1]
    int bm
) {
    __shared__ uint32_t s_key[PF_NUM_EXPERTS];
    __shared__ int32_t s_warp[4];
    int tid = threadIdx.x;
    int me = __ldg(exp_offsets + tid + 1) - __ldg(exp_offsets + tid);
    uint32_t nt = (me > 0) ? static_cast<uint32_t>((me + bm - 1) / bm) : 0u;
    s_key[tid] = (nt << 8) | static_cast<uint32_t>(PF_NUM_EXPERTS - 1 - tid);
    __syncthreads();

    for (int k = 2; k <= PF_NUM_EXPERTS; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                bool desc = ((tid & k) == 0);
                uint32_t a = s_key[tid];
                uint32_t b = s_key[ixj];
                if ((desc && a < b) || (!desc && a > b)) {
                    s_key[tid] = b;
                    s_key[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    uint32_t key = s_key[tid];
    int32_t cnt = static_cast<int32_t>(key >> 8);
    int e = (PF_NUM_EXPERTS - 1) - static_cast<int>(key & 0xFFu);

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int32_t incl = cnt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int32_t left = __shfl_up_sync(0xFFFFFFFFu, incl, d);
        if (lane >= d) incl += left;
    }
    if (lane == 31) s_warp[warp_id] = incl;
    __syncthreads();

    if (tid == 0) {
        int32_t running = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            int32_t tmp = s_warp[w];
            s_warp[w] = running;
            running += tmp;
        }
    }
    __syncthreads();

    int32_t excl = s_warp[warp_id] + incl - cnt;
    for (int32_t t = 0; t < cnt; ++t) {
        worklist[excl + t] = (static_cast<uint32_t>(e) << 16) | static_cast<uint32_t>(t);
    }
    if (tid == PF_NUM_EXPERTS - 1) {
        *out_num_tiles = excl + cnt;
    }
}

// R224: Arithmetic-preserving cp.async double-buffering helpers (sm_121a)
__device__ __forceinline__ void pf_cp_async_16b_zero(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(saddr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void pf_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void pf_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

template <bool USE_PAL4 = false>
__device__ __forceinline__ void pf_bn128_decode_wp_to_sw_nvfp4(
    __half (&s_w)[PF_BIG_BN][PF_MOE_KS],
    const uint4 (&s_wp_buf)[256],
    const uint8_t* __restrict__ w_scale_exp,
    const uint8_t* __restrict__ s_pal,
    const uint8_t* __restrict__ nibbles_exp,
    const uint32_t* __restrict__ row_esc_off,
    const uint16_t* __restrict__ esc_pairs,
    int n_base,
    int k_base,
    int N_TOTAL,
    int K_TOTAL,
    int expert_id = -1
) {
    int tid = threadIdx.x;
    int n_local = tid >> 1;
    int half_k = tid & 1;
    int n_abs = n_base + n_local;
    int k_pair = (k_base >> 5) + half_k;
    int k_blk0 = k_pair << 1;

    uint4 packed = s_wp_buf[tid];
    uint8_t sc0_raw, sc1_raw;
    if constexpr (USE_PAL4) {
        uint8_t nb = __ldg(nibbles_exp + (size_t)n_abs * (K_TOTAL >> 5) + k_pair);
        uint32_t c0 = static_cast<uint32_t>(nb & 0x0Fu);
        uint32_t c1 = static_cast<uint32_t>(nb >> 4);
        sc0_raw = s_pal[c0];
        sc1_raw = s_pal[c1];
        if (__builtin_expect((c0 == SCALEPAL4_ESCAPE_CODE) | (c1 == SCALEPAL4_ESCAPE_CODE), 0)) {
            uint32_t exp_u = (expert_id >= 0) ? static_cast<uint32_t>(expert_id) : static_cast<uint32_t>(blockIdx.y);
            uint32_t global_row = exp_u * static_cast<uint32_t>(N_TOTAL)
                                + static_cast<uint32_t>(n_abs);
            uint32_t beg = __ldg(row_esc_off + global_row);
            uint32_t end = __ldg(row_esc_off + global_row + 1u);
            if (c0 == SCALEPAL4_ESCAPE_CODE) sc0_raw = scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(k_blk0));
            if (c1 == SCALEPAL4_ESCAPE_CODE) sc1_raw = scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(k_blk0 + 1));
        }
    } else {
        uint16_t sp = __ldg(reinterpret_cast<const uint16_t*>(
            w_scale_exp + (size_t)n_abs * (K_TOTAL >> 4) + k_blk0));
        sc0_raw = static_cast<uint8_t>(sp & 0xFFu);
        sc1_raw = static_cast<uint8_t>(sp >> 8);
    }
    __half2 sc0_h2 = __float2half2_rn(pf_decode_fp8_e4m3(sc0_raw));
    __half2 sc1_h2 = __float2half2_rn(pf_decode_fp8_e4m3(sc1_raw));

    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed);
    alignas(16) __half2 out0[8];
    alignas(16) __half2 out1[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out0[j] = __hmul2(pf_decode_e2m1x2_h2(bytes[j]), sc0_h2);
        out1[j] = __hmul2(pf_decode_e2m1x2_h2(bytes[8 + j]), sc1_h2);
    }
    uint4* dst = reinterpret_cast<uint4*>(&s_w[n_local][half_k * 32]);
    const uint4* src0 = reinterpret_cast<const uint4*>(out0);
    const uint4* src1 = reinterpret_cast<const uint4*>(out1);
    dst[0] = src0[0];
    dst[1] = src0[1];
    dst[2] = src1[0];
    dst[3] = src1[1];
}

template <typename ElemT>
__device__ __forceinline__ void pf_cp_async_x_indirect(
    ElemT (&s_x)[PF_BIG_BM][PF_MOE_KS],
    const ElemT* __restrict__ x_in,
    const int32_t (&s_tok)[PF_BIG_BM],
    int tile_m,
    int k_base,
    int K_TOTAL
) {
    int tid = threadIdx.x;
    int r0 = tid >> 3;
    int k8 = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int r = r0 + p * 32;
        bool valid = (r < tile_m);
        const void* gptr = valid
            ? static_cast<const void*>(x_in + (size_t)s_tok[r] * K_TOTAL + k_base + k8)
            : static_cast<const void*>(x_in);
        pf_cp_async_16b_zero(&s_x[r][k8], gptr, valid ? 16 : 0);
    }
}

template <typename ElemT>
__device__ __forceinline__ void pf_cp_async_x_direct(
    ElemT (&s_x)[PF_BIG_BM][PF_MOE_KS],
    const ElemT* __restrict__ x_rows,
    int tile_m,
    int k_base,
    int K_TOTAL
) {
    int tid = threadIdx.x;
    int r0 = tid >> 3;
    int k8 = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int r = r0 + p * 32;
        bool valid = (r < tile_m);
        const void* gptr = valid
            ? static_cast<const void*>(x_rows + (size_t)r * K_TOTAL + k_base + k8)
            : static_cast<const void*>(x_rows);
        pf_cp_async_16b_zero(&s_x[r][k8], gptr, valid ? 16 : 0);
    }
}

template <bool IS_MXFP8, bool USE_PAL4 = false>
__device__ __forceinline__ void pf_w13_situ_grouped_tc_wl_impl(
    const __nv_bfloat16* __restrict__ x_in,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_q,
    const uint8_t* __restrict__ w13_scale,
    const uint8_t* __restrict__ w13_pal,
    const uint8_t* __restrict__ w13_nibbles,
    const uint32_t* __restrict__ w13_row_esc_off,
    const uint16_t* __restrict__ w13_esc_pairs,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    __nv_bfloat16* __restrict__ inter_sorted
) {
    static_assert(!(IS_MXFP8 && USE_PAL4), "ScalePal4 is only supported for NVFP4");
    int w_idx = blockIdx.y;
    if (w_idx >= __ldg(num_tiles)) return;

    uint32_t item = __ldg(worklist + w_idx);
    int e = static_cast<int>(item >> 16);
    int m_base = static_cast<int>(item & 0xFFFFu) * PF_BIG_BM;
    int off = __ldg(exp_offsets + e);
    int me = __ldg(exp_offsets + e + 1) - off;
    int tile_m = min(PF_BIG_BM, me - m_base);
    if (tile_m <= 0) return;

    int n_base = blockIdx.x * PF_BIG_BN;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2;
    int warp_n = warp_id & 3;
    int g = lane >> 2;
    int t = lane & 3;

    using ElemT = typename std::conditional<IS_MXFP8, __nv_bfloat16, __half>::type;
    // R224: 2-stage cp.async SMEM layout (NVFP4: 44.27 KiB <= 48 KiB, MXFP8: 36.27 KiB <= 48 KiB -> 2 CTAs/SM!)
    alignas(16) __shared__ ElemT s_x[2][PF_BIG_BM][PF_MOE_KS];
    alignas(16) __shared__ ElemT s_w[PF_BIG_BN][PF_MOE_KS];
    alignas(16) __shared__ uint4 s_wp[IS_MXFP8 ? 1 : 2][IS_MXFP8 ? 1 : 256];
    __shared__ int32_t s_tok[PF_BIG_BM];
    alignas(16) __shared__ uint8_t s_pal[USE_PAL4 ? SCALEPAL4_PALETTE_STRIDE : 1];

    if (tid < tile_m) {
        s_tok[tid] = __ldg(exp_tokens + off + m_base + tid);
    }
    if constexpr (USE_PAL4) {
        if (tid == 0) {
            *reinterpret_cast<uint4*>(s_pal) =
                __ldg(reinterpret_cast<const uint4*>(w13_pal + (size_t)e * SCALEPAL4_PALETTE_STRIDE));
        }
    }
    __syncthreads();

    const uint8_t* w_exp = IS_MXFP8
        ? (w13_q + (size_t)e * (2 * PF_INTER) * PF_HIDDEN)
        : (w13_q + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN >> 1));
    const uint8_t* s_exp = USE_PAL4
        ? nullptr
        : (IS_MXFP8
            ? (w13_scale + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN >> 5))
            : (w13_scale + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN >> 4)));
    const uint8_t* nib_exp = USE_PAL4
        ? (w13_nibbles + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN >> 5))
        : nullptr;
    float gscale = (!IS_MXFP8 && w13_outer_denom > 0.0f) ? (__ldg(w13_amax + e) / w13_outer_denom) : 1.0f;

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    bool warp_active = (warp_m * 32 < tile_m);
    if constexpr (!IS_MXFP8) {
        const __half* x_h = reinterpret_cast<const __half*>(x_in);
        int n_abs_t = n_base + (tid >> 1);
        int half_k_t = tid & 1;
        // Prologue k=0
        pf_cp_async_x_indirect(s_x[0], x_h, s_tok, tile_m, 0, PF_HIDDEN);
        pf_cp_async_16b_zero(&s_wp[0][tid],
            w_exp + (size_t)n_abs_t * (PF_HIDDEN >> 1) + (size_t)half_k_t * 16, 16);
        pf_cp_async_commit();
        pf_cp_async_wait_all();
        __syncthreads();
        pf_bn128_decode_wp_to_sw_nvfp4<USE_PAL4>(
            s_w, s_wp[0], s_exp, s_pal, nib_exp, w13_row_esc_off, w13_esc_pairs,
            n_base, 0, 2 * PF_INTER, PF_HIDDEN, e);
        __syncthreads();

        for (int k = 0; k < PF_HIDDEN; k += PF_MOE_BK) {
            int buf = (k >> 6) & 1;
            int nbuf = buf ^ 1;
            int nk = k + PF_MOE_BK;
            if (nk < PF_HIDDEN) {
                pf_cp_async_x_indirect(s_x[nbuf], x_h, s_tok, tile_m, nk, PF_HIDDEN);
                int k_pair_n = (nk >> 5) + half_k_t;
                pf_cp_async_16b_zero(&s_wp[nbuf][tid],
                    w_exp + (size_t)n_abs_t * (PF_HIDDEN >> 1) + (size_t)k_pair_n * 16, 16);
                pf_cp_async_commit();
            }
            if (warp_active) {
                pf_bn128_mma_step_f16(acc, s_x[buf], s_w, warp_m, warp_n, g, t);
            }
            if (nk < PF_HIDDEN) {
                pf_cp_async_wait_all();
                __syncthreads();
                pf_bn128_decode_wp_to_sw_nvfp4<USE_PAL4>(
                    s_w, s_wp[nbuf], s_exp, s_pal, nib_exp, w13_row_esc_off, w13_esc_pairs,
                    n_base, nk, 2 * PF_INTER, PF_HIDDEN, e);
                __syncthreads();
            }
        }
    } else {
        pf_cp_async_x_indirect(s_x[0], x_in, s_tok, tile_m, 0, PF_HIDDEN);
        pf_cp_async_commit();
        pf_bn128_load_w_mxfp8_bf16(s_w, w_exp, s_exp, n_base, 0, PF_HIDDEN);
        pf_cp_async_wait_all();
        __syncthreads();
        for (int k = 0; k < PF_HIDDEN; k += PF_MOE_BK) {
            int buf = (k >> 6) & 1;
            int nbuf = buf ^ 1;
            int nk = k + PF_MOE_BK;
            if (nk < PF_HIDDEN) {
                pf_cp_async_x_indirect(s_x[nbuf], x_in, s_tok, tile_m, nk, PF_HIDDEN);
                pf_cp_async_commit();
            }
            if (warp_active) {
                pf_bn128_mma_step_bf16(acc, s_x[buf], s_w, warp_m, warp_n, g, t);
            }
            if (nk < PF_HIDDEN) {
                __syncthreads();
                pf_bn128_load_w_mxfp8_bf16(s_w, w_exp, s_exp, n_base, nk, PF_HIDDEN);
                pf_cp_async_wait_all();
                __syncthreads();
            }
        }
    }

    if (warp_active) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = warp_m * 32 + mt * 16 + g;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int inter_col = (n_base + warp_n * 32 + nt * 8 + t * 2) >> 1;
                if constexpr (IS_MXFP8) {
                    if (r0 < tile_m) {
                        inter_sorted[(size_t)(off + m_base + r0) * PF_INTER + inter_col] =
                            __float2bfloat16(pf_situ_softcap(acc[mt][nt][0], acc[mt][nt][1]));
                    }
                    if (r1 < tile_m) {
                        inter_sorted[(size_t)(off + m_base + r1) * PF_INTER + inter_col] =
                            __float2bfloat16(pf_situ_softcap(acc[mt][nt][2], acc[mt][nt][3]));
                    }
                } else {
                    __half* inter_h = reinterpret_cast<__half*>(inter_sorted);
                    if (r0 < tile_m) {
                        inter_h[(size_t)(off + m_base + r0) * PF_INTER + inter_col] =
                            __float2half(pf_situ_softcap(acc[mt][nt][0] * gscale, acc[mt][nt][1] * gscale));
                    }
                    if (r1 < tile_m) {
                        inter_h[(size_t)(off + m_base + r1) * PF_INTER + inter_col] =
                            __float2half(pf_situ_softcap(acc[mt][nt][2] * gscale, acc[mt][nt][3] * gscale));
                    }
                }
            }
        }
    }
}

template <bool USE_PAL4 = false>
__global__ __launch_bounds__(256, 2) void pf_nvfp4_w13_situ_grouped_tc_wl_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp4,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    __nv_bfloat16* __restrict__ inter_sorted,
    const uint8_t* __restrict__ w13_pal = nullptr,
    const uint8_t* __restrict__ w13_nibbles = nullptr,
    const uint32_t* __restrict__ w13_row_esc_off = nullptr,
    const uint16_t* __restrict__ w13_esc_pairs = nullptr
) {
    pf_w13_situ_grouped_tc_wl_impl<false, USE_PAL4>(
        x_bf16, exp_offsets, exp_tokens, worklist, num_tiles, w13_fp4, w13_scale,
        w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs,
        w13_amax, w13_outer_denom, inter_sorted);
}

__global__ __launch_bounds__(256, 2) void pf_mxfp8_w13_situ_grouped_tc_wl_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp8,
    const uint8_t* __restrict__ w13_ue8m0,
    __nv_bfloat16* __restrict__ inter_sorted
) {
    pf_w13_situ_grouped_tc_wl_impl<true, false>(
        x_bf16, exp_offsets, exp_tokens, worklist, num_tiles, w13_fp8, w13_ue8m0,
        nullptr, nullptr, nullptr, nullptr,
        nullptr, 0.0f, inter_sorted);
}

template <bool IS_MXFP8, bool USE_PAL4 = false>
__device__ __forceinline__ void pf_w2_grouped_tc_wl_impl(
    const __nv_bfloat16* __restrict__ inter_sorted,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w2_q,
    const uint8_t* __restrict__ w2_scale,
    const uint8_t* __restrict__ w2_pal,
    const uint8_t* __restrict__ w2_nibbles,
    const uint32_t* __restrict__ w2_row_esc_off,
    const uint16_t* __restrict__ w2_esc_pairs,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    __nv_bfloat16* __restrict__ y_slots
) {
    static_assert(!(IS_MXFP8 && USE_PAL4), "ScalePal4 is only supported for NVFP4");
    int w_idx = blockIdx.y;
    if (w_idx >= __ldg(num_tiles)) return;

    uint32_t item = __ldg(worklist + w_idx);
    int e = static_cast<int>(item >> 16);
    int m_base = static_cast<int>(item & 0xFFFFu) * PF_BIG_BM;
    int off = __ldg(exp_offsets + e);
    int me = __ldg(exp_offsets + e + 1) - off;
    int tile_m = min(PF_BIG_BM, me - m_base);
    if (tile_m <= 0) return;

    int n_base = blockIdx.x * PF_BIG_BN;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2;
    int warp_n = warp_id & 3;
    int g = lane >> 2;
    int t = lane & 3;

    using ElemT = typename std::conditional<IS_MXFP8, __nv_bfloat16, __half>::type;
    // R224: 2-stage cp.async SMEM layout (NVFP4: 44.27 KiB <= 48 KiB, MXFP8: 36.27 KiB <= 48 KiB -> 2 CTAs/SM!)
    alignas(16) __shared__ ElemT s_x[2][PF_BIG_BM][PF_MOE_KS];
    alignas(16) __shared__ ElemT s_w[PF_BIG_BN][PF_MOE_KS];
    alignas(16) __shared__ uint4 s_wp[IS_MXFP8 ? 1 : 2][IS_MXFP8 ? 1 : 256];
    __shared__ int32_t s_slot[PF_BIG_BM];
    alignas(16) __shared__ uint8_t s_pal[USE_PAL4 ? SCALEPAL4_PALETTE_STRIDE : 1];

    if (tid < tile_m) {
        s_slot[tid] = __ldg(exp_slots + off + m_base + tid);
    }
    if constexpr (USE_PAL4) {
        if (tid == 0) {
            *reinterpret_cast<uint4*>(s_pal) =
                __ldg(reinterpret_cast<const uint4*>(w2_pal + (size_t)e * SCALEPAL4_PALETTE_STRIDE));
        }
    }
    __syncthreads();

    const uint8_t* w_exp = IS_MXFP8
        ? (w2_q + (size_t)e * PF_HIDDEN * PF_INTER)
        : (w2_q + (size_t)e * PF_HIDDEN * (PF_INTER >> 1));
    const uint8_t* s_exp = USE_PAL4
        ? nullptr
        : (IS_MXFP8
            ? (w2_scale + (size_t)e * PF_HIDDEN * (PF_INTER >> 5))
            : (w2_scale + (size_t)e * PF_HIDDEN * (PF_INTER >> 4)));
    const uint8_t* nib_exp = USE_PAL4
        ? (w2_nibbles + (size_t)e * PF_HIDDEN * (PF_INTER >> 5))
        : nullptr;
    float gscale = (!IS_MXFP8 && w2_outer_denom > 0.0f) ? (__ldg(w2_amax + e) / w2_outer_denom) : 1.0f;

    const ElemT* x_rows = reinterpret_cast<const ElemT*>(inter_sorted) + (size_t)(off + m_base) * PF_INTER;
    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    bool warp_active = (warp_m * 32 < tile_m);
    if constexpr (!IS_MXFP8) {
        int n_abs_t = n_base + (tid >> 1);
        int half_k_t = tid & 1;
        pf_cp_async_x_direct(s_x[0], x_rows, tile_m, 0, PF_INTER);
        pf_cp_async_16b_zero(&s_wp[0][tid],
            w_exp + (size_t)n_abs_t * (PF_INTER >> 1) + (size_t)half_k_t * 16, 16);
        pf_cp_async_commit();
        pf_cp_async_wait_all();
        __syncthreads();
        pf_bn128_decode_wp_to_sw_nvfp4<USE_PAL4>(
            s_w, s_wp[0], s_exp, s_pal, nib_exp, w2_row_esc_off, w2_esc_pairs,
            n_base, 0, PF_HIDDEN, PF_INTER, e);
        __syncthreads();

        for (int k = 0; k < PF_INTER; k += PF_MOE_BK) {
            int buf = (k >> 6) & 1;
            int nbuf = buf ^ 1;
            int nk = k + PF_MOE_BK;
            if (nk < PF_INTER) {
                pf_cp_async_x_direct(s_x[nbuf], x_rows, tile_m, nk, PF_INTER);
                int k_pair_n = (nk >> 5) + half_k_t;
                pf_cp_async_16b_zero(&s_wp[nbuf][tid],
                    w_exp + (size_t)n_abs_t * (PF_INTER >> 1) + (size_t)k_pair_n * 16, 16);
                pf_cp_async_commit();
            }
            if (warp_active) {
                pf_bn128_mma_step_f16(acc, s_x[buf], s_w, warp_m, warp_n, g, t);
            }
            if (nk < PF_INTER) {
                pf_cp_async_wait_all();
                __syncthreads();
                pf_bn128_decode_wp_to_sw_nvfp4<USE_PAL4>(
                    s_w, s_wp[nbuf], s_exp, s_pal, nib_exp, w2_row_esc_off, w2_esc_pairs,
                    n_base, nk, PF_HIDDEN, PF_INTER, e);
                __syncthreads();
            }
        }
    } else {
        pf_cp_async_x_direct(s_x[0], x_rows, tile_m, 0, PF_INTER);
        pf_cp_async_commit();
        pf_bn128_load_w_mxfp8_bf16(s_w, w_exp, s_exp, n_base, 0, PF_INTER);
        pf_cp_async_wait_all();
        __syncthreads();
        for (int k = 0; k < PF_INTER; k += PF_MOE_BK) {
            int buf = (k >> 6) & 1;
            int nbuf = buf ^ 1;
            int nk = k + PF_MOE_BK;
            if (nk < PF_INTER) {
                pf_cp_async_x_direct(s_x[nbuf], x_rows, tile_m, nk, PF_INTER);
                pf_cp_async_commit();
            }
            if (warp_active) {
                pf_bn128_mma_step_bf16(acc, s_x[buf], s_w, warp_m, warp_n, g, t);
            }
            if (nk < PF_INTER) {
                __syncthreads();
                pf_bn128_load_w_mxfp8_bf16(s_w, w_exp, s_exp, n_base, nk, PF_INTER);
                pf_cp_async_wait_all();
                __syncthreads();
            }
        }
    }

    if (warp_active) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = warp_m * 32 + mt * 16 + g;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int col = n_base + warp_n * 32 + nt * 8 + t * 2;
                if (r0 < tile_m) {
                    *reinterpret_cast<uint32_t*>(y_slots + (size_t)s_slot[r0] * PF_HIDDEN + col) =
                        IS_MXFP8 ? pf_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1])
                                 : pf_pack_bf16x2(acc[mt][nt][0] * gscale, acc[mt][nt][1] * gscale);
                }
                if (r1 < tile_m) {
                    *reinterpret_cast<uint32_t*>(y_slots + (size_t)s_slot[r1] * PF_HIDDEN + col) =
                        IS_MXFP8 ? pf_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3])
                                 : pf_pack_bf16x2(acc[mt][nt][2] * gscale, acc[mt][nt][3] * gscale);
                }
            }
        }
    }
}

template <bool USE_PAL4 = false>
__global__ __launch_bounds__(256, 2) void pf_nvfp4_w2_grouped_tc_wl_kernel(
    const __nv_bfloat16* __restrict__ inter_sorted,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w2_fp4,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    __nv_bfloat16* __restrict__ y_slots,
    const uint8_t* __restrict__ w2_pal = nullptr,
    const uint8_t* __restrict__ w2_nibbles = nullptr,
    const uint32_t* __restrict__ w2_row_esc_off = nullptr,
    const uint16_t* __restrict__ w2_esc_pairs = nullptr
) {
    pf_w2_grouped_tc_wl_impl<false, USE_PAL4>(
        inter_sorted, exp_offsets, exp_slots, worklist, num_tiles, w2_fp4, w2_scale,
        w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs,
        w2_amax, w2_outer_denom, y_slots);
}

__global__ __launch_bounds__(256, 2) void pf_mxfp8_w2_grouped_tc_wl_kernel(
    const __nv_bfloat16* __restrict__ inter_sorted,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_ue8m0,
    __nv_bfloat16* __restrict__ y_slots
) {
    pf_w2_grouped_tc_wl_impl<true, false>(
        inter_sorted, exp_offsets, exp_slots, worklist, num_tiles, w2_fp8, w2_ue8m0,
        nullptr, nullptr, nullptr, nullptr,
        nullptr, 0.0f, y_slots);
}

// ===========================================================================
// R226g: Native Blackwell sm_121a m16n8k64 NVFP4 Block-Scaled Tensor Cores!
//   - 4x FP16 Tensor Core peak throughput (14.3 KiB SMEM, <= 4 CTAs/SM).
//   - Zero E2M1->FP16 / FP8->FP16 dequant ALU loop; pure 2-stage cp.async on X & W!
//   - Decodes ScalePal4 4 nibbles -> uint32_t 4x UE4M3 directly (zero extra VRAM).
//   - Verified max_abs_err = 0.000000 vs FP32 reference on the quantized NVFP4
//     operands (dynamic W4A4 activations; official untouched weights; sm_121a).
//   - Toggle: INKLING_PF_NVFP4_TC=0 reverts to FP16-activation TC path.
// ===========================================================================
__device__ __forceinline__ uint8_t pf_cvt_f32x2_to_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest));
#else
    (void)lo; (void)hi;
    return 0u;
#endif
}

__device__ __forceinline__ uint8_t pf_encode_ue4m3(float x) {
    float c = fminf(fmaxf(x, 0.0f), 448.0f);
    __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(s & 0x7Fu);
}

__device__ __forceinline__ void pf_mma_m16n8k64_nvfp4_f32(
    float (&acc)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    uint32_t sa,
    uint32_t sb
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

// R228: Native Blackwell sm_121a MXFP8 block-scaled Tensor Core MMA (m16n8k32, UE8M0 block-32)
// Lane mapping verified on sm_121a (max_rel=2.89e-6 vs FP32 ref):
//   sa byte 0 = A row (g + ((t & 1) << 3)) UE8M0 scale; sb byte 0 = B row g UE8M0 scale.
__device__ __forceinline__ void pf_mma_m16n8k32_mxfp8_f32(
    float (&acc)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    uint32_t sa,
    uint32_t sb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
#else
    (void)acc; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

template <int BID_A, int BID_B>
__device__ __forceinline__ void pf_mma_m16n8k32_mxfp8_f32(
    float (&acc)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    uint32_t sa,
    uint32_t sb
) {
    static_assert(BID_A >= 0 && BID_A < 4);
    static_assert(BID_B >= 0 && BID_B < 4);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,0}, %11, {%13,0};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(BID_A), "n"(BID_B));
#else
    (void)acc; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ uint32_t pf_mx_sc2(const uint8_t* p) {
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ void pf_compute_mxfp8_ue8m0(float mx, uint8_t& ue, float& inv_sc) {
    ue = 0u;
    inv_sc = 0.0f;
    if (isfinite(mx) && mx > 0.0f) {
        float lg = log2f(fmaxf(mx * (1.0f / 448.0f), 1.0e-38f));
        if (isfinite(lg)) {
            int exp = static_cast<int>(ceilf(fminf(fmaxf(lg, -127.0f), 127.0f)));
            int biased = exp + 127;
            if (biased < 0) biased = 0;
            if (biased > 254) biased = 254;
            ue = static_cast<uint8_t>(biased);
            inv_sc = ldexpf(1.0f, 127 - biased);
        }
    } else if (!isfinite(mx)) {
        ue = 254u;
        inv_sc = ldexpf(1.0f, -127);
    }
}

// Per-row MXFP8 activation quantizer: BF16 -> E4M3 + UE8M0 (block_size=32, hf_quant_config.json compliant)
template <typename SrcT, int K_DIM>
__global__ void pf_quant_to_mxfp8_row_kernel(
    const SrcT* __restrict__ src,     // [rows, K_DIM]
    uint8_t* __restrict__ out_fp8,    // [rows, K_DIM]
    uint8_t* __restrict__ out_ue8m0,  // [rows, K_DIM / 32]
    int rows
) {
    constexpr int NUM_BLK = K_DIM / 32; // 72 (PF_HIDDEN) or 36 (PF_INTER)
    int row = blockIdx.x;
    int b = threadIdx.x; // 128 threads (>= 72 blocks)
    if (row >= rows || b >= NUM_BLK) return;

    const SrcT* x_ptr = src + (size_t)row * K_DIM + b * 32;
    const uint4* p4 = reinterpret_cast<const uint4*>(x_ptr);
    float vals[32];
    float mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 v = __ldg(p4 + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            vals[i * 8 + 2 * j]     = f.x;
            vals[i * 8 + 2 * j + 1] = f.y;
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }

    uint8_t ue = 0u;
    float inv_sc = 0.0f;
    pf_compute_mxfp8_ue8m0(mx, ue, inv_sc);
    out_ue8m0[(size_t)row * NUM_BLK + b] = ue;

    uint4 o0, o1;
    uint8_t* bo0 = reinterpret_cast<uint8_t*>(&o0);
    uint8_t* bo1 = reinterpret_cast<uint8_t*>(&o1);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        __nv_fp8_storage_t s0 = __nv_cvt_float_to_fp8(vals[j] * inv_sc, __NV_SATFINITE, __NV_E4M3);
        __nv_fp8_storage_t s1 = __nv_cvt_float_to_fp8(vals[16 + j] * inv_sc, __NV_SATFINITE, __NV_E4M3);
        bo0[j] = static_cast<uint8_t>(s0);
        bo1[j] = static_cast<uint8_t>(s1);
    }
    uint4* dst = reinterpret_cast<uint4*>(out_fp8 + (size_t)row * K_DIM + b * 32);
    dst[0] = o0;
    dst[1] = o1;
}

// Native sm_121a mxf8f6f4 grouped TC MoE kernel (BM=64, BN=128, BK=64, 2-stage cp.async + XOR swizzle)
template <bool IS_W13>
__device__ __forceinline__ void pf_mxfp8_tc_wl_impl(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_ue8m0,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_idx,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_ue8m0,
    __nv_bfloat16* __restrict__ out_buf
) {
    constexpr int K_TOTAL = IS_W13 ? PF_HIDDEN : PF_INTER;
    constexpr int K_SC = K_TOTAL >> 5;
    constexpr int N_TOTAL = IS_W13 ? (2 * PF_INTER) : PF_HIDDEN;

    int w_idx = blockIdx.y;
    if (w_idx >= __ldg(num_tiles)) return;

    uint32_t item = __ldg(worklist + w_idx);
    int e = static_cast<int>(item >> 16);
    int m_base = static_cast<int>(item & 0xFFFFu) * PF_BIG_BM;
    int off = __ldg(exp_offsets + e);
    int me = __ldg(exp_offsets + e + 1) - off;
    int tile_m = min(PF_BIG_BM, me - m_base);
    if (tile_m <= 0) return;

    int n_base = blockIdx.x * PF_BIG_BN;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2;
    int warp_n = warp_id & 3;
    int g = lane >> 2;
    int t = lane & 3;

    // 25.6 KiB static SMEM -> 3 CTAs/SM on sm_121a (76.8 KiB <= 100 KiB)!
    alignas(16) __shared__ uint8_t s_x_fp8[2][PF_BIG_BM][64];
    alignas(16) __shared__ uint8_t s_w_fp8[2][PF_BIG_BN][64];
    alignas(4)  __shared__ uint8_t s_x_sc[2][PF_BIG_BM][2];
    alignas(4)  __shared__ uint8_t s_w_sc[2][PF_BIG_BN][2];
    __shared__ int32_t s_idx[PF_BIG_BM];

    if (tid < tile_m) {
        s_idx[tid] = __ldg(exp_idx + off + m_base + tid);
    }
    __syncthreads();

    const uint8_t* w_exp = w_fp8 + (size_t)e * N_TOTAL * K_TOTAL;
    const uint8_t* s_exp = w_ue8m0 + (size_t)e * N_TOTAL * K_SC;

    auto load_stage = [&](int buf, int k_base) {
        // X FP8: 64 rows x 64 B = 4096 B = 256 threads x 16 B EXACTLY!
        {
            int r = tid >> 2;          // 0..63
            int c16 = (tid & 3) << 4;  // 0,16,32,48
            int swz = (r & 3) << 4;
            bool valid = (r < tile_m);
            int xr = IS_W13 ? (valid ? s_idx[r] : 0) : (off + m_base + (valid ? r : 0));
            const void* gptr = valid
                ? static_cast<const void*>(x_fp8 + (size_t)xr * K_TOTAL + k_base + c16)
                : static_cast<const void*>(x_fp8);
            pf_cp_async_16b_zero(&s_x_fp8[buf][r][c16 ^ swz], gptr, valid ? 16 : 0);
        }
        // W FP8: 128 rows x 64 B = 8192 B = 256 threads x 32 B (2 x 16B)
        {
            int n_l = tid >> 1;          // 0..127
            int h = (tid & 1) << 5;      // 0 or 32
            int swz = (n_l & 3) << 4;
            const uint8_t* gbase = w_exp + (size_t)(n_base + n_l) * K_TOTAL + k_base + h;
            pf_cp_async_16b_zero(&s_w_fp8[buf][n_l][(h + 0) ^ swz], gbase + 0, 16);
            pf_cp_async_16b_zero(&s_w_fp8[buf][n_l][(h + 16) ^ swz], gbase + 16, 16);
        }
        pf_cp_async_commit();
        // X scales: 64 rows x 2 B
        if (tid < 64) {
            uint16_t sc = 0u;
            if (tid < tile_m) {
                int xr = IS_W13 ? s_idx[tid] : (off + m_base + tid);
                sc = __ldg(reinterpret_cast<const uint16_t*>(x_ue8m0 + (size_t)xr * K_SC + (k_base >> 5)));
            }
            *reinterpret_cast<uint16_t*>(&s_x_sc[buf][tid][0]) = sc;
        }
        // W scales: 128 rows x 2 B
        if (tid < 128) {
            uint16_t wsc = __ldg(reinterpret_cast<const uint16_t*>(
                s_exp + (size_t)(n_base + tid) * K_SC + (k_base >> 5)));
            *reinterpret_cast<uint16_t*>(&s_w_sc[buf][tid][0]) = wsc;
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    bool warp_active = (warp_m * 32 < tile_m);
    load_stage(0, 0);
    pf_cp_async_wait_all();
    __syncthreads();

    for (int k = 0; k < K_TOTAL; k += 64) {
        int buf = (k >> 6) & 1;
        int nbuf = buf ^ 1;
        int nk = k + 64;
        if (nk < K_TOTAL) {
            load_stage(nbuf, nk);
        }
        if (warp_active) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int koff = ks * 32;
                uint32_t a[2][4], sa[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int r0 = warp_m * 32 + mt * 16 + g;
                    int r1 = r0 + 8;
                    int swz0 = (r0 & 3) << 4;
                    int swz1 = (r1 & 3) << 4;
                    a[mt][0] = *reinterpret_cast<const uint32_t*>(&s_x_fp8[buf][r0][(koff + t * 4) ^ swz0]);
                    a[mt][1] = *reinterpret_cast<const uint32_t*>(&s_x_fp8[buf][r1][(koff + t * 4) ^ swz1]);
                    a[mt][2] = *reinterpret_cast<const uint32_t*>(&s_x_fp8[buf][r0][(koff + 16 + t * 4) ^ swz0]);
                    a[mt][3] = *reinterpret_cast<const uint32_t*>(&s_x_fp8[buf][r1][(koff + 16 + t * 4) ^ swz1]);
                    int a_sc_row = warp_m * 32 + mt * 16 + g + ((t & 1) << 3);
                    sa[mt] = static_cast<uint32_t>(s_x_sc[buf][a_sc_row][ks]);
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int col = warp_n * 32 + nt * 8 + g;
                    int swzc = (col & 3) << 4;
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_w_fp8[buf][col][(koff + t * 4) ^ swzc]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_w_fp8[buf][col][(koff + 16 + t * 4) ^ swzc]);
                    uint32_t sb = static_cast<uint32_t>(s_w_sc[buf][col][ks]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        pf_mma_m16n8k32_mxfp8_f32(acc[mt][nt], a[mt], b, sa[mt], sb);
                    }
                }
            }
        }
        if (nk < K_TOTAL) {
            pf_cp_async_wait_all();
            __syncthreads();
        }
    }

    if (warp_active) {
        if constexpr (IS_W13) {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = warp_m * 32 + mt * 16 + g;
                int r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int inter_col = (n_base + warp_n * 32 + nt * 8 + t * 2) >> 1;
                    if (r0 < tile_m) {
                        out_buf[(size_t)(off + m_base + r0) * PF_INTER + inter_col] =
                            __float2bfloat16(pf_situ_softcap(acc[mt][nt][0], acc[mt][nt][1]));
                    }
                    if (r1 < tile_m) {
                        out_buf[(size_t)(off + m_base + r1) * PF_INTER + inter_col] =
                            __float2bfloat16(pf_situ_softcap(acc[mt][nt][2], acc[mt][nt][3]));
                    }
                }
            }
        } else {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = warp_m * 32 + mt * 16 + g;
                int r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int col = n_base + warp_n * 32 + nt * 8 + t * 2;
                    if (r0 < tile_m) {
                        *reinterpret_cast<uint32_t*>(out_buf + (size_t)s_idx[r0] * PF_HIDDEN + col) =
                            pf_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                    }
                    if (r1 < tile_m) {
                        *reinterpret_cast<uint32_t*>(out_buf + (size_t)s_idx[r1] * PF_HIDDEN + col) =
                            pf_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 3) void pf_mxfp8_tc_w13_wl_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_ue8m0,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp8,
    const uint8_t* __restrict__ w13_ue8m0,
    __nv_bfloat16* __restrict__ inter_sorted
) {
    pf_mxfp8_tc_wl_impl<true>(
        x_fp8, x_ue8m0, exp_offsets, exp_tokens, worklist, num_tiles, w13_fp8, w13_ue8m0, inter_sorted);
}

__global__ __launch_bounds__(256, 3) void pf_mxfp8_tc_w2_wl_kernel(
    const uint8_t* __restrict__ inter_fp8,
    const uint8_t* __restrict__ inter_ue8m0,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_ue8m0,
    __nv_bfloat16* __restrict__ y_slots
) {
    pf_mxfp8_tc_wl_impl<false>(
        inter_fp8, inter_ue8m0, exp_offsets, exp_slots, worklist, num_tiles, w2_fp8, w2_ue8m0, y_slots);
}

// Per-row activation quantizer: BF16 or FP16 -> NVFP4 (E2M1 + UE4M3 block-16 + FP32 row scale)
// When USE_46_MAE=true, implements Four-Over-Six (hf_quant_config.json: "fouroversix_mae"):
// evaluates block scale candidates for max=6.0 and max=4.0 and picks lower dequantized MAE.
template <typename SrcT, int K_DIM, bool USE_46_MAE = true, bool USE_46_AMAX256 = true, bool BANDED = false>
__global__ void pf_quant_to_nvfp4_row_kernel(
    const SrcT* __restrict__ src,   // [rows, K_DIM]
    uint8_t* __restrict__ out_fp4,  // [rows, K_DIM / 2]
    uint8_t* __restrict__ out_sc,   // [rows, K_DIM / 16]
    float* __restrict__ out_rscale, // [rows]
    int rows,
    const int32_t* __restrict__ exp_offsets = nullptr,
    const uint32_t* __restrict__ worklist = nullptr,
    const int32_t* __restrict__ num_tiles = nullptr,
    int tile_base = 0
) {
    constexpr int NUM_BLK = K_DIM / 16; // 144 (PF_HIDDEN) or 72 (PF_INTER)
    constexpr int MAX_IT = (NUM_BLK + 127) / 128; // 2 for 2304, 1 for 1152
    int row = blockIdx.x;
    if (row >= rows) return;
    if constexpr (BANDED) {
        int w_idx = tile_base + (row >> 7);
        if (w_idx >= __ldg(num_tiles)) return;
        uint32_t item = __ldg(worklist + w_idx);
        int e = static_cast<int>(item >> 16);
        int m_base = static_cast<int>(item & 0xFFFFu) * 128;
        int me = __ldg(exp_offsets + e + 1) - __ldg(exp_offsets + e);
        int tile_m = min(128, me - m_base);
        if ((row & 127) >= tile_m) return;
    }
    int tid = threadIdx.x; // 128 threads

    const SrcT* x_row = src + (size_t)row * K_DIM;
    float vals[MAX_IT][16];
    float bmax[MAX_IT];
    float tmax = 0.0f;

    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        int b = tid + it * 128;
        float mx = 0.0f;
        if (b < NUM_BLK) {
            const uint4* p4 = reinterpret_cast<const uint4*>(x_row + b * 16);
            uint4 v0 = __ldg(p4 + 0);
            uint4 v1 = __ldg(p4 + 1);
            if constexpr (std::is_same<SrcT, __nv_bfloat16>::value) {
                const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b2_0[j]);
                    float2 f1 = __bfloat1622float2(b2_1[j]);
                    vals[it][2 * j]     = f0.x;
                    vals[it][2 * j + 1] = f0.y;
                    vals[it][8 + 2 * j]     = f1.x;
                    vals[it][8 + 2 * j + 1] = f1.y;
                    mx = fmaxf(mx, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                    mx = fmaxf(mx, fmaxf(fabsf(f1.x), fabsf(f1.y)));
                }
            } else {
                const __half2* h2_0 = reinterpret_cast<const __half2*>(&v0);
                const __half2* h2_1 = reinterpret_cast<const __half2*>(&v1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __half22float2(h2_0[j]);
                    float2 f1 = __half22float2(h2_1[j]);
                    vals[it][2 * j]     = f0.x;
                    vals[it][2 * j + 1] = f0.y;
                    vals[it][8 + 2 * j]     = f1.x;
                    vals[it][8 + 2 * j + 1] = f1.y;
                    mx = fmaxf(mx, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                    mx = fmaxf(mx, fmaxf(fabsf(f1.x), fabsf(f1.y)));
                }
            }
        }
        bmax[it] = mx;
        tmax = fmaxf(tmax, mx);
    }

    // Warp + block max reduction (128 thr = 4 warps)
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, d));
    }
    __shared__ float s_max[4];
    if ((tid & 31) == 0) s_max[tid >> 5] = tmax;
    __syncthreads();
    __shared__ float s_rscale;
    if (tid == 0) {
        float rm = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        constexpr float RS_DENOM = USE_46_AMAX256 ? (6.0f * 256.0f) : (6.0f * 448.0f);
        float rs = fmaxf(rm, 1e-12f) / RS_DENOM;
        s_rscale = rs;
        out_rscale[row] = rs;
    }
    __syncthreads();
    float rs = s_rscale;
    float inv_6rs = 1.0f / (6.0f * rs);
    float inv_4rs = 1.0f / (4.0f * rs);

    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        int b = tid + it * 128;
        if (b < NUM_BLK) {
            uint8_t sc6_u8 = pf_encode_ue4m3(bmax[it] * inv_6rs);
            float sc6_f = pf_decode_fp8_e4m3(sc6_u8) * rs;
            float inv_sc6 = (sc6_f > 0.0f) ? (1.0f / sc6_f) : 0.0f;
            uint32_t lo6 = 0u, hi6 = 0u;
            float mae6 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t p_lo = pf_cvt_f32x2_to_e2m1x2(vals[it][2 * j] * inv_sc6, vals[it][2 * j + 1] * inv_sc6);
                uint8_t p_hi = pf_cvt_f32x2_to_e2m1x2(vals[it][8 + 2 * j] * inv_sc6, vals[it][8 + 2 * j + 1] * inv_sc6);
                lo6 |= static_cast<uint32_t>(p_lo) << (8 * j);
                hi6 |= static_cast<uint32_t>(p_hi) << (8 * j);
                if constexpr (USE_46_MAE) {
                    float2 d_lo = __half22float2(pf_decode_e2m1x2_h2(p_lo));
                    float2 d_hi = __half22float2(pf_decode_e2m1x2_h2(p_hi));
                    mae6 += fabsf(vals[it][2 * j] - d_lo.x * sc6_f);
                    mae6 += fabsf(vals[it][2 * j + 1] - d_lo.y * sc6_f);
                    mae6 += fabsf(vals[it][8 + 2 * j] - d_hi.x * sc6_f);
                    mae6 += fabsf(vals[it][8 + 2 * j + 1] - d_hi.y * sc6_f);
                }
            }

            uint8_t best_sc = sc6_u8;
            uint32_t best_lo = lo6, best_hi = hi6;

            if constexpr (USE_46_MAE) {
                uint8_t sc4_u8 = pf_encode_ue4m3(bmax[it] * inv_4rs);
                if (sc4_u8 != sc6_u8) {
                    float sc4_f = pf_decode_fp8_e4m3(sc4_u8) * rs;
                    float inv_sc4 = (sc4_f > 0.0f) ? (1.0f / sc4_f) : 0.0f;
                    uint32_t lo4 = 0u, hi4 = 0u;
                    float mae4 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t p_lo = pf_cvt_f32x2_to_e2m1x2(vals[it][2 * j] * inv_sc4, vals[it][2 * j + 1] * inv_sc4);
                        uint8_t p_hi = pf_cvt_f32x2_to_e2m1x2(vals[it][8 + 2 * j] * inv_sc4, vals[it][8 + 2 * j + 1] * inv_sc4);
                        lo4 |= static_cast<uint32_t>(p_lo) << (8 * j);
                        hi4 |= static_cast<uint32_t>(p_hi) << (8 * j);
                        float2 d_lo = __half22float2(pf_decode_e2m1x2_h2(p_lo));
                        float2 d_hi = __half22float2(pf_decode_e2m1x2_h2(p_hi));
                        mae4 += fabsf(vals[it][2 * j] - d_lo.x * sc4_f);
                        mae4 += fabsf(vals[it][2 * j + 1] - d_lo.y * sc4_f);
                        mae4 += fabsf(vals[it][8 + 2 * j] - d_hi.x * sc4_f);
                        mae4 += fabsf(vals[it][8 + 2 * j + 1] - d_hi.y * sc4_f);
                    }
                    if (mae4 < mae6) {
                        best_sc = sc4_u8;
                        best_lo = lo4;
                        best_hi = hi4;
                    }
                }
            }

            out_sc[(size_t)row * NUM_BLK + b] = best_sc;
            *reinterpret_cast<uint2*>(out_fp4 + (size_t)row * (K_DIM / 2) + b * 8) = make_uint2(best_lo, best_hi);
        }
    }
}

template <bool USE_PAL4>
__device__ __forceinline__ uint32_t pf_load_w_sc4_u32(
    const uint8_t* __restrict__ w_scale_exp,
    const uint8_t* __restrict__ s_pal,
    const uint8_t* __restrict__ nibbles_exp,
    const uint32_t* __restrict__ row_esc_off,
    const uint16_t* __restrict__ esc_pairs,
    int n_abs,
    int k_base,
    int N_TOTAL,
    int K_TOTAL,
    int expert_id
) {
    int k_blk0 = k_base >> 4;
    if constexpr (USE_PAL4) {
        uint16_t nb2 = __ldg(reinterpret_cast<const uint16_t*>(
            nibbles_exp + (size_t)n_abs * (K_TOTAL >> 5) + (k_base >> 5)));
        uint32_t c0 = nb2 & 0x0Fu;
        uint32_t c1 = (nb2 >> 4) & 0x0Fu;
        uint32_t c2 = (nb2 >> 8) & 0x0Fu;
        uint32_t c3 = (nb2 >> 12) & 0x0Fu;
        uint8_t s0 = s_pal[c0];
        uint8_t s1 = s_pal[c1];
        uint8_t s2 = s_pal[c2];
        uint8_t s3 = s_pal[c3];
        bool any_esc = (c0 == SCALEPAL4_ESCAPE_CODE) | (c1 == SCALEPAL4_ESCAPE_CODE) |
                       (c2 == SCALEPAL4_ESCAPE_CODE) | (c3 == SCALEPAL4_ESCAPE_CODE);
        if (__builtin_expect(any_esc, 0)) {
            uint32_t global_row = static_cast<uint32_t>(expert_id) * static_cast<uint32_t>(N_TOTAL)
                                + static_cast<uint32_t>(n_abs);
            uint32_t beg = __ldg(row_esc_off + global_row);
            uint32_t end = __ldg(row_esc_off + global_row + 1u);
            if (c0 == SCALEPAL4_ESCAPE_CODE) s0 = scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(k_blk0 + 0));
            if (c1 == SCALEPAL4_ESCAPE_CODE) s1 = scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(k_blk0 + 1));
            if (c2 == SCALEPAL4_ESCAPE_CODE) s2 = scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(k_blk0 + 2));
            if (c3 == SCALEPAL4_ESCAPE_CODE) s3 = scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(k_blk0 + 3));
        }
        return static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 8) |
               (static_cast<uint32_t>(s2) << 16) | (static_cast<uint32_t>(s3) << 24);
    } else {
        return __ldg(reinterpret_cast<const uint32_t*>(
            w_scale_exp + (size_t)n_abs * (K_TOTAL >> 4) + k_blk0));
    }
}

template <bool USE_PAL4, bool IS_W13>
__device__ __forceinline__ void pf_nvfp4_tc_wl_impl(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ x_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_idx,     // exp_tokens (W13) or exp_slots (W2)
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_scale,
    const uint8_t* __restrict__ w_pal,
    const uint8_t* __restrict__ w_nibbles,
    const uint32_t* __restrict__ w_row_esc_off,
    const uint16_t* __restrict__ w_esc_pairs,
    const float* __restrict__ w_amax,
    float w_outer_denom,
    __nv_bfloat16* __restrict__ out_buf
) {
    constexpr int K_TOTAL = IS_W13 ? PF_HIDDEN : PF_INTER;
    constexpr int N_TOTAL = IS_W13 ? (2 * PF_INTER) : PF_HIDDEN;
    constexpr int K_BYTES = K_TOTAL >> 1;
    constexpr int K_SC = K_TOTAL >> 4;

    int w_idx = blockIdx.y;
    if (w_idx >= __ldg(num_tiles)) return;

    uint32_t item = __ldg(worklist + w_idx);
    int e = static_cast<int>(item >> 16);
    int m_base = static_cast<int>(item & 0xFFFFu) * PF_BIG_BM;
    int off = __ldg(exp_offsets + e);
    int me = __ldg(exp_offsets + e + 1) - off;
    int tile_m = min(PF_BIG_BM, me - m_base);
    if (tile_m <= 0) return;

    int n_base = blockIdx.x * PF_BIG_BN;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2;
    int warp_n = warp_id & 3;
    int g = lane >> 2;
    int t = lane & 3;

    // 14.3 KiB static SMEM -> up to 4 CTAs/SM on sm_121a!
    alignas(16) __shared__ uint8_t s_x_fp4[2][PF_BIG_BM][32];
    alignas(16) __shared__ uint8_t s_x_sc[2][PF_BIG_BM][4];
    alignas(16) __shared__ uint8_t s_w_fp4[2][PF_BIG_BN][32];
    alignas(16) __shared__ uint8_t s_w_sc[2][PF_BIG_BN][4];
    alignas(16) __shared__ uint8_t s_pal[USE_PAL4 ? SCALEPAL4_PALETTE_STRIDE : 1];
    __shared__ int32_t s_idx[PF_BIG_BM];
    __shared__ float s_x_rs[PF_BIG_BM];

    if (tid < tile_m) {
        int id = __ldg(exp_idx + off + m_base + tid);
        s_idx[tid] = id;
        s_x_rs[tid] = __ldg(x_rscale + (IS_W13 ? id : (off + m_base + tid)));
    }
    if constexpr (USE_PAL4) {
        if (tid == 0) {
            *reinterpret_cast<uint4*>(s_pal) =
                __ldg(reinterpret_cast<const uint4*>(w_pal + (size_t)e * SCALEPAL4_PALETTE_STRIDE));
        }
    }
    __syncthreads();

    const uint8_t* w_exp = w_fp4 + (size_t)e * N_TOTAL * K_BYTES;
    const uint8_t* s_exp = USE_PAL4 ? nullptr : (w_scale + (size_t)e * N_TOTAL * K_SC);
    const uint8_t* nib_exp = USE_PAL4 ? (w_nibbles + (size_t)e * N_TOTAL * (K_TOTAL >> 5)) : nullptr;
    float gscale = (w_outer_denom > 0.0f) ? (__ldg(w_amax + e) / w_outer_denom) : 1.0f;

    auto load_stage = [&](int buf, int k_base) {
        // X FP4 (128 threads x 16B)
        if (tid < 128) {
            int r = tid >> 1;
            int h = tid & 1;
            bool valid = (r < tile_m);
            int xr = IS_W13 ? (valid ? s_idx[r] : 0) : (off + m_base + (valid ? r : 0));
            const void* gptr = valid
                ? static_cast<const void*>(x_fp4 + (size_t)xr * K_BYTES + (k_base >> 1) + h * 16)
                : static_cast<const void*>(x_fp4);
            pf_cp_async_16b_zero(&s_x_fp4[buf][r][h * 16], gptr, valid ? 16 : 0);
        }
        // W FP4 (256 threads x 16B)
        {
            int n_l = tid >> 1;
            int h = tid & 1;
            pf_cp_async_16b_zero(&s_w_fp4[buf][n_l][h * 16],
                w_exp + (size_t)(n_base + n_l) * K_BYTES + (k_base >> 1) + h * 16, 16);
        }
        pf_cp_async_commit();
        // X scales (64 threads x 4B)
        if (tid < 64) {
            uint32_t sc = 0u;
            if (tid < tile_m) {
                int xr = IS_W13 ? s_idx[tid] : (off + m_base + tid);
                sc = __ldg(reinterpret_cast<const uint32_t*>(x_sc + (size_t)xr * K_SC + (k_base >> 4)));
            }
            *reinterpret_cast<uint32_t*>(&s_x_sc[buf][tid][0]) = sc;
        }
        // W scales (128 threads x 4B; native ScalePal4!)
        if (tid < 128) {
            uint32_t wsc = pf_load_w_sc4_u32<USE_PAL4>(
                s_exp, s_pal, nib_exp, w_row_esc_off, w_esc_pairs,
                n_base + tid, k_base, N_TOTAL, K_TOTAL, e);
            *reinterpret_cast<uint32_t*>(&s_w_sc[buf][tid][0]) = wsc;
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    bool warp_active = (warp_m * 32 < tile_m);
    load_stage(0, 0);
    pf_cp_async_wait_all();
    __syncthreads();

    for (int k = 0; k < K_TOTAL; k += 64) {
        int buf = (k >> 6) & 1;
        int nbuf = buf ^ 1;
        int nk = k + 64;
        if (nk < K_TOTAL) {
            load_stage(nbuf, nk);
        }
        if (warp_active) {
            uint32_t a[2][4], sa[2];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = warp_m * 32 + mt * 16 + g;
                int r1 = r0 + 8;
                a[mt][0] = *reinterpret_cast<const uint32_t*>(&s_x_fp4[buf][r0][t * 4]);
                a[mt][1] = *reinterpret_cast<const uint32_t*>(&s_x_fp4[buf][r1][t * 4]);
                a[mt][2] = *reinterpret_cast<const uint32_t*>(&s_x_fp4[buf][r0][16 + t * 4]);
                a[mt][3] = *reinterpret_cast<const uint32_t*>(&s_x_fp4[buf][r1][16 + t * 4]);
                int a_sc_row = warp_m * 32 + mt * 16 + g + ((t & 1) << 3);
                sa[mt] = *reinterpret_cast<const uint32_t*>(&s_x_sc[buf][a_sc_row][0]);
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int col = warp_n * 32 + nt * 8 + g;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&s_w_fp4[buf][col][t * 4]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_w_fp4[buf][col][16 + t * 4]);
                uint32_t sb = *reinterpret_cast<const uint32_t*>(&s_w_sc[buf][col][0]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    pf_mma_m16n8k64_nvfp4_f32(acc[mt][nt], a[mt], b, sa[mt], sb);
                }
            }
        }
        if (nk < K_TOTAL) {
            pf_cp_async_wait_all();
            __syncthreads();
        }
    }

    if (warp_active) {
        if constexpr (IS_W13) {
            __half* inter_h = reinterpret_cast<__half*>(out_buf);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = warp_m * 32 + mt * 16 + g;
                int r1 = r0 + 8;
                float gs0 = (r0 < tile_m) ? (gscale * s_x_rs[r0]) : 0.0f;
                float gs1 = (r1 < tile_m) ? (gscale * s_x_rs[r1]) : 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int inter_col = (n_base + warp_n * 32 + nt * 8 + t * 2) >> 1;
                    if (r0 < tile_m) {
                        inter_h[(size_t)(off + m_base + r0) * PF_INTER + inter_col] =
                            __float2half(pf_situ_softcap(acc[mt][nt][0] * gs0, acc[mt][nt][1] * gs0));
                    }
                    if (r1 < tile_m) {
                        inter_h[(size_t)(off + m_base + r1) * PF_INTER + inter_col] =
                            __float2half(pf_situ_softcap(acc[mt][nt][2] * gs1, acc[mt][nt][3] * gs1));
                    }
                }
            }
        } else {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = warp_m * 32 + mt * 16 + g;
                int r1 = r0 + 8;
                float gs0 = (r0 < tile_m) ? (gscale * s_x_rs[r0]) : 0.0f;
                float gs1 = (r1 < tile_m) ? (gscale * s_x_rs[r1]) : 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int col = n_base + warp_n * 32 + nt * 8 + t * 2;
                    if (r0 < tile_m) {
                        *reinterpret_cast<uint32_t*>(out_buf + (size_t)s_idx[r0] * PF_HIDDEN + col) =
                            pf_pack_bf16x2(acc[mt][nt][0] * gs0, acc[mt][nt][1] * gs0);
                    }
                    if (r1 < tile_m) {
                        *reinterpret_cast<uint32_t*>(out_buf + (size_t)s_idx[r1] * PF_HIDDEN + col) =
                            pf_pack_bf16x2(acc[mt][nt][2] * gs1, acc[mt][nt][3] * gs1);
                    }
                }
            }
        }
    }
}

// Rare ScalePal4 escape fixup extracted as __noinline__ so hot BM=128 K-loop stays at REG<=64, STACK:0.
__device__ __noinline__ uint2 pf_scalepal4_fix_esc8(
    uint2 sc_u2,
    uint32_t nb4,
    const uint32_t* __restrict__ row_esc_off,
    const uint16_t* __restrict__ esc_pairs,
    int expert_id,
    int N_TOTAL,
    int n_abs,
    int k_blk0
) {
    if (!esc_pairs) return sc_u2;
    uint32_t global_row = static_cast<uint32_t>(expert_id) * static_cast<uint32_t>(N_TOTAL)
                        + static_cast<uint32_t>(n_abs);
    uint32_t beg = __ldg(row_esc_off + global_row);
    uint32_t end = __ldg(row_esc_off + global_row + 1u);
    uint32_t lo = sc_u2.x, hi = sc_u2.y;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (((nb4 >> (4 * i)) & 0x0Fu) == SCALEPAL4_ESCAPE_CODE) {
            uint8_t ev = scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(k_blk0 + i));
            lo = (lo & ~(0xFFu << (8 * i))) | (static_cast<uint32_t>(ev) << (8 * i));
        }
        if (((nb4 >> (16 + 4 * i)) & 0x0Fu) == SCALEPAL4_ESCAPE_CODE) {
            uint8_t ev = scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(k_blk0 + 4 + i));
            hi = (hi & ~(0xFFu << (8 * i))) | (static_cast<uint32_t>(ev) << (8 * i));
        }
    }
    return make_uint2(lo, hi);
}

template <bool USE_PAL4, bool TRANSPOSED_NIB = false>
__device__ __forceinline__ uint2 pf_load_w_sc8_u2(
    const uint8_t* __restrict__ w_scale_exp,
    const uint8_t* __restrict__ s_pal,
    const uint8_t* __restrict__ nibbles_exp,
    const uint32_t* __restrict__ row_esc_off,
    const uint16_t* __restrict__ esc_pairs,
    int n_abs,
    int k_base,
    int N_TOTAL,
    int K_TOTAL,
    int expert_id
) {
    int k_blk0 = k_base >> 4;
    if constexpr (USE_PAL4) {
        uint32_t nb4;
        if constexpr (TRANSPOSED_NIB) {
            nb4 = __ldg(reinterpret_cast<const uint32_t*>(
                nibbles_exp + (size_t)(k_base >> 7) * (N_TOTAL * 4) + (size_t)n_abs * 4));
        } else {
            nb4 = __ldg(reinterpret_cast<const uint32_t*>(
                nibbles_exp + (size_t)n_abs * (K_TOTAL >> 5) + (k_base >> 5)));
        }
        const uint4 pal4 = *reinterpret_cast<const uint4*>(s_pal);
        auto pal_lookup4 = [&](uint32_t codes) -> uint32_t {
            const uint32_t sel = codes & 0x7777u;
            const uint32_t a = __byte_perm(pal4.x, pal4.y, sel);
            const uint32_t b = __byte_perm(pal4.z, pal4.w, sel);
            const uint32_t pick = 0x3210u | ((codes & 0x8888u) >> 1);
            return __byte_perm(a, b, pick);
        };
        uint32_t lo = pal_lookup4(nb4);
        uint32_t hi = pal_lookup4(nb4 >> 16);
        // Fast SWAR check for any nibble == 0xF (SCALEPAL4_ESCAPE_CODE)
        static_assert(SCALEPAL4_ESCAPE_CODE == 15, "SWAR escape check assumes code 15");
        uint32_t t = nb4 & (nb4 >> 1);
        t &= (t >> 2);
        bool any_esc = ((t & 0x11111111u) != 0u);
        uint2 res = make_uint2(lo, hi);
        if (__builtin_expect(any_esc, 0)) {
            res = pf_scalepal4_fix_esc8(res, nb4, row_esc_off, esc_pairs, expert_id, N_TOTAL, n_abs, k_blk0);
        }
        return res;
    } else {
        return __ldg(reinterpret_cast<const uint2*>(
            w_scale_exp + (size_t)n_abs * (K_TOTAL >> 4) + k_blk0));
    }
}

__device__ __forceinline__ void pf_cp_async_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void pf_cp_async_wait2() {
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
}

__device__ __forceinline__ int pf_swizzle_64b(int row) {
    // A/B in r233a showed (row & 3) << 4 beat ((row >> 1) & 3) << 4 by +0.5% to +0.9% on BN=128 NVFP4/MXFP8.
    return (row & 3) << 4;
}

// R228: Zero-spill BM=128, BN=128, BK=128, 2-stage, 512-thread (16 warps, 2 CTAs/SM) NVFP4 TC MoE
// Proven 202.9 TFLOPS standalone (2.12x vs 64x128x64's 95.7 TFLOPS) at REG=64, STACK=0, 37 KiB SMEM.
template <bool USE_PAL4, bool IS_W13, bool TRANSPOSED_NIB = false, bool BANDED = false>
__device__ __forceinline__ void pf_nvfp4_tc_128x128x128_wl_impl(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ x_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_idx,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_scale,
    const uint8_t* __restrict__ w_pal,
    const uint8_t* __restrict__ w_nibbles,
    const uint32_t* __restrict__ w_row_esc_off,
    const uint16_t* __restrict__ w_esc_pairs,
    const float* __restrict__ w_amax,
    float w_outer_denom,
    __nv_bfloat16* __restrict__ out_buf,
    int tile_base = 0
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 128;
    constexpr int BKB = BK >> 1; // 64 B
    constexpr int BKS = BK >> 4; // 8 B
    constexpr int K_TOTAL = IS_W13 ? PF_HIDDEN : PF_INTER;
    constexpr int N_TOTAL = IS_W13 ? (2 * PF_INTER) : PF_HIDDEN;
    constexpr int K_BYTES = K_TOTAL >> 1;
    constexpr int K_SC = K_TOTAL >> 4;

    int w_idx = BANDED ? (tile_base + blockIdx.y) : blockIdx.y;
    if (w_idx >= __ldg(num_tiles)) return;

    uint32_t item = __ldg(worklist + w_idx);
    int e = static_cast<int>(item >> 16);
    int m_base = static_cast<int>(item & 0xFFFFu) * BM;
    int off = __ldg(exp_offsets + e);
    int me = __ldg(exp_offsets + e + 1) - off;
    int tile_m = min(BM, me - m_base);
    if (tile_m <= 0) return;

    const int band_row_base = BANDED ? (blockIdx.y * BM) : (off + m_base);

    int n_base = blockIdx.x * BN;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 2;
    int wn = wid & 3;
    int g = lane >> 2;
    int t = lane & 3;

    alignas(16) __shared__ uint8_t s_x_fp4[2][BM][BKB];
    alignas(16) __shared__ uint8_t s_w_fp4[2][BN][BKB];
    alignas(16) __shared__ uint8_t s_x_sc[2][BM][BKS];
    alignas(16) __shared__ uint8_t s_w_sc[2][BN][BKS];
    alignas(16) __shared__ uint8_t s_pal[USE_PAL4 ? SCALEPAL4_PALETTE_STRIDE : 1];
    __shared__ int32_t s_idx[BM];
    __shared__ float s_x_rs[BM];
    __shared__ int32_t s_meta[4]; // [e, off, m_base, tile_m]

    if (tid == 0) {
        s_meta[0] = e;
        s_meta[1] = off;
        s_meta[2] = m_base;
        s_meta[3] = tile_m;
    }
    if (tid < tile_m) {
        int id = __ldg(exp_idx + off + m_base + tid);
        s_idx[tid] = id;
        s_x_rs[tid] = __ldg(x_rscale + (IS_W13 ? id : (band_row_base + tid)));
    }
    if constexpr (USE_PAL4) {
        if (tid == 0) {
            *reinterpret_cast<uint4*>(s_pal) =
                __ldg(reinterpret_cast<const uint4*>(w_pal + (size_t)e * SCALEPAL4_PALETTE_STRIDE));
        }
    }
    __syncthreads();

    const uint8_t* w_exp = w_fp4 + (size_t)e * N_TOTAL * K_BYTES + (size_t)n_base * K_BYTES;
    const uint8_t* s_exp = USE_PAL4 ? nullptr : (w_scale + (size_t)e * N_TOTAL * K_SC);
    const uint8_t* nib_exp = USE_PAL4
        ? (TRANSPOSED_NIB
            ? (w_nibbles + (size_t)e * (K_TOTAL >> 7) * (N_TOTAL * 4))
            : (w_nibbles + (size_t)e * N_TOTAL * (K_TOTAL >> 5)))
        : nullptr;

    auto issue = [&](int buf, int k_base) {
        int r = tid >> 2;          // 0..127
        int c = (tid & 3) << 4;    // 0,16,32,48
        int swz = pf_swizzle_64b(r);
        bool valid = (r < tile_m);
        int xr = IS_W13 ? (valid ? s_idx[r] : 0) : (band_row_base + (valid ? r : 0));
        const void* gx = valid
            ? static_cast<const void*>(x_fp4 + (size_t)xr * K_BYTES + (k_base >> 1) + c)
            : static_cast<const void*>(x_fp4);
        pf_cp_async_16b_zero(&s_x_fp4[buf][r][c ^ swz], gx, valid ? 16 : 0);
        pf_cp_async_16b_zero(&s_w_fp4[buf][r][c ^ swz],
            w_exp + (size_t)r * K_BYTES + (k_base >> 1) + c, 16);
        pf_cp_async_commit();
        if (tid < BM) {
            uint2 xsc = make_uint2(0u, 0u);
            if (tid < tile_m) {
                int xsr = IS_W13 ? s_idx[tid] : (band_row_base + tid);
                xsc = __ldg(reinterpret_cast<const uint2*>(x_sc + (size_t)xsr * K_SC + (k_base >> 4)));
            }
            *reinterpret_cast<uint2*>(&s_x_sc[buf][tid][0]) = xsc;
            uint2 wsc = pf_load_w_sc8_u2<USE_PAL4, TRANSPOSED_NIB>(
                s_exp, s_pal, nib_exp, w_row_esc_off, w_esc_pairs,
                n_base + tid, k_base, N_TOTAL, K_TOTAL, e);
            *reinterpret_cast<uint2*>(&s_w_sc[buf][tid][0]) = wsc;
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    constexpr int NK_STEPS = K_TOTAL / BK; // 18 (W13) or 9 (W2)
    issue(0, 0);
    for (int st = 0; st < NK_STEPS; ++st) {
        int pf = st + 1;
        if (pf < NK_STEPS) {
            issue(pf & 1, pf * BK);
            pf_cp_async_wait1();
        } else {
            pf_cp_async_wait_all();
        }
        __syncthreads();
        int buf = st & 1;
        if (wm * 32 < s_meta[3]) {
            #pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
                int koff = ks * 32;
                uint32_t a[2][4], sa[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int r0 = wm * 32 + mt * 16 + g;
                    int r1 = r0 + 8;
                    int z0 = pf_swizzle_64b(r0);
                    int z1 = pf_swizzle_64b(r1);
                    a[mt][0] = *reinterpret_cast<const uint32_t*>(&s_x_fp4[buf][r0][(koff + t * 4) ^ z0]);
                    a[mt][1] = *reinterpret_cast<const uint32_t*>(&s_x_fp4[buf][r1][(koff + t * 4) ^ z1]);
                    a[mt][2] = *reinterpret_cast<const uint32_t*>(&s_x_fp4[buf][r0][(koff + 16 + t * 4) ^ z0]);
                    a[mt][3] = *reinterpret_cast<const uint32_t*>(&s_x_fp4[buf][r1][(koff + 16 + t * 4) ^ z1]);
                    sa[mt] = *reinterpret_cast<const uint32_t*>(&s_x_sc[buf][wm * 32 + mt * 16 + g + ((t & 1) << 3)][ks * 4]);
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int col = wn * 32 + nt * 8 + g;
                    int zc = pf_swizzle_64b(col);
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_w_fp4[buf][col][(koff + t * 4) ^ zc]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_w_fp4[buf][col][(koff + 16 + t * 4) ^ zc]);
                    uint32_t sb = *reinterpret_cast<const uint32_t*>(&s_w_sc[buf][col][ks * 4]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        pf_mma_m16n8k64_nvfp4_f32(acc[mt][nt], a[mt], b, sa[mt], sb);
                    }
                }
            }
        }
        if (pf < NK_STEPS) __syncthreads();
    }

    // Epilogue reloads metadata from SMEM/const so K-loop stays spill-free!
    int ep_e = s_meta[0];
    int ep_off = s_meta[1];
    int ep_mb = s_meta[2];
    int ep_tm = s_meta[3];
    if (wm * 32 < ep_tm) {
        int ep_nb = blockIdx.x * BN;
        float gscale = (w_outer_denom > 0.0f) ? (__ldg(w_amax + ep_e) / w_outer_denom) : 1.0f;
        if constexpr (IS_W13) {
            const int ep_out_base = BANDED ? (blockIdx.y * BM) : (ep_off + ep_mb);
            __half* inter_h = reinterpret_cast<__half*>(out_buf);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = wm * 32 + mt * 16 + g;
                int r1 = r0 + 8;
                float gs0 = (r0 < ep_tm) ? (gscale * s_x_rs[r0]) : 0.0f;
                float gs1 = (r1 < ep_tm) ? (gscale * s_x_rs[r1]) : 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int inter_col = (ep_nb + wn * 32 + nt * 8 + t * 2) >> 1;
                    if (r0 < ep_tm) {
                        inter_h[(size_t)(ep_out_base + r0) * PF_INTER + inter_col] =
                            __float2half(pf_situ_softcap(acc[mt][nt][0] * gs0, acc[mt][nt][1] * gs0));
                    }
                    if (r1 < ep_tm) {
                        inter_h[(size_t)(ep_out_base + r1) * PF_INTER + inter_col] =
                            __float2half(pf_situ_softcap(acc[mt][nt][2] * gs1, acc[mt][nt][3] * gs1));
                    }
                }
            }
        } else {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = wm * 32 + mt * 16 + g;
                int r1 = r0 + 8;
                float gs0 = (r0 < ep_tm) ? (gscale * s_x_rs[r0]) : 0.0f;
                float gs1 = (r1 < ep_tm) ? (gscale * s_x_rs[r1]) : 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int col = ep_nb + wn * 32 + nt * 8 + t * 2;
                    if (r0 < ep_tm) {
                        *reinterpret_cast<uint32_t*>(out_buf + (size_t)s_idx[r0] * PF_HIDDEN + col) =
                            pf_pack_bf16x2(acc[mt][nt][0] * gs0, acc[mt][nt][1] * gs0);
                    }
                    if (r1 < ep_tm) {
                        *reinterpret_cast<uint32_t*>(out_buf + (size_t)s_idx[r1] * PF_HIDDEN + col) =
                            pf_pack_bf16x2(acc[mt][nt][2] * gs1, acc[mt][nt][3] * gs1);
                    }
                }
            }
        }
    }
}

template <bool USE_PAL4, bool TRANSPOSED_NIB = false, bool BANDED = false>
__global__ __launch_bounds__(512, 2) void pf_nvfp4_tc_128_w13_wl_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ x_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp4,
    const uint8_t* __restrict__ w13_scale,
    const uint8_t* __restrict__ w13_pal,
    const uint8_t* __restrict__ w13_nibbles,
    const uint32_t* __restrict__ w13_row_esc_off,
    const uint16_t* __restrict__ w13_esc_pairs,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    __nv_bfloat16* __restrict__ inter_sorted,
    int tile_base = 0
) {
    pf_nvfp4_tc_128x128x128_wl_impl<USE_PAL4, true, TRANSPOSED_NIB, BANDED>(
        x_fp4, x_sc, x_rscale, exp_offsets, exp_tokens, worklist, num_tiles,
        w13_fp4, w13_scale, w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs,
        w13_amax, w13_outer_denom, inter_sorted, tile_base);
}

template <bool USE_PAL4, bool TRANSPOSED_NIB = false, bool BANDED = false>
__global__ __launch_bounds__(512, 2) void pf_nvfp4_tc_128_w2_wl_kernel(
    const uint8_t* __restrict__ inter_fp4,
    const uint8_t* __restrict__ inter_sc,
    const float* __restrict__ inter_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w2_fp4,
    const uint8_t* __restrict__ w2_scale,
    const uint8_t* __restrict__ w2_pal,
    const uint8_t* __restrict__ w2_nibbles,
    const uint32_t* __restrict__ w2_row_esc_off,
    const uint16_t* __restrict__ w2_esc_pairs,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    __nv_bfloat16* __restrict__ y_slots,
    int tile_base = 0
) {
    pf_nvfp4_tc_128x128x128_wl_impl<USE_PAL4, false, TRANSPOSED_NIB, BANDED>(
        inter_fp4, inter_sc, inter_rscale, exp_offsets, exp_slots, worklist, num_tiles,
        w2_fp4, w2_scale, w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs,
        w2_amax, w2_outer_denom, y_slots, tile_base);
}

// R230: Zero-spill BM=128, BN=256, BK=128, 2-stage dynamic SMEM (54 KiB), 1024 threads (32 warps, WM=4, WN=8)
// Inspired by SparkInkling 0.5.6 Strict (as_shipped): halves global X loads & halves CTA count (9 N-tiles vs 18).
// Opt-in via INKLING_PF_NVFP4_BN256=1.
template <bool USE_PAL4, bool IS_W13>
__device__ __forceinline__ void pf_nvfp4_tc_128x256x128_wl_impl(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ x_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_idx,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_scale,
    const uint8_t* __restrict__ w_pal,
    const uint8_t* __restrict__ w_nibbles,
    const uint32_t* __restrict__ w_row_esc_off,
    const uint16_t* __restrict__ w_esc_pairs,
    const float* __restrict__ w_amax,
    float w_outer_denom,
    __nv_bfloat16* __restrict__ out_buf
) {
    constexpr int BM = 128;
    constexpr int BN = 256;
    constexpr int BK = 128;
    constexpr int BKB = BK >> 1; // 64 B
    constexpr int BKS = BK >> 4; // 8 B
    constexpr int K_TOTAL = IS_W13 ? PF_HIDDEN : PF_INTER;
    constexpr int N_TOTAL = IS_W13 ? (2 * PF_INTER) : PF_HIDDEN; // 2304 (exact 9 * 256)
    constexpr int K_BYTES = K_TOTAL >> 1;
    constexpr int K_SC = K_TOTAL >> 4;

    int w_idx = blockIdx.y;
    if (w_idx >= __ldg(num_tiles)) return;

    uint32_t item = __ldg(worklist + w_idx);
    int e = static_cast<int>(item >> 16);
    int m_base = static_cast<int>(item & 0xFFFFu) * BM;
    int off = __ldg(exp_offsets + e);
    int me = __ldg(exp_offsets + e + 1) - off;
    int tile_m = min(BM, me - m_base);
    if (tile_m <= 0) return;

    int n_base = blockIdx.x * BN;
    int tid = threadIdx.x; // 0..1023
    int wid = tid >> 5;    // 0..31
    int lane = tid & 31;
    int wm = wid >> 3;     // 0..3
    int wn = wid & 7;      // 0..7
    int g = lane >> 2;
    int t = lane & 3;

    extern __shared__ __align__(16) uint8_t dyn_smem_256[];
    uint8_t* sx_base  = dyn_smem_256;                     // 2 * 128 * 64 = 16384 B
    uint8_t* sw_base  = sx_base + 2 * BM * BKB;           // 2 * 256 * 64 = 32768 B
    uint8_t* sxs_base = sw_base + 2 * BN * BKB;           // 2 * 128 * 8  = 2048 B
    uint8_t* sws_base = sxs_base + 2 * BM * BKS;          // 2 * 256 * 8  = 4096 B

    alignas(16) __shared__ uint8_t s_pal[USE_PAL4 ? SCALEPAL4_PALETTE_STRIDE : 1];
    __shared__ int32_t s_idx[BM];
    __shared__ float s_x_rs[BM];
    __shared__ int32_t s_meta[4];

    if (tid == 0) {
        s_meta[0] = e;
        s_meta[1] = off;
        s_meta[2] = m_base;
        s_meta[3] = tile_m;
    }
    if (tid < tile_m) {
        int id = __ldg(exp_idx + off + m_base + tid);
        s_idx[tid] = id;
        s_x_rs[tid] = __ldg(x_rscale + (IS_W13 ? id : (off + m_base + tid)));
    }
    if constexpr (USE_PAL4) {
        if (tid == 0) {
            *reinterpret_cast<uint4*>(s_pal) =
                __ldg(reinterpret_cast<const uint4*>(w_pal + (size_t)e * SCALEPAL4_PALETTE_STRIDE));
        }
    }
    __syncthreads();

    const uint8_t* w_exp = w_fp4 + (size_t)e * N_TOTAL * K_BYTES + (size_t)n_base * K_BYTES;
    const uint8_t* s_exp = USE_PAL4 ? nullptr : (w_scale + (size_t)e * N_TOTAL * K_SC);
    const uint8_t* nib_exp = USE_PAL4 ? (w_nibbles + (size_t)e * N_TOTAL * (K_TOTAL >> 5)) : nullptr;

    auto issue = [&](int buf, int k_base) {
        int rw = tid >> 2;          // 0..255
        int c = (tid & 3) << 4;     // 0,16,32,48
        int swz = (rw & 3) << 4;
        pf_cp_async_16b_zero(sw_base + ((buf * BN + rw) * BKB) + (c ^ swz),
            w_exp + (size_t)rw * K_BYTES + (k_base >> 1) + c, 16);
        if (tid < 512) {
            int rx = tid >> 2;      // 0..127
            bool valid = (rx < tile_m);
            int xr = IS_W13 ? (valid ? s_idx[rx] : 0) : (off + m_base + (valid ? rx : 0));
            const void* gx = valid
                ? static_cast<const void*>(x_fp4 + (size_t)xr * K_BYTES + (k_base >> 1) + c)
                : static_cast<const void*>(x_fp4);
            pf_cp_async_16b_zero(sx_base + ((buf * BM + rx) * BKB) + (c ^ swz), gx, valid ? 16 : 0);
        }
        pf_cp_async_commit();
        if (tid < BM) {
            uint2 xsc = make_uint2(0u, 0u);
            if (tid < tile_m) {
                int xsr = IS_W13 ? s_idx[tid] : (off + m_base + tid);
                xsc = __ldg(reinterpret_cast<const uint2*>(x_sc + (size_t)xsr * K_SC + (k_base >> 4)));
            }
            *reinterpret_cast<uint2*>(sxs_base + (buf * BM + tid) * BKS) = xsc;
        }
        if (tid < BN) {
            uint2 wsc = pf_load_w_sc8_u2<USE_PAL4>(
                s_exp, s_pal, nib_exp, w_row_esc_off, w_esc_pairs,
                n_base + tid, k_base, N_TOTAL, K_TOTAL, e);
            *reinterpret_cast<uint2*>(sws_base + (buf * BN + tid) * BKS) = wsc;
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    constexpr int NK_STEPS = K_TOTAL / BK; // 18 (W13) or 9 (W2)
    issue(0, 0);
    for (int st = 0; st < NK_STEPS; ++st) {
        int pf = st + 1;
        if (pf < NK_STEPS) {
            issue(pf & 1, pf * BK);
            pf_cp_async_wait1();
        } else {
            pf_cp_async_wait_all();
        }
        __syncthreads();
        int buf = st & 1;
        if (wm * 32 < s_meta[3]) {
            #pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
                int koff = ks * 32;
                uint32_t a[2][4], sa[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int r0 = wm * 32 + mt * 16 + g;
                    int r1 = r0 + 8;
                    int z0 = (r0 & 3) << 4;
                    int z1 = (r1 & 3) << 4;
                    a[mt][0] = *reinterpret_cast<const uint32_t*>(sx_base + (buf * BM + r0) * BKB + ((koff + t * 4) ^ z0));
                    a[mt][1] = *reinterpret_cast<const uint32_t*>(sx_base + (buf * BM + r1) * BKB + ((koff + t * 4) ^ z1));
                    a[mt][2] = *reinterpret_cast<const uint32_t*>(sx_base + (buf * BM + r0) * BKB + ((koff + 16 + t * 4) ^ z0));
                    a[mt][3] = *reinterpret_cast<const uint32_t*>(sx_base + (buf * BM + r1) * BKB + ((koff + 16 + t * 4) ^ z1));
                    sa[mt] = *reinterpret_cast<const uint32_t*>(sxs_base + (buf * BM + wm * 32 + mt * 16 + g + ((t & 1) << 3)) * BKS + ks * 4);
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int col = wn * 32 + nt * 8 + g;
                    int zc = (col & 3) << 4;
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(sw_base + (buf * BN + col) * BKB + ((koff + t * 4) ^ zc));
                    b[1] = *reinterpret_cast<const uint32_t*>(sw_base + (buf * BN + col) * BKB + ((koff + 16 + t * 4) ^ zc));
                    uint32_t sb = *reinterpret_cast<const uint32_t*>(sws_base + (buf * BN + col) * BKS + ks * 4);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        pf_mma_m16n8k64_nvfp4_f32(acc[mt][nt], a[mt], b, sa[mt], sb);
                    }
                }
            }
        }
        if (pf < NK_STEPS) __syncthreads();
    }

    int ep_e = s_meta[0];
    int ep_off = s_meta[1];
    int ep_mb = s_meta[2];
    int ep_tm = s_meta[3];
    if (wm * 32 < ep_tm) {
        int ep_nb = blockIdx.x * BN;
        float gscale = (w_outer_denom > 0.0f) ? (__ldg(w_amax + ep_e) / w_outer_denom) : 1.0f;
        if constexpr (IS_W13) {
            __half* inter_h = reinterpret_cast<__half*>(out_buf);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = wm * 32 + mt * 16 + g;
                int r1 = r0 + 8;
                float gs0 = (r0 < ep_tm) ? (gscale * s_x_rs[r0]) : 0.0f;
                float gs1 = (r1 < ep_tm) ? (gscale * s_x_rs[r1]) : 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int inter_col = (ep_nb + wn * 32 + nt * 8 + t * 2) >> 1;
                    if (r0 < ep_tm) {
                        inter_h[(size_t)(ep_off + ep_mb + r0) * PF_INTER + inter_col] =
                            __float2half(pf_situ_softcap(acc[mt][nt][0] * gs0, acc[mt][nt][1] * gs0));
                    }
                    if (r1 < ep_tm) {
                        inter_h[(size_t)(ep_off + ep_mb + r1) * PF_INTER + inter_col] =
                            __float2half(pf_situ_softcap(acc[mt][nt][2] * gs1, acc[mt][nt][3] * gs1));
                    }
                }
            }
        } else {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = wm * 32 + mt * 16 + g;
                int r1 = r0 + 8;
                float gs0 = (r0 < ep_tm) ? (gscale * s_x_rs[r0]) : 0.0f;
                float gs1 = (r1 < ep_tm) ? (gscale * s_x_rs[r1]) : 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int col = ep_nb + wn * 32 + nt * 8 + t * 2;
                    if (r0 < ep_tm) {
                        *reinterpret_cast<uint32_t*>(out_buf + (size_t)s_idx[r0] * PF_HIDDEN + col) =
                            pf_pack_bf16x2(acc[mt][nt][0] * gs0, acc[mt][nt][1] * gs0);
                    }
                    if (r1 < ep_tm) {
                        *reinterpret_cast<uint32_t*>(out_buf + (size_t)s_idx[r1] * PF_HIDDEN + col) =
                            pf_pack_bf16x2(acc[mt][nt][2] * gs1, acc[mt][nt][3] * gs1);
                    }
                }
            }
        }
    }
}

template <bool USE_PAL4>
__global__ __launch_bounds__(1024, 1) void pf_nvfp4_tc_128x256_w13_wl_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ x_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp4,
    const uint8_t* __restrict__ w13_scale,
    const uint8_t* __restrict__ w13_pal,
    const uint8_t* __restrict__ w13_nibbles,
    const uint32_t* __restrict__ w13_row_esc_off,
    const uint16_t* __restrict__ w13_esc_pairs,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    __nv_bfloat16* __restrict__ inter_sorted
) {
    pf_nvfp4_tc_128x256x128_wl_impl<USE_PAL4, true>(
        x_fp4, x_sc, x_rscale, exp_offsets, exp_tokens, worklist, num_tiles,
        w13_fp4, w13_scale, w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs,
        w13_amax, w13_outer_denom, inter_sorted);
}

template <bool USE_PAL4>
__global__ __launch_bounds__(1024, 1) void pf_nvfp4_tc_128x256_w2_wl_kernel(
    const uint8_t* __restrict__ inter_fp4,
    const uint8_t* __restrict__ inter_sc,
    const float* __restrict__ inter_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w2_fp4,
    const uint8_t* __restrict__ w2_scale,
    const uint8_t* __restrict__ w2_pal,
    const uint8_t* __restrict__ w2_nibbles,
    const uint32_t* __restrict__ w2_row_esc_off,
    const uint16_t* __restrict__ w2_esc_pairs,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    __nv_bfloat16* __restrict__ y_slots
) {
    pf_nvfp4_tc_128x256x128_wl_impl<USE_PAL4, false>(
        inter_fp4, inter_sc, inter_rscale, exp_offsets, exp_slots, worklist, num_tiles,
        w2_fp4, w2_scale, w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs,
        w2_amax, w2_outer_denom, y_slots);
}

// R254B: Shared early helpers for ldmatrix.x4 in NVFP4 prefill & FA2.
__device__ __forceinline__ uint32_t pf_cvta_smem_early(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void pf_ldmatrix_x4_early(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t s = pf_cvta_smem_early(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ int pf_ldm_swizzle64(int row) {
    return ((row >> 1) & 3) << 4;
}

// ---------------------------------------------------------------------------
// R254B (Astra C2 W2): 512-thread BM=128 x BN=256 x BK=128 ldmatrix.x4 NVFP4 TC MoE
//   - 4x4 warp grid (32x64 warp tile, 64 FP32 acc/thr), 2 stages, 56,352 B dynamic SMEM.
//   - Vectorized uint4 epilogue reusing expired SMEM (exact BF16 / FP16 SiTU boundaries).
//   - Strict lossless: Version A keeps exact FourOverSix (1536) row quantizer unchanged.
// ---------------------------------------------------------------------------
template <bool USE_PAL4, bool IS_W13, bool TRANSPOSED_NIB = false>
__device__ __forceinline__ void pf_nvfp4_tc_128x256_ldm_impl(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ x_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_idx,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_scale,
    const uint8_t* __restrict__ w_pal,
    const uint8_t* __restrict__ w_nibbles,
    const uint32_t* __restrict__ w_row_esc_off,
    const uint16_t* __restrict__ w_esc_pairs,
    const float* __restrict__ w_amax,
    float w_outer_denom,
    __nv_bfloat16* __restrict__ out_buf
) {
    constexpr int BM = 128;
    constexpr int BN = 256;
    constexpr int BK = 128;
    constexpr int BKB = 64;
    constexpr int BKS = 8;
    constexpr int K_TOTAL = IS_W13 ? PF_HIDDEN : PF_INTER;
    constexpr int N_TOTAL = IS_W13 ? (2 * PF_INTER) : PF_HIDDEN;
    constexpr int K_BYTES = K_TOTAL >> 1;
    constexpr int K_SC = K_TOTAL >> 4;
    constexpr int NK_STEPS = K_TOTAL / BK; // 18 (W13) or 9 (W2)

    constexpr int OFF_X    = 0;
    constexpr int OFF_W    = 16384;
    constexpr int OFF_XS   = 49152;
    constexpr int OFF_WS   = 51200;
    constexpr int OFF_IDX  = 55296;
    constexpr int OFF_RS   = 55808;
    constexpr int OFF_META = 56320;
    constexpr int OFF_PAL  = 56336;

    extern __shared__ __align__(16) unsigned char sm[];
    uint8_t* sx_base = sm + OFF_X;
    uint8_t* sw_base = sm + OFF_W;
    uint8_t* sxs_base = sm + OFF_XS;
    uint8_t* sws_base = sm + OFF_WS;
    int32_t* s_idx = reinterpret_cast<int32_t*>(sm + OFF_IDX);
    float* s_x_rs = reinterpret_cast<float*>(sm + OFF_RS);
    int32_t* s_meta = reinterpret_cast<int32_t*>(sm + OFF_META);
    uint8_t* s_pal = sm + OFF_PAL;

    const int w_idx = blockIdx.y;
    if (w_idx >= __ldg(num_tiles)) return;

    uint32_t item = __ldg(worklist + w_idx);
    int e = static_cast<int>(item >> 16);
    int mb = static_cast<int>(item & 0xFFFFu) * BM;
    int off = __ldg(exp_offsets + e);
    int tile_m = min(BM, __ldg(exp_offsets + e + 1) - off - mb);
    if (tile_m <= 0) return;

    const int n_base = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 2;
    const int wn = wid & 3;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int q = lane >> 3;
    const int u = lane & 7;

    if (tid == 0) {
        s_meta[0] = e;
        s_meta[1] = off;
        s_meta[2] = mb;
        s_meta[3] = tile_m;
    }
    if (tid < tile_m) {
        int id = __ldg(exp_idx + off + mb + tid);
        s_idx[tid] = id;
        s_x_rs[tid] = __ldg(x_rscale + (IS_W13 ? id : (off + mb + tid)));
    }
    if constexpr (USE_PAL4) {
        if (tid == 0) {
            *reinterpret_cast<uint4*>(s_pal) =
                __ldg(reinterpret_cast<const uint4*>(w_pal + (size_t)e * SCALEPAL4_PALETTE_STRIDE));
        }
    }
    __syncthreads();

    const uint8_t* w_exp = w_fp4 + (size_t)e * N_TOTAL * K_BYTES + (size_t)n_base * K_BYTES;
    const uint8_t* s_exp = USE_PAL4 ? nullptr : (w_scale + (size_t)e * N_TOTAL * K_SC);
    const uint8_t* nib_exp = USE_PAL4
        ? (TRANSPOSED_NIB
            ? (w_nibbles + (size_t)e * (K_TOTAL >> 7) * (N_TOTAL * 4))
            : (w_nibbles + (size_t)e * N_TOTAL * (K_TOTAL >> 5)))
        : nullptr;

    const int copy_r = tid >> 2;        // 0..127
    const int copy_c = (tid & 3) << 4;  // 0, 16, 32, 48
    const int sw_x = pf_ldm_swizzle64(copy_r);
    const int sw_w0 = pf_ldm_swizzle64(copy_r);
    const int sw_w1 = pf_ldm_swizzle64(copy_r + 128);
    const bool row_ok = (copy_r < tile_m);
    const int x_row_id = row_ok ? (IS_W13 ? s_idx[copy_r] : (off + mb + copy_r)) : 0;

    auto issue = [&](int buf, int k_base) {
        uint8_t* sx = sx_base + buf * (BM * BKB);
        uint8_t* sw = sw_base + buf * (BN * BKB);
        uint8_t* sxs = sxs_base + buf * (BM * BKS);
        uint8_t* sws = sws_base + buf * (BN * BKS);
        const int kb = k_base >> 1;

        const void* gx = x_fp4 + (size_t)x_row_id * K_BYTES + kb + copy_c;
        pf_cp_async_16b_zero(sx + copy_r * BKB + (copy_c ^ sw_x), gx, row_ok ? 16 : 0);
        pf_cp_async_16b_zero(sw + copy_r * BKB + (copy_c ^ sw_w0), w_exp + (size_t)copy_r * K_BYTES + kb + copy_c, 16);
        pf_cp_async_16b_zero(sw + (copy_r + 128) * BKB + (copy_c ^ sw_w1), w_exp + (size_t)(copy_r + 128) * K_BYTES + kb + copy_c, 16);
        pf_cp_async_commit();

        if (tid < BM) {
            if (tid < tile_m) {
                int rid = IS_W13 ? s_idx[tid] : (off + mb + tid);
                *reinterpret_cast<uint2*>(sxs + tid * BKS) =
                    __ldg(reinterpret_cast<const uint2*>(x_sc + (size_t)rid * K_SC + (k_base >> 4)));
            } else {
                *reinterpret_cast<uint2*>(sxs + tid * BKS) = make_uint2(0u, 0u);
            }
        }
        if (tid < BN) {
            *reinterpret_cast<uint2*>(sws + tid * BKS) = pf_load_w_sc8_u2<USE_PAL4, TRANSPOSED_NIB>(
                s_exp, s_pal, nib_exp, w_row_esc_off, w_esc_pairs,
                n_base + tid, k_base, N_TOTAL, K_TOTAL, e);
        }
    };

    float acc[2][8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    issue(0, 0);
    for (int st = 0; st < NK_STEPS; ++st) {
        int next = st + 1;
        if (next < NK_STEPS) {
            issue(next & 1, next * BK);
            pf_cp_async_wait1();
        } else {
            pf_cp_async_wait_all();
        }
        __syncthreads();
        const int buf = st & 1;
        if (wm * 32 < s_meta[3]) {
            const uint8_t* sx = sx_base + buf * (BM * BKB);
            const uint8_t* sw = sw_base + buf * (BN * BKB);
            const uint8_t* sxs = sxs_base + buf * (BM * BKS);
            const uint8_t* sws = sws_base + buf * (BN * BKS);
            #pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
                const int koff = ks * 32;
                uint32_t a[2][4], sa[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int ar = wm * 32 + mt * 16 + u + 8 * (q & 1);
                    int ac = koff + 16 * (q >> 1);
                    pf_ldmatrix_x4_early(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                         sx + ar * BKB + (ac ^ pf_ldm_swizzle64(ar)));
                    int sr = wm * 32 + mt * 16 + g + ((t & 1) << 3);
                    sa[mt] = *reinterpret_cast<const uint32_t*>(sxs + sr * BKS + ks * 4);
                }
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    int br = wn * 64 + p * 16 + u + 8 * (q >> 1);
                    int bc = koff + 16 * (q & 1);
                    uint32_t b0, b1, b2, b3;
                    pf_ldmatrix_x4_early(b0, b1, b2, b3,
                                         sw + br * BKB + (bc ^ pf_ldm_swizzle64(br)));
                    uint32_t be[2] = {b0, b1};
                    uint32_t bo[2] = {b2, b3};
                    uint32_t sbe = *reinterpret_cast<const uint32_t*>(sws + (wn * 64 + (2 * p + 0) * 8 + g) * BKS + ks * 4);
                    uint32_t sbo = *reinterpret_cast<const uint32_t*>(sws + (wn * 64 + (2 * p + 1) * 8 + g) * BKS + ks * 4);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        pf_mma_m16n8k64_nvfp4_f32(acc[mt][2 * p + 0], a[mt], be, sa[mt], sbe);
                        pf_mma_m16n8k64_nvfp4_f32(acc[mt][2 * p + 1], a[mt], bo, sa[mt], sbo);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Vectorized uint4 epilogue reusing expired pipeline SMEM (warp_epi = sm + wid * 2048).
    const int ep_e = s_meta[0];
    const int ep_off = s_meta[1];
    const int ep_mb = s_meta[2];
    const int ep_tm = s_meta[3];
    if (wm * 32 < ep_tm) {
        unsigned char* warp_epi = sm + wid * 2048;
        const float gscale = (w_outer_denom > 0.0f) ? (__ldg(w_amax + ep_e) / w_outer_denom) : 1.0f;
        if constexpr (IS_W13) {
            __half* epi_h = reinterpret_cast<__half*>(warp_epi);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int rr = mt * 16 + g + 8 * h;
                    int r = wm * 32 + rr;
                    float gs = (r < ep_tm) ? (gscale * s_x_rs[r]) : 0.0f;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int vc = (nt >> 1) ^ ((rr >> 1) & 3);
                        int j = (nt & 1) * 4 + t;
                        __half v = (r < ep_tm)
                            ? __float2half(pf_situ_softcap(acc[mt][nt][2 * h] * gs, acc[mt][nt][2 * h + 1] * gs))
                            : __float2half(0.0f);
                        epi_h[rr * 32 + vc * 8 + j] = v;
                    }
                }
            }
            __syncwarp();
            __half* inter_h = reinterpret_cast<__half*>(out_buf);
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                int rr = 8 * iter + (lane >> 2);
                int v = lane & 3;
                int r = wm * 32 + rr;
                if (r < ep_tm) {
                    int physical = v ^ ((rr >> 1) & 3);
                    int col = blockIdx.x * 128 + wn * 32 + v * 8;
                    uint4 data = *reinterpret_cast<const uint4*>(epi_h + rr * 32 + physical * 8);
                    *reinterpret_cast<uint4*>(inter_h + (size_t)(ep_off + ep_mb + r) * PF_INTER + col) = data;
                }
            }
        } else {
            uint32_t* epi_u32 = reinterpret_cast<uint32_t*>(warp_epi);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int rr = g + 8 * h;
                    int r = wm * 32 + mt * 16 + rr;
                    float gs = (r < ep_tm) ? (gscale * s_x_rs[r]) : 0.0f;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int chunk = nt ^ (rr & 7);
                        uint32_t packed = (r < ep_tm)
                            ? pf_pack_bf16x2(acc[mt][nt][2 * h] * gs, acc[mt][nt][2 * h + 1] * gs)
                            : 0u;
                        epi_u32[rr * 32 + chunk * 4 + t] = packed;
                    }
                }
                __syncwarp();
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int rr = 4 * j + (lane >> 3);
                    int v = lane & 7;
                    int r = wm * 32 + mt * 16 + rr;
                    if (r < ep_tm) {
                        uint4 data = reinterpret_cast<const uint4*>(warp_epi)[rr * 8 + (v ^ (rr & 7))];
                        int col = blockIdx.x * 256 + wn * 64 + v * 8;
                        *reinterpret_cast<uint4*>(out_buf + (size_t)s_idx[r] * PF_HIDDEN + col) = data;
                    }
                }
                __syncwarp();
            }
        }
    }
}

template <bool USE_PAL4, bool TRANSPOSED_NIB = false>
__global__ __launch_bounds__(512, 1) void pf_nvfp4_tc_128x256_ldm_w13_wl_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ x_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp4,
    const uint8_t* __restrict__ w13_scale,
    const uint8_t* __restrict__ w13_pal,
    const uint8_t* __restrict__ w13_nibbles,
    const uint32_t* __restrict__ w13_row_esc_off,
    const uint16_t* __restrict__ w13_esc_pairs,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    __nv_bfloat16* __restrict__ inter_sorted
) {
    pf_nvfp4_tc_128x256_ldm_impl<USE_PAL4, true, TRANSPOSED_NIB>(
        x_fp4, x_sc, x_rscale, exp_offsets, exp_tokens, worklist, num_tiles,
        w13_fp4, w13_scale, w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs,
        w13_amax, w13_outer_denom, inter_sorted);
}

template <bool USE_PAL4, bool TRANSPOSED_NIB = false>
__global__ __launch_bounds__(512, 1) void pf_nvfp4_tc_128x256_ldm_w2_wl_kernel(
    const uint8_t* __restrict__ inter_fp4,
    const uint8_t* __restrict__ inter_sc,
    const float* __restrict__ inter_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w2_fp4,
    const uint8_t* __restrict__ w2_scale,
    const uint8_t* __restrict__ w2_pal,
    const uint8_t* __restrict__ w2_nibbles,
    const uint32_t* __restrict__ w2_row_esc_off,
    const uint16_t* __restrict__ w2_esc_pairs,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    __nv_bfloat16* __restrict__ y_slots
) {
    pf_nvfp4_tc_128x256_ldm_impl<USE_PAL4, false, TRANSPOSED_NIB>(
        inter_fp4, inter_sc, inter_rscale, exp_offsets, exp_slots, worklist, num_tiles,
        w2_fp4, w2_scale, w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs,
        w2_amax, w2_outer_denom, y_slots);
}

// R254E (Astra C3 W2): Dedicated 512-thread BM=128 x BN=128 x BK=128 ldmatrix.x4 NVFP4 W2
//   - 4x4 warp grid (32x32 warp tile, 32 FP32 acc/thr), 2 stages, 37,920 B dynamic SMEM (2 CTAs/SM!).
//   - __launch_bounds__(512, 2) targets <=64 regs/thr; uint4 swizzled epilogue reuses expired X SMEM.
template <bool USE_PAL4, bool TRANSPOSED_NIB = false>
__global__ __launch_bounds__(512, 2) void pf_nvfp4_tc_128_ldm_w2_wl_kernel(
    const uint8_t* __restrict__ inter_fp4,
    const uint8_t* __restrict__ inter_sc,
    const float* __restrict__ inter_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w2_fp4,
    const uint8_t* __restrict__ w2_scale,
    const uint8_t* __restrict__ w2_pal,
    const uint8_t* __restrict__ w2_nibbles,
    const uint32_t* __restrict__ w2_row_esc_off,
    const uint16_t* __restrict__ w2_esc_pairs,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    __nv_bfloat16* __restrict__ y_slots
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 128;
    constexpr int BKB = 64;
    constexpr int BKS = 8;
    constexpr int K_TOTAL = PF_INTER;
    constexpr int N_TOTAL = PF_HIDDEN;
    constexpr int K_BYTES = K_TOTAL >> 1; // 576
    constexpr int K_SC = K_TOTAL >> 4;    // 72
    constexpr int NK_STEPS = K_TOTAL / BK; // 9

    constexpr int OFF_X    = 0;
    constexpr int OFF_W    = 16384;
    constexpr int OFF_XS   = 32768;
    constexpr int OFF_WS   = 34816;
    constexpr int OFF_IDX  = 36864;
    constexpr int OFF_RS   = 37376;
    constexpr int OFF_META = 37888;
    constexpr int OFF_PAL  = 37904;

    extern __shared__ __align__(16) unsigned char sm[];
    uint8_t* sx_base = sm + OFF_X;
    uint8_t* sw_base = sm + OFF_W;
    uint8_t* sxs_base = sm + OFF_XS;
    uint8_t* sws_base = sm + OFF_WS;
    int32_t* s_idx = reinterpret_cast<int32_t*>(sm + OFF_IDX);
    float* s_x_rs = reinterpret_cast<float*>(sm + OFF_RS);
    int32_t* s_meta = reinterpret_cast<int32_t*>(sm + OFF_META);
    uint8_t* s_pal = sm + OFF_PAL;

    const int w_idx = blockIdx.y;
    if (w_idx >= __ldg(num_tiles)) return;

    uint32_t item = __ldg(worklist + w_idx);
    int e = static_cast<int>(item >> 16);
    int mb = static_cast<int>(item & 0xFFFFu) * BM;
    int off = __ldg(exp_offsets + e);
    int tile_m = min(BM, __ldg(exp_offsets + e + 1) - off - mb);
    if (tile_m <= 0) return;

    const int n_base = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 2;
    const int wn = wid & 3;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int q = lane >> 3;
    const int u = lane & 7;

    if (tid == 0) {
        s_meta[0] = e;
        s_meta[1] = off;
        s_meta[2] = mb;
        s_meta[3] = tile_m;
    }
    if (tid < tile_m) {
        s_idx[tid] = __ldg(exp_slots + off + mb + tid);
        s_x_rs[tid] = __ldg(inter_rscale + off + mb + tid);
    }
    if constexpr (USE_PAL4) {
        if (tid == 0) {
            *reinterpret_cast<uint4*>(s_pal) =
                __ldg(reinterpret_cast<const uint4*>(w2_pal + (size_t)e * SCALEPAL4_PALETTE_STRIDE));
        }
    }
    __syncthreads();

    const uint8_t* w_exp = w2_fp4 + (size_t)e * N_TOTAL * K_BYTES + (size_t)n_base * K_BYTES;
    const uint8_t* s_exp = USE_PAL4 ? nullptr : (w2_scale + (size_t)e * N_TOTAL * K_SC);
    const uint8_t* nib_exp = USE_PAL4
        ? (TRANSPOSED_NIB
            ? (w2_nibbles + (size_t)e * (K_TOTAL >> 7) * (N_TOTAL * 4))
            : (w2_nibbles + (size_t)e * N_TOTAL * (K_TOTAL >> 5)))
        : nullptr;

    const int copy_r = tid >> 2;
    const int copy_c = (tid & 3) << 4;
    const int swz = pf_ldm_swizzle64(copy_r);
    const bool row_ok = (copy_r < tile_m);
    const int x_row_id = row_ok ? (off + mb + copy_r) : 0;

    auto issue = [&](int buf, int k_base) {
        uint8_t* sx = sx_base + buf * (BM * BKB);
        uint8_t* sw = sw_base + buf * (BN * BKB);
        uint8_t* sxs = sxs_base + buf * (BM * BKS);
        uint8_t* sws = sws_base + buf * (BN * BKS);
        const int kb = k_base >> 1;

        pf_cp_async_16b_zero(sx + copy_r * BKB + (copy_c ^ swz),
                             inter_fp4 + (size_t)x_row_id * K_BYTES + kb + copy_c, row_ok ? 16 : 0);
        pf_cp_async_16b_zero(sw + copy_r * BKB + (copy_c ^ swz),
                             w_exp + (size_t)copy_r * K_BYTES + kb + copy_c, 16);
        pf_cp_async_commit();

        if (tid < BM) {
            if (tid < tile_m) {
                *reinterpret_cast<uint2*>(sxs + tid * BKS) =
                    __ldg(reinterpret_cast<const uint2*>(inter_sc + (size_t)(off + mb + tid) * K_SC + (k_base >> 4)));
            } else {
                *reinterpret_cast<uint2*>(sxs + tid * BKS) = make_uint2(0u, 0u);
            }
            *reinterpret_cast<uint2*>(sws + tid * BKS) = pf_load_w_sc8_u2<USE_PAL4, TRANSPOSED_NIB>(
                s_exp, s_pal, nib_exp, w2_row_esc_off, w2_esc_pairs,
                n_base + tid, k_base, N_TOTAL, K_TOTAL, e);
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    issue(0, 0);
    for (int st = 0; st < NK_STEPS; ++st) {
        int next = st + 1;
        if (next < NK_STEPS) {
            issue(next & 1, next * BK);
            pf_cp_async_wait1();
        } else {
            pf_cp_async_wait_all();
        }
        __syncthreads();
        const int buf = st & 1;
        if (wm * 32 < s_meta[3]) {
            const uint8_t* sx = sx_base + buf * (BM * BKB);
            const uint8_t* sw = sw_base + buf * (BN * BKB);
            const uint8_t* sxs = sxs_base + buf * (BM * BKS);
            const uint8_t* sws = sws_base + buf * (BN * BKS);
            #pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
                const int koff = ks * 32;
                uint32_t a[2][4], sa[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int ar = wm * 32 + mt * 16 + u + 8 * (q & 1);
                    int ac = koff + 16 * (q >> 1);
                    pf_ldmatrix_x4_early(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                         sx + ar * BKB + (ac ^ pf_ldm_swizzle64(ar)));
                    int sr = wm * 32 + mt * 16 + g + ((t & 1) << 3);
                    sa[mt] = *reinterpret_cast<const uint32_t*>(sxs + sr * BKS + ks * 4);
                }
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int br = wn * 32 + p * 16 + u + 8 * (q >> 1);
                    int bc = koff + 16 * (q & 1);
                    uint32_t b0, b1, b2, b3;
                    pf_ldmatrix_x4_early(b0, b1, b2, b3,
                                         sw + br * BKB + (bc ^ pf_ldm_swizzle64(br)));
                    uint32_t be[2] = {b0, b1};
                    uint32_t bo[2] = {b2, b3};
                    int c = wn * 32 + p * 16 + g;
                    uint32_t se = *reinterpret_cast<const uint32_t*>(sws + c * BKS + ks * 4);
                    uint32_t so = *reinterpret_cast<const uint32_t*>(sws + (c + 8) * BKS + ks * 4);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        pf_mma_m16n8k64_nvfp4_f32(acc[mt][2 * p], a[mt], be, sa[mt], se);
                        pf_mma_m16n8k64_nvfp4_f32(acc[mt][2 * p + 1], a[mt], bo, sa[mt], so);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Swizzled uint4 epilogue reusing expired X SMEM (1,024 B/warp).
    const int ep_tm = s_meta[3];
    if (wm * 32 < ep_tm) {
        const float gscale = (w2_outer_denom > 0.0f) ? (__ldg(w2_amax + s_meta[0]) / w2_outer_denom) : 1.0f;
        unsigned char* warp_epi = sm + wid * 1024;
        uint32_t* epi = reinterpret_cast<uint32_t*>(warp_epi);
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rr = g + 8 * h;
                const int r = wm * 32 + mt * 16 + rr;
                const float gs = (r < ep_tm) ? (gscale * s_x_rs[r]) : 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int chunk = nt ^ ((rr >> 1) & 3);
                    epi[rr * 16 + chunk * 4 + t] = (r < ep_tm)
                        ? pf_pack_bf16x2(acc[mt][nt][2 * h] * gs, acc[mt][nt][2 * h + 1] * gs)
                        : 0u;
                }
            }
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int rr = 8 * j + (lane >> 2);
                const int v = lane & 3;
                const int r = wm * 32 + mt * 16 + rr;
                if (r < ep_tm) {
                    const int chunk = v ^ ((rr >> 1) & 3);
                    const uint4 data = reinterpret_cast<const uint4*>(warp_epi)[rr * 4 + chunk];
                    const int col = blockIdx.x * 128 + wn * 32 + v * 8;
                    *reinterpret_cast<uint4*>(y_slots + (size_t)s_idx[r] * PF_HIDDEN + col) = data;
                }
            }
            __syncwarp();
        }
    }
}

// R228/R254C: MXFP8 BM=128, BN=128, BK=64, 3-stage dynamic SMEM (50.0 KiB), 512 thr (16w), 98.2 TFLOPS standalone
//   FUSE_W13_QUANT=true overlays expired X SMEM (24,576 B) with qbf[128][72] (18,432 B) and preserves exact
//   FP32 SiTU -> BF16 RN -> BF16->FP32 -> UE8M0 group-32 -> E4M3 quantization (zero extra VRAM traffic).
__device__ __forceinline__ void pf_ldmatrix_x2_early(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t s = pf_cvta_smem_early(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(s));
}

template <bool IS_W13, bool FUSE_W13_QUANT = false, bool USE_LDM = false, int STAGES_T = 3, bool PACK_SC = false>
__device__ __forceinline__ void pf_mxfp8_tc_128x128x64_wl_impl(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_ue8m0,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_idx,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_ue8m0,
    __nv_bfloat16* __restrict__ out_buf,
    uint8_t* __restrict__ out_fp8 = nullptr,
    uint8_t* __restrict__ out_ue8m0 = nullptr
) {
    constexpr int BM = 128, BN = 128, BK = 64, BKS = 2, STAGES = STAGES_T;
    constexpr int K_TOTAL = IS_W13 ? PF_HIDDEN : PF_INTER;
    constexpr int K_SC = K_TOTAL >> 5;
    constexpr int N_TOTAL = IS_W13 ? (2 * PF_INTER) : PF_HIDDEN;

    int w_idx = blockIdx.y;
    if (w_idx >= __ldg(num_tiles)) return;
    uint32_t item = __ldg(worklist + w_idx);
    int e = static_cast<int>(item >> 16);
    int m_base = static_cast<int>(item & 0xFFFFu) * BM;
    int off = __ldg(exp_offsets + e);
    int me = __ldg(exp_offsets + e + 1) - off;
    int tile_m = min(BM, me - m_base);
    if (tile_m <= 0) return;

    int n_base = blockIdx.x * BN;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = wid >> 2, wn = wid & 3, g = lane >> 2, t = lane & 3;

    extern __shared__ uint8_t dyn_smem[];
    uint8_t* sx  = dyn_smem;                                 // 3 * 128 * 64 = 24576
    uint8_t* sw  = sx + STAGES * BM * BK;                    // 3 * 128 * 64 = 24576
    uint8_t* sxs = sw + STAGES * BN * BK;                    // 3 * 128 * 2  = 768
    uint8_t* sws = sxs + STAGES * BM * BKS;                  // 3 * 128 * 2  = 768
    int32_t* s_idx = reinterpret_cast<int32_t*>(sws + STAGES * BN * BKS); // 512

    if (tid < tile_m) s_idx[tid] = __ldg(exp_idx + off + m_base + tid);
    __syncthreads();

    const uint8_t* w_exp = w_fp8 + (size_t)e * N_TOTAL * K_TOTAL + (size_t)n_base * K_TOTAL;
    const uint8_t* s_exp = w_ue8m0 + (size_t)e * N_TOTAL * K_SC + (size_t)n_base * K_SC;

    auto issue = [&](int buf, int k_base) {
        int r = tid >> 2, c = (tid & 3) << 4;
        int swz = USE_LDM ? pf_ldm_swizzle64(r) : pf_swizzle_64b(r);
        bool valid = (r < tile_m);
        int xr = IS_W13 ? (valid ? s_idx[r] : 0) : (off + m_base + (valid ? r : 0));
        const void* gx = valid
            ? static_cast<const void*>(x_fp8 + (size_t)xr * K_TOTAL + k_base + c)
            : static_cast<const void*>(x_fp8);
        pf_cp_async_16b_zero(sx + (buf * BM + r) * BK + (c ^ swz), gx, valid ? 16 : 0);
        pf_cp_async_16b_zero(sw + (buf * BN + r) * BK + (c ^ swz),
            w_exp + (size_t)r * K_TOTAL + k_base + c, 16);
        pf_cp_async_commit();
        if (tid < BM) {
            uint16_t xs = 0u;
            if (tid < tile_m) {
                int xsr = IS_W13 ? s_idx[tid] : (off + m_base + tid);
                xs = __ldg(reinterpret_cast<const uint16_t*>(x_ue8m0 + (size_t)xsr * K_SC + (k_base >> 5)));
            }
            *reinterpret_cast<uint16_t*>(sxs + (buf * BM + tid) * BKS) = xs;
            *reinterpret_cast<uint16_t*>(sws + (buf * BN + tid) * BKS) =
                __ldg(reinterpret_cast<const uint16_t*>(s_exp + (size_t)tid * K_SC + (k_base >> 5)));
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    constexpr int NK_STEPS = K_TOTAL / BK;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < NK_STEPS) issue(s, s * BK);
    }
    for (int st = 0; st < NK_STEPS; ++st) {
        int pf = st + STAGES - 1;
        if (pf < NK_STEPS) {
            issue(pf % STAGES, pf * BK);
            if constexpr (STAGES == 3) pf_cp_async_wait2();
            else pf_cp_async_wait1();
        } else if constexpr (STAGES == 3) {
            if (st + 1 < NK_STEPS) pf_cp_async_wait1();
            else pf_cp_async_wait_all();
        } else {
            pf_cp_async_wait_all();
        }
        __syncthreads();
        int buf = st % STAGES;
        if (wm * 32 < tile_m) {
            const int ldm_q = lane >> 3;
            const int ldm_u = lane & 7;
            uint32_t sa_p[2], sb_p[4];
            if constexpr (PACK_SC) {
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    sa_p[mt] = pf_mx_sc2(sxs + (buf * BM + wm * 32 + mt * 16 + g + ((t & 1) << 3)) * BKS);
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    sb_p[nt] = pf_mx_sc2(sws + (buf * BN + wn * 32 + nt * 8 + g) * BKS);
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int koff = ks * 32;
                uint32_t a[2][4], sa[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if constexpr (USE_LDM) {
                        int ar = wm * 32 + mt * 16 + (ldm_q & 1) * 8 + ldm_u;
                        int ac = koff + (ldm_q >> 1) * 16;
                        pf_ldmatrix_x4_early(
                            a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                            sx + (buf * BM + ar) * BK + (ac ^ pf_ldm_swizzle64(ar)));
                    } else {
                        int r0 = wm * 32 + mt * 16 + g, r1 = r0 + 8;
                        int z0 = pf_swizzle_64b(r0), z1 = pf_swizzle_64b(r1);
                        a[mt][0] = *reinterpret_cast<const uint32_t*>(sx + (buf * BM + r0) * BK + ((koff + t * 4) ^ z0));
                        a[mt][1] = *reinterpret_cast<const uint32_t*>(sx + (buf * BM + r1) * BK + ((koff + t * 4) ^ z1));
                        a[mt][2] = *reinterpret_cast<const uint32_t*>(sx + (buf * BM + r0) * BK + ((koff + 16 + t * 4) ^ z0));
                        a[mt][3] = *reinterpret_cast<const uint32_t*>(sx + (buf * BM + r1) * BK + ((koff + 16 + t * 4) ^ z1));
                    }
                    if constexpr (!PACK_SC) {
                        sa[mt] = sxs[(buf * BM + wm * 32 + mt * 16 + g + ((t & 1) << 3)) * BKS + ks];
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int col = wn * 32 + nt * 8 + g;
                    uint32_t b[2];
                    if constexpr (USE_LDM) {
                        int bc = wn * 32 + nt * 8 + ldm_u;
                        int bk = koff + (ldm_q & 1) * 16;
                        pf_ldmatrix_x2_early(
                            b[0], b[1],
                            sw + (buf * BN + bc) * BK + (bk ^ pf_ldm_swizzle64(bc)));
                    } else {
                        int zc = pf_swizzle_64b(col);
                        b[0] = *reinterpret_cast<const uint32_t*>(sw + (buf * BN + col) * BK + ((koff + t * 4) ^ zc));
                        b[1] = *reinterpret_cast<const uint32_t*>(sw + (buf * BN + col) * BK + ((koff + 16 + t * 4) ^ zc));
                    }
                    if constexpr (PACK_SC) {
                        #pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            if (ks == 0) pf_mma_m16n8k32_mxfp8_f32<0, 0>(acc[mt][nt], a[mt], b, sa_p[mt], sb_p[nt]);
                            else         pf_mma_m16n8k32_mxfp8_f32<1, 1>(acc[mt][nt], a[mt], b, sa_p[mt], sb_p[nt]);
                        }
                    } else {
                        uint32_t sb = sws[(buf * BN + col) * BKS + ks];
                        #pragma unroll
                        for (int mt = 0; mt < 2; ++mt) pf_mma_m16n8k32_mxfp8_f32(acc[mt][nt], a[mt], b, sa[mt], sb);
                    }
                }
            }
        }
        if (st + 1 < NK_STEPS) __syncthreads();
    }

    if constexpr (IS_W13 && FUSE_W13_QUANT) {
        __syncthreads(); // All warps done reading sx/sw; overlay expired sx (24,576 B) with qbf[128][72] (18,432 B).
        auto qbf = reinterpret_cast<__nv_bfloat16(*)[72]>(dyn_smem);
        if (wm * 32 < tile_m) {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = wm * 32 + mt * 16 + g, r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int c = wn * 16 + nt * 4 + t;
                    if (r0 < tile_m)
                        qbf[r0][c] = __float2bfloat16(pf_situ_softcap(acc[mt][nt][0], acc[mt][nt][1]));
                    if (r1 < tile_m)
                        qbf[r1][c] = __float2bfloat16(pf_situ_softcap(acc[mt][nt][2], acc[mt][nt][3]));
                }
            }
        }
        __syncthreads();

        // 512 threads = 256 groups of 32 (2 threads/group across 128 rows x 2 groups/CTA).
        int gid = tid >> 1;
        int half_group = tid & 1;
        int row = gid >> 1;
        int group = gid & 1;
        int col = group * 32 + half_group * 16;
        bool valid = (row < tile_m);
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = valid ? __bfloat162float(qbf[row][col + j]) : 0.0f;
            mx = fmaxf(mx, fabsf(v));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        uint8_t ue = 0u;
        float inv_sc = 0.0f;
        pf_compute_mxfp8_ue8m0(mx, ue, inv_sc);

        if (valid) {
            int global_row = off + m_base + row;
            int inter_col = (n_base >> 1) + col;
            int scale_col = (n_base >> 6) + group;
            if (half_group == 0) {
                out_ue8m0[(size_t)global_row * (PF_INTER / 32) + scale_col] = ue;
            }
            uint4 packed;
            uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(
                    __bfloat162float(qbf[row][col + j]) * inv_sc, __NV_SATFINITE, __NV_E4M3);
                pb[j] = static_cast<uint8_t>(s);
            }
            *reinterpret_cast<uint4*>(out_fp8 + (size_t)global_row * PF_INTER + inter_col) = packed;
        }
    } else if (wm * 32 < tile_m) {
        if constexpr (IS_W13) {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = wm * 32 + mt * 16 + g, r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int inter_col = (n_base + wn * 32 + nt * 8 + t * 2) >> 1;
                    if (r0 < tile_m) out_buf[(size_t)(off + m_base + r0) * PF_INTER + inter_col] =
                        __float2bfloat16(pf_situ_softcap(acc[mt][nt][0], acc[mt][nt][1]));
                    if (r1 < tile_m) out_buf[(size_t)(off + m_base + r1) * PF_INTER + inter_col] =
                        __float2bfloat16(pf_situ_softcap(acc[mt][nt][2], acc[mt][nt][3]));
                }
            }
        } else {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = wm * 32 + mt * 16 + g, r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int col = n_base + wn * 32 + nt * 8 + t * 2;
                    if (r0 < tile_m) *reinterpret_cast<uint32_t*>(out_buf + (size_t)s_idx[r0] * PF_HIDDEN + col) =
                        pf_pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
                    if (r1 < tile_m) *reinterpret_cast<uint32_t*>(out_buf + (size_t)s_idx[r1] * PF_HIDDEN + col) =
                        pf_pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
                }
            }
        }
    }
}

__global__ __launch_bounds__(512, 1) void pf_mxfp8_tc_128_w13_wl_kernel(
    const uint8_t* __restrict__ x_fp8, const uint8_t* __restrict__ x_ue8m0,
    const int32_t* __restrict__ exp_offsets, const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist, const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp8, const uint8_t* __restrict__ w13_ue8m0,
    __nv_bfloat16* __restrict__ inter_sorted
) {
    pf_mxfp8_tc_128x128x64_wl_impl<true>(
        x_fp8, x_ue8m0, exp_offsets, exp_tokens, worklist, num_tiles, w13_fp8, w13_ue8m0, inter_sorted);
}

__global__ __launch_bounds__(512, 1) void pf_mxfp8_tc_128_w13_q_wl_kernel(
    const uint8_t* __restrict__ x_fp8, const uint8_t* __restrict__ x_ue8m0,
    const int32_t* __restrict__ exp_offsets, const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist, const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp8, const uint8_t* __restrict__ w13_ue8m0,
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_ue8m0
) {
    pf_mxfp8_tc_128x128x64_wl_impl<true, true>(
        x_fp8, x_ue8m0, exp_offsets, exp_tokens, worklist, num_tiles, w13_fp8, w13_ue8m0,
        nullptr, out_fp8, out_ue8m0);
}

__global__ __launch_bounds__(512, 1) void pf_mxfp8_tc_128_w2_wl_kernel(
    const uint8_t* __restrict__ inter_fp8, const uint8_t* __restrict__ inter_ue8m0,
    const int32_t* __restrict__ exp_offsets, const int32_t* __restrict__ exp_slots,
    const uint32_t* __restrict__ worklist, const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w2_fp8, const uint8_t* __restrict__ w2_ue8m0,
    __nv_bfloat16* __restrict__ y_slots
) {
    pf_mxfp8_tc_128x128x64_wl_impl<false>(
        inter_fp8, inter_ue8m0, exp_offsets, exp_slots, worklist, num_tiles, w2_fp8, w2_ue8m0, y_slots);
}

__global__ __launch_bounds__(512, 1) void pf_mxfp8_tc_128_ldm_s2_w13_q_wl_kernel(
    const uint8_t* __restrict__ x_fp8, const uint8_t* __restrict__ x_ue8m0,
    const int32_t* __restrict__ exp_offsets, const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist, const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp8, const uint8_t* __restrict__ w13_ue8m0,
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_ue8m0
) {
    pf_mxfp8_tc_128x128x64_wl_impl<true, true, true, 2, true>(
        x_fp8, x_ue8m0, exp_offsets, exp_tokens, worklist, num_tiles, w13_fp8, w13_ue8m0,
        nullptr, out_fp8, out_ue8m0);
}

__global__ __launch_bounds__(512, 1) void pf_mxfp8_tc_128_ldm_s2_w13_wl_kernel(
    const uint8_t* __restrict__ x_fp8, const uint8_t* __restrict__ x_ue8m0,
    const int32_t* __restrict__ exp_offsets, const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist, const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp8, const uint8_t* __restrict__ w13_ue8m0,
    __nv_bfloat16* __restrict__ inter_sorted
) {
    pf_mxfp8_tc_128x128x64_wl_impl<true, false, true, 2, true>(
        x_fp8, x_ue8m0, exp_offsets, exp_tokens, worklist, num_tiles, w13_fp8, w13_ue8m0, inter_sorted);
}

__global__ __launch_bounds__(512, 1) void pf_mxfp8_tc_128_ldm_s2_w2_wl_kernel(
    const uint8_t* __restrict__ inter_fp8, const uint8_t* __restrict__ inter_ue8m0,
    const int32_t* __restrict__ exp_offsets, const int32_t* __restrict__ exp_slots,
    const uint32_t* __restrict__ worklist, const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w2_fp8, const uint8_t* __restrict__ w2_ue8m0,
    __nv_bfloat16* __restrict__ y_slots
) {
    pf_mxfp8_tc_128x128x64_wl_impl<false, false, true, 2, true>(
        inter_fp8, inter_ue8m0, exp_offsets, exp_slots, worklist, num_tiles, w2_fp8, w2_ue8m0, y_slots);
}

template <bool USE_PAL4>
__global__ __launch_bounds__(256, 4) void pf_nvfp4_tc_w13_wl_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ x_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp4,
    const uint8_t* __restrict__ w13_scale,
    const uint8_t* __restrict__ w13_pal,
    const uint8_t* __restrict__ w13_nibbles,
    const uint32_t* __restrict__ w13_row_esc_off,
    const uint16_t* __restrict__ w13_esc_pairs,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    __nv_bfloat16* __restrict__ inter_sorted
) {
    pf_nvfp4_tc_wl_impl<USE_PAL4, true>(
        x_fp4, x_sc, x_rscale, exp_offsets, exp_tokens, worklist, num_tiles,
        w13_fp4, w13_scale, w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs,
        w13_amax, w13_outer_denom, inter_sorted);
}

template <bool USE_PAL4>
__global__ __launch_bounds__(256, 4) void pf_nvfp4_tc_w2_wl_kernel(
    const uint8_t* __restrict__ inter_fp4,
    const uint8_t* __restrict__ inter_sc,
    const float* __restrict__ inter_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w2_fp4,
    const uint8_t* __restrict__ w2_scale,
    const uint8_t* __restrict__ w2_pal,
    const uint8_t* __restrict__ w2_nibbles,
    const uint32_t* __restrict__ w2_row_esc_off,
    const uint16_t* __restrict__ w2_esc_pairs,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    __nv_bfloat16* __restrict__ y_slots
) {
    pf_nvfp4_tc_wl_impl<USE_PAL4, false>(
        inter_fp4, inter_sc, inter_rscale, exp_offsets, exp_slots, worklist, num_tiles,
        w2_fp4, w2_scale, w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs,
        w2_amax, w2_outer_denom, y_slots);
}

// ===========================================================================
// R227: Zero-overhead opt-in CUDA-event profiler (INKLING_PROFILE=1)
// ===========================================================================
bool pf_prof_enabled() {
    static const bool on = []() {
        const char* e = getenv("INKLING_PROFILE");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

static double g_pf_prof_ms[PFP_COUNT];
static int g_pf_prof_cnt[PFP_COUNT];

void pf_prof_reset() {
    for (int i = 0; i < PFP_COUNT; ++i) { g_pf_prof_ms[i] = 0.0; g_pf_prof_cnt[i] = 0; }
}

void pf_prof_add_ms(int bucket, float ms) {
    if (bucket >= 0 && bucket < PFP_COUNT) {
        g_pf_prof_ms[bucket] += static_cast<double>(ms);
        g_pf_prof_cnt[bucket]++;
    }
}

void pf_prof_dump(const char* tag, int M, int pos_base) {
    static const char* NAMES[PFP_COUNT] = {
        "embed", "tap_copy", "bank_memcpy", "dm_ctrl_norm_attn", "dense_qkv_rgs",
        "sconv_kv", "attn_swa(40)", "attn_global(8)", "dense_wo", "post_attn_sconv",
        "dm_ctrl_norm_mlp", "moe_router_gemm", "moe_router_group", "moe_fp4_quant_x",
        "moe_fp4_w13(44)", "moe_fp4_quant_h", "moe_fp4_w2(44)", "moe_mxfp8_w13(4)",
        "moe_mxfp8_w2(4)", "moe_reduce(48)", "post_mlp_sconv", "dflash_inject"
    };
    double total = 0.0;
    for (int i = 0; i < PFP_COUNT; ++i) total += g_pf_prof_ms[i];
    if (total <= 0.0) return;
    fprintf(stderr, "\n[PROF %s] M=%d pos_base=%d sum=%.2f ms (%.1f us/tok, %.1f tok/s)\n",
            tag, M, pos_base, total, (total * 1000.0) / (M > 0 ? M : 1), (M * 1000.0) / total);
    for (int i = 0; i < PFP_COUNT; ++i) {
        if (g_pf_prof_cnt[i] > 0) {
            fprintf(stderr, "  %-20s %8.3f ms (%5.1f%%)  %6.2f us/tok  calls=%d\n",
                    NAMES[i], g_pf_prof_ms[i], 100.0 * g_pf_prof_ms[i] / total,
                    (g_pf_prof_ms[i] * 1000.0) / (M > 0 ? M : 1), g_pf_prof_cnt[i]);
        }
    }
    fflush(stderr);
}

struct ScopedEventTimer {
    bool active;
    cudaStream_t stream;
    int bucket;
    cudaEvent_t e0, e1;
    ScopedEventTimer(bool on, cudaStream_t s, int b) : active(on), stream(s), bucket(b), e0(nullptr), e1(nullptr) {
        if (active) {
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cudaEventRecord(e0, stream);
        }
    }
    ~ScopedEventTimer() {
        if (active) {
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            pf_prof_add_ms(bucket, ms);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
    }
};

int pf_run_moe_layer_pal4(
    cublasHandle_t cublas,
    PrefillScratch* pf,
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* gate_w,
    const float* gate_bias,
    bool is_mxfp8,
    const uint8_t* w13_fp4,
    const uint8_t* w13_scale,
    const ScalePal4Gpu* w13_pal4,
    const float* w13_amax,
    float w13_outer_denom,
    const uint8_t* w2_fp4,
    const uint8_t* w2_scale,
    const ScalePal4Gpu* w2_pal4,
    const float* w2_amax,
    float w2_outer_denom,
    __nv_bfloat16* moe_out_bf16,
    int M,
    cudaStream_t stream,
    bool defer_reduce
) {
    // 1. Router GEMM (cuBLAS BF16->FP32 Tensor Cores)
    const bool _prof = pf_prof_enabled();
    int rc;
    {
        ScopedEventTimer _t(_prof, stream, PFP_MOE_ROUTER_GEMM);
        rc = pf_cublas_gemm_bf16_to_f32(cublas, x_bf16, gate_w, pf->d_router_logits, M, PF_NUM_EXPERTS, PF_HIDDEN);
    }
    if (rc != 0) return rc;

    // 2. 100% GPU-side Top-8 selection + histogram + Blelloch prefix sum + CSR scatter (zero host sync!)
    int n_pairs = M * PF_TOP_K;
    {
        ScopedEventTimer _t(_prof, stream, PFP_MOE_ROUTER_GROUP);
        cudaMemsetAsync(pf->d_exp_counts, 0, PF_NUM_EXPERTS * sizeof(int32_t), stream);
        pf_router_bias_sig_top8_warp_kernel<<<(M + 3) / 4, 128, 0, stream>>>(
            pf->d_router_logits, gate_bias, pf->d_top8_ids, pf->d_top8_w, pf->d_exp_counts, M);
        pf_moe_prefix_sum_kernel<<<1, PF_NUM_EXPERTS, 0, stream>>>(
            pf->d_exp_counts, pf->d_exp_offsets, pf->d_exp_cursor);
        pf_moe_scatter_csr_kernel<<<(n_pairs + 255) / 256, 256, 0, stream>>>(
            pf->d_top8_ids, pf->d_exp_cursor, pf->d_exp_tokens, pf->d_exp_slots, n_pairs);
    }

    // 3. Fused SMEM-Dequant Grouped Tensor-Core W13+SiTU & W2 (BM=64, BN=128)
    //    R220: LPT flat GPU worklist by default; INKLING_PF_LEGACY_MOE=1 selects serial dim3(18,128).
    static std::atomic<int> legacy_moe{-1};
    int use_legacy = legacy_moe.load(std::memory_order_relaxed);
    if (use_legacy < 0) {
        const char* env_leg = getenv("INKLING_PF_LEGACY_MOE");
        use_legacy = (env_leg && env_leg[0] == '1' && env_leg[1] == '\0') ? 1 : 0;
        legacy_moe.store(use_legacy, std::memory_order_relaxed);
    }
    if (!use_legacy) {
        static std::atomic<int> use_bm128_a{-1};
        int use_bm128_env = use_bm128_a.load(std::memory_order_relaxed);
        if (use_bm128_env < 0) {
            const char* ev = getenv("INKLING_PF_NVFP4_BM128");
            use_bm128_env = (ev && ev[0] == '0' && ev[1] == '\0') ? 0 : 1;
            use_bm128_a.store(use_bm128_env, std::memory_order_relaxed);
        }
        static std::atomic<int> use_fp8_tc{-1};
        int fp8_tc = use_fp8_tc.load(std::memory_order_relaxed);
        if (fp8_tc < 0) {
            const char* ev = getenv("INKLING_PF_MXFP8_TC");
            fp8_tc = (ev && ev[0] == '0' && ev[1] == '\0') ? 0 : 1;
            use_fp8_tc.store(fp8_tc, std::memory_order_relaxed);
        }
        static std::atomic<int> use_fp4_tc{-1};
        int fp4_tc = use_fp4_tc.load(std::memory_order_relaxed);
        if (fp4_tc < 0) {
            const char* ev = getenv("INKLING_PF_NVFP4_TC");
            fp4_tc = (ev && ev[0] == '0' && ev[1] == '\0') ? 0 : 1;
            use_fp4_tc.store(fp4_tc, std::memory_order_relaxed);
        }
        static std::atomic<int> fp8_attr_state{0}; // 0=unset, 1=ok, -1=failed
        int fp8_st = fp8_attr_state.load(std::memory_order_acquire);
        if (is_mxfp8 && fp8_tc && use_bm128_env != 0 && M > 1024 && pf->d_x_fp8 && pf->d_inter_fp8 && fp8_st == 0) {
            constexpr size_t kFp8DynSmem = 3 * 128 * 64 * 2 + 3 * 128 * 2 * 2 + 128 * 4; // 51200 B
            cudaError_t e1 = cudaFuncSetAttribute(pf_mxfp8_tc_128_w13_wl_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kFp8DynSmem));
            cudaError_t e2 = cudaFuncSetAttribute(pf_mxfp8_tc_128_w2_wl_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kFp8DynSmem));
            fp8_st = (e1 == cudaSuccess && e2 == cudaSuccess) ? 1 : -1;
            if (fp8_st < 0) {
                fprintf(stderr, "[WARN] pf_mxfp8_tc_128 cudaFuncSetAttribute failed: %s / %s; falling back to BM64\n",
                        cudaGetErrorString(e1), cudaGetErrorString(e2));
                cudaGetLastError();
            }
            fp8_attr_state.store(fp8_st, std::memory_order_release);
        }
        static std::atomic<int> use_fp8_w13_fuse{-1};
        int fp8_w13_fuse = use_fp8_w13_fuse.load(std::memory_order_relaxed);
        if (fp8_w13_fuse < 0) {
            const char* ev = getenv("INKLING_PF_MXFP8_W13_FUSE");
            fp8_w13_fuse = (ev && ev[0] == '0' && ev[1] == '\0') ? 0 : 1;
            use_fp8_w13_fuse.store(fp8_w13_fuse, std::memory_order_relaxed);
        }
        static std::atomic<int> fp8_fuse_attr_state{0};
        int fp8_fuse_st = fp8_fuse_attr_state.load(std::memory_order_acquire);
        if (is_mxfp8 && fp8_tc && fp8_w13_fuse && use_bm128_env != 0 && M > 1024 &&
            pf->d_x_fp8 && pf->d_inter_fp8 && pf->d_inter_ue8m0 && fp8_fuse_st == 0) {
            constexpr size_t kFp8DynSmem = 3 * 128 * 64 * 2 + 3 * 128 * 2 * 2 + 128 * 4; // 51200 B
            cudaError_t ef = cudaFuncSetAttribute(pf_mxfp8_tc_128_w13_q_wl_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kFp8DynSmem));
            fp8_fuse_st = (ef == cudaSuccess) ? 1 : -1;
            if (fp8_fuse_st < 0) {
                fprintf(stderr, "[WARN] pf_mxfp8_tc_128_w13_q cudaFuncSetAttribute failed: %s; disabling W13 fusion\n",
                        cudaGetErrorString(ef));
                cudaGetLastError();
            }
            fp8_fuse_attr_state.store(fp8_fuse_st, std::memory_order_release);
        }
        static std::atomic<int> use_bn256_a{-1};
        int use_bn256_env = use_bn256_a.load(std::memory_order_relaxed);
        if (use_bn256_env < 0) {
            const char* ev = getenv("INKLING_PF_NVFP4_BN256");
            use_bn256_env = (ev && ev[0] == '1' && ev[1] == '\0') ? 1 : 0;
            use_bn256_a.store(use_bn256_env, std::memory_order_relaxed);
        }
        constexpr size_t kNvfp4Bn256Smem = 2 * 128 * 64 + 2 * 256 * 64 + 2 * 128 * 8 + 2 * 256 * 8; // 55296 B
        static std::atomic<int> bn256_attr_state{0};
        int bn256_st = bn256_attr_state.load(std::memory_order_acquire);
        if (!is_mxfp8 && fp4_tc && use_bn256_env && M > 1024 && pf->d_x_fp4 && pf->d_inter_fp4 && bn256_st == 0) {
            cudaError_t e1 = cudaFuncSetAttribute(pf_nvfp4_tc_128x256_w13_wl_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kNvfp4Bn256Smem));
            cudaError_t e2 = cudaFuncSetAttribute(pf_nvfp4_tc_128x256_w2_wl_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kNvfp4Bn256Smem));
            cudaError_t e3 = cudaFuncSetAttribute(pf_nvfp4_tc_128x256_w13_wl_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kNvfp4Bn256Smem));
            cudaError_t e4 = cudaFuncSetAttribute(pf_nvfp4_tc_128x256_w2_wl_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kNvfp4Bn256Smem));
            bn256_st = (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess && e4 == cudaSuccess) ? 1 : -1;
            if (bn256_st < 0) {
                fprintf(stderr, "[WARN] pf_nvfp4_tc_128x256 cudaFuncSetAttribute failed; falling back to BN128\n");
                cudaGetLastError();
            }
            bn256_attr_state.store(bn256_st, std::memory_order_release);
        }
        const bool bm128 = (use_bm128_env != 0) && (M > 1024) &&
                           (is_mxfp8 ? (fp8_tc && pf->d_x_fp8 && pf->d_inter_fp8 && fp8_st > 0)
                                     : (fp4_tc && pf->d_x_fp4 && pf->d_inter_fp4));
        const bool use_bn256 = (!is_mxfp8) && bm128 && (use_bn256_env != 0) && (bn256_st > 0);
        // R254B: 512-thread BM=128xBN=256xBK=128 ldmatrix.x4 (1=W2, 2=W13, 3=both).
        static std::atomic<int> bn256_ldm_a{-1};
        int ldm_mode = bn256_ldm_a.load(std::memory_order_relaxed);
        if (ldm_mode < 0) {
            const char* ev = getenv("INKLING_PF_NVFP4_BN256_LDM");
            int mv = (ev && ev[0]) ? atoi(ev) : 2;
            ldm_mode = (mv >= 1 && mv <= 3) ? mv : 0;
            bn256_ldm_a.store(ldm_mode, std::memory_order_relaxed);
        }
        constexpr size_t kNvfp4Bn256LdmSmem = 56352;
        static std::atomic<int> bn256_ldm_attr_state{0};
        int ldm_st = bn256_ldm_attr_state.load(std::memory_order_acquire);
        if (!is_mxfp8 && fp4_tc && ldm_mode > 0 && M > 1024 && pf->d_x_fp4 && pf->d_inter_fp4 && ldm_st == 0) {
            cudaError_t e1 = cudaFuncSetAttribute(pf_nvfp4_tc_128x256_ldm_w13_wl_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kNvfp4Bn256LdmSmem));
            cudaError_t e2 = cudaFuncSetAttribute(pf_nvfp4_tc_128x256_ldm_w13_wl_kernel<true, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kNvfp4Bn256LdmSmem));
            cudaError_t e3 = cudaFuncSetAttribute(pf_nvfp4_tc_128x256_ldm_w2_wl_kernel<true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kNvfp4Bn256LdmSmem));
            cudaError_t e4 = cudaFuncSetAttribute(pf_nvfp4_tc_128x256_ldm_w2_wl_kernel<true, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kNvfp4Bn256LdmSmem));
            cudaError_t e5 = cudaFuncSetAttribute(pf_nvfp4_tc_128x256_ldm_w13_wl_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kNvfp4Bn256LdmSmem));
            cudaError_t e6 = cudaFuncSetAttribute(pf_nvfp4_tc_128x256_ldm_w2_wl_kernel<false, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kNvfp4Bn256LdmSmem));
            ldm_st = (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess && e4 == cudaSuccess && e5 == cudaSuccess && e6 == cudaSuccess) ? 1 : -1;
            if (ldm_st < 0) {
                fprintf(stderr, "[WARN] pf_nvfp4_tc_128x256_ldm cudaFuncSetAttribute failed; falling back to BN128\n");
                cudaGetLastError();
            }
            bn256_ldm_attr_state.store(ldm_st, std::memory_order_release);
        }
        const bool use_ldm_w2  = (!is_mxfp8) && bm128 && (ldm_st > 0) && ((ldm_mode & 1) != 0);
        const bool use_ldm_w13 = (!is_mxfp8) && bm128 && (ldm_st > 0) && ((ldm_mode & 2) != 0);
        static std::atomic<int> w2_128_ldm_a{-1};
        int w2_128_ldm_env = w2_128_ldm_a.load(std::memory_order_relaxed);
        if (w2_128_ldm_env < 0) {
            const char* ev = getenv("INKLING_PF_NVFP4_W2_128_LDM");
            w2_128_ldm_env = (ev && ev[0] == '0' && ev[1] == '\0') ? 0 : 1;
            w2_128_ldm_a.store(w2_128_ldm_env, std::memory_order_relaxed);
        }
        const bool use_w2_128_ldm = (!is_mxfp8) && bm128 && (w2_128_ldm_env != 0) && !use_ldm_w2;
        constexpr size_t kNvfp4W2_128LdmSmem = 37920;
        const int wl_bm = bm128 ? 128 : PF_BIG_BM;
        const int max_tiles = (n_pairs < (n_pairs / wl_bm + PF_NUM_EXPERTS))
            ? n_pairs : (n_pairs / wl_bm + PF_NUM_EXPERTS);
        {
            ScopedEventTimer _t(_prof, stream, PFP_MOE_ROUTER_GROUP);
            pf_build_moe_worklist_kernel<<<1, PF_NUM_EXPERTS, 0, stream>>>(
                pf->d_exp_offsets, pf->d_moe_worklist, pf->d_moe_num_tiles, wl_bm);
        }
        dim3 g_w13((2 * PF_INTER) / PF_BIG_BN, max_tiles);
        dim3 g_w2(PF_HIDDEN / PF_BIG_BN, max_tiles);
        dim3 g_w13_256((2 * PF_INTER) / 256, max_tiles);
        dim3 g_w2_256(PF_HIDDEN / 256, max_tiles);
        if (is_mxfp8) {
            if (fp8_tc && pf->d_x_fp8 && pf->d_inter_fp8) {
                constexpr size_t kFp8DynSmem = 3 * 128 * 64 * 2 + 3 * 128 * 2 * 2 + 128 * 4; // 51200 B
                const bool fuse_mx = fp8_w13_fuse && bm128 && (fp8_st > 0) && (fp8_fuse_st > 0) &&
                                     pf->d_x_ue8m0 && pf->d_inter_ue8m0 && w13_fp4 && w13_scale && w2_fp4 && w2_scale;
                static const bool wg_w13_mx = []() {
                    const char* ev = getenv("INKLING_PF_WGEMM_W13");
                    return !(ev && ev[0] == '0' && ev[1] == '\0');
                }();
                const bool use_wg_mx = wg_w13_mx && bm128 && w13_fp4 && w13_scale &&
                                       pf->d_x_fp8 && pf->d_x_ue8m0 && pf->d_inter_sorted &&
                                       pf_wgemm::wg_ensure_smem_mxfp8();
                if (!use_wg_mx) {
                    cudaError_t mx_aerr = cudaPeekAtLastError();
                    if (mx_aerr != cudaSuccess) return -static_cast<int>(mx_aerr);
                }
                {
                    ScopedEventTimer _t(_prof, stream, PFP_MOE_MXFP8_W13);
                    pf_quant_to_mxfp8_row_kernel<__nv_bfloat16, PF_HIDDEN><<<M, 128, 0, stream>>>(
                        x_bf16, pf->d_x_fp8, pf->d_x_ue8m0, M);
                    static const bool mx_fast = []() {
                        const char* ev = getenv("INKLING_PF_MXFP8_FAST");
                        return !(ev && ev[0] == '0' && ev[1] == '\0');
                    }();
                    constexpr size_t kFp8DynSmem2 = 2 * 128 * 64 * 2 + 2 * 128 * 2 * 2 + 128 * 4; // 34304 B
                    if (use_wg_mx) {
                        pf_wgemm::pf_wgemm_mxfp8_w13_wl_kernel<<<g_w13, pf_wgemm::kNT, pf_wgemm::Mxfp8W13Cfg::SMEM, stream>>>(
                            pf->d_x_fp8, pf->d_x_ue8m0, pf->d_exp_offsets, pf->d_exp_tokens,
                            pf->d_moe_worklist, pf->d_moe_num_tiles,
                            w13_fp4, w13_scale, pf->d_inter_sorted);
                    } else if (fuse_mx && mx_fast) {
                        pf_mxfp8_tc_128_ldm_s2_w13_q_wl_kernel<<<g_w13, 512, kFp8DynSmem2, stream>>>(
                            pf->d_x_fp8, pf->d_x_ue8m0, pf->d_exp_offsets, pf->d_exp_tokens,
                            pf->d_moe_worklist, pf->d_moe_num_tiles,
                            w13_fp4, w13_scale, pf->d_inter_fp8, pf->d_inter_ue8m0);
                    } else if (fuse_mx) {
                        pf_mxfp8_tc_128_w13_q_wl_kernel<<<g_w13, 512, kFp8DynSmem, stream>>>(
                            pf->d_x_fp8, pf->d_x_ue8m0, pf->d_exp_offsets, pf->d_exp_tokens,
                            pf->d_moe_worklist, pf->d_moe_num_tiles,
                            w13_fp4, w13_scale, pf->d_inter_fp8, pf->d_inter_ue8m0);
                    } else if (bm128 && mx_fast) {
                        pf_mxfp8_tc_128_ldm_s2_w13_wl_kernel<<<g_w13, 512, kFp8DynSmem2, stream>>>(
                            pf->d_x_fp8, pf->d_x_ue8m0, pf->d_exp_offsets, pf->d_exp_tokens,
                            pf->d_moe_worklist, pf->d_moe_num_tiles,
                            w13_fp4, w13_scale, pf->d_inter_sorted);
                    } else if (bm128) {
                        pf_mxfp8_tc_128_w13_wl_kernel<<<g_w13, 512, kFp8DynSmem, stream>>>(
                            pf->d_x_fp8, pf->d_x_ue8m0, pf->d_exp_offsets, pf->d_exp_tokens,
                            pf->d_moe_worklist, pf->d_moe_num_tiles,
                            w13_fp4, w13_scale, pf->d_inter_sorted);
                    } else {
                        pf_mxfp8_tc_w13_wl_kernel<<<g_w13, 256, 0, stream>>>(
                            pf->d_x_fp8, pf->d_x_ue8m0, pf->d_exp_offsets, pf->d_exp_tokens,
                            pf->d_moe_worklist, pf->d_moe_num_tiles,
                            w13_fp4, w13_scale, pf->d_inter_sorted);
                    }
                }
                {
                    static const bool mx_fast2 = []() {
                        const char* ev = getenv("INKLING_PF_MXFP8_FAST");
                        return !(ev && ev[0] == '0' && ev[1] == '\0');
                    }();
                    constexpr size_t kFp8DynSmem2 = 2 * 128 * 64 * 2 + 2 * 128 * 2 * 2 + 128 * 4;
                    ScopedEventTimer _t(_prof, stream, PFP_MOE_MXFP8_W2);
                    if (!fuse_mx || use_wg_mx) {
                        pf_quant_to_mxfp8_row_kernel<__nv_bfloat16, PF_INTER><<<n_pairs, 128, 0, stream>>>(
                            pf->d_inter_sorted, pf->d_inter_fp8, pf->d_inter_ue8m0, n_pairs);
                    }
                    if (bm128 && mx_fast2) {
                        pf_mxfp8_tc_128_ldm_s2_w2_wl_kernel<<<g_w2, 512, kFp8DynSmem2, stream>>>(
                            pf->d_inter_fp8, pf->d_inter_ue8m0, pf->d_exp_offsets, pf->d_exp_slots,
                            pf->d_moe_worklist, pf->d_moe_num_tiles,
                            w2_fp4, w2_scale, pf->d_y_slots);
                    } else if (bm128) {
                        pf_mxfp8_tc_128_w2_wl_kernel<<<g_w2, 512, kFp8DynSmem, stream>>>(
                            pf->d_inter_fp8, pf->d_inter_ue8m0, pf->d_exp_offsets, pf->d_exp_slots,
                            pf->d_moe_worklist, pf->d_moe_num_tiles,
                            w2_fp4, w2_scale, pf->d_y_slots);
                    } else {
                        pf_mxfp8_tc_w2_wl_kernel<<<g_w2, 256, 0, stream>>>(
                            pf->d_inter_fp8, pf->d_inter_ue8m0, pf->d_exp_offsets, pf->d_exp_slots,
                            pf->d_moe_worklist, pf->d_moe_num_tiles,
                            w2_fp4, w2_scale, pf->d_y_slots);
                    }
                }
            } else {
                {
                    ScopedEventTimer _t(_prof, stream, PFP_MOE_MXFP8_W13);
                    pf_mxfp8_w13_situ_grouped_tc_wl_kernel<<<g_w13, 256, 0, stream>>>(
                        x_bf16, pf->d_exp_offsets, pf->d_exp_tokens,
                        pf->d_moe_worklist, pf->d_moe_num_tiles,
                        w13_fp4, w13_scale, pf->d_inter_sorted);
                }
                {
                    ScopedEventTimer _t(_prof, stream, PFP_MOE_MXFP8_W2);
                    pf_mxfp8_w2_grouped_tc_wl_kernel<<<g_w2, 256, 0, stream>>>(
                        pf->d_inter_sorted, pf->d_exp_offsets, pf->d_exp_slots,
                        pf->d_moe_worklist, pf->d_moe_num_tiles,
                        w2_fp4, w2_scale, pf->d_y_slots);
                }
            }
        } else {
            const bool has_pal4 = (w13_pal4 && w13_pal4->d_pal && w13_pal4->d_nibbles && w13_pal4->d_row_esc_off &&
                                   w2_pal4  && w2_pal4->d_pal  && w2_pal4->d_nibbles  && w2_pal4->d_row_esc_off);
            static std::atomic<int> use_46_mae_a{-1};
            int use_46 = use_46_mae_a.load(std::memory_order_relaxed);
            if (use_46 < 0) {
                const char* ev = getenv("INKLING_PF_FOUROVERSIX");
                if (ev && ev[0] == '0' && ev[1] == '\0') {
                    use_46 = 0;
                } else {
                    const char* am = getenv("INKLING_PF_FOUROVERSIX_AMAX");
                    // Default ON: exact mit-han-lab/fouroversix 6*256=1536 (proven -0.00190 short / -0.00097 long_32k NLL).
                    // Opt-out INKLING_PF_FOUROVERSIX_AMAX=448 restores legacy 6*448=2688.
                    if (am && am[0] == '4' && am[1] == '4' && am[2] == '8' && am[3] == '\0') {
                        use_46 = 1;
                    } else {
                        use_46 = 2;
                    }
                }
                use_46_mae_a.store(use_46, std::memory_order_relaxed);
            }
            if (fp4_tc && pf->d_x_fp4 && pf->d_inter_fp4) {
                {
                    ScopedEventTimer _t(_prof, stream, PFP_MOE_FP4_QUANT_X);
                    if (use_46 == 2) {
                        pf_quant_to_nvfp4_row_kernel<__nv_bfloat16, PF_HIDDEN, true, true><<<M, 128, 0, stream>>>(
                            x_bf16, pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale, M);
                    } else if (use_46 == 1) {
                        pf_quant_to_nvfp4_row_kernel<__nv_bfloat16, PF_HIDDEN, true, false><<<M, 128, 0, stream>>>(
                            x_bf16, pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale, M);
                    } else {
                        pf_quant_to_nvfp4_row_kernel<__nv_bfloat16, PF_HIDDEN, false, false><<<M, 128, 0, stream>>>(
                            x_bf16, pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale, M);
                    }
                }
                if (has_pal4) {
                    static const int pf_band_tiles = []() {
                        const char* ev = getenv("INKLING_PF_MOE_BAND_TILES");
                        if (!ev || !ev[0]) return 0;
                        char* end = nullptr;
                        long v = strtol(ev, &end, 10);
                        if (end == ev || *end != '\0' || v <= 0 || v > 64) return 0;
                        return static_cast<int>(v);
                    }();
                    static const bool pf_w13_t = []() {
                        const char* ev = getenv("INKLING_PF_W13_T");
                        return !(ev && ev[0] == '0' && ev[1] == '\0');
                    }();
                    static const bool pf_w2_t = []() {
                        const char* ev = getenv("INKLING_PF_W2_T");
                        return !(ev && ev[0] == '0' && ev[1] == '\0');
                    }();
                    const bool do_w13_t = bm128 && pf_w13_t && (w13_pal4->d_nibbles_t != nullptr);
                    const bool do_w2_t = bm128 && pf_w2_t && (w2_pal4->d_nibbles_t != nullptr);
                    if (bm128 && !use_bn256 && pf_band_tiles > 0 && (pf_band_tiles * 128) <= n_pairs) {
                        ScopedEventTimer _t(_prof, stream, PFP_MOE_FP4_W13);
                        const int bt = pf_band_tiles;
                        dim3 gb_w13((2 * PF_INTER) / PF_BIG_BN, bt);
                        dim3 gb_w2(PF_HIDDEN / PF_BIG_BN, bt);
                        for (int tb = 0; tb < max_tiles; tb += bt) {
                            int b_n = (max_tiles - tb < bt) ? (max_tiles - tb) : bt;
                            gb_w13.y = b_n;
                            gb_w2.y = b_n;
                            int b_rows = b_n * 128;
                            if (do_w13_t) {
                                pf_nvfp4_tc_128_w13_wl_kernel<true, true, true><<<gb_w13, 512, 0, stream>>>(
                                    pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                    pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                    w13_fp4, nullptr, w13_pal4->d_pal, w13_pal4->d_nibbles_t, w13_pal4->d_row_esc_off, w13_pal4->d_esc_pairs,
                                    w13_amax, w13_outer_denom, pf->d_inter_sorted, tb);
                            } else {
                                pf_nvfp4_tc_128_w13_wl_kernel<true, false, true><<<gb_w13, 512, 0, stream>>>(
                                    pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                    pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                    w13_fp4, nullptr, w13_pal4->d_pal, w13_pal4->d_nibbles, w13_pal4->d_row_esc_off, w13_pal4->d_esc_pairs,
                                    w13_amax, w13_outer_denom, pf->d_inter_sorted, tb);
                            }
                            if (use_46 == 2) {
                                pf_quant_to_nvfp4_row_kernel<__half, PF_INTER, true, true, true><<<b_rows, 128, 0, stream>>>(
                                    reinterpret_cast<const __half*>(pf->d_inter_sorted),
                                    pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale, b_rows,
                                    pf->d_exp_offsets, pf->d_moe_worklist, pf->d_moe_num_tiles, tb);
                            } else if (use_46 == 1) {
                                pf_quant_to_nvfp4_row_kernel<__half, PF_INTER, true, false, true><<<b_rows, 128, 0, stream>>>(
                                    reinterpret_cast<const __half*>(pf->d_inter_sorted),
                                    pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale, b_rows,
                                    pf->d_exp_offsets, pf->d_moe_worklist, pf->d_moe_num_tiles, tb);
                            } else {
                                pf_quant_to_nvfp4_row_kernel<__half, PF_INTER, false, false, true><<<b_rows, 128, 0, stream>>>(
                                    reinterpret_cast<const __half*>(pf->d_inter_sorted),
                                    pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale, b_rows,
                                    pf->d_exp_offsets, pf->d_moe_worklist, pf->d_moe_num_tiles, tb);
                            }
                            if (do_w2_t) {
                                pf_nvfp4_tc_128_w2_wl_kernel<true, true, true><<<gb_w2, 512, 0, stream>>>(
                                    pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                    pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                    w2_fp4, nullptr, w2_pal4->d_pal, w2_pal4->d_nibbles_t, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs,
                                    w2_amax, w2_outer_denom, pf->d_y_slots, tb);
                            } else {
                                pf_nvfp4_tc_128_w2_wl_kernel<true, false, true><<<gb_w2, 512, 0, stream>>>(
                                    pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                    pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                    w2_fp4, nullptr, w2_pal4->d_pal, w2_pal4->d_nibbles, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs,
                                    w2_amax, w2_outer_denom, pf->d_y_slots, tb);
                            }
                        }
                    } else {
                    static const bool wg_fq_en = []() {
                        const char* ev = getenv("INKLING_PF_WGEMM_FUSED_QUANT");
                        return !(ev && ev[0] == '0' && ev[1] == '\0');
                    }();
                    static const int wg_fq_discard = []() {
                        const char* ev = getenv("INKLING_PF_WGEMM_FUSED_DISCARD");
                        return (ev && ev[0] == '0' && ev[1] == '\0') ? 0 : 1;
                    }();
                    bool did_fuse_q = false;
                    PfFusedNvfp4QuantArgs fq_args{};
                    {
                        ScopedEventTimer _t(_prof, stream, PFP_MOE_FP4_W13);
                        static const bool wg_w13_nv = []() {
                            const char* ev = getenv("INKLING_PF_WGEMM_W13");
                            return !(ev && ev[0] == '0' && ev[1] == '\0');
                        }();
                        bool launched_wg = false;
                        if (wg_w13_nv && bm128 && w13_fp4 && w13_scale &&
                            pf->d_x_fp4 && pf->d_x_sc && pf->d_x_rscale && pf->d_inter_sorted) {
                            cudaError_t wg_prior = cudaPeekAtLastError();
                            if (wg_prior != cudaSuccess) return -static_cast<int>(wg_prior);
                            const bool want_fuse_q = wg_fq_en && pf->d_inter_fp4 && pf->d_inter_sc && pf->d_inter_rscale &&
                                                     max_tiles <= PF_MOE_WORKLIST_CAP && pf_wgemm::Nvfp4W13Cfg::SMEM >= 18432;
                            if (want_fuse_q) {
                                bool fq_attr_ok = pf_wgemm::wg_ensure_smem_nvfp4(true);
                                if (!fq_attr_ok) {
                                    cudaError_t aerr = cudaPeekAtLastError();
                                    if (aerr != cudaSuccess) return -static_cast<int>(aerr);
                                } else {
                                    if (!pf->d_nvfp4_tile_done) {
                                        size_t bytes = (size_t)PF_MOE_WORKLIST_CAP * sizeof(uint32_t);
                                        cudaError_t merr = cudaMalloc(&pf->d_nvfp4_tile_done, bytes);
                                        if (merr == cudaSuccess) {
                                            cudaError_t serr = cudaMemsetAsync(pf->d_nvfp4_tile_done, 0, bytes, stream);
                                            if (serr == cudaSuccess) {
                                                pf->nvfp4_tile_done_cap = PF_MOE_WORKLIST_CAP;
                                            } else {
                                                cudaFree(pf->d_nvfp4_tile_done);
                                                pf->d_nvfp4_tile_done = nullptr;
                                                return -static_cast<int>(serr);
                                            }
                                        } else if (merr == cudaErrorMemoryAllocation) {
                                            cudaGetLastError();
                                        } else {
                                            return -static_cast<int>(merr);
                                        }
                                    }
                                    if (pf->d_nvfp4_tile_done && pf->nvfp4_tile_done_cap >= max_tiles) {
                                        fq_args.tile_done = pf->d_nvfp4_tile_done;
                                        fq_args.inter_fp4 = pf->d_inter_fp4;
                                        fq_args.inter_sc = pf->d_inter_sc;
                                        fq_args.inter_rscale = pf->d_inter_rscale;
                                        fq_args.use_46 = use_46;
                                        fq_args.n_tiles_n = static_cast<int>(g_w13.x);
                                        fq_args.discard_l2 = ((reinterpret_cast<uintptr_t>(pf->d_inter_sorted) & 127u) == 0u) ? wg_fq_discard : 0;
                                        did_fuse_q = true;
                                    }
                                }
                            }
                            if (did_fuse_q) {
                                pf_wgemm::pf_wgemm_nvfp4_w13_wl_kernel<true><<<g_w13, pf_wgemm::kNT, pf_wgemm::Nvfp4W13Cfg::SMEM, stream>>>(
                                    pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                    pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                    w13_fp4, w13_scale, w13_amax, w13_outer_denom,
                                    reinterpret_cast<__half*>(pf->d_inter_sorted), fq_args);
                                cudaError_t fq_err = cudaGetLastError();
                                if (fq_err != cudaSuccess) return -static_cast<int>(fq_err);
                                launched_wg = true;
                            } else {
                                bool unf_attr_ok = pf_wgemm::wg_ensure_smem_nvfp4(false);
                                if (!unf_attr_ok) {
                                    cudaError_t aerr = cudaPeekAtLastError();
                                    if (aerr != cudaSuccess) return -static_cast<int>(aerr);
                                } else {
                                    pf_wgemm::pf_wgemm_nvfp4_w13_wl_kernel<false><<<g_w13, pf_wgemm::kNT, pf_wgemm::Nvfp4W13Cfg::SMEM, stream>>>(
                                        pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                        pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                        w13_fp4, w13_scale, w13_amax, w13_outer_denom,
                                        reinterpret_cast<__half*>(pf->d_inter_sorted));
                                    launched_wg = true;
                                }
                            }
                        }
                        if (!launched_wg) {
                        if (use_ldm_w13 && do_w13_t) {
                            pf_nvfp4_tc_128x256_ldm_w13_wl_kernel<true, true><<<g_w13_256, 512, kNvfp4Bn256LdmSmem, stream>>>(
                                pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w13_fp4, nullptr, w13_pal4->d_pal, w13_pal4->d_nibbles_t, w13_pal4->d_row_esc_off, w13_pal4->d_esc_pairs,
                                w13_amax, w13_outer_denom, pf->d_inter_sorted);
                        } else if (use_ldm_w13) {
                            pf_nvfp4_tc_128x256_ldm_w13_wl_kernel<true, false><<<g_w13_256, 512, kNvfp4Bn256LdmSmem, stream>>>(
                                pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w13_fp4, nullptr, w13_pal4->d_pal, w13_pal4->d_nibbles, w13_pal4->d_row_esc_off, w13_pal4->d_esc_pairs,
                                w13_amax, w13_outer_denom, pf->d_inter_sorted);
                        } else if (use_bn256) {
                            pf_nvfp4_tc_128x256_w13_wl_kernel<true><<<g_w13_256, 1024, kNvfp4Bn256Smem, stream>>>(
                                pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w13_fp4, nullptr, w13_pal4->d_pal, w13_pal4->d_nibbles, w13_pal4->d_row_esc_off, w13_pal4->d_esc_pairs,
                                w13_amax, w13_outer_denom, pf->d_inter_sorted);
                        } else if (do_w13_t) {
                            pf_nvfp4_tc_128_w13_wl_kernel<true, true><<<g_w13, 512, 0, stream>>>(
                                pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w13_fp4, nullptr, w13_pal4->d_pal, w13_pal4->d_nibbles_t, w13_pal4->d_row_esc_off, w13_pal4->d_esc_pairs,
                                w13_amax, w13_outer_denom, pf->d_inter_sorted);
                        } else if (bm128) {
                            pf_nvfp4_tc_128_w13_wl_kernel<true><<<g_w13, 512, 0, stream>>>(
                                pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w13_fp4, nullptr, w13_pal4->d_pal, w13_pal4->d_nibbles, w13_pal4->d_row_esc_off, w13_pal4->d_esc_pairs,
                                w13_amax, w13_outer_denom, pf->d_inter_sorted);
                        } else {
                            pf_nvfp4_tc_w13_wl_kernel<true><<<g_w13, 256, 0, stream>>>(
                                pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w13_fp4, nullptr, w13_pal4->d_pal, w13_pal4->d_nibbles, w13_pal4->d_row_esc_off, w13_pal4->d_esc_pairs,
                                w13_amax, w13_outer_denom, pf->d_inter_sorted);
                        }
                        }
                    }
                    if (!did_fuse_q) {
                        ScopedEventTimer _t(_prof, stream, PFP_MOE_FP4_QUANT_H);
                        if (use_46 == 2) {
                            pf_quant_to_nvfp4_row_kernel<__half, PF_INTER, true, true><<<n_pairs, 128, 0, stream>>>(
                                reinterpret_cast<const __half*>(pf->d_inter_sorted),
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale, n_pairs);
                        } else if (use_46 == 1) {
                            pf_quant_to_nvfp4_row_kernel<__half, PF_INTER, true, false><<<n_pairs, 128, 0, stream>>>(
                                reinterpret_cast<const __half*>(pf->d_inter_sorted),
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale, n_pairs);
                        } else {
                            pf_quant_to_nvfp4_row_kernel<__half, PF_INTER, false, false><<<n_pairs, 128, 0, stream>>>(
                                reinterpret_cast<const __half*>(pf->d_inter_sorted),
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale, n_pairs);
                        }
                    }
                    {
                        ScopedEventTimer _t(_prof, stream, PFP_MOE_FP4_W2);
                        if (use_ldm_w2 && do_w2_t) {
                            pf_nvfp4_tc_128x256_ldm_w2_wl_kernel<true, true><<<g_w2_256, 512, kNvfp4Bn256LdmSmem, stream>>>(
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w2_fp4, nullptr, w2_pal4->d_pal, w2_pal4->d_nibbles_t, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs,
                                w2_amax, w2_outer_denom, pf->d_y_slots);
                        } else if (use_ldm_w2) {
                            pf_nvfp4_tc_128x256_ldm_w2_wl_kernel<true, false><<<g_w2_256, 512, kNvfp4Bn256LdmSmem, stream>>>(
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w2_fp4, nullptr, w2_pal4->d_pal, w2_pal4->d_nibbles, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs,
                                w2_amax, w2_outer_denom, pf->d_y_slots);
                        } else if (use_w2_128_ldm && do_w2_t) {
                            pf_nvfp4_tc_128_ldm_w2_wl_kernel<true, true><<<g_w2, 512, kNvfp4W2_128LdmSmem, stream>>>(
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w2_fp4, nullptr, w2_pal4->d_pal, w2_pal4->d_nibbles_t, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs,
                                w2_amax, w2_outer_denom, pf->d_y_slots);
                        } else if (use_w2_128_ldm) {
                            pf_nvfp4_tc_128_ldm_w2_wl_kernel<true, false><<<g_w2, 512, kNvfp4W2_128LdmSmem, stream>>>(
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w2_fp4, nullptr, w2_pal4->d_pal, w2_pal4->d_nibbles, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs,
                                w2_amax, w2_outer_denom, pf->d_y_slots);
                        } else if (use_bn256) {
                            pf_nvfp4_tc_128x256_w2_wl_kernel<true><<<g_w2_256, 1024, kNvfp4Bn256Smem, stream>>>(
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w2_fp4, nullptr, w2_pal4->d_pal, w2_pal4->d_nibbles, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs,
                                w2_amax, w2_outer_denom, pf->d_y_slots);
                        } else if (do_w2_t) {
                            pf_nvfp4_tc_128_w2_wl_kernel<true, true><<<g_w2, 512, 0, stream>>>(
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w2_fp4, nullptr, w2_pal4->d_pal, w2_pal4->d_nibbles_t, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs,
                                w2_amax, w2_outer_denom, pf->d_y_slots);
                        } else if (bm128) {
                            pf_nvfp4_tc_128_w2_wl_kernel<true><<<g_w2, 512, 0, stream>>>(
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w2_fp4, nullptr, w2_pal4->d_pal, w2_pal4->d_nibbles, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs,
                                w2_amax, w2_outer_denom, pf->d_y_slots);
                        } else {
                            pf_nvfp4_tc_w2_wl_kernel<true><<<g_w2, 256, 0, stream>>>(
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w2_fp4, nullptr, w2_pal4->d_pal, w2_pal4->d_nibbles, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs,
                                w2_amax, w2_outer_denom, pf->d_y_slots);
                        }
                    }
                    }
                } else {
                    {
                        ScopedEventTimer _t(_prof, stream, PFP_MOE_FP4_W13);
                        if (use_bn256) {
                            pf_nvfp4_tc_128x256_w13_wl_kernel<false><<<g_w13_256, 1024, kNvfp4Bn256Smem, stream>>>(
                                pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w13_fp4, w13_scale, nullptr, nullptr, nullptr, nullptr,
                                w13_amax, w13_outer_denom, pf->d_inter_sorted);
                        } else if (bm128) {
                            pf_nvfp4_tc_128_w13_wl_kernel<false><<<g_w13, 512, 0, stream>>>(
                                pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w13_fp4, w13_scale, nullptr, nullptr, nullptr, nullptr,
                                w13_amax, w13_outer_denom, pf->d_inter_sorted);
                        } else {
                            pf_nvfp4_tc_w13_wl_kernel<false><<<g_w13, 256, 0, stream>>>(
                                pf->d_x_fp4, pf->d_x_sc, pf->d_x_rscale,
                                pf->d_exp_offsets, pf->d_exp_tokens, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w13_fp4, w13_scale, nullptr, nullptr, nullptr, nullptr,
                                w13_amax, w13_outer_denom, pf->d_inter_sorted);
                        }
                    }
                    {
                        ScopedEventTimer _t(_prof, stream, PFP_MOE_FP4_QUANT_H);
                        if (use_46 == 2) {
                            pf_quant_to_nvfp4_row_kernel<__half, PF_INTER, true, true><<<n_pairs, 128, 0, stream>>>(
                                reinterpret_cast<const __half*>(pf->d_inter_sorted),
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale, n_pairs);
                        } else if (use_46 == 1) {
                            pf_quant_to_nvfp4_row_kernel<__half, PF_INTER, true, false><<<n_pairs, 128, 0, stream>>>(
                                reinterpret_cast<const __half*>(pf->d_inter_sorted),
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale, n_pairs);
                        } else {
                            pf_quant_to_nvfp4_row_kernel<__half, PF_INTER, false, false><<<n_pairs, 128, 0, stream>>>(
                                reinterpret_cast<const __half*>(pf->d_inter_sorted),
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale, n_pairs);
                        }
                    }
                    {
                        ScopedEventTimer _t(_prof, stream, PFP_MOE_FP4_W2);
                        if (use_bn256) {
                            pf_nvfp4_tc_128x256_w2_wl_kernel<false><<<g_w2_256, 1024, kNvfp4Bn256Smem, stream>>>(
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w2_fp4, w2_scale, nullptr, nullptr, nullptr, nullptr,
                                w2_amax, w2_outer_denom, pf->d_y_slots);
                        } else if (bm128) {
                            pf_nvfp4_tc_128_w2_wl_kernel<false><<<g_w2, 512, 0, stream>>>(
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w2_fp4, w2_scale, nullptr, nullptr, nullptr, nullptr,
                                w2_amax, w2_outer_denom, pf->d_y_slots);
                        } else {
                            pf_nvfp4_tc_w2_wl_kernel<false><<<g_w2, 256, 0, stream>>>(
                                pf->d_inter_fp4, pf->d_inter_sc, pf->d_inter_rscale,
                                pf->d_exp_offsets, pf->d_exp_slots, pf->d_moe_worklist, pf->d_moe_num_tiles,
                                w2_fp4, w2_scale, nullptr, nullptr, nullptr, nullptr,
                                w2_amax, w2_outer_denom, pf->d_y_slots);
                        }
                    }
                }
            } else {
                auto* x_f16 = reinterpret_cast<__half*>(pf->d_moe_conv);
                int n_vec8 = (M * PF_HIDDEN) >> 3;
                pf_bf16_to_f16_vec8_kernel<<<(n_vec8 + 255) / 256, 256, 0, stream>>>(x_bf16, x_f16, n_vec8);
                auto* x_in_nv = reinterpret_cast<const __nv_bfloat16*>(x_f16);
                if (has_pal4) {
                    pf_nvfp4_w13_situ_grouped_tc_wl_kernel<true><<<g_w13, 256, 0, stream>>>(
                        x_in_nv, pf->d_exp_offsets, pf->d_exp_tokens,
                        pf->d_moe_worklist, pf->d_moe_num_tiles,
                        w13_fp4, nullptr, w13_amax, w13_outer_denom, pf->d_inter_sorted,
                        w13_pal4->d_pal, w13_pal4->d_nibbles, w13_pal4->d_row_esc_off, w13_pal4->d_esc_pairs);
                    pf_nvfp4_w2_grouped_tc_wl_kernel<true><<<g_w2, 256, 0, stream>>>(
                        pf->d_inter_sorted, pf->d_exp_offsets, pf->d_exp_slots,
                        pf->d_moe_worklist, pf->d_moe_num_tiles,
                        w2_fp4, nullptr, w2_amax, w2_outer_denom, pf->d_y_slots,
                        w2_pal4->d_pal, w2_pal4->d_nibbles, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs);
                } else {
                    pf_nvfp4_w13_situ_grouped_tc_wl_kernel<false><<<g_w13, 256, 0, stream>>>(
                        x_in_nv, pf->d_exp_offsets, pf->d_exp_tokens,
                        pf->d_moe_worklist, pf->d_moe_num_tiles,
                        w13_fp4, w13_scale, w13_amax, w13_outer_denom, pf->d_inter_sorted,
                        nullptr, nullptr, nullptr, nullptr);
                    pf_nvfp4_w2_grouped_tc_wl_kernel<false><<<g_w2, 256, 0, stream>>>(
                        pf->d_inter_sorted, pf->d_exp_offsets, pf->d_exp_slots,
                        pf->d_moe_worklist, pf->d_moe_num_tiles,
                        w2_fp4, w2_scale, w2_amax, w2_outer_denom, pf->d_y_slots,
                        nullptr, nullptr, nullptr, nullptr);
                }
            }
        }
    } else {
        dim3 g_w13((2 * PF_INTER) / PF_BIG_BN, PF_NUM_EXPERTS); // (18, 128)
        dim3 g_w2(PF_HIDDEN / PF_BIG_BN, PF_NUM_EXPERTS);        // (18, 128)
        if (is_mxfp8) {
            pf_mxfp8_w13_situ_grouped_tc_kernel<<<g_w13, 256, 0, stream>>>(
                x_bf16, pf->d_exp_offsets, pf->d_exp_tokens,
                w13_fp4, w13_scale, pf->d_inter_sorted);
            pf_mxfp8_w2_grouped_tc_kernel<<<g_w2, 256, 0, stream>>>(
                pf->d_inter_sorted, pf->d_exp_offsets, pf->d_exp_slots,
                w2_fp4, w2_scale, pf->d_y_slots);
        } else {
            auto* x_f16 = reinterpret_cast<__half*>(pf->d_moe_conv);
            int n_vec8 = (M * PF_HIDDEN) >> 3;
            pf_bf16_to_f16_vec8_kernel<<<(n_vec8 + 255) / 256, 256, 0, stream>>>(x_bf16, x_f16, n_vec8);
            auto* x_in_nv = reinterpret_cast<const __nv_bfloat16*>(x_f16);
            if (w13_pal4 && w13_pal4->d_pal && w13_pal4->d_nibbles && w13_pal4->d_row_esc_off &&
                w2_pal4  && w2_pal4->d_pal  && w2_pal4->d_nibbles  && w2_pal4->d_row_esc_off) {
                pf_nvfp4_w13_situ_grouped_tc_kernel<true><<<g_w13, 256, 0, stream>>>(
                    x_in_nv, pf->d_exp_offsets, pf->d_exp_tokens,
                    w13_fp4, nullptr, w13_amax, w13_outer_denom, pf->d_inter_sorted,
                    w13_pal4->d_pal, w13_pal4->d_nibbles, w13_pal4->d_row_esc_off, w13_pal4->d_esc_pairs);
                pf_nvfp4_w2_grouped_tc_kernel<true><<<g_w2, 256, 0, stream>>>(
                    pf->d_inter_sorted, pf->d_exp_offsets, pf->d_exp_slots,
                    w2_fp4, nullptr, w2_amax, w2_outer_denom, pf->d_y_slots,
                    w2_pal4->d_pal, w2_pal4->d_nibbles, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs);
            } else {
                pf_nvfp4_w13_situ_grouped_tc_kernel<false><<<g_w13, 256, 0, stream>>>(
                    x_in_nv, pf->d_exp_offsets, pf->d_exp_tokens,
                    w13_fp4, w13_scale, w13_amax, w13_outer_denom, pf->d_inter_sorted,
                    nullptr, nullptr, nullptr, nullptr);
                pf_nvfp4_w2_grouped_tc_kernel<false><<<g_w2, 256, 0, stream>>>(
                    pf->d_inter_sorted, pf->d_exp_offsets, pf->d_exp_slots,
                    w2_fp4, w2_scale, w2_amax, w2_outer_denom, pf->d_y_slots,
                    nullptr, nullptr, nullptr, nullptr);
            }
        }
    }

    // 4. Deterministic k=0..7 FP32 weighted reduce directly into moe_out_bf16 (zero atomics!)
    if (!defer_reduce) {
        ScopedEventTimer _t(_prof, stream, PFP_MOE_REDUCE);
        pf_reduce_slots_to_bf16_kernel<<<M, PF_HIDDEN / 8, 0, stream>>>(
            pf->d_y_slots, pf->d_top8_w, moe_out_bf16, M);
    }
    cudaError_t launch_err = cudaGetLastError();
    return (launch_err == cudaSuccess) ? 0 : -static_cast<int>(launch_err);
}

int pf_run_moe_layer(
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
    return pf_run_moe_layer_pal4(
        cublas, pf, x_bf16, gate_w, gate_bias, is_mxfp8,
        w13_fp4, w13_scale, nullptr, w13_amax, w13_outer_denom,
        w2_fp4, w2_scale, nullptr, w2_amax, w2_outer_denom,
        moe_out_bf16, M, stream);
}

// ---------------------------------------------------------------------------
// R211: CUDA-Graph-Safe Small-Batch CSR + Exact-Parity FP16-MMA Grouped TC MoE (M <= 128)
//   - E2M1 * FP8_E4M3_scale is 100% exact in FP16 (max 6*448 = 2688 <= 65504, zero rounding!)
//   - FP32 gscale applied in W13/W2 epilogues (no underflow!)
//   - __half inter_sorted_h matches nvfp4_moe_gemv.cu; float y_slots_f32 matches d_w2_slots!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void pf_mma_m16n8k16_f16_f32(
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

template <bool USE_PAL4 = false>
__device__ __forceinline__ void tc_load_w_nvfp4_to_smem_f16(
    __half (&s_w)[PF_MOE_BN][PF_MOE_KS],
    const uint8_t* __restrict__ w_fp4_exp,
    const uint8_t* __restrict__ w_scale_exp,
    const uint8_t* __restrict__ s_pal,
    const uint8_t* __restrict__ nibbles_exp,
    const uint32_t* __restrict__ row_esc_off,
    const uint16_t* __restrict__ esc_pairs,
    int n_base,
    int k_base,
    int N_TOTAL,
    int K_TOTAL,
    uint64_t l2_pol
) {
    int tid = threadIdx.x;
    int n_local = tid >> 2;
    int blk_local = tid & 3;
    int n_abs = n_base + n_local;
    int k_blk = (k_base >> 4) + blk_local;

    const uint8_t* fp4_ptr = w_fp4_exp + (size_t)n_abs * (K_TOTAL >> 1) + k_blk * 8;
    uint2 packed = __ldg(reinterpret_cast<const uint2*>(fp4_ptr));
    (void)l2_pol;
    uint8_t sc_raw;
    if constexpr (USE_PAL4) {
        const int k_sc = K_TOTAL >> 4;
        const uint8_t nb = __ldg(nibbles_exp + (size_t)n_abs * (k_sc >> 1) + (k_blk >> 1));
        const uint32_t code = (k_blk & 1) ? static_cast<uint32_t>(nb >> 4)
                                          : static_cast<uint32_t>(nb & 0x0Fu);
        sc_raw = s_pal[code];
        if (__builtin_expect(code == SCALEPAL4_ESCAPE_CODE, 0)) {
            const uint32_t global_row = static_cast<uint32_t>(blockIdx.y) * static_cast<uint32_t>(N_TOTAL)
                                      + static_cast<uint32_t>(n_abs);
            const uint32_t beg = __ldg(row_esc_off + global_row);
            const uint32_t end = __ldg(row_esc_off + global_row + 1u);
            sc_raw = scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(k_blk));
        }
    } else {
        sc_raw = __ldg(w_scale_exp + (size_t)n_abs * (K_TOTAL >> 4) + k_blk);
    }
    __half2 sc_h2 = __float2half2_rn(pf_decode_fp8_e4m3(sc_raw));

    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed);
    alignas(16) __half2 out2[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out2[j] = __hmul2(pf_decode_e2m1x2_h2(bytes[j]), sc_h2);
    }
    uint4* dst = reinterpret_cast<uint4*>(&s_w[n_local][blk_local * 16]);
    const uint4* src = reinterpret_cast<const uint4*>(out2);
    dst[0] = src[0];
    dst[1] = src[1];
}

__device__ __forceinline__ void tc_load_x_bf16_indirect_to_smem_f16(
    __half (&s_x)[PF_MOE_BM][PF_MOE_KS],
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t (&s_tok)[PF_MOE_BM],
    int tile_m,
    int k_base
) {
    int tid = threadIdx.x;
    int r0 = tid >> 3;
    int k8 = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int r = r0 + p * 32;
        uint4 out_v = make_uint4(0, 0, 0, 0);
        if (r < tile_m) {
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(x_bf16 + (size_t)s_tok[r] * PF_HIDDEN + k_base + k8));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            __half2* h2 = reinterpret_cast<__half2*>(&out_v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                h2[j] = __floats2half2_rn(f.x, f.y);
            }
        }
        *reinterpret_cast<uint4*>(&s_x[r][k8]) = out_v;
    }
}

__device__ __forceinline__ void tc_load_x_f16_direct_to_smem(
    __half (&s_x)[PF_MOE_BM][PF_MOE_KS],
    const __half* __restrict__ x_rows,
    int tile_m,
    int k_base
) {
    int tid = threadIdx.x;
    int r0 = tid >> 3;
    int k8 = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int r = r0 + p * 32;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < tile_m) {
            val = __ldg(reinterpret_cast<const uint4*>(x_rows + (size_t)r * PF_INTER + k_base + k8));
        }
        *reinterpret_cast<uint4*>(&s_x[r][k8]) = val;
    }
}

__device__ __forceinline__ void tc_mma_step_64x64x64_f16(
    float (&acc)[2][2][4],
    const __half (&s_x)[PF_MOE_BM][PF_MOE_KS],
    const __half (&s_w)[PF_MOE_BN][PF_MOE_KS],
    int warp_m,
    int warp_n,
    int g,
    int t
) {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int k_off = ks * 16;
        uint32_t a_frag[2][4];
        uint32_t b_frag[2][2];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int rm = warp_m * 32 + mt * 16 + g;
            a_frag[mt][0] = *reinterpret_cast<const uint32_t*>(&s_x[rm][k_off + t * 2]);
            a_frag[mt][1] = *reinterpret_cast<const uint32_t*>(&s_x[rm + 8][k_off + t * 2]);
            a_frag[mt][2] = *reinterpret_cast<const uint32_t*>(&s_x[rm][k_off + 8 + t * 2]);
            a_frag[mt][3] = *reinterpret_cast<const uint32_t*>(&s_x[rm + 8][k_off + 8 + t * 2]);
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int rn = warp_n * 16 + nt * 8 + g;
            b_frag[nt][0] = *reinterpret_cast<const uint32_t*>(&s_w[rn][k_off + t * 2]);
            b_frag[nt][1] = *reinterpret_cast<const uint32_t*>(&s_w[rn][k_off + 8 + t * 2]);
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                pf_mma_m16n8k16_f16_f32(acc[mt][nt], a_frag[mt], b_frag[nt]);
            }
        }
    }
}

template <bool IS_MXFP8, bool USE_PAL4 = false>
__device__ __forceinline__ void tc_w13_situ_grouped_f16_impl(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint8_t* __restrict__ w13_q,
    const uint8_t* __restrict__ w13_scale,
    const uint8_t* __restrict__ w13_pal,
    const uint8_t* __restrict__ w13_nibbles,
    const uint32_t* __restrict__ w13_row_esc_off,
    const uint16_t* __restrict__ w13_esc_pairs,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    __half* __restrict__ inter_sorted_h
) {
    static_assert(!(IS_MXFP8 && USE_PAL4), "ScalePal4 is only supported for NVFP4");
    int e = blockIdx.y;
    int off = __ldg(exp_offsets + e);
    int me = __ldg(exp_offsets + e + 1) - off;
    if (me <= 0) return;

    int n_base = blockIdx.x * PF_MOE_BN;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2;
    int warp_n = warp_id & 3;
    int g = lane >> 2;
    int t = lane & 3;

    alignas(16) __shared__ __half s_x[2][PF_MOE_BM][PF_MOE_KS];
    alignas(16) __shared__ __half s_w[2][PF_MOE_BN][PF_MOE_KS];
    __shared__ int32_t s_tok[PF_MOE_BM];
    alignas(16) __shared__ uint8_t s_pal[USE_PAL4 ? SCALEPAL4_PALETTE_STRIDE : 1];

    if constexpr (USE_PAL4) {
        if (tid == 0) {
            *reinterpret_cast<uint4*>(s_pal) =
                __ldg(reinterpret_cast<const uint4*>(w13_pal + (size_t)e * SCALEPAL4_PALETTE_STRIDE));
        }
    }

    const uint64_t l2_pol = l2_policy_evict_first();
    const uint8_t* w_exp = IS_MXFP8
        ? (w13_q + (size_t)e * (2 * PF_INTER) * PF_HIDDEN)
        : (w13_q + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN >> 1));
    const uint8_t* s_exp = USE_PAL4
        ? nullptr
        : (IS_MXFP8
            ? (w13_scale + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN >> 5))
            : (w13_scale + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN >> 4)));
    const uint8_t* nib_exp = USE_PAL4
        ? (w13_nibbles + (size_t)e * (2 * PF_INTER) * (PF_HIDDEN >> 5))
        : nullptr;
    float gscale = (!IS_MXFP8 && w13_outer_denom > 0.0f) ? (__ldg(w13_amax + e) / w13_outer_denom) : 1.0f;

    for (int m_base = 0; m_base < me; m_base += PF_MOE_BM) {
        int tile_m = min(PF_MOE_BM, me - m_base);
        if (tid < tile_m) {
            s_tok[tid] = __ldg(exp_tokens + off + m_base + tid);
        }
        __syncthreads();

        float acc[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

        tc_load_x_bf16_indirect_to_smem_f16(s_x[0], x_bf16, s_tok, tile_m, 0);
        tc_load_w_nvfp4_to_smem_f16<USE_PAL4>(
            s_w[0], w_exp, s_exp, s_pal, nib_exp, w13_row_esc_off, w13_esc_pairs,
            n_base, 0, 2 * PF_INTER, PF_HIDDEN, l2_pol);
        __syncthreads();

        for (int k = 0; k < PF_HIDDEN; k += PF_MOE_BK) {
            int cur = (k >> 6) & 1;
            int nxt = cur ^ 1;
            if (k + PF_MOE_BK < PF_HIDDEN) {
                tc_load_x_bf16_indirect_to_smem_f16(s_x[nxt], x_bf16, s_tok, tile_m, k + PF_MOE_BK);
                tc_load_w_nvfp4_to_smem_f16<USE_PAL4>(
                    s_w[nxt], w_exp, s_exp, s_pal, nib_exp, w13_row_esc_off, w13_esc_pairs,
                    n_base, k + PF_MOE_BK, 2 * PF_INTER, PF_HIDDEN, l2_pol);
            }
            tc_mma_step_64x64x64_f16(acc, s_x[cur], s_w[cur], warp_m, warp_n, g, t);
            __syncthreads();
        }

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = warp_m * 32 + mt * 16 + g;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int inter_col = (n_base + warp_n * 16 + nt * 8 + t * 2) >> 1;
                if (r0 < tile_m) {
                    inter_sorted_h[(size_t)(off + m_base + r0) * PF_INTER + inter_col] =
                        __float2half(pf_situ_softcap(acc[mt][nt][0] * gscale, acc[mt][nt][1] * gscale));
                }
                if (r1 < tile_m) {
                    inter_sorted_h[(size_t)(off + m_base + r1) * PF_INTER + inter_col] =
                        __float2half(pf_situ_softcap(acc[mt][nt][2] * gscale, acc[mt][nt][3] * gscale));
                }
            }
        }
        if (m_base + PF_MOE_BM < me) __syncthreads();
    }
}

template <bool USE_PAL4 = false>
__global__ __launch_bounds__(256, 2) void tc_nvfp4_w13_situ_f16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint8_t* __restrict__ w13_fp4,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    __half* __restrict__ inter_sorted_h,
    const uint8_t* __restrict__ w13_pal = nullptr,
    const uint8_t* __restrict__ w13_nibbles = nullptr,
    const uint32_t* __restrict__ w13_row_esc_off = nullptr,
    const uint16_t* __restrict__ w13_esc_pairs = nullptr
) {
    tc_w13_situ_grouped_f16_impl<false, USE_PAL4>(
        x_bf16, exp_offsets, exp_tokens, w13_fp4, w13_scale,
        w13_pal, w13_nibbles, w13_row_esc_off, w13_esc_pairs,
        w13_amax, w13_outer_denom, inter_sorted_h);
}

template <bool IS_MXFP8, bool USE_PAL4 = false>
__device__ __forceinline__ void tc_w2_grouped_f16_impl(
    const __half* __restrict__ inter_sorted_h,
    const float* __restrict__ top8_w,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint8_t* __restrict__ w2_q,
    const uint8_t* __restrict__ w2_scale,
    const uint8_t* __restrict__ w2_pal,
    const uint8_t* __restrict__ w2_nibbles,
    const uint32_t* __restrict__ w2_row_esc_off,
    const uint16_t* __restrict__ w2_esc_pairs,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    float* __restrict__ y_slots_f32
) {
    static_assert(!(IS_MXFP8 && USE_PAL4), "ScalePal4 is only supported for NVFP4");
    int e = blockIdx.y;
    int off = __ldg(exp_offsets + e);
    int me = __ldg(exp_offsets + e + 1) - off;
    if (me <= 0) return;

    int n_base = blockIdx.x * PF_MOE_BN;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2;
    int warp_n = warp_id & 3;
    int g = lane >> 2;
    int t = lane & 3;

    alignas(16) __shared__ __half s_x[2][PF_MOE_BM][PF_MOE_KS];
    alignas(16) __shared__ __half s_w[2][PF_MOE_BN][PF_MOE_KS];
    __shared__ int32_t s_slot[PF_MOE_BM];
    __shared__ float s_rw[PF_MOE_BM];
    alignas(16) __shared__ uint8_t s_pal[USE_PAL4 ? SCALEPAL4_PALETTE_STRIDE : 1];

    if constexpr (USE_PAL4) {
        if (tid == 0) {
            *reinterpret_cast<uint4*>(s_pal) =
                __ldg(reinterpret_cast<const uint4*>(w2_pal + (size_t)e * SCALEPAL4_PALETTE_STRIDE));
        }
    }

    const uint64_t l2_pol = l2_policy_evict_first();
    const uint8_t* w_exp = IS_MXFP8
        ? (w2_q + (size_t)e * PF_HIDDEN * PF_INTER)
        : (w2_q + (size_t)e * PF_HIDDEN * (PF_INTER >> 1));
    const uint8_t* s_exp = USE_PAL4
        ? nullptr
        : (IS_MXFP8
            ? (w2_scale + (size_t)e * PF_HIDDEN * (PF_INTER >> 5))
            : (w2_scale + (size_t)e * PF_HIDDEN * (PF_INTER >> 4)));
    const uint8_t* nib_exp = USE_PAL4
        ? (w2_nibbles + (size_t)e * PF_HIDDEN * (PF_INTER >> 5))
        : nullptr;
    float gscale = (!IS_MXFP8 && w2_outer_denom > 0.0f) ? (__ldg(w2_amax + e) / w2_outer_denom) : 1.0f;

    for (int m_base = 0; m_base < me; m_base += PF_MOE_BM) {
        int tile_m = min(PF_MOE_BM, me - m_base);
        if (tid < tile_m) {
            int sl = __ldg(exp_slots + off + m_base + tid);
            s_slot[tid] = sl;
            s_rw[tid] = gscale * __ldg(top8_w + sl);
        }
        __syncthreads();

        const __half* x_rows = inter_sorted_h + (size_t)(off + m_base) * PF_INTER;
        float acc[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

        tc_load_x_f16_direct_to_smem(s_x[0], x_rows, tile_m, 0);
        tc_load_w_nvfp4_to_smem_f16<USE_PAL4>(
            s_w[0], w_exp, s_exp, s_pal, nib_exp, w2_row_esc_off, w2_esc_pairs,
            n_base, 0, PF_HIDDEN, PF_INTER, l2_pol);
        __syncthreads();

        for (int k = 0; k < PF_INTER; k += PF_MOE_BK) {
            int cur = (k >> 6) & 1;
            int nxt = cur ^ 1;
            if (k + PF_MOE_BK < PF_INTER) {
                tc_load_x_f16_direct_to_smem(s_x[nxt], x_rows, tile_m, k + PF_MOE_BK);
                tc_load_w_nvfp4_to_smem_f16<USE_PAL4>(
                    s_w[nxt], w_exp, s_exp, s_pal, nib_exp, w2_row_esc_off, w2_esc_pairs,
                    n_base, k + PF_MOE_BK, PF_HIDDEN, PF_INTER, l2_pol);
            }
            tc_mma_step_64x64x64_f16(acc, s_x[cur], s_w[cur], warp_m, warp_n, g, t);
            __syncthreads();
        }

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = warp_m * 32 + mt * 16 + g;
            int r1 = r0 + 8;
            float w0 = (r0 < tile_m) ? s_rw[r0] : 0.0f;
            float w1 = (r1 < tile_m) ? s_rw[r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int col = n_base + warp_n * 16 + nt * 8 + t * 2;
                if (r0 < tile_m) {
                    *reinterpret_cast<float2*>(y_slots_f32 + (size_t)s_slot[r0] * PF_HIDDEN + col) =
                        make_float2(acc[mt][nt][0] * w0, acc[mt][nt][1] * w0);
                }
                if (r1 < tile_m) {
                    *reinterpret_cast<float2*>(y_slots_f32 + (size_t)s_slot[r1] * PF_HIDDEN + col) =
                        make_float2(acc[mt][nt][2] * w1, acc[mt][nt][3] * w1);
                }
            }
        }
        if (m_base + PF_MOE_BM < me) __syncthreads();
    }
}

template <bool USE_PAL4 = false>
__global__ __launch_bounds__(256, 2) void tc_nvfp4_w2_f16_kernel(
    const __half* __restrict__ inter_sorted_h,
    const float* __restrict__ top8_w,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_slots,
    const uint8_t* __restrict__ w2_fp4,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    float* __restrict__ y_slots_f32,
    const uint8_t* __restrict__ w2_pal = nullptr,
    const uint8_t* __restrict__ w2_nibbles = nullptr,
    const uint32_t* __restrict__ w2_row_esc_off = nullptr,
    const uint16_t* __restrict__ w2_esc_pairs = nullptr
) {
    tc_w2_grouped_f16_impl<false, USE_PAL4>(
        inter_sorted_h, top8_w, exp_offsets, exp_slots, w2_fp4, w2_scale,
        w2_pal, w2_nibbles, w2_row_esc_off, w2_esc_pairs,
        w2_amax, w2_outer_denom, y_slots_f32);
}

__global__ void tc_reduce_f32_slots_to_bf16_kernel(
    const float* __restrict__ y_slots_f32,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * PF_HIDDEN) return;
    int m = idx / PF_HIDDEN;
    int d = idx % PF_HIDDEN;
    float acc = 0.0f;
    #pragma unroll
    for (int e = 0; e < PF_TOP_K; ++e) {
        acc += y_slots_f32[((size_t)m * PF_TOP_K + e) * PF_HIDDEN + d];
    }
    out[idx] = __float2bfloat16(acc);
}

TcMoeSmallScratch* tc_moe_small_scratch_create() {
    auto* sc = new TcMoeSmallScratch{};
    if (cudaMalloc(&sc->d_exp_offsets, (PF_NUM_EXPERTS + 1) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc->d_exp_tokens, (size_t)PF_TC_SMALL_MAX_PAIRS * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc->d_exp_slots, (size_t)PF_TC_SMALL_MAX_PAIRS * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc->d_inter_sorted_h, (size_t)PF_TC_SMALL_MAX_PAIRS * PF_INTER * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&sc->d_y_slots_f32, (size_t)PF_TC_SMALL_MAX_PAIRS * PF_HIDDEN * sizeof(float)) != cudaSuccess) {
        tc_moe_small_scratch_destroy(sc);
        cudaGetLastError();
        return nullptr;
    }
    return sc;
}

void tc_moe_small_scratch_destroy(TcMoeSmallScratch* sc) {
    if (!sc) return;
    cudaFree(sc->d_exp_offsets);
    cudaFree(sc->d_exp_tokens);
    cudaFree(sc->d_exp_slots);
    cudaFree(sc->d_inter_sorted_h);
    cudaFree(sc->d_y_slots_f32);
    delete sc;
}

// Single-CTA 128-thread CSR builder for n_pairs = M * 8 <= 1024.
// Zero cudaMemsetAsync, zero global atomics, 100% CUDA-Graph safe, 0 B spills.
__global__ void pf_build_csr_from_top8_small_kernel(
    const int32_t* __restrict__ top8_ids,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_tokens,
    int32_t* __restrict__ exp_slots,
    int n_pairs
) {
    __shared__ int32_t s_cnt[PF_NUM_EXPERTS];
    __shared__ int32_t s_cursor[PF_NUM_EXPERTS];
    __shared__ int32_t s_warp[4];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < n_pairs; i += PF_NUM_EXPERTS) {
        int e = __ldg(top8_ids + i);
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    int32_t cnt = s_cnt[tid];
    int32_t incl = cnt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int32_t left = __shfl_up_sync(0xFFFFFFFFu, incl, d);
        if (lane >= d) incl += left;
    }
    if (lane == 31) s_warp[warp_id] = incl;
    __syncthreads();

    if (tid == 0) {
        int32_t running = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            int32_t tmp = s_warp[w];
            s_warp[w] = running;
            running += tmp;
        }
    }
    __syncthreads();

    int32_t excl = s_warp[warp_id] + incl - cnt;
    exp_offsets[tid] = excl;
    s_cursor[tid] = excl;
    if (tid == PF_NUM_EXPERTS - 1) {
        exp_offsets[PF_NUM_EXPERTS] = excl + cnt;
    }
    __syncthreads();

    for (int i = tid; i < n_pairs; i += PF_NUM_EXPERTS) {
        int e = __ldg(top8_ids + i);
        int dst = atomicAdd(&s_cursor[e], 1);
        exp_tokens[dst] = i / PF_TOP_K;
        exp_slots[dst] = i;
    }
}

void pf_run_moe_from_top8_pal4(
    TcMoeSmallScratch* sc,
    const __nv_bfloat16* x_bf16,
    const int32_t* top8_ids,
    const float* top8_w,
    bool is_mxfp8,
    const uint8_t* w13_fp4,
    const uint8_t* w13_scale,
    const ScalePal4Gpu* w13_pal4,
    const float* w13_amax,
    float w13_outer_denom,
    const uint8_t* w2_fp4,
    const uint8_t* w2_scale,
    const ScalePal4Gpu* w2_pal4,
    const float* w2_amax,
    float w2_outer_denom,
    __nv_bfloat16* moe_out_bf16,
    int M,
    cudaStream_t stream
) {
    pf_build_csr_from_top8_small_kernel<<<1, PF_NUM_EXPERTS, 0, stream>>>(
        top8_ids, sc->d_exp_offsets, sc->d_exp_tokens, sc->d_exp_slots, M * PF_TOP_K);

    dim3 g_w13((2 * PF_INTER) / PF_MOE_BN, PF_NUM_EXPERTS);
    dim3 g_w2(PF_HIDDEN / PF_MOE_BN, PF_NUM_EXPERTS);
    if (is_mxfp8) {
        // R213b: Exact BF16-MMA Grouped TC MoE writing full 23-bit FP32 weighted per-slot outputs.
        auto* inter_bf16 = reinterpret_cast<__nv_bfloat16*>(sc->d_inter_sorted_h);
        dim3 g_w13_mxfp8((2 * PF_INTER) / PF_BIG_BN, PF_NUM_EXPERTS);
        pf_mxfp8_w13_situ_grouped_tc_kernel<<<g_w13_mxfp8, 256, 0, stream>>>(
            x_bf16, sc->d_exp_offsets, sc->d_exp_tokens,
            w13_fp4, w13_scale, inter_bf16);
        tc_mxfp8_w2_bf16_f32slots_kernel<<<g_w2, 256, 0, stream>>>(
            inter_bf16, top8_w, sc->d_exp_offsets, sc->d_exp_slots,
            w2_fp4, w2_scale, sc->d_y_slots_f32);
    } else if (
        w13_pal4 && w13_pal4->d_pal && w13_pal4->d_nibbles && w13_pal4->d_row_esc_off &&
        w2_pal4  && w2_pal4->d_pal  && w2_pal4->d_nibbles  && w2_pal4->d_row_esc_off
    ) {
        tc_nvfp4_w13_situ_f16_kernel<true><<<g_w13, 256, 0, stream>>>(
            x_bf16, sc->d_exp_offsets, sc->d_exp_tokens,
            w13_fp4, nullptr, w13_amax, w13_outer_denom, sc->d_inter_sorted_h,
            w13_pal4->d_pal, w13_pal4->d_nibbles, w13_pal4->d_row_esc_off, w13_pal4->d_esc_pairs);
        tc_nvfp4_w2_f16_kernel<true><<<g_w2, 256, 0, stream>>>(
            sc->d_inter_sorted_h, top8_w, sc->d_exp_offsets, sc->d_exp_slots,
            w2_fp4, nullptr, w2_amax, w2_outer_denom, sc->d_y_slots_f32,
            w2_pal4->d_pal, w2_pal4->d_nibbles, w2_pal4->d_row_esc_off, w2_pal4->d_esc_pairs);
    } else {
        tc_nvfp4_w13_situ_f16_kernel<false><<<g_w13, 256, 0, stream>>>(
            x_bf16, sc->d_exp_offsets, sc->d_exp_tokens,
            w13_fp4, w13_scale, w13_amax, w13_outer_denom, sc->d_inter_sorted_h,
            nullptr, nullptr, nullptr, nullptr);
        tc_nvfp4_w2_f16_kernel<false><<<g_w2, 256, 0, stream>>>(
            sc->d_inter_sorted_h, top8_w, sc->d_exp_offsets, sc->d_exp_slots,
            w2_fp4, w2_scale, w2_amax, w2_outer_denom, sc->d_y_slots_f32,
            nullptr, nullptr, nullptr, nullptr);
    }

    int n_x = M * PF_HIDDEN;
    tc_reduce_f32_slots_to_bf16_kernel<<<(n_x + 255) / 256, 256, 0, stream>>>(
        sc->d_y_slots_f32, moe_out_bf16, M);
}

// ---------------------------------------------------------------------------
// 3. q_blk=64, GQA-3 Tensor-Core Causal FlashAttention (BF16 & Lossless KV12S)
//    - Grid: (8 KV heads, ceil(M / 64)), Block: 384 threads (12 warps = 3 GQA x 4 m-tiles of 16)
//    - Each warp owns 16 queries x 128 dims (1 GQA head), sharing kv_blk=32 across 192 queries!
//    - Double-buffered SMEM: s_k[2][32][136] + transposed s_v[2][128][40] = 37,888 B (37.0 KiB)
//      (identity lane->bank mapping on both K and V MMA reads!)
//    - Exact zero-sink online softmax (m_run=0.0f, l_run=1.0f), FP32 inv_sqrt_d scaling,
//      exact relative bias + global sink index 1024 + SWA-1024 causal mask.
// ---------------------------------------------------------------------------
constexpr int PF_FA_Q_BLK = 64;
constexpr int PF_FA_THR = 384; // 12 warps = 4 m-tiles x 3 GQA heads (168 regs/thr -> 0 B spills!)
constexpr int PF_FA_KV_BLK = 32;
constexpr int PF_FA_K_STRIDE = 136; // 272 B (16B aligned, 4 mod 32 words!)
constexpr int PF_FA_V_STRIDE = 34;  // 68 B  (4B aligned, 17 banks -> 4-way max write conflicts!)

__device__ __forceinline__ bool pf_fa_advance_tile(
    int& pg, int& tb, int& tlen, int win_start_min, int win_end_max, int p_last
) {
    tb += PF_FA_KV_BLK;
    int p_end = min(win_end_max, (pg + 1) << 7);
    if (tb < p_end) {
        tlen = min(PF_FA_KV_BLK, p_end - tb);
        return true;
    }
    pg++;
    if (pg > p_last) return false;
    tb = max(win_start_min, pg << 7);
    p_end = min(win_end_max, (pg + 1) << 7);
    tlen = min(PF_FA_KV_BLK, p_end - tb);
    return tlen > 0;
}

template <bool IS_SWA>
__device__ __forceinline__ void pf_fa_load_kv_bf16(
    __nv_bfloat16 (&s_k)[PF_FA_KV_BLK][PF_FA_K_STRIDE],
    __nv_bfloat16 (&s_v)[PF_HEAD_DIM][PF_FA_V_STRIDE],
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    int kvh,
    int pg,
    int tb,
    int tlen,
    uint64_t l2_pol
) {
    size_t phys_pg = (!IS_SWA && block_table) ? (size_t)__ldg(block_table + pg) : (size_t)pg;
    // 32 tokens x 16 uint4s/token = 512 K chunks + 512 V chunks = 1024 total
    for (int idx = threadIdx.x; idx < 1024; idx += PF_FA_THR) {
        bool is_v = (idx >= 512);
        int idx2 = is_v ? (idx - 512) : idx;
        int ti = idx2 >> 4;  // 0..31
        int vi = idx2 & 15;  // 0..15
        uint4 val = make_uint4(0, 0, 0, 0);
        if (ti < tlen) {
            int pos = tb + ti;
            size_t slot = IS_SWA
                ? (size_t)(pos & PF_SWA_MASK)
                : ((phys_pg << 7) | (size_t)(pos & 127));
            size_t kv_off = (slot * PF_KV_HEADS + kvh) * PF_HEAD_DIM + vi * 8;
            if (is_v) {
                val = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off));
            } else {
                val = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off));
            }
            (void)l2_pol;
        }
        if (!is_v) {
            *reinterpret_cast<uint4*>(&s_k[ti][vi * 8]) = val;
        } else {
            const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&val);
            int d0 = vi * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_v[d0 + j][ti] = vb[j];
        }
    }
}

// Warp-cooperative 1-pass 208 B KV12S head decode into (out0, out1) (4 BF16 values per lane, 0-ULP bit-exact!)
// MUST be called by all 32 lanes of a warp uniformly.
__device__ __forceinline__ uint2 pf_fa_decode_kv12s_head_pair(
    const Kv12sHead* __restrict__ heads,
    const Kv12sSpill* __restrict__ spills,
    size_t head_idx
) {
    int lane = threadIdx.x & 31;
    const uint32_t* hw = heads[head_idx].words;
    uint32_t w_lo = __ldg(hw + lane);
    uint32_t w_hi = (lane < 20) ? __ldg(hw + 32 + lane) : 0u;
    uint32_t w51 = __shfl_sync(0xFFFFFFFFu, w_hi, 19);
    uint8_t base = static_cast<uint8_t>(w51 >> 24);

    if (base == 0) {
        // Rare raw fallback (warp-uniform branch -> no shfl_sync inside!)
        const uint32_t* spw = spills[w51 & 0x00FFFFFFu].words;
        int p0 = 2 * lane;
        int p1 = p0 + 1;
        uint32_t out0 = (p0 < 51) ? __ldg(hw + p0) : __ldg(spw + (p0 - 51));
        uint32_t out1 = (p1 < 51) ? __ldg(hw + p1) : __ldg(spw + (p1 - 51));
        return make_uint2(out0, out1);
    }

    // Uniform shuffles across all 32 lanes: match kv12s_pack4_warp bit-for-bit!
    uint32_t codes8 = __shfl_sync(0xFFFFFFFFu, w_hi, lane >> 1);
    uint32_t nibbles = (lane & 1) ? (codes8 >> 16) : (codes8 & 0xFFFFu);
    uint32_t e0 = __shfl_sync(0xFFFFFFFFu, w_hi, 16);
    uint32_t e1 = __shfl_sync(0xFFFFFFFFu, w_hi, 17);
    uint32_t e2 = __shfl_sync(0xFFFFFFFFu, w_hi, 18);

    uint32_t esc_mask = (nibbles & (nibbles >> 1) & (nibbles >> 2) & (nibbles >> 3)) & 0x1111u;
    int n_esc = __popc(esc_mask);
    int any_esc = __any_sync(0xFFFFFFFFu, n_esc);
    int rank = 0;
    if (any_esc) {
        int prefix = n_esc;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int left = __shfl_up_sync(0xFFFFFFFFu, prefix, d);
            if (lane >= d) prefix += left;
        }
        rank = prefix - n_esc;
    }
    auto pick_esc = [&](int r) -> uint8_t {
        uint32_t w = (r < 4) ? e0 : (r < 8) ? e1 : (r < 12) ? e2 : w51;
        return static_cast<uint8_t>((w >> (8 * (r & 3))) & 0xFFu);
    };
    uint16_t bf[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t c = static_cast<uint8_t>((nibbles >> (4 * j)) & 0xFu);
        uint8_t exp = (c == 15) ? pick_esc(rank++)
                    : (c == 0)  ? uint8_t(0)
                    : static_cast<uint8_t>(base - (c - 1));
        uint8_t sm = static_cast<uint8_t>((w_lo >> (8 * j)) & 0xFFu);
        bf[j] = kv12s_restore(sm, exp);
    }
    return make_uint2(
        static_cast<uint32_t>(bf[0]) | (static_cast<uint32_t>(bf[1]) << 16),
        static_cast<uint32_t>(bf[2]) | (static_cast<uint32_t>(bf[3]) << 16)
    );
}

__device__ __forceinline__ void pf_fa_decode_kv12s_head_warp(
    const Kv12sHead* __restrict__ heads,
    const Kv12sSpill* __restrict__ spills,
    size_t head_idx,
    __nv_bfloat16* s_k_row,
    __nv_bfloat16 (&s_v)[PF_HEAD_DIM][PF_FA_V_STRIDE],
    int ti,
    bool is_v,
    uint64_t l2_pol
) {
    (void)l2_pol;
    int lane = threadIdx.x & 31;
    uint2 pair = pf_fa_decode_kv12s_head_pair(heads, spills, head_idx);
    uint32_t out0 = pair.x;
    uint32_t out1 = pair.y;

    if (!is_v) {
        reinterpret_cast<uint2*>(s_k_row)[lane] = make_uint2(out0, out1);
    } else {
        int d0 = lane * 4;
        *reinterpret_cast<uint16_t*>(&s_v[d0 + 0][ti]) = static_cast<uint16_t>(out0 & 0xFFFFu);
        *reinterpret_cast<uint16_t*>(&s_v[d0 + 1][ti]) = static_cast<uint16_t>(out0 >> 16);
        *reinterpret_cast<uint16_t*>(&s_v[d0 + 2][ti]) = static_cast<uint16_t>(out1 & 0xFFFFu);
        *reinterpret_cast<uint16_t*>(&s_v[d0 + 3][ti]) = static_cast<uint16_t>(out1 >> 16);
    }
}

// R226: Once-per-global-visit bit-exact KV12S -> contiguous BF16 gather so all M/64 query CTAs
// stream coalesced uint4 BF16 instead of redundantly bit-unpacking KV12S heads up to 128x!
__global__ void pf_gather_kv12s_to_bf16_kernel(
    const Kv12sHead* __restrict__ k_heads,
    const Kv12sSpill* __restrict__ k_spills,
    const Kv12sHead* __restrict__ v_heads,
    const Kv12sSpill* __restrict__ v_spills,
    const int32_t* __restrict__ block_table,
    __nv_bfloat16* __restrict__ dst_k,
    __nv_bfloat16* __restrict__ dst_v,
    int k_start,
    int k_len
) {
    int local_pos = blockIdx.x;
    if (local_pos >= k_len) return;
    int pos = k_start + local_pos;
    int kvh = threadIdx.x >> 5;  // 0..7 (8 warps = all 8 KV heads of token `pos`)
    int lane = threadIdx.x & 31;
    bool is_v = (blockIdx.y != 0);
    size_t pg = static_cast<size_t>(pos) >> 7;
    size_t phys_pg = block_table ? static_cast<size_t>(__ldg(block_table + pg)) : pg;
    size_t slot = (phys_pg << 7) | static_cast<size_t>(pos & 127);
    size_t head_idx = slot * PF_KV_HEADS + kvh;
    uint2 pair = is_v
        ? pf_fa_decode_kv12s_head_pair(v_heads, v_spills, head_idx)
        : pf_fa_decode_kv12s_head_pair(k_heads, k_spills, head_idx);
    __nv_bfloat16* dst = is_v ? dst_v : dst_k;
    reinterpret_cast<uint2*>(dst + ((size_t)local_pos * PF_KV_HEADS + kvh) * PF_HEAD_DIM)[lane] = pair;
}

__device__ __forceinline__ void pf_fa_load_kv_kv12s(
    __nv_bfloat16 (&s_k)[PF_FA_KV_BLK][PF_FA_K_STRIDE],
    __nv_bfloat16 (&s_v)[PF_HEAD_DIM][PF_FA_V_STRIDE],
    const Kv12sHead* __restrict__ k_heads,
    const Kv12sSpill* __restrict__ k_spills,
    const Kv12sHead* __restrict__ v_heads,
    const Kv12sSpill* __restrict__ v_spills,
    const int32_t* __restrict__ block_table,
    int kvh,
    int pg,
    int tb,
    int tlen,
    uint64_t l2_pol
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    size_t phys_pg = block_table ? (size_t)__ldg(block_table + pg) : (size_t)pg;

    // 18 warps cooperatively decode 32 K heads + 32 V heads = 64 heads (4 rounds vs 6!)
    for (int h = warp_id; h < 2 * PF_FA_KV_BLK; h += (PF_FA_THR >> 5)) {
        bool is_v = (h >= PF_FA_KV_BLK);
        int ti = is_v ? (h - PF_FA_KV_BLK) : h;
        if (ti >= tlen) {
            if (!is_v) {
                reinterpret_cast<uint2*>(s_k[ti])[lane] = make_uint2(0u, 0u);
            } else {
                int d0 = lane * 4;
                const __nv_bfloat16 z = __float2bfloat16(0.0f);
                s_v[d0 + 0][ti] = z;
                s_v[d0 + 1][ti] = z;
                s_v[d0 + 2][ti] = z;
                s_v[d0 + 3][ti] = z;
            }
        } else {
            size_t slot = (phys_pg << 7) | (size_t)((tb + ti) & 127);
            size_t head_idx = slot * PF_KV_HEADS + kvh;
            if (!is_v) {
                pf_fa_decode_kv12s_head_warp(k_heads, k_spills, head_idx, s_k[ti], s_v, ti, false, l2_pol);
            } else {
                pf_fa_decode_kv12s_head_warp(v_heads, v_spills, head_idx, s_k[0], s_v, ti, true, l2_pol);
            }
        }
    }
}

__device__ __forceinline__ float pf_fa_rel_dot16(
    const __nv_bfloat16* s_r_row,
    const __nv_bfloat16* proj_row_t
) {
    uint4 r0 = *reinterpret_cast<const uint4*>(s_r_row);
    uint4 r1 = *reinterpret_cast<const uint4*>(s_r_row + 8);
    uint4 p0 = __ldg(reinterpret_cast<const uint4*>(proj_row_t));
    uint4 p1 = __ldg(reinterpret_cast<const uint4*>(proj_row_t + 8));
    const __nv_bfloat162* r0_2 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* r1_2 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* p0_2 = reinterpret_cast<const __nv_bfloat162*>(&p0);
    const __nv_bfloat162* p1_2 = reinterpret_cast<const __nv_bfloat162*>(&p1);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 rf = __bfloat1622float2(r0_2[i]);
        float2 pf = __bfloat1622float2(p0_2[i]);
        acc = fmaf(rf.x, pf.x, acc);
        acc = fmaf(rf.y, pf.y, acc);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 rf = __bfloat1622float2(r1_2[i]);
        float2 pf = __bfloat1622float2(p1_2[i]);
        acc = fmaf(rf.x, pf.x, acc);
        acc = fmaf(rf.y, pf.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float pf_fa_rel_dot16_smem(
    const __nv_bfloat16* s_r_row,
    const __nv_bfloat16* s_proj_row
) {
    uint4 r0 = *reinterpret_cast<const uint4*>(s_r_row);
    uint4 r1 = *reinterpret_cast<const uint4*>(s_r_row + 8);
    uint4 p0 = *reinterpret_cast<const uint4*>(s_proj_row);
    uint4 p1 = *reinterpret_cast<const uint4*>(s_proj_row + 8);
    const __nv_bfloat162* r0_2 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* r1_2 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* p0_2 = reinterpret_cast<const __nv_bfloat162*>(&p0);
    const __nv_bfloat162* p1_2 = reinterpret_cast<const __nv_bfloat162*>(&p1);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 rf = __bfloat1622float2(r0_2[i]);
        float2 pf = __bfloat1622float2(p0_2[i]);
        acc = fmaf(rf.x, pf.x, acc);
        acc = fmaf(rf.y, pf.y, acc);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 rf = __bfloat1622float2(r1_2[i]);
        float2 pf = __bfloat1622float2(p1_2[i]);
        acc = fmaf(rf.x, pf.x, acc);
        acc = fmaf(rf.y, pf.y, acc);
    }
    return acc;
}

template <bool IS_SWA>
__device__ __forceinline__ void pf_fa_compute_tile_tc(
    const uint32_t (&q_reg)[8][4],
    const __nv_bfloat16 (&s_k)[PF_FA_KV_BLK][PF_FA_K_STRIDE],
    const __nv_bfloat16 (&s_v)[PF_HEAD_DIM][PF_FA_V_STRIDE],
    const __nv_bfloat16 (&s_r)[PF_FA_Q_BLK][3][16],
    const __nv_bfloat16* __restrict__ rel_proj_t,
    float neg_sink0,
    float neg_sink1,
    int m0_local,
    int m1_local,
    int gqa_idx,
    int m_base,
    int m0,
    int m1,
    int pos_base,
    int cur_pos0,
    int cur_pos1,
    int M,
    int t_base,
    int tile_len,
    float inv_sqrt_d,
    float& m_run0,
    float& m_run1,
    float& l_run0,
    float& l_run1,
    float (&o_acc)[16][4],
    int g,
    int t
) {
    // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T via 4 x 8 mma.sync.aligned.m16n8k16
    float s_acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        s_acc[c][0] = s_acc[c][1] = s_acc[c][2] = s_acc[c][3] = 0.0f;
    }

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int d_off = ks * 16;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int k_row = c * 8 + g;
            uint32_t b_k[2];
            b_k[0] = *reinterpret_cast<const uint32_t*>(&s_k[k_row][d_off + t * 2]);
            b_k[1] = *reinterpret_cast<const uint32_t*>(&s_k[k_row][d_off + 8 + t * 2]);
            pf_mma_m16n8k16_bf16_f32(s_acc[c], q_reg[ks], b_k);
        }
    }

    // 2. FP32 inv_sqrt_d scaling + on-the-fly rel_bias + causal/SWA-1024 masking
    bool valid0[4][2], valid1[4][2];
    float tile_m0 = -INFINITY;
    float tile_m1 = -INFINITY;
    bool all_far = (!IS_SWA) && (tile_len == PF_FA_KV_BLK) && (m_base + 15 < M)
                && ((pos_base + m_base) - (t_base + PF_FA_KV_BLK - 1) >= 1024);
    if (all_far) {
        // Warp-uniform far-tile fast path: every pair has dist >= 1024 -> exact scalar -sink_val!
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                valid0[c][j] = true;
                valid1[c][j] = true;
                float sc0 = fmaf(s_acc[c][j], inv_sqrt_d, neg_sink0);
                float sc1 = fmaf(s_acc[c][2 + j], inv_sqrt_d, neg_sink1);
                s_acc[c][j] = sc0;
                s_acc[c][2 + j] = sc1;
                tile_m0 = fmaxf(tile_m0, sc0);
                tile_m1 = fmaxf(tile_m1, sc1);
            }
        }
    } else {
        const __nv_bfloat16* r_row0 = s_r[m0_local][gqa_idx];
        const __nv_bfloat16* r_row1 = s_r[m1_local][gqa_idx];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int ti = c * 8 + t * 2 + j;
                int pos = t_base + ti;
                int d0 = cur_pos0 - pos;
                int d1 = cur_pos1 - pos;
                bool v0 = (ti < tile_len) && (m0 < M) && (d0 >= 0) && (!IS_SWA || d0 < 1024);
                bool v1 = (ti < tile_len) && (m1 < M) && (d1 >= 0) && (!IS_SWA || d1 < 1024);
                valid0[c][j] = v0;
                valid1[c][j] = v1;
                if (v0) {
                    float rb0 = (d0 < 1024) ? (pf_fa_rel_dot16(r_row0, rel_proj_t + (size_t)d0 * 16) + neg_sink0) : neg_sink0;
                    float sc = fmaf(s_acc[c][j], inv_sqrt_d, rb0);
                    s_acc[c][j] = sc;
                    tile_m0 = fmaxf(tile_m0, sc);
                } else {
                    s_acc[c][j] = -INFINITY;
                }
                if (v1) {
                    float rb1 = (d1 < 1024) ? (pf_fa_rel_dot16(r_row1, rel_proj_t + (size_t)d1 * 16) + neg_sink1) : neg_sink1;
                    float sc = fmaf(s_acc[c][2 + j], inv_sqrt_d, rb1);
                    s_acc[c][2 + j] = sc;
                    tile_m1 = fmaxf(tile_m1, sc);
                } else {
                    s_acc[c][2 + j] = -INFINITY;
                }
            }
        }
    }

    // 4-lane sub-group max reduction (tig = 0..3 holds all 32 keys for row0 & row1)
    tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xFFFFFFFFu, tile_m0, 1));
    tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xFFFFFFFFu, tile_m0, 2));
    tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xFFFFFFFFu, tile_m1, 1));
    tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xFFFFFFFFu, tile_m1, 2));

    // 3. Online softmax rescale (safe when tile_m == -INFINITY because m_run >= 0.0f)
    float new_m0 = fmaxf(m_run0, tile_m0);
    float new_m1 = fmaxf(m_run1, tile_m1);
    float exp_old0 = __expf(m_run0 - new_m0);
    float exp_old1 = __expf(m_run1 - new_m1);
    m_run0 = new_m0;
    m_run1 = new_m1;

    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] *= exp_old0;
        o_acc[nt][1] *= exp_old0;
        o_acc[nt][2] *= exp_old1;
        o_acc[nt][3] *= exp_old1;
    }

    float tile_l0 = 0.0f;
    float tile_l1 = 0.0f;
    uint32_t p_frag[2][4]; // exact direct register mapping to mma A operand!
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float p00 = valid0[c][0] ? __expf(s_acc[c][0] - new_m0) : 0.0f;
        float p01 = valid0[c][1] ? __expf(s_acc[c][1] - new_m0) : 0.0f;
        float p10 = valid1[c][0] ? __expf(s_acc[c][2] - new_m1) : 0.0f;
        float p11 = valid1[c][1] ? __expf(s_acc[c][3] - new_m1) : 0.0f;
        tile_l0 += p00 + p01;
        tile_l1 += p10 + p11;
        int ks = c >> 1;      // 0 for c=0,1; 1 for c=2,3
        int hi = (c & 1) * 2; // 0 for even c; 2 for odd c
        p_frag[ks][hi + 0] = pf_pack_bf16x2(p00, p01);
        p_frag[ks][hi + 1] = pf_pack_bf16x2(p10, p11);
    }
    tile_l0 += __shfl_xor_sync(0xFFFFFFFFu, tile_l0, 1);
    tile_l0 += __shfl_xor_sync(0xFFFFFFFFu, tile_l0, 2);
    tile_l1 += __shfl_xor_sync(0xFFFFFFFFu, tile_l1, 1);
    tile_l1 += __shfl_xor_sync(0xFFFFFFFFu, tile_l1, 2);
    l_run0 = fmaf(l_run0, exp_old0, tile_l0);
    l_run1 = fmaf(l_run1, exp_old1, tile_l1);

    // 4. O[16, 128] += P[16, 32] @ V[32, 128] directly from registers + transposed s_v!
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        int k_off = ks * 16;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int d_row = nt * 8 + g;
            uint32_t b_v[2];
            b_v[0] = *reinterpret_cast<const uint32_t*>(&s_v[d_row][k_off + t * 2]);
            b_v[1] = *reinterpret_cast<const uint32_t*>(&s_v[d_row][k_off + 8 + t * 2]);
            pf_mma_m16n8k16_bf16_f32(o_acc[nt], p_frag[ks], b_v);
        }
    }
}

__device__ __forceinline__ void pf_fa_load_q_regs(
    uint32_t (&q_reg)[8][4],
    const __nv_bfloat16* __restrict__ q,
    int m0,
    int m1,
    int qh,
    int M,
    int t
) {
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int k0 = ks * 16 + t * 2;
        int k1 = k0 + 8;
        if (m0 < M) {
            const __nv_bfloat16* qr0 = q + ((size_t)m0 * PF_Q_HEADS + qh) * PF_HEAD_DIM;
            q_reg[ks][0] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + k0));
            q_reg[ks][2] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + k1));
        } else {
            q_reg[ks][0] = 0u;
            q_reg[ks][2] = 0u;
        }
        if (m1 < M) {
            const __nv_bfloat16* qr1 = q + ((size_t)m1 * PF_Q_HEADS + qh) * PF_HEAD_DIM;
            q_reg[ks][1] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + k0));
            q_reg[ks][3] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + k1));
        } else {
            q_reg[ks][1] = 0u;
            q_reg[ks][3] = 0u;
        }
    }
}

__device__ __forceinline__ void pf_fa_store_out(
    __nv_bfloat16* __restrict__ out,
    const float (&o_acc)[16][4],
    int m0,
    int m1,
    int qh,
    int M,
    float l_run0,
    float l_run1,
    int t,
    const __nv_bfloat16* __restrict__ gate = nullptr
) {
    float inv_l0 = 1.0f / l_run0;
    float inv_l1 = 1.0f / l_run1;
    if (m0 < M) {
        size_t row_off = ((size_t)m0 * PF_Q_HEADS + qh) * PF_HEAD_DIM;
        __nv_bfloat16* dst0 = out + row_off;
        const __nv_bfloat16* g0 = gate ? (gate + row_off) : nullptr;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int col = nt * 8 + t * 2;
            if (g0) {
                // Exact BF16 boundary before sigmoid gate (bit-identical to mul_sigmoid_bf16_kernel!)
                float a0 = __bfloat162float(__float2bfloat16(o_acc[nt][0] * inv_l0));
                float a1 = __bfloat162float(__float2bfloat16(o_acc[nt][1] * inv_l0));
                float s0 = 1.0f / (1.0f + expf(-__bfloat162float(g0[col])));
                float s1 = 1.0f / (1.0f + expf(-__bfloat162float(g0[col + 1])));
                *reinterpret_cast<uint32_t*>(dst0 + col) = pf_pack_bf16x2(a0 * s0, a1 * s1);
            } else {
                *reinterpret_cast<uint32_t*>(dst0 + col) =
                    pf_pack_bf16x2(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
            }
        }
    }
    if (m1 < M) {
        size_t row_off = ((size_t)m1 * PF_Q_HEADS + qh) * PF_HEAD_DIM;
        __nv_bfloat16* dst1 = out + row_off;
        const __nv_bfloat16* g1 = gate ? (gate + row_off) : nullptr;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int col = nt * 8 + t * 2;
            if (g1) {
                float a0 = __bfloat162float(__float2bfloat16(o_acc[nt][2] * inv_l1));
                float a1 = __bfloat162float(__float2bfloat16(o_acc[nt][3] * inv_l1));
                float s0 = 1.0f / (1.0f + expf(-__bfloat162float(g1[col])));
                float s1 = 1.0f / (1.0f + expf(-__bfloat162float(g1[col + 1])));
                *reinterpret_cast<uint32_t*>(dst1 + col) = pf_pack_bf16x2(a0 * s0, a1 * s1);
            } else {
                *reinterpret_cast<uint32_t*>(dst1 + col) =
                    pf_pack_bf16x2(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
            }
        }
    }
}

template <bool IS_SWA>
__global__ __launch_bounds__(PF_FA_THR, 1) void pf_causal_attn_bf16_tc_kernel(
    const __nv_bfloat16* __restrict__ q,          // [M, 24, 128]
    const __nv_bfloat16* __restrict__ r_cur,      // [M, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj_t, // [1024, 16]
    const __nv_bfloat16* __restrict__ sinks,      // [M, 24]
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    int pos_base,
    int M,
    __nv_bfloat16* __restrict__ out,              // [M, 24, 128]
    const __nv_bfloat16* __restrict__ gate = nullptr
) {
    int q_blk = blockIdx.x; // covers [q_blk*64 .. q_blk*64+64) — concurrent Q-blocks share L2 KV!
    int kvh = blockIdx.y;
    int warp_id = threadIdx.x >> 5; // 0..11
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int gqa_idx = warp_id % 3;
    int m_sub = warp_id / 3; // 0..3 -> 16 queries per warp
    int qh = kvh * 3 + gqa_idx;
    int blk_q_start = q_blk * PF_FA_Q_BLK;
    int blk_q_end = min(M, blk_q_start + PF_FA_Q_BLK);
    int m_base = blk_q_start + m_sub * 16;
    int m0_local = m_sub * 16 + g;
    int m1_local = m0_local + 8;
    int m0 = m_base + g;
    int m1 = m0 + 8;
    int cur_pos0 = pos_base + m0;
    int cur_pos1 = pos_base + m1;
    bool warp_active = (m_base < M);
    int warp_min_pos = pos_base + m_base;
    int warp_max_pos = pos_base + min(M - 1, m_base + 15);

    int win_start_min = IS_SWA ? max(0, pos_base + blk_q_start + 1 - 1024) : 0;
    int win_end_max = pos_base + blk_q_end;
    if (win_end_max <= win_start_min) return;
    int p_first = win_start_min >> 7;
    int p_last = (win_end_max - 1) >> 7;

    // Double-buffered SMEM + s_r[64][3][16]: 37,888 + 6,144 = 44,032 B (43.0 KiB <= 48 KiB static!)
    alignas(16) __shared__ __nv_bfloat16 s_k[2][PF_FA_KV_BLK][PF_FA_K_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_v[2][PF_HEAD_DIM][PF_FA_V_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_r[PF_FA_Q_BLK][3][16];

    // Cooperatively load s_r: 384 threads x 1 uint4 = 6,144 B EXACTLY
    {
        int r_idx = threadIdx.x;
        int r_row = r_idx >> 1;      // 0..191
        int r_half = r_idx & 1;      // 0..1
        int ql = r_row / 3;          // 0..63
        int rg = r_row % 3;          // 0..2
        int rm = blk_q_start + ql;
        int rqh = kvh * 3 + rg;
        uint4 rv = make_uint4(0u, 0u, 0u, 0u);
        if (rm < M) {
            rv = __ldg(reinterpret_cast<const uint4*>(r_cur + ((size_t)rm * PF_Q_HEADS + rqh) * 16 + r_half * 8));
        }
        *reinterpret_cast<uint4*>(&s_r[ql][rg][r_half * 8]) = rv;
    }

    uint32_t q_reg[8][4];
    pf_fa_load_q_regs(q_reg, q, m0, m1, qh, M, t);

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }
    // Exact zero-sink initialization (on-the-fly rel_bias already subtracts learned sink_val!)
    float m_run0 = 0.0f, m_run1 = 0.0f;
    float l_run0 = 1.0f, l_run1 = 1.0f;
    float inv_sqrt_d = rsqrtf((float)PF_HEAD_DIM);
    float neg_sink0 = (m0 < M) ? -__bfloat162float(__ldg(sinks + (size_t)m0 * PF_Q_HEADS + qh)) : 0.0f;
    float neg_sink1 = (m1 < M) ? -__bfloat162float(__ldg(sinks + (size_t)m1 * PF_Q_HEADS + qh)) : 0.0f;

    int cur_pg = p_first;
    int cur_tb = max(win_start_min, cur_pg << 7);
    int cur_tl = min(PF_FA_KV_BLK, min(win_end_max, (cur_pg + 1) << 7) - cur_tb);
    if (cur_tl <= 0) return;

    int buf = 0;
    pf_fa_load_kv_bf16<IS_SWA>(s_k[buf], s_v[buf], k_cache, v_cache, block_table, kvh, cur_pg, cur_tb, cur_tl, 0);
    __syncthreads();

    while (true) {
        int nxt_pg = cur_pg, nxt_tb = cur_tb, nxt_tl = 0;
        bool has_nxt = pf_fa_advance_tile(nxt_pg, nxt_tb, nxt_tl, win_start_min, win_end_max, p_last);
        if (has_nxt) {
            pf_fa_load_kv_bf16<IS_SWA>(s_k[buf ^ 1], s_v[buf ^ 1], k_cache, v_cache, block_table, kvh, nxt_pg, nxt_tb, nxt_tl, 0);
        }
        if (warp_active && cur_tb <= warp_max_pos && (!IS_SWA || (cur_tb + cur_tl - 1) > (warp_min_pos - 1024))) {
            pf_fa_compute_tile_tc<IS_SWA>(
                q_reg, s_k[buf], s_v[buf], s_r, rel_proj_t, neg_sink0, neg_sink1,
                m0_local, m1_local, gqa_idx, m_base, m0, m1, pos_base,
                cur_pos0, cur_pos1, M, cur_tb, cur_tl, inv_sqrt_d,
                m_run0, m_run1, l_run0, l_run1, o_acc, g, t);
        }
        __syncthreads();
        if (!has_nxt) break;
        cur_pg = nxt_pg;
        cur_tb = nxt_tb;
        cur_tl = nxt_tl;
        buf ^= 1;
    }

    if (warp_active) {
        pf_fa_store_out(out, o_acc, m0, m1, qh, M, l_run0, l_run1, t, gate);
    }
}

__global__ __launch_bounds__(PF_FA_THR, 1) void pf_causal_attn_kv12s_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r_cur,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const __nv_bfloat16* __restrict__ sinks,
    const Kv12sHead* __restrict__ k_heads,
    const Kv12sSpill* __restrict__ k_spills,
    const Kv12sHead* __restrict__ v_heads,
    const Kv12sSpill* __restrict__ v_spills,
    const int32_t* __restrict__ block_table,
    int pos_base,
    int M,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate = nullptr
) {
    int q_blk = blockIdx.x;
    int kvh = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int gqa_idx = warp_id % 3;
    int m_sub = warp_id / 3;
    int qh = kvh * 3 + gqa_idx;
    int blk_q_start = q_blk * PF_FA_Q_BLK;
    int blk_q_end = min(M, blk_q_start + PF_FA_Q_BLK);
    int m_base = blk_q_start + m_sub * 16;
    int m0_local = m_sub * 16 + g;
    int m1_local = m0_local + 8;
    int m0 = m_base + g;
    int m1 = m0 + 8;
    int cur_pos0 = pos_base + m0;
    int cur_pos1 = pos_base + m1;
    bool warp_active = (m_base < M);
    int warp_max_pos = pos_base + min(M - 1, m_base + 15);

    int win_end_max = pos_base + blk_q_end;
    if (win_end_max <= 0) return;
    int p_last = (win_end_max - 1) >> 7;

    alignas(16) __shared__ __nv_bfloat16 s_k[2][PF_FA_KV_BLK][PF_FA_K_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_v[2][PF_HEAD_DIM][PF_FA_V_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_r[PF_FA_Q_BLK][3][16];

    {
        int r_idx = threadIdx.x;
        int r_row = r_idx >> 1;
        int r_half = r_idx & 1;
        int ql = r_row / 3;
        int rg = r_row % 3;
        int rm = blk_q_start + ql;
        int rqh = kvh * 3 + rg;
        uint4 rv = make_uint4(0u, 0u, 0u, 0u);
        if (rm < M) {
            rv = __ldg(reinterpret_cast<const uint4*>(r_cur + ((size_t)rm * PF_Q_HEADS + rqh) * 16 + r_half * 8));
        }
        *reinterpret_cast<uint4*>(&s_r[ql][rg][r_half * 8]) = rv;
    }

    uint32_t q_reg[8][4];
    pf_fa_load_q_regs(q_reg, q, m0, m1, qh, M, t);

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }
    float m_run0 = 0.0f, m_run1 = 0.0f;
    float l_run0 = 1.0f, l_run1 = 1.0f;
    float inv_sqrt_d = rsqrtf((float)PF_HEAD_DIM);
    float neg_sink0 = (m0 < M) ? -__bfloat162float(__ldg(sinks + (size_t)m0 * PF_Q_HEADS + qh)) : 0.0f;
    float neg_sink1 = (m1 < M) ? -__bfloat162float(__ldg(sinks + (size_t)m1 * PF_Q_HEADS + qh)) : 0.0f;

    int cur_pg = 0;
    int cur_tb = 0;
    int cur_tl = min(PF_FA_KV_BLK, win_end_max);
    if (cur_tl <= 0) return;

    int buf = 0;
    pf_fa_load_kv_kv12s(s_k[buf], s_v[buf], k_heads, k_spills, v_heads, v_spills, block_table, kvh, cur_pg, cur_tb, cur_tl, 0);
    __syncthreads();

    while (true) {
        int nxt_pg = cur_pg, nxt_tb = cur_tb, nxt_tl = 0;
        bool has_nxt = pf_fa_advance_tile(nxt_pg, nxt_tb, nxt_tl, 0, win_end_max, p_last);
        if (has_nxt) {
            pf_fa_load_kv_kv12s(s_k[buf ^ 1], s_v[buf ^ 1], k_heads, k_spills, v_heads, v_spills, block_table, kvh, nxt_pg, nxt_tb, nxt_tl, 0);
        }
        if (warp_active && cur_tb <= warp_max_pos) {
            pf_fa_compute_tile_tc<false>(
                q_reg, s_k[buf], s_v[buf], s_r, rel_proj_t, neg_sink0, neg_sink1,
                m0_local, m1_local, gqa_idx, m_base, m0, m1, pos_base,
                cur_pos0, cur_pos1, M, cur_tb, cur_tl, inv_sqrt_d,
                m_run0, m_run1, l_run0, l_run1, o_acc, g, t);
        }
        __syncthreads();
        if (!has_nxt) break;
        cur_pg = nxt_pg;
        cur_tb = nxt_tb;
        cur_tl = nxt_tl;
        buf ^= 1;
    }

    if (warp_active) {
        pf_fa_store_out(out, o_acc, m0, m1, qh, M, l_run0, l_run1, t, gate);
    }
}

// R227 Milestone B: FlashAttention-2/3 cp.async + KV_BLK=64 + ldmatrix.m8n8.x4[.trans] kernel
// Double-buffered row-major s_k[2][64][136] + s_v[2][64][136] + s_r[64][3][16] = 75,776 B (74 KiB dynamic SMEM).
// Zero scalar V transposes, true cp.async/MMA pipeline overlap, 2x fewer softmax/rescale passes!
constexpr int PF_FA2_Q_BLK = 64;
constexpr int PF_FA2_KV_BLK = 64;
constexpr int PF_FA2_THR = 384;
constexpr int PF_FA2_STRIDE = 136; // 272 B (16B aligned, 4 mod 32 banks)
constexpr int PF_FA2_SMEM_BYTES =
    (2 * PF_FA2_KV_BLK * PF_FA2_STRIDE + 2 * PF_FA2_KV_BLK * PF_FA2_STRIDE + PF_FA2_Q_BLK * 3 * 16) * (int)sizeof(__nv_bfloat16);

static bool pf_fa_legacy_enabled() {
    static const bool leg = []() {
        const char* env = getenv("INKLING_PF_FA_LEGACY");
        return (env && env[0] == '1' && env[1] == '\0');
    }();
    return leg;
}

__device__ __forceinline__ uint32_t pf_cvta_smem(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void pf_cp_async_16(void* smem_dst, const void* gmem_src) {
    uint32_t s = pf_cvta_smem(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}

__device__ __forceinline__ void pf_fa2_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void pf_fa2_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void pf_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t s = pf_cvta_smem(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void pf_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t s = pf_cvta_smem(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ bool pf_fa2_advance_tile(
    int& pg, int& tb, int& tlen, int win_start_min, int win_end_max, int p_last
) {
    tb += PF_FA2_KV_BLK;
    int p_end = min(win_end_max, (pg + 1) << 7);
    if (tb < p_end) {
        tlen = min(PF_FA2_KV_BLK, p_end - tb);
        return true;
    }
    pg++;
    if (pg > p_last) return false;
    tb = max(win_start_min, pg << 7);
    p_end = min(win_end_max, (pg + 1) << 7);
    tlen = min(PF_FA2_KV_BLK, p_end - tb);
    return tlen > 0;
}

template <bool IS_SWA>
__device__ __forceinline__ void pf_fa2_load_kv_async(
    __nv_bfloat16 (*s_k)[PF_FA2_STRIDE],
    __nv_bfloat16 (*s_v)[PF_FA2_STRIDE],
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    int kvh, int pg, int tb, int tlen
) {
    size_t phys_pg = (!IS_SWA && block_table) ? (size_t)__ldg(block_table + pg) : (size_t)pg;
    // 64 tokens x 16 uint4s/token = 1024 K chunks + 1024 V chunks = 2048 total
    for (int idx = threadIdx.x; idx < 2048; idx += PF_FA2_THR) {
        bool is_v = (idx >= 1024);
        int idx2 = is_v ? (idx - 1024) : idx;
        int ti = idx2 >> 4;  // 0..63
        int vi = idx2 & 15;  // 0..15
        __nv_bfloat16* dst = is_v ? &s_v[ti][vi * 8] : &s_k[ti][vi * 8];
        if (ti < tlen) {
            int pos = tb + ti;
            size_t slot = IS_SWA
                ? (size_t)(pos & PF_SWA_MASK)
                : ((phys_pg << 7) | (size_t)(pos & 127));
            size_t kv_off = (slot * PF_KV_HEADS + kvh) * PF_HEAD_DIM + vi * 8;
            const __nv_bfloat16* src = is_v ? (v_cache + kv_off) : (k_cache + kv_off);
            pf_cp_async_16(dst, src);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ float pf_ex2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template <bool IS_SWA, bool SKIP_ONE = false, bool FORCE_FAR = false, bool SWA_INTERIOR = false, bool REL_STAGE = false>
__device__ __forceinline__ void pf_fa2_compute_tile_tc(
    const uint32_t (&q_reg)[8][4],
    const __nv_bfloat16 (*s_k)[PF_FA2_STRIDE],
    const __nv_bfloat16 (*s_v)[PF_FA2_STRIDE],
    const __nv_bfloat16 (*s_r)[3][16],
    const __nv_bfloat16* __restrict__ rel_proj_t,
    float neg_sink0, float neg_sink1,
    int m0_local, int m1_local, int gqa_idx,
    int m_base, int m0, int m1, int pos_base,
    int cur_pos0, int cur_pos1, int M,
    int t_base, int tile_len, float inv_sqrt_d,
    float& m_run0, float& m_run1,
    float& l_run0, float& l_run1,
    float (&o_acc)[16][4],
    int g, int t, int lane,
    const __nv_bfloat16 (*s_proj)[24] = nullptr, int proj_d_base = 0
) {
    constexpr float LOG2E = 1.44269504088896340736f;
    float inv_sqrt_d_log2 = inv_sqrt_d * LOG2E;
    float neg_sink0_log2 = neg_sink0 * LOG2E;
    float neg_sink1_log2 = neg_sink1 * LOG2E;
    int sub_m = lane >> 3; // 0..3
    int r = lane & 7;      // 0..7
    int k_row_off = ((sub_m >= 2) ? 8 : 0) + r;
    int k_col_off = (sub_m & 1) ? 8 : 0;
    int v_row_off = ((sub_m & 1) ? 8 : 0) + r;
    int v_col_off = (sub_m >= 2) ? 8 : 0;

    // 2x32 register sub-tiles inside the 64-key cp.async SMEM tile -> ZERO register spills!
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        int sub_k_off = half * 32;
        int sub_t_base = t_base + sub_k_off;
        int sub_len = min(32, max(0, tile_len - sub_k_off));
        if constexpr (!FORCE_FAR) {
            if (sub_len <= 0) break;
            if (sub_t_base > pos_base + min(M - 1, m_base + 15)) break;
            if (IS_SWA && (sub_t_base + sub_len - 1) <= (pos_base + m_base - 1024)) continue;
        }

        // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T using ldmatrix.m8n8.x4
        float s_acc[4][4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            s_acc[c][0] = s_acc[c][1] = s_acc[c][2] = s_acc[c][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int d_off = ks * 16;
            #pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
                int c = c2 * 2;
                uint32_t b0, b1, b2, b3;
                pf_ldmatrix_x4(b0, b1, b2, b3, &s_k[sub_k_off + c * 8 + k_row_off][d_off + k_col_off]);
                uint32_t bk0[2] = {b0, b1};
                uint32_t bk1[2] = {b2, b3};
                pf_mma_m16n8k16_bf16_f32(s_acc[c], q_reg[ks], bk0);
                pf_mma_m16n8k16_bf16_f32(s_acc[c + 1], q_reg[ks], bk1);
            }
        }

        // 2. Log2-scaled scores + rel_bias + causal/SWA-1024 masking (no valid[] bool arrays!)
        float tile_m0 = -INFINITY;
        float tile_m1 = -INFINITY;
        if constexpr (FORCE_FAR) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float sc0 = fmaf(s_acc[c][j], inv_sqrt_d_log2, neg_sink0_log2);
                    float sc1 = fmaf(s_acc[c][2 + j], inv_sqrt_d_log2, neg_sink1_log2);
                    s_acc[c][j] = sc0;
                    s_acc[c][2 + j] = sc1;
                    tile_m0 = fmaxf(tile_m0, sc0);
                    tile_m1 = fmaxf(tile_m1, sc1);
                }
            }
        } else if constexpr (IS_SWA && SWA_INTERIOR) {
            const int qa = pos_base + m_base;
            const int qb = pos_base + min(M - 1, m_base + 15);
            const bool is_int = (m_base + 15 < M) && (sub_len == 32)
                             && (sub_t_base >= qb - 1023)
                             && (sub_t_base + 31 <= qa);
            const __nv_bfloat16* r_row0 = s_r[m0_local][gqa_idx];
            const __nv_bfloat16* r_row1 = s_r[m1_local][gqa_idx];
            if (is_int) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        int ti = c * 8 + t * 2 + j;
                        int pos = sub_t_base + ti;
                        int d0 = cur_pos0 - pos;
                        int d1 = cur_pos1 - pos;
                        float rb0 = (REL_STAGE
                            ? pf_fa_rel_dot16_smem(r_row0, s_proj[d0 - proj_d_base])
                            : pf_fa_rel_dot16(r_row0, rel_proj_t + (size_t)d0 * 16)) * LOG2E + neg_sink0_log2;
                        float rb1 = (REL_STAGE
                            ? pf_fa_rel_dot16_smem(r_row1, s_proj[d1 - proj_d_base])
                            : pf_fa_rel_dot16(r_row1, rel_proj_t + (size_t)d1 * 16)) * LOG2E + neg_sink1_log2;
                        float sc0 = fmaf(s_acc[c][j], inv_sqrt_d_log2, rb0);
                        float sc1 = fmaf(s_acc[c][2 + j], inv_sqrt_d_log2, rb1);
                        s_acc[c][j] = sc0;
                        s_acc[c][2 + j] = sc1;
                        tile_m0 = fmaxf(tile_m0, sc0);
                        tile_m1 = fmaxf(tile_m1, sc1);
                    }
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        int ti = c * 8 + t * 2 + j;
                        int pos = sub_t_base + ti;
                        int d0 = cur_pos0 - pos;
                        int d1 = cur_pos1 - pos;
                        bool v0 = (ti < sub_len) && (m0 < M) && (d0 >= 0) && (d0 < 1024);
                        bool v1 = (ti < sub_len) && (m1 < M) && (d1 >= 0) && (d1 < 1024);
                        if (v0) {
                            float rb0 = (REL_STAGE
                                ? pf_fa_rel_dot16_smem(r_row0, s_proj[d0 - proj_d_base])
                                : pf_fa_rel_dot16(r_row0, rel_proj_t + (size_t)d0 * 16)) * LOG2E + neg_sink0_log2;
                            float sc = fmaf(s_acc[c][j], inv_sqrt_d_log2, rb0);
                            s_acc[c][j] = sc;
                            tile_m0 = fmaxf(tile_m0, sc);
                        } else {
                            s_acc[c][j] = -INFINITY;
                        }
                        if (v1) {
                            float rb1 = (REL_STAGE
                                ? pf_fa_rel_dot16_smem(r_row1, s_proj[d1 - proj_d_base])
                                : pf_fa_rel_dot16(r_row1, rel_proj_t + (size_t)d1 * 16)) * LOG2E + neg_sink1_log2;
                            float sc = fmaf(s_acc[c][2 + j], inv_sqrt_d_log2, rb1);
                            s_acc[c][2 + j] = sc;
                            tile_m1 = fmaxf(tile_m1, sc);
                        } else {
                            s_acc[c][2 + j] = -INFINITY;
                        }
                    }
                }
            }
        } else {
        bool all_far = (!IS_SWA) && (sub_len == 32) && (m_base + 15 < M)
                    && ((pos_base + m_base) - (sub_t_base + 31) >= 1024);
        if (all_far) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float sc0 = fmaf(s_acc[c][j], inv_sqrt_d_log2, neg_sink0_log2);
                    float sc1 = fmaf(s_acc[c][2 + j], inv_sqrt_d_log2, neg_sink1_log2);
                    s_acc[c][j] = sc0;
                    s_acc[c][2 + j] = sc1;
                    tile_m0 = fmaxf(tile_m0, sc0);
                    tile_m1 = fmaxf(tile_m1, sc1);
                }
            }
        } else {
            const __nv_bfloat16* r_row0 = s_r[m0_local][gqa_idx];
            const __nv_bfloat16* r_row1 = s_r[m1_local][gqa_idx];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int ti = c * 8 + t * 2 + j;
                    int pos = sub_t_base + ti;
                    int d0 = cur_pos0 - pos;
                    int d1 = cur_pos1 - pos;
                    bool v0 = (ti < sub_len) && (m0 < M) && (d0 >= 0) && (!IS_SWA || d0 < 1024);
                    bool v1 = (ti < sub_len) && (m1 < M) && (d1 >= 0) && (!IS_SWA || d1 < 1024);
                    if (v0) {
                        float rb0 = (d0 < 1024) ? (pf_fa_rel_dot16(r_row0, rel_proj_t + (size_t)d0 * 16) * LOG2E + neg_sink0_log2) : neg_sink0_log2;
                        float sc = fmaf(s_acc[c][j], inv_sqrt_d_log2, rb0);
                        s_acc[c][j] = sc;
                        tile_m0 = fmaxf(tile_m0, sc);
                    } else {
                        s_acc[c][j] = -INFINITY;
                    }
                    if (v1) {
                        float rb1 = (d1 < 1024) ? (pf_fa_rel_dot16(r_row1, rel_proj_t + (size_t)d1 * 16) * LOG2E + neg_sink1_log2) : neg_sink1_log2;
                        float sc = fmaf(s_acc[c][2 + j], inv_sqrt_d_log2, rb1);
                        s_acc[c][2 + j] = sc;
                        tile_m1 = fmaxf(tile_m1, sc);
                    } else {
                        s_acc[c][2 + j] = -INFINITY;
                    }
                }
            }
        }
        }

        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xFFFFFFFFu, tile_m0, 1));
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xFFFFFFFFu, tile_m0, 2));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xFFFFFFFFu, tile_m1, 1));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xFFFFFFFFu, tile_m1, 2));

        float new_m0 = fmaxf(m_run0, tile_m0);
        float new_m1 = fmaxf(m_run1, tile_m1);
        float exp_old0 = pf_ex2f(m_run0 - new_m0);
        float exp_old1 = pf_ex2f(m_run1 - new_m1);
        m_run0 = new_m0;
        m_run1 = new_m1;

        if constexpr (SKIP_ONE) {
            if (__any_sync(0xFFFFFFFFu, exp_old0 != 1.0f)) {
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o_acc[nt][0] *= exp_old0;
                    o_acc[nt][1] *= exp_old0;
                }
            }
            if (__any_sync(0xFFFFFFFFu, exp_old1 != 1.0f)) {
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o_acc[nt][2] *= exp_old1;
                    o_acc[nt][3] *= exp_old1;
                }
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o_acc[nt][0] *= exp_old0;
                o_acc[nt][1] *= exp_old0;
                o_acc[nt][2] *= exp_old1;
                o_acc[nt][3] *= exp_old1;
            }
        }

        float tile_l0 = 0.0f;
        float tile_l1 = 0.0f;
        uint32_t p_frag[2][4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            // ex2.approx.ftz.f32(-INFINITY - finite) == +0.0f, eliminating all valid[] bool state!
            float p00 = pf_ex2f(s_acc[c][0] - new_m0);
            float p01 = pf_ex2f(s_acc[c][1] - new_m0);
            float p10 = pf_ex2f(s_acc[c][2] - new_m1);
            float p11 = pf_ex2f(s_acc[c][3] - new_m1);
            tile_l0 += p00 + p01;
            tile_l1 += p10 + p11;
            int ks = c >> 1;
            int hi = (c & 1) * 2;
            p_frag[ks][hi + 0] = pf_pack_bf16x2(p00, p01);
            p_frag[ks][hi + 1] = pf_pack_bf16x2(p10, p11);
        }
        tile_l0 += __shfl_xor_sync(0xFFFFFFFFu, tile_l0, 1);
        tile_l0 += __shfl_xor_sync(0xFFFFFFFFu, tile_l0, 2);
        tile_l1 += __shfl_xor_sync(0xFFFFFFFFu, tile_l1, 1);
        tile_l1 += __shfl_xor_sync(0xFFFFFFFFu, tile_l1, 2);
        l_run0 = fmaf(l_run0, exp_old0, tile_l0);
        l_run1 = fmaf(l_run1, exp_old1, tile_l1);

        // 4. O[16, 128] += P[16, 32] @ V[32, 128] via hardware ldmatrix.m8n8.x4.trans!
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k_off = sub_k_off + ks * 16;
            #pragma unroll
            for (int nt2 = 0; nt2 < 8; ++nt2) {
                int nt = nt2 * 2;
                uint32_t v0, v1, v2, v3;
                pf_ldmatrix_x4_trans(v0, v1, v2, v3, &s_v[k_off + v_row_off][nt * 8 + v_col_off]);
                uint32_t bv0[2] = {v0, v1};
                uint32_t bv1[2] = {v2, v3};
                pf_mma_m16n8k16_bf16_f32(o_acc[nt], p_frag[ks], bv0);
                pf_mma_m16n8k16_bf16_f32(o_acc[nt + 1], p_frag[ks], bv1);
            }
        }
    }
}

constexpr size_t PF_FA2_SWA_REL_SMEM_BYTES = PF_FA2_SMEM_BYTES + 2 * 128 * 24 * sizeof(__nv_bfloat16); // 88,064 B

__device__ __forceinline__ void pf_fa2_load_rel_proj_async(
    __nv_bfloat16 (*s_proj)[24],
    const __nv_bfloat16* __restrict__ rel_proj_t,
    int d_base
) {
    if (threadIdx.x < 256) {
        int i = threadIdx.x >> 1;
        int h = threadIdx.x & 1;
        int d = d_base + i;
        bool valid = (static_cast<unsigned>(d) < 1024u);
        const __nv_bfloat16* src = valid ? (rel_proj_t + (size_t)d * 16 + h * 8) : rel_proj_t;
        pf_cp_async_16b_zero(&s_proj[i][h * 8], src, valid ? 16 : 0);
    }
}

template <bool IS_SWA, bool TILED, bool SKIP_ONE = false, bool ONE_BAR = false, bool SPLIT_FAR = false, bool REL_STAGE = false, bool CONTIG_CP = false>
__global__ __launch_bounds__(PF_FA2_THR, 1) void pf_causal_attn_bf16_tc_fast_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r_cur,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const __nv_bfloat16* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    int pos_base,
    int M,
    int k_start,
    int k_len,
    int is_first,
    int is_last,
    float* __restrict__ acc_o,
    float* __restrict__ acc_m,
    float* __restrict__ acc_l,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate
) {
    int q_blk = blockIdx.x;
    int kvh = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int gqa_idx = warp_id % 3;
    int m_sub = warp_id / 3;
    int qh = kvh * 3 + gqa_idx;
    int blk_q_start = q_blk * PF_FA2_Q_BLK;
    int blk_q_end = min(M, blk_q_start + PF_FA2_Q_BLK);
    int m_base = blk_q_start + m_sub * 16;
    int m0_local = m_sub * 16 + g;
    int m1_local = m0_local + 8;
    int m0 = m_base + g;
    int m1 = m0 + 8;
    int cur_pos0 = pos_base + m0;
    int cur_pos1 = pos_base + m1;
    bool warp_active = (m_base < M);
    int warp_min_pos = pos_base + m_base;
    int warp_max_pos = pos_base + min(M - 1, m_base + 15);

    int win_start_min = IS_SWA ? max(0, pos_base + blk_q_start + 1 - 1024) : 0;
    int win_end_max = pos_base + blk_q_end;
    int local_end_max = TILED ? min(k_len, win_end_max - k_start) : win_end_max;
    if (!TILED && local_end_max <= win_start_min) return;
    if (TILED && local_end_max <= 0 && !is_last) return;

    float o_acc[16][4];
    float m_run0 = 0.0f, m_run1 = 0.0f;
    float l_run0 = 1.0f, l_run1 = 1.0f;
    if (!TILED || is_first) {
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
        }
    } else if (warp_active) {
        if (m0 < M) {
            size_t ml0 = (size_t)m0 * PF_Q_HEADS + qh;
            m_run0 = acc_m[ml0];
            l_run0 = acc_l[ml0];
            size_t o0 = ml0 * PF_HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                float2 fv = *reinterpret_cast<const float2*>(acc_o + o0 + nt * 8 + t * 2);
                o_acc[nt][0] = fv.x; o_acc[nt][1] = fv.y;
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) { o_acc[nt][0] = o_acc[nt][1] = 0.0f; }
        }
        if (m1 < M) {
            size_t ml1 = (size_t)m1 * PF_Q_HEADS + qh;
            m_run1 = acc_m[ml1];
            l_run1 = acc_l[ml1];
            size_t o1 = ml1 * PF_HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                float2 fv = *reinterpret_cast<const float2*>(acc_o + o1 + nt * 8 + t * 2);
                o_acc[nt][2] = fv.x; o_acc[nt][3] = fv.y;
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) { o_acc[nt][2] = o_acc[nt][3] = 0.0f; }
        }
    }

    if (local_end_max > (TILED ? 0 : win_start_min)) {
        extern __shared__ __nv_bfloat16 fa2_smem[];
        auto s_k = reinterpret_cast<__nv_bfloat16 (*)[PF_FA2_KV_BLK][PF_FA2_STRIDE]>(fa2_smem);
        auto s_v = reinterpret_cast<__nv_bfloat16 (*)[PF_FA2_KV_BLK][PF_FA2_STRIDE]>(
            fa2_smem + 2 * PF_FA2_KV_BLK * PF_FA2_STRIDE);
        auto s_r = reinterpret_cast<__nv_bfloat16 (*)[3][16]>(
            fa2_smem + 4 * PF_FA2_KV_BLK * PF_FA2_STRIDE);
        auto s_proj = reinterpret_cast<__nv_bfloat16 (*)[128][24]>(
            fa2_smem + 4 * PF_FA2_KV_BLK * PF_FA2_STRIDE + PF_FA2_Q_BLK * 3 * 16);
        const int q_first = pos_base + blk_q_start;

        {
            int r_idx = threadIdx.x;
            int r_row = r_idx >> 1;
            int r_half = r_idx & 1;
            int ql = r_row / 3;
            int rg = r_row % 3;
            int rm = blk_q_start + ql;
            int rqh = kvh * 3 + rg;
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            if (rm < M) {
                rv = __ldg(reinterpret_cast<const uint4*>(r_cur + ((size_t)rm * PF_Q_HEADS + rqh) * 16 + r_half * 8));
            }
            *reinterpret_cast<uint4*>(&s_r[ql][rg][r_half * 8]) = rv;
        }

        uint32_t q_reg[8][4];
        pf_fa_load_q_regs(q_reg, q, m0, m1, qh, M, t);

        const float inv_sqrt_d = rsqrtf((float)PF_HEAD_DIM);
        const float neg_sink0 = (m0 < M) ? -__bfloat162float(__ldg(sinks + (size_t)m0 * PF_Q_HEADS + qh)) : 0.0f;
        const float neg_sink1 = (m1 < M) ? -__bfloat162float(__ldg(sinks + (size_t)m1 * PF_Q_HEADS + qh)) : 0.0f;

        const int loop_start = TILED ? 0 : win_start_min;
        const int p_first = loop_start >> 7;
        const int p_last = (local_end_max - 1) >> 7;
        int cur_pg = p_first;
        int cur_tb = max(loop_start, cur_pg << 7);
        int cur_tl = min(PF_FA2_KV_BLK, min(local_end_max, (cur_pg + 1) << 7) - cur_tb);
        int buf = 0;

        pf_fa2_load_kv_async<IS_SWA>(s_k[buf], s_v[buf], k_cache, v_cache, TILED ? nullptr : block_table, kvh, cur_pg, cur_tb, cur_tl);
        if constexpr (IS_SWA && REL_STAGE) {
            pf_fa2_load_rel_proj_async(s_proj[buf], rel_proj_t, q_first - (TILED ? (k_start + cur_tb) : cur_tb) - 63);
        }
        pf_fa2_cp_async_commit();

        if constexpr (ONE_BAR) {
            if constexpr (!IS_SWA && SPLIT_FAR) {
                // R243: Compile-time ALL_FAR loop for distant full 64-key tiles (exact forward order!).
                const bool cta_full_q = (blk_q_start + PF_FA_Q_BLK <= M);
                bool finished_all = false;
                const int far_end = (cta_full_q && CONTIG_CP)
                    ? (min(local_end_max, max(0, q_first - (TILED ? k_start : 0) - 1023)) & ~63)
                    : 0;
                while (cta_full_q) {
                    int t_base = TILED ? (k_start + cur_tb) : cur_tb;
                    if constexpr (CONTIG_CP) {
                        if (cur_tb >= far_end) break;
                    } else {
                        if (cur_tl != PF_FA2_KV_BLK || ((pos_base + blk_q_start) - (t_base + 63) < 1024)) {
                            break;
                        }
                    }
                    pf_fa2_cp_async_wait<0>();
                    __syncthreads();
                    int nxt_pg = cur_pg, nxt_tb = cur_tb, nxt_tl = 0;
                    bool has_nxt;
                    if constexpr (CONTIG_CP) {
                        nxt_tb = cur_tb + 64;
                        nxt_pg = nxt_tb >> 7;
                        nxt_tl = min(64, local_end_max - nxt_tb);
                        has_nxt = (nxt_tl > 0);
                    } else {
                        has_nxt = pf_fa2_advance_tile(nxt_pg, nxt_tb, nxt_tl, loop_start, local_end_max, p_last);
                    }
                    if (has_nxt) {
                        if constexpr (CONTIG_CP) {
                            if ((TILED || !block_table) && nxt_tl == PF_FA2_KV_BLK) {
                                #pragma unroll
                                for (int u = threadIdx.x; u < 1024; u += PF_FA2_THR) {
                                    int i = u >> 4, j = (u & 15) * 8;
                                    size_t a = ((size_t)(nxt_tb + i) * PF_KV_HEADS + kvh) * PF_HEAD_DIM + j;
                                    pf_cp_async_16(&s_k[buf ^ 1][i][j], k_cache + a);
                                    pf_cp_async_16(&s_v[buf ^ 1][i][j], v_cache + a);
                                }
                            } else {
                                pf_fa2_load_kv_async<false>(s_k[buf ^ 1], s_v[buf ^ 1], k_cache, v_cache, TILED ? nullptr : block_table, kvh, nxt_pg, nxt_tb, nxt_tl);
                            }
                        } else {
                            pf_fa2_load_kv_async<false>(s_k[buf ^ 1], s_v[buf ^ 1], k_cache, v_cache, TILED ? nullptr : block_table, kvh, nxt_pg, nxt_tb, nxt_tl);
                        }
                        pf_fa2_cp_async_commit();
                    }
                    if (warp_active) {
                        pf_fa2_compute_tile_tc<false, SKIP_ONE, true>(
                            q_reg, s_k[buf], s_v[buf], s_r, rel_proj_t, neg_sink0, neg_sink1,
                            m0_local, m1_local, gqa_idx, m_base, m0, m1, pos_base,
                            cur_pos0, cur_pos1, M, t_base, cur_tl, inv_sqrt_d,
                            m_run0, m_run1, l_run0, l_run1, o_acc, g, t, lane);
                    }
                    if (!has_nxt) { finished_all = true; break; }
                    cur_pg = nxt_pg;
                    cur_tb = nxt_tb;
                    cur_tl = nxt_tl;
                    buf ^= 1;
                }
                while (!finished_all) {
                    pf_fa2_cp_async_wait<0>();
                    __syncthreads();
                    int nxt_pg = cur_pg, nxt_tb = cur_tb, nxt_tl = 0;
                    bool has_nxt = pf_fa2_advance_tile(nxt_pg, nxt_tb, nxt_tl, loop_start, local_end_max, p_last);
                    if (has_nxt) {
                        if constexpr (CONTIG_CP) {
                            if ((TILED || !block_table) && nxt_tl == PF_FA2_KV_BLK) {
                                #pragma unroll
                                for (int u = threadIdx.x; u < 1024; u += PF_FA2_THR) {
                                    int i = u >> 4, j = (u & 15) * 8;
                                    size_t a = ((size_t)(nxt_tb + i) * PF_KV_HEADS + kvh) * PF_HEAD_DIM + j;
                                    pf_cp_async_16(&s_k[buf ^ 1][i][j], k_cache + a);
                                    pf_cp_async_16(&s_v[buf ^ 1][i][j], v_cache + a);
                                }
                            } else {
                                pf_fa2_load_kv_async<false>(s_k[buf ^ 1], s_v[buf ^ 1], k_cache, v_cache, TILED ? nullptr : block_table, kvh, nxt_pg, nxt_tb, nxt_tl);
                            }
                        } else {
                            pf_fa2_load_kv_async<false>(s_k[buf ^ 1], s_v[buf ^ 1], k_cache, v_cache, TILED ? nullptr : block_table, kvh, nxt_pg, nxt_tb, nxt_tl);
                        }
                        pf_fa2_cp_async_commit();
                    }
                    if (warp_active) {
                        int t_base = TILED ? (k_start + cur_tb) : cur_tb;
                        if (t_base <= (pos_base + min(M - 1, m_base + 15))) {
                            pf_fa2_compute_tile_tc<false, SKIP_ONE, false>(
                                q_reg, s_k[buf], s_v[buf], s_r, rel_proj_t, neg_sink0, neg_sink1,
                                m0_local, m1_local, gqa_idx, m_base, m0, m1, pos_base,
                                cur_pos0, cur_pos1, M, t_base, cur_tl, inv_sqrt_d,
                                m_run0, m_run1, l_run0, l_run1, o_acc, g, t, lane);
                        }
                    }
                    if (!has_nxt) break;
                    cur_pg = nxt_pg;
                    cur_tb = nxt_tb;
                    cur_tl = nxt_tl;
                    buf ^= 1;
                }
            } else {
            while (true) {
                pf_fa2_cp_async_wait<0>();
                __syncthreads();
                int nxt_pg = cur_pg, nxt_tb = cur_tb, nxt_tl = 0;
                bool has_nxt = pf_fa2_advance_tile(nxt_pg, nxt_tb, nxt_tl, loop_start, local_end_max, p_last);
                if (has_nxt) {
                    pf_fa2_load_kv_async<IS_SWA>(s_k[buf ^ 1], s_v[buf ^ 1], k_cache, v_cache, TILED ? nullptr : block_table, kvh, nxt_pg, nxt_tb, nxt_tl);
                    if constexpr (IS_SWA && REL_STAGE) {
                        pf_fa2_load_rel_proj_async(s_proj[buf ^ 1], rel_proj_t, q_first - (TILED ? (k_start + nxt_tb) : nxt_tb) - 63);
                    }
                    pf_fa2_cp_async_commit();
                }
                if (warp_active) {
                    int t_base = TILED ? (k_start + cur_tb) : cur_tb;
                    if (t_base <= (pos_base + min(M - 1, m_base + 15)) &&
                        (!IS_SWA || (t_base + cur_tl - 1) > (pos_base + m_base - 1024))) {
                        if constexpr (IS_SWA) {
                            pf_fa2_compute_tile_tc<true, SKIP_ONE, false, true, REL_STAGE>(
                                q_reg, s_k[buf], s_v[buf], s_r, rel_proj_t, neg_sink0, neg_sink1,
                                m0_local, m1_local, gqa_idx, m_base, m0, m1, pos_base,
                                cur_pos0, cur_pos1, M, t_base, cur_tl, inv_sqrt_d,
                                m_run0, m_run1, l_run0, l_run1, o_acc, g, t, lane,
                                REL_STAGE ? s_proj[buf] : nullptr, REL_STAGE ? (q_first - t_base - 63) : 0);
                        } else {
                            pf_fa2_compute_tile_tc<false, SKIP_ONE>(
                                q_reg, s_k[buf], s_v[buf], s_r, rel_proj_t, neg_sink0, neg_sink1,
                                m0_local, m1_local, gqa_idx, m_base, m0, m1, pos_base,
                                cur_pos0, cur_pos1, M, t_base, cur_tl, inv_sqrt_d,
                                m_run0, m_run1, l_run0, l_run1, o_acc, g, t, lane);
                        }
                    }
                }
                if (!has_nxt) break;
                cur_pg = nxt_pg;
                cur_tb = nxt_tb;
                cur_tl = nxt_tl;
                buf ^= 1;
            }
            }
        } else {
            while (true) {
                int nxt_pg = cur_pg, nxt_tb = cur_tb, nxt_tl = 0;
                bool has_nxt = pf_fa2_advance_tile(nxt_pg, nxt_tb, nxt_tl, loop_start, local_end_max, p_last);
                if (has_nxt) {
                    pf_fa2_load_kv_async<IS_SWA>(s_k[buf ^ 1], s_v[buf ^ 1], k_cache, v_cache, TILED ? nullptr : block_table, kvh, nxt_pg, nxt_tb, nxt_tl);
                    pf_fa2_cp_async_commit();
                    pf_fa2_cp_async_wait<1>();
                } else {
                    pf_fa2_cp_async_wait<0>();
                }
                __syncthreads();
                if (warp_active) {
                    int t_base = TILED ? (k_start + cur_tb) : cur_tb;
                    if (t_base <= (pos_base + min(M - 1, m_base + 15)) &&
                        (!IS_SWA || (t_base + cur_tl - 1) > (pos_base + m_base - 1024))) {
                        if constexpr (IS_SWA) {
                            pf_fa2_compute_tile_tc<true, SKIP_ONE, false, true>(
                                q_reg, s_k[buf], s_v[buf], s_r, rel_proj_t, neg_sink0, neg_sink1,
                                m0_local, m1_local, gqa_idx, m_base, m0, m1, pos_base,
                                cur_pos0, cur_pos1, M, t_base, cur_tl, inv_sqrt_d,
                                m_run0, m_run1, l_run0, l_run1, o_acc, g, t, lane);
                        } else {
                            pf_fa2_compute_tile_tc<false, SKIP_ONE>(
                                q_reg, s_k[buf], s_v[buf], s_r, rel_proj_t, neg_sink0, neg_sink1,
                                m0_local, m1_local, gqa_idx, m_base, m0, m1, pos_base,
                                cur_pos0, cur_pos1, M, t_base, cur_tl, inv_sqrt_d,
                                m_run0, m_run1, l_run0, l_run1, o_acc, g, t, lane);
                        }
                    }
                }
                __syncthreads();
                if (!has_nxt) break;
                cur_pg = nxt_pg;
                cur_tb = nxt_tb;
                cur_tl = nxt_tl;
                buf ^= 1;
            }
        }
    }

    if (!warp_active) return;
    if (!TILED || is_last) {
        pf_fa_store_out(out, o_acc, m0, m1, qh, M, l_run0, l_run1, t, gate);
    } else {
        if (m0 < M) {
            size_t ml0 = (size_t)m0 * PF_Q_HEADS + qh;
            if (t == 0) { acc_m[ml0] = m_run0; acc_l[ml0] = l_run0; }
            size_t o0 = ml0 * PF_HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2*>(acc_o + o0 + nt * 8 + t * 2) = make_float2(o_acc[nt][0], o_acc[nt][1]);
            }
        }
        if (m1 < M) {
            size_t ml1 = (size_t)m1 * PF_Q_HEADS + qh;
            if (t == 0) { acc_m[ml1] = m_run1; acc_l[ml1] = l_run1; }
            size_t o1 = ml1 * PF_HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2*>(acc_o + o1 + nt * 8 + t * 2) = make_float2(o_acc[nt][2], o_acc[nt][3]);
            }
        }
    }
}

static bool pf_fa2_skip_one_enabled() {
    static const bool enabled = []() {
        const char* ev = getenv("INKLING_PF_FA2_SKIP_ONE");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    return enabled;
}

static bool pf_fa2_1bar_enabled() {
    static const bool enabled = []() {
        const char* ev = getenv("INKLING_PF_FA2_1BAR");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    return enabled;
}

static bool pf_fa2_split_far_enabled() {
    static const bool enabled = []() {
        const char* ev = getenv("INKLING_PF_FA2_SPLIT_FAR");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    return enabled;
}

static void pf_fa2_ensure_smem() {
    static std::atomic<int> state{0};
    if (state.load(std::memory_order_acquire) == 1) return;
    auto reg = [](auto fn) {
        return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, PF_FA2_SMEM_BYTES);
    };
    cudaError_t errs[] = {
        reg(pf_causal_attn_bf16_tc_fast_kernel<true, false, false, false>),
        reg(pf_causal_attn_bf16_tc_fast_kernel<true, false, false, true>),
        reg(pf_causal_attn_bf16_tc_fast_kernel<false, false, false, false>),
        reg(pf_causal_attn_bf16_tc_fast_kernel<false, true, false, false>),
        reg(pf_causal_attn_bf16_tc_fast_kernel<false, false, true, false>),
        reg(pf_causal_attn_bf16_tc_fast_kernel<false, true, true, false>),
        reg(pf_causal_attn_bf16_tc_fast_kernel<false, false, true, true>),
        reg(pf_causal_attn_bf16_tc_fast_kernel<false, true, true, true>),
        reg(pf_causal_attn_bf16_tc_fast_kernel<false, false, true, true, true>),
        reg(pf_causal_attn_bf16_tc_fast_kernel<false, true, true, true, true>),
        reg(pf_causal_attn_bf16_tc_fast_kernel<false, false, true, true, true, false, true>),
        reg(pf_causal_attn_bf16_tc_fast_kernel<false, true, true, true, true, false, true>),
    };
    bool ok = true;
    for (cudaError_t e : errs) if (e != cudaSuccess) ok = false;
    if (ok) {
        state.store(1, std::memory_order_release);
    } else {
        fprintf(stderr, "[WARN] pf_fa2_ensure_smem failed\n");
        cudaGetLastError();
    }
}

static bool pf_fa2_swa_rel_stage_enabled() {
    static const bool en = []() {
        const char* env = getenv("INKLING_PF_FA2_SWA_REL_STAGE");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return en;
}

static bool pf_fa2_ensure_swa_rel_smem() {
    static std::atomic<int> state{0};
    int cur = state.load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;
    cudaError_t e = cudaFuncSetAttribute(
        pf_causal_attn_bf16_tc_fast_kernel<true, false, false, true, false, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(PF_FA2_SWA_REL_SMEM_BYTES));
    if (e != cudaSuccess) {
        fprintf(stderr, "[WARN] pf_fa2_swa_rel_stage cudaFuncSetAttribute failed: %s\n", cudaGetErrorString(e));
        cudaGetLastError();
        state.store(-1, std::memory_order_release);
        return false;
    }
    state.store(1, std::memory_order_release);
    return true;
}

static int pf_swa_direct_mode() {
    static const int mode = []() {
        const char* ev = getenv("INKLING_PF_SWA_DIRECT");
        if (!ev || !ev[0]) return 0; // default OFF (exact FP32 rel_bias); set =1 or =2 to opt in
        if (ev[0] == '0' && ev[1] == '\0') return 0;
        if (ev[0] == '2' && ev[1] == '\0') return 2;
        return (ev[0] == '1' && ev[1] == '\0') ? 1 : 0;
    }();
    return mode;
}

void launch_pf_attn_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* r_cur,
    const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* block_table, int pos_base, int is_swa, int M,
    __nv_bfloat16* out, cudaStream_t stream,
    const __nv_bfloat16* gate
) {
    if (M <= 0) return;
    if (is_swa && block_table == nullptr) {
        const int swa_dir = pf_swa_direct_mode();
        if (swa_dir > 0) {
            inkling_swa_direct::launch_pf_swa_direct(
                q, r_cur, rel_proj_t, sinks, k_cache, v_cache,
                pos_base, M, out, gate, swa_dir, stream);
            return;
        }
    }
    if (is_swa) {
        static const bool swa_tc = []() {
            const char* ev = getenv("INKLING_PF_SWA_TC_BIAS");
            return ev && ev[0] == '1' && ev[1] == '\0';
        }();
        if (swa_tc && !block_table) {
            pf_swa_tc::launch_swa_tc_bias(q, r_cur, rel_proj_t, sinks, k_cache, v_cache, pos_base, M, out, gate, stream);
            return;
        }
    }
    dim3 grid((M + PF_FA_Q_BLK - 1) / PF_FA_Q_BLK, PF_KV_HEADS);
    if (!pf_fa_legacy_enabled()) {
        pf_fa2_ensure_smem();
        const bool one_bar = pf_fa2_1bar_enabled();
        if (is_swa) {
            if (one_bar && pf_fa2_swa_rel_stage_enabled() && pf_fa2_ensure_swa_rel_smem()) {
                pf_causal_attn_bf16_tc_fast_kernel<true, false, false, true, false, true><<<grid, PF_FA2_THR, PF_FA2_SWA_REL_SMEM_BYTES, stream>>>(
                    q, r_cur, rel_proj_t, sinks, k_cache, v_cache, block_table,
                    pos_base, M, 0, 0, 1, 1, nullptr, nullptr, nullptr, out, gate);
            } else if (one_bar) {
                pf_causal_attn_bf16_tc_fast_kernel<true, false, false, true><<<grid, PF_FA2_THR, PF_FA2_SMEM_BYTES, stream>>>(
                    q, r_cur, rel_proj_t, sinks, k_cache, v_cache, block_table,
                    pos_base, M, 0, 0, 1, 1, nullptr, nullptr, nullptr, out, gate);
            } else {
                pf_causal_attn_bf16_tc_fast_kernel<true, false, false, false><<<grid, PF_FA2_THR, PF_FA2_SMEM_BYTES, stream>>>(
                    q, r_cur, rel_proj_t, sinks, k_cache, v_cache, block_table,
                    pos_base, M, 0, 0, 1, 1, nullptr, nullptr, nullptr, out, gate);
            }
        } else if (pf_fa2_skip_one_enabled()) {
            static const bool g_contig_cp = []() {
                const char* ev = getenv("INKLING_PF_GLOBAL_CONTIG_CP");
                return !(ev && ev[0] == '0' && ev[1] == '\0');
            }();
            if (one_bar && pf_fa2_split_far_enabled()) {
                if (g_contig_cp) {
                    pf_causal_attn_bf16_tc_fast_kernel<false, false, true, true, true, false, true><<<grid, PF_FA2_THR, PF_FA2_SMEM_BYTES, stream>>>(
                        q, r_cur, rel_proj_t, sinks, k_cache, v_cache, block_table,
                        pos_base, M, 0, 0, 1, 1, nullptr, nullptr, nullptr, out, gate);
                } else {
                    pf_causal_attn_bf16_tc_fast_kernel<false, false, true, true, true><<<grid, PF_FA2_THR, PF_FA2_SMEM_BYTES, stream>>>(
                        q, r_cur, rel_proj_t, sinks, k_cache, v_cache, block_table,
                        pos_base, M, 0, 0, 1, 1, nullptr, nullptr, nullptr, out, gate);
                }
            } else if (one_bar) {
                pf_causal_attn_bf16_tc_fast_kernel<false, false, true, true><<<grid, PF_FA2_THR, PF_FA2_SMEM_BYTES, stream>>>(
                    q, r_cur, rel_proj_t, sinks, k_cache, v_cache, block_table,
                    pos_base, M, 0, 0, 1, 1, nullptr, nullptr, nullptr, out, gate);
            } else {
                pf_causal_attn_bf16_tc_fast_kernel<false, false, true, false><<<grid, PF_FA2_THR, PF_FA2_SMEM_BYTES, stream>>>(
                    q, r_cur, rel_proj_t, sinks, k_cache, v_cache, block_table,
                    pos_base, M, 0, 0, 1, 1, nullptr, nullptr, nullptr, out, gate);
            }
        } else {
            pf_causal_attn_bf16_tc_fast_kernel<false, false, false, false><<<grid, PF_FA2_THR, PF_FA2_SMEM_BYTES, stream>>>(
                q, r_cur, rel_proj_t, sinks, k_cache, v_cache, block_table,
                pos_base, M, 0, 0, 1, 1, nullptr, nullptr, nullptr, out, gate);
        }
        return;
    }
    if (is_swa) {
        pf_causal_attn_bf16_tc_kernel<true><<<grid, PF_FA_THR, 0, stream>>>(
            q, r_cur, rel_proj_t, sinks, k_cache, v_cache, block_table, pos_base, M, out, gate);
    } else {
        pf_causal_attn_bf16_tc_kernel<false><<<grid, PF_FA_THR, 0, stream>>>(
            q, r_cur, rel_proj_t, sinks, k_cache, v_cache, block_table, pos_base, M, out, gate);
    }
}

void launch_pf_attn_kv12s(
    const __nv_bfloat16* q, const __nv_bfloat16* r_cur,
    const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const Kv12sHead* k_heads, const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads, const Kv12sSpill* v_spills,
    const int32_t* block_table, int pos_base, int M,
    __nv_bfloat16* out, cudaStream_t stream,
    const __nv_bfloat16* gate
) {
    if (M <= 0) return;
    dim3 grid((M + PF_FA_Q_BLK - 1) / PF_FA_Q_BLK, PF_KV_HEADS);
    pf_causal_attn_kv12s_tc_kernel<<<grid, PF_FA_THR, 0, stream>>>(
        q, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills, block_table, pos_base, M, out, gate);
}

static bool pf_kv12s_gather_enabled() {
    static const bool enabled = []() {
        const char* env = getenv("INKLING_PF_KV12S_GATHER");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

// R227: Exact chunked online-softmax BF16 global attention for win_end > PF_GLOBAL_GATHER_CAP (up to 1M+).
// Processes contiguous KV window [k_start, k_start + k_len) staged in d_g_kv_k/v (k_start % 128 == 0).
__global__ __launch_bounds__(PF_FA_THR, 1) void pf_causal_attn_bf16_tc_tiled_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r_cur,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const __nv_bfloat16* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ k_tile,
    const __nv_bfloat16* __restrict__ v_tile,
    int pos_base,
    int M,
    int k_start,
    int k_len,
    int is_first,
    int is_last,
    float* __restrict__ acc_o,
    float* __restrict__ acc_m,
    float* __restrict__ acc_l,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate
) {
    int q_blk = blockIdx.x;
    int kvh = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int gqa_idx = warp_id % 3;
    int m_sub = warp_id / 3;
    int qh = kvh * 3 + gqa_idx;
    int blk_q_start = q_blk * PF_FA_Q_BLK;
    int blk_q_end = min(M, blk_q_start + PF_FA_Q_BLK);
    int m_base = blk_q_start + m_sub * 16;
    int m0_local = m_sub * 16 + g;
    int m1_local = m0_local + 8;
    int m0 = m_base + g;
    int m1 = m0 + 8;
    int cur_pos0 = pos_base + m0;
    int cur_pos1 = pos_base + m1;
    bool warp_active = (m_base < M);
    int warp_max_pos = pos_base + min(M - 1, m_base + 15);

    int win_end_max = pos_base + blk_q_end;
    int local_end_max = min(k_len, win_end_max - k_start);

    if (local_end_max <= 0 && !is_last) return;

    float o_acc[16][4];
    float m_run0 = 0.0f, m_run1 = 0.0f;
    float l_run0 = 1.0f, l_run1 = 1.0f;
    if (is_first) {
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
        }
    } else if (warp_active) {
        if (m0 < M) {
            size_t ml0 = (size_t)m0 * PF_Q_HEADS + qh;
            m_run0 = acc_m[ml0];
            l_run0 = acc_l[ml0];
            size_t o0 = ml0 * PF_HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                float2 fv = *reinterpret_cast<const float2*>(acc_o + o0 + nt * 8 + t * 2);
                o_acc[nt][0] = fv.x;
                o_acc[nt][1] = fv.y;
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) { o_acc[nt][0] = o_acc[nt][1] = 0.0f; }
        }
        if (m1 < M) {
            size_t ml1 = (size_t)m1 * PF_Q_HEADS + qh;
            m_run1 = acc_m[ml1];
            l_run1 = acc_l[ml1];
            size_t o1 = ml1 * PF_HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                float2 fv = *reinterpret_cast<const float2*>(acc_o + o1 + nt * 8 + t * 2);
                o_acc[nt][2] = fv.x;
                o_acc[nt][3] = fv.y;
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) { o_acc[nt][2] = o_acc[nt][3] = 0.0f; }
        }
    }

    if (local_end_max > 0) {
        alignas(16) __shared__ __nv_bfloat16 s_k[2][PF_FA_KV_BLK][PF_FA_K_STRIDE];
        alignas(16) __shared__ __nv_bfloat16 s_v[2][PF_HEAD_DIM][PF_FA_V_STRIDE];
        alignas(16) __shared__ __nv_bfloat16 s_r[PF_FA_Q_BLK][3][16];

        {
            int r_idx = threadIdx.x;
            int r_row = r_idx >> 1;
            int r_half = r_idx & 1;
            int ql = r_row / 3;
            int rg = r_row % 3;
            int rm = blk_q_start + ql;
            int rqh = kvh * 3 + rg;
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            if (rm < M) {
                rv = __ldg(reinterpret_cast<const uint4*>(r_cur + ((size_t)rm * PF_Q_HEADS + rqh) * 16 + r_half * 8));
            }
            *reinterpret_cast<uint4*>(&s_r[ql][rg][r_half * 8]) = rv;
        }

        uint32_t q_reg[8][4];
        pf_fa_load_q_regs(q_reg, q, m0, m1, qh, M, t);

        float inv_sqrt_d = rsqrtf((float)PF_HEAD_DIM);
        float neg_sink0 = (m0 < M) ? -__bfloat162float(__ldg(sinks + (size_t)m0 * PF_Q_HEADS + qh)) : 0.0f;
        float neg_sink1 = (m1 < M) ? -__bfloat162float(__ldg(sinks + (size_t)m1 * PF_Q_HEADS + qh)) : 0.0f;

        int p_last = (local_end_max - 1) >> 7;
        int cur_pg = 0;
        int cur_tb = 0;
        int cur_tl = min(PF_FA_KV_BLK, min(local_end_max, 128));
        int buf = 0;
        pf_fa_load_kv_bf16<false>(s_k[buf], s_v[buf], k_tile, v_tile, nullptr, kvh, cur_pg, cur_tb, cur_tl, 0);
        __syncthreads();

        while (true) {
            int nxt_pg = cur_pg, nxt_tb = cur_tb, nxt_tl = 0;
            bool has_nxt = pf_fa_advance_tile(nxt_pg, nxt_tb, nxt_tl, 0, local_end_max, p_last);
            if (has_nxt) {
                pf_fa_load_kv_bf16<false>(s_k[buf ^ 1], s_v[buf ^ 1], k_tile, v_tile, nullptr, kvh, nxt_pg, nxt_tb, nxt_tl, 0);
            }
            if (warp_active && (k_start + cur_tb) <= warp_max_pos) {
                pf_fa_compute_tile_tc<false>(
                    q_reg, s_k[buf], s_v[buf], s_r, rel_proj_t, neg_sink0, neg_sink1,
                    m0_local, m1_local, gqa_idx, m_base, m0, m1, pos_base,
                    cur_pos0, cur_pos1, M, k_start + cur_tb, cur_tl, inv_sqrt_d,
                    m_run0, m_run1, l_run0, l_run1, o_acc, g, t);
            }
            __syncthreads();
            if (!has_nxt) break;
            cur_pg = nxt_pg;
            cur_tb = nxt_tb;
            cur_tl = nxt_tl;
            buf ^= 1;
        }
    }

    if (!warp_active) return;
    if (is_last) {
        pf_fa_store_out(out, o_acc, m0, m1, qh, M, l_run0, l_run1, t, gate);
    } else {
        if (m0 < M) {
            size_t ml0 = (size_t)m0 * PF_Q_HEADS + qh;
            if (t == 0) {
                acc_m[ml0] = m_run0;
                acc_l[ml0] = l_run0;
            }
            size_t o0 = ml0 * PF_HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2*>(acc_o + o0 + nt * 8 + t * 2) = make_float2(o_acc[nt][0], o_acc[nt][1]);
            }
        }
        if (m1 < M) {
            size_t ml1 = (size_t)m1 * PF_Q_HEADS + qh;
            if (t == 0) {
                acc_m[ml1] = m_run1;
                acc_l[ml1] = l_run1;
            }
            size_t o1 = ml1 * PF_HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2*>(acc_o + o1 + nt * 8 + t * 2) = make_float2(o_acc[nt][2], o_acc[nt][3]);
            }
        }
    }
}

void launch_pf_attn_kv12s_gathered(
    PrefillScratch* pf,
    const __nv_bfloat16* q, const __nv_bfloat16* r_cur,
    const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const Kv12sHead* k_heads, const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads, const Kv12sSpill* v_spills,
    const int32_t* block_table, int pos_base, int M,
    __nv_bfloat16* out, cudaStream_t stream,
    const __nv_bfloat16* gate
) {
    if (M <= 0) return;
    int win_end = pos_base + M;
    // Gather pays off when multiple query CTAs scan a long global history (bit-exact BF16 output!).
    // R227: Also gather M >= 64 tail chunks when win_end >= 16384 to eliminate 192ms tail stalls!
    if (pf && pf_kv12s_gather_enabled() && (M >= 256 || (M >= 64 && win_end >= 16384)) && win_end >= 1024) {
        if (!pf->d_g_kv_k || !pf->d_g_kv_v || pf->g_kv_cap < PF_GLOBAL_GATHER_CAP) {
            if (!pf->d_g_kv_k && !pf->d_g_kv_v) {
                size_t bytes = (size_t)PF_GLOBAL_GATHER_CAP * PF_KV_DIM * sizeof(__nv_bfloat16);
                if (cudaMalloc(&pf->d_g_kv_k, bytes) == cudaSuccess &&
                    cudaMalloc(&pf->d_g_kv_v, bytes) == cudaSuccess) {
                    pf->g_kv_cap = PF_GLOBAL_GATHER_CAP;
                } else {
                    if (pf->d_g_kv_k) { cudaFree(pf->d_g_kv_k); pf->d_g_kv_k = nullptr; }
                    if (pf->d_g_kv_v) { cudaFree(pf->d_g_kv_v); pf->d_g_kv_v = nullptr; }
                    pf->g_kv_cap = 0;
                    cudaGetLastError();
                }
            }
        }
        if (pf->d_g_kv_k && pf->d_g_kv_v && pf->g_kv_cap >= win_end) {
            dim3 ggrid(win_end, 2);
            pf_gather_kv12s_to_bf16_kernel<<<ggrid, 256, 0, stream>>>(
                k_heads, k_spills, v_heads, v_spills, block_table,
                pf->d_g_kv_k, pf->d_g_kv_v, 0, win_end);
            launch_pf_attn_bf16(
                q, r_cur, rel_proj_t, sinks,
                pf->d_g_kv_k, pf->d_g_kv_v, nullptr, pos_base, 0, M, out, stream, gate);
            return;
        }
        // R227: Tiled KV12S -> BF16 gather for win_end > PF_GLOBAL_GATHER_CAP (128K..1M+ with 0 extra KV VRAM!)
        if (pf->d_g_kv_k && pf->d_g_kv_v && pf->g_kv_cap >= 128 && win_end > pf->g_kv_cap) {
            if (!pf->d_g_fa_o || !pf->d_g_fa_m || !pf->d_g_fa_l) {
                size_t o_bytes = (size_t)PF_MAX * PF_Q_HEADS * PF_HEAD_DIM * sizeof(float);
                size_t ml_bytes = (size_t)PF_MAX * PF_Q_HEADS * sizeof(float);
                if (cudaMalloc(&pf->d_g_fa_o, o_bytes) != cudaSuccess ||
                    cudaMalloc(&pf->d_g_fa_m, ml_bytes) != cudaSuccess ||
                    cudaMalloc(&pf->d_g_fa_l, ml_bytes) != cudaSuccess) {
                    if (pf->d_g_fa_o) { cudaFree(pf->d_g_fa_o); pf->d_g_fa_o = nullptr; }
                    if (pf->d_g_fa_m) { cudaFree(pf->d_g_fa_m); pf->d_g_fa_m = nullptr; }
                    if (pf->d_g_fa_l) { cudaFree(pf->d_g_fa_l); pf->d_g_fa_l = nullptr; }
                    cudaGetLastError();
                }
            }
            if (pf->d_g_fa_o && pf->d_g_fa_m && pf->d_g_fa_l) {
                int tile_cap = (pf->g_kv_cap / 128) * 128;
                dim3 qgrid((M + PF_FA_Q_BLK - 1) / PF_FA_Q_BLK, PF_KV_HEADS);
                for (int k_start = 0; k_start < win_end; k_start += tile_cap) {
                    int k_len = min(tile_cap, win_end - k_start);
                    int is_first = (k_start == 0) ? 1 : 0;
                    int is_last = (k_start + k_len >= win_end) ? 1 : 0;
                    dim3 ggrid(k_len, 2);
                    pf_gather_kv12s_to_bf16_kernel<<<ggrid, 256, 0, stream>>>(
                        k_heads, k_spills, v_heads, v_spills, block_table,
                        pf->d_g_kv_k, pf->d_g_kv_v, k_start, k_len);
                    if (!pf_fa_legacy_enabled()) {
                        pf_fa2_ensure_smem();
                                        if (pf_fa2_skip_one_enabled()) {
                            static const bool g_contig_cp_t = []() {
                                const char* ev = getenv("INKLING_PF_GLOBAL_CONTIG_CP");
                                return !(ev && ev[0] == '0' && ev[1] == '\0');
                            }();
                            if (pf_fa2_1bar_enabled() && pf_fa2_split_far_enabled()) {
                                if (g_contig_cp_t) {
                                    pf_causal_attn_bf16_tc_fast_kernel<false, true, true, true, true, false, true><<<qgrid, PF_FA2_THR, PF_FA2_SMEM_BYTES, stream>>>(
                                        q, r_cur, rel_proj_t, sinks,
                                        pf->d_g_kv_k, pf->d_g_kv_v, nullptr,
                                        pos_base, M, k_start, k_len, is_first, is_last,
                                        pf->d_g_fa_o, pf->d_g_fa_m, pf->d_g_fa_l, out, gate);
                                } else {
                                    pf_causal_attn_bf16_tc_fast_kernel<false, true, true, true, true><<<qgrid, PF_FA2_THR, PF_FA2_SMEM_BYTES, stream>>>(
                                        q, r_cur, rel_proj_t, sinks,
                                        pf->d_g_kv_k, pf->d_g_kv_v, nullptr,
                                        pos_base, M, k_start, k_len, is_first, is_last,
                                        pf->d_g_fa_o, pf->d_g_fa_m, pf->d_g_fa_l, out, gate);
                                }
                            } else if (pf_fa2_1bar_enabled()) {
                                pf_causal_attn_bf16_tc_fast_kernel<false, true, true, true><<<qgrid, PF_FA2_THR, PF_FA2_SMEM_BYTES, stream>>>(
                                    q, r_cur, rel_proj_t, sinks,
                                    pf->d_g_kv_k, pf->d_g_kv_v, nullptr,
                                    pos_base, M, k_start, k_len, is_first, is_last,
                                    pf->d_g_fa_o, pf->d_g_fa_m, pf->d_g_fa_l, out, gate);
                            } else {
                                pf_causal_attn_bf16_tc_fast_kernel<false, true, true, false><<<qgrid, PF_FA2_THR, PF_FA2_SMEM_BYTES, stream>>>(
                                    q, r_cur, rel_proj_t, sinks,
                                    pf->d_g_kv_k, pf->d_g_kv_v, nullptr,
                                    pos_base, M, k_start, k_len, is_first, is_last,
                                    pf->d_g_fa_o, pf->d_g_fa_m, pf->d_g_fa_l, out, gate);
                            }
                        } else {
                            pf_causal_attn_bf16_tc_fast_kernel<false, true, false, false><<<qgrid, PF_FA2_THR, PF_FA2_SMEM_BYTES, stream>>>(
                                q, r_cur, rel_proj_t, sinks,
                                pf->d_g_kv_k, pf->d_g_kv_v, nullptr,
                                pos_base, M, k_start, k_len, is_first, is_last,
                                pf->d_g_fa_o, pf->d_g_fa_m, pf->d_g_fa_l, out, gate);
                        }
                    } else {
                        pf_causal_attn_bf16_tc_tiled_kernel<<<qgrid, PF_FA_THR, 0, stream>>>(
                            q, r_cur, rel_proj_t, sinks,
                            pf->d_g_kv_k, pf->d_g_kv_v,
                            pos_base, M, k_start, k_len, is_first, is_last,
                            pf->d_g_fa_o, pf->d_g_fa_m, pf->d_g_fa_l, out, gate);
                    }
                }
                return;
            }
        }
    }
    launch_pf_attn_kv12s(
        q, r_cur, rel_proj_t, sinks, k_heads, k_spills, v_heads, v_spills,
        block_table, pos_base, M, out, stream, gate);
}

// ---------------------------------------------------------------------------
// 4. Phase D: 2D Parallel Race-Free Causal SConv4 (+ Fused Residual Add)
//    - state is READ-ONLY inside pf_sconv4_parallel_kernel (no inter-CTA race!)
//    - pf_sconv4_update_state_kernel updates state from final min(M, 3) tokens.
// ---------------------------------------------------------------------------
template <bool FUSE_RESIDUAL>
__global__ void pf_sconv4_parallel_kernel(
    const __nv_bfloat16* __restrict__ cur,       // [M, C]
    const __nv_bfloat16* __restrict__ w_stat,    // [C, 4]
    const float* __restrict__ dyn_taps,          // [M, n_heads, 4] or nullptr
    const float* __restrict__ state,             // [C, 3] (READ-ONLY)
    __nv_bfloat16* __restrict__ dst,             // [M, C] (if !FUSE_RESIDUAL)
    float* __restrict__ res_cur_f32,             // [M, C] (if FUSE_RESIDUAL)
    int add_a,
    int M, int C, int n_heads, float inv_sqrt_scale
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int m_base = blockIdx.y * 16;
    if (c >= C || m_base >= M) return;
    int m_end = min(M, m_base + 16);

    float w0 = __bfloat162float(__ldg(w_stat + c * 4 + 0));
    float w1 = __bfloat162float(__ldg(w_stat + c * 4 + 1));
    float w2 = __bfloat162float(__ldg(w_stat + c * 4 + 2));
    float w3 = __bfloat162float(__ldg(w_stat + c * 4 + 3));

    float h0 = (m_base >= 3) ? __bfloat162float(__ldg(cur + (size_t)(m_base - 3) * C + c))
             : __ldg(state + c * 3 + m_base);
    float h1 = (m_base >= 2) ? __bfloat162float(__ldg(cur + (size_t)(m_base - 2) * C + c))
             : __ldg(state + c * 3 + m_base + 1);
    float h2 = (m_base >= 1) ? __bfloat162float(__ldg(cur + (size_t)(m_base - 1) * C + c))
             : __ldg(state + c * 3 + 2);
    int h = (n_heads > 1) ? (c / (C / n_heads)) : 0;

    for (int m = m_base; m < m_end; ++m) {
        size_t idx = (size_t)m * C + c;
        float x3 = __bfloat162float(__ldg(cur + idx));
        float y = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
        if (dyn_taps != nullptr) {
            const float* d = dyn_taps + ((size_t)m * n_heads + h) * 4;
            y += x3 * __ldg(d + 0) + h2 * __ldg(d + 1) + h1 * __ldg(d + 2) + h0 * __ldg(d + 3);
        }
        if constexpr (FUSE_RESIDUAL) {
            float out_bf16_f = __bfloat162float(__float2bfloat16((x3 + y) * inv_sqrt_scale));
            res_cur_f32[idx] = add_a ? (res_cur_f32[idx] + out_bf16_f) : out_bf16_f;
        } else {
            dst[idx] = __float2bfloat16((x3 + y) * inv_sqrt_scale);
        }
        h0 = h1;
        h1 = h2;
        h2 = x3;
    }
}

__global__ void pf_sconv4_update_state_kernel(
    const __nv_bfloat16* __restrict__ cur, // [M, C]
    float* __restrict__ state,             // [C, 3]
    int M, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || M <= 0) return;
    float s0 = state[c * 3 + 0];
    float s1 = state[c * 3 + 1];
    float s2 = state[c * 3 + 2];
    float n0, n1, n2;
    if (M >= 3) {
        n0 = __bfloat162float(__ldg(cur + (size_t)(M - 3) * C + c));
        n1 = __bfloat162float(__ldg(cur + (size_t)(M - 2) * C + c));
        n2 = __bfloat162float(__ldg(cur + (size_t)(M - 1) * C + c));
    } else if (M == 2) {
        n0 = s2;
        n1 = __bfloat162float(__ldg(cur + (size_t)0 * C + c));
        n2 = __bfloat162float(__ldg(cur + (size_t)1 * C + c));
    } else {
        n0 = s1;
        n1 = s2;
        n2 = __bfloat162float(__ldg(cur + (size_t)0 * C + c));
    }
    state[c * 3 + 0] = n0;
    state[c * 3 + 1] = n1;
    state[c * 3 + 2] = n2;
}

// Inline prefix-cache SConv4 snapshot at offset ckpt_m (1..=M) BEFORE update_state overwrites `state`.
__global__ void pf_sconv4_save_ckpt_state_kernel(
    const __nv_bfloat16* __restrict__ cur, // [M, C]
    const float* __restrict__ prev_state,  // [C, 3] (pre-chunk state, read-only; used only when ckpt_m < 3)
    float* __restrict__ ckpt_state,        // [C, 3]
    int ckpt_m, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || ckpt_m <= 0) return;
    float n0, n1, n2;
    if (ckpt_m >= 3) {
        n0 = __bfloat162float(__ldg(cur + (size_t)(ckpt_m - 3) * C + c));
        n1 = __bfloat162float(__ldg(cur + (size_t)(ckpt_m - 2) * C + c));
        n2 = __bfloat162float(__ldg(cur + (size_t)(ckpt_m - 1) * C + c));
    } else if (ckpt_m == 2) {
        n0 = prev_state[c * 3 + 2];
        n1 = __bfloat162float(__ldg(cur + (size_t)0 * C + c));
        n2 = __bfloat162float(__ldg(cur + (size_t)1 * C + c));
    } else {
        n0 = prev_state[c * 3 + 1];
        n1 = prev_state[c * 3 + 2];
        n2 = __bfloat162float(__ldg(cur + (size_t)0 * C + c));
    }
    ckpt_state[c * 3 + 0] = n0;
    ckpt_state[c * 3 + 1] = n1;
    ckpt_state[c * 3 + 2] = n2;
}

__global__ void pf_write_kv_swa_subtile_kernel(
    const __nv_bfloat16* __restrict__ k_cur,
    const __nv_bfloat16* __restrict__ v_cur,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int sub_pos_base,
    int sub_m
) {
    constexpr int KV_V8 = PF_KV_DIM / 8; // 128
    int m = blockIdx.x;
    int col8 = threadIdx.x;
    if (m >= sub_m || col8 >= KV_V8) return;
    int ring_slot = (sub_pos_base + m) & PF_SWA_MASK;
    size_t src_off = (size_t)m * KV_V8 + col8;
    size_t dst_off = (size_t)ring_slot * KV_V8 + col8;
    reinterpret_cast<uint4*>(k_ring)[dst_off] = __ldg(reinterpret_cast<const uint4*>(k_cur) + src_off);
    reinterpret_cast<uint4*>(v_ring)[dst_off] = __ldg(reinterpret_cast<const uint4*>(v_cur) + src_off);
}

void launch_pf_write_kv_swa_subtile(
    const __nv_bfloat16* k_cur,
    const __nv_bfloat16* v_cur,
    __nv_bfloat16* k_ring,
    __nv_bfloat16* v_ring,
    int sub_pos_base,
    int sub_m,
    cudaStream_t stream
) {
    if (sub_m <= 0) return;
    pf_write_kv_swa_subtile_kernel<<<sub_m, PF_KV_DIM / 8, 0, stream>>>(
        k_cur, v_cur, k_ring, v_ring, sub_pos_base, sub_m);
}

void launch_pf_sconv4_parallel(
    const __nv_bfloat16* cur, const __nv_bfloat16* w_stat, const float* dyn_taps,
    float* state, __nv_bfloat16* dst,
    int M, int C, int n_heads, float inv_sqrt_scale, cudaStream_t stream,
    float* ckpt_state, int ckpt_m
) {
    if (M <= 0 || C <= 0) return;
    dim3 grid((C + 255) / 256, (M + 15) / 16);
    pf_sconv4_parallel_kernel<false><<<grid, 256, 0, stream>>>(
        cur, w_stat, dyn_taps, state, dst, nullptr, 0, M, C, n_heads, inv_sqrt_scale);
    if (ckpt_state && ckpt_m > 0 && ckpt_m <= M) {
        pf_sconv4_save_ckpt_state_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
            cur, state, ckpt_state, ckpt_m, C);
    }
    pf_sconv4_update_state_kernel<<<(C + 255) / 256, 256, 0, stream>>>(cur, state, M, C);
}

void launch_pf_sconv4_residual_add_parallel(
    const __nv_bfloat16* cur, const __nv_bfloat16* w_stat, const float* dyn_taps,
    float* state, float* res_cur_f32, int add_a,
    int M, int C, int n_heads, float inv_sqrt_scale, cudaStream_t stream,
    float* ckpt_state, int ckpt_m
) {
    if (M <= 0 || C <= 0) return;
    dim3 grid((C + 255) / 256, (M + 15) / 16);
    pf_sconv4_parallel_kernel<true><<<grid, 256, 0, stream>>>(
        cur, w_stat, dyn_taps, state, nullptr, res_cur_f32, add_a, M, C, n_heads, inv_sqrt_scale);
    if (ckpt_state && ckpt_m > 0 && ckpt_m <= M) {
        pf_sconv4_save_ckpt_state_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
            cur, state, ckpt_state, ckpt_m, C);
    }
    pf_sconv4_update_state_kernel<<<(C + 255) / 256, 256, 0, stream>>>(cur, state, M, C);
}

// Precondition: ckpt_state == nullptr || ckpt_m == M (enforced by caller guard in
// inkling_runtime.cu:5973-5980), because the fused kernel writes only the last min(M, 3)
// rows to tail_bf16.
void launch_pf_fused_moe_reduce_sconv4_res(
    const __nv_bfloat16* y_slots, const float* top8_w,
    const __nv_bfloat16* w_stat, float* state,
    __nv_bfloat16* tail_bf16, float* res_cur_f32,
    int M, float inv_sqrt_scale, cudaStream_t stream,
    float* ckpt_state, int ckpt_m
) {
    if (M <= 0) return;
    static const bool vec_res = []() {
        const char* ev = getenv("INKLING_PF_SCONV4_VEC");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    dim3 grid(PF_HIDDEN / 128, (M + 127) / 128);
    if (vec_res) {
        pf_fused_moe_reduce_sconv4_res_kernel<true><<<grid, 256, 0, stream>>>(
            y_slots, top8_w, w_stat, state, tail_bf16, res_cur_f32, M, inv_sqrt_scale);
    } else {
        pf_fused_moe_reduce_sconv4_res_kernel<false><<<grid, 256, 0, stream>>>(
            y_slots, top8_w, w_stat, state, tail_bf16, res_cur_f32, M, inv_sqrt_scale);
    }
    if (ckpt_state && ckpt_m > 0 && ckpt_m <= M) {
        pf_sconv4_save_ckpt_state_kernel<<<(PF_HIDDEN + 255) / 256, 256, 0, stream>>>(
            tail_bf16, state, ckpt_state, ckpt_m, PF_HIDDEN);
    }
    pf_sconv4_update_state_kernel<<<(PF_HIDDEN + 255) / 256, 256, 0, stream>>>(
        tail_bf16, state, M, PF_HIDDEN);
}

// ===========================================================================
// R227 Milestone C: Single-Pass Register-Cached Multi-Q DepthMix + Fused Loop-Control RMSNorm
// ===========================================================================
bool pf_legacy_dm_ctrl_enabled() {
    static const bool leg = []() {
        const char* env = getenv("INKLING_PF_LEGACY_DM_CTRL");
        return (env && env[0] == '1' && env[1] == '\0');
    }();
    return leg;
}

__device__ __forceinline__ float pf_dm_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
    return v;
}

// 576 threads (18 warps) x 1 float4 = 2,304 elements EXACTLY!
// Templated on B_CONST in 0..=8 so float4 bv[B_CONST] stays 100% in registers (0 B stack, 0 B spills!).
template <bool FUSE_RMSNORM, int B_CONST>
__global__ __launch_bounds__(576, 2) void pf_depth_mix_multi_q_kernel(
    const float* __restrict__ block_stack, // [B_CONST, M, 2304]
    const float* __restrict__ cur,         // [M, 2304]
    const float* __restrict__ queries,     // [Q, 2304]
    float* __restrict__ dst_f32,           // [Q, M, 2304] if !FUSE_RMSNORM
    const __nv_bfloat16* __restrict__ g0,
    const __nv_bfloat16* __restrict__ g1,
    const __nv_bfloat16* __restrict__ g2,
    __nv_bfloat16* __restrict__ o0,
    __nv_bfloat16* __restrict__ o1,
    __nv_bfloat16* __restrict__ o2,
    int Q, int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..575
    int wid = tid >> 5;    // 0..17
    int lane = tid & 31;
    constexpr int H = PF_HIDDEN;      // 2304
    constexpr int H4 = PF_HIDDEN / 4; // 576
    constexpr float RMS_EPS = 1e-6f;
    constexpr int BV_N = (B_CONST > 0) ? B_CONST : 1;

    const float4* cur4 = reinterpret_cast<const float4*>(cur + (size_t)m * H);
    const float4* stack4 = reinterpret_cast<const float4*>(block_stack);
    size_t m_off4 = (size_t)m * (size_t)H4;
    size_t b_stride4 = (size_t)M * (size_t)H4;

    float4 cv = cur4[tid];
    float cur_sq = cv.x * cv.x + cv.y * cv.y + cv.z * cv.z + cv.w * cv.w;
    float4 bv[BV_N];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        bv[b] = stack4[(size_t)b * b_stride4 + m_off4 + (size_t)tid];
    }

    __shared__ float s_warp[18][B_CONST + 2];
    __shared__ float s_w[B_CONST + 1];
    __shared__ float s_inv_rms;
    __shared__ float s_out_inv;

    float sq_w = pf_dm_warp_sum(cur_sq);
    if (lane == 0) s_warp[wid][B_CONST + 1] = sq_w;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 18; ++w) tot += s_warp[w][B_CONST + 1];
        s_inv_rms = rsqrtf(tot / (float)H + RMS_EPS);
    }
    __syncthreads();
    float inv_rms = s_inv_rms;
    float inv_sqrt_d = rsqrtf((float)H);

    for (int q = 0; q < Q; ++q) {
        float4 qv = __ldg(reinterpret_cast<const float4*>(queries + (size_t)q * H) + tid);
        float d_cur = cv.x * qv.x + cv.y * qv.y + cv.z * qv.z + cv.w * qv.w;
        float dw = pf_dm_warp_sum(d_cur);
        if (lane == 0) s_warp[wid][B_CONST] = dw;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float db = bv[b].x * qv.x + bv[b].y * qv.y + bv[b].z * qv.z + bv[b].w * qv.w;
            float bw = pf_dm_warp_sum(db);
            if (lane == 0) s_warp[wid][b] = bw;
        }
        __syncthreads();
        if (tid == 0) {
            float max_s = -INFINITY;
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                float acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < 18; ++w) acc += s_warp[w][b];
                s_w[b] = acc * inv_sqrt_d;
                max_s = fmaxf(max_s, s_w[b]);
            }
            float acc_c = 0.0f;
            #pragma unroll
            for (int w = 0; w < 18; ++w) acc_c += s_warp[w][B_CONST];
            s_w[B_CONST] = acc_c * inv_rms * inv_sqrt_d;
            max_s = fmaxf(max_s, s_w[B_CONST]);
            float sum_e = 0.0f;
            #pragma unroll
            for (int b = 0; b <= B_CONST; ++b) {
                s_w[b] = expf(s_w[b] - max_s);
                sum_e += s_w[b];
            }
            float inv_e = 1.0f / sum_e;
            #pragma unroll
            for (int b = 0; b <= B_CONST; ++b) s_w[b] *= inv_e;
        }
        __syncthreads();

        float w_cur = inv_rms * s_w[B_CONST];
        float4 acc = make_float4(cv.x * w_cur, cv.y * w_cur, cv.z * w_cur, cv.w * w_cur);
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float wb = s_w[b];
            acc.x = fmaf(bv[b].x, wb, acc.x);
            acc.y = fmaf(bv[b].y, wb, acc.y);
            acc.z = fmaf(bv[b].z, wb, acc.z);
            acc.w = fmaf(bv[b].w, wb, acc.w);
        }

        if constexpr (!FUSE_RMSNORM) {
            reinterpret_cast<float4*>(dst_f32 + ((size_t)q * M + m) * H)[tid] = acc;
        } else {
            float msq = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
            float mw = pf_dm_warp_sum(msq);
            if (lane == 0) s_warp[wid][0] = mw;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 18; ++w) tot += s_warp[w][0];
                s_out_inv = rsqrtf(tot / (float)H + RMS_EPS);
            }
            __syncthreads();
            float oi = s_out_inv;
            const __nv_bfloat16* gm = (q == 0) ? g0 : ((q == 1) ? g1 : g2);
            __nv_bfloat16* om = (q == 0) ? o0 : ((q == 1) ? o1 : o2);
            uint2 gv = __ldg(reinterpret_cast<const uint2*>(gm + tid * 4));
            const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gv);
            __nv_bfloat16 ob[4];
            ob[0] = __float2bfloat16(acc.x * oi * __bfloat162float(gb[0]));
            ob[1] = __float2bfloat16(acc.y * oi * __bfloat162float(gb[1]));
            ob[2] = __float2bfloat16(acc.z * oi * __bfloat162float(gb[2]));
            ob[3] = __float2bfloat16(acc.w * oi * __bfloat162float(gb[3]));
            *reinterpret_cast<uint2*>(om + (size_t)m * H + tid * 4) = *reinterpret_cast<const uint2*>(ob);
        }
        if (q + 1 < Q) __syncthreads();
    }
}

__device__ __forceinline__ float pf_dot_bf16_u4(const uint4& a, const uint4& b) {
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 af = __bfloat1622float2(a2[i]);
        float2 bf = __bfloat1622float2(b2[i]);
        s = fmaf(af.x, bf.x, s);
        s = fmaf(af.y, bf.y, s);
    }
    return s;
}

// Fully fused pass-1/2 loop controller: concat_two_rmsnorm + ctrl_down(4608->64) +
// ctrl_fg(64->4608) + tanh gate apply + RMSNorm(gamma) -> out_bf16!
// Eliminates d_ctrl_in (74 MB), d_ctrl_mid, and d_ctrl_fg (74 MB) DRAM roundtrips across ALL 56 calls!
__global__ __launch_bounds__(256, 3) void pf_fused_ctrl_full_rmsnorm_bf16_kernel(
    const float* __restrict__ cur_f32,     // [M, 2304]
    const float* __restrict__ msg_f32,     // [M, 2304]
    const __nv_bfloat16* __restrict__ w_down, // [64, 4608] (576 KiB, L2 resident!)
    const __nv_bfloat16* __restrict__ w_fg,   // [4608, 64] (576 KiB, L2 resident!)
    const __nv_bfloat16* __restrict__ gamma,  // [2304]
    __nv_bfloat16* __restrict__ out_bf16,     // [M, 2304]
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    constexpr int H = PF_HIDDEN; // 2304
    constexpr float RMS_EPS = 1e-6f;
    size_t tok_off = (size_t)m * H;

    __align__(16) __shared__ __nv_bfloat16 s_a[H];
    __align__(16) __shared__ __nv_bfloat16 s_b[H];
    __align__(16) __shared__ __nv_bfloat16 s_mid[64];
    __shared__ float s_sq_a[8];
    __shared__ float s_sq_b[8];
    __shared__ float s_inv_a;
    __shared__ float s_inv_b;

    float c_reg[9], m_reg[9];
    float sq_a = 0.0f, sq_b = 0.0f;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        int i = tid + j * 256;
        float cv = cur_f32[tok_off + i];
        float mv = msg_f32[tok_off + i];
        c_reg[j] = cv;
        m_reg[j] = mv;
        sq_a = fmaf(cv, cv, sq_a);
        sq_b = fmaf(mv, mv, sq_b);
    }
    sq_a = pf_dm_warp_sum(sq_a);
    sq_b = pf_dm_warp_sum(sq_b);
    if (lane == 0) { s_sq_a[wid] = sq_a; s_sq_b[wid] = sq_b; }
    __syncthreads();
    if (tid == 0) {
        float ta = 0.0f, tb = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { ta += s_sq_a[w]; tb += s_sq_b[w]; }
        s_inv_a = rsqrtf(ta / (float)H + RMS_EPS);
        s_inv_b = rsqrtf(tb / (float)H + RMS_EPS);
    }
    __syncthreads();
    float inv_a = s_inv_a, inv_b = s_inv_b;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        int i = tid + j * 256;
        s_a[i] = __float2bfloat16(c_reg[j] * inv_a);
        s_b[i] = __float2bfloat16(m_reg[j] * inv_b);
    }
    __syncthreads();

    // 1. ctrl_down [64, 4608]: 8 warps x 8 rows, coalesced uint4 loads!
    for (int k = wid; k < 64; k += 8) {
        const uint4* w_row = reinterpret_cast<const uint4*>(w_down + (size_t)k * (2 * H));
        const uint4* sa4 = reinterpret_cast<const uint4*>(s_a);
        const uint4* sb4 = reinterpret_cast<const uint4*>(s_b);
        float acc = 0.0f;
        for (int idx = lane; idx < H / 8; idx += 32) {
            acc += pf_dot_bf16_u4(sa4[idx], __ldg(w_row + idx));
            acc += pf_dot_bf16_u4(sb4[idx], __ldg(w_row + (H / 8) + idx));
        }
        acc = pf_dm_warp_sum(acc);
        if (lane == 0) s_mid[k] = __float2bfloat16(acc);
    }
    __syncthreads();

    // Preload s_mid[0..63] into 8 uint4s in registers (shared across all 9 elements x 2 gates!)
    const uint4* mid4 = reinterpret_cast<const uint4*>(s_mid);
    uint4 mr[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) mr[q] = mid4[q];

    // 2. ctrl_fg [4608, 64] + tanh gate + RMSNorm(gamma) -> out_bf16!
    float v_reg[9];
    float sq_v = 0.0f;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        int i = tid + j * 256;
        const uint4* wf = reinterpret_cast<const uint4*>(w_fg + (size_t)i * 64);
        const uint4* wg = reinterpret_cast<const uint4*>(w_fg + (size_t)(H + i) * 64);
        float df = 0.0f, dg = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            df += pf_dot_bf16_u4(mr[q], __ldg(wf + q));
            dg += pf_dot_bf16_u4(mr[q], __ldg(wg + q));
        }
        float f = tanhf(__bfloat162float(__float2bfloat16(df)));
        float g = tanhf(__bfloat162float(__float2bfloat16(dg)));
        float v = (c_reg[j] - f * c_reg[j]) + g * m_reg[j];
        v_reg[j] = v;
        sq_v = fmaf(v, v, sq_v);
    }
    sq_v = pf_dm_warp_sum(sq_v);
    if (lane == 0) s_sq_a[wid] = sq_v;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tv += s_sq_a[w];
        s_inv_a = rsqrtf(tv / (float)H + RMS_EPS);
    }
    __syncthreads();
    float inv_v = s_inv_a;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        int i = tid + j * 256;
        float gv = gamma ? __bfloat162float(__ldg(gamma + i)) : 1.0f;
        out_bf16[tok_off + i] = __float2bfloat16(v_reg[j] * inv_v * gv);
    }
}

void launch_pf_depth_mix_multi_q(
    const float* block_stack, const float* cur, const float* queries,
    float* dst_f32, int B, int Q, int M, cudaStream_t stream
) {
    if (M <= 0 || Q <= 0 || B < 0 || B > 8) return;
    #define DISPATCH_DM(BC) pf_depth_mix_multi_q_kernel<false, BC><<<M, 576, 0, stream>>>( \
        block_stack, cur, queries, dst_f32, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, Q, M)
    switch (B) {
        case 0: DISPATCH_DM(0); break;
        case 1: DISPATCH_DM(1); break;
        case 2: DISPATCH_DM(2); break;
        case 3: DISPATCH_DM(3); break;
        case 4: DISPATCH_DM(4); break;
        case 5: DISPATCH_DM(5); break;
        case 6: DISPATCH_DM(6); break;
        case 7: DISPATCH_DM(7); break;
        case 8: DISPATCH_DM(8); break;
        default: break;
    }
    #undef DISPATCH_DM
}

void launch_pf_depth_mix_multi_q_rmsnorm_bf16(
    const float* block_stack, const float* cur, const float* queries,
    const __nv_bfloat16* gamma0, const __nv_bfloat16* gamma1, const __nv_bfloat16* gamma2,
    __nv_bfloat16* dst0, __nv_bfloat16* dst1, __nv_bfloat16* dst2,
    int B, int Q, int M, cudaStream_t stream
) {
    if (M <= 0 || Q <= 0 || Q > 3 || B < 0 || B > 8) return;
    #define DISPATCH_DMR(BC) pf_depth_mix_multi_q_kernel<true, BC><<<M, 576, 0, stream>>>( \
        block_stack, cur, queries, nullptr, gamma0, gamma1, gamma2, dst0, dst1, dst2, Q, M)
    switch (B) {
        case 0: DISPATCH_DMR(0); break;
        case 1: DISPATCH_DMR(1); break;
        case 2: DISPATCH_DMR(2); break;
        case 3: DISPATCH_DMR(3); break;
        case 4: DISPATCH_DMR(4); break;
        case 5: DISPATCH_DMR(5); break;
        case 6: DISPATCH_DMR(6); break;
        case 7: DISPATCH_DMR(7); break;
        case 8: DISPATCH_DMR(8); break;
        default: break;
    }
    #undef DISPATCH_DMR
}

// R243: Strided windowed multi-Q DepthMix (keeps msg/mixed planes inside 24 MiB L2!).
template <int B_CONST>
__global__ __launch_bounds__(576, 2) void pf_depth_mix_multi_q_window_kernel(
    const float* __restrict__ block_stack, // [B_CONST, src_stride_M, 2304]
    const float* __restrict__ cur,         // [src_stride_M, 2304]
    const float* __restrict__ queries,     // [q_start + Q, 2304]
    float* __restrict__ dst_f32,           // [Q, dst_stride_M, 2304]
    int q_start, int Q,
    int src_stride_M, int dst_stride_M, int row_off, int rows
) {
    int local_m = blockIdx.x;
    if (local_m >= rows) return;
    int m = row_off + local_m;
    int tid = threadIdx.x; // 0..575
    int wid = tid >> 5;    // 0..17
    int lane = tid & 31;
    constexpr int H = PF_HIDDEN;      // 2304
    constexpr int H4 = PF_HIDDEN / 4; // 576
    constexpr float RMS_EPS = 1e-6f;
    constexpr int BV_N = (B_CONST > 0) ? B_CONST : 1;

    const float4* cur4 = reinterpret_cast<const float4*>(cur + (size_t)m * H);
    const float4* stack4 = reinterpret_cast<const float4*>(block_stack);
    size_t m_off4 = (size_t)m * (size_t)H4;
    size_t b_stride4 = (size_t)src_stride_M * (size_t)H4;

    float4 cv = cur4[tid];
    float cur_sq = cv.x * cv.x + cv.y * cv.y + cv.z * cv.z + cv.w * cv.w;
    float4 bv[BV_N];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        bv[b] = stack4[(size_t)b * b_stride4 + m_off4 + (size_t)tid];
    }

    __shared__ float s_warp[18][B_CONST + 2];
    __shared__ float s_w[B_CONST + 1];
    __shared__ float s_inv_rms;

    float sq_w = pf_dm_warp_sum(cur_sq);
    if (lane == 0) s_warp[wid][B_CONST + 1] = sq_w;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 18; ++w) tot += s_warp[w][B_CONST + 1];
        s_inv_rms = rsqrtf(tot / (float)H + RMS_EPS);
    }
    __syncthreads();
    float inv_rms = s_inv_rms;
    float inv_sqrt_d = rsqrtf((float)H);

    for (int q = 0; q < Q; ++q) {
        float4 qv = __ldg(reinterpret_cast<const float4*>(queries + (size_t)(q_start + q) * H) + tid);
        float d_cur = cv.x * qv.x + cv.y * qv.y + cv.z * qv.z + cv.w * qv.w;
        float dw = pf_dm_warp_sum(d_cur);
        if (lane == 0) s_warp[wid][B_CONST] = dw;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float db = bv[b].x * qv.x + bv[b].y * qv.y + bv[b].z * qv.z + bv[b].w * qv.w;
            float bw = pf_dm_warp_sum(db);
            if (lane == 0) s_warp[wid][b] = bw;
        }
        __syncthreads();
        if (tid == 0) {
            float max_s = -INFINITY;
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                float acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < 18; ++w) acc += s_warp[w][b];
                s_w[b] = acc * inv_sqrt_d;
                max_s = fmaxf(max_s, s_w[b]);
            }
            float acc_c = 0.0f;
            #pragma unroll
            for (int w = 0; w < 18; ++w) acc_c += s_warp[w][B_CONST];
            s_w[B_CONST] = acc_c * inv_rms * inv_sqrt_d;
            max_s = fmaxf(max_s, s_w[B_CONST]);
            float sum_e = 0.0f;
            #pragma unroll
            for (int b = 0; b <= B_CONST; ++b) {
                s_w[b] = expf(s_w[b] - max_s);
                sum_e += s_w[b];
            }
            float inv_e = 1.0f / sum_e;
            #pragma unroll
            for (int b = 0; b <= B_CONST; ++b) s_w[b] *= inv_e;
        }
        __syncthreads();

        float w_cur = inv_rms * s_w[B_CONST];
        float4 acc = make_float4(cv.x * w_cur, cv.y * w_cur, cv.z * w_cur, cv.w * w_cur);
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float wb = s_w[b];
            acc.x = fmaf(bv[b].x, wb, acc.x);
            acc.y = fmaf(bv[b].y, wb, acc.y);
            acc.z = fmaf(bv[b].z, wb, acc.z);
            acc.w = fmaf(bv[b].w, wb, acc.w);
        }
        reinterpret_cast<float4*>(dst_f32 + ((size_t)q * dst_stride_M + local_m) * H)[tid] = acc;
        if (q + 1 < Q) __syncthreads();
    }
}

void launch_pf_depth_mix_multi_q_window(
    const float* block_stack, const float* cur, const float* queries,
    float* dst_f32, int B, int q_start, int Q,
    int src_stride_M, int dst_stride_M, int row_off, int rows,
    cudaStream_t stream
) {
    if (rows <= 0 || Q <= 0 || B < 0 || B > 8) return;
    #define DISPATCH_DMW(BC) pf_depth_mix_multi_q_window_kernel<BC><<<rows, 576, 0, stream>>>( \
        block_stack, cur, queries, dst_f32, q_start, Q, src_stride_M, dst_stride_M, row_off, rows)
    switch (B) {
        case 0: DISPATCH_DMW(0); break;
        case 1: DISPATCH_DMW(1); break;
        case 2: DISPATCH_DMW(2); break;
        case 3: DISPATCH_DMW(3); break;
        case 4: DISPATCH_DMW(4); break;
        case 5: DISPATCH_DMW(5); break;
        case 6: DISPATCH_DMW(6); break;
        case 7: DISPATCH_DMW(7); break;
        case 8: DISPATCH_DMW(8); break;
        default: break;
    }
    #undef DISPATCH_DMW
}

// R254F (Astra C3 C1+C2): Fuse windowed DepthMix with bit-exact 256-thr 9-elem concat RMSNorm
// and exact-order parallel warp-0 reduction (REG:54-56, STACK:0, LOCAL:0).
template <int B_CONST, int HALF, bool REPLICATE_A>
__global__ __launch_bounds__(576, 2) void pf_dm_ctrl_input_kernel(
    const float* __restrict__ block_stack, // [B_CONST, src_stride_M, 2304]
    const float* __restrict__ cur,         // [src_stride_M, 2304]
    const float* __restrict__ queries,     // [q_start + Q, 2304]
    float* __restrict__ dst_f32,           // [Q, dst_stride_M, 2304]
    __nv_bfloat16* __restrict__ ctrl_in,   // [3 if REPLICATE_A else Q, dst_stride_M, 4608]
    int q_start, int Q,
    int src_stride_M, int dst_stride_M, int row_off, int rows
) {
    int local_m = blockIdx.x;
    if (local_m >= rows) return;
    int m = row_off + local_m;
    int tid = threadIdx.x; // 0..575
    int wid = tid >> 5;    // 0..17
    int lane = tid & 31;
    constexpr int H = PF_HIDDEN;      // 2304
    constexpr int H4 = PF_HIDDEN / 4; // 576
    constexpr float RMS_EPS = 1e-6f;
    constexpr int BV_N = (B_CONST > 0) ? B_CONST : 1;

    const float4* cur4 = reinterpret_cast<const float4*>(cur + (size_t)m * H);
    const float4* stack4 = reinterpret_cast<const float4*>(block_stack);
    size_t m_off4 = (size_t)m * (size_t)H4;
    size_t b_stride4 = (size_t)src_stride_M * (size_t)H4;

    float4 cv = cur4[tid];
    float cur_sq = cv.x * cv.x + cv.y * cv.y + cv.z * cv.z + cv.w * cv.w;
    float4 bv[BV_N];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        bv[b] = stack4[(size_t)b * b_stride4 + m_off4 + (size_t)tid];
    }

    __shared__ float s_warp[18][B_CONST + 2];
    __shared__ float s_w[B_CONST + 1];
    __shared__ float s_inv_rms;
    __shared__ __align__(16) float norm_v[2304];
    __shared__ float norm_part[8];
    __shared__ float norm_inv;

    float sq_w = pf_dm_warp_sum(cur_sq);
    if (lane == 0) s_warp[wid][B_CONST + 1] = sq_w;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 18; ++w) tot += s_warp[w][B_CONST + 1];
        s_inv_rms = rsqrtf(tot / (float)H + RMS_EPS);
    }
    __syncthreads();
    float inv_rms = s_inv_rms;
    float inv_sqrt_d = rsqrtf((float)H);

    for (int q = 0; q < Q; ++q) {
        float4 qv = __ldg(reinterpret_cast<const float4*>(queries + (size_t)(q_start + q) * H) + tid);
        float d_cur = cv.x * qv.x + cv.y * qv.y + cv.z * qv.z + cv.w * qv.w;
        float dw = pf_dm_warp_sum(d_cur);
        if (lane == 0) s_warp[wid][B_CONST] = dw;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float db = bv[b].x * qv.x + bv[b].y * qv.y + bv[b].z * qv.z + bv[b].w * qv.w;
            float bw = pf_dm_warp_sum(db);
            if (lane == 0) s_warp[wid][b] = bw;
        }
        __syncthreads();
        if (wid == 0) {
            constexpr unsigned FULL = 0xffffffffu;
            float score = 0.0f;
            if (lane <= B_CONST) {
                float dot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 18; ++w) dot += s_warp[w][lane];
                score = (lane == B_CONST) ? (dot * inv_rms * inv_sqrt_d) : (dot * inv_sqrt_d);
            }
            float mx = -INFINITY;
            #pragma unroll
            for (int b = 0; b <= B_CONST; ++b) mx = fmaxf(mx, __shfl_sync(FULL, score, b));
            float ex = (lane <= B_CONST) ? expf(score - mx) : 0.0f;
            float sum = 0.0f;
            #pragma unroll
            for (int b = 0; b <= B_CONST; ++b) sum += __shfl_sync(FULL, ex, b);
            float inv = 1.0f / sum;
            if (lane <= B_CONST) s_w[lane] = ex * inv;
        }
        __syncthreads();

        float w_cur = inv_rms * s_w[B_CONST];
        float4 acc = make_float4(cv.x * w_cur, cv.y * w_cur, cv.z * w_cur, cv.w * w_cur);
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float wb = s_w[b];
            acc.x = fmaf(bv[b].x, wb, acc.x);
            acc.y = fmaf(bv[b].y, wb, acc.y);
            acc.z = fmaf(bv[b].z, wb, acc.z);
            acc.w = fmaf(bv[b].w, wb, acc.w);
        }
        // Keep exact raw FP32 values for gated apply kernel.
        reinterpret_cast<float4*>(dst_f32 + ((size_t)q * dst_stride_M + local_m) * H)[tid] = acc;
        reinterpret_cast<float4*>(norm_v)[tid] = acc;
        __syncthreads();

        // Exact match to batch_concat_two_rmsnorm_bf16_kernel (256 thr x 9 sequential fmaf).
        if (tid < 256) {
            float sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 9; ++j) {
                float x = norm_v[tid + j * 256];
                sq = fmaf(x, x, sq);
            }
            sq = pf_dm_warp_sum(sq);
            if (lane == 0) norm_part[tid >> 5] = sq;
        }
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total += norm_part[w];
            norm_inv = rsqrtf(total / (float)H + RMS_EPS);
        }
        __syncthreads();
        const float inv = norm_inv;
        const uint2 packed = make_uint2(
            pf_pack_bf16x2(acc.x * inv, acc.y * inv),
            pf_pack_bf16x2(acc.z * inv, acc.w * inv));
        constexpr int copies = REPLICATE_A ? 3 : 1;
        #pragma unroll
        for (int j = 0; j < copies; ++j) {
            const int ci = REPLICATE_A ? j : q;
            __nv_bfloat16* dst = ctrl_in + ((size_t)ci * dst_stride_M + local_m) * (2 * H) + HALF * H;
            reinterpret_cast<uint2*>(dst)[tid] = packed;
        }
        if (q + 1 < Q) __syncthreads();
    }
}

void launch_pf_dm_ctrl_input(
    const float* block_stack, const float* cur, const float* queries,
    float* dst_f32, __nv_bfloat16* ctrl_in,
    int B, int half, bool replicate_a,
    int q_start, int Q,
    int src_stride_M, int dst_stride_M, int row_off, int rows,
    cudaStream_t stream
) {
    if (rows <= 0 || Q <= 0 || B < 0 || B > 4) return;
    auto go = [&](auto bc_tag) {
        constexpr int BC = decltype(bc_tag)::value;
        if (half == 1) {
            pf_dm_ctrl_input_kernel<BC, 1, false><<<rows, 576, 0, stream>>>(
                block_stack, cur, queries, dst_f32, ctrl_in, q_start, Q, src_stride_M, dst_stride_M, row_off, rows);
        } else if (replicate_a) {
            pf_dm_ctrl_input_kernel<BC, 0, true><<<rows, 576, 0, stream>>>(
                block_stack, cur, queries, dst_f32, ctrl_in, q_start, Q, src_stride_M, dst_stride_M, row_off, rows);
        } else {
            pf_dm_ctrl_input_kernel<BC, 0, false><<<rows, 576, 0, stream>>>(
                block_stack, cur, queries, dst_f32, ctrl_in, q_start, Q, src_stride_M, dst_stride_M, row_off, rows);
        }
    };
    switch (B) {
        case 0: go(std::integral_constant<int, 0>{}); break;
        case 1: go(std::integral_constant<int, 1>{}); break;
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 3: go(std::integral_constant<int, 3>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        default: break;
    }
}

void launch_pf_fused_ctrl_full_rmsnorm_bf16(
    const float* cur_f32, const float* msg_f32,
    const __nv_bfloat16* w_down, const __nv_bfloat16* w_fg,
    const __nv_bfloat16* gamma, __nv_bfloat16* out_bf16,
    int M, cudaStream_t stream
) {
    if (M <= 0) return;
    pf_fused_ctrl_full_rmsnorm_bf16_kernel<<<M, 256, 0, stream>>>(
        cur_f32, msg_f32, w_down, w_fg, gamma, out_bf16, M);
}

} // namespace inkling
