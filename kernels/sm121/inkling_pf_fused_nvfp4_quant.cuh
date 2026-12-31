// Adapted from Frankengine / ingine / fngine (via spark-plug @ 4d9ee1bf, Apache-2.0)
// third_party/native/src/kernels/prefill/wgemm.cu:197-232, 571-585, 1176-1187.
// Copyright 2026 Alexintosh and contributors (Frankengine), Copyright 2026 satellitedown (ingine).
// Licensed under the Apache License, Version 2.0. See THIRD_PARTY_NOTICES.md.
//
// Modifications (Apache-2.0 §4(b) notice):
//   - Adapted quantize_nvfp4_tile and the atom.acq_rel last-CTA barrier for inkling-gb10's
//     __half PF_INTER=1152 W13 output layout (72 x 16-element blocks).
//   - Preserves 0-ULP bitwise parity with pf_quant_to_nvfp4_row_kernel across all three
//     FourOverSix modes (use_46 = 0, 1, 2) using inkling-gb10's exact UE4M3/E2M1 helpers.
//   - Resets tile_done[tile_idx] = 0 inside the final CTA so steady-state launches require
//     zero per-layer cudaMemsetAsync calls.
//   - Enabled by default inside pf_wgemm_nvfp4_w13_wl_kernel<true>
//     (INKLING_PF_WGEMM_FUSED_QUANT=0, INKLING_PF_WGEMM_FUSED_DISCARD=0 kill-switches).
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace inkling {

struct PfFusedNvfp4QuantArgs {
    uint32_t* tile_done;      // nullptr disables fusion (zero overhead)
    uint8_t*  inter_fp4;      // [n_pairs, PF_INTER / 2]
    uint8_t*  inter_sc;       // [n_pairs, PF_INTER / 16]
    float*    inter_rscale;   // [n_pairs]
    int       use_46;         // 0: legacy 6*448, 1: 4/6 MAE (6*448), 2: 4/6 MAE (6*256)
    int       n_tiles_n;      // gridDim.x (CTAs sharing each worklist tile)
    int       discard_l2;     // 1 enables discard.global.L2 on sm_100+ after staging
};

__device__ __forceinline__ uint8_t pf_fq_cvt_f32x2_to_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest));
#else
    (void)lo; (void)hi;
    return 0u;
#endif
}

__device__ __forceinline__ uint8_t pf_fq_encode_ue4m3(float x) {
    float c = fminf(fmaxf(x, 0.0f), 448.0f);
    __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(s & 0x7Fu);
}

__device__ __forceinline__ float pf_fq_decode_fp8_e4m3(uint8_t raw) {
    __nv_fp8_storage_t s = raw;
    return __half2float(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));
}

__device__ __forceinline__ __half2 pf_fq_decode_e2m1x2_h2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2raw = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed), __NV_E2M1);
    return static_cast<__half2>(h2raw);
#else
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return __floats2half2_rn(kLut[packed & 0x0F], kLut[(packed >> 4) & 0x0F]);
#endif
}

// Last-CTA claim using PTX atom.acq_rel.gpu.global.add.u32.
// Caller MUST execute __syncthreads() after its global stores and OUTSIDE any warp guard
// before calling this helper. All CTAs sharing tile_idx must call this unconditionally.
__device__ __forceinline__ bool pf_fused_nvfp4_claim_last_cta(
    uint32_t* tile_done,
    int tile_idx,
    int n_tiles_n
) {
    __shared__ int is_last_cta;
    if (threadIdx.x == 0) {
        unsigned prev = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        // PTX acq_rel.gpu publishes all preceding CTA global stores to the final CTA.
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(prev)
                     : "l"(tile_done + tile_idx)
                     : "memory");
#else
        prev = atomicAdd(tile_done + tile_idx, 1u);
#endif
        bool last = (static_cast<int>(prev) + 1 == n_tiles_n);
        is_last_cta = last ? 1 : 0;
        if (last) {
            // Reset for next kernel launch on the same stream (zero per-layer memset!).
            // No other CTA in this launch accesses tile_done[tile_idx] after prev+1 == n_tiles_n.
            tile_done[tile_idx] = 0u;
        }
    }
    __syncthreads();
    return is_last_cta != 0;
}

// Per-row FP16 -> NVFP4 quantization inside the final W13 CTA (1 row per warp;
// production instantiates WARPS=8 -> 18,432 B SMEM, default template WARPS=16 -> 36,864 B SMEM).
// Bit-exact to pf_quant_to_nvfp4_row_kernel<__half, K_DIM, USE_46_MAE, USE_46_AMAX256, false>.
// Requires smem capacity >= WARPS * K_DIM * sizeof(__half).
template <int K_DIM, bool USE_46_MAE, bool USE_46_AMAX256, int WARPS = 16>
__device__ __forceinline__ void pf_fused_nvfp4_quant_tile_impl(
    const __half* __restrict__ inter_h,
    uint8_t* smem,
    const PfFusedNvfp4QuantArgs& fq,
    int pb,
    int n_rows
) {
    constexpr int NUM_VEC = K_DIM / 8;     // 144 uint4s for K_DIM=1152
    constexpr int NUM_BLK = K_DIM / 16;    // 72 16-elem blocks
    constexpr int L2_LINES = (K_DIM * static_cast<int>(sizeof(__half))) / 128; // 18
    static_assert(K_DIM % 64 == 0 && L2_LINES <= 32, "K_DIM must be multiple of 64 and <= 2048 elems");

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint4* staged = reinterpret_cast<uint4*>(smem) + warp * NUM_VEC;
    constexpr float RS_DENOM = USE_46_AMAX256 ? (6.0f * 256.0f) : (6.0f * 448.0f);

    for (int row = warp; row < n_rows; row += WARPS) {
        const size_t pair = static_cast<size_t>(pb + row);
        const uint4* src = reinterpret_cast<const uint4*>(inter_h + pair * K_DIM);
        float rmax = 0.0f;
        for (int i = lane; i < NUM_VEC; i += 32) {
            // __ldcg bypasses L1 so writes from sibling CTAs are always read fresh after acq_rel.
            const uint4 v = __ldcg(src + i);
            staged[i] = v;
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(h2[j]);
                rmax = fmaxf(rmax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        __syncwarp();

// Policy note: discard.global.L2 is NOT gated by INKLING_L2_HINTS (build.rs sets
// -DINKLING_L2_HINTS=0 on CUDA < 13.4 only for createpolicy.L2::evict_first helpers in
// inkling_l2.cuh). discard.global.L2 is supported on sm_100+ / CUDA 13.0 and is controlled
// independently at runtime by INKLING_PF_WGEMM_FUSED_DISCARD=0/1.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
        if (fq.discard_l2 && lane < L2_LINES) {
            const uint8_t* line = reinterpret_cast<const uint8_t*>(src) + lane * 128;
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(line) : "memory");
        }
#endif

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, o));
        }
        const float rs = fmaxf(rmax, 1e-12f) / RS_DENOM;
        if (lane == 0) fq.inter_rscale[pair] = rs;
        const float inv_6rs = 1.0f / (6.0f * rs);
        const float inv_4rs = 1.0f / (4.0f * rs);

        uint2* out_codes = reinterpret_cast<uint2*>(fq.inter_fp4 + pair * (K_DIM / 2));
        uint8_t* out_sc = fq.inter_sc + pair * NUM_BLK;

        for (int b = lane; b < NUM_BLK; b += 32) {
            const uint4 v0 = staged[2 * b + 0];
            const uint4 v1 = staged[2 * b + 1];
            const __half2* h2_0 = reinterpret_cast<const __half2*>(&v0);
            const __half2* h2_1 = reinterpret_cast<const __half2*>(&v1);
            float vals[16];
            float mx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __half22float2(h2_0[j]);
                float2 f1 = __half22float2(h2_1[j]);
                vals[2 * j]         = f0.x;
                vals[2 * j + 1]     = f0.y;
                vals[8 + 2 * j]     = f1.x;
                vals[8 + 2 * j + 1] = f1.y;
                mx = fmaxf(mx, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                mx = fmaxf(mx, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }

            uint8_t sc6_u8 = pf_fq_encode_ue4m3(mx * inv_6rs);
            float sc6_f = pf_fq_decode_fp8_e4m3(sc6_u8) * rs;
            float inv_sc6 = (sc6_f > 0.0f) ? (1.0f / sc6_f) : 0.0f;
            uint32_t lo6 = 0u, hi6 = 0u;
            float mae6 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t p_lo = pf_fq_cvt_f32x2_to_e2m1x2(vals[2 * j] * inv_sc6, vals[2 * j + 1] * inv_sc6);
                uint8_t p_hi = pf_fq_cvt_f32x2_to_e2m1x2(vals[8 + 2 * j] * inv_sc6, vals[8 + 2 * j + 1] * inv_sc6);
                lo6 |= static_cast<uint32_t>(p_lo) << (8 * j);
                hi6 |= static_cast<uint32_t>(p_hi) << (8 * j);
                if constexpr (USE_46_MAE) {
                    float2 d_lo = __half22float2(pf_fq_decode_e2m1x2_h2(p_lo));
                    float2 d_hi = __half22float2(pf_fq_decode_e2m1x2_h2(p_hi));
                    mae6 += fabsf(vals[2 * j]         - d_lo.x * sc6_f);
                    mae6 += fabsf(vals[2 * j + 1]     - d_lo.y * sc6_f);
                    mae6 += fabsf(vals[8 + 2 * j]     - d_hi.x * sc6_f);
                    mae6 += fabsf(vals[8 + 2 * j + 1] - d_hi.y * sc6_f);
                }
            }

            uint8_t best_sc = sc6_u8;
            uint32_t best_lo = lo6, best_hi = hi6;

            if constexpr (USE_46_MAE) {
                uint8_t sc4_u8 = pf_fq_encode_ue4m3(mx * inv_4rs);
                if (sc4_u8 != sc6_u8) {
                    float sc4_f = pf_fq_decode_fp8_e4m3(sc4_u8) * rs;
                    float inv_sc4 = (sc4_f > 0.0f) ? (1.0f / sc4_f) : 0.0f;
                    uint32_t lo4 = 0u, hi4 = 0u;
                    float mae4 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t p_lo = pf_fq_cvt_f32x2_to_e2m1x2(vals[2 * j] * inv_sc4, vals[2 * j + 1] * inv_sc4);
                        uint8_t p_hi = pf_fq_cvt_f32x2_to_e2m1x2(vals[8 + 2 * j] * inv_sc4, vals[8 + 2 * j + 1] * inv_sc4);
                        lo4 |= static_cast<uint32_t>(p_lo) << (8 * j);
                        hi4 |= static_cast<uint32_t>(p_hi) << (8 * j);
                        float2 d_lo = __half22float2(pf_fq_decode_e2m1x2_h2(p_lo));
                        float2 d_hi = __half22float2(pf_fq_decode_e2m1x2_h2(p_hi));
                        mae4 += fabsf(vals[2 * j]         - d_lo.x * sc4_f);
                        mae4 += fabsf(vals[2 * j + 1]     - d_lo.y * sc4_f);
                        mae4 += fabsf(vals[8 + 2 * j]     - d_hi.x * sc4_f);
                        mae4 += fabsf(vals[8 + 2 * j + 1] - d_hi.y * sc4_f);
                    }
                    if (mae4 < mae6) {
                        best_sc = sc4_u8;
                        best_lo = lo4;
                        best_hi = hi4;
                    }
                }
            }

            out_sc[b] = best_sc;
            out_codes[b] = make_uint2(best_lo, best_hi);
        }
        __syncwarp();
    }
}

template <int K_DIM, int WARPS = 16>
__device__ __forceinline__ void pf_fused_nvfp4_quant_tile(
    const __half* __restrict__ inter_h,
    uint8_t* smem,
    const PfFusedNvfp4QuantArgs& fq,
    int pb,
    int n_rows
) {
    if (fq.use_46 == 2) {
        pf_fused_nvfp4_quant_tile_impl<K_DIM, true, true, WARPS>(inter_h, smem, fq, pb, n_rows);
    } else if (fq.use_46 == 1) {
        pf_fused_nvfp4_quant_tile_impl<K_DIM, true, false, WARPS>(inter_h, smem, fq, pb, n_rows);
    } else {
        pf_fused_nvfp4_quant_tile_impl<K_DIM, false, false, WARPS>(inter_h, smem, fq, pb, n_rows);
    }
}

}  // namespace inkling
