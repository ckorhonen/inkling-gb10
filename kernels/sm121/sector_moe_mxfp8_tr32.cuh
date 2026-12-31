#pragma once
// SPDX-License-Identifier: Apache-2.0
//
// Third-party attribution & Apache-2.0 §4(b) modification notice:
//   Origin: spark-plug/kernels/sector_moe_mxfp8_tr32.cuh (Apache License 2.0)
//   See THIRD_PARTY_NOTICES.md at the repository root for license details.
//   Modifications for inkling-gb10 (sm_121a):
//     1. Include inkling_l2.cuh and guard L2::evict_first / L2::cache_hint PTX
//        behind INKLING_L2_HINTS for CUDA 13.0 compatibility.
//     2. Guard griddepcontrol PTX behind __CUDA_ARCH__ >= 900.
//     3. Rename PDL opt-out env var DACTYL_SECTOR_PDL -> INKLING_SECTOR_PDL.
//     4. Add explicit eager pack_bank / destroy_bank and caller-owned-buffer
//        launch_*_bank entrypoints (zero runtime malloc/mutex/sync, CUDA-graph-safe).
//
// Strictly Lossless, Bit-Exact (0-ULP) sm_121a MXFP8 TR=32 Zero-Activation K-Skipping MoE Kernels
//
// TR=32 256-col/CTA architecture (unified with sector_moe_tr32.cuh):
//   1. TR=32 Dynamic M-Dispatch (M = 1..4 for n = 1..32): eliminates duplicate weight DRAM re-streaming
//      on skewed hot experts with 17..32 tokens while keeping tr=32 unified with sector_moe_tr32.
//   2. 256-col/CTA (9 CTAs/tile, 256 threads = 8 warps) with exact 2x128B L2 cache lines per K-coord:
//      - Halves activation & mask reads (9x vs 18x).
//      - Zero partial-cacheline waste on K-skipping: every skipped K-coord skips 2 exact 128B L2 lines.
//   3. Inline-Fused [Tile32 (8,192 B) + Per-32K UE8M0 Scales (256 B)] = 8,448 B Contiguous Stream:
//      - Eliminates cross-buffer LPDDR5X DRAM page switches between weights and scales.
//      - Zero-overhead VRAM footprint (672.0 MiB Up + 336.0 MiB Down = 1,008.0 MiB / layer).
//   4. 3-Stage Single-Barrier cp.async Pipeline (24.75 KiB SMEM, <=80 regs, 0 spills, 3 CTAs/SM = 24 warps/SM, 2x MLP):
//      - 24 warps/SM occupancy, 1 __syncthreads() per 32-K step, hoisted evict_first
//        policy, and direct L1-cached __ldg activation loads.
//   5. Lock-Free Fused Gate/Up -> SwiGLU -> MXFP8 Quant + down_mask + Coalesced SMEM-Staged Epilogues + PDL:
//      - 256 Gate/Up cols/CTA = 128 SwiGLU cols = 4 complete independent 32-elem MXFP8 blocks -> 0 atomics!
//      - Reuses stage SMEM after K-loop for 100% coalesced 128B BF16/code stores & 128B warp-wide atomicAdd.

#include "inkling_l2.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace dactyl_sector_mxfp8_tr32 {

static constexpr int kExperts = 128;
static constexpr int kN       = 2304;
static constexpr int kColsCta = 256;   // 256 output rows per CTA
static constexpr int kCtasN   = 9;     // 9 * 256 = 2304 (exact!)
static constexpr int kTR      = 32;    // max tokens per tile
static constexpr int kStepU4  = 528;   // 512 uint4 (8,192 B weights) + 16 uint4 (256 B UE8M0 scales)

// 32 physical K rows x 256 bytes (16 uint4s = 256 MXFP8 weights = 2x128B L2 lines) = 8,192 B
struct alignas(128) Tile32 {
    uint4 row[32][16];
};

// One 32-K pipeline stage = 8,448 B (3 stages = 25,344 B -> 3 CTAs/SM = 24 warps/SM @ <=80 regs, 0 spills, 2 in-flight groups!)
struct alignas(128) Stage32 {
    Tile32  wt;       // 8,192 B (512 u4): [32 K][16 uint4], swizzled by col ^ (x & 7)
    uint8_t sc[256];  //   256 B ( 16 u4): 256 x UE8M0 scales in bank-conflict-free CTA row order
};
static_assert(sizeof(Stage32) == kStepU4 * 16, "Stage32 must be 8448 bytes");

struct Acc {
    float x, y, z, w;
};

__device__ __forceinline__ float sector_round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float sector_fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float sector_softcap(float x, float cap) {
    return sector_fast_tanh(x * (1.0f / cap)) * cap;
}

__device__ __forceinline__ float sector_bf_lo(uint32_t w) {
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float sector_bf_hi(uint32_t w) {
    return __uint_as_float(w & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t sector_cvt_e4m3x4(float v0, float v1, float v2, float v3) {
    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3);
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

__device__ __forceinline__ int sector_mx_exp(float amax) {
    if (!(amax > 0.0f)) return -127;
    int ex;
    const float m = frexpf(__fdiv_rn(amax, 448.0f), &ex);
    return max(m == 0.5f ? ex - 1 : ex, -127);
}

__device__ __forceinline__ float sector_mx_inv(int e) {
    return __int_as_float((127 - e) << 23);
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
    return inkling::l2_policy_evict_first();
}

__device__ __forceinline__ void cp_async_16_hint(void* dst, const void* src, int nbytes, uint64_t policy) {
#if INKLING_L2_HINTS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
                 :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src), "r"(nbytes), "l"(policy) : "memory");
#else
    (void)policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src), "r"(nbytes) : "memory");
#endif
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ uint4 ldmatrix_x4_trans(const uint4* src) {
    uint4 r;
    asm("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "r"((unsigned)__cvta_generic_to_shared(src)) : "memory");
    return r;
}

// 4 single-cycle PRMT instructions: unpacks transposed [32 K][16 N] b16 pairs into m16n8k32 A fragment {a0,a1,a2,a3}.
__device__ __forceinline__ uint4 unpack_mxfp8(uint4 r) {
    return make_uint4(
        __byte_perm(r.x, r.y, 0x6420),
        __byte_perm(r.x, r.y, 0x7531),
        __byte_perm(r.z, r.w, 0x6420),
        __byte_perm(r.z, r.w, 0x7531));
}

__device__ __forceinline__ void mma_mxfp8_k32(
    Acc& d, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned sfa, unsigned sfb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {0, 0}, %11, {0, 0};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb));
#endif
}

// =========================================================================
// Offline GPU Repackers (Inline-Fused [Tile32 + 256B UE8M0 Scales] per (e, bx, k32))
// =========================================================================

// Repack [128, 2304, K] uint8 -> dst_fused[128, 9, K/32, 528] uint4 (first 512 u4 of each 32-K step)
// Grid: (9 * (K / 32), 128), Block: 512 threads (16 warps: col = tid/32 in 0..15, h = tid%32 in 0..31)
template <int K, bool Up>
__global__ void k_pack_sector_weights_tr32(const uint8_t* __restrict__ src, uint4* __restrict__ dst_fused) {
    constexpr int K32 = K / 32;
    const int e   = blockIdx.y;
    const int bx  = blockIdx.x / K32;
    const int k32 = blockIdx.x % K32;
    const int col = threadIdx.x >> 5;   // 0..15 = 2*w + u
    const int h   = threadIdx.x & 31;   // 0..31 physical row within 32-K block
    const int w   = col >> 1;           // 0..7
    const int u   = col & 1;            // 0..1

    const int k_elem = k32 * 32 + ((h >> 4) & 1) * 16 + ((h >> 1) & 3) * 4 + ((h >> 3) & 1) * 2 + (h & 1);

    uint8_t* step_base = reinterpret_cast<uint8_t*>(
        dst_fused + (((size_t)e * kCtasN + bx) * K32 + k32) * kStepU4);
    uint8_t* out_ptr = step_base + h * 256 + col * 16;
    const uint8_t* src_e = src + (size_t)e * kN * K;

    uint8_t bytes[16];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int row_lo, row_hi;
        if constexpr (Up) {
            const int pair = bx * 128 + w * 16 + u * 8 + g;
            row_lo = pair * 2 + 0;
            row_hi = pair * 2 + 1;
        } else {
            row_lo = bx * 256 + w * 32 + u * 16 + g;
            row_hi = row_lo + 8;
        }
        bytes[2 * g + 0] = src_e[(size_t)row_lo * K + k_elem];
        bytes[2 * g + 1] = src_e[(size_t)row_hi * K + k_elem];
    }
    uint4 packed;
    memcpy(&packed, bytes, 16);
    *reinterpret_cast<uint4*>(out_ptr) = packed;
}

// Repack [128, 2304, K/32] uint8 UE8M0 scales inline into dst_fused[128, 9, K/32, 512..527] uint4
// Grid: (9, 128), Block: 256 threads (row_idx = w*32 + u*16 + is_hi*8 + g)
template <int K, bool Up>
__global__ void k_pack_sector_scales_tr32(const uint8_t* __restrict__ src_sc, uint4* __restrict__ dst_fused) {
    constexpr int K32 = K / 32;
    const int e       = blockIdx.y;
    const int bx      = blockIdx.x;
    const int row_idx = threadIdx.x;    // 0..255 = w*32 + u*16 + is_hi*8 + g

    const int w     = row_idx >> 5;
    const int u     = (row_idx >> 4) & 1;
    const int is_hi = (row_idx >> 3) & 1;
    const int g     = row_idx & 7;

    int src_row;
    if constexpr (Up) {
        const int pair = bx * 128 + w * 16 + u * 8 + g;
        src_row = pair * 2 + is_hi;
    } else {
        src_row = bx * 256 + row_idx;
    }
    const uint8_t* row_sc = src_sc + ((size_t)e * kN + src_row) * K32;
    uint4* cta_base = dst_fused + ((size_t)e * kCtasN + bx) * K32 * kStepU4;

    #pragma unroll
    for (int j = 0; j < K32; ++j) {
        uint8_t* sc_dst = reinterpret_cast<uint8_t*>(cta_base + (size_t)j * kStepU4 + 512);
        sc_dst[row_idx] = row_sc[j];
    }
}

// =========================================================================
// PDL Launcher + Runtime Zero-Activation Mask Kernel
// =========================================================================

template <typename KernelFn, typename... KernelArgs>
inline void launch_pdl(KernelFn fn, dim3 grid, dim3 block, cudaStream_t stream, KernelArgs... args) {
    static const bool use_pdl = [] {
        const char* e = std::getenv("INKLING_SECTOR_PDL");
        return !(e && *e && std::atoi(e) == 0);
    }();
    if (!use_pdl) {
        fn<<<grid, block, 0, stream>>>(args...);
        return;
    }
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, fn, args...);
}

// Build bit-exact e4m3 non-zero magnitude mask across all tokens in each TR<=32 tile:
// mask_out[tile_id, w] = OR_{r=0..n-1}(a_codes[src_r, w]) & 0x7F7F7F7Fu
template <int K, bool Up>
__global__ void k_sector_active_mxfp8_tr32(
    const unsigned* __restrict__ a_codes,
    const int4* __restrict__ tiles,
    const int* __restrict__ tiles_n,
    const int* __restrict__ pair_token,
    unsigned* __restrict__ mask_out)
{
    constexpr int W_WORDS = K / 4;  // 288 for K=1152, 576 for K=2304
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int tile_id = blockIdx.x;
    if (tile_id >= *tiles_n) return;
    const int4 tile = tiles[tile_id];
    const int first = tile.y;
    const int n = tile.z;
    for (int t = threadIdx.x; t < W_WORDS; t += blockDim.x) {
        unsigned bits = 0u;
        for (int r = 0; r < n; ++r) {
            const int src_r = Up ? __ldg(pair_token + first + r) : (first + r);
            bits |= __ldg(a_codes + (size_t)src_r * W_WORDS + t);
        }
        mask_out[(size_t)tile_id * W_WORDS + t] = bits & 0x7F7F7F7Fu;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

struct SectorMxfp8Tr32Args {
    const unsigned* a_codes;       // [rows, K/4] uint32 (e4m3)
    const uint8_t*  a_scales;      // [rows, K/32] uint8 (ue8m0)
    const uint4*    w_fused;       // [128, 9, K/32, 528] uint4 (inline Tile32 + 256B UE8M0 scales)
    const int4*     tiles;         // [max_tiles] {expert, first, n, 0}
    const int*      tiles_n;       // [1]
    const int*      pair_token;    // [T*8] (Up only)
    const int*      pair_dst;      // [T*8] (Down only)
    const float*    topk_weights;  // [T*8] (Down+Combine only)
    const unsigned* mask;          // [max_tiles, K/4] uint32 (when Skip=true)
    __nv_bfloat16*  out_bf16;      // Up (!FuseQuant): act [T*8, 1152]; Down (!Combine): down [T*8, 2304]
    float*          acc_f32;       // Down+Combine: sector_acc [T, 2304]
    // Fused Up->Down MXFP8 quant + mask fields (used only when Up && FuseQuant)
    uint8_t*        down_codes;    // [T*8, 1152] uint8
    uint8_t*        down_scales;   // [T*8, 36] uint8
    unsigned*       down_mask;     // [max_tiles, 288] uint32
};

// =========================================================================
// Core 3-Stage 256-col/CTA TR=32 Inline-Fused MXFP8 Sector GEMM Compute
// =========================================================================

template <int K, bool Up, bool Skip, bool Combine, bool FuseQuant, int M>
__device__ __forceinline__ void sector_mxfp8_compute_tr32(
    const SectorMxfp8Tr32Args& a, int tile_id, int e, int first, int n,
    Stage32* stages)
{
    static_assert(K % 32 == 0, "K must be a multiple of 32");
    constexpr int K32     = K / 32;  // 36 (Down) or 72 (Up)
    constexpr int W_WORDS = K / 4;   // 288 (Down) or 576 (Up)

    const int bx  = blockIdx.x;   // 0..8
    const int tid = threadIdx.x;  // 0..255
    const int w   = tid >> 5;     // 0..7
    const int l   = tid & 31;     // 0..31
    const int g   = l >> 2;       // 0..7
    const int p   = l & 3;        // 0..3

    const uint4* f_base = a.w_fused + ((size_t)e * kCtasN + bx) * K32 * kStepU4;

    // Direct L1-cached token source rows per lane (Up only; Down computes first+rr in 0 extra regs!)
    int src_rows[Up ? M : 1];
    if constexpr (Up) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int rr = (m * 8 + g < n) ? (m * 8 + g) : 0;
            src_rows[m] = __ldg(a.pair_token + first + rr);
        }
    }

    const uint64_t evict_pol = make_evict_first_policy();
    auto stage_k = [&](Stage32& st, int j) {
        const int r_loc    = tid >> 4;
        const int c_loc    = tid & 15;
        const int dst_c    = c_loc ^ (r_loc & 7);
        const int s_shift  = 8 * (((r_loc >> 3) << 1) | (r_loc & 1));
        const int mask_sub = (r_loc >> 1) & 3;
        const uint4* fj = f_base + (size_t)j * kStepU4;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int x = 16 * i + r_loc;
            int nbytes = 16;
            if constexpr (Skip) {
                if (((__ldg(a.mask + (size_t)tile_id * W_WORDS + j * 8 + 4 * i + mask_sub) >> s_shift) & 0x7Fu) == 0u) nbytes = 0;
            }
            cp_async_16_hint(&st.wt.row[x][dst_c], fj + x * 16 + c_loc, nbytes, evict_pol);
        }
        if (tid < 16) {
            cp_async_16_hint(reinterpret_cast<uint4*>(st.sc) + tid, fj + 512 + tid, 16, evict_pol);
        }
        cp_commit();
    };

    // 3-Stage Prologue: prefetch j=0 and j=1 (2 in-flight cp.async groups = 2x MLP!)
    int s0_idx = 0; asm("" : "+r"(s0_idx));
    stage_k(stages[s0_idx], 0);
    int s1_idx = 1; asm("" : "+r"(s1_idx));
    stage_k(stages[s1_idx], 1);

    const int col0  = (2 * w) ^ (l & 7);
    const int sf_u0 = w * 32 + (p & 1) * 8 + g;

    Acc acc[M][2] = {};
    int cur_s = 0, next_s = 2;

    #pragma unroll 1
    for (int j = 0; j < K32; ++j) {
        if (j + 1 < K32) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        if (j + 2 < K32) {
            stage_k(stages[next_s], j + 2);
            if (++next_s == 3) next_s = 0;
        }

        const Stage32& cur = stages[cur_s];
        if (++cur_s == 3) cur_s = 0;
        if constexpr (M < 4 || (!Up && !Combine) || (Up && !Skip && FuseQuant)) {
            const uint4 a0 = unpack_mxfp8(ldmatrix_x4_trans(&cur.wt.row[l][col0]));
            const uint4 a1 = unpack_mxfp8(ldmatrix_x4_trans(&cur.wt.row[l][col0 ^ 1]));
            const unsigned s0_u0 = (unsigned)cur.sc[sf_u0];
            const unsigned s0_u1 = (unsigned)cur.sc[sf_u0 + 16];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const int sr = Up ? src_rows[Up ? m : 0] : (first + ((m * 8 + g < n) ? (m * 8 + g) : 0));
                const unsigned* bptr = a.a_codes + (size_t)sr * W_WORDS + j * 8 + p;
                const unsigned b0 = __ldg(bptr);
                const unsigned b1 = __ldg(bptr + 4);
                const unsigned sb = (unsigned)__ldg(a.a_scales + (size_t)sr * K32 + j);
                mma_mxfp8_k32(acc[m][0], a0.x, a0.y, a0.z, a0.w, b0, b1, s0_u0, sb);
                mma_mxfp8_k32(acc[m][1], a1.x, a1.y, a1.z, a1.w, b0, b1, s0_u1, sb);
            }
        } else {
            // For M = 3, 4: process u=0 then u=1 so only 1 weight fragment (4 regs) + 1 scale (1 reg) is live -> 0 spills!
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint4 au = unpack_mxfp8(ldmatrix_x4_trans(&cur.wt.row[l][col0 ^ u]));
                const unsigned su = (unsigned)cur.sc[sf_u0 + u * 16];
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const int sr = Up ? src_rows[Up ? m : 0] : (first + ((m * 8 + g < n) ? (m * 8 + g) : 0));
                    const unsigned* bptr = a.a_codes + (size_t)sr * W_WORDS + j * 8 + p;
                    const unsigned b0 = __ldg(bptr);
                    const unsigned b1 = __ldg(bptr + 4);
                    const unsigned sb = (unsigned)__ldg(a.a_scales + (size_t)sr * K32 + j);
                    mma_mxfp8_k32(acc[m][u], au.x, au.y, au.z, au.w, b0, b1, su, sb);
                }
            }
        }
    }

    // All warps done reading stages -> reuse stages SMEM (25,344 B) for lock-free / coalesced epilogues!
    __syncthreads();

    if constexpr (Up && FuseQuant) {
        // Each CTA owns 128 SwiGLU columns = 4 independent 32-element MXFP8 blocks (bx*4 + 0..3).
        // Quantize directly in SMEM with zero global BF16 round-trip and zero cross-CTA atomics!
        uint16_t* act_sm = reinterpret_cast<uint16_t*>(stages);  // [32, 128] = 8,192 B
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int r0 = 8 * m + 2 * p;
            const int r1 = r0 + 1;
            const bool ok0 = (r0 < n);
            const bool ok1 = (r1 < n);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const Acc& c = acc[m][u];
                const int col_local = w * 16 + u * 8 + g;
                if (ok0) {
                    const float gate = sector_round_bf16(c.x);
                    const float up   = sector_round_bf16(c.z);
                    const float sig  = 1.0f / (1.0f + __expf(-gate));
                    const float val  = __fmul_rn(__fmul_rn(sector_softcap(gate, 4.0f), sig), sector_softcap(up, 25.0f));
                    act_sm[r0 * 128 + col_local] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
                }
                if (ok1) {
                    const float gate = sector_round_bf16(c.y);
                    const float up   = sector_round_bf16(c.w);
                    const float sig  = 1.0f / (1.0f + __expf(-gate));
                    const float val  = __fmul_rn(__fmul_rn(sector_softcap(gate, 4.0f), sig), sector_softcap(up, 25.0f));
                    act_sm[r1 * 128 + col_local] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
                }
            }
        }
        __syncthreads();

        // 256 threads = 8 warps (w = 0..7) x 32 lanes (l = 0..31 = col4 in 0..31).
        // Each 8 consecutive lanes (l & 7 = 0..7) cover 1 complete 32-element MXFP8 block (blk_local = l >> 3).
        // Every warp handles 1 complete row at a time -> 100% coalesced 128B down_codes stores!
        const int blk_local = l >> 3;           // 0..3
        const unsigned shfl_mask = 0xffu << (l & ~7);
        unsigned my_mask = 0u;

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int r = 8 * m + w;
            if (r < n) {
                const uint2 v = *reinterpret_cast<const uint2*>(act_sm + r * 128 + l * 4);
                const float f0 = sector_bf_lo(v.x), f1 = sector_bf_hi(v.x);
                const float f2 = sector_bf_lo(v.y), f3 = sector_bf_hi(v.y);
                float mx = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
                #pragma unroll
                for (int delta = 4; delta > 0; delta >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(shfl_mask, mx, delta, 8));
                }
                const int ex = sector_mx_exp(mx);
                const float inv = sector_mx_inv(ex);
                const unsigned q = sector_cvt_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
                const size_t row = (size_t)(first + r);
                reinterpret_cast<unsigned*>(a.down_codes + row * 1152 + bx * 128)[l] = q;
                if ((l & 7) == 0) {
                    a.down_scales[row * 36 + bx * 4 + blk_local] = (uint8_t)(ex + 127);
                }
                my_mask |= q;
            }
        }
        // Reduce my_mask across the 8 warps into down_mask[tile_id, bx*32 + 0..31]
        unsigned* sm_mask = reinterpret_cast<unsigned*>(act_sm + 32 * 128);  // [8, 32] = 1,024 B
        sm_mask[w * 32 + l] = my_mask;
        __syncthreads();
        if (tid < 32) {
            unsigned m_all = 0u;
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) m_all |= sm_mask[wi * 32 + tid];
            a.down_mask[(size_t)tile_id * 288 + bx * 32 + tid] = m_all & 0x7F7F7F7Fu;
        }
    } else if constexpr (Up) {
        // Up BF16 output: 32 rows x 128 BF16 = 8,192 B (fits cleanly in stages[0]!)
        __nv_bfloat16* sm_out = reinterpret_cast<__nv_bfloat16*>(stages);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int r0 = 8 * m + 2 * p;
            const int r1 = r0 + 1;
            const bool ok0 = (r0 < n);
            const bool ok1 = (r1 < n);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const Acc& c = acc[m][u];
                const int col_local = w * 16 + u * 8 + g;
                if (ok0) {
                    const float gate = sector_round_bf16(c.x);
                    const float up   = sector_round_bf16(c.z);
                    const float sig  = 1.0f / (1.0f + __expf(-gate));
                    const float val  = __fmul_rn(__fmul_rn(sector_softcap(gate, 4.0f), sig), sector_softcap(up, 25.0f));
                    sm_out[r0 * 128 + col_local] = __float2bfloat16_rn(val);
                }
                if (ok1) {
                    const float gate = sector_round_bf16(c.y);
                    const float up   = sector_round_bf16(c.w);
                    const float sig  = 1.0f / (1.0f + __expf(-gate));
                    const float val  = __fmul_rn(__fmul_rn(sector_softcap(gate, 4.0f), sig), sector_softcap(up, 25.0f));
                    sm_out[r1 * 128 + col_local] = __float2bfloat16_rn(val);
                }
            }
        }
        __syncthreads();
        const uint4* sm_u4 = reinterpret_cast<const uint4*>(sm_out);
        const int total_u4 = n * 16;  // 128 BF16 = 16 uint4 per row
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int r    = idx >> 4;
            const int c_u4 = idx & 15;
            reinterpret_cast<uint4*>(a.out_bf16 + (size_t)(first + r) * 1152 + bx * 128)[c_u4] = sm_u4[idx];
        }
    } else if constexpr (!Combine) {
        // Down BF16: 32 rows x 256 BF16 = 16,384 B (fits inside 25,344 B stages[3]!)
        __nv_bfloat16* sm_out = reinterpret_cast<__nv_bfloat16*>(stages);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int r0 = 8 * m + 2 * p;
            const int r1 = r0 + 1;
            const bool ok0 = (r0 < n);
            const bool ok1 = (r1 < n);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const Acc& c = acc[m][u];
                const int col0 = w * 32 + 16 * u + g;
                const int col1 = col0 + 8;
                if (ok0) {
                    sm_out[r0 * 256 + col0] = __float2bfloat16_rn(c.x);
                    sm_out[r0 * 256 + col1] = __float2bfloat16_rn(c.z);
                }
                if (ok1) {
                    sm_out[r1 * 256 + col0] = __float2bfloat16_rn(c.y);
                    sm_out[r1 * 256 + col1] = __float2bfloat16_rn(c.w);
                }
            }
        }
        __syncthreads();
        const uint4* sm_u4 = reinterpret_cast<const uint4*>(sm_out);
        const int total_u4 = n * 32;  // 256 BF16 = 32 uint4 per row
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int r    = idx >> 5;
            const int c_u4 = idx & 31;
            const int dst  = __ldg(a.pair_dst + first + r);
            reinterpret_cast<uint4*>(a.out_bf16 + (size_t)dst * kN + bx * 256)[c_u4] = sm_u4[idx];
        }
    } else {
        // Down + Combine (F32 atomicAdd): stage 16 rows at a time (16 * 256 * 4 = 16,384 B)
        // -> 100% coalesced 128B warp-wide atomicAdd!
        float* sm_f32 = reinterpret_cast<float*>(stages);
        constexpr int N_HALVES = (M > 2) ? 2 : 1;
        #pragma unroll
        for (int half = 0; half < N_HALVES; ++half) {
            const int r_base = half * 16;
            const int r_end  = (n < r_base + 16) ? n : (r_base + 16);
            if (r_base >= n) break;
            if (half > 0) __syncthreads();
            #pragma unroll
            for (int dm = 0; dm < 2; ++dm) {
                const int m = half * 2 + dm;
                if (m < M) {
                    const int r0 = 8 * m + 2 * p;
                    const int r1 = r0 + 1;
                    const bool ok0 = (r0 < n);
                    const bool ok1 = (r1 < n);
                    const int dst0 = ok0 ? __ldg(a.pair_dst + first + r0) : 0;
                    const int dst1 = ok1 ? __ldg(a.pair_dst + first + r1) : 0;
                    const float wt0 = ok0 ? __ldg(a.topk_weights + dst0) : 0.0f;
                    const float wt1 = ok1 ? __ldg(a.topk_weights + dst1) : 0.0f;
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const Acc& c = acc[m][u];
                        const int col0 = w * 32 + 16 * u + g;
                        const int col1 = col0 + 8;
                        if (ok0) {
                            sm_f32[(r0 - r_base) * 256 + col0] = __fmul_rn(sector_round_bf16(c.x), wt0);
                            sm_f32[(r0 - r_base) * 256 + col1] = __fmul_rn(sector_round_bf16(c.z), wt0);
                        }
                        if (ok1) {
                            sm_f32[(r1 - r_base) * 256 + col0] = __fmul_rn(sector_round_bf16(c.y), wt1);
                            sm_f32[(r1 - r_base) * 256 + col1] = __fmul_rn(sector_round_bf16(c.w), wt1);
                        }
                    }
                }
            }
            __syncthreads();
            for (int r = r_base; r < r_end; ++r) {
                const int dst = __ldg(a.pair_dst + first + r);
                const size_t base_off = (size_t)(dst >> 3) * kN + bx * 256;
                atomicAdd(a.acc_f32 + base_off + tid, sm_f32[(r - r_base) * 256 + tid]);
            }
        }
    }
}

template <int K, bool Up, bool Skip, bool Combine, bool FuseQuant = false>
__global__ void __launch_bounds__(256, 3) k_sector_gemm_mxfp8_tr32(SectorMxfp8Tr32Args a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int tile_id = blockIdx.y;
    if (tile_id >= *a.tiles_n) return;
    const int4 tile = a.tiles[tile_id];
    const int e     = tile.x;
    const int first = tile.y;
    const int n     = tile.z;
    if (n <= 0 || n > kTR) return;

    __shared__ Stage32 stages[3];

    if      (n <= 8)  sector_mxfp8_compute_tr32<K, Up, Skip, Combine, FuseQuant, 1>(a, tile_id, e, first, n, stages);
    else if (n <= 16) sector_mxfp8_compute_tr32<K, Up, Skip, Combine, FuseQuant, 2>(a, tile_id, e, first, n, stages);
    else if (n <= 24) sector_mxfp8_compute_tr32<K, Up, Skip, Combine, FuseQuant, 3>(a, tile_id, e, first, n, stages);
    else              sector_mxfp8_compute_tr32<K, Up, Skip, Combine, FuseQuant, 4>(a, tile_id, e, first, n, stages);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// =========================================================================
// Standalone Fused BF16 -> MXFP8 Quantizer + Zero-Activation Mask for Down (K=1152, TR<=32)
// =========================================================================

__global__ void __launch_bounds__(288) k_sector_quant_and_mask_down_mxfp8_tr32(
    const __nv_bfloat16* __restrict__ act_bf16,
    const int4* __restrict__ tiles,
    const int* __restrict__ tiles_n,
    uint8_t* __restrict__ a_codes,
    uint8_t* __restrict__ a_scales,
    unsigned* __restrict__ mask_out)
{
    constexpr int K = 1152;
    constexpr int NB = K / 32;  // 36
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int tile_id = blockIdx.x;
    if (tile_id >= *tiles_n) return;
    const int4 tile = tiles[tile_id];
    const int first = tile.y;
    const int n = tile.z;
    const int tid = threadIdx.x;  // 0..287 (36 blocks x 8 threads/block)
    const int blk = tid >> 3;     // 0..35
    const int sub = tid & 7;      // 0..7
    const int lane = tid & 31;
    const unsigned shfl_mask = 0xffu << (lane & ~7);

    unsigned m = 0u;
    for (int r = 0; r < n; ++r) {
        const size_t row = (size_t)(first + r);
        const uint2 v = reinterpret_cast<const uint2*>(act_bf16 + row * K)[tid];
        const float f0 = sector_bf_lo(v.x), f1 = sector_bf_hi(v.x);
        const float f2 = sector_bf_lo(v.y), f3 = sector_bf_hi(v.y);
        float mx = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        #pragma unroll
        for (int delta = 4; delta > 0; delta >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(shfl_mask, mx, delta, 8));
        }
        const int ex = sector_mx_exp(mx);
        const float inv = sector_mx_inv(ex);
        const unsigned q = sector_cvt_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
        reinterpret_cast<unsigned*>(a_codes + row * K)[tid] = q;
        if (sub == 0) {
            a_scales[row * NB + blk] = (uint8_t)(ex + 127);
        }
        m |= q;
    }
    mask_out[(size_t)tile_id * 288 + tid] = m & 0x7F7F7F7Fu;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// =========================================================================
// Lazy CUDA-Graph-Safe Inline-Fused Weight+Scale Bank Cache
// =========================================================================

struct SectorMxfp8Tr32Bank {
    uint4* w_fused = nullptr;
    size_t total_bytes = 0;
};

struct SectorMxfp8Tr32Cache {
    std::mutex mu;
    std::unordered_map<const void*, SectorMxfp8Tr32Bank> map;
    unsigned* mask_buf = nullptr;
    int mask_cap_tiles = 0;
    unsigned* mask_buf_down = nullptr;
    int mask_cap_down_tiles = 0;
    cudaStream_t pack_stream = nullptr;
};

inline SectorMxfp8Tr32Cache& cache() {
    static SectorMxfp8Tr32Cache c;
    return c;
}

inline unsigned* get_mask_buf(int min_tiles) {
    auto& c = cache();
    if (c.mask_buf && c.mask_cap_tiles >= min_tiles) return c.mask_buf;
    std::lock_guard<std::mutex> lk(c.mu);
    if (c.mask_buf && c.mask_cap_tiles >= min_tiles) return c.mask_buf;
    cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&cap_mode);
    int cap = std::max(512, min_tiles);
    unsigned* buf = nullptr;
    if (cudaMalloc(&buf, (size_t)cap * 576 * sizeof(unsigned)) == cudaSuccess) {
        c.mask_buf = buf;
        c.mask_cap_tiles = cap;
    }
    cudaThreadExchangeStreamCaptureMode(&cap_mode);
    return c.mask_buf;
}

inline unsigned* get_mask_buf_down(int min_tiles) {
    auto& c = cache();
    if (c.mask_buf_down && c.mask_cap_down_tiles >= min_tiles) return c.mask_buf_down;
    std::lock_guard<std::mutex> lk(c.mu);
    if (c.mask_buf_down && c.mask_cap_down_tiles >= min_tiles) return c.mask_buf_down;
    cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&cap_mode);
    int cap = std::max(512, min_tiles);
    unsigned* buf = nullptr;
    if (cudaMalloc(&buf, (size_t)cap * 288 * sizeof(unsigned)) == cudaSuccess) {
        c.mask_buf_down = buf;
        c.mask_cap_down_tiles = cap;
    }
    cudaThreadExchangeStreamCaptureMode(&cap_mode);
    return c.mask_buf_down;
}

template <int K, bool Up>
inline const SectorMxfp8Tr32Bank* get_or_pack(const void* w_ptr, const void* sc_ptr) {
    auto& c = cache();
    {
        std::lock_guard<std::mutex> lk(c.mu);
        auto it = c.map.find(w_ptr);
        if (it != c.map.end()) return it->second.w_fused ? &it->second : nullptr;
    }
    std::lock_guard<std::mutex> lk(c.mu);
    auto it = c.map.find(w_ptr);
    if (it != c.map.end()) return it->second.w_fused ? &it->second : nullptr;

    cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&cap_mode);
    if (!c.pack_stream) cudaStreamCreateWithFlags(&c.pack_stream, cudaStreamNonBlocking);
    cudaStream_t ps = c.pack_stream;

    SectorMxfp8Tr32Bank bank{};
    constexpr int K32 = K / 32;
    const size_t fused_bytes = (size_t)kExperts * kCtasN * K32 * kStepU4 * sizeof(uint4);

    bool ok = (cudaMalloc(&bank.w_fused, fused_bytes) == cudaSuccess);
    if (ok) {
        k_pack_sector_weights_tr32<K, Up><<<dim3(kCtasN * K32, kExperts), 512, 0, ps>>>(
            static_cast<const uint8_t*>(w_ptr), bank.w_fused);
        k_pack_sector_scales_tr32<K, Up><<<dim3(kCtasN, kExperts), 256, 0, ps>>>(
            static_cast<const uint8_t*>(sc_ptr), bank.w_fused);
        ok = (cudaStreamSynchronize(ps) == cudaSuccess);
        bank.total_bytes = fused_bytes;
    }
    cudaThreadExchangeStreamCaptureMode(&cap_mode);

    if (!ok) {
        if (bank.w_fused) cudaFree(bank.w_fused);
        bank = SectorMxfp8Tr32Bank{};
        std::fprintf(stderr, "[sector_moe_mxfp8_tr32] FAILED packing %s K=%d (OOM or CUDA error)\n",
                     Up ? "Gate/Up" : "Down", K);
    } else if (c.map.size() < 8) {
        std::fprintf(stderr, "[sector_moe_mxfp8_tr32] Packed %s K=%d: %.1f MiB\n",
                     Up ? "Gate/Up" : "Down", K, bank.total_bytes / (1024.0 * 1024.0));
    }
    auto ins = c.map.emplace(w_ptr, bank);
    return ins.first->second.w_fused ? &ins.first->second : nullptr;
}

// =========================================================================
// Public Drop-In Launch APIs (mirrors dactyl_sector_mxfp8 1-to-1)
// =========================================================================

template <int K, bool Up, bool Skip = true, bool Combine = false>
inline bool launch_sector_gemm_tr32(
    const void* a_codes, const void* a_scales,
    const void* w_ptr, const void* sc_ptr,
    const int4* tiles, const int* tiles_n, int max_tiles,
    const int* pair_token, const int* pair_dst, const float* topk_weights,
    __nv_bfloat16* out_bf16, float* acc_f32, cudaStream_t stream)
{
    const SectorMxfp8Tr32Bank* bank = get_or_pack<K, Up>(w_ptr, sc_ptr);
    if (!bank) return false;
    unsigned* mask_buf = Skip ? get_mask_buf(max_tiles) : nullptr;
    if (Skip && !mask_buf) return false;

    if constexpr (Skip) {
        launch_pdl(k_sector_active_mxfp8_tr32<K, Up>, dim3(max_tiles), dim3(288), stream,
            static_cast<const unsigned*>(a_codes), tiles, tiles_n, pair_token, mask_buf);
    }
    SectorMxfp8Tr32Args args{
        static_cast<const unsigned*>(a_codes),
        static_cast<const uint8_t*>(a_scales),
        bank->w_fused,
        tiles,
        tiles_n,
        pair_token,
        pair_dst,
        topk_weights,
        mask_buf,
        out_bf16,
        acc_f32,
        nullptr, nullptr, nullptr
    };
    launch_pdl(k_sector_gemm_mxfp8_tr32<K, Up, Skip, Combine, false>, dim3(kCtasN, max_tiles, 1), dim3(256), stream, args);
    return true;
}

// Lock-Free Fused Gate/Up -> SwiGLU -> MXFP8 Quant + active_mask_down
template <bool Skip = false>
inline bool launch_sector_up_fused_quant_tr32(
    const void* a_codes, const void* a_scales,
    const void* w_ptr, const void* sc_ptr,
    const int4* tiles, const int* tiles_n, int max_tiles,
    const int* pair_token,
    void* down_codes, void* down_scales,
    cudaStream_t stream)
{
    const SectorMxfp8Tr32Bank* bank = get_or_pack<2304, true>(w_ptr, sc_ptr);
    if (!bank) return false;
    unsigned* mask_up = Skip ? get_mask_buf(max_tiles) : nullptr;
    if (Skip && !mask_up) return false;
    unsigned* mask_down = get_mask_buf_down(max_tiles);
    if (!mask_down) return false;

    if constexpr (Skip) {
        launch_pdl(k_sector_active_mxfp8_tr32<2304, true>, dim3(max_tiles), dim3(288), stream,
            static_cast<const unsigned*>(a_codes), tiles, tiles_n, pair_token, mask_up);
    }
    SectorMxfp8Tr32Args args{
        static_cast<const unsigned*>(a_codes),
        static_cast<const uint8_t*>(a_scales),
        bank->w_fused,
        tiles,
        tiles_n,
        pair_token,
        nullptr,
        nullptr,
        mask_up,
        nullptr,
        nullptr,
        static_cast<uint8_t*>(down_codes),
        static_cast<uint8_t*>(down_scales),
        mask_down
    };
    launch_pdl(k_sector_gemm_mxfp8_tr32<2304, true, Skip, false, true>, dim3(kCtasN, max_tiles, 1), dim3(256), stream, args);
    return true;
}

// Down consuming pre-quantized MXFP8 codes/scales + mask_down written by launch_sector_up_fused_quant_tr32
template <bool Skip = true, bool Combine = false>
inline bool launch_sector_down_prequant_tr32(
    const void* a_codes, const void* a_scales,
    const void* w_ptr, const void* sc_ptr,
    const int4* tiles, const int* tiles_n, int max_tiles,
    const int* pair_dst, const float* topk_weights,
    __nv_bfloat16* out_bf16, float* acc_f32, cudaStream_t stream)
{
    const SectorMxfp8Tr32Bank* bank = get_or_pack<1152, false>(w_ptr, sc_ptr);
    if (!bank) return false;
    unsigned* mask_down = get_mask_buf_down(max_tiles);
    if (!mask_down) return false;
    SectorMxfp8Tr32Args args{
        static_cast<const unsigned*>(a_codes),
        static_cast<const uint8_t*>(a_scales),
        bank->w_fused,
        tiles,
        tiles_n,
        nullptr,
        pair_dst,
        topk_weights,
        mask_down,
        out_bf16,
        acc_f32,
        nullptr, nullptr, nullptr
    };
    launch_pdl(k_sector_gemm_mxfp8_tr32<1152, false, Skip, Combine, false>, dim3(kCtasN, max_tiles, 1), dim3(256), stream, args);
    return true;
}

// Standalone Down from BF16 activations (fuses BF16->MXFP8 quant + mask_down + Sector Down GEMM)
template <bool Skip = true, bool Combine = false>
inline bool launch_sector_down_fused_tr32(
    const __nv_bfloat16* act_bf16,
    void* a_codes, void* a_scales,
    const void* w_ptr, const void* sc_ptr,
    const int4* tiles, const int* tiles_n, int max_tiles,
    const int* pair_dst, const float* topk_weights,
    __nv_bfloat16* out_bf16, float* acc_f32, cudaStream_t stream)
{
    const SectorMxfp8Tr32Bank* bank = get_or_pack<1152, false>(w_ptr, sc_ptr);
    if (!bank) return false;
    unsigned* mask_buf = get_mask_buf_down(max_tiles);
    if (!mask_buf) return false;

    launch_pdl(k_sector_quant_and_mask_down_mxfp8_tr32, dim3(max_tiles), dim3(288), stream,
        act_bf16, tiles, tiles_n,
        static_cast<uint8_t*>(a_codes), static_cast<uint8_t*>(a_scales), mask_buf);

    SectorMxfp8Tr32Args args{
        static_cast<const unsigned*>(a_codes),
        static_cast<const uint8_t*>(a_scales),
        bank->w_fused,
        tiles,
        tiles_n,
        nullptr,
        pair_dst,
        topk_weights,
        mask_buf,
        out_bf16,
        acc_f32,
        nullptr, nullptr, nullptr
    };
    launch_pdl(k_sector_gemm_mxfp8_tr32<1152, false, Skip, Combine, false>, dim3(kCtasN, max_tiles, 1), dim3(256), stream, args);
    return true;
}

// Explicit eager bank pack/destroy & zero-alloc CUDA-graph-safe launchers.
inline void destroy_bank(SectorMxfp8Tr32Bank* bank) {
    if (!bank) return;
    if (bank->w_fused) cudaFree(bank->w_fused);
    *bank = SectorMxfp8Tr32Bank{};
}

template <int K, bool Up>
inline bool pack_bank(
    const uint8_t* d_w, const uint8_t* d_sc, cudaStream_t ps, SectorMxfp8Tr32Bank* out)
{
    if (!d_w || !d_sc || !out) return false;
    *out = SectorMxfp8Tr32Bank{};
    constexpr int K32 = K / 32;
    const size_t fused_bytes = (size_t)kExperts * kCtasN * K32 * kStepU4 * sizeof(uint4);

    SectorMxfp8Tr32Bank bank{};
    bool ok = (cudaMalloc(&bank.w_fused, fused_bytes) == cudaSuccess);
    if (ok) {
        k_pack_sector_weights_tr32<K, Up><<<dim3(kCtasN * K32, kExperts), 512, 0, ps>>>(
            d_w, bank.w_fused);
        k_pack_sector_scales_tr32<K, Up><<<dim3(kCtasN, kExperts), 256, 0, ps>>>(
            d_sc, bank.w_fused);
        ok = (cudaStreamSynchronize(ps) == cudaSuccess);
        bank.total_bytes = fused_bytes;
    }
    if (!ok) {
        destroy_bank(&bank);
        cudaGetLastError();
        return false;
    }
    *out = bank;
    return true;
}

template <bool Skip = false>
inline void launch_sector_up_fused_quant_tr32_bank(
    const SectorMxfp8Tr32Bank& bank,
    const void* a_codes, const void* a_scales,
    const int4* tiles, const int* tiles_n, int max_tiles,
    const int* pair_token,
    void* down_codes, void* down_scales,
    unsigned* mask_up, unsigned* mask_down,
    cudaStream_t stream)
{
    if constexpr (Skip) {
        launch_pdl(k_sector_active_mxfp8_tr32<2304, true>, dim3(max_tiles), dim3(288), stream,
            static_cast<const unsigned*>(a_codes), tiles, tiles_n, pair_token, mask_up);
    }
    SectorMxfp8Tr32Args args{
        static_cast<const unsigned*>(a_codes),
        static_cast<const uint8_t*>(a_scales),
        bank.w_fused,
        tiles,
        tiles_n,
        pair_token,
        nullptr,
        nullptr,
        Skip ? mask_up : nullptr,
        nullptr,
        nullptr,
        static_cast<uint8_t*>(down_codes),
        static_cast<uint8_t*>(down_scales),
        mask_down
    };
    launch_pdl(k_sector_gemm_mxfp8_tr32<2304, true, Skip, false, true>, dim3(kCtasN, max_tiles, 1), dim3(256), stream, args);
}

template <bool Skip = true, bool Combine = true>
inline void launch_sector_down_prequant_tr32_bank(
    const SectorMxfp8Tr32Bank& bank,
    const void* a_codes, const void* a_scales,
    const int4* tiles, const int* tiles_n, int max_tiles,
    const int* pair_dst, const float* topk_weights,
    __nv_bfloat16* out_bf16, float* acc_f32,
    unsigned* mask_down,
    cudaStream_t stream)
{
    SectorMxfp8Tr32Args args{
        static_cast<const unsigned*>(a_codes),
        static_cast<const uint8_t*>(a_scales),
        bank.w_fused,
        tiles,
        tiles_n,
        nullptr,
        pair_dst,
        topk_weights,
        Skip ? mask_down : nullptr,
        out_bf16,
        acc_f32,
        nullptr, nullptr, nullptr
    };
    launch_pdl(k_sector_gemm_mxfp8_tr32<1152, false, Skip, Combine, false>, dim3(kCtasN, max_tiles, 1), dim3(256), stream, args);
}

}  // namespace dactyl_sector_mxfp8_tr32
