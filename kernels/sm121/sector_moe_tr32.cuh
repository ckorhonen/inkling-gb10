#pragma once
// SPDX-License-Identifier: Apache-2.0
//
// Third-party attribution & Apache-2.0 §4(b) modification notice:
//   Origin: spark-plug/kernels/sector_moe_tr32.cuh (Apache License 2.0)
//   See THIRD_PARTY_NOTICES.md at the repository root for license details.
//   Modifications for inkling-gb10 (sm_121a):
//     1. Include inkling_l2.cuh and guard L2::evict_first / L2::cache_hint PTX
//        behind INKLING_L2_HINTS for CUDA 13.0 compatibility.
//     2. Guard griddepcontrol PTX behind __CUDA_ARCH__ >= 900.
//     3. Rename PDL opt-out env var DACTYL_SECTOR_PDL -> INKLING_SECTOR_PDL.
//     4. Add fail-closed bounds checks on raw-scale fallback count/offset in
//        Crimp packing.
//     5. Add explicit eager pack_bank / destroy_bank and caller-owned-buffer
//        launch_*_bank entrypoints (zero runtime malloc/mutex/sync, CUDA-graph-safe).
//
// Strictly Lossless, Bit-Exact (0-ULP) sm_121a NVFP4 TR=32 Zero-Activation K-Skipping MoE Kernels
//
// High-efficiency GB10 DRAM architecture for T=1..64:
//   1. TR=32 Dynamic M-Dispatch (M = 1..4 for n = 1..32): eliminates duplicate weight DRAM re-streaming
//      on skewed hot experts with 17..64 tokens while preserving identical tiles & K-skipping on n<=16.
//   2. 256-col/CTA (9 CTAs/tile, 256 threads = 8 warps) with exact 128-byte L2 cache line per K-coord:
//      - Halves activation & mask reads (9x vs 18x; 4x vs cutlass_native 36x) and tile_done atomics.
//      - Zero partial-cacheline waste on K-skipping: every skipped K-coord skips an exact 128B L2 line.
//   3. Inline-Fused [Tile64 (8,192 B) + Per-64K 5-Bit Crimp Scales (640 B)] = 8,832 B Contiguous Stream:
//      - Eliminates cross-buffer LPDDR5X DRAM page switches between weights and scales.
//      - Compact 32 KB L1/L2-resident bias header for all 128 experts + branchless 6-op Crimp decode.
//      - Compact VRAM footprint (349.3 MiB Up, 174.7 MiB Down).
//   4. 2-Stage Single-Barrier cp.async Pipeline (17.7 KB SMEM, 80 regs, 0 spills, 3 CTAs/SM = 24 warps/SM):
//      - 24 warps/SM occupancy, 1 __syncthreads() per 64-K step, hoisted evict_first
//        policy, and direct L1-cached __ldg activation loads (avoiding cp.async.cg L1 bypass).
//   5. Coalesced SMEM-Staged Epilogue + Parallel 2-Row Fused NVFP4 Quant + Down Mask (256 threads):
//      - Reuses stage SMEM after K-loop for 100% coalesced uint4 BF16 stores and 128B warp-wide atomicAdd.
//      - Last of 9 CTAs quantizes 2 rows in parallel (half the loop iterations & barriers), 0-ULP bit-exact.

#include "inkling_l2.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace dactyl_sector_moe_tr32 {

static constexpr int kExperts = 128;
static constexpr int kN       = 2304;
static constexpr int kColsCta = 256;   // 256 output rows per CTA
static constexpr int kCtasN   = 9;     // 9 * 256 = 2304 (exact!)
static constexpr int kTiles64 = 36;    // 36 * 64 = 2304 (4 scale tiles per CTA)
static constexpr int kTR      = 32;    // max tokens per tile
static constexpr int kStepU4  = 552;   // 512 uint4 (8,192 B weights) + 40 uint4 (640 B Crimp scales)

// 64 physical K rows x 128 bytes (8 uint4s = 256 NVFP4 weights) = 8,192 B (exact 128B L2 line per K-coord!)
struct alignas(128) Tile64 {
    uint4 row[64][8];
};

// One 64-K pipeline stage = 8,832 B (2 stages = 17,664 B -> 3 CTAs/SM = 24 warps/SM @ 80 regs, 0 spills!)
struct alignas(128) Stage64 {
    Tile64   wt;            // 8,192 B (512 u4): [64 K][8 uint4], swizzled by col ^ (x & 7)
    uint32_t sc_lo4[128];   //   512 B ( 32 u4): 256 x uint16_t (low 4 bits of 4 deltas per row)
    uint32_t sc_hi1[32];    //   128 B (  8 u4): 128 x uint8_t  (high 1 bit of 4 deltas, 2 rows/byte)
};
static_assert(sizeof(Stage64) == kStepU4 * 16, "Stage64 must be 8832 bytes");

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

__device__ __forceinline__ uint4 unpack_sector(uint4 r) {
    unsigned a = __byte_perm(r.x, r.y, 0x6420);
    unsigned b = __byte_perm(r.z, r.w, 0x6420);
    unsigned c = __byte_perm(r.x, r.y, 0x7531);
    unsigned d = __byte_perm(r.z, r.w, 0x7531);
    constexpr unsigned lo = 0x0f0f0f0fu, hi = ~lo;
    return make_uint4(
        (a & lo) | ((b << 4) & hi),
        ((a >> 4) & lo) | (b & hi),
        (c & lo) | ((d << 4) & hi),
        ((c >> 4) & lo) | (d & hi));
}

__device__ __forceinline__ void mma_nvfp4_k64(
    Acc& d, unsigned x, unsigned y, unsigned z, unsigned w,
    unsigned b0, unsigned b1, unsigned sa, unsigned sb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {0,0}, %11, {0,0};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(x), "r"(y), "r"(z), "r"(w), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#endif
}

// Branchless 6-op 5-bit Crimp scale decode from per-step SMEM (lo4[256] + hi1[128])
__device__ __forceinline__ unsigned decode_crimp_tr32(
    const uint16_t* lo4, const uint8_t* hi1, const unsigned* sw_raw,
    int bias, int j, int r_cta, int sf)
{
    if (bias < 0) return __ldg(sw_raw + (size_t)64 * j + sf);
    const unsigned lo   = (unsigned)lo4[r_cta];
    const unsigned u    = __byte_perm(lo, 0u, 0x1100);
    const unsigned d_lo = (u & 0x000f000fu) | ((u >> 4) & 0x0f000f00u);
    const unsigned h4   = ((unsigned)hi1[r_cta >> 1] >> ((r_cta & 1) * 4)) & 0xFu;
    return (d_lo | ((h4 * 0x02040810u) & 0x10101010u)) + (unsigned)bias;
}

__device__ __forceinline__ uint8_t sector_f2e4m3_inline(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(x, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float sector_e4m3_to_f_inline(uint8_t b) {
    __nv_fp8_e4m3 fp8;
    fp8.__x = b;
    return float(fp8);
}

__device__ __forceinline__ uint32_t sector_pack8_e2m1_inline(const float (&v)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t r;
    asm("{\n"
        ".reg .b8 t0, t1, t2, t3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 t0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 t1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 t2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 t3, %8, %7;\n"
        "mov.b32 %0, {t0, t1, t2, t3};\n"
        "}"
        : "=r"(r)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return r;
#else
    return 0u;
#endif
}

// =========================================================================
// Offline GPU Repackers (Inline-Fused [Tile64 + 640B Crimp] per (e, bx, j))
// =========================================================================

// Repack [128, 2304, K/2] uint8 -> fused[128, 9, G, 552] uint4 (first 512 u4 of each step)
// Grid: (9 * (K / 32), 128), Block: 256 threads (8 warps: w = tid/32, h = tid%32)
template <int K, bool Up>
__global__ void k_pack_sector_weights_tr32(const uint8_t* __restrict__ src, uint4* __restrict__ dst_fused) {
    constexpr int K2  = K / 2;
    constexpr int K32 = K / 32;
    constexpr int G   = K / 64;
    const int e   = blockIdx.y;
    const int bx  = blockIdx.x / K32;
    const int k32 = blockIdx.x % K32;
    const int j   = k32 >> 1;          // 0..G-1
    const int sub = k32 & 1;           // 0 or 1 (32 rows each inside 64-row step)
    const int w   = threadIdx.x >> 5;  // 0..7
    const int h   = threadIdx.x & 31;  // 0..31

    const int nib = h >> 4;
    const int k2a = (h >> 3) & 1;
    const int k4  = (h >> 1) & 3;
    const int k2b = h & 1;
    const int k_elem  = k32 * 32 + k4 * 8 + k2a * 4 + k2b * 2 + nib;
    const int k_byte  = k_elem >> 1;
    const int k_shift = (k_elem & 1) * 4;
    const int x_local = sub * 32 + h;  // 0..63 inside step j

    uint8_t* step_base = reinterpret_cast<uint8_t*>(
        dst_fused + (((size_t)e * kCtasN + bx) * G + j) * kStepU4);
    uint8_t* out_row = step_base + x_local * 128 + w * 16;
    const uint8_t* src_e = src + (size_t)e * kN * K2;

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint8_t nibs[4];
        #pragma unroll
        for (int u2 = 0; u2 < 4; ++u2) {
            int src_row;
            if constexpr (Up) {
                int u     = u2 >> 1;
                int is_up = u2 & 1;
                int pair  = bx * 128 + w * 16 + u * 8 + g;
                src_row   = pair * 2 + is_up;
            } else {
                src_row   = bx * 256 + w * 32 + u2 * 8 + g;
            }
            uint8_t b = src_e[(size_t)src_row * K2 + k_byte];
            nibs[u2] = (b >> k_shift) & 0xFu;
        }
        out_row[g * 2 + 0] = (uint8_t)(nibs[0] | (nibs[1] << 4));
        out_row[g * 2 + 1] = (uint8_t)(nibs[2] | (nibs[3] << 4));
    }
}

// Pass 1: find min/max per 64-row tile (36 tiles/expert -> 4 tiles/CTA).
// Grid: (36, 128), Block: 64 threads
template <int K, bool Up>
__global__ void k_pack_crimp_tr32_pass1(
    const uint8_t* __restrict__ src_sc,
    int* __restrict__ tile_bias_out,
    int* __restrict__ raw_counter)
{
    constexpr int WS = K / 16;
    const int e      = blockIdx.y;
    const int tile64 = blockIdx.x;     // 0..35
    const int r64    = threadIdx.x;    // 0..63
    const int bx     = tile64 >> 2;    // 0..8
    const int q64    = tile64 & 3;     // 0..3
    const int w      = q64 * 2 + (r64 >> 5);
    const int u2     = (r64 >> 3) & 3;
    const int g      = r64 & 7;

    int src_row;
    if constexpr (Up) {
        int u     = u2 >> 1;
        int is_up = u2 & 1;
        int pair  = bx * 128 + w * 16 + u * 8 + g;
        src_row   = pair * 2 + is_up;
    } else {
        src_row   = tile64 * 64 + r64;
    }
    const uint8_t* row_ptr = src_sc + ((size_t)e * kN + src_row) * WS;
    int mn = 255, mx = 0;
    for (int k = 0; k < WS; ++k) {
        int v = row_ptr[k];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    __shared__ int s_mn[64], s_mx[64];
    s_mn[r64] = mn;
    s_mx[r64] = mx;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (r64 < off) {
            if (s_mn[r64 + off] < s_mn[r64]) s_mn[r64] = s_mn[r64 + off];
            if (s_mx[r64 + off] > s_mx[r64]) s_mx[r64] = s_mx[r64 + off];
        }
        __syncthreads();
    }
    if (r64 == 0) {
        int gmn = s_mn[0], gmx = s_mx[0];
        if (gmn < 128 && (gmx - gmn) <= 31) {
            tile_bias_out[e * kTiles64 + tile64] = (int)((unsigned)gmn * 0x01010101u);
        } else {
            int raw_idx = atomicAdd(raw_counter, 1);
            tile_bias_out[e * kTiles64 + tile64] = -(raw_idx + 1);
        }
    }
}

// Pass 2: write 640B Crimp scales inline into fused[e, bx, j][512..551] + compact 32KB sc_meta header & raw tail.
// sc_meta layout: [128 * 64] uint32 bias headers (32 KB total, L1/L2 resident!) + [raw_cnt * G * 64] raw tail.
// Grid: (36, 128), Block: 64 threads
template <int K, bool Up>
__global__ void k_pack_crimp_tr32_pass2(
    const uint8_t* __restrict__ src_sc,
    const int* __restrict__ tile_bias_in,
    uint4* __restrict__ dst_fused,
    unsigned* __restrict__ sc_meta)
{
    constexpr int WS = K / 16;
    constexpr int G  = K / 64;
    constexpr size_t HDR_U32 = (size_t)kExperts * 64;  // 8192 uint32 = 32 KB

    const int e      = blockIdx.y;
    const int tile64 = blockIdx.x;  // 0..35
    const int r64    = threadIdx.x; // 0..63
    const int bx     = tile64 >> 2; // 0..8
    const int q64    = tile64 & 3;  // 0..3
    const int w      = q64 * 2 + (r64 >> 5);
    const int u2     = (r64 >> 3) & 3;
    const int g      = r64 & 7;
    const int r_cta  = q64 * 64 + r64;  // 0..255

    int src_row;
    if constexpr (Up) {
        int u     = u2 >> 1;
        int is_up = u2 & 1;
        int pair  = bx * 128 + w * 16 + u * 8 + g;
        src_row   = pair * 2 + is_up;
    } else {
        src_row   = tile64 * 64 + r64;
    }
    const unsigned* row_u32 = reinterpret_cast<const unsigned*>(src_sc + ((size_t)e * kN + src_row) * WS);
    const int b_code = tile_bias_in[e * kTiles64 + tile64];

    if (b_code >= 0) {
        if (r64 == 0) sc_meta[(size_t)e * 64 + tile64] = (unsigned)b_code;
        for (int j = 0; j < G; ++j) {
            const unsigned delta = row_u32[j] - (unsigned)b_code;
            const unsigned d0 = (delta >>  0) & 0x1Fu;
            const unsigned d1 = (delta >>  8) & 0x1Fu;
            const unsigned d2 = (delta >> 16) & 0x1Fu;
            const unsigned d3 = (delta >> 24) & 0x1Fu;
            const uint16_t lo = (uint16_t)((d0 & 0xFu) | ((d1 & 0xFu) << 4) |
                                           ((d2 & 0xFu) << 8) | ((d3 & 0xFu) << 12));
            const unsigned h4 = ((d0 >> 4) & 1u) | (((d1 >> 4) & 1u) << 1) |
                                (((d2 >> 4) & 1u) << 2) | (((d3 >> 4) & 1u) << 3);
            const unsigned h4_odd = __shfl_xor_sync(0xffffffffu, h4, 1);

            uint4* sc_u4     = dst_fused + (((size_t)e * kCtasN + bx) * G + j) * kStepU4 + 512;
            uint16_t* dst_lo = reinterpret_cast<uint16_t*>(sc_u4);
            uint8_t*  dst_hi = reinterpret_cast<uint8_t*>(sc_u4 + 32);
            dst_lo[r_cta] = lo;
            if ((r64 & 1) == 0) {
                dst_hi[r_cta >> 1] = (uint8_t)(h4 | (h4_odd << 4));
            }
        }
    } else {
        const size_t raw_idx = (size_t)(-b_code - 1);
        const size_t raw_abs = HDR_U32 + raw_idx * (size_t)G * 64;
        if (r64 == 0 && raw_abs <= 0x7FFFFFFFu) sc_meta[(size_t)e * 64 + tile64] = (unsigned)(-(int)raw_abs);
        unsigned* dst_raw = sc_meta + raw_abs;
        for (int j = 0; j < G; ++j) dst_raw[j * 64 + r64] = row_u32[j];
    }
}

// =========================================================================
// Runtime PDL helper + Zero-Activation Mask Kernel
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

template <int K, bool Up>
__global__ void k_sector_active_tr32(
    const unsigned* __restrict__ a_codes,
    const int4* __restrict__ tiles,
    const int* __restrict__ tiles_n,
    const int* __restrict__ pair_token,
    unsigned* __restrict__ mask_out)
{
    constexpr int W_WORDS = K / 8;  // 144 or 288
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int tile_id = blockIdx.x;
    if (tile_id >= *tiles_n) return;
    const int t = threadIdx.x;
    const int4 tile = tiles[tile_id];
    const int first = tile.y;
    const int n = tile.z;
    unsigned bits = 0u;
    for (int r = 0; r < n; ++r) {
        const int src_r = Up ? pair_token[first + r] : (first + r);
        bits |= a_codes[(size_t)src_r * W_WORDS + t];
    }
    mask_out[(size_t)tile_id * W_WORDS + t] = bits & 0x77777777u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

struct SectorArgsTr32 {
    const unsigned* a_codes;       // [rows, K/8] uint32
    const unsigned* a_scales;      // [rows, K/64] uint32
    const float* a_factors;        // [rows]
    const uint4* w_fused;          // [128, 9, G, 552] uint4 (inline Tile64 + 640B Crimp scales)
    const unsigned* sc_meta;       // [128 * 64] bias header (32 KB) + raw fallback tail
    const float* w_factors;        // [128]
    const int4* tiles;             // [max_tiles] {expert, first, n, 0}
    const int* tiles_n;            // [1]
    const int* pair_token;         // [T*8] (Up only)
    const int* pair_dst;           // [T*8] (Down only)
    const float* topk_weights;     // [T*8] (Down+Combine only)
    const unsigned* mask;          // [max_tiles, K/8] uint32 (when Skip=true)
    __nv_bfloat16* out_bf16;       // Up: act [T*8, 1152], Down: down [T*8, 2304]
    float* acc_f32;                // Down+Combine: sector_acc [T, 2304]
    // Fused Up->Down NVFP4 quant + mask fields (Up && FuseQuant)
    unsigned* tile_done;           // [max_tiles]
    uint8_t* down_codes;           // [T*8, 576]
    uint8_t* down_scales;          // [T*8, 72]
    float* down_factors;           // [T*8]
    unsigned* down_mask;           // [max_tiles, 144]
};

// =========================================================================
// Core 2-Stage 256-col/CTA TR=32 Inline-Fused Sector GEMM Compute
// =========================================================================

template <int K, bool Up, bool Skip, bool Combine, int M>
__device__ __forceinline__ void sector_compute_tr32(
    const SectorArgsTr32& a, int tile_id, int e, int first, int n,
    Stage64* stages)
{
    constexpr int G       = K / 64;   // 18 or 36
    constexpr int W_WORDS = K / 8;    // 144 or 288

    const int bx  = blockIdx.x;   // 0..8
    const int tid = threadIdx.x;  // 0..255
    const int w   = tid >> 5;     // 0..7
    const int l   = tid & 31;
    const int g   = l >> 2;       // 0..7
    const int p   = l & 3;        // 0..3

    const uint4* f_base    = a.w_fused + ((size_t)e * kCtasN + bx) * G * kStepU4;

    const int q64          = w >> 1;  // 0..3
    const int bias         = (int)__ldg(a.sc_meta + (size_t)e * 64 + 4 * bx + q64);
    const unsigned* sw_raw = (bias < 0) ? (a.sc_meta + (size_t)(-bias)) : nullptr;
    const int sf           = (w & 1) * 32 + g + (l & 1) * 8;  // 0..63
    const int r_cta0       = q64 * 64 + sf;                    // 0..255
    const int r_cta1       = r_cta0 + 16;

    const uint64_t evict_pol = make_evict_first_policy();

    // Direct L1-cached token source rows per lane (Up only; Down computes first+rr in 0 extra regs!)
    int src_rows[Up ? M : 1];
    if constexpr (Up) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int rr = (m * 8 + g < n) ? (m * 8 + g) : 0;
            src_rows[m] = __ldg(a.pair_token + first + rr);
        }
    }

    auto stage_k = [&](Stage64& st, int j) {
        const int r_loc    = tid >> 3;
        const int c_loc    = tid & 7;
        const int s_shift  = 4 * ((r_loc >> 4) + 4 * ((r_loc >> 3) & 1) + 2 * (r_loc & 1));
        const int mask_sub = (r_loc >> 1) & 3;
        const uint4* fj = f_base + (size_t)j * kStepU4;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int x = 32 * i + r_loc;
            int nbytes = 16;
            if constexpr (Skip) {
                if (((__ldg(a.mask + (size_t)tile_id * W_WORDS + j * 8 + 4 * i + mask_sub) >> s_shift) & 7u) == 0u) nbytes = 0;
            }
            cp_async_16_hint(&st.wt.row[x][c_loc ^ (x & 7)], fj + x * 8 + c_loc, nbytes, evict_pol);
        }
        if (tid < 40) {
            cp_async_16_hint(reinterpret_cast<uint4*>(st.sc_lo4) + tid, fj + 512 + tid, 16, evict_pol);
        }
        cp_commit();
    };

    // Prologue: prefetch j=0 into stages[0]
    stage_k(stages[0], 0);

    const int rank = w ^ (l & 7);
    Acc acc[M][2] = {};

    #pragma unroll 1
    for (int j = 0; j < G; ++j) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (j + 1 < G) {
            stage_k(stages[(j + 1) & 1], j + 1);
        }

        const Stage64& cur = stages[j & 1];
        const uint4 x = unpack_sector(ldmatrix_x4_trans(&cur.wt.row[l][rank]));
        const uint4 y = unpack_sector(ldmatrix_x4_trans(&cur.wt.row[32 + l][rank]));

        const uint16_t* lo4 = reinterpret_cast<const uint16_t*>(cur.sc_lo4);
        const uint8_t*  hi1 = reinterpret_cast<const uint8_t*>(cur.sc_hi1);
        const unsigned s0 = decode_crimp_tr32(lo4, hi1, sw_raw, bias, j, r_cta0, sf);
        const unsigned s1 = decode_crimp_tr32(lo4, hi1, sw_raw, bias, j, r_cta1, sf + 16);

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int sr = Up ? src_rows[Up ? m : 0] : (first + ((m * 8 + g < n) ? (m * 8 + g) : 0));
            const unsigned* bptr = a.a_codes + (size_t)sr * W_WORDS + j * 8 + p;
            const unsigned b0 = __ldg(bptr);
            const unsigned b1 = __ldg(bptr + 4);
            const unsigned sb = __ldg(a.a_scales + (size_t)sr * G + j);
            mma_nvfp4_k64(acc[m][0], x.x, x.y, y.x, y.y, b0, b1, s0, sb);
            mma_nvfp4_k64(acc[m][1], x.z, x.w, y.z, y.w, b0, b1, s1, sb);
        }
    }

    // All warps done reading stages -> reuse stages SMEM (17,664 B) for 100% coalesced epilogue!
    __syncthreads();
    const float wf = __ldg(a.w_factors + e);

    if constexpr (Up) {
        // 32 rows x 128 BF16 = 8,192 B (fits cleanly in stages[0]!)
        __nv_bfloat16* sm_out = reinterpret_cast<__nv_bfloat16*>(stages);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int r0 = 8 * m + 2 * p;
            const int r1 = r0 + 1;
            const bool ok0 = (r0 < n);
            const bool ok1 = (r1 < n);
            const int sr0 = ok0 ? __ldg(a.pair_token + first + r0) : 0;
            const int sr1 = ok1 ? __ldg(a.pair_token + first + r1) : 0;
            const float f0 = ok0 ? (wf * __ldg(a.a_factors + sr0)) : 0.0f;
            const float f1 = ok1 ? (wf * __ldg(a.a_factors + sr1)) : 0.0f;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const Acc& c = acc[m][u];
                const int local_col = w * 16 + u * 8 + g;
                if (ok0) {
                    const float gate = sector_round_bf16(__fmul_rn(c.x, f0));
                    const float up   = sector_round_bf16(__fmul_rn(c.z, f0));
                    const float sig  = 1.0f / (1.0f + __expf(-gate));
                    const float val  = __fmul_rn(__fmul_rn(sector_softcap(gate, 4.0f), sig), sector_softcap(up, 25.0f));
                    sm_out[r0 * 128 + local_col] = __float2bfloat16_rn(val);
                }
                if (ok1) {
                    const float gate = sector_round_bf16(__fmul_rn(c.y, f1));
                    const float up   = sector_round_bf16(__fmul_rn(c.w, f1));
                    const float sig  = 1.0f / (1.0f + __expf(-gate));
                    const float val  = __fmul_rn(__fmul_rn(sector_softcap(gate, 4.0f), sig), sector_softcap(up, 25.0f));
                    sm_out[r1 * 128 + local_col] = __float2bfloat16_rn(val);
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
        // Down BF16: 32 rows x 256 BF16 = 16,384 B (fits inside 17,664 B stages!)
        __nv_bfloat16* sm_out = reinterpret_cast<__nv_bfloat16*>(stages);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int r0 = 8 * m + 2 * p;
            const int r1 = r0 + 1;
            const bool ok0 = (r0 < n);
            const bool ok1 = (r1 < n);
            const float f0 = ok0 ? (wf * __ldg(a.a_factors + first + r0)) : 0.0f;
            const float f1 = ok1 ? (wf * __ldg(a.a_factors + first + r1)) : 0.0f;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const Acc& c = acc[m][u];
                const int col0 = w * 32 + 16 * u + g;
                const int col1 = col0 + 8;
                if (ok0) {
                    sm_out[r0 * 256 + col0] = __float2bfloat16_rn(__fmul_rn(c.x, f0));
                    sm_out[r0 * 256 + col1] = __float2bfloat16_rn(__fmul_rn(c.z, f0));
                }
                if (ok1) {
                    sm_out[r1 * 256 + col0] = __float2bfloat16_rn(__fmul_rn(c.y, f1));
                    sm_out[r1 * 256 + col1] = __float2bfloat16_rn(__fmul_rn(c.w, f1));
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
                    const float f0 = ok0 ? (wf * __ldg(a.a_factors + first + r0)) : 0.0f;
                    const float f1 = ok1 ? (wf * __ldg(a.a_factors + first + r1)) : 0.0f;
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
                            sm_f32[(r0 - r_base) * 256 + col0] = __fmul_rn(sector_round_bf16(__fmul_rn(c.x, f0)), wt0);
                            sm_f32[(r0 - r_base) * 256 + col1] = __fmul_rn(sector_round_bf16(__fmul_rn(c.z, f0)), wt0);
                        }
                        if (ok1) {
                            sm_f32[(r1 - r_base) * 256 + col0] = __fmul_rn(sector_round_bf16(__fmul_rn(c.y, f1)), wt1);
                            sm_f32[(r1 - r_base) * 256 + col1] = __fmul_rn(sector_round_bf16(__fmul_rn(c.w, f1)), wt1);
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

// Parallel 2-row NVFP4 quantizer + down_mask (256 threads = 2 groups of 128 threads, 0-ULP bit-identical!)
__device__ __noinline__ void sector_fuse_quant_tr32(
    const SectorArgsTr32& a, int tile_id, int first, int n, void* scratch_smem)
{
    constexpr int DK = 1152;
    constexpr int NB = DK / 16;  // 72
    const int tid   = threadIdx.x;
    const int grp   = tid >> 7;   // 0 or 1
    const int ltid  = tid & 127;  // 0..127
    const int lwarp = ltid >> 5;  // 0..3
    const int lane  = ltid & 31;

    float* wmax = reinterpret_cast<float*>(scratch_smem);       // [8]   =  32 B
    unsigned* mask_tmp = reinterpret_cast<unsigned*>(wmax + 8); // [144] = 576 B

    unsigned m0 = 0u, m1 = 0u;
    const int n_pairs = (n + 1) >> 1;
    for (int rp = 0; rp < n_pairs; ++rp) {
        const int r = rp * 2 + grp;
        const bool row_valid = (r < n);
        const size_t row = (size_t)(first + r);
        float f0[8] = {}, f1[8] = {};
        float lmax = 0.0f;
        if (row_valid && ltid < NB) {
            const uint4* src_row = reinterpret_cast<const uint4*>(a.out_bf16 + row * DK);
            const uint4 raw0 = __ldcg(src_row + ltid * 2 + 0);
            const uint4 raw1 = __ldcg(src_row + ltid * 2 + 1);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 t0 = __bfloat1622float2(b0[i]);
                float2 t1 = __bfloat1622float2(b1[i]);
                f0[2 * i + 0] = t0.x; f0[2 * i + 1] = t0.y;
                f1[2 * i + 0] = t1.x; f1[2 * i + 1] = t1.y;
                lmax = fmaxf(lmax, fmaxf(fabsf(t0.x), fabsf(t0.y)));
                lmax = fmaxf(lmax, fmaxf(fabsf(t1.x), fabsf(t1.y)));
            }
        }
        if (lwarp < 3) {
            float wm = lmax;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
            }
            if (lane == 0) wmax[grp * 4 + lwarp] = wm;
        }
        __syncthreads();
        if (row_valid) {
            const float rmax = fmaxf(wmax[grp * 4 + 0], fmaxf(wmax[grp * 4 + 1], wmax[grp * 4 + 2]));
            const float rfac = rmax * (1.0f / (448.0f * 6.0f));
            if (ltid == 0) a.down_factors[row] = rfac;
            if (ltid < NB) {
                uint2 q = make_uint2(0u, 0u);
                uint8_t sc_b = 0u;
                if (rfac > 0.0f) {
                    sc_b = sector_f2e4m3_inline(__fdiv_rn(lmax, __fmul_rn(6.0f, rfac)));
                    const float sc_f = sector_e4m3_to_f_inline(sc_b);
                    if (sc_f > 0.0f) {
                        const float inv = __frcp_rn(__fmul_rn(sc_f, rfac));
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            f0[i] = __fmul_rn(f0[i], inv);
                            f1[i] = __fmul_rn(f1[i], inv);
                        }
                        q.x = sector_pack8_e2m1_inline(f0);
                        q.y = sector_pack8_e2m1_inline(f1);
                    }
                }
                reinterpret_cast<uint2*>(a.down_codes + row * (DK / 2))[ltid] = q;
                a.down_scales[row * NB + ltid] = sc_b;
                m0 |= q.x;
                m1 |= q.y;
            }
        }
        __syncthreads();
    }
    if (grp == 1 && ltid < NB) {
        mask_tmp[ltid * 2 + 0] = m0;
        mask_tmp[ltid * 2 + 1] = m1;
    }
    __syncthreads();
    if (grp == 0 && ltid < NB) {
        a.down_mask[(size_t)tile_id * 144 + ltid * 2 + 0] = (m0 | mask_tmp[ltid * 2 + 0]) & 0x77777777u;
        a.down_mask[(size_t)tile_id * 144 + ltid * 2 + 1] = (m1 | mask_tmp[ltid * 2 + 1]) & 0x77777777u;
    }
}

template <int K, bool Up, bool Skip, bool Combine, bool FuseQuant = false>
__global__ void __launch_bounds__(256, 3) k_sector_gemm_tr32(SectorArgsTr32 a) {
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

    __shared__ Stage64 stages[2];

    if      (n <= 8)  sector_compute_tr32<K, Up, Skip, Combine, 1>(a, tile_id, e, first, n, stages);
    else if (n <= 16) sector_compute_tr32<K, Up, Skip, Combine, 2>(a, tile_id, e, first, n, stages);
    else if (n <= 24) sector_compute_tr32<K, Up, Skip, Combine, 3>(a, tile_id, e, first, n, stages);
    else              sector_compute_tr32<K, Up, Skip, Combine, 4>(a, tile_id, e, first, n, stages);

    if constexpr (Up && FuseQuant) {
        __syncthreads();
        __shared__ int is_last_cta;
        if (threadIdx.x == 0) {
            unsigned prev = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(a.tile_done + tile_id) : "memory");
            if (prev + 1u == (unsigned)kCtasN) {
                a.tile_done[tile_id] = 0u;
                is_last_cta = 1;
            } else {
                is_last_cta = 0;
            }
        }
        __syncthreads();
        if (is_last_cta) {
            sector_fuse_quant_tr32(a, tile_id, first, n, stages);
        }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// =========================================================================
// Lazy CUDA-graph-safe Weight + Scale Bank Cache
// =========================================================================

struct SectorBankTr32 {
    uint4*    w_fused     = nullptr;
    unsigned* sc_meta     = nullptr;
    int       raw_tiles   = 0;
    size_t    total_bytes = 0;
};

struct SectorCacheTr32 {
    std::mutex mu;
    std::unordered_map<const void*, SectorBankTr32> map;
    unsigned* mask_buf            = nullptr;
    int       mask_cap_tiles      = 0;
    unsigned* mask_buf_down       = nullptr;
    int       mask_cap_down_tiles = 0;
    cudaStream_t pack_stream      = nullptr;
};

inline SectorCacheTr32& cache() {
    static SectorCacheTr32 c;
    return c;
}

inline unsigned* get_mask_buf_down(int min_tiles) {
    auto& c = cache();
    if (c.mask_buf_down && c.mask_cap_down_tiles >= min_tiles) return c.mask_buf_down;
    std::lock_guard<std::mutex> lk(c.mu);
    if (c.mask_buf_down && c.mask_cap_down_tiles >= min_tiles) return c.mask_buf_down;
    cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&prev);
    int cap = std::max(512, min_tiles);
    unsigned* buf = nullptr;
    if (cudaMalloc(&buf, (size_t)cap * 144 * sizeof(unsigned)) == cudaSuccess) {
        c.mask_buf_down = buf;
        c.mask_cap_down_tiles = cap;
    }
    cudaThreadExchangeStreamCaptureMode(&prev);
    return c.mask_buf_down;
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
    if (cudaMalloc(&buf, (size_t)cap * 288 * sizeof(unsigned)) == cudaSuccess) {
        c.mask_buf = buf;
        c.mask_cap_tiles = cap;
    }
    cudaThreadExchangeStreamCaptureMode(&cap_mode);
    return c.mask_buf;
}

template <int K, bool Up>
inline const SectorBankTr32* get_or_pack(const void* w_ptr, const void* sc_ptr) {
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

    SectorBankTr32 bank{};
    constexpr int G = K / 64;
    const size_t fused_bytes = (size_t)kExperts * kCtasN * G * kStepU4 * sizeof(uint4);

    int* d_bias    = nullptr;
    int* d_raw_cnt = nullptr;
    int  h_raw_cnt = 0;
    bool ok = (cudaMalloc(&bank.w_fused, fused_bytes) == cudaSuccess &&
               cudaMalloc(&d_bias, (size_t)kExperts * kTiles64 * sizeof(int)) == cudaSuccess &&
               cudaMalloc(&d_raw_cnt, sizeof(int)) == cudaSuccess);
    if (ok) {
        cudaMemsetAsync(d_raw_cnt, 0, sizeof(int), ps);
        k_pack_sector_weights_tr32<K, Up><<<dim3(kCtasN * (K / 32), kExperts), 256, 0, ps>>>(
            static_cast<const uint8_t*>(w_ptr), bank.w_fused);
        k_pack_crimp_tr32_pass1<K, Up><<<dim3(kTiles64, kExperts), 64, 0, ps>>>(
            static_cast<const uint8_t*>(sc_ptr), d_bias, d_raw_cnt);
        cudaMemcpyAsync(&h_raw_cnt, d_raw_cnt, sizeof(int), cudaMemcpyDeviceToHost, ps);
        ok = (cudaStreamSynchronize(ps) == cudaSuccess);
    }
    if (ok) {
        if (h_raw_cnt < 0 || h_raw_cnt > kExperts * kTiles64) {
            ok = false;
        }
    }
    if (ok) {
        const size_t meta_u32s  = (size_t)kExperts * 64 + (size_t)h_raw_cnt * G * 64;
        const size_t meta_bytes = meta_u32s * sizeof(unsigned);
        ok = (cudaMalloc(&bank.sc_meta, meta_bytes) == cudaSuccess);
        if (ok) {
            k_pack_crimp_tr32_pass2<K, Up><<<dim3(kTiles64, kExperts), 64, 0, ps>>>(
                static_cast<const uint8_t*>(sc_ptr), d_bias, bank.w_fused, bank.sc_meta);
            ok = (cudaStreamSynchronize(ps) == cudaSuccess);
            bank.raw_tiles   = h_raw_cnt;
            bank.total_bytes = fused_bytes + meta_bytes;
        }
    }
    if (d_bias) cudaFree(d_bias);
    if (d_raw_cnt) cudaFree(d_raw_cnt);
    cudaThreadExchangeStreamCaptureMode(&cap_mode);

    if (!ok) {
        if (bank.w_fused) cudaFree(bank.w_fused);
        if (bank.sc_meta) cudaFree(bank.sc_meta);
        bank = SectorBankTr32{};
    }
    auto [ins, _] = c.map.emplace(w_ptr, bank);
    return ins->second.w_fused ? &ins->second : nullptr;
}

template <int K, bool Up, bool Skip = true, bool Combine = false>
inline bool launch_sector_gemm_tr32(
    const void* a_codes, const void* a_scales, const float* a_factors,
    const void* w_ptr, const void* sc_ptr, const float* w_factors,
    const int4* tiles, const int* tiles_n, int max_tiles,
    const int* pair_token, const int* pair_dst, const float* topk_weights,
    __nv_bfloat16* out_bf16, float* acc_f32, cudaStream_t stream)
{
    const SectorBankTr32* bank = get_or_pack<K, Up>(w_ptr, sc_ptr);
    if (!bank) return false;
    unsigned* mask_buf = Skip ? get_mask_buf(max_tiles) : nullptr;
    if (Skip && !mask_buf) return false;

    if constexpr (Skip) {
        launch_pdl(k_sector_active_tr32<K, Up>, dim3(max_tiles), dim3(K / 8), stream,
            static_cast<const unsigned*>(a_codes), tiles, tiles_n, pair_token, mask_buf);
    }
    SectorArgsTr32 args{
        static_cast<const unsigned*>(a_codes),
        static_cast<const unsigned*>(a_scales),
        a_factors,
        bank->w_fused,
        bank->sc_meta,
        w_factors,
        tiles,
        tiles_n,
        pair_token,
        pair_dst,
        topk_weights,
        mask_buf,
        out_bf16,
        acc_f32,
        nullptr, nullptr, nullptr, nullptr, nullptr
    };
    launch_pdl(k_sector_gemm_tr32<K, Up, Skip, Combine, false>, dim3(kCtasN, max_tiles, 1), dim3(256), stream, args);
    return true;
}

template <bool Skip = false>
inline bool launch_sector_up_fused_quant_tr32(
    const void* a_codes, const void* a_scales, const float* a_factors,
    const void* w_ptr, const void* sc_ptr, const float* w_factors,
    const int4* tiles, const int* tiles_n, int max_tiles,
    const int* pair_token, __nv_bfloat16* out_bf16,
    unsigned* tile_done, void* down_codes, void* down_scales, float* down_factors,
    cudaStream_t stream)
{
    const SectorBankTr32* bank = get_or_pack<2304, true>(w_ptr, sc_ptr);
    if (!bank) return false;
    unsigned* mask_up = Skip ? get_mask_buf(max_tiles) : nullptr;
    if (Skip && !mask_up) return false;
    unsigned* mask_down = get_mask_buf_down(max_tiles);
    if (!mask_down) return false;

    if constexpr (Skip) {
        launch_pdl(k_sector_active_tr32<2304, true>, dim3(max_tiles), dim3(2304 / 8), stream,
            static_cast<const unsigned*>(a_codes), tiles, tiles_n, pair_token, mask_up);
    }
    SectorArgsTr32 args{
        static_cast<const unsigned*>(a_codes),
        static_cast<const unsigned*>(a_scales),
        a_factors,
        bank->w_fused,
        bank->sc_meta,
        w_factors,
        tiles,
        tiles_n,
        pair_token,
        nullptr,
        nullptr,
        mask_up,
        out_bf16,
        nullptr,
        tile_done,
        static_cast<uint8_t*>(down_codes),
        static_cast<uint8_t*>(down_scales),
        down_factors,
        mask_down
    };
    launch_pdl(k_sector_gemm_tr32<2304, true, Skip, false, true>, dim3(kCtasN, max_tiles, 1), dim3(256), stream, args);
    return true;
}

template <bool Skip = true, bool Combine = true>
inline bool launch_sector_down_prequant_tr32(
    const void* a_codes, const void* a_scales, const float* a_factors,
    const void* w_ptr, const void* sc_ptr, const float* w_factors,
    const int4* tiles, const int* tiles_n, int max_tiles,
    const int* pair_dst, const float* topk_weights,
    __nv_bfloat16* out_bf16, float* acc_f32, cudaStream_t stream)
{
    const SectorBankTr32* bank = get_or_pack<1152, false>(w_ptr, sc_ptr);
    if (!bank) return false;
    unsigned* mask_down = get_mask_buf_down(max_tiles);
    if (!mask_down) return false;
    SectorArgsTr32 args{
        static_cast<const unsigned*>(a_codes),
        static_cast<const unsigned*>(a_scales),
        a_factors,
        bank->w_fused,
        bank->sc_meta,
        w_factors,
        tiles,
        tiles_n,
        nullptr,
        pair_dst,
        topk_weights,
        mask_down,
        out_bf16,
        acc_f32,
        nullptr, nullptr, nullptr, nullptr, nullptr
    };
    launch_pdl(k_sector_gemm_tr32<1152, false, Skip, Combine, false>, dim3(kCtasN, max_tiles, 1), dim3(256), stream, args);
    return true;
}

// Explicit eager bank pack/destroy & zero-alloc CUDA-graph-safe launchers.
inline void destroy_bank(SectorBankTr32* bank) {
    if (!bank) return;
    if (bank->w_fused) cudaFree(bank->w_fused);
    if (bank->sc_meta) cudaFree(bank->sc_meta);
    *bank = SectorBankTr32{};
}

template <int K, bool Up>
inline bool pack_bank(
    const uint8_t* d_w, const uint8_t* d_sc, cudaStream_t ps, SectorBankTr32* out)
{
    if (!d_w || !d_sc || !out) return false;
    *out = SectorBankTr32{};
    constexpr int G = K / 64;
    const size_t fused_bytes = (size_t)kExperts * kCtasN * G * kStepU4 * sizeof(uint4);
    const size_t max_meta_abs = (size_t)kExperts * 64 + (size_t)kExperts * kTiles64 * (size_t)G * 64;
    if (max_meta_abs > 0x7FFFFFFFu) return false;

    SectorBankTr32 bank{};
    int* d_bias = nullptr;
    int* d_raw_cnt = nullptr;
    int h_raw_cnt = 0;
    bool ok = (cudaMalloc(&bank.w_fused, fused_bytes) == cudaSuccess &&
               cudaMalloc(&d_bias, (size_t)kExperts * kTiles64 * sizeof(int)) == cudaSuccess &&
               cudaMalloc(&d_raw_cnt, sizeof(int)) == cudaSuccess);
    if (ok) {
        ok = (cudaMemsetAsync(d_raw_cnt, 0, sizeof(int), ps) == cudaSuccess);
        if (ok) {
            k_pack_sector_weights_tr32<K, Up><<<dim3(kCtasN * (K / 32), kExperts), 256, 0, ps>>>(
                d_w, bank.w_fused);
            k_pack_crimp_tr32_pass1<K, Up><<<dim3(kTiles64, kExperts), 64, 0, ps>>>(
                d_sc, d_bias, d_raw_cnt);
            ok = (cudaMemcpyAsync(&h_raw_cnt, d_raw_cnt, sizeof(int), cudaMemcpyDeviceToHost, ps) == cudaSuccess &&
                  cudaStreamSynchronize(ps) == cudaSuccess);
        }
    }
    if (ok && (h_raw_cnt < 0 || h_raw_cnt > kExperts * kTiles64)) ok = false;
    if (ok) {
        const size_t meta_u32s = (size_t)kExperts * 64 + (size_t)h_raw_cnt * G * 64;
        const size_t meta_bytes = meta_u32s * sizeof(unsigned);
        ok = (cudaMalloc(&bank.sc_meta, meta_bytes) == cudaSuccess);
        if (ok) {
            k_pack_crimp_tr32_pass2<K, Up><<<dim3(kTiles64, kExperts), 64, 0, ps>>>(
                d_sc, d_bias, bank.w_fused, bank.sc_meta);
            ok = (cudaStreamSynchronize(ps) == cudaSuccess);
            bank.raw_tiles = h_raw_cnt;
            bank.total_bytes = fused_bytes + meta_bytes;
        }
    }
    if (d_bias) cudaFree(d_bias);
    if (d_raw_cnt) cudaFree(d_raw_cnt);
    if (!ok) {
        destroy_bank(&bank);
        cudaGetLastError();
        return false;
    }
    *out = bank;
    return true;
}

template <bool Skip = true>
inline void launch_sector_up_fused_quant_tr32_bank(
    const SectorBankTr32& bank,
    const void* a_codes, const void* a_scales, const float* a_factors,
    const float* w_factors,
    const int4* tiles, const int* tiles_n, int max_tiles,
    const int* pair_token, __nv_bfloat16* out_bf16,
    unsigned* tile_done, void* down_codes, void* down_scales, float* down_factors,
    unsigned* mask_up, unsigned* mask_down,
    cudaStream_t stream)
{
    if constexpr (Skip) {
        launch_pdl(k_sector_active_tr32<2304, true>, dim3(max_tiles), dim3(2304 / 8), stream,
            static_cast<const unsigned*>(a_codes), tiles, tiles_n, pair_token, mask_up);
    }
    SectorArgsTr32 args{
        static_cast<const unsigned*>(a_codes),
        static_cast<const unsigned*>(a_scales),
        a_factors,
        bank.w_fused,
        bank.sc_meta,
        w_factors,
        tiles,
        tiles_n,
        pair_token,
        nullptr,
        nullptr,
        Skip ? mask_up : nullptr,
        out_bf16,
        nullptr,
        tile_done,
        static_cast<uint8_t*>(down_codes),
        static_cast<uint8_t*>(down_scales),
        down_factors,
        mask_down
    };
    launch_pdl(k_sector_gemm_tr32<2304, true, Skip, false, true>, dim3(kCtasN, max_tiles, 1), dim3(256), stream, args);
}

template <bool Skip = true, bool Combine = true>
inline void launch_sector_down_prequant_tr32_bank(
    const SectorBankTr32& bank,
    const void* a_codes, const void* a_scales, const float* a_factors,
    const float* w_factors,
    const int4* tiles, const int* tiles_n, int max_tiles,
    const int* pair_dst, const float* topk_weights,
    __nv_bfloat16* out_bf16, float* acc_f32,
    unsigned* mask_down,
    cudaStream_t stream)
{
    SectorArgsTr32 args{
        static_cast<const unsigned*>(a_codes),
        static_cast<const unsigned*>(a_scales),
        a_factors,
        bank.w_fused,
        bank.sc_meta,
        w_factors,
        tiles,
        tiles_n,
        nullptr,
        pair_dst,
        topk_weights,
        Skip ? mask_down : nullptr,
        out_bf16,
        acc_f32,
        nullptr, nullptr, nullptr, nullptr, nullptr
    };
    launch_pdl(k_sector_gemm_tr32<1152, false, Skip, Combine, false>, dim3(kCtasN, max_tiles, 1), dim3(256), stream, args);
}

}  // namespace dactyl_sector_moe_tr32
