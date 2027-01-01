#pragma once
// Adapted from Frankengine @ 21e4cc48 / chafreaky/spark-plug v1.0.0 (Apache-2.0).
// See spark-plug THIRD_PARTY_NOTICES.md.
//
// SM121a (DGX Spark GB10) TM=128 x TN=128 grouped W13+SiTU prefill kernels:
//   - NT=256 (8 warps), AS=3 async A pipeline + 2-stage 128B W pipeline, WK=256 (NVFP4) / WK=128 (MXFP8).
//   - ScaleSteps=4 direct-register W scales for NVFP4 (4x fewer scale loads), __ldg W scales for MXFP8.
//   - Consumes inkling-gb10's existing LPT flat worklist (d_moe_worklist/d_moe_num_tiles/d_exp_offsets/d_exp_tokens).
//   - Uses official Inkling-2-Mini w13_outer_denom + exact FP32 pf_situ_softcap (NO fixed-0.5 outer scale hack).
//   - NVFP4 writes __half [n_pairs, 1152] with optional last-CTA fused Four-Over-Six
//     NVFP4 quantization and 128B discard.global.L2 (inkling_pf_fused_nvfp4_quant.cuh;
//     INKLING_PF_WGEMM_FUSED_QUANT=0 / INKLING_PF_WGEMM_FUSED_DISCARD=0 kill-switches).
//   - MXFP8 writes __nv_bfloat16 [n_pairs, 1152] (feeds existing MXFP8 quant + r257 W2).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <atomic>
#include <cstdint>
#include <type_traits>
#include "inkling_pf_fused_nvfp4_quant.cuh"

namespace inkling::pf_wgemm {

static constexpr int kNT = 256;
static constexpr int kBK = 64;
static constexpr int kBM = 128;
static constexpr int kTN = 128;
static constexpr int kInter = 1152;
static constexpr int kNE = 2 * kInter; // 2304
static constexpr int kNTilesN = kNE / kTN; // 18

__device__ __forceinline__ unsigned wg_smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void wg_ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void wg_cp_async16(void* dst, const void* src, int nbytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(wg_smem_addr(dst)), "l"(src), "r"(nbytes));
}

__device__ __forceinline__ void wg_cp_async4(void* dst, const void* src, int nbytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(wg_smem_addr(dst)), "l"(src), "r"(nbytes));
}

__device__ __forceinline__ void wg_cp_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int G>
__device__ __forceinline__ void wg_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(G));
}

__device__ __forceinline__ int wg_swz_w128(int r, int c16) { return (r << 7) + ((c16 ^ (r & 7)) << 4); }
__device__ __forceinline__ int wg_swz_a32(int r, int c16)  { return (r << 5) + ((c16 ^ ((r >> 2) & 1)) << 4); }
__device__ __forceinline__ int wg_swz_a64(int r, int c16)  { return (r << 6) + ((c16 ^ ((r >> 1) & 3)) << 4); }

template <int ROW_BYTES>
__device__ __forceinline__ void wg_stage_sector(void* dst, const void* row, int start, bool live) {
    const int n = (live && start < ROW_BYTES) ? min(16, ROW_BYTES - start) : 0;
    wg_cp_async16(dst, static_cast<const uint8_t*>(row) + (n ? start : 0), n);
}

template <int ROW_BYTES, int NBYTES = 4>
__device__ __forceinline__ unsigned wg_scale_word(const uint8_t* row, int start) {
    if (start + NBYTES <= ROW_BYTES) {
        if constexpr (NBYTES == 2) return uint32_t(*reinterpret_cast<const uint16_t*>(row + start));
        return *reinterpret_cast<const unsigned*>(row + start);
    }
    unsigned out = 0u;
    #pragma unroll
    for (int i = 0; i < NBYTES; ++i) {
        if (start + i < ROW_BYTES) out |= uint32_t(__ldg(row + start + i)) << (8 * i);
    }
    return out;
}

__device__ __forceinline__ float wg_situ_softcap(float g, float u) {
    float act = 4.0f * tanhf(g * 0.25f);
    float sig = 1.0f / (1.0f + expf(-g));
    float lin = 25.0f * tanhf(u * 0.04f);
    return (act * sig) * lin;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

template <int TidB>
__device__ __forceinline__ void wg_mma_nvfp4(
    float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sfa, unsigned sfb)
{
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, %12};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(TidB));
}

template <int ByteId, int TidB>
__device__ __forceinline__ void wg_mma_mxfp8(
    float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sfa, unsigned sfb)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, 0}, %11, {%12, %13};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(ByteId), "n"(TidB));
}

template <int MT, int ScaleBytes, int M_TILES, int N_TILES>
__device__ __forceinline__ void wg_nvfp4_mma_step(
    float (&acc)[M_TILES][2 * N_TILES][4], const uint8_t* A, const uint8_t* Asc,
    int m_base, const unsigned (&b)[N_TILES][4], const unsigned (&sfb)[N_TILES], int lane)
{
    unsigned a[2][4];
    auto load = [&](int mt) {
        auto& frag = a[mt & 1];
        wg_ldmatrix_x4(frag[0], frag[1], frag[2], frag[3],
                       wg_smem_addr(A + wg_swz_a32(m_base + mt * 16 + (lane & 15), lane >> 4)));
    };
    load(0);
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt + 1 < MT) load(mt + 1);
        const int t4 = lane & 3;
        const int row = m_base + mt * 16 + (lane >> 2) + (t4 & 1) * 8;
        const unsigned sfa = t4 < 2 ? *reinterpret_cast<const unsigned*>(Asc + row * ScaleBytes) : 0u;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            wg_mma_nvfp4<0>(acc[mt][2 * nt],     a[mt & 1], b[nt][0], b[nt][1], sfa, sfb[nt]);
            wg_mma_nvfp4<1>(acc[mt][2 * nt + 1], a[mt & 1], b[nt][2], b[nt][3], sfa, sfb[nt]);
        }
    }
}

#endif // __CUDA_ARCH__ >= 1200

struct Nvfp4W13Cfg {
    static constexpr int K = 2304;
    static constexpr int CODE_ROW = K / 2;   // 1152
    static constexpr int SCALE_ROW = K / 16; // 144
    static constexpr int ScaleSteps = 4;
    static constexpr int SCALE_BYTES = 16;
    static constexpr int WK = 256;
    static constexpr int KC = K / WK;        // 9
    static constexpr int WS = 2;
    static constexpr int AS_N = 3;
    static constexpr int WN = 8;             // TN=128 -> 8 warps along N
    static constexpr int WM = 1;             // 1 warp along M -> WM_ROWS = 128
    static constexpr int WM_ROWS = 128;
    static constexpr int WN_TILES = 1;       // 16 cols / warp
    static constexpr int W_BYTES = kTN * 128; // 16,384 B
    static constexpr int A_BYTES = kBM * 32;  //  4,096 B
    static constexpr int ASC_SLOTS = 2;
    static constexpr int ASC_BYTES = kBM * SCALE_BYTES; // 2,048 B
    static constexpr int OFF_W = 0;
    static constexpr int OFF_A = WS * W_BYTES;          // 32,768
    static constexpr int OFF_ASC = OFF_A + AS_N * A_BYTES; // 45,056
    static constexpr int SMEM = OFF_ASC + ASC_SLOTS * ASC_BYTES; // 49,152 (exact 48 KiB -> 2 CTAs/SM!)
    static_assert(SMEM == 49152);
};

// NVFP4 W13+SiTU -> __half [n_pairs, 1152], reading existing LPT worklist (grid = (18, max_tiles)).
template <bool FUSE_Q = false>
__global__ void __launch_bounds__(kNT, 2) pf_wgemm_nvfp4_w13_wl_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ x_rscale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp4,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    __half* __restrict__ inter_out,
    PfFusedNvfp4QuantArgs fq = {}
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using C = Nvfp4W13Cfg;
    constexpr int KS = C::K / kBK; // 36

    const int w_idx = blockIdx.y;
    if (w_idx >= __ldg(num_tiles)) return;
    const uint32_t item = __ldg(worklist + w_idx);
    const int e = static_cast<int>(item >> 16);
    const int mb = static_cast<int>(item & 0xFFFFu) * kBM;
    const int off = __ldg(exp_offsets + e);
    const int n = min(kBM, __ldg(exp_offsets + e + 1) - off - mb);
    if (n <= 0) return;
    const int pb = off + mb;

    const int n_tile = blockIdx.x;
    const int n0 = n_tile * kTN;

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* w_smem = smem + C::OFF_W;
    uint8_t* a_smem = smem + C::OFF_A;
    uint8_t* asc_smem = smem + C::OFF_ASC;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int grp = lane >> 2, t4 = lane & 3;
    const int warp_n = warp; // WM=1, WN=8
    const int m_base = 0;

    const uint8_t* code_tile  = w13_fp4   + ((int64_t)e * kNE + n0) * C::CODE_ROW;
    const uint8_t* scale_tile = w13_scale + ((int64_t)e * kNE + n0) * C::SCALE_ROW;

    const int a_r = tid >> 1;
    const bool a_code_valid = (a_r < n);
    const int a_row_idx = a_code_valid ? __ldg(exp_tokens + pb + a_r) : 0;
    const uint8_t* a_code_row = x_fp4 + (int64_t)a_row_idx * C::CODE_ROW;

    const bool a_sc_valid = (tid < kBM) && (tid < n);
    const int a_sc_idx = a_sc_valid ? __ldg(exp_tokens + pb + tid) : 0;
    const uint8_t* a_sc_row = x_sc + (int64_t)a_sc_idx * C::SCALE_ROW;

    auto load_w = [&](int chunk) {
        uint8_t* ws = w_smem + (chunk & 1) * C::W_BYTES;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * kNT, row = id >> 3, c16 = id & 7;
            const int start = chunk * 128 + (c16 << 4);
            const bool live = (n0 + row < kNE);
            wg_stage_sector<C::CODE_ROW>(ws + wg_swz_w128(row, c16), code_tile + (int64_t)(live ? row : 0) * C::CODE_ROW, start, live);
        }
    };

    auto load_a = [&](int ks) {
        uint8_t* ad = a_smem + (ks % C::AS_N) * C::A_BYTES;
        const int a_c16 = tid & 1;
        wg_stage_sector<C::CODE_ROW>(ad + wg_swz_a32(a_r, a_c16), a_code_row, ks * 32 + (a_c16 << 4), a_code_valid);
        if ((ks & 3) == 0 && tid < kBM) {
            const int chunk = ks >> 2;
            auto* dest = reinterpret_cast<uint4*>(asc_smem) + (chunk & 1) * kBM;
            dest[tid] = a_sc_valid ? __ldg(reinterpret_cast<const uint4*>(a_sc_row) + chunk) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    load_w(0);
    load_a(0);
    wg_cp_commit();
    load_a(1);
    load_w(1);
    wg_cp_commit();

    const int mact = (n + 15) / 16;
    float acc[8][2][4] = {};
    const int n_base = warp_n * 16;
    const int brow = n_base + (lane & 7) + ((lane >> 4) ? 8 : 0);
    const int bhalf = (lane >> 3) & 1;
    const uint8_t* wsc_row = scale_tile + (int64_t)(n_base + grp + (t4 & 1) * 8) * C::SCALE_ROW;
    const bool wsc_live = (t4 < 2) && (n0 + n_base + grp + (t4 & 1) * 8 < kNE);
    uint4 scales = wsc_live ? __ldg(reinterpret_cast<const uint4*>(wsc_row)) : make_uint4(0u, 0u, 0u, 0u);

    #pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        if (ks + 1 < KS) wg_cp_wait<1>();
        else wg_cp_wait<0>();
        __syncthreads();
        const int chunk = ks >> 2, sub = ks & 3;
        if (ks + 2 < KS) {
            load_a(ks + 2);
            if (sub == 0 && chunk >= 1 && chunk + 1 < C::KC) load_w(chunk + 1);
            wg_cp_commit();
        }
        const uint8_t* ws = w_smem + (chunk & 1) * C::W_BYTES;
        const uint8_t* A = a_smem + (ks % C::AS_N) * C::A_BYTES;
        const uint8_t* Asc = asc_smem + (chunk & 1) * C::ASC_BYTES + sub * 4;
        unsigned sfb_cur[1];
        sfb_cur[0] = sub < 2 ? (sub == 0 ? scales.x : scales.y) : (sub == 2 ? scales.z : scales.w);
        if (sub == 3 && ks + 1 < KS) {
            scales = wsc_live ? __ldg(reinterpret_cast<const uint4*>(wsc_row) + (chunk + 1)) : make_uint4(0u, 0u, 0u, 0u);
        }
        unsigned b[1][4];
        wg_ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3],
                       wg_smem_addr(ws + wg_swz_w128(brow, 2 * sub + bhalf)));
        switch (mact) {
            case 1: wg_nvfp4_mma_step<1, C::SCALE_BYTES>(acc, A, Asc, m_base, b, sfb_cur, lane); break;
            case 2: wg_nvfp4_mma_step<2, C::SCALE_BYTES>(acc, A, Asc, m_base, b, sfb_cur, lane); break;
            case 3: wg_nvfp4_mma_step<3, C::SCALE_BYTES>(acc, A, Asc, m_base, b, sfb_cur, lane); break;
            case 4: wg_nvfp4_mma_step<4, C::SCALE_BYTES>(acc, A, Asc, m_base, b, sfb_cur, lane); break;
            case 5: wg_nvfp4_mma_step<5, C::SCALE_BYTES>(acc, A, Asc, m_base, b, sfb_cur, lane); break;
            case 6: wg_nvfp4_mma_step<6, C::SCALE_BYTES>(acc, A, Asc, m_base, b, sfb_cur, lane); break;
            case 7: wg_nvfp4_mma_step<7, C::SCALE_BYTES>(acc, A, Asc, m_base, b, sfb_cur, lane); break;
            default: wg_nvfp4_mma_step<8, C::SCALE_BYTES>(acc, A, Asc, m_base, b, sfb_cur, lane); break;
        }
    }
    wg_cp_wait<0>();
    __syncthreads();

    constexpr int cols = kTN / 2; // 64
    uint16_t* activated = reinterpret_cast<uint16_t*>(smem);
    const float w_fac = (w13_outer_denom > 0.0f) ? (__ldg(w13_amax + e) / w13_outer_denom) : 1.0f;

    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        if (mt >= mact) continue;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + grp + half * 8;
            if (row >= n) continue;
            const int a_id = __ldg(exp_tokens + pb + row);
            const float scale_out = w_fac * __ldg(x_rscale + a_id);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = n_base + nt * 8 + t4 * 2;
                const float c0 = acc[mt][nt][2 * half] * scale_out;
                const float c1 = acc[mt][nt][2 * half + 1] * scale_out;
                activated[row * cols + (cl >> 1)] = __half_as_ushort(__float2half_rn(wg_situ_softcap(c0, c1)));
            }
        }
    }
    __syncthreads();
    for (int i = tid * 8; i < n * cols; i += kNT * 8) {
        const int col = i % cols;
        if (n0 / 2 + col >= kInter) continue;
        uint16_t* dst = reinterpret_cast<uint16_t*>(inter_out) + (size_t)(pb + i / cols) * kInter + n0 / 2 + col;
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(activated + i);
    }
    if constexpr (FUSE_Q) {
        if (fq.tile_done != nullptr) {
            __syncthreads();
            if (pf_fused_nvfp4_claim_last_cta(fq.tile_done, w_idx, fq.n_tiles_n)) {
                pf_fused_nvfp4_quant_tile<kInter, 8>(inter_out, smem, fq, pb, n);
            }
        }
    }
#endif
}

struct Mxfp8W13Cfg {
    static constexpr int K = 2304;
    static constexpr int CODE_ROW = K;       // 2304
    static constexpr int SCALE_ROW = K / 32; // 72
    static constexpr int A_SCALE_STRIDE = 72;
    static constexpr int WK = 128;
    static constexpr int KC = K / WK;        // 18
    static constexpr int WS = 2;
    static constexpr int AS_M = 1;
    static constexpr int WN = 8;
    static constexpr int WM = 1;
    static constexpr int WM_ROWS = 128;
    static constexpr int W_BYTES = kTN * 128; // 16,384 B
    static constexpr int A_BYTES = kBM * 64;  //  8,192 B
    static constexpr int ASC_BYTES = kBM * 4; //    512 B
    static constexpr int OFF_W = 0;
    static constexpr int OFF_A = WS * W_BYTES;             // 32,768
    static constexpr int OFF_ASC = OFF_A + AS_M * A_BYTES; // 40,960
    static constexpr int SMEM = OFF_ASC + AS_M * ASC_BYTES; // 41,472 (<= 48 KiB -> 2 CTAs/SM!)
    static_assert(SMEM == 41472);
};

// MXFP8 W13+SiTU -> __nv_bfloat16 [n_pairs, 1152], reading existing LPT worklist (grid = (18, max_tiles)).
__global__ void __launch_bounds__(kNT, 2) pf_wgemm_mxfp8_w13_wl_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_ue8m0,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ worklist,
    const int32_t* __restrict__ num_tiles,
    const uint8_t* __restrict__ w13_fp8,
    const uint8_t* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ inter_out
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using C = Mxfp8W13Cfg;
    constexpr int KS = C::K / kBK; // 36

    const int w_idx = blockIdx.y;
    if (w_idx >= __ldg(num_tiles)) return;
    const uint32_t item = __ldg(worklist + w_idx);
    const int e = static_cast<int>(item >> 16);
    const int mb = static_cast<int>(item & 0xFFFFu) * kBM;
    const int off = __ldg(exp_offsets + e);
    const int n = min(kBM, __ldg(exp_offsets + e + 1) - off - mb);
    if (n <= 0) return;
    const int pb = off + mb;

    const int n_tile = blockIdx.x;
    const int n0 = n_tile * kTN;

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* w_smem = smem + C::OFF_W;
    uint8_t* a_smem = smem + C::OFF_A;
    uint8_t* asc_smem = smem + C::OFF_ASC;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int grp = lane >> 2, t4 = lane & 3;
    const int warp_n = warp;

    const uint8_t* code_tile  = w13_fp8   + ((int64_t)e * kNE + n0) * C::CODE_ROW;
    const uint8_t* scale_tile = w13_scale + ((int64_t)e * kNE + n0) * C::SCALE_ROW;

    const int a_r = tid >> 1;
    const bool a_valid = (a_r < n);
    const int a_idx = a_valid ? __ldg(exp_tokens + pb + a_r) : 0;
    const uint8_t* a_code_row = x_fp8 + (int64_t)a_idx * C::CODE_ROW;

    const bool asc_valid = (tid < kBM) && (tid < n);
    const int asc_idx = asc_valid ? __ldg(exp_tokens + pb + tid) : 0;
    const uint8_t* a_sc_row = x_ue8m0 + (int64_t)asc_idx * C::A_SCALE_STRIDE;

    auto load_w = [&](int chunk) {
        uint8_t* ws = w_smem + (chunk & 1) * C::W_BYTES;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * kNT, row = id >> 3, c16 = id & 7;
            const int start = chunk * 128 + (c16 << 4);
            const bool live = (n0 + row < kNE);
            wg_stage_sector<C::CODE_ROW>(ws + wg_swz_w128(row, c16), code_tile + (int64_t)(live ? row : 0) * C::CODE_ROW, start, live);
        }
    };

    auto load_a = [&](int ks) {
        const int c0 = tid & 1;
        wg_stage_sector<C::CODE_ROW>(a_smem + wg_swz_a64(a_r, c0),     a_code_row, ks * 64 + (c0 << 4),       a_valid);
        wg_stage_sector<C::CODE_ROW>(a_smem + wg_swz_a64(a_r, c0 + 2), a_code_row, ks * 64 + ((c0 + 2) << 4), a_valid);
        if (tid < kBM) {
            wg_cp_async4(asc_smem + tid * 4, a_sc_row + (ks & ~1) * 2, asc_valid ? 4 : 0);
        }
    };

    load_w(0);
    load_a(0);
    wg_cp_commit();

    const int mact = (n + 15) / 16;
    float acc[8][2][4] = {};
    const int brow = warp_n * 16 + (lane & 7) + ((lane >> 4) ? 8 : 0);
    const int bhalf = (lane >> 3) & 1;
    const uint8_t* wsc_row = scale_tile + (int64_t)(warp_n * 16 + grp + t4 * 8) * C::SCALE_ROW;

    #pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        const int chunk = ks >> 1, sub = ks & 1;
        wg_cp_wait<0>();
        __syncthreads();
        if (sub == 0 && chunk + 1 < C::KC) {
            load_w(chunk + 1);
            wg_cp_commit();
        }
        const uint8_t* ws = w_smem + (chunk & 1) * C::W_BYTES;
        const uint8_t* Asc_sub = asc_smem + sub * 2;
        unsigned b0[4], b1[4];
        wg_ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], wg_smem_addr(ws + wg_swz_w128(brow, 4 * sub + bhalf)));
        wg_ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], wg_smem_addr(ws + wg_swz_w128(brow, 4 * sub + 2 + bhalf)));
        const unsigned sfb = (t4 < 2 && n0 + warp_n * 16 + grp + t4 * 8 < kNE)
            ? wg_scale_word<C::SCALE_ROW, 2>(wsc_row, ks * 2) : 0u;
        auto run_mma = [&](auto mt_tag) {
            constexpr int MT = decltype(mt_tag)::value;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int mr = mt * 16;
                unsigned a0[4], a1[4];
                wg_ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], wg_smem_addr(a_smem + wg_swz_a64(mr + (lane & 15), lane >> 4)));
                const unsigned sfa = (t4 < 2) ? uint32_t(*reinterpret_cast<const uint16_t*>(Asc_sub + (mr + grp + t4 * 8) * 4)) : 0u;
                wg_mma_mxfp8<0, 0>(acc[mt][0], a0, b0[0], b0[1], sfa, sfb);
                wg_mma_mxfp8<0, 1>(acc[mt][1], a0, b0[2], b0[3], sfa, sfb);
                wg_ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], wg_smem_addr(a_smem + wg_swz_a64(mr + (lane & 15), 2 + (lane >> 4))));
                wg_mma_mxfp8<1, 0>(acc[mt][0], a1, b1[0], b1[1], sfa, sfb);
                wg_mma_mxfp8<1, 1>(acc[mt][1], a1, b1[2], b1[3], sfa, sfb);
            }
        };
        switch (mact) {
            case 1: run_mma(std::integral_constant<int, 1>{}); break;
            case 2: run_mma(std::integral_constant<int, 2>{}); break;
            case 3: run_mma(std::integral_constant<int, 3>{}); break;
            case 4: run_mma(std::integral_constant<int, 4>{}); break;
            case 5: run_mma(std::integral_constant<int, 5>{}); break;
            case 6: run_mma(std::integral_constant<int, 6>{}); break;
            case 7: run_mma(std::integral_constant<int, 7>{}); break;
            default: run_mma(std::integral_constant<int, 8>{}); break;
        }
        if (ks + 1 < KS) {
            __syncthreads();
            load_a(ks + 1);
            wg_cp_commit();
        }
    }
    wg_cp_wait<0>();
    __syncthreads();

    constexpr int cols = kTN / 2;
    uint16_t* activated = reinterpret_cast<uint16_t*>(smem);
    const int n_base = warp_n * 16;
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        if (mt >= mact) continue;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + grp + half * 8;
            if (row >= n) continue;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = n_base + nt * 8 + t4 * 2;
                const float c0 = acc[mt][nt][2 * half];
                const float c1 = acc[mt][nt][2 * half + 1];
                activated[row * cols + (cl >> 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(wg_situ_softcap(c0, c1)));
            }
        }
    }
    __syncthreads();
    for (int i = tid * 8; i < n * cols; i += kNT * 8) {
        const int col = i % cols;
        if (n0 / 2 + col >= kInter) continue;
        uint16_t* dst = reinterpret_cast<uint16_t*>(inter_out) + (size_t)(pb + i / cols) * kInter + n0 / 2 + col;
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(activated + i);
    }
#endif
}

inline bool wg_is_smem_cap_error(cudaError_t e) {
    return e == cudaErrorInvalidValue || e == cudaErrorNotSupported || e == cudaErrorUnsupportedLimit;
}

inline bool wg_ensure_smem_mxfp8() {
    static std::atomic<int> state{0};
    int s = state.load(std::memory_order_acquire);
    if (s != 0) return s > 0;
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    cudaError_t e2 = cudaFuncSetAttribute(
        pf_wgemm_mxfp8_w13_wl_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        Mxfp8W13Cfg::SMEM);
    if (e2 == cudaSuccess) {
        state.store(1, std::memory_order_release);
        return true;
    }
    if (wg_is_smem_cap_error(e2)) {
        cudaGetLastError();
        state.store(-1, std::memory_order_release);
    }
    return false;
}

inline bool wg_ensure_smem_nvfp4(bool fused) {
    static std::atomic<int> state_unfused{0};
    static std::atomic<int> state_fused{0};
    std::atomic<int>& state = fused ? state_fused : state_unfused;
    int s = state.load(std::memory_order_acquire);
    if (s != 0) return s > 0;
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    cudaError_t err = fused
        ? cudaFuncSetAttribute(
              pf_wgemm_nvfp4_w13_wl_kernel<true>,
              cudaFuncAttributeMaxDynamicSharedMemorySize,
              Nvfp4W13Cfg::SMEM)
        : cudaFuncSetAttribute(
              pf_wgemm_nvfp4_w13_wl_kernel<false>,
              cudaFuncAttributeMaxDynamicSharedMemorySize,
              Nvfp4W13Cfg::SMEM);
    if (err == cudaSuccess) {
        state.store(1, std::memory_order_release);
        return true;
    }
    if (wg_is_smem_cap_error(err)) {
        cudaGetLastError();
        state.store(-1, std::memory_order_release);
    }
    return false;
}

inline bool wg_ensure_smem() {
    return wg_ensure_smem_nvfp4(false) && wg_ensure_smem_mxfp8();
}

} // namespace inkling::pf_wgemm
