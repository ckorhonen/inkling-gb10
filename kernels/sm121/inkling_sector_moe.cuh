// Runtime integration wrapper for 0-ULP TR=32 Sector MoE (NVFP4 + MXFP8).
//
// Gated strictly behind INKLING_MOE_SECTOR_TR32=1 (default 0 / OFF):
//   - When OFF: zero allocations, zero weight packing, zero runtime dispatch change.
//   - When ON: packs eligible layers eagerly during inkling_runtime_upload_layer
//     (so CUDA graph capture never allocates or synchronizes) and dispatches
//     for M in [INKLING_MOE_SECTOR_MIN_M (1), INKLING_MOE_SECTOR_MAX_M (128)].
//   - On any pack OOM/overflow or ineligible M/layer, falls back seamlessly to
//     the existing r257 MoE path.
#pragma once

#include "sector_moe_tr32.cuh"
#include "sector_moe_mxfp8_tr32.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace inkling {

constexpr int kSectorExperts  = 128;
constexpr int kSectorHidden   = 2304;
constexpr int kSectorInter    = 1152;
constexpr int kSectorTopK     = 8;
constexpr int kSectorMaxM     = 128;
constexpr int kSectorMaxPairs = kSectorMaxM * kSectorTopK;           // 1024
constexpr int kSectorMaxTiles = kSectorExperts + kSectorMaxPairs / 32; // 160

inline bool sector_env_enabled() {
    const char* ev = std::getenv("INKLING_MOE_SECTOR_TR32");
    return (ev && ev[0] == '1' && ev[1] == '\0');
}

inline int sector_env_int_clamped(const char* name, int def_val, int lo, int hi) {
    const char* ev = std::getenv(name);
    if (!ev || !ev[0]) return def_val;
    char* end = nullptr;
    long v = std::strtol(ev, &end, 10);
    if (end == ev || *end != '\0') return def_val;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<int>(v);
}

inline bool sector_env_skip_enabled() {
    const char* ev = std::getenv("INKLING_MOE_SECTOR_SKIP");
    return !(ev && ev[0] == '0' && ev[1] == '\0');
}

inline bool sector_env_deterministic_enabled() {
    const char* ev = std::getenv("INKLING_MOE_SECTOR_DETERMINISTIC");
    return !(ev && ev[0] == '0' && ev[1] == '\0');
}

inline bool sector_env_mxfp8_enabled() {
    const char* ev = std::getenv("INKLING_MOE_SECTOR_MXFP8");
    return !(ev && ev[0] == '0' && ev[1] == '\0');
}

inline bool sector_env_prefill_enabled() {
    const char* ev = std::getenv("INKLING_MOE_SECTOR_PREFILL");
    return (ev && ev[0] == '1' && ev[1] == '\0');
}

inline int sector_max_tiles_for_m(int M) {
    const int pairs = M * kSectorTopK;
    const int bnd = kSectorExperts + pairs / 32;
    return (bnd < pairs) ? bnd : pairs;
}

struct SectorLayerBank {
    dactyl_sector_moe_tr32::SectorBankTr32 nvfp4_up;
    dactyl_sector_moe_tr32::SectorBankTr32 nvfp4_dn;
    float* d_w13_factors;
    float* d_w2_factors;
    dactyl_sector_mxfp8_tr32::SectorMxfp8Tr32Bank mxfp8_up;
    dactyl_sector_mxfp8_tr32::SectorMxfp8Tr32Bank mxfp8_dn;
    bool has_nvfp4;
    bool has_mxfp8;
    size_t total_bytes;
};

struct SectorMoEScratch {
    int4*          d_tiles;      // [160]
    int*           d_tiles_n;    // [1]
    int*           d_pair_token; // [1024]
    int*           d_pair_dst;   // [1024]
    unsigned*      d_tile_done;  // [160] (zeroed at create, reset to 0 by last CTA)
    uint8_t*       d_up_codes;   // [128 * 2304] (fits NVFP4 1152B & MXFP8 2304B per row)
    uint8_t*       d_up_scales;  // [128 * 144]  (fits NVFP4 144B  & MXFP8 72B per row)
    float*         d_up_factors; // [128]
    uint8_t*       d_dn_codes;   // [1024 * 1152] (fits NVFP4 576B & MXFP8 1152B per row)
    uint8_t*       d_dn_scales;  // [1024 * 72]   (fits NVFP4 72B  & MXFP8 36B per row)
    float*         d_dn_factors; // [1024]
    __nv_bfloat16* d_act_bf16;    // [1024 * 1152] (NVFP4 Up && FuseQuant staging)
    __nv_bfloat16* d_dn_out_bf16; // [1024 * 2304] (Deterministic Down Combine=false slots)
    float*         d_acc_f32;     // [128 * 2304]  (Optional Down+Combine atomicAdd accumulator)
    unsigned*      d_mask_up;    // [160 * 576]   (fits NVFP4 288 u32 & MXFP8 576 u32 per tile)
    unsigned*      d_mask_dn;    // [160 * 288]   (fits NVFP4 144 u32 & MXFP8 288 u32 per tile)
};

inline void sector_destroy_layer_bank(SectorLayerBank* b) {
    if (!b) return;
    dactyl_sector_moe_tr32::destroy_bank(&b->nvfp4_up);
    dactyl_sector_moe_tr32::destroy_bank(&b->nvfp4_dn);
    if (b->d_w13_factors) cudaFree(b->d_w13_factors);
    if (b->d_w2_factors) cudaFree(b->d_w2_factors);
    dactyl_sector_mxfp8_tr32::destroy_bank(&b->mxfp8_up);
    dactyl_sector_mxfp8_tr32::destroy_bank(&b->mxfp8_dn);
    *b = SectorLayerBank{};
}

inline void sector_scratch_destroy(SectorMoEScratch* sc) {
    if (!sc) return;
    if (sc->d_tiles)      cudaFree(sc->d_tiles);
    if (sc->d_tiles_n)    cudaFree(sc->d_tiles_n);
    if (sc->d_pair_token) cudaFree(sc->d_pair_token);
    if (sc->d_pair_dst)   cudaFree(sc->d_pair_dst);
    if (sc->d_tile_done)  cudaFree(sc->d_tile_done);
    if (sc->d_up_codes)   cudaFree(sc->d_up_codes);
    if (sc->d_up_scales)  cudaFree(sc->d_up_scales);
    if (sc->d_up_factors) cudaFree(sc->d_up_factors);
    if (sc->d_dn_codes)   cudaFree(sc->d_dn_codes);
    if (sc->d_dn_scales)  cudaFree(sc->d_dn_scales);
    if (sc->d_dn_factors) cudaFree(sc->d_dn_factors);
    if (sc->d_act_bf16)    cudaFree(sc->d_act_bf16);
    if (sc->d_dn_out_bf16) cudaFree(sc->d_dn_out_bf16);
    if (sc->d_acc_f32)     cudaFree(sc->d_acc_f32);
    if (sc->d_mask_up)    cudaFree(sc->d_mask_up);
    if (sc->d_mask_dn)    cudaFree(sc->d_mask_dn);
    delete sc;
}

inline SectorMoEScratch* sector_scratch_create(cudaStream_t stream) {
    auto* sc = new SectorMoEScratch{};
    bool ok =
        cudaMalloc(&sc->d_tiles,      (size_t)kSectorMaxTiles * sizeof(int4)) == cudaSuccess &&
        cudaMalloc(&sc->d_tiles_n,    sizeof(int)) == cudaSuccess &&
        cudaMalloc(&sc->d_pair_token, (size_t)kSectorMaxPairs * sizeof(int)) == cudaSuccess &&
        cudaMalloc(&sc->d_pair_dst,   (size_t)kSectorMaxPairs * sizeof(int)) == cudaSuccess &&
        cudaMalloc(&sc->d_tile_done,  (size_t)kSectorMaxTiles * sizeof(unsigned)) == cudaSuccess &&
        cudaMalloc(&sc->d_up_codes,   (size_t)kSectorMaxM * kSectorHidden) == cudaSuccess &&
        cudaMalloc(&sc->d_up_scales,  (size_t)kSectorMaxM * (kSectorHidden / 16)) == cudaSuccess &&
        cudaMalloc(&sc->d_up_factors, (size_t)kSectorMaxM * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&sc->d_dn_codes,   (size_t)kSectorMaxPairs * kSectorInter) == cudaSuccess &&
        cudaMalloc(&sc->d_dn_scales,  (size_t)kSectorMaxPairs * (kSectorInter / 16)) == cudaSuccess &&
        cudaMalloc(&sc->d_dn_factors, (size_t)kSectorMaxPairs * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&sc->d_act_bf16,    (size_t)kSectorMaxPairs * kSectorInter * sizeof(__nv_bfloat16)) == cudaSuccess &&
        cudaMalloc(&sc->d_dn_out_bf16, (size_t)kSectorMaxPairs * kSectorHidden * sizeof(__nv_bfloat16)) == cudaSuccess &&
        cudaMalloc(&sc->d_acc_f32,     (size_t)kSectorMaxM * kSectorHidden * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&sc->d_mask_up,    (size_t)kSectorMaxTiles * (kSectorHidden / 4) * sizeof(unsigned)) == cudaSuccess &&
        cudaMalloc(&sc->d_mask_dn,    (size_t)kSectorMaxTiles * (kSectorInter / 4) * sizeof(unsigned)) == cudaSuccess;
    if (ok) {
        ok = (cudaMemsetAsync(sc->d_tile_done, 0, (size_t)kSectorMaxTiles * sizeof(unsigned), stream) == cudaSuccess &&
              cudaStreamSynchronize(stream) == cudaSuccess);
    }
    if (!ok) {
        cudaGetLastError();
        sector_scratch_destroy(sc);
        return nullptr;
    }
    return sc;
}

inline bool sector_pack_layer_nvfp4(
    const uint8_t* d_w13_fp4,
    const void* host_w13_scale,
    const void* host_w13_amax,
    float w13_outer_denom,
    const uint8_t* d_w2_fp4,
    const void* host_w2_scale,
    const void* host_w2_amax,
    float w2_outer_denom,
    cudaStream_t stream,
    SectorLayerBank* out)
{
    if (!d_w13_fp4 || !host_w13_scale || !host_w13_amax ||
        !d_w2_fp4  || !host_w2_scale  || !host_w2_amax || !out) {
        return false;
    }
    sector_destroy_layer_bank(out);
    constexpr size_t s13_bytes = (size_t)kSectorExperts * kSectorHidden * (kSectorHidden / 16); // 42,467,328
    constexpr size_t s2_bytes  = (size_t)kSectorExperts * kSectorHidden * (kSectorInter  / 16); // 21,233,664
    uint8_t* d_s13_tmp = nullptr;
    uint8_t* d_s2_tmp  = nullptr;
    bool ok = (cudaMalloc(&d_s13_tmp, s13_bytes) == cudaSuccess &&
               cudaMalloc(&d_s2_tmp,  s2_bytes)  == cudaSuccess &&
               cudaMemcpyAsync(d_s13_tmp, host_w13_scale, s13_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
               cudaMemcpyAsync(d_s2_tmp,  host_w2_scale,  s2_bytes,  cudaMemcpyHostToDevice, stream) == cudaSuccess &&
               cudaStreamSynchronize(stream) == cudaSuccess);
    if (ok) {
        ok = dactyl_sector_moe_tr32::pack_bank<kSectorHidden, true>(d_w13_fp4, d_s13_tmp, stream, &out->nvfp4_up) &&
             dactyl_sector_moe_tr32::pack_bank<kSectorInter, false>(d_w2_fp4,  d_s2_tmp,  stream, &out->nvfp4_dn);
    }
    if (d_s13_tmp) cudaFree(d_s13_tmp);
    if (d_s2_tmp)  cudaFree(d_s2_tmp);
    if (ok) {
        float h_f13[kSectorExperts];
        float h_f2[kSectorExperts];
        const auto* a13 = static_cast<const float*>(host_w13_amax);
        const auto* a2  = static_cast<const float*>(host_w2_amax);
        for (int e = 0; e < kSectorExperts; ++e) {
            h_f13[e] = (w13_outer_denom > 0.0f) ? (a13[e] / w13_outer_denom) : 1.0f;
            h_f2[e]  = (w2_outer_denom  > 0.0f) ? (a2[e]  / w2_outer_denom)  : 1.0f;
        }
        ok = (cudaMalloc(&out->d_w13_factors, sizeof(h_f13)) == cudaSuccess &&
              cudaMalloc(&out->d_w2_factors,  sizeof(h_f2))  == cudaSuccess &&
              cudaMemcpyAsync(out->d_w13_factors, h_f13, sizeof(h_f13), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
              cudaMemcpyAsync(out->d_w2_factors,  h_f2,  sizeof(h_f2),  cudaMemcpyHostToDevice, stream) == cudaSuccess &&
              cudaStreamSynchronize(stream) == cudaSuccess);
    }
    if (!ok) {
        sector_destroy_layer_bank(out);
        cudaGetLastError();
        return false;
    }
    out->has_nvfp4 = true;
    out->total_bytes = out->nvfp4_up.total_bytes + out->nvfp4_dn.total_bytes +
                       2 * kSectorExperts * sizeof(float);
    return true;
}

inline bool sector_pack_layer_mxfp8(
    const uint8_t* d_w13_fp8,
    const uint8_t* d_w13_scale,
    const uint8_t* d_w2_fp8,
    const uint8_t* d_w2_scale,
    cudaStream_t stream,
    SectorLayerBank* out)
{
    if (!d_w13_fp8 || !d_w13_scale || !d_w2_fp8 || !d_w2_scale || !out) return false;
    sector_destroy_layer_bank(out);
    bool ok = dactyl_sector_mxfp8_tr32::pack_bank<kSectorHidden, true>(d_w13_fp8, d_w13_scale, stream, &out->mxfp8_up) &&
              dactyl_sector_mxfp8_tr32::pack_bank<kSectorInter, false>(d_w2_fp8,  d_w2_scale,  stream, &out->mxfp8_dn);
    if (!ok) {
        sector_destroy_layer_bank(out);
        cudaGetLastError();
        return false;
    }
    out->has_mxfp8 = true;
    out->total_bytes = out->mxfp8_up.total_bytes + out->mxfp8_dn.total_bytes;
    return true;
}

// Single-CTA TR=32 routing builder for M <= 128 (top-8 experts in [0, 128)).
__global__ void sector_route_top8_tr32_kernel(
    const int32_t* __restrict__ top8_ids,
    int n_pairs,
    int max_tiles,
    int4* __restrict__ tiles,
    int* __restrict__ tiles_n,
    int* __restrict__ pair_token,
    int* __restrict__ pair_dst)
{
    __shared__ int s_counts[kSectorExperts];
    __shared__ int s_cursor[kSectorExperts];
    __shared__ int s_warp_p[4];
    __shared__ int s_warp_t[4];
    __shared__ int s_warp_p_off[4];
    __shared__ int s_warp_t_off[4];

    const int tid  = threadIdx.x; // 0..127 (1 thread per expert)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_counts[tid] = 0;
    __syncthreads();

    for (int i = tid; i < n_pairs; i += kSectorExperts) {
        const int e = top8_ids[i];
        if (e >= 0 && e < kSectorExperts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    const int c  = s_counts[tid];
    const int nt = (c + 31) >> 5;
    int p_scan = c;
    int t_scan = nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int pv = __shfl_up_sync(0xffffffffu, p_scan, off);
        int tv = __shfl_up_sync(0xffffffffu, t_scan, off);
        if (lane >= off) {
            p_scan += pv;
            t_scan += tv;
        }
    }
    if (lane == 31) {
        s_warp_p[warp] = p_scan;
        s_warp_t[warp] = t_scan;
    }
    __syncthreads();

    if (tid == 0) {
        int ap = 0, at = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            s_warp_p_off[w] = ap;
            s_warp_t_off[w] = at;
            ap += s_warp_p[w];
            at += s_warp_t[w];
        }
        *tiles_n = (at < max_tiles) ? at : max_tiles;
    }
    __syncthreads();

    const int p_excl = s_warp_p_off[warp] + (p_scan - c);
    const int t_excl = s_warp_t_off[warp] + (t_scan - nt);
    s_cursor[tid] = p_excl;
    for (int k = 0; k < nt; ++k) {
        const int ti = t_excl + k;
        if (ti < max_tiles) {
            const int rem = c - k * 32;
            tiles[ti] = make_int4(tid, p_excl + k * 32, (rem < 32) ? rem : 32, 0);
        }
    }
    __syncthreads();

    for (int i = tid; i < n_pairs; i += kSectorExperts) {
        const int e = top8_ids[i];
        if (e >= 0 && e < kSectorExperts) {
            const int pos = atomicAdd(&s_cursor[e], 1);
            pair_token[pos] = i >> 3;
            pair_dst[pos]   = i;
        }
    }
}

// Quantize BF16 [M, 2304] -> NVFP4 codes/scales/factors matching sector_fuse_quant_tr32 bit-for-bit.
__global__ void __launch_bounds__(160) sector_quant_x_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    int M,
    uint8_t* __restrict__ up_codes,
    uint8_t* __restrict__ up_scales,
    float* __restrict__ up_factors)
{
    constexpr int K  = kSectorHidden; // 2304
    constexpr int NB = K / 16;        // 144
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x; // 0..159 (5 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float f0[8] = {}, f1[8] = {};
    float lmax = 0.0f;
    if (tid < NB) {
        const uint4* src_row = reinterpret_cast<const uint4*>(x_bf16 + (size_t)m * K);
        const uint4 raw0 = __ldcg(src_row + tid * 2 + 0);
        const uint4 raw1 = __ldcg(src_row + tid * 2 + 1);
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
    __shared__ float s_wmax[5];
    float wm = lmax;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    }
    if (lane == 0) s_wmax[warp] = wm;
    __syncthreads();

    const float rmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]),
                             fmaxf(fmaxf(s_wmax[2], s_wmax[3]), s_wmax[4]));
    const float rfac = rmax * (1.0f / (448.0f * 6.0f));
    if (tid == 0) up_factors[m] = rfac;
    if (tid < NB) {
        uint2 q = make_uint2(0u, 0u);
        uint8_t sc_b = 0u;
        if (rfac > 0.0f) {
            sc_b = dactyl_sector_moe_tr32::sector_f2e4m3_inline(__fdiv_rn(lmax, __fmul_rn(6.0f, rfac)));
            const float sc_f = dactyl_sector_moe_tr32::sector_e4m3_to_f_inline(sc_b);
            if (sc_f > 0.0f) {
                const float inv = __frcp_rn(__fmul_rn(sc_f, rfac));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    f0[i] = __fmul_rn(f0[i], inv);
                    f1[i] = __fmul_rn(f1[i], inv);
                }
                q.x = dactyl_sector_moe_tr32::sector_pack8_e2m1_inline(f0);
                q.y = dactyl_sector_moe_tr32::sector_pack8_e2m1_inline(f1);
            }
        }
        reinterpret_cast<uint2*>(up_codes + (size_t)m * (K / 2))[tid] = q;
        up_scales[(size_t)m * NB + tid] = sc_b;
    }
}

// Quantize BF16 [M, 2304] -> MXFP8 codes/scales matching k_sector_quant_and_mask_down_mxfp8_tr32 bit-for-bit.
__global__ void __launch_bounds__(576) sector_quant_x_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    int M,
    uint8_t* __restrict__ up_codes,
    uint8_t* __restrict__ up_scales)
{
    constexpr int K  = kSectorHidden; // 2304
    constexpr int NB = K / 32;        // 72
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..575 (72 blocks x 8 threads/block = 18 full warps)
    const int blk = tid >> 3;    // 0..71
    const int sub = tid & 7;     // 0..7
    const int lane = tid & 31;
    const unsigned shfl_mask = 0xffu << (lane & ~7);

    const uint2 v = reinterpret_cast<const uint2*>(x_bf16 + (size_t)m * K)[tid];
    const float f0 = dactyl_sector_mxfp8_tr32::sector_bf_lo(v.x);
    const float f1 = dactyl_sector_mxfp8_tr32::sector_bf_hi(v.x);
    const float f2 = dactyl_sector_mxfp8_tr32::sector_bf_lo(v.y);
    const float f3 = dactyl_sector_mxfp8_tr32::sector_bf_hi(v.y);
    float mx = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    #pragma unroll
    for (int delta = 4; delta > 0; delta >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(shfl_mask, mx, delta, 8));
    }
    const int ex = dactyl_sector_mxfp8_tr32::sector_mx_exp(mx);
    const float inv = dactyl_sector_mxfp8_tr32::sector_mx_inv(ex);
    const unsigned q = dactyl_sector_mxfp8_tr32::sector_cvt_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
    reinterpret_cast<unsigned*>(up_codes + (size_t)m * K)[tid] = q;
    if (sub == 0) {
        up_scales[(size_t)m * NB + blk] = static_cast<uint8_t>(ex + 127);
    }
}

__global__ void sector_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

// Fixed-order k=0..7 FP32 slot reduction (zero atomics, bit-exact across M=1..128!).
__global__ void sector_reduce_top8_bf16_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ slots,
    const float* __restrict__ top8_w,
    __nv_bfloat16* __restrict__ out_bf16)
{
    const int m = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < kSectorTopK; ++k) {
        const size_t slot = static_cast<size_t>(m) * kSectorTopK + k;
        acc = fmaf(__bfloat162float(slots[slot * kSectorHidden + c]), __ldg(top8_w + slot), acc);
    }
    out_bf16[static_cast<size_t>(m) * kSectorHidden + c] = __float2bfloat16_rn(acc);
}

inline int sector_launch_layer(
    SectorMoEScratch* sc,
    const SectorLayerBank& bank,
    bool is_mxfp8,
    bool use_skip,
    bool deterministic,
    const __nv_bfloat16* x_bf16,
    const int32_t* top8_ids,
    const float* top8_w,
    __nv_bfloat16* out_bf16,
    int M,
    cudaStream_t stream)
{
    if (!sc || M <= 0 || M > kSectorMaxM) return -1;
    if (is_mxfp8 ? !bank.has_mxfp8 : !bank.has_nvfp4) return -1;

    const int n_pairs   = M * kSectorTopK;
    const int max_tiles = sector_max_tiles_for_m(M);
    if (!deterministic) {
        if (cudaMemsetAsync(sc->d_acc_f32, 0, (size_t)M * kSectorHidden * sizeof(float), stream) != cudaSuccess) {
            return static_cast<int>(cudaGetLastError());
        }
    }
    sector_route_top8_tr32_kernel<<<1, kSectorExperts, 0, stream>>>(
        top8_ids, n_pairs, max_tiles,
        sc->d_tiles, sc->d_tiles_n, sc->d_pair_token, sc->d_pair_dst);

    if (!is_mxfp8) {
        sector_quant_x_nvfp4_kernel<<<M, 160, 0, stream>>>(
            x_bf16, M, sc->d_up_codes, sc->d_up_scales, sc->d_up_factors);
        if (use_skip) {
            dactyl_sector_moe_tr32::launch_sector_up_fused_quant_tr32_bank<true>(
                bank.nvfp4_up,
                sc->d_up_codes, sc->d_up_scales, sc->d_up_factors, bank.d_w13_factors,
                sc->d_tiles, sc->d_tiles_n, max_tiles, sc->d_pair_token, sc->d_act_bf16,
                sc->d_tile_done, sc->d_dn_codes, sc->d_dn_scales, sc->d_dn_factors,
                sc->d_mask_up, sc->d_mask_dn, stream);
            if (deterministic) {
                dactyl_sector_moe_tr32::launch_sector_down_prequant_tr32_bank<true, false>(
                    bank.nvfp4_dn,
                    sc->d_dn_codes, sc->d_dn_scales, sc->d_dn_factors, bank.d_w2_factors,
                    sc->d_tiles, sc->d_tiles_n, max_tiles, sc->d_pair_dst, top8_w,
                    sc->d_dn_out_bf16, nullptr, sc->d_mask_dn, stream);
            } else {
                dactyl_sector_moe_tr32::launch_sector_down_prequant_tr32_bank<true, true>(
                    bank.nvfp4_dn,
                    sc->d_dn_codes, sc->d_dn_scales, sc->d_dn_factors, bank.d_w2_factors,
                    sc->d_tiles, sc->d_tiles_n, max_tiles, sc->d_pair_dst, top8_w,
                    nullptr, sc->d_acc_f32, sc->d_mask_dn, stream);
            }
        } else {
            dactyl_sector_moe_tr32::launch_sector_up_fused_quant_tr32_bank<false>(
                bank.nvfp4_up,
                sc->d_up_codes, sc->d_up_scales, sc->d_up_factors, bank.d_w13_factors,
                sc->d_tiles, sc->d_tiles_n, max_tiles, sc->d_pair_token, sc->d_act_bf16,
                sc->d_tile_done, sc->d_dn_codes, sc->d_dn_scales, sc->d_dn_factors,
                sc->d_mask_up, sc->d_mask_dn, stream);
            if (deterministic) {
                dactyl_sector_moe_tr32::launch_sector_down_prequant_tr32_bank<false, false>(
                    bank.nvfp4_dn,
                    sc->d_dn_codes, sc->d_dn_scales, sc->d_dn_factors, bank.d_w2_factors,
                    sc->d_tiles, sc->d_tiles_n, max_tiles, sc->d_pair_dst, top8_w,
                    sc->d_dn_out_bf16, nullptr, sc->d_mask_dn, stream);
            } else {
                dactyl_sector_moe_tr32::launch_sector_down_prequant_tr32_bank<false, true>(
                    bank.nvfp4_dn,
                    sc->d_dn_codes, sc->d_dn_scales, sc->d_dn_factors, bank.d_w2_factors,
                    sc->d_tiles, sc->d_tiles_n, max_tiles, sc->d_pair_dst, top8_w,
                    nullptr, sc->d_acc_f32, sc->d_mask_dn, stream);
            }
        }
    } else {
        sector_quant_x_mxfp8_kernel<<<M, 576, 0, stream>>>(
            x_bf16, M, sc->d_up_codes, sc->d_up_scales);
        if (use_skip) {
            dactyl_sector_mxfp8_tr32::launch_sector_up_fused_quant_tr32_bank<true>(
                bank.mxfp8_up,
                sc->d_up_codes, sc->d_up_scales,
                sc->d_tiles, sc->d_tiles_n, max_tiles, sc->d_pair_token,
                sc->d_dn_codes, sc->d_dn_scales,
                sc->d_mask_up, sc->d_mask_dn, stream);
            if (deterministic) {
                dactyl_sector_mxfp8_tr32::launch_sector_down_prequant_tr32_bank<true, false>(
                    bank.mxfp8_dn,
                    sc->d_dn_codes, sc->d_dn_scales,
                    sc->d_tiles, sc->d_tiles_n, max_tiles, sc->d_pair_dst, top8_w,
                    sc->d_dn_out_bf16, nullptr, sc->d_mask_dn, stream);
            } else {
                dactyl_sector_mxfp8_tr32::launch_sector_down_prequant_tr32_bank<true, true>(
                    bank.mxfp8_dn,
                    sc->d_dn_codes, sc->d_dn_scales,
                    sc->d_tiles, sc->d_tiles_n, max_tiles, sc->d_pair_dst, top8_w,
                    nullptr, sc->d_acc_f32, sc->d_mask_dn, stream);
            }
        } else {
            dactyl_sector_mxfp8_tr32::launch_sector_up_fused_quant_tr32_bank<false>(
                bank.mxfp8_up,
                sc->d_up_codes, sc->d_up_scales,
                sc->d_tiles, sc->d_tiles_n, max_tiles, sc->d_pair_token,
                sc->d_dn_codes, sc->d_dn_scales,
                sc->d_mask_up, sc->d_mask_dn, stream);
            if (deterministic) {
                dactyl_sector_mxfp8_tr32::launch_sector_down_prequant_tr32_bank<false, false>(
                    bank.mxfp8_dn,
                    sc->d_dn_codes, sc->d_dn_scales,
                    sc->d_tiles, sc->d_tiles_n, max_tiles, sc->d_pair_dst, top8_w,
                    sc->d_dn_out_bf16, nullptr, sc->d_mask_dn, stream);
            } else {
                dactyl_sector_mxfp8_tr32::launch_sector_down_prequant_tr32_bank<false, true>(
                    bank.mxfp8_dn,
                    sc->d_dn_codes, sc->d_dn_scales,
                    sc->d_tiles, sc->d_tiles_n, max_tiles, sc->d_pair_dst, top8_w,
                    nullptr, sc->d_acc_f32, sc->d_mask_dn, stream);
            }
        }
    }

    if (deterministic) {
        sector_reduce_top8_bf16_to_bf16_kernel<<<dim3(kSectorHidden / 256, M), 256, 0, stream>>>(
            sc->d_dn_out_bf16, top8_w, out_bf16);
    } else {
        const int n_out = M * kSectorHidden;
        sector_f32_to_bf16_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(
            sc->d_acc_f32, out_bf16, n_out);
    }
    return static_cast<int>(cudaPeekAtLastError());
}

} // namespace inkling
