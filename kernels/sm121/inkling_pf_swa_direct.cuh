// Adapted for inkling-gb10 from knapcio/Inkling-2-Mini-1x-DGX-Spark (via spark-plug @ 4d9ee1bf,
// kernels/inkling_prefill_attn.cuh). See THIRD_PARTY_NOTICES.md.
//
// MIT License
//
// Copyright (c) 2026 Zbigniew Majewski
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Adaptation notes for inkling-gb10 (sm_121a):
//   - Direct SWA-2048 flat ring-buffer reads (slot = pos & PF_SWA_MASK, zero gather copy,
//     zero block_table indirection).
//   - Computes relative-position bias inside the kernel using 10x m16n8k16 Tensor-Core MMAs
//     reading inkling-gb10's transposed rel_proj_t[1024, 16] directly via coalesced 32-bit
//     __ldg loads (replaces 2,048 scalar pf_fa_rel_dot16 dots per warp per 64-key tile;
//     requires zero pack_proj preprocessing and zero s_proj SMEM staging).
//   - kTStride=88 BF16 sheared staging matches SGLang FA4's BF16 einsum (rel_bias = bf16(r @ proj)),
//     using 44,032 B total SMEM at kW=4 (2 CTAs/SM on GB10) vs 88,064 B (1 CTA/SM) in
//     pf_causal_attn_bf16_tc_fast_kernel<..., REL_STAGE=true>.
//     Note: BF16 bias rounding differs by <= 0.5 BF16 ULP from unrounded FP32 pf_fa_rel_dot16;
//     gate Fidelity NLL delta on GB10 before enabling by default.
//   - Fused sink + optional BF16-boundary sigmoid(gate) epilogue matches pf_fa_store_out.
//   - Opt-in via INKLING_PF_SWA_DIRECT=0/1/2 (default 0):
//       0: disabled (existing pf_causal_attn_bf16_tc_fast_kernel path, zero behavior change)
//       1: kW=4 (BM=64, BN=64, 128 thr, 44,032 B SMEM, 2 CTAs/SM)
//       2: kW=8 (BM=128, BN=64, 256 thr, 55,296 B SMEM, 1 CTA/SM)
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <math.h>
#include <stdint.h>

namespace inkling_swa_direct {

constexpr int kD = 128;          // head dim
constexpr int kBN = 64;          // keys per tile
constexpr int kQHeads = 24;
constexpr int kKvHeads = 8;
constexpr int kQDim = kQHeads * kD;     // 3072
constexpr int kKvDim = kKvHeads * kD;   // 1024
constexpr int kRelDim = kQHeads * 16;   // 384
constexpr int kRelExtent = 1024;        // distance d in [0, 1024)
constexpr int kWindowLeft = 1023;       // visible j >= pos - 1023 (1024-token window)
constexpr int kSwaMask = 2047;          // SWA-2048 ring buffer mask
constexpr int kTStride = 88;            // BF16 elements per staged bias row
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2   = 0.6931471805599453f;

constexpr int tstage_bytes(int warps) { return warps * 16 * kTStride * 2; }

struct Params {
    const __nv_bfloat16* q;          // [M, 24, 128]
    const __nv_bfloat16* r_cur;      // [M, 24, 16]
    const __nv_bfloat16* rel_proj_t; // [1024, 16] row-major (transposed vs upstream)
    const __nv_bfloat16* sinks;      // [M, 24]
    const __nv_bfloat16* k_ring;     // [2048, 8, 128]
    const __nv_bfloat16* v_ring;     // [2048, 8, 128]
    const __nv_bfloat16* gate;       // [M, 3072] or nullptr
    __nv_bfloat16* out;              // [M, 3072]
    int pos_base;
    int M;
    float scale;                     // rsqrtf(128.0f)
};

namespace dev {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int n = valid ? 16 : 0;  // 0: zero-fill, nothing read from global memory
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src), "r"(n) : "memory");
#else
    (void)dst; (void)src; (void)valid;
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
#else
    r0 = r1 = r2 = r3 = 0u; (void)addr;
#endif
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
#else
    r0 = r1 = r2 = r3 = 0u; (void)addr;
#endif
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ float ex2(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t ld_u32(const __nv_bfloat16* p) {
    return __ldg(reinterpret_cast<const unsigned int*>(p));
}

__device__ __forceinline__ float sigmoid_exact(float x) {
    return 1.0f / (1.0f + expf(-x));
}

}  // namespace dev

template <int kW, bool kGate>
__global__ void __launch_bounds__(kW * 32, 8 / kW) pf_swa_direct_kernel(const Params p) {
    static_assert(kW == 4 || kW == 8, "kW must be 4 or 8");
    constexpr int kThr = kW * 32;
    constexpr int kBMw = 16 * kW;
    using namespace dev;

    __shared__ __align__(128) __nv_bfloat16 sK[kBN * kD];
    __shared__ __align__(128) __nv_bfloat16 sV[kBN * kD];
    extern __shared__ __align__(16) __nv_bfloat16 sT[];  // kW * 16 * kTStride BF16 (dynamic)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int qd = lane & 3;

    // Heads fastest so all 24 Q-heads (8 GQA-3 groups) of a Q-tile hit L2 KV simultaneously.
    const int lin = static_cast<int>(gridDim.x - 1 - blockIdx.x);
    const int head = lin % kQHeads;
    const int tile = lin / kQHeads;
    const int kvh = head / 3;

    const int sq = p.M;
    const int off = p.pos_base;
    const int sk = off + sq;
    const int m0 = tile * kBMw;
    if (m0 >= sq) return;

    const int lo_key = max(0, m0 + off - kWindowLeft);
    const int hi_key = min(sk, m0 + kBMw + off);
    const int nb_lo = lo_key / kBN;
    const int nb_hi = (hi_key > lo_key) ? (hi_key / kBN + (hi_key % kBN != 0)) : nb_lo;

    const int wrow0 = m0 + warp * 16;
    const bool warp_rows = (wrow0 < sq);
    const int pw0 = wrow0 + off;

    // Load Q [16, 128] and r [16, 16] A-fragments into registers.
    uint32_t qa[8][4];
    uint32_t ra[4];
    {
        const int r0 = wrow0 + g;
        const int r1 = r0 + 8;
        const bool v0 = (r0 < sq);
        const bool v1 = (r1 < sq);
        const size_t t0 = static_cast<size_t>(v0 ? r0 : 0);
        const size_t t1 = static_cast<size_t>(v1 ? r1 : 0);
        const __nv_bfloat16* q0 = p.q + t0 * kQDim + static_cast<size_t>(head) * kD;
        const __nv_bfloat16* q1 = p.q + t1 * kQDim + static_cast<size_t>(head) * kD;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int c = 16 * kk + 2 * qd;
            qa[kk][0] = v0 ? ld_u32(q0 + c) : 0u;
            qa[kk][1] = v1 ? ld_u32(q1 + c) : 0u;
            qa[kk][2] = v0 ? ld_u32(q0 + c + 8) : 0u;
            qa[kk][3] = v1 ? ld_u32(q1 + c + 8) : 0u;
        }
        const __nv_bfloat16* rr0 = p.r_cur + t0 * kRelDim + static_cast<size_t>(head) * 16;
        const __nv_bfloat16* rr1 = p.r_cur + t1 * kRelDim + static_cast<size_t>(head) * 16;
        ra[0] = v0 ? ld_u32(rr0 + 2 * qd) : 0u;
        ra[1] = v1 ? ld_u32(rr1 + 2 * qd) : 0u;
        ra[2] = v0 ? ld_u32(rr0 + 2 * qd + 8) : 0u;
        ra[3] = v1 ? ld_u32(rr1 + 2 * qd + 8) : 0u;
    }

    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float mrow[2] = {-INFINITY, -INFINITY};
    float lrow[2] = {0.0f, 0.0f};

    // Direct SWA-2048 ring tile loader: 16-byte XOR-swizzled rows via cp.async.cg.L2::128B.
    auto load_tile = [&](__nv_bfloat16* dst, const __nv_bfloat16* ring, int nb) {
        const int n0 = nb * kBN;
        const int chunk = tid & 15;
        const __nv_bfloat16* src_safe = ring + static_cast<size_t>(kvh) * kD + chunk * 8;
        #pragma unroll
        for (int i = 0; i < (kBN * 16) / kThr; ++i) {
            const int row = (tid >> 4) + i * (kThr / 16);
            const int j = n0 + row;
            const bool ok = (j >= lo_key) && (j < sk);
            __nv_bfloat16* target = dst + row * kD + ((chunk ^ (row & 7)) * 8);
            const int slot = j & kSwaMask;
            const __nv_bfloat16* src = ok
                ? (ring + static_cast<size_t>(slot) * kKvDim + static_cast<size_t>(kvh) * kD + chunk * 8)
                : src_safe;
            cp_async16(smem_u32(target), src, ok);
        }
    };

    __nv_bfloat16* tw = sT + warp * 16 * kTStride;
    const int par = g & 1;  // odd rows shifted +1 so sheared uint32_t reads stay 4-byte aligned
    const __nv_bfloat16* proj_t = p.rel_proj_t;
    const float scale_log2e = p.scale * kLog2e;

    if (nb_hi > nb_lo) {
        load_tile(sK, p.k_ring, nb_hi - 1);
    }
    cp_commit();

    for (int nb = nb_hi - 1; nb >= nb_lo; --nb) {
        const int n0 = nb * kBN;
        cp_wait_all();
        __syncthreads();  // K(nb) visible; every warp done reading V(nb + 1)
        load_tile(sV, p.v_ring, nb);
        cp_commit();

        const bool active = warp_rows && (n0 <= pw0 + 15) && (n0 + kBN - 1 >= pw0 - kWindowLeft);
        float s[8][4];
        if (active) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.0f;

            // S = Q @ K^T
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int key = 8 * (2 * np + (lane >> 4)) + (lane & 7);
                    const int chunk = 2 * kk + ((lane >> 3) & 1);
                    uint32_t b0, b1, b2, b3;
                    ldsm_x4(b0, b1, b2, b3, smem_u32(sK + key * kD + ((chunk ^ (key & 7)) * 8)));
                    mma_bf16(s[2 * np], qa[kk], b0, b1);
                    mma_bf16(s[2 * np + 1], qa[kk], b2, b3);
                }
            }

            // Relative-position bias via 10x m16n8k16 MMAs on transposed rel_proj_t[1024, 16].
            const int dbase = pw0 - n0 - (kBN - 1);
            if (dbase < kRelExtent) {
                #pragma unroll
                for (int ct = 0; ct < 10; ++ct) {
                    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const int d = dbase + 8 * ct + g;
                    const bool in = (d >= 0) && (d < kRelExtent);
                    uint32_t b0 = 0u, b1 = 0u;
                    if (in) {
                        const __nv_bfloat16* pr = proj_t + static_cast<size_t>(d) * 16 + 2 * qd;
                        b0 = ld_u32(pr);
                        b1 = ld_u32(pr + 8);
                    }
                    mma_bf16(t, ra, b0, b1);
                    const int col = 8 * ct + 2 * qd + par;
                    tw[g * kTStride + col]           = __float2bfloat16_rn(t[0]);
                    tw[g * kTStride + col + 1]       = __float2bfloat16_rn(t[1]);
                    tw[(g + 8) * kTStride + col]     = __float2bfloat16_rn(t[2]);
                    tw[(g + 8) * kTStride + col + 1] = __float2bfloat16_rn(t[3]);
                }
                __syncwarp();
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int a = g + 8 * h;
                        const int s1 = a + (kBN - 2) - 8 * nt - 2 * qd + par;  // guaranteed even
                        const uint32_t w = *reinterpret_cast<const uint32_t*>(tw + a * kTStride + s1);
                        const float b_e0 = __uint_as_float(w & 0xffff0000u);  // key n0 + 8*nt + 2*qd
                        const float b_e1 = __uint_as_float(w << 16);          // key n0 + 8*nt + 2*qd + 1
                        s[nt][2 * h]     = fmaf(s[nt][2 * h],     scale_log2e, b_e0 * kLog2e);
                        s[nt][2 * h + 1] = fmaf(s[nt][2 * h + 1], scale_log2e, b_e1 * kLog2e);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s[i][0] *= scale_log2e;
                    s[i][1] *= scale_log2e;
                    s[i][2] *= scale_log2e;
                    s[i][3] *= scale_log2e;
                }
            }

            // Causal + SWA-1024 window mask.
            const bool need_mask = (n0 + kBN - 1 > pw0) || (n0 < pw0 + 15 - kWindowLeft);
            if (need_mask) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int a = g + 8 * (e >> 1);
                        const int j = n0 + 8 * nt + 2 * qd + (e & 1);
                        const int pr = pw0 + a;
                        if (j > pr || j < pr - kWindowLeft) s[nt][e] = -INFINITY;
                    }
                }
            }

            // Online softmax (4-way binary-tree max/sum + warp-uniform alpha==1 skip).
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float m0_ = fmaxf(s[0][2 * h], s[0][2 * h + 1]);
                const float m1_ = fmaxf(s[1][2 * h], s[1][2 * h + 1]);
                const float m2_ = fmaxf(s[2][2 * h], s[2][2 * h + 1]);
                const float m3_ = fmaxf(s[3][2 * h], s[3][2 * h + 1]);
                const float m4_ = fmaxf(s[4][2 * h], s[4][2 * h + 1]);
                const float m5_ = fmaxf(s[5][2 * h], s[5][2 * h + 1]);
                const float m6_ = fmaxf(s[6][2 * h], s[6][2 * h + 1]);
                const float m7_ = fmaxf(s[7][2 * h], s[7][2 * h + 1]);
                float mx = fmaxf(fmaxf(fmaxf(m0_, m1_), fmaxf(m2_, m3_)),
                                 fmaxf(fmaxf(m4_, m5_), fmaxf(m6_, m7_)));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float mold = mrow[h];
                const float mnew = fmaxf(mold, mx);
                const float muse = (mnew == -INFINITY) ? 0.0f : mnew;
                const bool need_scale = (mnew > mold) && (mold != -INFINITY);
                const float alpha = (mold == -INFINITY) ? 0.0f : (need_scale ? ex2(mold - muse) : 1.0f);
                mrow[h] = mnew;
                float ps[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float p0 = ex2(s[2 * k][2 * h] - muse);
                    const float p1 = ex2(s[2 * k][2 * h + 1] - muse);
                    const float p2 = ex2(s[2 * k + 1][2 * h] - muse);
                    const float p3 = ex2(s[2 * k + 1][2 * h + 1] - muse);
                    s[2 * k][2 * h] = p0;
                    s[2 * k][2 * h + 1] = p1;
                    s[2 * k + 1][2 * h] = p2;
                    s[2 * k + 1][2 * h + 1] = p3;
                    ps[k] = (p0 + p1) + (p2 + p3);
                }
                const float sum = (ps[0] + ps[1]) + (ps[2] + ps[3]);
                lrow[h] = lrow[h] * alpha + sum;
                if (__any_sync(0xffffffffu, alpha != 1.0f)) {
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        o[dn][2 * h] *= alpha;
                        o[dn][2 * h + 1] *= alpha;
                    }
                }
            }
        }

        cp_wait_all();
        __syncthreads();  // V(nb) visible; every warp done with K(nb)
        if (nb - 1 >= nb_lo) {
            load_tile(sK, p.k_ring, nb - 1);
        }
        cp_commit();

        if (active) {
            // O += P @ V
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t pa[4];
                pa[0] = pack_bf16(s[2 * kk][0], s[2 * kk][1]);
                pa[1] = pack_bf16(s[2 * kk][2], s[2 * kk][3]);
                pa[2] = pack_bf16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
                pa[3] = pack_bf16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
                #pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int i4 = lane >> 3;
                    const int key = 16 * kk + 8 * (i4 & 1) + (lane & 7);
                    const int chunk = 2 * dp + (i4 >> 1);
                    uint32_t v0, v1, v2, v3;
                    ldsm_x4_t(v0, v1, v2, v3, smem_u32(sV + key * kD + ((chunk ^ (key & 7)) * 8)));
                    mma_bf16(o[2 * dp], pa, v0, v1);
                    mma_bf16(o[2 * dp + 1], pa, v2, v3);
                }
            }
        }
    }
    cp_wait_all();

    // Epilogue: sink normalization + optional fused BF16-boundary sigmoid(gate).
    __nv_bfloat16* wbuf = nullptr;
    if constexpr (kGate) {
        __syncthreads();  // sK / sV free once every warp exits the mainloop
        wbuf = (warp < 4) ? (sK + warp * 16 * kD) : (sV + (warp - 4) * 16 * kD);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = 2 * i + (lane >> 4);
            const int cc = (lane & 15) * 8;
            if (wrow0 + rr < sq) {
                const size_t t = static_cast<size_t>(wrow0 + rr);
                *reinterpret_cast<uint4*>(wbuf + rr * kD + (((cc >> 3) ^ (rr & 7)) * 8)) =
                    *reinterpret_cast<const uint4*>(p.gate + t * kQDim + static_cast<size_t>(head) * kD + cc);
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float l = lrow[h];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        const int row = wrow0 + g + 8 * h;
        if (row < sq) {
            const bool ok = (l > 0.0f) && (l == l);
            const size_t t = static_cast<size_t>(row);
            const float m_nat = mrow[h] * kLn2;
            const float sl = __bfloat162float(__ldg(p.sinks + t * kQHeads + head));
            const float l_tot = ok ? (l + expf(sl - m_nat)) : 0.0f;
            const float inv_s = (l_tot > 0.0f && l_tot == l_tot) ? (1.0f / l_tot) : 0.0f;
            if constexpr (kGate) {
                const int rl = g + 8 * h;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    __nv_bfloat162* cell = reinterpret_cast<__nv_bfloat162*>(
                        wbuf + rl * kD + ((dn ^ (rl & 7)) * 8) + 2 * qd);
                    const __nv_bfloat162 gg = *cell;
                    // Exact BF16 boundary before sigmoid gate (matches inkling-gb10 pf_fa_store_out).
                    const float a0 = __bfloat162float(__float2bfloat16(o[dn][2 * h] * inv_s));
                    const float a1 = __bfloat162float(__float2bfloat16(o[dn][2 * h + 1] * inv_s));
                    const float s0 = sigmoid_exact(__low2float(gg));
                    const float s1 = sigmoid_exact(__high2float(gg));
                    *cell = __floats2bfloat162_rn(a0 * s0, a1 * s1);
                }
            } else {
                __nv_bfloat16* orow = p.out + t * kQDim + static_cast<size_t>(head) * kD;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    *reinterpret_cast<__nv_bfloat162*>(orow + 8 * dn + 2 * qd) =
                        __floats2bfloat162_rn(o[dn][2 * h] * inv_s, o[dn][2 * h + 1] * inv_s);
                }
            }
        }
    }

    if constexpr (kGate) {
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = 2 * i + (lane >> 4);
            const int cc = (lane & 15) * 8;
            if (wrow0 + rr < sq) {
                const size_t t = static_cast<size_t>(wrow0 + rr);
                *reinterpret_cast<uint4*>(p.out + t * kQDim + static_cast<size_t>(head) * kD + cc) =
                    *reinterpret_cast<const uint4*>(wbuf + rr * kD + (((cc >> 3) ^ (rr & 7)) * 8));
            }
        }
    }
}

inline void launch_pf_swa_direct(
    const __nv_bfloat16* q,
    const __nv_bfloat16* r_cur,
    const __nv_bfloat16* rel_proj_t,
    const __nv_bfloat16* sinks,
    const __nv_bfloat16* k_ring,
    const __nv_bfloat16* v_ring,
    int pos_base,
    int M,
    __nv_bfloat16* out,
    const __nv_bfloat16* gate,
    int mode,  // 1 => kW=4 (2 CTAs/SM), 2 => kW=8 (1 CTA/SM)
    cudaStream_t stream
) {
    if (M <= 0) return;
    Params p{};
    p.q = q;
    p.r_cur = r_cur;
    p.rel_proj_t = rel_proj_t;
    p.sinks = sinks;
    p.k_ring = k_ring;
    p.v_ring = v_ring;
    p.gate = gate;
    p.out = out;
    p.pos_base = pos_base;
    p.M = M;
    p.scale = 1.0f / sqrtf(static_cast<float>(kD));

    if (mode == 2) {
        constexpr int kW = 8;
        constexpr int kBM = 16 * kW;
        const size_t dyn = static_cast<size_t>(tstage_bytes(kW));
        static std::atomic<int> kw8_attr_state{0};
        int st = kw8_attr_state.load(std::memory_order_acquire);
        if (st == 0) {
            cudaError_t e1 = cudaFuncSetAttribute(
                pf_swa_direct_kernel<kW, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(dyn));
            cudaError_t e2 = cudaFuncSetAttribute(
                pf_swa_direct_kernel<kW, false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(dyn));
            st = (e1 == cudaSuccess && e2 == cudaSuccess) ? 1 : -1;
            if (st < 0) {
                cudaGetLastError();
            }
            kw8_attr_state.store(st, std::memory_order_release);
        }
        if (st > 0) {
            const int n_tiles = (M + kBM - 1) / kBM;
            dim3 grid(static_cast<unsigned>(n_tiles * kQHeads));
            if (gate) {
                pf_swa_direct_kernel<kW, true><<<grid, kW * 32, dyn, stream>>>(p);
            } else {
                pf_swa_direct_kernel<kW, false><<<grid, kW * 32, dyn, stream>>>(p);
            }
            return;
        }
    }
    {
        constexpr int kW = 4;
        constexpr int kBM = 16 * kW;
        const int n_tiles = (M + kBM - 1) / kBM;
        dim3 grid(static_cast<unsigned>(n_tiles * kQHeads));
        const size_t dyn = static_cast<size_t>(tstage_bytes(kW));
        if (gate) {
            pf_swa_direct_kernel<kW, true><<<grid, kW * 32, dyn, stream>>>(p);
        } else {
            pf_swa_direct_kernel<kW, false><<<grid, kW * 32, dyn, stream>>>(p);
        }
    }
}

}  // namespace inkling_swa_direct
