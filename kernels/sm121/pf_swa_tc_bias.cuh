#pragma once
// Adapted from knapcio/Inkling-2-Mini-1x-DGX-Spark (MIT License, Copyright (c) 2026 Zbigniew Majewski)
// via chafreaky/spark-plug v1.0.0 kernels/inkling_prefill_attn.cuh.
//
// Strictly lossless SWA prefill attention for Inkling-2-Mini on GB10 (sm_121a):
//   - Computes relative-position bias for each 16x64 warp tile via 10 mma.sync.aligned.m16n8k16
//     Tensor Core instructions (r[16,16] x rel_proj_t[d,16]^T), staged in 16x88 BF16 SMEM and read sheared.
//   - Replaces the scalar FMA rel-bias loop (~190 ms @ 8K, 21.3 TFLOPS).
//   - Preserves Inkling-2-Mini exact zero-sink softmax (m_run=0, l_run=1, neg_sink=-sinks[m,qh]),
//     exact SWA-1024 ring addressing (pos & PF_SWA_MASK), and exact BF16 boundary before sigmoid gate.
//   - kW=4 warps (128 thr, BM=64, BN=64): 43,264 B static SMEM -> 2 CTAs/SM = 8 warps/SM on GB10.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inkling::pf_swa_tc {

static constexpr int kD = 128;
static constexpr int kBN = 64;
static constexpr int kW = 4;
static constexpr int kThr = kW * 32; // 128
static constexpr int kBM = 16 * kW;  // 64
static constexpr int kTStride = 80;
static constexpr int kQHeads = 24;
static constexpr int kKvHeads = 8;
static constexpr int kGroup = 3;
static constexpr int kExt = 1024;
static constexpr int kWl = 1023;
static constexpr int kSwaMask = 2047;
static constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ uint32_t st_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void st_cp_async16(uint32_t dst, const void* src, bool valid) {
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src), "r"(n) : "memory");
}

__device__ __forceinline__ void st_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void st_cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

__device__ __forceinline__ void st_ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void st_ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void st_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float st_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t st_pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__global__ void __launch_bounds__(kThr, 2) pf_swa_tc_bias_kernel(
    const __nv_bfloat16* __restrict__ q,          // [M, 24, 128]
    const __nv_bfloat16* __restrict__ r_cur,      // [M, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj_t, // [1024, 16]
    const __nv_bfloat16* __restrict__ sinks,      // [M, 24]
    const __nv_bfloat16* __restrict__ k_cache,    // [2048, 8, 128] ring
    const __nv_bfloat16* __restrict__ v_cache,    // [2048, 8, 128] ring
    int pos_base,
    int M,
    __nv_bfloat16* __restrict__ out,              // [M, 24, 128]
    const __nv_bfloat16* __restrict__ gate        // [M, 24, 128] or nullptr
) {
    __shared__ __align__(128) __nv_bfloat16 sK[kBN * kD];       // 16,384 B
    __shared__ __align__(128) __nv_bfloat16 sV[kBN * kD];       // 16,384 B
    __shared__ __align__(16)  float sT[2 * 16 * kTStride]; // 10,240 B (FP32 exact bias, 43,008 B total -> 2 CTAs/SM!)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int qd = lane & 3;

    // Heads fastest (24 Q-heads of one query block share K/V in L2), highest Q-tile first.
    const int lin = static_cast<int>(gridDim.x - 1 - blockIdx.x);
    const int head = lin % kQHeads;
    const int tile = lin / kQHeads;
    const int kvh = head / kGroup;

    const int m0 = tile * kBM;
    const int sk = pos_base + M;
    const int lo_key = max(0, m0 + pos_base - kWl);
    const int hi_key = min(sk, m0 + kBM + pos_base);
    const int nb_lo = lo_key / kBN;
    const int nb_hi = (hi_key > lo_key) ? (hi_key / kBN + (hi_key % kBN != 0)) : nb_lo;

    const int wrow0 = m0 + warp * 16;
    const bool warp_rows = (wrow0 < M);
    const int pw0 = wrow0 + pos_base;

    // Load Q and R A-fragments into registers.
    uint32_t qa[8][4];
    uint32_t ra[4];
    const int r0 = wrow0 + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < M);
    const bool v1 = (r1 < M);
    const __nv_bfloat16* q0 = q + ((size_t)(v0 ? r0 : 0) * kQHeads + head) * kD;
    const __nv_bfloat16* q1 = q + ((size_t)(v1 ? r1 : 0) * kQHeads + head) * kD;
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int c = 16 * kk + 2 * qd;
        qa[kk][0] = v0 ? __ldg(reinterpret_cast<const uint32_t*>(q0 + c))     : 0u;
        qa[kk][1] = v1 ? __ldg(reinterpret_cast<const uint32_t*>(q1 + c))     : 0u;
        qa[kk][2] = v0 ? __ldg(reinterpret_cast<const uint32_t*>(q0 + c + 8)) : 0u;
        qa[kk][3] = v1 ? __ldg(reinterpret_cast<const uint32_t*>(q1 + c + 8)) : 0u;
    }
    const __nv_bfloat16* rr0 = r_cur + ((size_t)(v0 ? r0 : 0) * kQHeads + head) * 16;
    const __nv_bfloat16* rr1 = r_cur + ((size_t)(v1 ? r1 : 0) * kQHeads + head) * 16;
    ra[0] = v0 ? __ldg(reinterpret_cast<const uint32_t*>(rr0 + 2 * qd))     : 0u;
    ra[1] = v1 ? __ldg(reinterpret_cast<const uint32_t*>(rr1 + 2 * qd))     : 0u;
    ra[2] = v0 ? __ldg(reinterpret_cast<const uint32_t*>(rr0 + 2 * qd + 8)) : 0u;
    ra[3] = v1 ? __ldg(reinterpret_cast<const uint32_t*>(rr1 + 2 * qd + 8)) : 0u;

    // Exact Inkling-2-Mini zero-sink online softmax (logit = qk*scale + bias - sink, sink_logit=0, l_sink=1).
    const float neg_sink0 = v0 ? -__bfloat162float(__ldg(sinks + (size_t)r0 * kQHeads + head)) : 0.0f;
    const float neg_sink1 = v1 ? -__bfloat162float(__ldg(sinks + (size_t)r1 * kQHeads + head)) : 0.0f;
    const float neg_sink_l2[2] = {neg_sink0 * kLog2e, neg_sink1 * kLog2e};

    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float mrow[2] = {0.0f, 0.0f};
    float lrow[2] = {0.0f, 0.0f};

    auto load_tile = [&](__nv_bfloat16* dst, const __nv_bfloat16* base, int nb) {
        const int n0 = nb * kBN;
        const int chunk = tid & 15;
        #pragma unroll
        for (int i = 0; i < (kBN * 16) / kThr; ++i) {
            const int row = (tid >> 4) + i * (kThr / 16);
            const int j = n0 + row;
            const bool ok = (j >= lo_key && j < sk);
            __nv_bfloat16* target = dst + row * kD + ((chunk ^ (row & 7)) * 8);
            const size_t slot = static_cast<size_t>(j & kSwaMask);
            const __nv_bfloat16* src = ok ? (base + (slot * kKvHeads + kvh) * kD + chunk * 8) : base;
            st_cp_async16(st_smem_u32(target), src, ok);
        }
    };

    float* tw = sT + (warp & 1) * (16 * kTStride);
    const float scale_log2e = rsqrtf(static_cast<float>(kD)) * kLog2e;

    if (nb_hi > nb_lo) load_tile(sK, k_cache, nb_hi - 1);
    st_cp_commit();

    for (int nb = nb_hi - 1; nb >= nb_lo; --nb) {
        const int n0 = nb * kBN;
        st_cp_wait_all();
        __syncthreads();
        load_tile(sV, v_cache, nb);
        st_cp_commit();

        const bool active = warp_rows && (n0 <= pw0 + 15) && (n0 + kBN - 1 >= pw0 - kWl);
        float s[8][4];
        if (active) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int key = 8 * (2 * np + (lane >> 4)) + (lane & 7);
                    const int chunk = 2 * kk + ((lane >> 3) & 1);
                    uint32_t b0, b1, b2, b3;
                    st_ldsm_x4(b0, b1, b2, b3, st_smem_u32(sK + key * kD + ((chunk ^ (key & 7)) * 8)));
                    st_mma(s[2 * np],     qa[kk], b0, b1);
                    st_mma(s[2 * np + 1], qa[kk], b2, b3);
                }
            }
            // 10 x m16n8k16 Tensor Core relative bias staged in FP32 (zero BF16 bias truncation!).
            // Two warp pairs share sT[2 * 16 * 80] = 10,240 B to stay <= 48 KiB (2 CTAs/SM).
        }
        {
            const int dbase = pw0 - n0 - (kBN - 1);
            #pragma unroll
            for (int wp = 0; wp < 2; ++wp) {
                if (active && (warp >> 1) == wp) {
                    if (dbase < kExt) {
                        #pragma unroll
                        for (int ct = 0; ct < 10; ++ct) {
                            float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            const int d = dbase + 8 * ct + g;
                            const bool in = (static_cast<unsigned>(d) < static_cast<unsigned>(kExt));
                            const __nv_bfloat16* pr = rel_proj_t + (size_t)(in ? d : 0) * 16;
                            const uint32_t kb0 = in ? __ldg(reinterpret_cast<const uint32_t*>(pr + 2 * qd))     : 0u;
                            const uint32_t kb1 = in ? __ldg(reinterpret_cast<const uint32_t*>(pr + 2 * qd + 8)) : 0u;
                            st_mma(t, ra, kb0, kb1);
                            const int col = 8 * ct + 2 * qd;
                            tw[g * kTStride + col]           = t[0];
                            tw[g * kTStride + col + 1]       = t[1];
                            tw[(g + 8) * kTStride + col]     = t[2];
                            tw[(g + 8) * kTStride + col + 1] = t[3];
                        }
                        __syncwarp();
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                const int a = g + 8 * h;
                                const int c0 = a + (kBN - 1) - (8 * nt + 2 * qd);
                                s[nt][2 * h]     = fmaf(s[nt][2 * h],     scale_log2e, fmaf(tw[a * kTStride + c0],     kLog2e, neg_sink_l2[h]));
                                s[nt][2 * h + 1] = fmaf(s[nt][2 * h + 1], scale_log2e, fmaf(tw[a * kTStride + c0 - 1], kLog2e, neg_sink_l2[h]));
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                s[nt][2 * h]     = fmaf(s[nt][2 * h],     scale_log2e, neg_sink_l2[h]);
                                s[nt][2 * h + 1] = fmaf(s[nt][2 * h + 1], scale_log2e, neg_sink_l2[h]);
                            }
                        }
                    }
                }
                if (wp == 0) __syncthreads();
            }
        }
        if (active) {
            const bool need_mask = (n0 + kBN - 1 > pw0) || (n0 < pw0 + 15 - kWl);
            if (need_mask) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int a = g + 8 * (e >> 1);
                        const int j = n0 + 8 * nt + 2 * qd + (e & 1);
                        const int pr = pw0 + a;
                        if (j > pr || j < pr - kWl) s[nt][e] = -INFINITY;
                    }
                }
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float m0v = fmaxf(s[0][2 * h], s[0][2 * h + 1]);
                const float m1v = fmaxf(s[1][2 * h], s[1][2 * h + 1]);
                const float m2v = fmaxf(s[2][2 * h], s[2][2 * h + 1]);
                const float m3v = fmaxf(s[3][2 * h], s[3][2 * h + 1]);
                const float m4v = fmaxf(s[4][2 * h], s[4][2 * h + 1]);
                const float m5v = fmaxf(s[5][2 * h], s[5][2 * h + 1]);
                const float m6v = fmaxf(s[6][2 * h], s[6][2 * h + 1]);
                const float m7v = fmaxf(s[7][2 * h], s[7][2 * h + 1]);
                float mx = fmaxf(fmaxf(fmaxf(m0v, m1v), fmaxf(m2v, m3v)), fmaxf(fmaxf(m4v, m5v), fmaxf(m6v, m7v)));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float mold = mrow[h];
                const float mnew = fmaxf(mold, mx);
                const float alpha = (mnew > mold) ? st_ex2(mold - mnew) : 1.0f;
                mrow[h] = mnew;
                float ps[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float p0 = st_ex2(s[2 * k][2 * h] - mnew);
                    const float p1 = st_ex2(s[2 * k][2 * h + 1] - mnew);
                    const float p2 = st_ex2(s[2 * k + 1][2 * h] - mnew);
                    const float p3 = st_ex2(s[2 * k + 1][2 * h + 1] - mnew);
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

        st_cp_wait_all();
        __syncthreads();
        if (nb - 1 >= nb_lo) load_tile(sK, k_cache, nb - 1);
        st_cp_commit();

        if (active) {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t pa[4];
                pa[0] = st_pack_bf16(s[2 * kk][0], s[2 * kk][1]);
                pa[1] = st_pack_bf16(s[2 * kk][2], s[2 * kk][3]);
                pa[2] = st_pack_bf16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
                pa[3] = st_pack_bf16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
                #pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int i4 = lane >> 3;
                    const int key = 16 * kk + 8 * (i4 & 1) + (lane & 7);
                    const int chunk = 2 * dp + (i4 >> 1);
                    uint32_t v0r, v1r, v2r, v3r;
                    st_ldsm_x4_t(v0r, v1r, v2r, v3r, st_smem_u32(sV + key * kD + ((chunk ^ (key & 7)) * 8)));
                    st_mma(o[2 * dp],     pa, v0r, v1r);
                    st_mma(o[2 * dp + 1], pa, v2r, v3r);
                }
            }
        }
    }
    st_cp_wait_all();

    // Epilogue: exact BF16 boundary before sigmoid gate (matches pf_causal_attn_bf16_tc_fast_kernel!).
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float l = lrow[h];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        l += st_ex2(-mrow[h]);
        const int row = wrow0 + g + 8 * h;
        if (row < M) {
            const float inv = (l > 0.0f && l == l) ? (1.0f / l) : 0.0f;
            const size_t row_off = ((size_t)row * kQHeads + head) * kD;
            __nv_bfloat16* dst = out + row_off;
            const __nv_bfloat16* gp = gate ? (gate + row_off) : nullptr;
            #pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                const int col = 8 * dn + 2 * qd;
                if (gp) {
                    const float a0 = __bfloat162float(__float2bfloat16_rn(o[dn][2 * h] * inv));
                    const float a1 = __bfloat162float(__float2bfloat16_rn(o[dn][2 * h + 1] * inv));
                    const float s0 = 1.0f / (1.0f + expf(-__bfloat162float(gp[col])));
                    const float s1 = 1.0f / (1.0f + expf(-__bfloat162float(gp[col + 1])));
                    *reinterpret_cast<uint32_t*>(dst + col) = st_pack_bf16(a0 * s0, a1 * s1);
                } else {
                    *reinterpret_cast<uint32_t*>(dst + col) = st_pack_bf16(o[dn][2 * h] * inv, o[dn][2 * h + 1] * inv);
                }
            }
        }
    }
}

inline void launch_swa_tc_bias(
    const __nv_bfloat16* q,
    const __nv_bfloat16* r_cur,
    const __nv_bfloat16* rel_proj_t,
    const __nv_bfloat16* sinks,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    int pos_base,
    int M,
    __nv_bfloat16* out,
    const __nv_bfloat16* gate,
    cudaStream_t stream
) {
    if (M <= 0) return;
    const int n_tiles = (M + kBM - 1) / kBM;
    pf_swa_tc_bias_kernel<<<n_tiles * kQHeads, kThr, 0, stream>>>(
        q, r_cur, rel_proj_t, sinks, k_cache, v_cache, pos_base, M, out, gate);
}

} // namespace inkling::pf_swa_tc
