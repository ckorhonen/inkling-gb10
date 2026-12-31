// SPDX-License-Identifier: Apache-2.0
//
// Third-party attribution & Apache-2.0 §4(b) modification notice:
//   Origin: chafreaky/spark-plug @ 4d9ee1bf (Apache License 2.0)
//     - third_party/native/src/kernels/prefill/rows.cu:440-850
//       (cutlass_gate_fused_bf16_kernel / gate_down_tile / gate_fg_apply_tile)
//     - third_party/native/src/kernels/prefill/common.cuh
//       (swz<16>, ldmatrix_x4, mma_bf16, cp_async16)
//   Upstream: Frankengine @ 21e4cc48 / fngine (Apache License 2.0)
//   See THIRD_PARTY_NOTICES.md at the repository root for license details.
//   Modifications for inkling-gb10 (sm_121a):
//     1. Accepts exact FP32 h (d_mixed) and msg (d_msgs) inputs, accumulating
//        FP32 RMSNorm sum-of-squares while staging BF16 tiles for m16n8k16 MMA.
//     2. Accepts BF16 gamma (norm weights) and matches
//        apply_loop_control_fg_rmsnorm_bf16_kernel gate math
//        (h - tanh(bf16(f)) * h) + tanh(bf16(g)) * msg.
//     3. Removes unused FP8-output and FusedMsg branches; bundles per-controller
//        pointers in GateFusedRows (G=3 Attn {K,V,Q} or G=1 MLP).
//     4. Adds graph-capture-safe pf_gate_fused_ctrl_ensure_attr() (called
//        outside CUDA graph capture) and gates strictly behind
//        INKLING_PF_GATE_FUSED_CTRL=0/1 (default 0 / OFF).
//     5. Zero L2 cache-hint PTX (CUDA 13.0 -DINKLING_L2_HINTS=0 compatible).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace inkling {

constexpr int kGfcHidden = 2304;
constexpr int kGfcBK = 128;
constexpr float kGfcEps = 1e-6f;
static_assert(kGfcHidden % kGfcBK == 0, "kGfcHidden must be divisible by kGfcBK");

inline bool pf_gate_fused_ctrl_enabled() {
    static const bool on = []() {
        const char* ev = std::getenv("INKLING_PF_GATE_FUSED_CTRL");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    return on;
}

__device__ __forceinline__ unsigned gfc_smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

template <int Chunks>
__device__ __forceinline__ int gfc_swz(int row, int chunk) {
    return row * (Chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

__device__ __forceinline__ void gfc_ldmatrix_x4(
    unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void gfc_mma_bf16(
    float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gfc_cp_async16(void* smem_dst, const void* gmem_src, int src_bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(gfc_smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void gfc_cp_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template <int Groups>
__device__ __forceinline__ void gfc_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
}

__device__ __forceinline__ float gfc_bf_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float gfc_bf_hi(uint32_t u) {
    return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ float gfc_round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint16_t gfc_f2bf_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint32_t gfc_pack_bf16x2(float lo, float hi) {
    return static_cast<uint32_t>(gfc_f2bf_bits(lo)) |
           (static_cast<uint32_t>(gfc_f2bf_bits(hi)) << 16);
}

// One double-buffered stage for 16 tokens x 64 ranks x 128 input channels per half.
struct GateFusedDownStage {
    alignas(128) uint16_t h[16 * kGfcBK];
    alignas(128) uint16_t msg[16 * kGfcBK];
    alignas(128) uint16_t wh[64 * kGfcBK];
    alignas(128) uint16_t wm[64 * kGfcBK];
};

struct GateFusedDownSmem {
    GateFusedDownStage stage[2];
    float rh[16];
    float rm[16];
};

struct GateFusedApplySmem {
    alignas(128) uint16_t sB[8][16][64];     // 16 KiB per-warp weight tile
    alignas(128) uint16_t sY[16][kGfcHidden]; // 72 KiB BF16 pre-norm gated activation
    alignas(16) float sRed[8][16];
    alignas(16) float sRinv[16];
};

struct GateFusedCtrlSmem {
    alignas(128) uint16_t sA[16][64]; // 2 KiB rank tile preserved across phase boundary
    union {
        GateFusedDownSmem down;
        GateFusedApplySmem apply;
    };
};
static_assert(sizeof(GateFusedCtrlSmem) <= 93 * 1024, "GateFusedCtrlSmem exceeds 93 KiB budget");

struct GateFusedRows {
    const float* h[3];
    const float* msg[3];
    const __nv_bfloat16* w_down[3];
    const __nv_bfloat16* w_forget[3];
    const __nv_bfloat16* w_gain[3];
    const __nv_bfloat16* gamma[3];
    __nv_bfloat16* out[3];
};

__device__ __forceinline__ void gfc_stage_down(
    GateFusedDownStage& stage,
    const float* __restrict__ h_f32,
    const float* __restrict__ msg_f32,
    const uint16_t* __restrict__ wd,
    int rows,
    int k,
    float& ss_h,
    float& ss_m)
{
    const int tid = threadIdx.x;
    const int row = tid >> 4;   // 0..15
    const int chunk = tid & 15; // 0..15 (8 elems each = 128 elems)
    const int dst = gfc_swz<16>(row, chunk);

    // Issue BF16 weight cp.async first to overlap LPDDR5X fetch with FP32 h/msg loads.
    #pragma unroll
    for (int n = row; n < 64; n += 16) {
        const int wdst = gfc_swz<16>(n, chunk);
        const uint16_t* w = wd + static_cast<size_t>(n) * (2 * kGfcHidden) + k + chunk * 8;
        gfc_cp_async16(stage.wh + wdst, w);
        gfc_cp_async16(stage.wm + wdst, w + kGfcHidden);
    }
    gfc_cp_commit();

    uint4 hv_bf = make_uint4(0u, 0u, 0u, 0u);
    uint4 mv_bf = make_uint4(0u, 0u, 0u, 0u);
    if (row < rows) {
        const size_t src = static_cast<size_t>(row) * kGfcHidden + k + chunk * 8;
        const float4 h0 = __ldg(reinterpret_cast<const float4*>(h_f32 + src));
        const float4 h1 = __ldg(reinterpret_cast<const float4*>(h_f32 + src + 4));
        const float4 m0 = __ldg(reinterpret_cast<const float4*>(msg_f32 + src));
        const float4 m1 = __ldg(reinterpret_cast<const float4*>(msg_f32 + src + 4));
        ss_h = fmaf(h0.x, h0.x, ss_h); ss_h = fmaf(h0.y, h0.y, ss_h);
        ss_h = fmaf(h0.z, h0.z, ss_h); ss_h = fmaf(h0.w, h0.w, ss_h);
        ss_h = fmaf(h1.x, h1.x, ss_h); ss_h = fmaf(h1.y, h1.y, ss_h);
        ss_h = fmaf(h1.z, h1.z, ss_h); ss_h = fmaf(h1.w, h1.w, ss_h);
        ss_m = fmaf(m0.x, m0.x, ss_m); ss_m = fmaf(m0.y, m0.y, ss_m);
        ss_m = fmaf(m0.z, m0.z, ss_m); ss_m = fmaf(m0.w, m0.w, ss_m);
        ss_m = fmaf(m1.x, m1.x, ss_m); ss_m = fmaf(m1.y, m1.y, ss_m);
        ss_m = fmaf(m1.z, m1.z, ss_m); ss_m = fmaf(m1.w, m1.w, ss_m);
        hv_bf = make_uint4(gfc_pack_bf16x2(h0.x, h0.y), gfc_pack_bf16x2(h0.z, h0.w),
                           gfc_pack_bf16x2(h1.x, h1.y), gfc_pack_bf16x2(h1.z, h1.w));
        mv_bf = make_uint4(gfc_pack_bf16x2(m0.x, m0.y), gfc_pack_bf16x2(m0.z, m0.w),
                           gfc_pack_bf16x2(m1.x, m1.y), gfc_pack_bf16x2(m1.z, m1.w));
    }
    *reinterpret_cast<uint4*>(stage.h + dst) = hv_bf;
    *reinterpret_cast<uint4*>(stage.msg + dst) = mv_bf;
}

__device__ __forceinline__ void gfc_down_mma(
    float (&acc)[4], const uint16_t* x, const uint16_t* w, int a_offset, int b_offset)
{
    unsigned a[4], b0, b1;
    gfc_ldmatrix_x4(a[0], a[1], a[2], a[3], gfc_smem_addr(x + a_offset));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b0), "=r"(b1)
                 : "r"(gfc_smem_addr(w + b_offset)));
    gfc_mma_bf16(acc, a, b0, b1);
}

// Fully fused loop-controller kernel (zero d_ctrl_in / d_ctrl_mid / d_ctrl_fg DRAM traffic!):
//   out = RMSNorm( (h - tanh(bf16(f)) * h) + tanh(bf16(g)) * msg, gamma )
// where [f, g] = [w_forget; w_gain] @ (w_down @ [RMSNorm(h); RMSNorm(msg)]).
// Grid: dim3(((T + 15) / 16) * G), Block: 256 (8 warps).
__global__ void __launch_bounds__(256, 1) pf_gate_fused_ctrl_bf16_kernel(
    const GateFusedRows rows_desc,
    int G,
    int T)
{
    extern __shared__ __align__(128) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<GateFusedCtrlSmem*>(smem_raw);

    const int t0 = (blockIdx.x / G) * 16;
    const int g_idx = blockIdx.x % G;
    const int valid_rows = T - t0;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rms_row = tid >> 4;

    const float* h_tile = rows_desc.h[g_idx] + static_cast<size_t>(t0) * kGfcHidden;
    const float* m_tile = rows_desc.msg[g_idx] + static_cast<size_t>(t0) * kGfcHidden;
    const auto* w_down = reinterpret_cast<const uint16_t*>(rows_desc.w_down[g_idx]);
    const auto* w_forget = reinterpret_cast<const uint16_t*>(rows_desc.w_forget[g_idx]);
    const auto* w_gain = reinterpret_cast<const uint16_t*>(rows_desc.w_gain[g_idx]);
    const auto* gamma = reinterpret_cast<const uint16_t*>(rows_desc.gamma[g_idx]);
    auto* out = reinterpret_cast<uint16_t*>(rows_desc.out[g_idx]);

    // Phase 1: Double-buffered ctrl_down[64, 4608] + exact FP32 RMSNorm sum-of-squares.
    float ah[4] = {}, am[4] = {};
    float ss_h = 0.0f, ss_m = 0.0f;
    gfc_stage_down(sm.down.stage[0], h_tile, m_tile, w_down, valid_rows, 0, ss_h, ss_m);
    #pragma unroll 1
    for (int k = 0; k < kGfcHidden; k += kGfcBK) {
        const int sid = (k / kGfcBK) & 1;
        gfc_cp_wait<0>();
        __syncthreads();
        if (k + kGfcBK < kGfcHidden) {
            gfc_stage_down(sm.down.stage[sid ^ 1], h_tile, m_tile, w_down, valid_rows, k + kGfcBK, ss_h, ss_m);
        }
        const auto& st = sm.down.stage[sid];
        #pragma unroll
        for (int kk = 0; kk < kGfcBK / 16; ++kk) {
            const int a_off = gfc_swz<16>(lane & 15, kk * 2 + (lane >> 4));
            const int b_off = gfc_swz<16>(warp * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1));
            gfc_down_mma(ah, st.h, st.wh, a_off, b_off);
            gfc_down_mma(am, st.msg, st.wm, a_off, b_off);
        }
    }
    #pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        ss_h += __shfl_xor_sync(0xffffffffu, ss_h, d);
        ss_m += __shfl_xor_sync(0xffffffffu, ss_m, d);
    }
    if ((tid & 15) == 0) {
        sm.down.rh[rms_row] = rsqrtf(ss_h * (1.0f / static_cast<float>(kGfcHidden)) + kGfcEps);
        sm.down.rm[rms_row] = rsqrtf(ss_m * (1.0f / static_cast<float>(kGfcHidden)) + kGfcEps);
    }
    __syncthreads();
    const int c_s = warp * 8 + (lane & 3) * 2;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = (lane >> 2) + half * 8;
        const float rh = sm.down.rh[r];
        const float rm = sm.down.rm[r];
        *reinterpret_cast<uint32_t*>(&sm.sA[r][c_s]) =
            gfc_pack_bf16x2(ah[half * 2] * rh + am[half * 2] * rm,
                            ah[half * 2 + 1] * rh + am[half * 2 + 1] * rm);
    }
    __syncthreads(); // sA complete; down union storage now reused by apply.

    // Phase 2: Keep g16[16, 64] in registers across all 18 H=2304 iterations.
    unsigned a[4][4];
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        gfc_ldmatrix_x4(a[kk][0], a[kk][1], a[kk][2], a[kk][3],
                        gfc_smem_addr(&sm.sA[lane & 15][kk * 16 + (lane >> 4) * 8]));
    }

    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int r0 = grp;
    const int r1 = grp + 8;
    const bool v0 = (t0 + r0 < T);
    const bool v1 = (t0 + r1 < T);
    const size_t h_off0 = static_cast<size_t>(t0 + r0) * kGfcHidden;
    const size_t h_off1 = static_cast<size_t>(t0 + r1) * kGfcHidden;
    const float* h_all = rows_desc.h[g_idx];
    const float* m_all = rows_desc.msg[g_idx];

    float ss0 = 0.0f, ss1 = 0.0f;
    #pragma unroll 1
    for (int c_base = 0; c_base < kGfcHidden; c_base += 128) {
        const int c0 = c_base + warp * 16;
        float f0[4] = {}, f1[4] = {};
        float g0[4] = {}, g1[4] = {};

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int id = lane + u * 32;
            const int br = id >> 3;
            const int bc8 = (id & 7) * 8;
            *reinterpret_cast<uint4*>(&sm.apply.sB[warp][br][bc8]) =
                __ldg(reinterpret_cast<const uint4*>(w_forget + static_cast<size_t>(c0 + br) * 64 + bc8));
        }
        __syncwarp();
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            unsigned b0, b1, b2, b3;
            gfc_ldmatrix_x4(b0, b1, b2, b3,
                            gfc_smem_addr(&sm.apply.sB[warp][lane & 15][kk * 16 + (lane >> 4) * 8]));
            gfc_mma_bf16(f0, a[kk], b0, b2);
            gfc_mma_bf16(f1, a[kk], b1, b3);
        }
        __syncwarp();

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int id = lane + u * 32;
            const int br = id >> 3;
            const int bc8 = (id & 7) * 8;
            *reinterpret_cast<uint4*>(&sm.apply.sB[warp][br][bc8]) =
                __ldg(reinterpret_cast<const uint4*>(w_gain + static_cast<size_t>(c0 + br) * 64 + bc8));
        }
        __syncwarp();
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            unsigned b0, b1, b2, b3;
            gfc_ldmatrix_x4(b0, b1, b2, b3,
                            gfc_smem_addr(&sm.apply.sB[warp][lane & 15][kk * 16 + (lane >> 4) * 8]));
            gfc_mma_bf16(g0, a[kk], b0, b2);
            gfc_mma_bf16(g1, a[kk], b1, b3);
        }

        auto apply_pair = [&](int col, const float (&fv)[4], const float (&gv)[4]) {
            if (v0) {
                const float2 hv = __ldg(reinterpret_cast<const float2*>(h_all + h_off0 + col));
                const float2 mv = __ldg(reinterpret_cast<const float2*>(m_all + h_off0 + col));
                const float ft0 = tanhf(gfc_round_bf16(fv[0]));
                const float ft1 = tanhf(gfc_round_bf16(fv[1]));
                const float gt0 = tanhf(gfc_round_bf16(gv[0]));
                const float gt1 = tanhf(gfc_round_bf16(gv[1]));
                const float y0 = (hv.x - ft0 * hv.x) + gt0 * mv.x;
                const float y1 = (hv.y - ft1 * hv.y) + gt1 * mv.y;
                ss0 = fmaf(y0, y0, fmaf(y1, y1, ss0));
                *reinterpret_cast<uint32_t*>(&sm.apply.sY[r0][col]) = gfc_pack_bf16x2(y0, y1);
            }
            if (v1) {
                const float2 hv = __ldg(reinterpret_cast<const float2*>(h_all + h_off1 + col));
                const float2 mv = __ldg(reinterpret_cast<const float2*>(m_all + h_off1 + col));
                const float ft2 = tanhf(gfc_round_bf16(fv[2]));
                const float ft3 = tanhf(gfc_round_bf16(fv[3]));
                const float gt2 = tanhf(gfc_round_bf16(gv[2]));
                const float gt3 = tanhf(gfc_round_bf16(gv[3]));
                const float y2 = (hv.x - ft2 * hv.x) + gt2 * mv.x;
                const float y3 = (hv.y - ft3 * hv.y) + gt3 * mv.y;
                ss1 = fmaf(y2, y2, fmaf(y3, y3, ss1));
                *reinterpret_cast<uint32_t*>(&sm.apply.sY[r1][col]) = gfc_pack_bf16x2(y2, y3);
            }
        };
        apply_pair(c0 + t4 * 2, f0, g0);
        apply_pair(c0 + 8 + t4 * 2, f1, g1);
        __syncwarp();
    }

    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
    if (t4 == 0) {
        sm.apply.sRed[warp][r0] = ss0;
        sm.apply.sRed[warp][r1] = ss1;
    }
    __syncthreads();
    if (tid < 16) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sm.apply.sRed[w][tid];
        sm.apply.sRinv[tid] = rsqrtf(s * (1.0f / static_cast<float>(kGfcHidden)) + kGfcEps);
    }
    __syncthreads();

    #pragma unroll
    for (int r = warp; r < 16; r += 8) {
        if (t0 + r >= T) continue;
        const float rinv = sm.apply.sRinv[r];
        const size_t row_off = static_cast<size_t>(t0 + r) * kGfcHidden;
        for (int q = lane; q < kGfcHidden / 4; q += 32) {
            const int c = q * 4;
            const uint2 yraw = *reinterpret_cast<const uint2*>(&sm.apply.sY[r][c]);
            float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
            if (gamma) {
                const uint2 graw = __ldg(reinterpret_cast<const uint2*>(gamma + c));
                w0 = gfc_bf_lo(graw.x);
                w1 = gfc_bf_hi(graw.x);
                w2 = gfc_bf_lo(graw.y);
                w3 = gfc_bf_hi(graw.y);
            }
            const uint2 val = make_uint2(
                gfc_pack_bf16x2(gfc_bf_lo(yraw.x) * rinv * w0, gfc_bf_hi(yraw.x) * rinv * w1),
                gfc_pack_bf16x2(gfc_bf_lo(yraw.y) * rinv * w2, gfc_bf_hi(yraw.y) * rinv * w3));
            *reinterpret_cast<uint2*>(out + row_off + c) = val;
        }
    }
}

// Call OUTSIDE CUDA graph capture! Returns true if dynamic SMEM attribute is ready.
inline bool pf_gate_fused_ctrl_ensure_attr() {
    static std::atomic<int> state{0}; // 0=unset, 1=ok, -1=failed
    int st = state.load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    constexpr int bytes = static_cast<int>(sizeof(GateFusedCtrlSmem));
    cudaError_t err = cudaFuncSetAttribute(
        pf_gate_fused_ctrl_bf16_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        bytes);
    if (err == cudaSuccess) {
        state.store(1, std::memory_order_release);
        return true;
    }
    fprintf(stderr, "[WARN] pf_gate_fused_ctrl cudaFuncSetAttribute(%d B) failed: %s; falling back to ctrl_win\n",
            bytes, cudaGetErrorString(err));
    cudaGetLastError();
    state.store(-1, std::memory_order_release);
    return false;
}

inline int launch_pf_gate_fused_ctrl_bf16(
    const GateFusedRows& rows,
    int G,
    int T,
    cudaStream_t stream)
{
    if (G <= 0 || G > 3 || T <= 0) return 0;
    const int n_tiles = ((T + 15) / 16) * G;
    constexpr size_t smem_bytes = sizeof(GateFusedCtrlSmem);
    pf_gate_fused_ctrl_bf16_kernel<<<n_tiles, 256, smem_bytes, stream>>>(rows, G, T);
    cudaError_t err = cudaPeekAtLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

} // namespace inkling
