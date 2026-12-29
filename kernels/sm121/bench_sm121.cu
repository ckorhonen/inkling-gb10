// GB10 (sm_121a) Comprehensive Kernel Roofline & Hill-Climb Benchmark Harness
// Measures:
//   1. Sustained LPDDR5X DRAM bandwidth (vs 273 GB/s theoretical SOL)
//   2. NVFP4 MoE GEMV hill-climb: v0 (scalar) -> v1 (vec128+smem) -> v2 (Blackwell PTX FP4) + M=8 DFlash2 verify
//   3. Fused BF16 Dense Attention Projections: v0 -> v1 (vec128) + M=8 verify
//   4. Multi-LoRA SGMV (concurrent base + adapter-a + adapter-b across 264 modules, 48 visits) + In-Place BF16 Delta Swap
//   5. Paged Global Attention at 4K / 32K / 256K / 1M context (8 global visits)
//   6. SWA-1024 (40 visits) + SConv4 (48 visits) + DepthMix (48 visits)
//   7. Bitwise / numerical self-verification between baseline and optimized kernels

#include "inkling_sm121.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <vector>

namespace inkling {
void launch_dense_gemm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M, int N, int K,
    int variant,
    cudaStream_t stream
);

__global__ void paged_global_attn_split_stage1(
    const __nv_bfloat16* __restrict__ q,
    const float* __restrict__ rel_bias,
    const __nv_bfloat16* __restrict__ k_pages,
    const __nv_bfloat16* __restrict__ v_pages,
    const int32_t* __restrict__ block_table,
    int seq_len, int num_splits,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l
);

__global__ void paged_global_attn_split_stage2(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    int num_splits,
    __nv_bfloat16* __restrict__ out
);

__global__ void swa1024_attn_split_stage1(
    const __nv_bfloat16* __restrict__ q,
    const float* __restrict__ rel_bias,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    int cur_pos,
    int num_splits,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l
);

__global__ void sconv4_decode_step_kernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ w_stat,
    const float* __restrict__ dyn_taps,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ dst,
    int C, int n_heads, float inv_sqrt_scale
);

__global__ void depth_mix_decode_kernel(
    const float* __restrict__ block_stack,
    const float* __restrict__ cur,
    const float* __restrict__ query,
    float* __restrict__ dst,
    int B, int Q, int hidden
);
} // namespace inkling

static __global__ void bw_copy_uint4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        dst[i] = src[i];
    }
}

static __global__ void init_pattern_bf16(__nv_bfloat16* p, size_t n, float scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = sinf((float)(i % 1024) * 0.013f) * scale;
        p[i] = __float2bfloat16(v);
    }
}

static __global__ void init_pattern_u8(uint8_t* p, size_t n, uint8_t mask) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        p[i] = (uint8_t)((i * 37u + 11u) & mask);
    }
}

static __global__ void init_fp8_scales(uint8_t* p, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // E4M3 value 0x38 = 1.0, 0x30 = 0.5
        p[i] = (i & 1) ? 0x38 : 0x34;
    }
}

static double time_us(cudaEvent_t ev0, cudaEvent_t ev1, int iters) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    return (double)ms * 1000.0 / (double)iters;
}

extern "C" int inkling_cuda_get_gpu_info(InklingGpuInfo* out_info) {
    if (!out_info) return -1;
    memset(out_info, 0, sizeof(*out_info));
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) return static_cast<int>(err);
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);

    out_info->device_id = dev;
    out_info->sm_major = prop.major;
    out_info->sm_minor = prop.minor;
    out_info->sm_count = prop.multiProcessorCount;
    out_info->total_global_mem = (uint64_t)total_b;
    out_info->free_global_mem = (uint64_t)free_b;
    out_info->l2_cache_bytes = prop.l2CacheSize;
    out_info->memory_clock_khz = 0;
    out_info->memory_bus_width_bits = prop.memoryBusWidth;
    return 0;
}

extern "C" int inkling_cuda_run_kernel_bench(
    int warmup_iters,
    int bench_iters,
    int include_1m_kv_test,
    InklingKernelBenchReport* out_report
) {
    if (!out_report) return -1;
    memset(out_report, 0, sizeof(*out_report));

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    // 1. Measure raw sustained LPDDR5X bandwidth (256 MiB copy = 512 MiB traffic)
    {
        const size_t n_u4 = (256ull * 1024 * 1024) / sizeof(uint4);
        uint4 *d_a = nullptr, *d_b = nullptr;
        cudaMalloc(&d_a, n_u4 * sizeof(uint4));
        cudaMalloc(&d_b, n_u4 * sizeof(uint4));
        cudaMemsetAsync(d_a, 0x5A, n_u4 * sizeof(uint4), stream);
        for (int i = 0; i < warmup_iters; ++i)
            bw_copy_uint4_kernel<<<384, 256, 0, stream>>>(d_a, d_b, n_u4);
        cudaEventRecord(ev0, stream);
        for (int i = 0; i < bench_iters; ++i)
            bw_copy_uint4_kernel<<<384, 256, 0, stream>>>(d_a, d_b, n_u4);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        double us = time_us(ev0, ev1, bench_iters);
        double bytes = 2.0 * (double)(n_u4 * sizeof(uint4));
        out_report->measured_dram_bw_gbps = (bytes / 1e9) / (us / 1e6);
        cudaFree(d_a);
        cudaFree(d_b);
    }

    // 2. NVFP4 MoE GEMV (exact Inkling-2-Mini shapes: 128 experts, top-8, hidden=2304, inter=1152)
    {
        const int M_MAX = 8;
        __nv_bfloat16 *d_x = nullptr, *d_out0 = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
        uint8_t *d_w13 = nullptr, *d_s13 = nullptr, *d_w2 = nullptr, *d_s2 = nullptr;
        float *d_a13 = nullptr, *d_a2 = nullptr, *d_ew = nullptr;
        int32_t *d_eid = nullptr;

        size_t sz_w13 = 128ull * 2304 * 1152;
        size_t sz_s13 = 128ull * 2304 * 144;
        size_t sz_w2  = 128ull * 2304 * 576;
        size_t sz_s2  = 128ull * 2304 * 72;

        cudaMalloc(&d_x, M_MAX * 2304 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_out0, M_MAX * 2304 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_out1, M_MAX * 2304 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_out2, M_MAX * 2304 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_w13, sz_w13);
        cudaMalloc(&d_s13, sz_s13);
        cudaMalloc(&d_w2, sz_w2);
        cudaMalloc(&d_s2, sz_s2);
        cudaMalloc(&d_a13, 128 * sizeof(float));
        cudaMalloc(&d_a2, 128 * sizeof(float));
        cudaMalloc(&d_eid, M_MAX * 8 * sizeof(int32_t));
        cudaMalloc(&d_ew, M_MAX * 8 * sizeof(float));

        init_pattern_bf16<<<(M_MAX * 2304 + 255) / 256, 256, 0, stream>>>(d_x, M_MAX * 2304, 0.25f);
        init_pattern_u8<<<4096, 256, 0, stream>>>(d_w13, sz_w13, 0xFF);
        init_fp8_scales<<<4096, 256, 0, stream>>>(d_s13, sz_s13);
        init_pattern_u8<<<4096, 256, 0, stream>>>(d_w2, sz_w2, 0xFF);
        init_fp8_scales<<<4096, 256, 0, stream>>>(d_s2, sz_s2);

        std::vector<float> h_amax(128, 1.0f);
        std::vector<int32_t> h_eid(M_MAX * 8);
        std::vector<float> h_ew(M_MAX * 8, 1.0f);
        for (int m = 0; m < M_MAX; ++m)
            for (int k = 0; k < 8; ++k)
                h_eid[m * 8 + k] = ((m / 2) * 5 + k * 13) % 128; // realistic DFlash2 M=8 consecutive-token overlap (~32 unique experts)

        cudaMemcpyAsync(d_a13, h_amax.data(), 128 * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_a2,  h_amax.data(), 128 * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_eid, h_eid.data(), h_eid.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_ew,  h_ew.data(),  h_ew.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);

        auto bench_moe = [&](int M, int variant, void* dst) -> double {
            for (int i = 0; i < warmup_iters; ++i)
                inkling_cuda_nvfp4_moe_layer(d_x, d_eid, d_ew, d_w13, d_s13, d_a13, 1.0f, d_w2, d_s2, d_a2, 1.0f, dst, M, variant, stream);
            cudaEventRecord(ev0, stream);
            for (int i = 0; i < bench_iters; ++i)
                inkling_cuda_nvfp4_moe_layer(d_x, d_eid, d_ew, d_w13, d_s13, d_a13, 1.0f, d_w2, d_s2, d_a2, 1.0f, dst, M, variant, stream);
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            return time_us(ev0, ev1, bench_iters);
        };

        out_report->moe_v0_scalar_us    = bench_moe(1, 0, d_out0);
        out_report->moe_v1_vec128_us    = bench_moe(1, 1, d_out1);
        out_report->moe_v2_fused_ptx_us = bench_moe(1, 2, d_out2);
        // Active bytes per layer for M=1 top-8: 8 * (2304*1152 + 2304*144 + 2304*576 + 2304*72) = 35,831,808 B
        out_report->moe_v2_effective_bw_gbps = (35831808.0 / 1e9) / (out_report->moe_v2_fused_ptx_us / 1e6);
        out_report->moe_m8_verify_us    = bench_moe(8, 2, d_out2);

        // Numerical check v0 vs v2 for M=1
        std::vector<__nv_bfloat16> h0(2304), h2(2304);
        cudaMemcpy(h0.data(), d_out0, 2304 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        cudaMemcpy(h2.data(), d_out2, 2304 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        float max_err = 0.0f;
        for (int i = 0; i < 2304; ++i) {
            float e = fabsf(__bfloat162float(h0[i]) - __bfloat162float(h2[i]));
            if (e > max_err) max_err = e;
        }
        out_report->max_abs_err_moe = max_err;

        cudaFree(d_x); cudaFree(d_out0); cudaFree(d_out1); cudaFree(d_out2);
        cudaFree(d_w13); cudaFree(d_s13); cudaFree(d_w2); cudaFree(d_s2);
        cudaFree(d_a13); cudaFree(d_a2); cudaFree(d_eid); cudaFree(d_ew);
    }

    // 3. Fused BF16 Dense Projections (QKV+Gate+RelProj [8576, 2304] + Wo [2304, 3072])
    {
        const int N1 = 8576, K1 = 2304;
        const int N2 = 2304, K2 = 3072;
        __nv_bfloat16 *d_x = nullptr, *d_w1 = nullptr, *d_y1_v0 = nullptr, *d_y1_v1 = nullptr;
        __nv_bfloat16 *d_x2 = nullptr, *d_w2 = nullptr, *d_y2 = nullptr;
        cudaMalloc(&d_x, 8 * K1 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_w1, (size_t)N1 * K1 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_y1_v0, 8 * N1 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_y1_v1, 8 * N1 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_x2, 8 * K2 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_w2, (size_t)N2 * K2 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_y2, 8 * N2 * sizeof(__nv_bfloat16));

        init_pattern_bf16<<<256, 256, 0, stream>>>(d_x, 8 * K1, 0.25f);
        init_pattern_bf16<<<4096, 256, 0, stream>>>(d_w1, (size_t)N1 * K1, 0.05f);
        init_pattern_bf16<<<256, 256, 0, stream>>>(d_x2, 8 * K2, 0.25f);
        init_pattern_bf16<<<4096, 256, 0, stream>>>(d_w2, (size_t)N2 * K2, 0.05f);

        auto bench_dense = [&](int M, int variant, __nv_bfloat16* y1_dst) -> double {
            for (int i = 0; i < warmup_iters; ++i) {
                inkling::launch_dense_gemm_bf16(d_x, d_w1, y1_dst, M, N1, K1, variant, stream);
                inkling::launch_dense_gemm_bf16(d_x2, d_w2, d_y2, M, N2, K2, variant, stream);
            }
            cudaEventRecord(ev0, stream);
            for (int i = 0; i < bench_iters; ++i) {
                inkling::launch_dense_gemm_bf16(d_x, d_w1, y1_dst, M, N1, K1, variant, stream);
                inkling::launch_dense_gemm_bf16(d_x2, d_w2, d_y2, M, N2, K2, variant, stream);
            }
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            return time_us(ev0, ev1, bench_iters);
        };

        out_report->dense_m1_v0_us = bench_dense(1, 0, d_y1_v0);
        out_report->dense_m1_v1_vec128_us = bench_dense(1, 1, d_y1_v1);
        double dense_bytes = (double)((size_t)N1 * K1 + (size_t)N2 * K2) * 2.0; // 53.68 MB/layer
        out_report->dense_m1_effective_bw_gbps = (dense_bytes / 1e9) / (out_report->dense_m1_v1_vec128_us / 1e6);
        out_report->dense_m8_verify_us = bench_dense(8, 1, d_y1_v1);

        std::vector<__nv_bfloat16> h0(N1), h1(N1);
        cudaMemcpy(h0.data(), d_y1_v0, N1 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        cudaMemcpy(h1.data(), d_y1_v1, N1 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        float max_err = 0.0f;
        for (int i = 0; i < N1; ++i) {
            float e = fabsf(__bfloat162float(h0[i]) - __bfloat162float(h1[i]));
            if (e > max_err) max_err = e;
        }
        out_report->max_abs_err_dense = max_err;

        cudaFree(d_x); cudaFree(d_w1); cudaFree(d_y1_v0); cudaFree(d_y1_v1);
        cudaFree(d_x2); cudaFree(d_w2); cudaFree(d_y2);
    }

    // 4. Multi-LoRA SGMV (concurrent base + adapter-a + adapter-b) + In-Place BF16 Delta Swap (all 264 modules)
    {
        // Representative module sizes: AttnQ [3072,2304] r=64, AttnK [1024,2304] r=64, AttnO [2304,3072] r=64,
        // CtrlDown [64,4608] r=16, CtrlGain [2304,64] r=16
        __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
        __nv_bfloat16 *d_a0 = nullptr, *d_b0 = nullptr, *d_a1 = nullptr, *d_b1 = nullptr;
        __nv_bfloat16 *d_wbase = nullptr;
        cudaMalloc(&d_x, 8 * 4608 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_y, 8 * 3072 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_a0, 64 * 4608 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_b0, 3072 * 64 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_a1, 64 * 4608 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_b1, 3072 * 64 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_wbase, 3072 * 2304 * sizeof(__nv_bfloat16));

        init_pattern_bf16<<<256, 256, 0, stream>>>(d_x, 8 * 4608, 0.2f);
        init_pattern_bf16<<<512, 256, 0, stream>>>(d_a0, 64 * 4608, 0.05f);
        init_pattern_bf16<<<512, 256, 0, stream>>>(d_b0, 3072 * 64, 0.05f);
        init_pattern_bf16<<<512, 256, 0, stream>>>(d_a1, 64 * 4608, 0.03f);
        init_pattern_bf16<<<512, 256, 0, stream>>>(d_b1, 3072 * 64, 0.03f);

        const void* h_ap[2] = {d_a0, d_a1};
        const void* h_bp[2] = {d_b0, d_b1};
        float h_sc[2] = {2.0f, 2.0f};
        // Heterogeneous batch: [-1 (base), 0 (adapter-a), 1 (adapter-b), 0, 1, -1, 0, 1]
        int32_t h_slots[8] = {0, 1, -1, 0, 1, -1, 0, 1};

        void **d_ap = nullptr, **d_bp = nullptr;
        float *d_sc = nullptr;
        int32_t *d_slots = nullptr;
        cudaMalloc(&d_ap, 2 * sizeof(void*));
        cudaMalloc(&d_bp, 2 * sizeof(void*));
        cudaMalloc(&d_sc, 2 * sizeof(float));
        cudaMalloc(&d_slots, 8 * sizeof(int32_t));
        cudaMemcpyAsync(d_ap, h_ap, 2 * sizeof(void*), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_bp, h_bp, 2 * sizeof(void*), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_sc, h_sc, 2 * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_slots, h_slots, 8 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

        // Verify strict base isolation: token 2 has slot=-1, so y[2] MUST remain exact zero!
        cudaMemsetAsync(d_y, 0, 8 * 3072 * sizeof(__nv_bfloat16), stream);
        inkling_cuda_multi_lora_sgmv_bf16(d_x, d_y, d_ap, d_bp, d_sc, d_slots, 8, 2304, 3072, 64, stream);
        cudaStreamSynchronize(stream);
        std::vector<__nv_bfloat16> hy(8 * 3072);
        cudaMemcpy(hy.data(), d_y, 8 * 3072 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        float base_leak = 0.0f;
        for (int i = 0; i < 3072; ++i) {
            base_leak = fmaxf(base_leak, fabsf(__bfloat162float(hy[2 * 3072 + i])));
        }
        out_report->max_abs_err_lora = base_leak;

        __nv_bfloat16 *d_y_qkvg = nullptr;
        cudaMalloc(&d_y_qkvg, 8 * 8192 * sizeof(__nv_bfloat16));
        const void* h_ap4[8] = {d_a0, d_a1, d_a0, d_a1, d_a0, d_a1, d_a0, d_a1};
        const void* h_bp4[8] = {d_b0, d_b1, d_b0, d_b1, d_b0, d_b1, d_b0, d_b1};
        void **d_ap4 = nullptr, **d_bp4 = nullptr;
        cudaMalloc(&d_ap4, 8 * sizeof(void*));
        cudaMalloc(&d_bp4, 8 * sizeof(void*));
        cudaMemcpyAsync(d_ap4, h_ap4, 8 * sizeof(void*), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_bp4, h_bp4, 8 * sizeof(void*), cudaMemcpyHostToDevice, stream);

        auto bench_sgmv_one_visit = [&](int M) -> double {
            // Hill-Climb R5: Fused 4-Way QKV+Gate + Wo (only 2 SGMV calls per visit instead of 5!)
            auto run_once = [&]() {
                inkling_cuda_multi_lora_qkvg_fused_bf16(d_x, d_y_qkvg, d_ap4, d_bp4, d_sc, d_slots, M, 2, 64, stream);
                inkling_cuda_multi_lora_sgmv_bf16(d_x, d_y, d_ap, d_bp, d_sc, d_slots, M, 3072, 2304, 64, stream);
            };
            for (int i = 0; i < warmup_iters; ++i) run_once();
            cudaEventRecord(ev0, stream);
            for (int i = 0; i < bench_iters; ++i) run_once();
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            double attn_visit_us = time_us(ev0, ev1, bench_iters);

            auto run_ctrl = [&]() {
                for (int c = 0; c < 4; ++c) {
                    inkling_cuda_multi_lora_sgmv_bf16(d_x, d_y, d_ap, d_bp, d_sc, d_slots, M, 4608, 64, 16, stream);
                    inkling_cuda_multi_lora_sgmv_bf16(d_x, d_y, d_ap, d_bp, d_sc, d_slots, M, 64, 2304, 16, stream);
                    inkling_cuda_multi_lora_sgmv_bf16(d_x, d_y, d_ap, d_bp, d_sc, d_slots, M, 64, 2304, 16, stream);
                }
            };
            for (int i = 0; i < warmup_iters; ++i) run_ctrl();
            cudaEventRecord(ev0, stream);
            for (int i = 0; i < bench_iters; ++i) run_ctrl();
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            double ctrl_visit_us = time_us(ev0, ev1, bench_iters);

            return 48.0 * attn_visit_us + 24.0 * ctrl_visit_us;
        };

        out_report->multi_lora_sgmv_m1_total_us = bench_sgmv_one_visit(1);
        out_report->multi_lora_sgmv_m8_total_us = bench_sgmv_one_visit(8);
        cudaFree(d_y_qkvg); cudaFree(d_ap4); cudaFree(d_bp4);

        // Benchmark fast In-Place BF16 Delta Swap across ALL 264 modules (24 layers attn + 12 core layers ctrl)
        auto run_swap_full = [&]() {
            for (int l = 0; l < 24; ++l) {
                inkling_cuda_inplace_delta_apply_bf16(d_wbase, d_a0, d_b0, 2.0f, 3072, 2304, 64, stream);
                inkling_cuda_inplace_delta_apply_bf16(d_wbase, d_a0, d_b0, 2.0f, 3072, 2304, 64, stream);
                inkling_cuda_inplace_delta_apply_bf16(d_wbase, d_a0, d_b0, 2.0f, 1024, 2304, 64, stream);
                inkling_cuda_inplace_delta_apply_bf16(d_wbase, d_a0, d_b0, 2.0f, 1024, 2304, 64, stream);
                inkling_cuda_inplace_delta_apply_bf16(d_wbase, d_a0, d_b0, 2.0f, 2304, 3072, 64, stream);
            }
            for (int l = 0; l < 12; ++l) {
                for (int c = 0; c < 4; ++c) {
                    inkling_cuda_inplace_delta_apply_bf16(d_wbase, d_a0, d_b0, 2.0f, 64, 4608, 16, stream);
                    inkling_cuda_inplace_delta_apply_bf16(d_wbase, d_a0, d_b0, 2.0f, 2304, 64, 16, stream);
                    inkling_cuda_inplace_delta_apply_bf16(d_wbase, d_a0, d_b0, 2.0f, 2304, 64, 16, stream);
                }
            }
        };
        run_swap_full();
        cudaStreamSynchronize(stream);
        cudaEventRecord(ev0, stream);
        for (int i = 0; i < 3; ++i) run_swap_full();
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        out_report->inplace_delta_swap_ms = time_us(ev0, ev1, 3) / 1000.0;

        cudaFree(d_x); cudaFree(d_y); cudaFree(d_a0); cudaFree(d_b0); cudaFree(d_a1); cudaFree(d_b1);
        cudaFree(d_wbase); cudaFree(d_ap); cudaFree(d_bp); cudaFree(d_sc); cudaFree(d_slots);
    }

    // 5. Paged Global Attention (4K / 32K / 256K / 1M across 8 global visits) + SWA-1024 + SConv4 + DepthMix
    {
        const int max_ctx = include_1m_kv_test ? 1048576 : 262144;
        const int max_pages = max_ctx / 128;
        // Allocate ONE global visit's KV pool (for 1M tokens: 4 GiB = 2 GiB K + 2 GiB V) and scale x8 visits!
        size_t kv_bytes_per_visit = (size_t)max_pages * 128 * 8 * 128 * sizeof(__nv_bfloat16);
        __nv_bfloat16 *d_q = nullptr, *d_out = nullptr, *d_k = nullptr, *d_v = nullptr;
        float *d_rel = nullptr, *d_pout = nullptr, *d_pm = nullptr, *d_pl = nullptr;
        int32_t *d_bt = nullptr;

        cudaMalloc(&d_q, 24 * 128 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_out, 24 * 128 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_rel, 24 * 1025 * sizeof(float));
        cudaMalloc(&d_k, kv_bytes_per_visit);
        cudaMalloc(&d_v, kv_bytes_per_visit);
        cudaMalloc(&d_bt, max_pages * sizeof(int32_t));
        const int MAX_SPLITS = 64;
        cudaMalloc(&d_pout, 24 * MAX_SPLITS * 128 * sizeof(float));
        cudaMalloc(&d_pm, 24 * MAX_SPLITS * sizeof(float));
        cudaMalloc(&d_pl, 24 * MAX_SPLITS * sizeof(float));

        init_pattern_bf16<<<32, 256, 0, stream>>>(d_q, 24 * 128, 0.2f);
        cudaMemsetAsync(d_rel, 0, 24 * 1025 * sizeof(float), stream);
        std::vector<int32_t> h_bt(max_pages);
        for (int i = 0; i < max_pages; ++i) h_bt[i] = i;
        cudaMemcpyAsync(d_bt, h_bt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

        auto bench_global_ctx = [&](int ctx_len, int splits, int iters) -> double {
            for (int i = 0; i < 2; ++i) {
                inkling::paged_global_attn_split_stage1<<<dim3(8, splits), 32, 0, stream>>>(
                    d_q, d_rel, d_k, d_v, d_bt, ctx_len, splits, d_pout, d_pm, d_pl);
                inkling::paged_global_attn_split_stage2<<<24, 128, 0, stream>>>(
                    d_pout, d_pm, d_pl, splits, d_out);
            }
            cudaEventRecord(ev0, stream);
            for (int i = 0; i < iters; ++i) {
                inkling::paged_global_attn_split_stage1<<<dim3(8, splits), 32, 0, stream>>>(
                    d_q, d_rel, d_k, d_v, d_bt, ctx_len, splits, d_pout, d_pm, d_pl);
                inkling::paged_global_attn_split_stage2<<<24, 128, 0, stream>>>(
                    d_pout, d_pm, d_pl, splits, d_out);
            }
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            return 8.0 * time_us(ev0, ev1, iters); // 8 logical global visits
        };

        out_report->global_attn_4k_8visits_us   = bench_global_ctx(4096,   32, bench_iters);
        out_report->global_attn_32k_8visits_us  = bench_global_ctx(32768,  48, bench_iters);
        out_report->global_attn_256k_8visits_us = bench_global_ctx(262144, 64, 5);
        if (include_1m_kv_test) {
            out_report->global_attn_1m_8visits_us = bench_global_ctx(1048576, 64, 3);
        }

        // SWA-1024 (40 visits, GQA-3 shared-KV Split-16 -> 128 blocks across all 48 SMs!)
        const int SWA_SPLITS = 16;
        for (int i = 0; i < warmup_iters; ++i) {
            inkling::swa1024_attn_split_stage1<<<dim3(8, SWA_SPLITS), 32, 0, stream>>>(
                d_q, d_rel, d_k, d_v, 1023, SWA_SPLITS, d_pout, d_pm, d_pl);
            inkling::paged_global_attn_split_stage2<<<24, 128, 0, stream>>>(
                d_pout, d_pm, d_pl, SWA_SPLITS, d_out);
        }
        cudaEventRecord(ev0, stream);
        for (int i = 0; i < bench_iters; ++i) {
            inkling::swa1024_attn_split_stage1<<<dim3(8, SWA_SPLITS), 32, 0, stream>>>(
                d_q, d_rel, d_k, d_v, 1023, SWA_SPLITS, d_pout, d_pm, d_pl);
            inkling::paged_global_attn_split_stage2<<<24, 128, 0, stream>>>(
                d_pout, d_pm, d_pl, SWA_SPLITS, d_out);
        }
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        out_report->swa_40visits_us = 40.0 * time_us(ev0, ev1, bench_iters);

        // SConv4 (48 visits, 6656 channels)
        __nv_bfloat16 *d_sc_x = nullptr, *d_sc_w = nullptr, *d_sc_y = nullptr;
        float *d_sc_st = nullptr;
        cudaMalloc(&d_sc_x, 6656 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_sc_w, 6656 * 4 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_sc_y, 6656 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_sc_st, 6656 * 3 * sizeof(float));
        for (int i = 0; i < warmup_iters; ++i)
            inkling::sconv4_decode_step_kernel<<<(6656 + 255) / 256, 256, 0, stream>>>(
                d_sc_x, d_sc_w, nullptr, d_sc_st, d_sc_y, 6656, 8, 0.4472136f);
        cudaEventRecord(ev0, stream);
        for (int i = 0; i < bench_iters; ++i)
            inkling::sconv4_decode_step_kernel<<<(6656 + 255) / 256, 256, 0, stream>>>(
                d_sc_x, d_sc_w, nullptr, d_sc_st, d_sc_y, 6656, 8, 0.4472136f);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        out_report->sconv4_48visits_us = 48.0 * time_us(ev0, ev1, bench_iters);

        // DepthMix (48 visits, B=4 blocks, Q=3 queries)
        float *d_dm_st = nullptr, *d_dm_cur = nullptr, *d_dm_q = nullptr, *d_dm_dst = nullptr;
        cudaMalloc(&d_dm_st, 4 * 2304 * sizeof(float));
        cudaMalloc(&d_dm_cur, 2304 * sizeof(float));
        cudaMalloc(&d_dm_q, 3 * 2304 * sizeof(float));
        cudaMalloc(&d_dm_dst, 3 * 2304 * sizeof(float));
        for (int i = 0; i < warmup_iters; ++i)
            inkling::depth_mix_decode_kernel<<<3, 256, 0, stream>>>(d_dm_st, d_dm_cur, d_dm_q, d_dm_dst, 4, 3, 2304);
        cudaEventRecord(ev0, stream);
        for (int i = 0; i < bench_iters; ++i)
            inkling::depth_mix_decode_kernel<<<3, 256, 0, stream>>>(d_dm_st, d_dm_cur, d_dm_q, d_dm_dst, 4, 3, 2304);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        out_report->depth_mix_48visits_us = 48.0 * time_us(ev0, ev1, bench_iters);

        cudaFree(d_q); cudaFree(d_out); cudaFree(d_rel); cudaFree(d_k); cudaFree(d_v); cudaFree(d_bt);
        cudaFree(d_pout); cudaFree(d_pm); cudaFree(d_pl);
        cudaFree(d_sc_x); cudaFree(d_sc_w); cudaFree(d_sc_y); cudaFree(d_sc_st);
        cudaFree(d_dm_st); cudaFree(d_dm_cur); cudaFree(d_dm_q); cudaFree(d_dm_dst);
    }

    // Aggregate 48-visit decode projection (short context 4K):
    // 48 * (MoE + Dense) + GlobalAttn(8) + SWA(40) + SConv4(48) + DepthMix(48)
    out_report->full_48visit_m1_ms = (
        48.0 * (out_report->moe_v2_fused_ptx_us + out_report->dense_m1_v1_vec128_us)
        + out_report->global_attn_4k_8visits_us
        + out_report->swa_40visits_us
        + out_report->sconv4_48visits_us
        + out_report->depth_mix_48visits_us
    ) / 1000.0;

    out_report->full_48visit_m8_verify_ms = (
        48.0 * (out_report->moe_m8_verify_us + out_report->dense_m8_verify_us)
        + out_report->global_attn_4k_8visits_us * 1.2
        + out_report->swa_40visits_us * 1.2
        + out_report->sconv4_48visits_us * 1.5
        + out_report->depth_mix_48visits_us * 1.5
    ) / 1000.0;

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
    out_report->status_code = 0;
    return 0;
}
