#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace inkling {

struct ScalePal4Gpu;

// Z3 Theorem #14 (R221/R224/R226 subtiled SWA-2048 ring, logical window 1024):
// Logical projections & MoE run at M <= PF_MAX=8192 (amortizing MoE weight DRAM bytes/token!),
// while SWA-1024 KV writes & attention strictly execute in <= PF_SWA_SUBTILE=1024 physical subtiles
// so [sub_pos - 1023 .. sub_pos + sub_m - 1] (span <= 2046 < 2048) stays injective mod 2048.
constexpr int PF_MAX = 8192;
constexpr int PF_SWA_SUBTILE = 1024;
constexpr int PF_GLOBAL_GATHER_CAP = 131072; // R226: lazy contiguous BF16 scratch for KV12S global attn (512 MiB K+V max)
constexpr int PF_HIDDEN = 2304;
constexpr int PF_INTER = 1152;
constexpr int PF_Q_HEADS = 24;
constexpr int PF_KV_HEADS = 8;
constexpr int PF_HEAD_DIM = 128;
constexpr int PF_Q_DIM = 3072;
constexpr int PF_KV_DIM = 1024;
constexpr int PF_REL_DIM = 384;
constexpr int PF_NUM_EXPERTS = 128;
constexpr int PF_TOP_K = 8;
constexpr int PF_SWA_MASK = 2047;
constexpr int PF_MOE_WORKLIST_CAP = (PF_MAX * PF_TOP_K) / 64 + PF_NUM_EXPERTS; // 1152 (BM=64, M<=8192)
constexpr float PF_ROUTE_SCALE = 8.0f;
constexpr float PF_GATE_CAP = 4.0f;
constexpr float PF_UP_CAP = 25.0f;

// R227: Zero-overhead opt-in CUDA-event profiler (INKLING_PROFILE=1).
bool pf_prof_enabled();
void pf_prof_reset();
void pf_prof_add_ms(int bucket, float ms);
void pf_prof_dump(const char* tag, int M, int pos_base);
enum PfProfBucket : int {
    PFP_EMBED = 0,
    PFP_TAP_COPY,
    PFP_BANK_MEMCPY,
    PFP_DM_CTRL_NORM_ATTN,
    PFP_DENSE_QKV_RGS,
    PFP_SCONV_KV,
    PFP_ATTN_SWA,
    PFP_ATTN_GLOBAL,
    PFP_DENSE_WO,
    PFP_POST_ATTN_SCONV,
    PFP_DM_CTRL_NORM_MLP,
    PFP_MOE_ROUTER_GEMM,
    PFP_MOE_ROUTER_GROUP,
    PFP_MOE_FP4_QUANT_X,
    PFP_MOE_FP4_W13,
    PFP_MOE_FP4_QUANT_H,
    PFP_MOE_FP4_W2,
    PFP_MOE_MXFP8_W13,
    PFP_MOE_MXFP8_W2,
    PFP_MOE_REDUCE,
    PFP_POST_MLP_SCONV,
    PFP_DFLASH_INJECT,
    PFP_COUNT
};

struct PrefillScratch {
    int32_t* d_toks;          // [PF_MAX]
    float* d_cur;             // [PF_MAX, 2304]
    float* d_prelude;         // [PF_MAX, 2304]
    float* d_blocks;          // [8, PF_MAX, 2304]
    float* d_prelude_blk;     // [2, PF_MAX, 2304]
    float* d_bank;            // [4, PF_MAX, 2304]
    float* d_bank_out;        // [PF_MAX, 2304]
    float* d_msgs;            // [4, PF_MAX, 2304]
    float* d_mixed;           // [3, PF_MAX, 2304]
    __nv_bfloat16* d_norm_q;  // [PF_MAX, 2304]
    __nv_bfloat16* d_norm_k;  // [PF_MAX, 2304]
    __nv_bfloat16* d_norm_v;  // [PF_MAX, 2304]
    __nv_bfloat16* d_q;       // [PF_MAX, 3072]
    __nv_bfloat16* d_k;       // [PF_MAX, 1024]
    __nv_bfloat16* d_v;       // [PF_MAX, 1024]
    __nv_bfloat16* d_k_conv;  // [PF_MAX, 1024]
    __nv_bfloat16* d_v_conv;  // [PF_MAX, 1024]
    __nv_bfloat16* d_r;       // [PF_MAX, 384]
    __nv_bfloat16* d_gate;    // [PF_MAX, 3072]
    __nv_bfloat16* d_sinks;   // [PF_MAX, 24]
    __nv_bfloat16* d_dyn_bf16;// [PF_MAX, 32]
    float* d_dyn_f32;         // [PF_MAX, 32]
    __nv_bfloat16* d_attn_out;// [PF_MAX, 3072]
    __nv_bfloat16* d_wo_out;  // [PF_MAX, 2304]
    __nv_bfloat16* d_wo_conv; // [PF_MAX, 2304]
    __nv_bfloat16* d_ctrl_in; // [PF_MAX, 4608]
    __nv_bfloat16* d_ctrl_mid;// [PF_MAX, 64]
    __nv_bfloat16* d_ctrl_f;  // [PF_MAX, 2304]
    __nv_bfloat16* d_ctrl_g;  // [PF_MAX, 2304]
    __nv_bfloat16* d_ctrl_fg; // [PF_MAX, 4608] (R224 fused forget+gain GEMM output)
    __nv_bfloat16* d_lora_mid;// [PF_MAX, 64]
    // 100% GPU-side CSR MoE routing & fused SMEM-dequant Tensor Core workspaces
    // (zero cudaStreamSynchronize, zero host staging, zero 15.9 MB BF16 weight staging!)
    float* d_router_logits;        // [PF_MAX, 128]
    int32_t* d_top8_ids;           // [PF_MAX, 8]
    float* d_top8_w;               // [PF_MAX, 8]
    int32_t* d_exp_counts;         // [128]
    int32_t* d_exp_offsets;        // [129]
    int32_t* d_exp_cursor;         // [128]
    int32_t* d_exp_tokens;         // [PF_MAX * 8] sorted -> token idx m
    int32_t* d_exp_slots;          // [PF_MAX * 8] sorted -> original slot (m*8+k)
    __nv_bfloat16* d_inter_sorted; // [PF_MAX * 8, 1152] contiguous W13+SiTU output
    __nv_bfloat16* d_y_slots;      // [PF_MAX * 8, 2304] deterministic unweighted W2 output
    __nv_bfloat16* d_moe_out;      // [PF_MAX, 2304]
    __nv_bfloat16* d_moe_conv;     // [PF_MAX, 2304]
    float* d_t_feats;              // [4, PF_MAX, 2304]
    // R220: GPU LPT MoE worklist for BN=128 (BM=64)
    uint32_t* d_moe_worklist;      // [PF_MOE_WORKLIST_CAP] packed (expert << 16) | m_tile
    int32_t* d_moe_num_tiles;      // [1] GPU-side total worklist tile count
    float* d_lp_tile;              // [PF_MAX] per-handle logprob scratch (eliminates static race)
    // R226: Lazily allocated contiguous BF16 scratch for once-per-visit KV12S global attention gather
    __nv_bfloat16* d_g_kv_k;       // [g_kv_cap, PF_KV_DIM]
    __nv_bfloat16* d_g_kv_v;       // [g_kv_cap, PF_KV_DIM]
    int g_kv_cap;
    // R227: Lazily allocated FP32 online-softmax accumulators for >PF_GLOBAL_GATHER_CAP (1M!) tiled global attn
    float* d_g_fa_o;               // [PF_MAX, PF_Q_HEADS, PF_HEAD_DIM] (96 MiB)
    float* d_g_fa_m;               // [PF_MAX, PF_Q_HEADS] (768 KiB)
    float* d_g_fa_l;               // [PF_MAX, PF_Q_HEADS] (768 KiB)
    // R226g: Native sm_121a m16n8k64 NVFP4 block-scaled Tensor-Core prefill scratch (51 MiB total)
    uint8_t* d_x_fp4;              // [PF_MAX, PF_HIDDEN / 2]
    uint8_t* d_x_sc;               // [PF_MAX, PF_HIDDEN / 16]
    float* d_x_rscale;             // [PF_MAX]
    uint8_t* d_inter_fp4;          // [PF_MAX * PF_TOP_K, PF_INTER / 2]
    uint8_t* d_inter_sc;           // [PF_MAX * PF_TOP_K, PF_INTER / 16]
    float* d_inter_rscale;         // [PF_MAX * PF_TOP_K]
    // R228: Native sm_121a mxf8f6f4 m16n8k32 MXFP8 block-scaled Tensor-Core prefill scratch (~93 MiB total)
    uint8_t* d_x_fp8;              // [PF_MAX, PF_HIDDEN]
    uint8_t* d_x_ue8m0;            // [PF_MAX, PF_HIDDEN / 32]
    uint8_t* d_inter_fp8;          // [PF_MAX * PF_TOP_K, PF_INTER]
    uint8_t* d_inter_ue8m0;        // [PF_MAX * PF_TOP_K, PF_INTER / 32]
    uint32_t* d_nvfp4_tile_done;   // [PF_MOE_WORKLIST_CAP]
    int nvfp4_tile_done_cap;
};

void pf_prewarm_cublas(cublasHandle_t cublas, PrefillScratch* pf, cudaStream_t stream);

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
    bool defer_reduce = false
);

// R213: Lightweight CUDA-Graph-safe pre-allocated scratchpad for Grouped TC MoE (M <= 256).
constexpr int PF_TC_SMALL_MAX_M = 256;
constexpr int PF_TC_SMALL_MAX_PAIRS = PF_TC_SMALL_MAX_M * PF_TOP_K; // 2048

struct TcMoeSmallScratch {
    int32_t* d_exp_offsets;   // [129]
    int32_t* d_exp_tokens;    // [1024]
    int32_t* d_exp_slots;     // [1024]
    __half* d_inter_sorted_h; // [1024 * PF_INTER]
    float* d_y_slots_f32;     // [1024 * PF_HIDDEN]
};

TcMoeSmallScratch* tc_moe_small_scratch_create();
void tc_moe_small_scratch_destroy(TcMoeSmallScratch* s);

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
);

void launch_pf_attn_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* r_cur,
    const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* block_table, int pos_base, int is_swa, int M,
    __nv_bfloat16* out, cudaStream_t stream,
    const __nv_bfloat16* gate = nullptr);

void launch_pf_attn_kv12s(
    const __nv_bfloat16* q, const __nv_bfloat16* r_cur,
    const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const Kv12sHead* k_heads, const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads, const Kv12sSpill* v_spills,
    const int32_t* block_table, int pos_base, int M,
    __nv_bfloat16* out, cudaStream_t stream,
    const __nv_bfloat16* gate = nullptr);

void launch_pf_attn_kv12s_gathered(
    PrefillScratch* pf,
    const __nv_bfloat16* q, const __nv_bfloat16* r_cur,
    const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const Kv12sHead* k_heads, const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads, const Kv12sSpill* v_spills,
    const int32_t* block_table, int pos_base, int M,
    __nv_bfloat16* out, cudaStream_t stream,
    const __nv_bfloat16* gate = nullptr);

void launch_pf_write_kv_swa_subtile(
    const __nv_bfloat16* k_cur,
    const __nv_bfloat16* v_cur,
    __nv_bfloat16* k_ring,
    __nv_bfloat16* v_ring,
    int sub_pos_base,
    int sub_m,
    cudaStream_t stream
);

void launch_pf_sconv4_parallel(
    const __nv_bfloat16* cur, const __nv_bfloat16* w_stat, const float* dyn_taps,
    float* state, __nv_bfloat16* dst,
    int M, int C, int n_heads, float inv_sqrt_scale, cudaStream_t stream,
    float* ckpt_state = nullptr, int ckpt_m = 0);

void launch_pf_sconv4_residual_add_parallel(
    const __nv_bfloat16* cur, const __nv_bfloat16* w_stat, const float* dyn_taps,
    float* state, float* res_cur_f32, int add_a,
    int M, int C, int n_heads, float inv_sqrt_scale, cudaStream_t stream,
    float* ckpt_state = nullptr, int ckpt_m = 0);

void launch_pf_fused_moe_reduce_sconv4_res(
    const __nv_bfloat16* y_slots, const float* top8_w,
    const __nv_bfloat16* w_stat, float* state,
    __nv_bfloat16* tail_bf16, float* res_cur_f32,
    int M, float inv_sqrt_scale, cudaStream_t stream,
    float* ckpt_state = nullptr, int ckpt_m = 0);

// R227 Milestone C: Single-pass register-cached multi-Q DepthMix + fused Loop-Control RMSNorm
bool pf_legacy_dm_ctrl_enabled();

void launch_pf_depth_mix_multi_q(
    const float* block_stack, const float* cur, const float* queries,
    float* dst_f32, int B, int Q, int M, cudaStream_t stream);

void launch_pf_depth_mix_multi_q_rmsnorm_bf16(
    const float* block_stack, const float* cur, const float* queries,
    const __nv_bfloat16* gamma0, const __nv_bfloat16* gamma1, const __nv_bfloat16* gamma2,
    __nv_bfloat16* dst0, __nv_bfloat16* dst1, __nv_bfloat16* dst2,
    int B, int Q, int M, cudaStream_t stream);

void launch_pf_depth_mix_multi_q_window(
    const float* block_stack, const float* cur, const float* queries,
    float* dst_f32, int B, int q_start, int Q,
    int src_stride_M, int dst_stride_M, int row_off, int rows,
    cudaStream_t stream);

void launch_pf_dm_ctrl_input(
    const float* block_stack, const float* cur, const float* queries,
    float* dst_f32, __nv_bfloat16* ctrl_in,
    int B, int half, bool replicate_a,
    int q_start, int Q,
    int src_stride_M, int dst_stride_M, int row_off, int rows,
    cudaStream_t stream);

void launch_pf_fused_ctrl_full_rmsnorm_bf16(
    const float* cur_f32, const float* msg_f32,
    const __nv_bfloat16* w_down, const __nv_bfloat16* w_fg,
    const __nv_bfloat16* gamma, __nv_bfloat16* out_bf16,
    int M, cudaStream_t stream);

} // namespace inkling
