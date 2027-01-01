// Full End-to-End 48-Visit Inkling-2-Mini (inkling2_loop) GPU Runtime for NVIDIA GB10 (sm_121a)
//
// Apache-2.0 §4(b) modification notice:
//   This file integrates modified Apache-2.0-derived varlen/prefill components documented
//   in THIRD_PARTY_NOTICES.md (including spark-plug/Frankengine-derived prefill attention
//   and MoE integration). See LICENSE-APACHE-2.0 and THIRD_PARTY_NOTICES.md for full terms.
//
// Executes the EXACT mathematical forward pass of Thinking Machines Inkling-2-Mini:
//   - 24 physical layers -> 48 logical visits (prelude 0..6, core 6..18 x3 passes, postlude 18..24)
//   - 8 logical Global Attention visits (Paged BF16 KV up to 1M tokens) + 40 SWA-1024 ring-buffer visits
//   - Causal SConv4 (static + dynamic per-head taps on global K/V) across all 48 visits
//   - Attention Residuals DepthMix (n_layers_per_attn_res_block = 6)
//   - Inkling2LoopMessageGate cross-pass control on core passes 1 & 2
//   - 128 NVFP4 MoE experts (top-8, sigmoid router + bias, route_scale=8.0, SiTU softcap 4.0/25.0)
//   - Multi-LoRA across all 264 ToggleLoRALinear modules (120 attn r=64 + 144 loop gates r=16):
//     both live per-request Multi-LoRA SGMV AND 12ms in-place BF16 delta swap!
//   - Final logit softcapping (30.0 * tanh(x / 30.0)) over unpadded_vocab_size = 200,058

#include "inkling_sm121.h"
#include "inkling_pico12_kv12.cuh"
#include "inkling_scalepal4.cuh"
#include "inkling_exppal3.cuh"
#include "inkling_head_score.cuh"
#include "inkling_prefill.cuh"
#include "inkling_gate_fused_ctrl.cuh"
#include "inkling_sector_moe.cuh"
#include "inkling_vision.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <map>
#include <tuple>
#include <vector>

namespace inkling {

constexpr int RT_HIDDEN = 2304;
constexpr int RT_HEAD_DIM = 128;
constexpr int RT_Q_HEADS = 24;
constexpr int RT_KV_HEADS = 8;
constexpr int RT_Q_DIM = 3072;
constexpr int RT_KV_DIM = 1024;
constexpr int RT_D_REL = 16;
constexpr int RT_REL_DIM = 384;      // 24 * 16
constexpr int RT_REL_EXT = 1024;
constexpr int RT_VOCAB_UNPADDED = 200058;
constexpr int RT_PHYS_LAYERS = 24;
constexpr int RT_VISITS = 48;
constexpr int RT_GLOBAL_VISITS = 8;
constexpr int RT_LOCAL_VISITS = 40;
constexpr int RT_PAGE_SIZE = 128;
constexpr int RT_SWA_WIN = 1024;
constexpr int RT_SWA_RING = 2048; // 2x logical window so M<=8 writes & rollbacks never clobber live slots
constexpr int RT_SCONV_CH = 6656;    // 1024 K + 1024 V + 2304 attn + 2304 mlp
constexpr int RT_NUM_EXPERTS = 128;
constexpr int RT_TOP_K = 8;
constexpr int RT_LORA_MODS = 264;
constexpr float RT_RMS_EPS = 1e-6f;
constexpr float RT_QK_CLIP = 22.627416997969522f;
constexpr float RT_REL_CLIP = 8.0f;
constexpr float RT_ROUTE_SCALE = 8.0f;
constexpr float RT_LOGIT_SOFTCAP = 30.0f;
static_assert(RT_LOGIT_SOFTCAP == HEAD_LOGIT_SOFTCAP);
constexpr float RT_LOG_FLOOR = 8192.0f;
constexpr float RT_LOG_ALPHA = 0.1f;

// Forward declarations from inkling_prefill.cu (R13-B M=256 Chunked Prefill)
struct PrefillScratch;
PrefillScratch* prefill_scratch_create();
void prefill_scratch_destroy(PrefillScratch* pf);
int pf_cublas_gemm_bf16(
    cublasHandle_t cublas, const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    int M, int N, int K, float alpha, float beta);
int pf_lora_sgmv(
    cublasHandle_t cublas, const __nv_bfloat16* x, __nv_bfloat16* y,
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* mid,
    float scale, int M, int K, int N, int R);
int pf_run_moe_layer(
    cublasHandle_t cublas, PrefillScratch* pf, const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* gate_w, const float* gate_bias, bool is_mxfp8,
    const uint8_t* w13_fp4, const uint8_t* w13_scale, const float* w13_amax, float w13_outer_denom,
    const uint8_t* w2_fp4, const uint8_t* w2_scale, const float* w2_amax, float w2_outer_denom,
    __nv_bfloat16* moe_out_bf16, int M, cudaStream_t stream);
void launch_pf_attn_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* r_cur,
    const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* block_table, int pos_base, int is_swa, int M,
    __nv_bfloat16* out, cudaStream_t stream,
    const __nv_bfloat16* gate);
void launch_pf_attn_kv12s(
    const __nv_bfloat16* q, const __nv_bfloat16* r_cur,
    const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const Kv12sHead* k_heads, const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads, const Kv12sSpill* v_spills,
    const int32_t* block_table, int pos_base, int M,
    __nv_bfloat16* out, cudaStream_t stream,
    const __nv_bfloat16* gate);
void launch_pf_sconv4_parallel(
    const __nv_bfloat16* cur, const __nv_bfloat16* w_stat, const float* dyn_taps,
    float* state, __nv_bfloat16* dst,
    int M, int C, int n_heads, float inv_sqrt_scale, cudaStream_t stream,
    float* ckpt_state, int ckpt_m);
void launch_pf_sconv4_residual_add_parallel(
    const __nv_bfloat16* cur, const __nv_bfloat16* w_stat, const float* dyn_taps,
    float* state, float* res_cur_f32, int add_a,
    int M, int C, int n_heads, float inv_sqrt_scale, cudaStream_t stream,
    float* ckpt_state, int ckpt_m);

// Forward declarations from inkling_batch_verify.cu & dflash2_drafter.cu
struct DFlashDrafterGpu;
DFlashDrafterGpu* dflash_create_and_init(const InklingDFlashUpload* up, const __nv_bfloat16* target_unembed, int ctx_cap, cudaStream_t stream);
DFlashDrafterGpu* dflash2_v5_create_and_init(const InklingDFlash2V5Upload* up, const __nv_bfloat16* target_unembed, int ctx_cap, int max_seqs, cudaStream_t stream);
int dflash_ms_global_cap(const DFlashDrafterGpu* df);
int dflash_inject_context_seq_strided(DFlashDrafterGpu* df, int seq_slot, int ms_mode, const float* t_feats, int count, int src_stride, int src_off, int pos_base, cudaStream_t stream);
int dflash_inject_context_batch_strided(DFlashDrafterGpu* df, int B, const int32_t* seq_slots_host, const int32_t* src_offs_host, const int32_t* pos_bases_host, const int32_t* counts_host, int src_stride, const float* t_feats, cudaStream_t stream);
void dflash_free_batch_scratch(DFlashDrafterGpu* df);
void dflash_destroy(DFlashDrafterGpu* df);
int dflash_inject_context(DFlashDrafterGpu* df, const float* t_feats, int count, int pos_base, cudaStream_t stream);
int dflash_draft_block8(DFlashDrafterGpu* df, const __nv_bfloat16* target_embed, const __nv_bfloat16* target_embed_norm, int anchor_tok, int anchor_pos, int last_f_rnn_idx, int32_t* out_draft_host, cudaStream_t stream);
int dflash_draft_block8_conf(DFlashDrafterGpu* df, const __nv_bfloat16* target_embed, const __nv_bfloat16* target_embed_norm, int anchor_tok, int anchor_pos, int last_f_rnn_idx, int32_t* out_draft_host, float* out_mean_margin_host, cudaStream_t stream);
int dflash_draft_block_size(const DFlashDrafterGpu* df);
int dflash_draft_block16_conf(DFlashDrafterGpu* df, const __nv_bfloat16* target_embed, const __nv_bfloat16* target_embed_norm, int anchor_tok, int anchor_pos, int last_f_rnn_idx, int32_t* out_draft16_host, float* out_probs15_host, float* out_margins15_host, float* out_mean_margin_host, cudaStream_t stream);
int dflash_draft_block8_conf_seq(DFlashDrafterGpu* df, const __nv_bfloat16* target_embed, const __nv_bfloat16* target_embed_norm, int seq_slot, int ms_mode, int anchor_tok, int anchor_pos, int last_f_rnn_idx, int32_t* out_draft_host, float* out_mean_margin_host, cudaStream_t stream);
int dflash_draft_block8_batch_seq(DFlashDrafterGpu* df, const __nv_bfloat16* target_embed, const __nv_bfloat16* target_embed_norm, int B, const int32_t* seq_slots_host, const int32_t* anchor_toks_host, const int32_t* anchor_pos_host, int32_t* out_drafts8_host, float* out_pos_probs_host, float* out_pos_margins_host, float* out_mean_margins_host, cudaStream_t stream);
int dflash_last_draft_confidences(const DFlashDrafterGpu* df, float* out_probs, int max_n);
int dflash_last_draft_margins(const DFlashDrafterGpu* df, float* out_margins, int max_n);
int dflash_set_recent_vocab(DFlashDrafterGpu* df, const int32_t* tokens_host, int count, cudaStream_t stream);
int dflash_set_recent_vocab_slot(DFlashDrafterGpu* df, int seq_slot, const int32_t* tokens_host, int count, cudaStream_t stream);

// R16: DDTree structs & forward declarations matching dflash2_drafter.cu & inkling_batch_verify.cu verbatim
constexpr int D5_TREE_MAX_NODES = 16;
struct D5TreeDraftOutput {
    int32_t tokens[D5_TREE_MAX_NODES];
    int8_t parent[D5_TREE_MAX_NODES];
    int8_t depth[D5_TREE_MAX_NODES];
    uint16_t anc_mask[D5_TREE_MAX_NODES];
    float node_prob[D5_TREE_MAX_NODES];
    int32_t node_count;
    float mean_margin;
};
int dflash_draft_tree_v5_ex(
    DFlashDrafterGpu* df,
    const __nv_bfloat16* target_embed,
    const __nv_bfloat16* target_embed_norm,
    int anchor_tok,
    int anchor_pos,
    int max_nodes,
    D5TreeDraftOutput* out_host,
    cudaStream_t stream);

struct TreeVerifyMeta {
    int8_t parent[16];
    int8_t depth[16];
    uint16_t anc_mask[16];
};
struct TreeWinPath {
    int8_t nodes[8];
};
__global__ void batch_sconv4_tree_kernel(
    const __nv_bfloat16* cur, const __nv_bfloat16* w_stat, const float* dyn_taps,
    const float* state, float* state_hist, __nv_bfloat16* dst,
    const TreeVerifyMeta* d_meta, int M, int C, int n_heads, float inv_sqrt_scale);
__global__ void batch_sconv4_tree_residual_add_kernel(
    const __nv_bfloat16* cur, const __nv_bfloat16* w_stat, const float* dyn_taps,
    const float* state, float* state_hist, float* res_cur_f32,
    const TreeVerifyMeta* d_meta, int add_cur, int M, int C, int n_heads, float inv_sqrt_scale);
__global__ void batch_head_scale_l2_clip_tree_kernel(
    __nv_bfloat16* x, const __nv_bfloat16* scale, float threshold,
    const int32_t* d_pos_base, int apply_log_tau,
    const TreeVerifyMeta* d_meta, int M, int n_heads, int dim);
__global__ void batch_q_r_scale_l2_clip_tree_kernel(
    __nv_bfloat16* q, const __nv_bfloat16* q_scale, float q_threshold,
    __nv_bfloat16* r, const __nv_bfloat16* r_scale, float r_threshold,
    const int32_t* d_pos_base, int apply_log_tau,
    const TreeVerifyMeta* d_meta, int M, int n_heads, int q_dim, int r_dim);
__global__ void batch_compute_rel_bias_tree_kernel(
    const __nv_bfloat16* r_cur, const __nv_bfloat16* rel_proj,
    const __nv_bfloat16* sinks, const int32_t* d_pos_base, float* rel_bias,
    const TreeVerifyMeta* d_meta, int M);
void launch_batch_causal_attn_tree_split_stage1(
    const __nv_bfloat16* q, const float* rel_bias,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* k_tree, const __nv_bfloat16* v_tree,
    const int32_t* block_table, const int32_t* d_pos_base,
    int is_swa, int num_splits, const TreeVerifyMeta* d_meta, int M,
    float* partial_out, float* partial_m, float* partial_l, cudaStream_t stream);
void launch_batch_causal_attn_kv12s_tree_stage1(
    const __nv_bfloat16* q, const float* rel_bias,
    const Kv12sHead* k_heads, const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads, const Kv12sSpill* v_spills,
    const __nv_bfloat16* k_tree, const __nv_bfloat16* v_tree,
    const int32_t* block_table, const int32_t* d_pos_base,
    int num_splits, const TreeVerifyMeta* d_meta, int M,
    float* partial_out, float* partial_m, float* partial_l, cudaStream_t stream);
void launch_commit_tree_win_path_kv_bf16(
    const __nv_bfloat16* k_tree, const __nv_bfloat16* v_tree,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    const int32_t* block_table, const int32_t* d_pos_base,
    TreeWinPath win_path, int L, int is_swa, cudaStream_t stream);
void launch_commit_tree_win_path_kv12s(
    const __nv_bfloat16* k_tree, const __nv_bfloat16* v_tree,
    Kv12sHead* k_heads, Kv12sSpill* k_spill_pool, int32_t* k_spill_cnt, int32_t* k_spill_overflow,
    Kv12sHead* v_heads, Kv12sSpill* v_spill_pool, int32_t* v_spill_cnt, int32_t* v_spill_overflow,
    int max_spill_slots, const int32_t* block_table, const int32_t* d_pos_base,
    TreeWinPath win_path, int L, cudaStream_t stream);
void launch_compact_t_feats_tree(
    const float* t_feats_src, float* t_feats_dst,
    TreeWinPath win_path, int M, int L, cudaStream_t stream);

__global__ void batch_embed_rmsnorm_f32_kernel(const __nv_bfloat16* embed_table, const __nv_bfloat16* embed_norm, const int32_t* token_ids, float* out_f32, int M);
__global__ void batch_rms_norm_f32_to_bf16_kernel(const float* x, const __nv_bfloat16* g, __nv_bfloat16* dst, int M, int hidden);
__global__ void batch_rms_norm_f32_to_bf16_3way_kernel(
    const float* in0, const float* in1, const float* in2,
    const __nv_bfloat16* g0, const __nv_bfloat16* g1, const __nv_bfloat16* g2,
    __nv_bfloat16* out0, __nv_bfloat16* out1, __nv_bfloat16* out2,
    int M, int hidden);
__global__ void batch_rms_norm_f32_to_f32_kernel(const float* x, float* dst, int M, int hidden);
__global__ void batch_depth_mix_kernel(const float* block_stack, const float* cur, const float* query, float* dst, int B, int Q, int M, int hidden);
__global__ void batch_depth_mix_rmsnorm_bf16_kernel(const float* block_stack, const float* cur, const float* query, const __nv_bfloat16* gamma, __nv_bfloat16* dst_bf16, int B, int M, int hidden);
void launch_batch_fused_attn_6proj(
    const __nv_bfloat16* x_q, const __nv_bfloat16* x_k, const __nv_bfloat16* x_v,
    const __nv_bfloat16* wq, const __nv_bfloat16* wk, const __nv_bfloat16* wv,
    const __nv_bfloat16* wr, const __nv_bfloat16* wgate, const __nv_bfloat16* wsink,
    __nv_bfloat16* yq, __nv_bfloat16* yk, __nv_bfloat16* yv,
    __nv_bfloat16* yr, __nv_bfloat16* ygate, __nv_bfloat16* ysink,
    int M, cudaStream_t stream);
void launch_batch_fused_attn_6proj_pico12(
    const __nv_bfloat16* x_q, const __nv_bfloat16* x_k, const __nv_bfloat16* x_v,
    Pico12GpuView wq, Pico12GpuView wk, Pico12GpuView wv,
    Pico12GpuView wr, Pico12GpuView wgate,
    const __nv_bfloat16* wsink,
    __nv_bfloat16* yq, __nv_bfloat16* yk, __nv_bfloat16* yv,
    __nv_bfloat16* yr, __nv_bfloat16* ygate, __nv_bfloat16* ysink,
    int M, cudaStream_t stream);
void launch_batch_dense_gemm_pico12(
    const __nv_bfloat16* x, Pico12GpuView w, __nv_bfloat16* y, int M, cudaStream_t stream);
__global__ void batch_write_kv12s_kernel(
    const __nv_bfloat16* k_cur, const __nv_bfloat16* v_cur,
    Kv12sHead* k_heads, Kv12sSpill* k_spill_pool, int32_t* k_spill_cnt, int32_t* k_spill_overflow,
    Kv12sHead* v_heads, Kv12sSpill* v_spill_pool, int32_t* v_spill_cnt, int32_t* v_spill_overflow,
    int max_spill_slots,
    const int32_t* block_table, const int32_t* d_pos_base, int M, int m_off = 0);
void launch_batch_causal_attn_kv12s_stage1(
    const __nv_bfloat16* q, const float* rel_bias,
    const Kv12sHead* k_heads, const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads, const Kv12sSpill* v_spills,
    const int32_t* block_table, const int32_t* d_pos_base,
    int num_splits, int M,
    float* partial_out, float* partial_m, float* partial_l,
    cudaStream_t stream);
__global__ void batch_sconv4_causal_kernel(const __nv_bfloat16* cur, const __nv_bfloat16* w_stat, const float* dyn_taps, float* state, float* state_hist, __nv_bfloat16* dst, int M, int C, int n_heads, float inv_sqrt_scale);
__global__ void batch_sconv4_causal_residual_add_kernel(
    const __nv_bfloat16* cur, const __nv_bfloat16* w_stat, const float* dyn_taps,
    float* state, float* state_hist, float* res_cur_f32,
    int add_a, int M, int C, int n_heads, float inv_sqrt_scale);
__global__ void batch_sconv4_kv_norm_write_swa_kernel(
    const __nv_bfloat16* k_cur, const __nv_bfloat16* v_cur,
    const __nv_bfloat16* k_w_stat, const __nv_bfloat16* v_w_stat,
    float* k_state, float* v_state,
    float* k_state_hist, float* v_state_hist,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    const int32_t* d_pos_base, float inv_sqrt_scale, float qk_clip, int M);
__global__ void batch_head_scale_l2_clip_kernel(__nv_bfloat16* x, const __nv_bfloat16* scale, float threshold, const int32_t* d_pos_base, int apply_log_tau, int M, int n_heads, int dim);
__global__ void batch_q_r_scale_l2_clip_swa_kernel(
    __nv_bfloat16* q, const __nv_bfloat16* q_scale, float q_threshold,
    __nv_bfloat16* r, const __nv_bfloat16* r_scale, float r_threshold,
    int M, int n_heads, int q_dim, int r_dim);
__global__ void batch_head_rmsnorm_no_gamma_kernel(__nv_bfloat16* v, int M, int n_heads, int dim);
__global__ void batch_compute_rel_bias_kernel(const __nv_bfloat16* r_cur, const __nv_bfloat16* rel_proj, const __nv_bfloat16* sinks, const int32_t* d_pos_base, float* rel_bias, int M);
__global__ void batch_write_kv_kernel(const __nv_bfloat16* k_cur, const __nv_bfloat16* v_cur, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, const int32_t* block_table, const int32_t* d_pos_base, int is_swa, int M);
void launch_batch_causal_attn_split_stage1(
    const __nv_bfloat16* q, const float* rel_bias,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* block_table, const int32_t* d_pos_base,
    int is_swa, int num_splits, int M,
    float* partial_out, float* partial_m, float* partial_l,
    cudaStream_t stream);
__global__ void batch_causal_attn_split_stage2(const float* partial_out, const float* partial_m, const float* partial_l, int num_splits, __nv_bfloat16* out, const __nv_bfloat16* gate);
__global__ void batch_concat_two_rmsnorm_bf16_kernel(const float* a, const float* b, __nv_bfloat16* out4608, int M);
__global__ void batch_concat_two_rmsnorm_bf16_3way_kernel(
    const float* a0, const float* a1, const float* a2,
    const float* b0, const float* b1, const float* b2,
    __nv_bfloat16* out3, int M);
void launch_batch_loop_ctrl_down_1warp(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int M, cudaStream_t stream);
void launch_batch_loop_ctrl_down_1warp_3way(
    const __nv_bfloat16* x3,
    const __nv_bfloat16* w0, const __nv_bfloat16* w1, const __nv_bfloat16* w2,
    __nv_bfloat16* y3, int M, cudaStream_t stream);
void launch_batch_fused_loop_ctrl_fg_apply(
    const __nv_bfloat16* mid, const __nv_bfloat16* w_forget, const __nv_bfloat16* w_gain,
    const float* cur, const float* msg, float* out, int M, cudaStream_t stream);
void launch_batch_fused_loop_ctrl_fg_apply_3way(
    const __nv_bfloat16* mid3,
    const __nv_bfloat16* wf0, const __nv_bfloat16* wf1, const __nv_bfloat16* wf2,
    const __nv_bfloat16* wg0, const __nv_bfloat16* wg1, const __nv_bfloat16* wg2,
    const float* cur0, const float* cur1, const float* cur2,
    const float* msg0, const float* msg1, const float* msg2,
    float* out3, int M, cudaStream_t stream);
__global__ void batch_moe_router_logits_kernel(const __nv_bfloat16* x_bf16, const __nv_bfloat16* gate_w, const float* gate_bias, float* out_sig, float* out_sel, int M);
__global__ void batch_moe_router_select_top8_kernel(const float* sig, const float* sel, int32_t* out_ids, float* out_w, int M);
__global__ void batch_moe_router_fused_top8_kernel(
    const __nv_bfloat16* x_bf16, const __nv_bfloat16* gate_w, const float* gate_bias,
    int32_t* out_ids, float* out_w, int M);
void launch_batch_lm_head(const __nv_bfloat16* x_bf16, const __nv_bfloat16* unembed_w, float* logits_f32, int M, cudaStream_t stream);
void launch_log_softmax_softcap_targets(const float* logits, const int32_t* target_ids, float* out_lp, int B, int V, cudaStream_t stream);
__global__ void quantize_unembed_certified_int6_tc_kernel(
    const __nv_bfloat16* unembed_w, uint8_t* out_q,
    __half* out_sc, __half* out_rt, float* out_nv);
__global__ void quantize_unembed_certified_int4_tc_kernel(
    const __nv_bfloat16* unembed_w, uint8_t* out_q,
    __half* out_sc, __half* out_rt, float* out_nv);
void launch_batch_certified_lm_head_argmax(
    const __nv_bfloat16* x_bf16, const __nv_bfloat16* unembed_w,
    const uint8_t* u_i6_q, const __half* u_i6_sc,
    const __half* u_i6_rt, const float* u_i6_nv,
    float* tile_scratch, float* max_lb,
    int32_t* cand_tiles, int32_t* cand_cnt,
    float* exact_part_vals, int32_t* exact_part_ids,
    int32_t* done_cnt, int32_t* out_argmax, int M, cudaStream_t stream);
void launch_batch_certified_lm_head_argmax_i4(
    const __nv_bfloat16* x_bf16, const __nv_bfloat16* unembed_w,
    const uint8_t* u_i4_q, const __half* u_i4_sc,
    const __half* u_i4_rt, const float* u_i4_nv,
    float* tile_scratch, float* max_lb,
    int32_t* cand_tiles, int32_t* cand_cnt,
    float* exact_part_vals, int32_t* exact_part_ids,
    int32_t* done_cnt, int32_t* out_argmax, int M, cudaStream_t stream);
__global__ void batch_argmax_stage1_kernel(const float* logits, int n, float* block_vals, int32_t* block_ids);
__global__ void batch_argmax_stage2_kernel(const float* block_vals, const int32_t* block_ids, int32_t* out_argmax, int M);
void launch_batch_lora_direct_sgmv(
    const __nv_bfloat16* x, __nv_bfloat16* y,
    const __nv_bfloat16* a, const __nv_bfloat16* b,
    float* mid, float scale, int M, int K, int N, int R, cudaStream_t stream);
void launch_snap_kv12s_spill_cnt_all8(
    const int32_t* const live_ptrs[16],
    int32_t* const snap_ptrs[16],
    int n_ptrs,
    cudaStream_t stream);

// Phase B/D: Heterogeneous Multi-LoRA SGMV & Multi-Seq forward declarations
void launch_multi_lora_hetero_sgmv(
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    const void* const* a_ptrs,
    const void* const* b_ptrs,
    const float* scales,
    const int32_t* ranks,
    const int32_t* token_slots,
    float* mid,
    int M, int K, int N, int max_R,
    cudaStream_t stream);
void launch_multi_lora_hetero_qkvg_fused(
    const __nv_bfloat16* x_q, const __nv_bfloat16* x_k, const __nv_bfloat16* x_v,
    __nv_bfloat16* y_q, __nv_bfloat16* y_k, __nv_bfloat16* y_v, __nv_bfloat16* y_g,
    const void* const* a_q_tbl, const void* const* a_k_tbl,
    const void* const* a_v_tbl, const void* const* a_g_tbl,
    const void* const* b_q_tbl, const void* const* b_k_tbl,
    const void* const* b_v_tbl, const void* const* b_g_tbl,
    const float* scales, const int32_t* ranks, const int32_t* token_slots,
    float* mid_4x, int B, int K, int max_R, cudaStream_t stream);
void launch_multi_lora_hetero_loop_ctrl_fg_fused(
    const __nv_bfloat16* x_fg, __nv_bfloat16* y_forget, __nv_bfloat16* y_gain,
    const void* const* af_tbl, const void* const* bf_tbl,
    const void* const* ag_tbl, const void* const* bg_tbl,
    const float* scales, const int32_t* ranks, const int32_t* token_slots,
    float* mid_2x, int B, int mid_dim, int out_fg, int max_R, cudaStream_t stream);
__global__ void multiseq_sconv4_step_kernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ w_stat,
    const float* __restrict__ dyn_taps,
    float* __restrict__ st_base,
    size_t st_seq_stride,
    size_t ch_off,
    const int32_t* __restrict__ d_seq_slots,
    __nv_bfloat16* __restrict__ dst,
    int B, int C, int n_heads, float inv_sqrt_scale);
__global__ void multiseq_sconv4_residual_add_kernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ w_stat,
    const float* __restrict__ dyn_taps,
    float* __restrict__ st_base,
    size_t st_seq_stride,
    size_t ch_off,
    const int32_t* __restrict__ d_seq_slots,
    float* __restrict__ res_cur_f32,
    int add_a,
    int B, int C, int n_heads, float inv_sqrt_scale);
__global__ void multiseq_head_scale_l2_clip_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    float threshold,
    const int32_t* __restrict__ d_seq_pos,
    int apply_log_tau,
    int B, int n_heads, int dim);
__global__ void multiseq_compute_rel_bias_kernel(
    const __nv_bfloat16* __restrict__ r_cur,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sinks,
    const int32_t* __restrict__ d_seq_pos,
    float* __restrict__ rel_bias,
    int B);
__global__ void multiseq_compute_rel_bias_fast_kernel(
    const __nv_bfloat16* __restrict__ r_cur,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sinks,
    const int32_t* __restrict__ d_seq_pos,
    float* __restrict__ rel_bias,
    int B);
__global__ void multiseq_write_kv_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_cur,
    const __nv_bfloat16* __restrict__ v_cur,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_seq_block_tables,
    int max_global_pages,
    size_t swa_seq_stride,
    const int32_t* __restrict__ d_seq_slots,
    const int32_t* __restrict__ d_seq_pos,
    int is_swa,
    int B);
__global__ void multiseq_write_kv12s_kernel(
    const __nv_bfloat16* __restrict__ k_cur,
    const __nv_bfloat16* __restrict__ v_cur,
    Kv12sHead* __restrict__ k_heads,
    Kv12sSpill* __restrict__ k_spill_pool,
    int32_t* __restrict__ k_spill_cnt,
    int32_t* __restrict__ k_spill_overflow,
    Kv12sHead* __restrict__ v_heads,
    Kv12sSpill* __restrict__ v_spill_pool,
    int32_t* __restrict__ v_spill_cnt,
    int32_t* __restrict__ v_spill_overflow,
    int max_spill_slots,
    const int32_t* __restrict__ d_seq_block_tables,
    int max_global_pages,
    const int32_t* __restrict__ d_seq_slots,
    const int32_t* __restrict__ d_seq_pos,
    int B);
void launch_multiseq_attn_bf16_stage1(
    const __nv_bfloat16* q, const float* rel_bias,
    const __nv_bfloat16* r_cur, const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* d_seq_block_tables, int max_global_pages, size_t swa_seq_stride,
    const int32_t* d_seq_slots, const int32_t* d_seq_pos,
    int is_swa, int max_splits, int B,
    float* partial_out, float* partial_m, float* partial_l,
    cudaStream_t stream);
void launch_multiseq_attn_kv12s_stage1(
    const __nv_bfloat16* q, const float* rel_bias,
    const __nv_bfloat16* r_cur, const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const Kv12sHead* k_heads, const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads, const Kv12sSpill* v_spills,
    const int32_t* d_seq_block_tables, int max_global_pages,
    const int32_t* d_seq_slots, const int32_t* d_seq_pos,
    int max_splits, int B,
    float* partial_out, float* partial_m, float* partial_l,
    cudaStream_t stream);

// R222: Ragged multi-seq linear speculative verify & accepted-only commit forward decls
__global__ void multiseq_spec_sconv4_causal_kernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ w_stat,
    const float* __restrict__ dyn_taps,
    const float* __restrict__ st_base,
    size_t st_seq_stride,
    size_t ch_off,
    const int32_t* __restrict__ d_b_seq_slots,
    const int32_t* __restrict__ d_b_seg_start,
    const int32_t* __restrict__ d_b_seg_len,
    float* __restrict__ state_hist,
    __nv_bfloat16* __restrict__ dst,
    int B, int C, int n_heads, float inv_sqrt_scale);
__global__ void multiseq_spec_sconv4_residual_add_kernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ w_stat,
    const float* __restrict__ dyn_taps,
    const float* __restrict__ st_base,
    size_t st_seq_stride,
    size_t ch_off,
    const int32_t* __restrict__ d_b_seq_slots,
    const int32_t* __restrict__ d_b_seg_start,
    const int32_t* __restrict__ d_b_seg_len,
    float* __restrict__ state_hist,
    float* __restrict__ res_cur_f32,
    int add_a,
    int B, int C, int n_heads, float inv_sqrt_scale);
void launch_multiseq_spec_attn_bf16_stage1(
    const __nv_bfloat16* q, const float* rel_bias,
    const __nv_bfloat16* r_cur, const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* k_stage, const __nv_bfloat16* v_stage,
    const int32_t* d_seq_block_tables, int max_global_pages, size_t swa_seq_stride,
    const int32_t* d_b_seq_slots, const int32_t* d_b_seg_start,
    const int32_t* d_b_seg_len, const int32_t* d_b_pos_base,
    int is_swa, int max_splits, int max_l_gt4, int B,
    float* partial_out, float* partial_m, float* partial_l,
    cudaStream_t stream);
void launch_multiseq_spec_attn_kv12s_stage1(
    const __nv_bfloat16* q, const float* rel_bias,
    const __nv_bfloat16* r_cur, const __nv_bfloat16* rel_proj_t, const __nv_bfloat16* sinks,
    const Kv12sHead* k_heads, const Kv12sSpill* k_spills,
    const Kv12sHead* v_heads, const Kv12sSpill* v_spills,
    const __nv_bfloat16* k_stage, const __nv_bfloat16* v_stage,
    const int32_t* d_seq_block_tables, int max_global_pages,
    const int32_t* d_b_seq_slots, const int32_t* d_b_seg_start,
    const int32_t* d_b_seg_len, const int32_t* d_b_pos_base,
    int max_splits, int max_l_gt4, int B,
    float* partial_out, float* partial_m, float* partial_l,
    cudaStream_t stream);
int inkling_varlen_c4_splits_override(int B, int pos, int default_splits);
int inkling_varlen_swa_splits_override(int B, int default_splits);
void launch_multiseq_commit_kv12s(
    const __nv_bfloat16* k_stage, const __nv_bfloat16* v_stage,
    Kv12sHead* k_heads, Kv12sSpill* k_spill_pool, int32_t* k_spill_cnt, int32_t* k_spill_overflow,
    Kv12sHead* v_heads, Kv12sSpill* v_spill_pool, int32_t* v_spill_cnt, int32_t* v_spill_overflow,
    int max_spill_slots, const int32_t* d_seq_block_tables, int max_global_pages,
    const int32_t* d_b_seq_slots, const int32_t* d_b_seg_start,
    const int32_t* d_b_pos_base, const int32_t* d_b_accepted,
    int B, int max_acc, cudaStream_t stream);
void launch_multiseq_commit_kv_global_bf16(
    const __nv_bfloat16* k_stage, const __nv_bfloat16* v_stage,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    const int32_t* d_seq_block_tables, int max_global_pages,
    const int32_t* d_b_seq_slots, const int32_t* d_b_seg_start,
    const int32_t* d_b_pos_base, const int32_t* d_b_accepted,
    int B, int max_acc, cudaStream_t stream);
void launch_multiseq_commit_kv_swa_all40(
    const __nv_bfloat16* const* k_stage_ptrs, const __nv_bfloat16* const* v_stage_ptrs,
    __nv_bfloat16* const* swa_k_ptrs, __nv_bfloat16* const* swa_v_ptrs,
    size_t swa_seq_stride,
    const int32_t* d_b_seq_slots, const int32_t* d_b_seg_start,
    const int32_t* d_b_pos_base, const int32_t* d_b_accepted,
    int B, int max_acc, cudaStream_t stream);
void launch_multiseq_commit_sconv_all48(
    float* const* state_dst_ptrs, const float* const* hist_src_ptrs,
    size_t st_seq_stride,
    const int32_t* d_b_seq_slots, const int32_t* d_b_seg_start, const int32_t* d_b_accepted,
    int T, int B, cudaStream_t stream);

// Forward declarations from sibling .cu files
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
    int cur_pos, int num_splits,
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

// ---------------------------------------------------------------------------
// Utility Elementwise & Norm Kernels (exact Inkling-2-Mini math)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float rt_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__global__ void embed_lookup_rmsnorm_f32_kernel(
    const __nv_bfloat16* __restrict__ embed_table, // [vocab, 2304]
    const __nv_bfloat16* __restrict__ embed_norm,  // [2304]
    int token_id,
    float* __restrict__ out_f32                    // [2304]
) {
    const __nv_bfloat16* row = embed_table + (size_t)token_id * RT_HIDDEN;
    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < RT_HIDDEN; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        sq = fmaf(v, v, sq);
    }
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)RT_HIDDEN + RT_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < RT_HIDDEN; i += blockDim.x) {
        out_f32[i] = __bfloat162float(row[i]) * inv * __bfloat162float(embed_norm[i]);
    }
}

__global__ void rms_norm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma, // may be nullptr
    __nv_bfloat16* __restrict__ dst_bf16,
    int hidden
) {
    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[i];
        sq = fmaf(v, v, sq);
    }
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)hidden + RT_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float g = gamma ? __bfloat162float(gamma[i]) : 1.0f;
        dst_bf16[i] = __float2bfloat16(x[i] * inv * g);
    }
}

__global__ void rms_norm_f32_to_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ dst_f32,
    int hidden
) {
    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[i];
        sq = fmaf(v, v, sq);
    }
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)hidden + RT_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < hidden; i += blockDim.x) {
        dst_f32[i] = x[i] * inv;
    }
}

// Per-head L2 clip with optional per-channel scale and optional tau multiplier (Q, K, R)
__global__ void head_scale_l2_clip_bf16_kernel(
    __nv_bfloat16* __restrict__ x,            // [n_heads, dim]
    const __nv_bfloat16* __restrict__ scale,  // [n_heads, dim] or nullptr
    float threshold,
    float tau,
    int n_heads,
    int dim
) {
    int h = blockIdx.x;
    int tid = threadIdx.x; // blockDim.x == 32 or 128
    if (h >= n_heads) return;

    __nv_bfloat16* row = x + h * dim;
    const __nv_bfloat16* srow = scale ? (scale + h * dim) : nullptr;

    __shared__ float s_sq[4];
    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (srow) v *= __bfloat162float(srow[i]);
        sq = fmaf(v, v, sq);
    }
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();

    __shared__ float s_mult;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        float norm = sqrtf(tot);
        float clip_s = (norm > threshold) ? (threshold / norm) : 1.0f;
        s_mult = clip_s * tau;
    }
    __syncthreads();

    float mult = s_mult;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (srow) v *= __bfloat162float(srow[i]);
        row[i] = __float2bfloat16(v * mult);
    }
}

// Per-head V RMSNorm without gamma (`use_value_norm_no_gamma = true`)
__global__ void head_rmsnorm_no_gamma_bf16_kernel(
    __nv_bfloat16* __restrict__ v, // [8, 128]
    int n_heads,
    int dim
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (h >= n_heads) return;
    __nv_bfloat16* row = v + h * dim;
    __shared__ float s_sq[4];
    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float x = __bfloat162float(row[i]);
        sq = fmaf(x, x, sq);
    }
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)dim + RT_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < dim; i += blockDim.x) {
        row[i] = __float2bfloat16(__bfloat162float(row[i]) * inv);
    }
}

// Compute rel_bias [24, 1025]:
//   rel_bias[h, d] = (d < 1024 ? sum_k R[h, k] * rel_proj[k, d] : 0.0f) - sinks[h]
__global__ void compute_rel_bias_kernel(
    const __nv_bfloat16* __restrict__ r_cur,    // [24, 16]
    const __nv_bfloat16* __restrict__ rel_proj, // [16, 1024]
    const __nv_bfloat16* __restrict__ sinks,    // [24]
    float* __restrict__ rel_bias                // [24, 1025]
) {
    int h = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= RT_Q_HEADS || d >= 1025) return;

    float sink_val = __bfloat162float(sinks[h]);
    if (d == 1024) {
        rel_bias[h * 1025 + 1024] = -sink_val;
        return;
    }
    float acc = 0.0f;
    const __nv_bfloat16* rh = r_cur + h * RT_D_REL;
    #pragma unroll
    for (int k = 0; k < RT_D_REL; ++k) {
        acc = fmaf(__bfloat162float(rh[k]), __bfloat162float(rel_proj[k * RT_REL_EXT + d]), acc);
    }
    rel_bias[h * 1025 + d] = acc - sink_val;
}

// Write K & V into either Paged Global KV or SWA-1024 Ring Buffer
__global__ void write_kv_slot_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_cur, // [1024]
    const __nv_bfloat16* __restrict__ v_cur, // [1024]
    __nv_bfloat16* __restrict__ k_dst,       // [1024] target slot
    __nv_bfloat16* __restrict__ v_dst        // [1024] target slot
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < RT_KV_DIM) {
        k_dst[i] = k_cur[i];
        v_dst[i] = v_cur[i];
    }
}

// Sigmoid attention gate: out[i] = out[i] * sigmoid(gate[i])
__global__ void mul_sigmoid_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(gate[i]);
        float sig = 1.0f / (1.0f + expf(-g));
        out[i] = __float2bfloat16(__bfloat162float(out[i]) * sig);
    }
}

// Residual add: dst_f32[i] = a_f32[i] + b_bf16[i] (or just copy b_bf16 -> dst_f32 if add_a==0)
__global__ void residual_add_bf16_to_f32_kernel(
    const float* __restrict__ a_f32,
    const __nv_bfloat16* __restrict__ b_bf16,
    float* __restrict__ dst_f32,
    int add_a,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float b = __bfloat162float(b_bf16[i]);
        dst_f32[i] = add_a ? (a_f32[i] + b) : b;
    }
}

// Inkling2LoopMessageGate: combine [rms_norm(cur); rms_norm(msg)] -> BF16 [4608]
__global__ void concat_two_rmsnorm_bf16_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out4608
) {
    int which = blockIdx.x; // 0 = a, 1 = b
    const float* src = (which == 0) ? a : b;
    __nv_bfloat16* dst = out4608 + which * RT_HIDDEN;

    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < RT_HIDDEN; i += blockDim.x) {
        float v = src[i];
        sq = fmaf(v, v, sq);
    }
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)RT_HIDDEN + RT_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < RT_HIDDEN; i += blockDim.x) {
        dst[i] = __float2bfloat16(src[i] * inv);
    }
}

// Apply gated cross-pass control: out = (1 - tanh(forget)) * cur + tanh(gain) * msg
// Phase D: vectorized float4/uint2 path when n % 4 == 0 (all M * 2304 shapes).
__global__ void apply_loop_control_f32_kernel(
    const float* cur,
    const float* __restrict__ msg,
    const __nv_bfloat16* __restrict__ forget_bf16,
    const __nv_bfloat16* __restrict__ gain_bf16,
    float* out,
    int n
) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = i4 * 4;
    if (base + 3 < n) {
        float4 c = *reinterpret_cast<const float4*>(cur + base);
        float4 m = *reinterpret_cast<const float4*>(msg + base);
        uint2 fp = __ldg(reinterpret_cast<const uint2*>(forget_bf16 + base));
        uint2 gp = __ldg(reinterpret_cast<const uint2*>(gain_bf16 + base));
        const __nv_bfloat162* f2 = reinterpret_cast<const __nv_bfloat162*>(&fp);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gp);
        float2 fa = __bfloat1622float2(f2[0]), fb = __bfloat1622float2(f2[1]);
        float2 ga = __bfloat1622float2(g2[0]), gb = __bfloat1622float2(g2[1]);
        float4 o;
        float f0 = tanhf(fa.x), g0 = tanhf(ga.x);
        float f1 = tanhf(fa.y), g1 = tanhf(ga.y);
        float f2v = tanhf(fb.x), g2v = tanhf(gb.x);
        float f3 = tanhf(fb.y), g3 = tanhf(gb.y);
        o.x = (c.x - f0 * c.x) + g0 * m.x;
        o.y = (c.y - f1 * c.y) + g1 * m.y;
        o.z = (c.z - f2v * c.z) + g2v * m.z;
        o.w = (c.w - f3 * c.w) + g3 * m.w;
        *reinterpret_cast<float4*>(out + base) = o;
    } else {
        for (int i = base; i < n; ++i) {
            float f = tanhf(__bfloat162float(forget_bf16[i]));
            float g = tanhf(__bfloat162float(gain_bf16[i]));
            float c = cur[i];
            out[i] = (c - f * c) + g * msg[i];
        }
    }
}

// R224: Fused loop-control apply reading row-interleaved [f (RT_HIDDEN), g (RT_HIDDEN)] from pf->d_ctrl_fg.
__global__ void apply_loop_control_fg_f32_kernel(
    const float* cur,
    const float* __restrict__ msg,
    const __nv_bfloat16* __restrict__ fg_bf16,
    float* out,
    int M
) {
    int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    int base = col4 * 4;
    if (m >= M || base >= RT_HIDDEN) return;
    size_t tok_off = (size_t)m * RT_HIDDEN;
    size_t fg_off = (size_t)m * (2 * RT_HIDDEN);
    if (base + 3 < RT_HIDDEN) {
        float4 c = *reinterpret_cast<const float4*>(cur + tok_off + base);
        float4 mv = *reinterpret_cast<const float4*>(msg + tok_off + base);
        uint2 fp = __ldg(reinterpret_cast<const uint2*>(fg_bf16 + fg_off + base));
        uint2 gp = __ldg(reinterpret_cast<const uint2*>(fg_bf16 + fg_off + RT_HIDDEN + base));
        const __nv_bfloat162* f2 = reinterpret_cast<const __nv_bfloat162*>(&fp);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gp);
        float2 fa = __bfloat1622float2(f2[0]), fb = __bfloat1622float2(f2[1]);
        float2 ga = __bfloat1622float2(g2[0]), gb = __bfloat1622float2(g2[1]);
        float4 o;
        float f0 = tanhf(fa.x), g0 = tanhf(ga.x);
        float f1 = tanhf(fa.y), g1 = tanhf(ga.y);
        float f2v = tanhf(fb.x), g2v = tanhf(gb.x);
        float f3 = tanhf(fb.y), g3 = tanhf(gb.y);
        o.x = (c.x - f0 * c.x) + g0 * mv.x;
        o.y = (c.y - f1 * c.y) + g1 * mv.y;
        o.z = (c.z - f2v * c.z) + g2v * mv.z;
        o.w = (c.w - f3 * c.w) + g3 * mv.w;
        *reinterpret_cast<float4*>(out + tok_off + base) = o;
    } else {
        for (int c_i = base; c_i < RT_HIDDEN; ++c_i) {
            float f = tanhf(__bfloat162float(fg_bf16[fg_off + c_i]));
            float g = tanhf(__bfloat162float(fg_bf16[fg_off + RT_HIDDEN + c_i]));
            float c = cur[tok_off + c_i];
            out[tok_off + c_i] = (c - f * c) + g * msg[tok_off + c_i];
        }
    }
}

// R226e: 0-ULP fused loop-control apply + RMSNorm F32 -> BF16 (grid=M, block=256).
// Eliminates intermediate out_f32 DRAM write+read (75.5 MiB each at M=8192) across all 4 ctrl sites
// of the 24 looped prefill visits (~14.5 GB DRAM saved per 8192-token chunk).
__global__ void apply_loop_control_fg_rmsnorm_bf16_kernel(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const __nv_bfloat16* __restrict__ fg_bf16,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ out_bf16,
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    size_t tok_off = (size_t)m * RT_HIDDEN;
    size_t fg_off = (size_t)m * (2 * RT_HIDDEN);
    static_assert(RT_HIDDEN == 9 * 256, "apply_loop_control_fg_rmsnorm_bf16_kernel expects RT_HIDDEN=2304");

    float v_reg[9];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        int i = tid + j * 256;
        float c = cur[tok_off + i];
        float mv = msg[tok_off + i];
        float f = tanhf(__bfloat162float(__ldg(fg_bf16 + fg_off + i)));
        float g = tanhf(__bfloat162float(__ldg(fg_bf16 + fg_off + RT_HIDDEN + i)));
        float v = (c - f * c) + g * mv;
        v_reg[j] = v;
        sq = fmaf(v, v, sq);
    }

    __shared__ float s_sq[8];
    sq = rt_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)RT_HIDDEN + RT_RMS_EPS);
    }
    __syncthreads();
    float inv = s_inv;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        int i = tid + j * 256;
        float gv = gamma ? __bfloat162float(__ldg(gamma + i)) : 1.0f;
        out_bf16[tok_off + i] = __float2bfloat16(v_reg[j] * inv * gv);
    }
}

// Hill-Climb R6: Vectorized Multi-SM MoE Router (32 blocks x 4 warps = 128 warps, uint4 loads!)
__global__ void moe_router_logits_fast_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ gate_w,
    const float* __restrict__ gate_bias,
    float* __restrict__ out_sig,
    float* __restrict__ out_sel
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 4 + warp_id;
    if (e >= RT_NUM_EXPERTS) return;

    const uint4* wv = reinterpret_cast<const uint4*>(gate_w + (size_t)e * RT_HIDDEN);
    const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
    float acc = 0.0f;
    for (int kv = lane; kv < RT_HIDDEN / 8; kv += 32) {
        uint4 wp = __ldg(wv + kv);
        uint4 xp = __ldg(xv + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(w2[i]);
            float2 xf = __bfloat1622float2(x2[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = rt_warp_sum(acc);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc));
        out_sig[e] = sig;
        out_sel[e] = sig + gate_bias[e];
    }
}

__global__ void moe_router_select_top8_kernel(
    const float* __restrict__ sig,
    const float* __restrict__ sel,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights
) {
    bool used[RT_NUM_EXPERTS];
    for (int i = 0; i < RT_NUM_EXPERTS; ++i) used[i] = false;
    float wsum = 0.0f;
    for (int k = 0; k < RT_TOP_K; ++k) {
        int best = -1;
        float best_val = -INFINITY;
        for (int i = 0; i < RT_NUM_EXPERTS; ++i) {
            if (!used[i] && sel[i] > best_val) {
                best_val = sel[i];
                best = i;
            }
        }
        used[best] = true;
        out_ids[k] = best;
        out_weights[k] = sig[best];
        wsum += sig[best];
    }
    float inv = RT_ROUTE_SCALE / (wsum + 1e-20f);
    for (int k = 0; k < RT_TOP_K; ++k) out_weights[k] *= inv;
}

// Hill-Climb R6: 2-Stage GPU Argmax over 200,058 logits (returns 4 bytes instead of copying 800 KB!)
__global__ void argmax_stage1_kernel(
    const float* __restrict__ logits,
    int n,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_ids
) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    float best_v = -INFINITY;
    int32_t best_i = INT32_MAX;
    for (int i = gid; i < n; i += stride) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float cv = s_v[tid + s];
            int32_t ci = s_i[tid + s];
            if (cv > s_v[tid] || (cv == s_v[tid] && ci < s_i[tid])) {
                s_v[tid] = cv;
                s_i[tid] = ci;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_vals[blockIdx.x] = s_v[0];
        block_ids[blockIdx.x] = s_i[0];
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_ids,
    int num_blocks,
    int32_t* __restrict__ out_argmax
) {
    float best_v = -INFINITY;
    int32_t best_i = INT32_MAX;
    for (int i = 0; i < num_blocks; ++i) {
        float v = block_vals[i];
        int32_t id = block_ids[i];
        if (v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
        }
    }
    *out_argmax = (best_i == INT32_MAX) ? 0 : best_i;
}

// Hill-Climb R6: Zero-Host-Copy Direct Single-Token Multi-LoRA SGMV (Shrink + Expand in 2 tiny launches, 0 H2D copies!)
__global__ void lora_direct_shrink_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ a,
    float* __restrict__ mid,
    int K, int R
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= R) return;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* a4 = reinterpret_cast<const uint4*>(a + (size_t)r * K);
    float acc = 0.0f;
    for (int kv = lane; kv < K / 8; kv += 32) {
        uint4 xp = __ldg(x4 + kv);
        uint4 ap = __ldg(a4 + kv);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ap);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 xf = __bfloat1622float2(x2[i]);
            float2 af = __bfloat1622float2(a2[i]);
            acc = fmaf(af.x, xf.x, fmaf(af.y, xf.y, acc));
        }
    }
    acc = rt_warp_sum(acc);
    if (lane == 0) mid[r] = acc;
}

__global__ void lora_direct_expand_kernel(
    const float* __restrict__ mid,
    const __nv_bfloat16* __restrict__ b,
    float scale,
    __nv_bfloat16* __restrict__ y,
    int N, int R
) {
    __shared__ float s_mid[64];
    for (int r = threadIdx.x; r < R; r += blockDim.x) s_mid[r] = mid[r];
    __syncthreads();
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const uint4* b4 = reinterpret_cast<const uint4*>(b + (size_t)n * R);
    float acc = 0.0f;
    for (int rv = 0; rv < R / 8; ++rv) {
        uint4 bp = __ldg(b4 + rv);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bp);
        int base = rv * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 bf = __bfloat1622float2(b2[i]);
            acc = fmaf(bf.x, s_mid[base + 2 * i], fmaf(bf.y, s_mid[base + 2 * i + 1], acc));
        }
    }
    y[n] = __float2bfloat16(__bfloat162float(y[n]) + acc * scale);
}

// Hill-Climb R6: Fused 6-Projection Dense BF16 GEMV (Q[3072]+K[1024]+V[1024]+R[384]+Gate[3072]+Sink[24] = 8600 rows!)
// Reads shared input x [2304] into shared memory ONCE and eliminates 5 kernel launches per visit!
__global__ void fused_attn_6proj_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_q,
    const __nv_bfloat16* __restrict__ x_k,
    const __nv_bfloat16* __restrict__ x_v,
    const __nv_bfloat16* __restrict__ wq,
    const __nv_bfloat16* __restrict__ wk,
    const __nv_bfloat16* __restrict__ wv,
    const __nv_bfloat16* __restrict__ wr,
    const __nv_bfloat16* __restrict__ wgate,
    const __nv_bfloat16* __restrict__ wsink,
    __nv_bfloat16* __restrict__ yq,
    __nv_bfloat16* __restrict__ yk,
    __nv_bfloat16* __restrict__ yv,
    __nv_bfloat16* __restrict__ yr,
    __nv_bfloat16* __restrict__ ygate,
    __nv_bfloat16* __restrict__ ysink
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_g = blockIdx.x * 4 + warp_id; // [0, 8600)
    if (row_g >= 8600) return;

    const __nv_bfloat16* x_src;
    const __nv_bfloat16* w_row;
    __nv_bfloat16* y_dst;

    if (row_g < 3072) {
        x_src = x_q; w_row = wq + (size_t)row_g * RT_HIDDEN; y_dst = yq + row_g;
    } else if (row_g < 4096) {
        int r = row_g - 3072;
        x_src = x_k; w_row = wk + (size_t)r * RT_HIDDEN; y_dst = yk + r;
    } else if (row_g < 5120) {
        int r = row_g - 4096;
        x_src = x_v; w_row = wv + (size_t)r * RT_HIDDEN; y_dst = yv + r;
    } else if (row_g < 5504) {
        int r = row_g - 5120;
        x_src = x_q; w_row = wr + (size_t)r * RT_HIDDEN; y_dst = yr + r;
    } else if (row_g < 8576) {
        int r = row_g - 5504;
        x_src = x_q; w_row = wgate + (size_t)r * RT_HIDDEN; y_dst = ygate + r;
    } else {
        int r = row_g - 8576;
        x_src = x_q; w_row = wsink + (size_t)r * RT_HIDDEN; y_dst = ysink + r;
    }

    const uint4* wv4 = reinterpret_cast<const uint4*>(w_row);
    const uint4* xv4 = reinterpret_cast<const uint4*>(x_src);
    float acc = 0.0f;
    for (int kv = lane; kv < RT_HIDDEN / 8; kv += 32) {
        uint4 wp = __ldg(wv4 + kv);
        uint4 xp = __ldg(xv4 + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(w2[i]);
            float2 xf = __bfloat1622float2(x2[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = rt_warp_sum(acc);
    if (lane == 0) *y_dst = __float2bfloat16(acc);
}

// Unembed (lm_head) + Softcap 30.0 * tanh(x / 30.0) over 200,058 tokens (vectorized uint4)
__global__ void lm_head_softcap_f32_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,     // [2304]
    const __nv_bfloat16* __restrict__ unembed_w,  // [201024, 2304]
    float* __restrict__ logits_f32                // [200058]
) {
    __shared__ __nv_bfloat16 s_x[RT_HIDDEN];
    const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
    uint4* sv = reinterpret_cast<uint4*>(s_x);
    for (int i = threadIdx.x; i < RT_HIDDEN / 8; i += blockDim.x) sv[i] = xv[i];
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tok = blockIdx.x * 4 + warp_id;
    if (tok >= RT_VOCAB_UNPADDED) return;

    const uint4* wv = reinterpret_cast<const uint4*>(unembed_w + (size_t)tok * RT_HIDDEN);
    float acc = 0.0f;
    for (int kv = lane; kv < RT_HIDDEN / 8; kv += 32) {
        uint4 wp = __ldg(wv + kv);
        uint4 xp = sv[kv];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(w2[i]);
            float2 xf = __bfloat1622float2(x2[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = rt_warp_sum(acc);
    if (lane == 0) {
        logits_f32[tok] = head_score_f32(acc);
    }
}

// Convert dynamic taps from BF16 [32] -> FP32 [32]
__global__ void bf16_to_f32_kernel(const __nv_bfloat16* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// ---------------------------------------------------------------------------
// Full Resident GPU Runtime State
// ---------------------------------------------------------------------------
struct LayerWeightsGpu {
    bool is_global;
    // Norms
    __nv_bfloat16* attn_norm;
    __nv_bfloat16* q_input_norm;
    __nv_bfloat16* k_input_norm;
    __nv_bfloat16* v_input_norm;
    __nv_bfloat16* mlp_norm;
    // Attention BF16 projections
    __nv_bfloat16* wq;
    __nv_bfloat16* wk;
    __nv_bfloat16* wv;
    __nv_bfloat16* wr;
    __nv_bfloat16* gate_attn;
    __nv_bfloat16* wo;
    // R12-A: Lossless 12-bit PICO12 packed copies (0-ULP exact, used when inplace_merged_slot < 0)
    Pico12GpuView wq_p12;
    Pico12GpuView wk_p12;
    Pico12GpuView wv_p12;
    Pico12GpuView wr_p12;
    Pico12GpuView gate_attn_p12;
    Pico12GpuView wo_p12;
    __nv_bfloat16* attn_sink_proj;
    __nv_bfloat16* q_l2_clip;
    __nv_bfloat16* rel_l2_clip;
    __nv_bfloat16* rel_logits_proj;
    __nv_bfloat16* rel_logits_proj_t; // Phase D: pre-transposed [1024, 16] for on-the-fly prefill rel_bias
    // SConv4 weights (k_sconv/v_sconv stored as [1024, 4], attn/mlp as [2304, 4])
    __nv_bfloat16* k_sconv;
    __nv_bfloat16* v_sconv;
    __nv_bfloat16* k_sconv_proj; // global only [32, 2304]
    __nv_bfloat16* v_sconv_proj; // global only [32, 2304]
    __nv_bfloat16* attn_sconv;
    __nv_bfloat16* mlp_sconv;
    // Loop controllers (core layers 6..18 only: 4 controllers x {down, forget, gain, fused fg})
    __nv_bfloat16* ctrl_down[4];
    __nv_bfloat16* ctrl_forget[4];
    __nv_bfloat16* ctrl_gain[4];
    __nv_bfloat16* ctrl_fg[4]; // R224: contiguous [2 * RT_HIDDEN, 64] BF16 for fused prefill GEMM
    // MoE router & NVFP4/MXFP8 experts
    bool is_mxfp8;
    __nv_bfloat16* mlp_gate_w;
    float* mlp_gate_bias;
    uint8_t* w13_fp4;
    uint8_t* w13_scale;
    float* w13_amax;
    float w13_outer_denom;
    uint8_t* w2_fp4;
    uint8_t* w2_scale;
    float* w2_amax;
    float w2_outer_denom;
    // R16-A: Lossless 4-bit palette-compressed NVFP4 block-16 scales (0-ULP exact, ON by default)
    ScalePal4Gpu w13_pal4;
    ScalePal4Gpu w2_pal4;
    bool has_pal4;
    // R20.8b: Lossless 3-bit exponent-palette MXFP8 codec (layers 20..23, 0-ULP exact, ON by default)
    ExpPal3Gpu w13_ep3;
    ExpPal3Gpu w2_ep3;
    bool has_ep3;
    InklingMxScaleView mx13, mx2;
    uint8_t* mxsp2_owner; // Single allocation, stable for captured graphs
    // Opt-in 0-ULP TR=32 Sector MoE packed banks (INKLING_MOE_SECTOR_TR32=1; empty when 0)
    SectorLayerBank sector;
};

struct LoraSlotGpu {
    bool loaded;
    int attn_rank;
    int ctrl_rank;
    float attn_scale;
    float ctrl_scale;
    // 24 layers x 5 attn projs: [0]=q, [1]=k, [2]=v, [3]=gate, [4]=o
    __nv_bfloat16* attn_a[24][5];
    __nv_bfloat16* attn_b[24][5];
    // 12 core layers (l - 6) x 4 ctrls x 3 projs: [0]=down, [1]=forget, [2]=gain
    __nv_bfloat16* ctrl_a[12][4][3];
    __nv_bfloat16* ctrl_b[12][4][3];
};

struct alignas(64) MsMeta {
    int32_t toks[64], slots[64], pos[64], adapters[64];
    int32_t seq[16], start[16], len[16], base[16];
};
static_assert(std::is_standard_layout_v<MsMeta> && std::is_trivially_copyable_v<MsMeta>);
static_assert(sizeof(int32_t) == 4 && sizeof(MsMeta) == 1280 && alignof(MsMeta) == 64);
static_assert(offsetof(MsMeta, toks) == 0 && offsetof(MsMeta, slots) == 256);
static_assert(offsetof(MsMeta, pos) == 512 && offsetof(MsMeta, adapters) == 768);
static_assert(offsetof(MsMeta, seq) == 1024 && offsetof(MsMeta, start) == 1088);
static_assert(offsetof(MsMeta, len) == 1152 && offsetof(MsMeta, base) == 1216);

struct InklingRuntimeHandle {
    cudaStream_t stream;
    cublasHandle_t cublas;
    cublasLtHandle_t cublas_lt;
    void* d_cublas_ws;
    size_t cublas_ws_bytes;
    struct PfLtPlan {
        bool valid;
        cublasLtMatmulDesc_t op;
        cublasLtMatrixLayout_t A;
        cublasLtMatrixLayout_t B;
        cublasLtMatrixLayout_t C;
        cublasLtMatmulAlgo_t algo;
    };
    std::map<std::tuple<int, int, int>, PfLtPlan> pf_lt_cache;
    PrefillScratch* pf_scratch; // lazily allocated on first prefill_chunk call (0 RAM for short runs!)
    TcMoeSmallScratch* tc_moe_scratch; // R210: pre-allocated CUDA-Graph-safe Grouped TC MoE scratch (M <= 64)
    SectorMoEScratch* sector_scratch;  // Opt-in 0-ULP TR=32 Sector MoE scratch (INKLING_MOE_SECTOR_TR32=1)
    int sector_min_m;
    int sector_max_m;
    bool sector_skip;
    bool sector_det;
    bool sector_mxfp8;
    int tc_moe_min_m;                  // R213b: INKLING_TC_MOE_MIN_M (default 48, 4/4 diff=None)
    int tc_moe_mxfp8;                  // R213b: INKLING_TC_MOE_MXFP8 (default 1)
    int cublas_dense_min_m;            // R213: INKLING_CUBLAS_DENSE_MIN_M (default 64)
    // Global root weights
    __nv_bfloat16* embed;
    __nv_bfloat16* embed_norm;
    __nv_bfloat16* final_norm;
    __nv_bfloat16* unembed;
    uint8_t* unembed_i6_q;
    __half* unembed_i6_sc;
    __half* unembed_i6_rt;
    float* unembed_i6_nv;
    uint8_t* unembed_i4_q;
    __half* unembed_i4_sc;
    __half* unembed_i4_rt;
    float* unembed_i4_nv;
    int use_cert_i4;
    float* attn_res_attn_q[23]; // attn_queries.0..22 (idx = phys - 1)
    float* attn_res_mlp_q[24];  // mlp_queries.0..23
    float* attn_res_output_q;   // [2304]
    float* loop_msg_q[12];      // [4, 2304] stacked [q[2i], kv[2i], kv[2i+1], q[2i+1]]
    LayerWeightsGpu layers[RT_PHYS_LAYERS];

    // Multi-LoRA resident pool
    int max_lora_slots;
    LoraSlotGpu* lora_slots;
    int inplace_merged_slot; // -1 = clean base, >=0 = merged slot
    // Device pointer arrays for single-token SGMV dispatch
    void** d_a_ptrs;
    void** d_b_ptrs;
    float* d_scales;
    int32_t* d_token_slot;

    // Phase B: Multi-sequence concurrent pools & heterogeneous LoRA device pointer tables
    static constexpr int MAX_MS_SPEC_T = 64;
    enum PendingSpecKind { PENDING_SPEC_NONE = 0, PENDING_SPEC_TREE = 1, PENDING_SPEC_MS = 2 };
    int max_seqs;
    int32_t* d_seq_block_tables;      // [max_seqs, max_global_pages]
    std::vector<int32_t> h_seq_block_tables; // host mirror [max_seqs * max_global_pages] for disjointness validation
    int32_t* d_ms_seq_slots;          // [MAX_MS_SPEC_T]
    int32_t* d_ms_seq_pos;            // [MAX_MS_SPEC_T]
    int32_t* d_ms_token_slots;        // [MAX_MS_SPEC_T]
    int32_t* d_ms_b_seq_slots;        // [16]
    int32_t* d_ms_b_seg_start;        // [16]
    int32_t* d_ms_b_seg_len;          // [16]
    int32_t* d_ms_b_pos_base;         // [16]
    int32_t* d_ms_b_accepted;         // [16]
    MsMeta* h_ms_meta;
    MsMeta* d_ms_meta;
    bool ms_meta_pending;
    __nv_bfloat16** d_swa_k_ptrs;         // [40]
    __nv_bfloat16** d_swa_v_ptrs;         // [40]
    __nv_bfloat16** d_tree_k_local_ptrs;  // [40]
    __nv_bfloat16** d_tree_v_local_ptrs;  // [40]
    void** d_attn_a_tbl[24][5];       // each [max_lora_slots]
    void** d_attn_b_tbl[24][5];       // each [max_lora_slots]
    void** d_ctrl_a_tbl[12][4][3];    // each [max_lora_slots]
    void** d_ctrl_b_tbl[12][4][3];    // each [max_lora_slots]
    float* d_lora_attn_scales;        // [max_lora_slots]
    float* d_lora_ctrl_scales;        // [max_lora_slots]
    int32_t* d_lora_attn_ranks;       // [max_lora_slots]
    int32_t* d_lora_ctrl_ranks;       // [max_lora_slots]

    // KV Cache & SConv4 state (max_seqs concurrent sequences; slot 0 serves C=1 fast path!)
    int max_global_pages;
    int max_kv12_spill_slots;
    int use_pico12;
    int use_kv12s;
    __nv_bfloat16* global_k_pages[RT_GLOBAL_VISITS]; // [max_pages, 128, 8, 128] (if !use_kv12s)
    __nv_bfloat16* global_v_pages[RT_GLOBAL_VISITS];
    Kv12sHead* global_k_kv12[RT_GLOBAL_VISITS];      // [max_pages * 128 * 8] (208 B/head, if use_kv12s)
    Kv12sSpill* global_k_kv12_spill[RT_GLOBAL_VISITS]; // compact 1/32 pool matching budget.rs (26,832 B/tok!)
    int32_t* global_k_kv12_spill_cnt[RT_GLOBAL_VISITS];
    int32_t* global_k_kv12_spill_cnt_snap[RT_GLOBAL_VISITS];
    int32_t* global_k_kv12_spill_ovf[RT_GLOBAL_VISITS];
    Kv12sHead* global_v_kv12[RT_GLOBAL_VISITS];
    Kv12sSpill* global_v_kv12_spill[RT_GLOBAL_VISITS]; // compact 1/32 pool
    int32_t* global_v_kv12_spill_cnt[RT_GLOBAL_VISITS];
    int32_t* global_v_kv12_spill_cnt_snap[RT_GLOBAL_VISITS];
    int32_t* global_v_kv12_spill_ovf[RT_GLOBAL_VISITS];
    int32_t* d_kv12_any_ovf;                         // shared 4B sticky overflow flag across all 8 global visits K+V
    int32_t* h_kv12_any_ovf;                         // pinned host mirror for zero-stall fail-closed checks
    int32_t* d_block_table;                          // [max_pages]
    __nv_bfloat16* swa_k_ring[RT_LOCAL_VISITS];      // [2048, 8, 128] (logical window 1024)
    __nv_bfloat16* swa_v_ring[RT_LOCAL_VISITS];
    float* sconv_state[RT_VISITS];                   // [6656, 3]

    // Activation scratchpads
    float* d_cur;
    float* d_prelude;
    float* d_blocks;       // [8, 2304] (normalized block outputs)
    float* d_prelude_blk;  // [2, 2304]
    float* d_bank;         // [4, 2304]
    float* d_bank_out;     // [2304]
    float* d_msgs;         // [4, 2304]
    float* d_mixed;        // [3, 2304]
    float* d_inp_sa;       // [2304]
    float* d_ffn_inp;      // [2304]
    __nv_bfloat16* d_norm_q;
    __nv_bfloat16* d_norm_k;
    __nv_bfloat16* d_norm_v;
    __nv_bfloat16* d_q;
    __nv_bfloat16* d_k;
    __nv_bfloat16* d_v;
    __nv_bfloat16* d_k_conv;
    __nv_bfloat16* d_v_conv;
    __nv_bfloat16* d_r;
    __nv_bfloat16* d_gate_attn;
    __nv_bfloat16* d_sinks;
    __nv_bfloat16* d_dyn_bf16;
    float* d_dyn_f32;
    float* d_rel_bias;     // [24, 1025]
    __nv_bfloat16* d_attn_out;
    __nv_bfloat16* d_wo_out;
    __nv_bfloat16* d_wo_conv;
    __nv_bfloat16* d_ctrl_in;   // [4608]
    __nv_bfloat16* d_ctrl_mid;  // [64]
    __nv_bfloat16* d_ctrl_f;    // [2304]
    __nv_bfloat16* d_ctrl_g;    // [2304]
    __nv_bfloat16* d_moe_out;   // [2304]
    __nv_bfloat16* d_moe_conv;  // [2304]
    int32_t* d_top8_ids;
    float* d_top8_w;
    float* d_router_sig;   // [128]
    float* d_router_sel;   // [128]
    float* d_lora_mid;     // [64]
    float* d_argmax_vals;  // [128]
    int32_t* d_argmax_ids; // [128]
    int32_t* d_argmax_out; // [1]
    float* d_partial_out;  // [24, 64, 128]
    float* d_partial_m;    // [24, 64]
    float* d_partial_l;    // [24, 64]
    float* d_logits;       // [200058]

    // ---- R15/R213 Batched M<=256 Buffers, SConv4 Rollback History, Target Feature Taps, DFlash2 & CUDA Graphs ----
    static constexpr int MAX_BM = 256;
    int32_t* d_b_toks;          // [8]
    int32_t* d_b_pos_base;      // [1]
    float* d_b_cur;             // [8, 2304]
    float* d_b_prelude;         // [8, 2304]
    float* d_b_blocks;          // [8, 8, 2304]
    float* d_b_prelude_blk;     // [2, 8, 2304]
    float* d_b_bank;            // [4, 8, 2304]
    float* d_b_bank_out;        // [8, 2304]
    float* d_b_msgs;            // [4, 8, 2304]
    float* d_b_mixed;           // [3, 8, 2304]
    float* d_b_inp_sa;          // [8, 2304]
    float* d_b_ffn_inp;         // [8, 2304]
    __nv_bfloat16* d_b_norm_q;  // [8, 2304]
    __nv_bfloat16* d_b_norm_k;  // [8, 2304]
    __nv_bfloat16* d_b_norm_v;  // [8, 2304]
    __nv_bfloat16* d_b_q;       // [8, 3072]
    __nv_bfloat16* d_b_k;       // [8, 1024]
    __nv_bfloat16* d_b_v;       // [8, 1024]
    __nv_bfloat16* d_b_k_conv;  // [8, 1024]
    __nv_bfloat16* d_b_v_conv;  // [8, 1024]
    __nv_bfloat16* d_b_r;       // [8, 384]
    __nv_bfloat16* d_b_gate;    // [8, 3072]
    __nv_bfloat16* d_b_sinks;   // [8, 24]
    __nv_bfloat16* d_b_dyn_bf16;// [8, 32]
    float* d_b_dyn_f32;         // [8, 32]
    float* d_b_rel_bias;        // [8, 24, 1025]
    __nv_bfloat16* d_b_attn_out;// [8, 3072]
    __nv_bfloat16* d_b_wo_out;  // [8, 2304]
    __nv_bfloat16* d_b_wo_conv; // [8, 2304]
    __nv_bfloat16* d_b_ctrl_in; // [3, BM, 4608]
    __nv_bfloat16* d_b_ctrl_mid;// [3, BM, 64]
    float* d_b_ctrl_out;        // [3, BM, 2304] (non-aliasing 3-way loop-ctrl output)
    __nv_bfloat16* d_b_ctrl_f;  // [8, 2304]
    __nv_bfloat16* d_b_ctrl_g;  // [8, 2304]
    __nv_bfloat16* d_b_moe_out; // [8, 2304]
    __nv_bfloat16* d_b_moe_conv;// [8, 2304]
    int32_t* d_b_top8_ids;      // [8, 8]
    float* d_b_top8_w;          // [8, 8]
    float* d_b_router_sig;      // [8, 128]
    float* d_b_router_sel;      // [8, 128]
    float* d_b_lora_mid;        // [8, 64]
    float* d_b_partial_out;     // [8, 24, 64, 128]
    float* d_b_partial_m;       // [8, 24, 64]
    float* d_b_partial_l;       // [8, 24, 64]
    float* d_b_logits;          // [8, 200058]
    float* d_b_argmax_vals;     // [8, 128]
    int32_t* d_b_argmax_ids;    // [8, 128]
    int32_t* d_b_argmax_out;    // [8]
    float* d_b_cert_xnorm;      // [8]
    float* d_b_cert_blk_lb;     // [8, 192]
    float* d_b_cert_max_lb;     // [32] ordered lower bounds + [65536] score cut keys
    int32_t* d_b_cert_cands;    // [8, 1024]
    int32_t* d_b_cert_cnt;      // [8]
    float* d_b_cert_part_v;     // [BM, 48]
    int32_t* d_b_cert_part_id;  // [BM, 48]
    int32_t* d_b_cert_done_cnt; // [BM]
    // Exact per-step SConv4 history for lossless speculative rollback [48 visits][16 steps x 3 x 6656 SoA]
    float* d_sconv_hist[RT_VISITS];
    float** d_sconv_state_ptrs; // [48] device table for 1-launch fused restore
    float** d_sconv_hist_ptrs;  // [48] device table for 1-launch fused restore
    // 0-ULP Exact Prefix-Cache Checkpoints (2 slots: [0] = n-1 replay, [1] = n-128 shared prefix)
    static constexpr int RT_NUM_PREFIX_CKPTS = 2;
    float* d_sconv_ckpt_buf;          // [2 * RT_VISITS * RT_SCONV_CH * 3] (7.31 MiB contiguous)
    float* d_sconv_ckpt[RT_NUM_PREFIX_CKPTS];
    int32_t* d_kv12s_spill_ckpt_buf;  // [2 * RT_GLOBAL_VISITS * 2] (128 B contiguous)
    int32_t* d_kv12s_spill_ckpt[RT_NUM_PREFIX_CKPTS];
    // Target feature taps at logical visits {5, 23, 41, 48}: [4, 16, 2304]
    float* d_t_feats;
    float* d_t_feats_compact;   // [4, accepted, 2304]
    int last_batch_M;
    int32_t last_pos_base;
    // Native DFlash2 drafter (auto-supports 5-layer v5 or 3-layer v3 fallback)
    DFlashDrafterGpu* dflash;
    // R227: Native BF16 Inkling-2-Mini vision tower (optional, 636.5 MB) + transient prefill overrides
    inkling::VisionTowerGpu* vision;
    __nv_bfloat16* d_vis_embeds;
    int32_t* d_vis_pos;
    int vis_override_seq_slot;
    int vis_override_count;
    int vis_override_cap;
    // CUDA Graph cache keyed by (M, adapter_slot, global_split_bucket, swa_split_bucket, compute_logits, capture_hist, inplace_slot)
    std::map<std::tuple<int, int, int, int, int, int, int>, cudaGraphExec_t> graph_cache;
    // R15: Blackwell L2 persistence window size (<= 12 MiB for d_b_partial_out); toggled off during prefill.
    size_t l2_persist_win_bytes;
    // R16-A: ScalePal4 toggle (ON by default; set INKLING_DISABLE_SCALEPAL4=1 for A/B).
    int use_scalepal4;
    // R16-B / R17-B: DDTree per-visit staging KV buffers (3.0 MiB) + device TreeVerifyMeta + CUDA Graph cache.
    __nv_bfloat16* d_tree_k_stage[RT_VISITS];
    __nv_bfloat16* d_tree_v_stage[RT_VISITS];
    inkling::TreeVerifyMeta* d_tree_meta;
    std::map<std::tuple<int, int, int, int, int>, cudaGraphExec_t> tree_graph_cache;
    int last_tree_M;
    int32_t last_tree_pos_base;
    int8_t last_tree_parent[16];
    // Phase B.1: CUDA Graph cache for heterogeneous multi-seq decode keyed by
    // (B, split_bucket, has_any_lora, compute_logits)
    std::map<std::tuple<int, int, int, int>, cudaGraphExec_t> multiseq_graph_cache;
    // R222: CUDA Graph cache for ragged multi-seq speculative verify keyed by
    // (T, B, max_l_gt4, split_bucket, has_any_lora, compute_logits), capped at 64 entries
    std::map<std::tuple<int, int, int, int, int, int>, cudaGraphExec_t> multiseq_spec_graph_cache;
    // R252: CUDA Graph cache for prefill L2-resident loop-controller windows keyed by
    // (visit, is_mlp, M, num_blocks, pass_bank_n, ctrl_win), capped at 256 entries
    std::map<std::tuple<int, int, int, int, int, int>, cudaGraphExec_t> pf_ctrl_graph_cache;
    std::map<std::tuple<int, int, int, int, int, int>, int> pf_ctrl_graph_state; // 1=eager-seen, 2=captured, -1=disabled
    int pending_spec_kind;
    bool last_ms_spec_valid;
    int last_ms_spec_B;
    int last_ms_spec_T;
    int32_t last_ms_spec_seq_slots[16];
    int32_t last_ms_spec_seg_start[16];
    int32_t last_ms_spec_seg_len[16];
    int32_t last_ms_spec_pos_base[16];
};

static void* gpu_alloc_copy(const void* host_ptr, size_t nbytes, cudaStream_t stream) {
    void* p = nullptr;
    if (nbytes == 0) return nullptr;
    if (cudaMalloc(&p, nbytes) != cudaSuccess || !p) return nullptr;
    cudaError_t err = host_ptr
        ? cudaMemcpyAsync(p, host_ptr, nbytes, cudaMemcpyHostToDevice, stream)
        : cudaMemsetAsync(p, 0, nbytes, stream);
    if (err != cudaSuccess) {
        cudaFree(p);
        return nullptr;
    }
    return p;
}

// Helper: zero-host-copy direct Multi-LoRA SGMV if active_slot >= 0 and not already merged in-place
static void apply_lora_if_active(
    InklingRuntimeHandle* rt,
    int active_slot,
    const __nv_bfloat16* x_bf16,
    __nv_bfloat16* y_bf16,
    __nv_bfloat16* a_ptr,
    __nv_bfloat16* b_ptr,
    float scale,
    int in_f, int out_f, int rank
) {
    if (active_slot < 0 || rt->inplace_merged_slot == active_slot || !a_ptr || !b_ptr) return;
    lora_direct_shrink_kernel<<<(rank + 3) / 4, 128, 0, rt->stream>>>(
        x_bf16, a_ptr, rt->d_lora_mid, in_f, rank);
    lora_direct_expand_kernel<<<(out_f + 127) / 128, 128, 0, rt->stream>>>(
        rt->d_lora_mid, b_ptr, scale, y_bf16, out_f, rank);
}

static void run_loop_control(
    InklingRuntimeHandle* rt,
    int phys_layer,
    int ctrl_idx,
    int active_slot,
    const float* cur_f32,
    const float* msg_f32,
    float* out_f32
) {
    const auto& L = rt->layers[phys_layer];
    int core_i = phys_layer - 6;
    const LoraSlotGpu* ls = (active_slot >= 0) ? &rt->lora_slots[active_slot] : nullptr;

    concat_two_rmsnorm_bf16_kernel<<<2, 256, 0, rt->stream>>>(cur_f32, msg_f32, rt->d_ctrl_in);
    launch_dense_gemm_bf16(rt->d_ctrl_in, L.ctrl_down[ctrl_idx], rt->d_ctrl_mid, 1, 64, 4608, 1, rt->stream);
    if (ls && ls->loaded) {
        apply_lora_if_active(rt, active_slot, rt->d_ctrl_in, rt->d_ctrl_mid,
            ls->ctrl_a[core_i][ctrl_idx][0], ls->ctrl_b[core_i][ctrl_idx][0], ls->ctrl_scale, 4608, 64, ls->ctrl_rank);
    }

    launch_dense_gemm_bf16(rt->d_ctrl_mid, L.ctrl_forget[ctrl_idx], rt->d_ctrl_f, 1, RT_HIDDEN, 64, 1, rt->stream);
    if (ls && ls->loaded) {
        apply_lora_if_active(rt, active_slot, rt->d_ctrl_mid, rt->d_ctrl_f,
            ls->ctrl_a[core_i][ctrl_idx][1], ls->ctrl_b[core_i][ctrl_idx][1], ls->ctrl_scale, 64, RT_HIDDEN, ls->ctrl_rank);
    }

    launch_dense_gemm_bf16(rt->d_ctrl_mid, L.ctrl_gain[ctrl_idx], rt->d_ctrl_g, 1, RT_HIDDEN, 64, 1, rt->stream);
    if (ls && ls->loaded) {
        apply_lora_if_active(rt, active_slot, rt->d_ctrl_mid, rt->d_ctrl_g,
            ls->ctrl_a[core_i][ctrl_idx][2], ls->ctrl_b[core_i][ctrl_idx][2], ls->ctrl_scale, 64, RT_HIDDEN, ls->ctrl_rank);
    }

    apply_loop_control_f32_kernel<<<((RT_HIDDEN + 3) / 4 + 255) / 256, 256, 0, rt->stream>>>(
        cur_f32, msg_f32, rt->d_ctrl_f, rt->d_ctrl_g, out_f32, RT_HIDDEN);
}

static bool dec_bank_alias_enabled() {
    static const bool en = []() {
        const char* env = getenv("INKLING_DEC_BANK_ALIAS");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return en;
}

static void run_visit(
    InklingRuntimeHandle* rt,
    int visit,
    int phys,
    int pass_idx,
    int pos,
    int active_slot,
    int& num_blocks,
    float* cur_in_ovr = nullptr,
    float* cur_out_ovr = nullptr,
    float* blocks_ovr = nullptr,
    float* bank_ovr = nullptr,
    float* bank_out_ovr = nullptr
) {
    float* cur_in = cur_in_ovr ? cur_in_ovr : rt->d_cur;
    float* cur_out = cur_out_ovr ? cur_out_ovr : rt->d_cur;
    float* blocks_p = blocks_ovr ? blocks_ovr : rt->d_blocks;
    (void)bank_ovr;
    (void)bank_out_ovr;
    const auto& L = rt->layers[phys];
    const LoraSlotGpu* ls = (active_slot >= 0) ? &rt->lora_slots[active_slot] : nullptr;
    bool is_global = L.is_global;

    // 1. Attention Residuals mix (if phys > 0)
    float* inp_q = cur_in;
    float* inp_k = cur_in;
    float* inp_v = cur_in;
    if (phys > 0) {
        int q_cnt = is_global ? 3 : 1;
        depth_mix_decode_kernel<<<q_cnt, 256, 0, rt->stream>>>(
            blocks_p, cur_in, rt->attn_res_attn_q[phys - 1], rt->d_mixed,
            num_blocks, q_cnt, RT_HIDDEN);
        inp_q = rt->d_mixed;
        inp_k = is_global ? (rt->d_mixed + RT_HIDDEN) : rt->d_mixed;
        inp_v = is_global ? (rt->d_mixed + 2 * RT_HIDDEN) : rt->d_mixed;
    }

    // 2. Cross-pass loop control (if pass_idx > 0)
    if (pass_idx > 0) {
        float* c_q = rt->d_mixed;
        float* c_k = rt->d_mixed + RT_HIDDEN;
        float* c_v = rt->d_mixed + 2 * RT_HIDDEN;
        run_loop_control(rt, phys, 1, active_slot, inp_k, rt->d_msgs + RT_HIDDEN, c_k);
        run_loop_control(rt, phys, 2, active_slot, inp_v, rt->d_msgs + 2 * RT_HIDDEN, c_v);
        run_loop_control(rt, phys, 0, active_slot, inp_q, rt->d_msgs, c_q);
        inp_q = c_q; inp_k = c_k; inp_v = c_v;
    }

    // 3. Input RMSNorm (R10-A: eliminate redundant D2D copies on non-global pass-0 visits!)
    const __nv_bfloat16* x_k_ptr = rt->d_norm_q;
    const __nv_bfloat16* x_v_ptr = rt->d_norm_q;
    if (!is_global) {
        rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(inp_q, L.attn_norm, rt->d_norm_q, RT_HIDDEN);
        if (pass_idx > 0) {
            rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(inp_k, L.attn_norm, rt->d_norm_k, RT_HIDDEN);
            rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(inp_v, L.attn_norm, rt->d_norm_v, RT_HIDDEN);
            x_k_ptr = rt->d_norm_k;
            x_v_ptr = rt->d_norm_v;
        }
    } else {
        rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(inp_q, L.q_input_norm, rt->d_norm_q, RT_HIDDEN);
        rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(inp_k, L.k_input_norm, rt->d_norm_k, RT_HIDDEN);
        rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(inp_v, L.v_input_norm, rt->d_norm_v, RT_HIDDEN);
        x_k_ptr = rt->d_norm_k;
        x_v_ptr = rt->d_norm_v;
    }

    // 4. Fused Q, K, V, R, Gate, Sink projections (1 launch instead of 6!) (+ Multi-LoRA on Q, K, V, Gate!)
    fused_attn_6proj_gemv_bf16_kernel<<<(8600 + 3) / 4, 128, 0, rt->stream>>>(
        rt->d_norm_q, x_k_ptr, x_v_ptr,
        L.wq, L.wk, L.wv, L.wr, L.gate_attn, L.attn_sink_proj,
        rt->d_q, rt->d_k, rt->d_v, rt->d_r, rt->d_gate_attn, rt->d_sinks);

    if (ls && ls->loaded) {
        apply_lora_if_active(rt, active_slot, rt->d_norm_q, rt->d_q, ls->attn_a[phys][0], ls->attn_b[phys][0], ls->attn_scale, RT_HIDDEN, RT_Q_DIM, ls->attn_rank);
        apply_lora_if_active(rt, active_slot, x_k_ptr, rt->d_k, ls->attn_a[phys][1], ls->attn_b[phys][1], ls->attn_scale, RT_HIDDEN, RT_KV_DIM, ls->attn_rank);
        apply_lora_if_active(rt, active_slot, x_v_ptr, rt->d_v, ls->attn_a[phys][2], ls->attn_b[phys][2], ls->attn_scale, RT_HIDDEN, RT_KV_DIM, ls->attn_rank);
        apply_lora_if_active(rt, active_slot, rt->d_norm_q, rt->d_gate_attn, ls->attn_a[phys][3], ls->attn_b[phys][3], ls->attn_scale, RT_HIDDEN, RT_Q_DIM, ls->attn_rank);
    }

    // 5. Causal SConv4 on K & V (with dynamic per-head taps on global layers!)
    float* st_visit = rt->sconv_state[visit];
    if (is_global) {
        launch_dense_gemm_bf16(x_k_ptr, L.k_sconv_proj, rt->d_dyn_bf16, 1, 32, RT_HIDDEN, 1, rt->stream);
        bf16_to_f32_kernel<<<1, 32, 0, rt->stream>>>(rt->d_dyn_bf16, rt->d_dyn_f32, 32);
        sconv4_decode_step_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_k, L.k_sconv, rt->d_dyn_f32, st_visit, rt->d_k_conv, RT_KV_DIM, RT_KV_HEADS, 1.0f / 3.0f);

        launch_dense_gemm_bf16(x_v_ptr, L.v_sconv_proj, rt->d_dyn_bf16, 1, 32, RT_HIDDEN, 1, rt->stream);
        bf16_to_f32_kernel<<<1, 32, 0, rt->stream>>>(rt->d_dyn_bf16, rt->d_dyn_f32, 32);
        sconv4_decode_step_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_v, L.v_sconv, rt->d_dyn_f32, st_visit + RT_KV_DIM * 3, rt->d_v_conv, RT_KV_DIM, RT_KV_HEADS, 1.0f / 3.0f);
    } else {
        const float inv_s5 = 1.0f / sqrtf(5.0f);
        sconv4_decode_step_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_k, L.k_sconv, nullptr, st_visit, rt->d_k_conv, RT_KV_DIM, RT_KV_HEADS, inv_s5);
        sconv4_decode_step_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_v, L.v_sconv, nullptr, st_visit + RT_KV_DIM * 3, rt->d_v_conv, RT_KV_DIM, RT_KV_HEADS, inv_s5);
    }

    // 6. QK L2-Clip, V RMSNorm (no gamma), R L2-Clip, and Global Log-Scaling tau
    float tau = 1.0f;
    if (is_global) {
        float ratio = ((float)(pos + 1)) / RT_LOG_FLOOR;
        if (ratio > 1.0f) tau = 1.0f + RT_LOG_ALPHA * logf(ratio);
    }
    head_scale_l2_clip_bf16_kernel<<<RT_Q_HEADS, 128, 0, rt->stream>>>(rt->d_q, L.q_l2_clip, RT_QK_CLIP, tau, RT_Q_HEADS, RT_HEAD_DIM);
    head_scale_l2_clip_bf16_kernel<<<RT_KV_HEADS, 128, 0, rt->stream>>>(rt->d_k_conv, nullptr, RT_QK_CLIP, 1.0f, RT_KV_HEADS, RT_HEAD_DIM);
    head_rmsnorm_no_gamma_bf16_kernel<<<RT_KV_HEADS, 128, 0, rt->stream>>>(rt->d_v_conv, RT_KV_HEADS, RT_HEAD_DIM);
    head_scale_l2_clip_bf16_kernel<<<RT_Q_HEADS, 32, 0, rt->stream>>>(rt->d_r, L.rel_l2_clip, RT_REL_CLIP, tau, RT_Q_HEADS, RT_D_REL);

    // 7. Relative-position bias minus per-query sink logit
    compute_rel_bias_kernel<<<dim3((1025 + 127) / 128, RT_Q_HEADS), 128, 0, rt->stream>>>(
        rt->d_r, L.rel_logits_proj, rt->d_sinks, rt->d_rel_bias);

    // 8. Write KV & Run GQA-3 Split Attention
    if (is_global) {
        int g_slot = visit / 6; // {5,11,17,23,29,35,41,47} -> 0..7
        int seq_len = pos + 1;
        int splits = (seq_len <= 1024) ? 8 : ((seq_len <= 16384) ? 24 : ((seq_len <= 131072) ? 48 : 64));
        if (rt->use_kv12s) {
            cudaMemcpyAsync(rt->d_b_pos_base, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
            batch_write_kv12s_kernel<<<dim3(8, 1), 64, 0, rt->stream>>>(
                rt->d_k_conv, rt->d_v_conv,
                rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                rt->global_k_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                rt->global_v_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                rt->max_kv12_spill_slots,
                rt->d_block_table, rt->d_b_pos_base, 1);
            launch_batch_causal_attn_kv12s_stage1(
                rt->d_q, rt->d_rel_bias,
                rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                rt->d_block_table, rt->d_b_pos_base, splits, 1,
                rt->d_partial_out, rt->d_partial_m, rt->d_partial_l, rt->stream);
            paged_global_attn_split_stage2<<<24, 128, 0, rt->stream>>>(
                rt->d_partial_out, rt->d_partial_m, rt->d_partial_l, splits, rt->d_attn_out);
        } else {
            int p_idx = pos / RT_PAGE_SIZE;
            int p_off = pos % RT_PAGE_SIZE;
            size_t kv_off = ((size_t)p_idx * RT_PAGE_SIZE + p_off) * RT_KV_DIM;
            write_kv_slot_bf16_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_k_conv, rt->d_v_conv, rt->global_k_pages[g_slot] + kv_off, rt->global_v_pages[g_slot] + kv_off);
            paged_global_attn_split_stage1<<<dim3(8, splits), 32, 0, rt->stream>>>(
                rt->d_q, rt->d_rel_bias, rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
                rt->d_block_table, seq_len, splits, rt->d_partial_out, rt->d_partial_m, rt->d_partial_l);
            paged_global_attn_split_stage2<<<24, 128, 0, rt->stream>>>(
                rt->d_partial_out, rt->d_partial_m, rt->d_partial_l, splits, rt->d_attn_out);
        }
    } else {
        int l_slot = (visit / 6) * 5 + (visit % 6);
        int ring_off = pos & (RT_SWA_RING - 1);
        size_t kv_off = (size_t)ring_off * RT_KV_DIM;
        write_kv_slot_bf16_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_k_conv, rt->d_v_conv, rt->swa_k_ring[l_slot] + kv_off, rt->swa_v_ring[l_slot] + kv_off);

        int splits = 8;
        swa1024_attn_split_stage1<<<dim3(8, splits), 32, 0, rt->stream>>>(
            rt->d_q, rt->d_rel_bias, rt->swa_k_ring[l_slot], rt->swa_v_ring[l_slot],
            pos, splits, rt->d_partial_out, rt->d_partial_m, rt->d_partial_l);
        paged_global_attn_split_stage2<<<24, 128, 0, rt->stream>>>(
            rt->d_partial_out, rt->d_partial_m, rt->d_partial_l, splits, rt->d_attn_out);
    }

    // 9. Sigmoid Output Gate + Wo (+ Multi-LoRA AttnO) + Post-Attn SConv4
    mul_sigmoid_bf16_kernel<<<(RT_Q_DIM + 255) / 256, 256, 0, rt->stream>>>(rt->d_attn_out, rt->d_gate_attn, RT_Q_DIM);
    launch_dense_gemm_bf16(rt->d_attn_out, L.wo, rt->d_wo_out, 1, RT_HIDDEN, RT_Q_DIM, 1, rt->stream);
    if (ls && ls->loaded) {
        apply_lora_if_active(rt, active_slot, rt->d_attn_out, rt->d_wo_out, ls->attn_a[phys][4], ls->attn_b[phys][4], ls->attn_scale, RT_Q_DIM, RT_HIDDEN, ls->attn_rank);
    }
    const float inv_s5 = 1.0f / sqrtf(5.0f);
    sconv4_decode_step_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_wo_out, L.attn_sconv, nullptr, st_visit + (2 * RT_KV_DIM) * 3, rt->d_wo_conv, RT_HIDDEN, 1, inv_s5);

    // 10. AttnRes block boundary or in-place residual add (R10-A: zero D2D copy!)
    if (phys % 6 == 0) {
        rms_norm_f32_to_f32_kernel<<<1, 256, 0, rt->stream>>>(
            cur_in, blocks_p + (size_t)num_blocks * RT_HIDDEN, RT_HIDDEN);
        num_blocks++;
        residual_add_bf16_to_f32_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
            cur_in, rt->d_wo_conv, cur_out, 0, RT_HIDDEN);
    } else {
        residual_add_bf16_to_f32_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
            cur_out, rt->d_wo_conv, cur_out, 1, RT_HIDDEN);
    }

    // 11. MoE FFN (in-place residual add -> zero D2D copy!)
    depth_mix_decode_kernel<<<1, 256, 0, rt->stream>>>(
        blocks_p, cur_out, rt->attn_res_mlp_q[phys], rt->d_mixed,
        num_blocks, 1, RT_HIDDEN);
    float* ffn_in_f32 = rt->d_mixed;
    if (pass_idx > 0) {
        run_loop_control(rt, phys, 3, active_slot, rt->d_mixed, rt->d_msgs + 3 * RT_HIDDEN, rt->d_mixed + RT_HIDDEN);
        ffn_in_f32 = rt->d_mixed + RT_HIDDEN;
    }
    rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(ffn_in_f32, L.mlp_norm, rt->d_norm_q, RT_HIDDEN);

    moe_router_logits_fast_kernel<<<32, 128, 0, rt->stream>>>(
        rt->d_norm_q, L.mlp_gate_w, L.mlp_gate_bias, rt->d_router_sig, rt->d_router_sel);
    moe_router_select_top8_kernel<<<1, 1, 0, rt->stream>>>(
        rt->d_router_sig, rt->d_router_sel, rt->d_top8_ids, rt->d_top8_w);

    if (rt->sector_scratch && 1 >= rt->sector_min_m && 1 <= rt->sector_max_m &&
        (L.is_mxfp8 ? L.sector.has_mxfp8 : L.sector.has_nvfp4)) {
        sector_launch_layer(
            rt->sector_scratch, L.sector, L.is_mxfp8, rt->sector_skip, rt->sector_det,
            rt->d_norm_q, rt->d_top8_ids, rt->d_top8_w,
            rt->d_moe_out, 1, rt->stream);
    } else if (L.is_mxfp8) {
        inkling_cuda_mxfp8_moe_layer(
            rt->d_norm_q, rt->d_top8_ids, rt->d_top8_w,
            L.w13_fp4, L.mx13, L.w2_fp4, L.mx2,
            rt->d_moe_out, 1, rt->stream);
    } else {
        if (L.has_pal4) {
            const int w13t = L.w13_pal4.d_nibbles_t ? 1 : 0;
            const int w2t = L.w2_pal4.d_nibbles_t ? 1 : 0;
            inkling_cuda_nvfp4_moe_layer_pal4_wt(
                rt->d_norm_q, rt->d_top8_ids, rt->d_top8_w,
                L.w13_fp4, L.w13_pal4.d_pal, w13t ? L.w13_pal4.d_nibbles_t : L.w13_pal4.d_nibbles,
                L.w13_pal4.d_row_esc_off, L.w13_pal4.d_esc_pairs, L.w13_amax, L.w13_outer_denom,
                L.w2_fp4, L.w2_pal4.d_pal, w2t ? L.w2_pal4.d_nibbles_t : L.w2_pal4.d_nibbles,
                L.w2_pal4.d_row_esc_off, L.w2_pal4.d_esc_pairs, L.w2_amax, L.w2_outer_denom,
                rt->d_moe_out, 1, w13t, w2t, rt->stream);
        } else {
            inkling_cuda_nvfp4_moe_layer(
                rt->d_norm_q, rt->d_top8_ids, rt->d_top8_w,
                L.w13_fp4, L.w13_scale, L.w13_amax, L.w13_outer_denom,
                L.w2_fp4, L.w2_scale, L.w2_amax, L.w2_outer_denom,
                rt->d_moe_out, 1, 2, rt->stream);
        }
    }

    sconv4_decode_step_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_moe_out, L.mlp_sconv, nullptr, st_visit + (2 * RT_KV_DIM + RT_HIDDEN) * 3, rt->d_moe_conv, RT_HIDDEN, 1, inv_s5);

    residual_add_bf16_to_f32_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        cur_out, rt->d_moe_conv, cur_out, 1, RT_HIDDEN);
}

} // namespace inkling

using namespace inkling;

extern "C" void* inkling_runtime_create_multi_ex(int max_global_pages, int max_lora_slots, int max_seqs, int use_pico12, int use_kv12s) {
    if (max_seqs < 1) max_seqs = 1;
    if (max_seqs > 16) max_seqs = 16;
    if (max_lora_slots < 1) max_lora_slots = 1;
    // Value-initialize: cleanly zeroes all POD fields AND properly constructs std::map graph_cache!
    auto* rt = new InklingRuntimeHandle{};
    cudaStreamCreate(&rt->stream);
    cublasCreate(&rt->cublas);
    cublasSetStream(rt->cublas, rt->stream);
    cublasSetMathMode(rt->cublas, CUBLAS_DEFAULT_MATH);
    if (cublasLtCreate(&rt->cublas_lt) != CUBLAS_STATUS_SUCCESS) {
        rt->cublas_lt = nullptr;
    }
    {
        constexpr size_t kWsBytes = 32ULL * 1024 * 1024;
        if (cudaMalloc(&rt->d_cublas_ws, kWsBytes) == cudaSuccess) {
            if (cublasSetWorkspace(rt->cublas, rt->d_cublas_ws, kWsBytes) != CUBLAS_STATUS_SUCCESS) {
                cudaFree(rt->d_cublas_ws);
                rt->d_cublas_ws = nullptr;
                rt->cublas_ws_bytes = 0;
            } else {
                rt->cublas_ws_bytes = kWsBytes;
            }
        } else {
            cudaGetLastError();
            rt->d_cublas_ws = nullptr;
            rt->cublas_ws_bytes = 0;
        }
    }
    rt->pf_scratch = nullptr;
    rt->max_global_pages = max_global_pages;
    rt->max_lora_slots = max_lora_slots;
    rt->max_seqs = max_seqs;
    rt->use_pico12 = (use_pico12 != 0) ? 1 : 0;
    rt->use_kv12s = (use_kv12s != 0) ? 1 : 0;
    rt->inplace_merged_slot = -1;
    rt->lora_slots = new LoraSlotGpu[max_lora_slots]();

    // Phase B: Allocate zero-initialized heterogeneous LoRA device pointer/scale/rank tables
    for (int l = 0; l < 24; ++l) {
        for (int p = 0; p < 5; ++p) {
            rt->d_attn_a_tbl[l][p] = static_cast<void**>(gpu_alloc_copy(nullptr, (size_t)max_lora_slots * sizeof(void*), rt->stream));
            rt->d_attn_b_tbl[l][p] = static_cast<void**>(gpu_alloc_copy(nullptr, (size_t)max_lora_slots * sizeof(void*), rt->stream));
        }
    }
    for (int i = 0; i < 12; ++i) {
        for (int c = 0; c < 4; ++c) {
            for (int p = 0; p < 3; ++p) {
                rt->d_ctrl_a_tbl[i][c][p] = static_cast<void**>(gpu_alloc_copy(nullptr, (size_t)max_lora_slots * sizeof(void*), rt->stream));
                rt->d_ctrl_b_tbl[i][c][p] = static_cast<void**>(gpu_alloc_copy(nullptr, (size_t)max_lora_slots * sizeof(void*), rt->stream));
            }
        }
    }
    rt->d_lora_attn_scales = static_cast<float*>(gpu_alloc_copy(nullptr, (size_t)max_lora_slots * sizeof(float), rt->stream));
    rt->d_lora_ctrl_scales = static_cast<float*>(gpu_alloc_copy(nullptr, (size_t)max_lora_slots * sizeof(float), rt->stream));
    rt->d_lora_attn_ranks = static_cast<int32_t*>(gpu_alloc_copy(nullptr, (size_t)max_lora_slots * sizeof(int32_t), rt->stream));
    rt->d_lora_ctrl_ranks = static_cast<int32_t*>(gpu_alloc_copy(nullptr, (size_t)max_lora_slots * sizeof(int32_t), rt->stream));

    // Allocate KV & SConv pools (BF16 or compact 1/32-spill KV12S matching budget.rs 26,832 B/tok!)
    size_t total_heads = (size_t)max_global_pages * RT_PAGE_SIZE * RT_KV_HEADS;
    size_t spill_slots = total_heads / 32;
    if (spill_slots < 256) spill_slots = 256;
    if (rt->use_kv12s) {
        if (const char* cap_env = getenv("INKLING_TEST_KV12S_SPILL_CAP")) {
            long parsed = strtol(cap_env, nullptr, 10);
            if (parsed >= 1 && static_cast<size_t>(parsed) < spill_slots) {
                spill_slots = static_cast<size_t>(parsed);
                fprintf(stderr, "[KV12S] TEST OVERRIDE: clamping spill pool to %zu slots (INKLING_TEST_KV12S_SPILL_CAP)\n", spill_slots);
            }
        }
    }
    rt->max_kv12_spill_slots = static_cast<int>(spill_slots);
    size_t kv_visit_bytes = (size_t)max_global_pages * RT_PAGE_SIZE * RT_KV_DIM * sizeof(__nv_bfloat16);
    for (int g = 0; g < RT_GLOBAL_VISITS; ++g) {
        if (rt->use_kv12s) {
            cudaMalloc(&rt->global_k_kv12[g], total_heads * sizeof(Kv12sHead));
            cudaMalloc(&rt->global_k_kv12_spill[g], spill_slots * sizeof(Kv12sSpill));
            rt->global_k_kv12_spill_cnt[g] = static_cast<int32_t*>(gpu_alloc_copy(nullptr, sizeof(int32_t), rt->stream));
            rt->global_k_kv12_spill_cnt_snap[g] = static_cast<int32_t*>(gpu_alloc_copy(nullptr, sizeof(int32_t), rt->stream));
            rt->global_k_kv12_spill_ovf[g] = static_cast<int32_t*>(gpu_alloc_copy(nullptr, sizeof(int32_t), rt->stream));
            cudaMalloc(&rt->global_v_kv12[g], total_heads * sizeof(Kv12sHead));
            cudaMalloc(&rt->global_v_kv12_spill[g], spill_slots * sizeof(Kv12sSpill));
            rt->global_v_kv12_spill_cnt[g] = static_cast<int32_t*>(gpu_alloc_copy(nullptr, sizeof(int32_t), rt->stream));
            rt->global_v_kv12_spill_cnt_snap[g] = static_cast<int32_t*>(gpu_alloc_copy(nullptr, sizeof(int32_t), rt->stream));
            rt->global_v_kv12_spill_ovf[g] = static_cast<int32_t*>(gpu_alloc_copy(nullptr, sizeof(int32_t), rt->stream));
        } else {
            cudaMalloc(&rt->global_k_pages[g], kv_visit_bytes);
            cudaMalloc(&rt->global_v_pages[g], kv_visit_bytes);
        }
    }
    rt->d_kv12_any_ovf = static_cast<int32_t*>(gpu_alloc_copy(nullptr, sizeof(int32_t), rt->stream));
    rt->h_kv12_any_ovf = nullptr;
    if (cudaMallocHost(&rt->h_kv12_any_ovf, sizeof(int32_t)) == cudaSuccess && rt->h_kv12_any_ovf) {
        *rt->h_kv12_any_ovf = 0;
    }
    if (rt->use_kv12s && (!rt->d_kv12_any_ovf || !rt->h_kv12_any_ovf)) {
        fprintf(stderr, "[KV12S] FATAL: failed to allocate sticky overflow flag/mirror\n");
        cudaStreamSynchronize(rt->stream);
        inkling_runtime_destroy(rt);
        return nullptr;
    }
    std::vector<int32_t> h_bt(max_global_pages);
    for (int i = 0; i < max_global_pages; ++i) h_bt[i] = i;
    rt->d_block_table = static_cast<int32_t*>(gpu_alloc_copy(h_bt.data(), max_global_pages * sizeof(int32_t), rt->stream));
    rt->d_seq_block_tables = static_cast<int32_t*>(gpu_alloc_copy(nullptr, (size_t)max_seqs * max_global_pages * sizeof(int32_t), rt->stream));
    rt->h_seq_block_tables.assign((size_t)max_seqs * max_global_pages, -1);
    for (int i = 0; i < max_global_pages; ++i) rt->h_seq_block_tables[i] = i;
    cudaMemcpyAsync(rt->d_seq_block_tables, h_bt.data(),
        (size_t)max_global_pages * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
    if (cudaMallocHost(&rt->h_ms_meta, sizeof(MsMeta)) != cudaSuccess ||
        cudaMalloc(&rt->d_ms_meta, sizeof(MsMeta)) != cudaSuccess ||
        !rt->h_ms_meta || !rt->d_ms_meta ||
        (reinterpret_cast<uintptr_t>(rt->h_ms_meta) & 63u) ||
        (reinterpret_cast<uintptr_t>(rt->d_ms_meta) & 63u)) {
        inkling_runtime_destroy(rt);
        return nullptr;
    }
    ::new (static_cast<void*>(rt->h_ms_meta)) MsMeta{};
    rt->ms_meta_pending = false;
    {
        auto* meta_bytes = reinterpret_cast<unsigned char*>(rt->d_ms_meta);
        auto meta_view = [meta_bytes](size_t off) {
            return reinterpret_cast<int32_t*>(meta_bytes + off);
        };
        rt->d_ms_seq_slots   = meta_view(offsetof(MsMeta, slots));
        rt->d_ms_seq_pos     = meta_view(offsetof(MsMeta, pos));
        rt->d_ms_token_slots = meta_view(offsetof(MsMeta, adapters));
        rt->d_ms_b_seq_slots = meta_view(offsetof(MsMeta, seq));
        rt->d_ms_b_seg_start = meta_view(offsetof(MsMeta, start));
        rt->d_ms_b_seg_len   = meta_view(offsetof(MsMeta, len));
        rt->d_ms_b_pos_base  = meta_view(offsetof(MsMeta, base));
    }
    rt->d_ms_b_accepted = static_cast<int32_t*>(gpu_alloc_copy(nullptr, 16 * sizeof(int32_t), rt->stream));
    rt->d_swa_k_ptrs = nullptr;
    rt->d_swa_v_ptrs = nullptr;
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_NONE;
    rt->last_ms_spec_valid = false;
    rt->last_ms_spec_B = 0;
    rt->last_ms_spec_T = 0;

    size_t swa_bytes = (size_t)max_seqs * RT_SWA_RING * RT_KV_DIM * sizeof(__nv_bfloat16);
    for (int l = 0; l < RT_LOCAL_VISITS; ++l) {
        cudaMalloc(&rt->swa_k_ring[l], swa_bytes);
        cudaMalloc(&rt->swa_v_ring[l], swa_bytes);
    }
    for (int v = 0; v < RT_VISITS; ++v) {
        rt->sconv_state[v] = static_cast<float*>(gpu_alloc_copy(nullptr, (size_t)max_seqs * RT_SCONV_CH * 3 * sizeof(float), rt->stream));
    }

    // Scratchpads
    cudaMalloc(&rt->d_cur, RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_prelude, RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_blocks, 8 * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_prelude_blk, 2 * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_bank, 4 * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_bank_out, RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_msgs, 4 * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_mixed, 3 * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_inp_sa, RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_ffn_inp, RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_norm_q, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_norm_k, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_norm_v, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_q, RT_Q_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_k, RT_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_v, RT_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_k_conv, RT_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_v_conv, RT_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_r, RT_REL_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_gate_attn, RT_Q_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_sinks, RT_Q_HEADS * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_dyn_bf16, 32 * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_dyn_f32, 32 * sizeof(float));
    cudaMalloc(&rt->d_rel_bias, RT_Q_HEADS * 1025 * sizeof(float));
    cudaMalloc(&rt->d_attn_out, RT_Q_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_wo_out, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_wo_conv, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_ctrl_in, 2 * RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_ctrl_mid, 64 * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_ctrl_f, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_ctrl_g, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_moe_out, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_moe_conv, RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_top8_ids, RT_TOP_K * sizeof(int32_t));
    cudaMalloc(&rt->d_top8_w, RT_TOP_K * sizeof(float));
    cudaMalloc(&rt->d_router_sig, RT_NUM_EXPERTS * sizeof(float));
    cudaMalloc(&rt->d_router_sel, RT_NUM_EXPERTS * sizeof(float));
    cudaMalloc(&rt->d_lora_mid, 64 * sizeof(float));
    cudaMalloc(&rt->d_argmax_vals, 128 * sizeof(float));
    cudaMalloc(&rt->d_argmax_ids, 128 * sizeof(int32_t));
    cudaMalloc(&rt->d_argmax_out, sizeof(int32_t));
    cudaMalloc(&rt->d_partial_out, 24 * 64 * 128 * sizeof(float));
    cudaMalloc(&rt->d_partial_m, 24 * 64 * sizeof(float));
    cudaMalloc(&rt->d_partial_l, 24 * 64 * sizeof(float));
    cudaMalloc(&rt->d_logits, RT_VOCAB_UNPADDED * sizeof(float));
    cudaMalloc(&rt->d_a_ptrs, 8 * sizeof(void*));
    cudaMalloc(&rt->d_b_ptrs, 8 * sizeof(void*));
    cudaMalloc(&rt->d_scales, 8 * sizeof(float));
    cudaMalloc(&rt->d_token_slot, 8 * sizeof(int32_t));

    // R15 Batched M<=16 scratchpads
    constexpr int BM = InklingRuntimeHandle::MAX_BM;
    cudaMalloc(&rt->d_b_toks, BM * sizeof(int32_t));
    cudaMalloc(&rt->d_b_pos_base, sizeof(int32_t));
    cudaMalloc(&rt->d_b_cur, BM * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_b_prelude, BM * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_b_blocks, 8 * BM * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_b_prelude_blk, 2 * BM * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_b_bank, 4 * BM * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_b_bank_out, BM * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_b_msgs, 4 * BM * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_b_mixed, 3 * BM * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_b_inp_sa, BM * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_b_ffn_inp, BM * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_b_norm_q, BM * RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_norm_k, BM * RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_norm_v, BM * RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_q, BM * RT_Q_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_k, BM * RT_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_v, BM * RT_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_k_conv, BM * RT_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_v_conv, BM * RT_KV_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_r, BM * RT_REL_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_gate, BM * RT_Q_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_sinks, BM * RT_Q_HEADS * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_dyn_bf16, BM * 32 * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_dyn_f32, BM * 32 * sizeof(float));
    cudaMalloc(&rt->d_b_rel_bias, BM * RT_Q_HEADS * 1025 * sizeof(float));
    cudaMalloc(&rt->d_b_attn_out, BM * RT_Q_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_wo_out, BM * RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_wo_conv, BM * RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_ctrl_in, (size_t)3 * BM * 2 * RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_ctrl_mid, (size_t)3 * BM * 64 * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_ctrl_out, (size_t)3 * BM * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_b_ctrl_f, BM * RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_ctrl_g, BM * RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_moe_out, BM * RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_moe_conv, BM * RT_HIDDEN * sizeof(__nv_bfloat16));
    cudaMalloc(&rt->d_b_top8_ids, BM * RT_TOP_K * sizeof(int32_t));
    cudaMalloc(&rt->d_b_top8_w, BM * RT_TOP_K * sizeof(float));
    cudaMalloc(&rt->d_b_router_sig, BM * RT_NUM_EXPERTS * sizeof(float));
    cudaMalloc(&rt->d_b_router_sel, BM * RT_NUM_EXPERTS * sizeof(float));
    cudaMalloc(&rt->d_b_lora_mid, BM * 4 * 64 * sizeof(float)); // Phase D: 4x for fused QKV+Gate hetero SGMV
    cudaMalloc(&rt->d_b_partial_out, (size_t)BM * 24 * 64 * 128 * sizeof(float));
    cudaMalloc(&rt->d_b_partial_m, (size_t)BM * 24 * 64 * sizeof(float));
    cudaMalloc(&rt->d_b_partial_l, (size_t)BM * 24 * 64 * sizeof(float));
    cudaMalloc(&rt->d_b_argmax_vals, BM * 128 * sizeof(float));
    cudaMalloc(&rt->d_b_argmax_ids, BM * 128 * sizeof(int32_t));
    cudaMalloc(&rt->d_b_cert_xnorm, BM * sizeof(float));
    cudaMalloc(&rt->d_b_cert_blk_lb, BM * 192 * sizeof(float));
    // Logits double as temporary uint2 ranges during score-table initialization.
    static_assert((size_t)BM * RT_VOCAB_UNPADDED * sizeof(float) >= CERT_SCORE_BINS * sizeof(uint2));
    if (cudaMalloc(&rt->d_b_logits, (size_t)BM * RT_VOCAB_UNPADDED * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&rt->d_b_argmax_out, BM * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&rt->d_b_cert_max_lb, (CERT_LB_WORDS + CERT_SCORE_BINS) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&rt->d_b_cert_cands, BM * 2048 * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&rt->d_b_cert_cnt, BM * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&rt->d_b_cert_part_v, BM * 48 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&rt->d_b_cert_part_id, BM * 48 * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&rt->d_b_cert_done_cnt, BM * sizeof(int32_t)) != cudaSuccess) {
        fprintf(stderr, "[CERT-LM] Failed to allocate required head scratch\n");
        inkling_runtime_destroy(rt);
        return nullptr;
    }
    for (int v = 0; v < RT_VISITS; ++v) {
        cudaMalloc(&rt->d_sconv_hist[v], (size_t)BM * RT_SCONV_CH * 3 * sizeof(float));
    }
    rt->d_sconv_state_ptrs = static_cast<float**>(gpu_alloc_copy(rt->sconv_state, RT_VISITS * sizeof(float*), rt->stream));
    rt->d_sconv_hist_ptrs = static_cast<float**>(gpu_alloc_copy(rt->d_sconv_hist, RT_VISITS * sizeof(float*), rt->stream));
    // 0-ULP Exact Prefix-Cache Checkpoints (2 contiguous slots for SConv4 + KV12S spill counters)
    constexpr size_t kSconvCkptElems = (size_t)RT_VISITS * RT_SCONV_CH * 3;
    cudaError_t sconv_ckpt_err = cudaMalloc(
        &rt->d_sconv_ckpt_buf,
        (size_t)InklingRuntimeHandle::RT_NUM_PREFIX_CKPTS * kSconvCkptElems * sizeof(float));
    if (sconv_ckpt_err != cudaSuccess || !rt->d_sconv_ckpt_buf) {
        fprintf(stderr, "[ERROR] Failed to allocate SConv prefix checkpoint buffer: %s\n", cudaGetErrorString(sconv_ckpt_err));
        rt->d_sconv_ckpt_buf = nullptr;
        for (int s = 0; s < InklingRuntimeHandle::RT_NUM_PREFIX_CKPTS; ++s) {
            rt->d_sconv_ckpt[s] = nullptr;
        }
        inkling_runtime_destroy(rt);
        return nullptr;
    }
    for (int s = 0; s < InklingRuntimeHandle::RT_NUM_PREFIX_CKPTS; ++s) {
        rt->d_sconv_ckpt[s] = rt->d_sconv_ckpt_buf + (size_t)s * kSconvCkptElems;
    }
    constexpr int kSpillCntPerCkpt = RT_GLOBAL_VISITS * 2;
    rt->d_kv12s_spill_ckpt_buf = static_cast<int32_t*>(gpu_alloc_copy(
        nullptr, (size_t)InklingRuntimeHandle::RT_NUM_PREFIX_CKPTS * kSpillCntPerCkpt * sizeof(int32_t), rt->stream));
    if (rt->use_kv12s && !rt->d_kv12s_spill_ckpt_buf) {
        fprintf(stderr, "[ERROR] Failed to allocate KV12S spill checkpoint buffer\n");
        for (int s = 0; s < InklingRuntimeHandle::RT_NUM_PREFIX_CKPTS; ++s) {
            rt->d_kv12s_spill_ckpt[s] = nullptr;
        }
        inkling_runtime_destroy(rt);
        return nullptr;
    }
    for (int s = 0; s < InklingRuntimeHandle::RT_NUM_PREFIX_CKPTS; ++s) {
        rt->d_kv12s_spill_ckpt[s] = rt->d_kv12s_spill_ckpt_buf
            ? (rt->d_kv12s_spill_ckpt_buf + (size_t)s * kSpillCntPerCkpt)
            : nullptr;
    }
    cudaMalloc(&rt->d_t_feats, (size_t)4 * BM * RT_HIDDEN * sizeof(float));
    cudaMalloc(&rt->d_t_feats_compact, (size_t)4 * BM * RT_HIDDEN * sizeof(float));
    // R16-A: Enable ScalePal4 by default (disable via INKLING_DISABLE_SCALEPAL4=1 for A/B).
    {
        const char* dis_pal4 = getenv("INKLING_DISABLE_SCALEPAL4");
        rt->use_scalepal4 = (dis_pal4 && dis_pal4[0] == '1' && dis_pal4[1] == '\0') ? 0 : 1;
    }
    // R16-B / R17-B: Allocate 3.0 MiB DDTree staging KV buffers + 64 B device TreeVerifyMeta for CUDA Graphs.
    for (int v = 0; v < RT_VISITS; ++v) {
        cudaMalloc(&rt->d_tree_k_stage[v], (size_t)BM * RT_KV_DIM * sizeof(__nv_bfloat16));
        cudaMalloc(&rt->d_tree_v_stage[v], (size_t)BM * RT_KV_DIM * sizeof(__nv_bfloat16));
    }
    // R222: Local-visit staging pointer tables for 1-launch accepted-only SWA-40 commit
    {
        __nv_bfloat16* h_tk_local[RT_LOCAL_VISITS];
        __nv_bfloat16* h_tv_local[RT_LOCAL_VISITS];
        for (int v = 0; v < RT_VISITS; ++v) {
            if ((v % 6) == 5) continue;
            int l_slot = (v / 6) * 5 + (v % 6);
            h_tk_local[l_slot] = rt->d_tree_k_stage[v];
            h_tv_local[l_slot] = rt->d_tree_v_stage[v];
        }
        rt->d_tree_k_local_ptrs = static_cast<__nv_bfloat16**>(
            gpu_alloc_copy(h_tk_local, RT_LOCAL_VISITS * sizeof(__nv_bfloat16*), rt->stream));
        rt->d_tree_v_local_ptrs = static_cast<__nv_bfloat16**>(
            gpu_alloc_copy(h_tv_local, RT_LOCAL_VISITS * sizeof(__nv_bfloat16*), rt->stream));
        rt->d_swa_k_ptrs = static_cast<__nv_bfloat16**>(
            gpu_alloc_copy(rt->swa_k_ring, RT_LOCAL_VISITS * sizeof(__nv_bfloat16*), rt->stream));
        rt->d_swa_v_ptrs = static_cast<__nv_bfloat16**>(
            gpu_alloc_copy(rt->swa_v_ring, RT_LOCAL_VISITS * sizeof(__nv_bfloat16*), rt->stream));
    }
    cudaMalloc(&rt->d_tree_meta, sizeof(inkling::TreeVerifyMeta));
    cudaMemsetAsync(rt->d_tree_meta, 0, sizeof(inkling::TreeVerifyMeta), rt->stream);
    rt->dflash = nullptr;
    rt->last_batch_M = 0;
    rt->last_tree_M = 0;
    rt->last_tree_pos_base = -1;
    memset(rt->last_tree_parent, -1, sizeof(rt->last_tree_parent));
    rt->last_pos_base = 0;

    // R18: Disabled 12 MiB L2 persistence pinning on d_b_partial_out (only 0.56 MiB used at M=8, splits=6).
    // Leaves all 24 MiB of GB10 L2 available to core=[6,18) weights & activations.
    rt->l2_persist_win_bytes = 0;

    // R213b: Pre-allocate CUDA-Graph-safe Grouped TC MoE scratch (M <= 256).
    // Default INKLING_TC_MOE_MIN_M=48 (NVFP4 FP16-MMA + MXFP8 BF16-MMA FP32-slots, 4/4 diff=None!).
    rt->tc_moe_scratch = inkling::tc_moe_small_scratch_create();
    rt->sector_scratch = nullptr;
    rt->sector_min_m = 1;
    rt->sector_max_m = inkling::kSectorMaxM;
    rt->sector_skip = inkling::sector_env_skip_enabled();
    rt->sector_det = inkling::sector_env_deterministic_enabled();
    rt->sector_mxfp8 = inkling::sector_env_mxfp8_enabled();
    if (inkling::sector_env_enabled()) {
        rt->sector_min_m = inkling::sector_env_int_clamped("INKLING_MOE_SECTOR_MIN_M", 1, 1, inkling::kSectorMaxM);
        rt->sector_max_m = inkling::sector_env_int_clamped("INKLING_MOE_SECTOR_MAX_M", inkling::kSectorMaxM, rt->sector_min_m, inkling::kSectorMaxM);
        rt->sector_scratch = inkling::sector_scratch_create(rt->stream);
        if (rt->sector_scratch) {
            fprintf(stderr, "[SECTOR-TR32] enabled (min_m=%d, max_m=%d, skip=%d, det=%d, mxfp8=%d)\n",
                    rt->sector_min_m, rt->sector_max_m, rt->sector_skip ? 1 : 0,
                    rt->sector_det ? 1 : 0, rt->sector_mxfp8 ? 1 : 0);
        } else {
            fprintf(stderr, "[WARN] INKLING_MOE_SECTOR_TR32=1 scratch alloc failed; falling back to r257 MoE\n");
        }
    }
    {
        const char* env = getenv("INKLING_TC_MOE_MIN_M");
        int min_m = 48;
        if (env && env[0]) {
            char* end = nullptr;
            long v = strtol(env, &end, 10);
            if (end != env && *end == '\0' && v >= 1 && v <= 256) {
                min_m = static_cast<int>(v);
            }
        }
        rt->tc_moe_min_m = min_m;
    }
    {
        const char* env = getenv("INKLING_TC_MOE_MXFP8");
        rt->tc_moe_mxfp8 = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
    }
    {
        const char* env = getenv("INKLING_CUBLAS_DENSE_MIN_M");
        int min_m = (env && env[0]) ? atoi(env) : 64;
        if (min_m < 1) min_m = 1;
        rt->cublas_dense_min_m = min_m;
    }

    cudaStreamSynchronize(rt->stream);
    return rt;
}

extern "C" void* inkling_runtime_create_ex(int max_global_pages, int max_lora_slots, int use_pico12, int use_kv12s) {
    return inkling_runtime_create_multi_ex(max_global_pages, max_lora_slots, 1, use_pico12, use_kv12s);
}

extern "C" void* inkling_runtime_create(int max_global_pages, int max_lora_slots) {
    return inkling_runtime_create_multi_ex(max_global_pages, max_lora_slots, 1, 1, 0);
}

extern "C" int inkling_runtime_reset_kv(void* handle) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_NONE;
    rt->last_ms_spec_valid = false;
    rt->last_tree_M = 0;
    rt->last_tree_pos_base = -1;
    rt->h_seq_block_tables.assign((size_t)rt->max_seqs * rt->max_global_pages, -1);
    for (int i = 0; i < rt->max_global_pages; ++i) rt->h_seq_block_tables[i] = i;
    if (rt->d_seq_block_tables) {
        cudaError_t bt_err = cudaMemcpyAsync(
            rt->d_seq_block_tables, rt->h_seq_block_tables.data(),
            rt->h_seq_block_tables.size() * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
        if (bt_err != cudaSuccess) return static_cast<int>(bt_err);
    }
    for (int v = 0; v < RT_VISITS; ++v) {
        cudaError_t me = cudaMemsetAsync(rt->sconv_state[v], 0, (size_t)rt->max_seqs * RT_SCONV_CH * 3 * sizeof(float), rt->stream);
        if (me != cudaSuccess) return static_cast<int>(me);
    }
    if (rt->use_kv12s) {
        for (int g = 0; g < RT_GLOBAL_VISITS; ++g) {
            cudaError_t me;
            me = cudaMemsetAsync(rt->global_k_kv12_spill_cnt[g], 0, sizeof(int32_t), rt->stream);
            if (me != cudaSuccess) return static_cast<int>(me);
            me = cudaMemsetAsync(rt->global_k_kv12_spill_cnt_snap[g], 0, sizeof(int32_t), rt->stream);
            if (me != cudaSuccess) return static_cast<int>(me);
            me = cudaMemsetAsync(rt->global_k_kv12_spill_ovf[g], 0, sizeof(int32_t), rt->stream);
            if (me != cudaSuccess) return static_cast<int>(me);
            me = cudaMemsetAsync(rt->global_v_kv12_spill_cnt[g], 0, sizeof(int32_t), rt->stream);
            if (me != cudaSuccess) return static_cast<int>(me);
            me = cudaMemsetAsync(rt->global_v_kv12_spill_cnt_snap[g], 0, sizeof(int32_t), rt->stream);
            if (me != cudaSuccess) return static_cast<int>(me);
            me = cudaMemsetAsync(rt->global_v_kv12_spill_ovf[g], 0, sizeof(int32_t), rt->stream);
            if (me != cudaSuccess) return static_cast<int>(me);
        }
    }
    if (rt->d_kv12_any_ovf) {
        cudaError_t me = cudaMemsetAsync(rt->d_kv12_any_ovf, 0, sizeof(int32_t), rt->stream);
        if (me != cudaSuccess) return static_cast<int>(me);
    }
    if (rt->h_kv12_any_ovf) {
        *rt->h_kv12_any_ovf = 0;
    }
    cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
    return (sync_err == cudaSuccess) ? 0 : static_cast<int>(sync_err);
}

extern "C" int inkling_runtime_reset_seq_state(void* handle, int seq_slot) {
    if (!handle) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (seq_slot < 0 || seq_slot >= rt->max_seqs) return -1;
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_NONE;
    rt->last_ms_spec_valid = false;
    rt->last_tree_M = 0;
    rt->last_tree_pos_base = -1;
    size_t st_stride = (size_t)RT_SCONV_CH * 3;
    for (int v = 0; v < RT_VISITS; ++v) {
        cudaError_t me = cudaMemsetAsync(rt->sconv_state[v] + (size_t)seq_slot * st_stride, 0, st_stride * sizeof(float), rt->stream);
        if (me != cudaSuccess) return static_cast<int>(me);
    }
    cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
    return (sync_err == cudaSuccess) ? 0 : static_cast<int>(sync_err);
}

extern "C" int inkling_runtime_set_seq_block_table(void* handle, int seq_slot, const int32_t* pages_host, int num_pages) {
    if (!handle || (!pages_host && num_pages > 0)) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (seq_slot < 0 || seq_slot >= rt->max_seqs) return -1;
    if (num_pages < 0 || num_pages > rt->max_global_pages) return -2;
    int32_t* dst_bt = rt->h_seq_block_tables.data() + (size_t)seq_slot * rt->max_global_pages;
    if (num_pages > 0) {
        for (int i = 0; i < num_pages; ++i) {
            if (pages_host[i] < 0 || pages_host[i] >= rt->max_global_pages) return -2;
        }
        cudaError_t err = cudaMemcpyAsync(
            rt->d_seq_block_tables + (size_t)seq_slot * rt->max_global_pages,
            pages_host,
            (size_t)num_pages * sizeof(int32_t),
            cudaMemcpyHostToDevice,
            rt->stream);
        if (err != cudaSuccess) return static_cast<int>(err);
        memcpy(dst_bt, pages_host, (size_t)num_pages * sizeof(int32_t));
        std::fill(dst_bt + num_pages, dst_bt + rt->max_global_pages, -1);
    } else {
        std::fill(dst_bt, dst_bt + rt->max_global_pages, -1);
    }
    return 0;
}

extern "C" int inkling_runtime_check_kv12s_overflow(void* handle) {
    if (!handle) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->use_kv12s) return 0;
    if (!rt->d_kv12_any_ovf || !rt->h_kv12_any_ovf) return -20;
    cudaError_t cpy_err = cudaMemcpyAsync(rt->h_kv12_any_ovf, rt->d_kv12_any_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
    if (cpy_err != cudaSuccess) return static_cast<int>(cpy_err);
    cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
    if (sync_err != cudaSuccess) return static_cast<int>(sync_err);
    if (*rt->h_kv12_any_ovf != 0) return -20;
    return 0;
}

extern "C" int inkling_runtime_kv12s_spill_stats(
    void* handle,
    int32_t* out_max_cnt,
    int32_t* out_max_slots,
    int32_t* out_ovf_sum
) {
    if (!handle) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    int32_t max_cnt = 0;
    int32_t max_slots = 0;
    int32_t ovf_sum = 0;
    if (rt->use_kv12s) {
        max_slots = rt->max_kv12_spill_slots;
        cudaStreamSynchronize(rt->stream);
        for (int g = 0; g < RT_GLOBAL_VISITS; ++g) {
            int32_t kc = 0, ko = 0, vc = 0, vo = 0;
            cudaMemcpy(&kc, rt->global_k_kv12_spill_cnt[g], sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&ko, rt->global_k_kv12_spill_ovf[g], sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&vc, rt->global_v_kv12_spill_cnt[g], sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&vo, rt->global_v_kv12_spill_ovf[g], sizeof(int32_t), cudaMemcpyDeviceToHost);
            if (kc > max_cnt) max_cnt = kc;
            if (vc > max_cnt) max_cnt = vc;
            ovf_sum += (ko != 0 ? 1 : 0) + (vo != 0 ? 1 : 0);
        }
        if (rt->d_kv12_any_ovf) {
            int32_t any_ovf = 0;
            cudaMemcpy(&any_ovf, rt->d_kv12_any_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost);
            if (any_ovf != 0 && ovf_sum == 0) ovf_sum = 1;
        }
    }
    if (out_max_cnt) *out_max_cnt = max_cnt;
    if (out_max_slots) *out_max_slots = max_slots;
    if (out_ovf_sum) *out_ovf_sum = ovf_sum;
    return 0;
}

namespace inkling {

// 1-launch coalesced save/restore between sconv_state[48] and contiguous prefix checkpoint slot.
// Because our SWA ring has 2048 physical slots with logical window 1024, as long as
// (max_written_pos - ckpt_pos) <= 1024 every target SWA/global/KV12S slot in the prefix is untouched.
__global__ void copy_sconv_all48_ckpt_kernel(
    float* const* __restrict__ state_ptrs, // [48] -> [RT_SCONV_CH * 3]
    float* __restrict__ ckpt_buf,          // [48 * RT_SCONV_CH * 3]
    int save_to_ckpt                       // 1: state -> ckpt, 0: ckpt -> state
) {
    constexpr int elems_per_visit = RT_SCONV_CH * 3;
    int v = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= RT_VISITS || idx >= elems_per_visit) return;
    float* st = state_ptrs[v];
    float* ck = ckpt_buf + (size_t)v * elems_per_visit;
    if (save_to_ckpt) {
        ck[idx] = st[idx];
    } else {
        st[idx] = ck[idx];
    }
}

} // namespace inkling

extern "C" int inkling_runtime_save_prefix_ckpt(void* handle, int ckpt_slot) {
    if (!handle || ckpt_slot < 0 || ckpt_slot >= InklingRuntimeHandle::RT_NUM_PREFIX_CKPTS) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->d_sconv_ckpt[ckpt_slot]) return -1;
    if (rt->use_kv12s && !rt->d_kv12s_spill_ckpt[ckpt_slot]) return -1;
    constexpr int elems_per_visit = RT_SCONV_CH * 3;
    copy_sconv_all48_ckpt_kernel<<<dim3((elems_per_visit + 255) / 256, RT_VISITS), 256, 0, rt->stream>>>(
        rt->d_sconv_state_ptrs, rt->d_sconv_ckpt[ckpt_slot], 1);
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) return static_cast<int>(launch_err);
    if (rt->use_kv12s) {
        const int32_t* live_ptrs[RT_GLOBAL_VISITS * 2];
        int32_t* ckpt_ptrs[RT_GLOBAL_VISITS * 2];
        for (int g = 0; g < RT_GLOBAL_VISITS; ++g) {
            live_ptrs[2 * g + 0] = rt->global_k_kv12_spill_cnt[g];
            ckpt_ptrs[2 * g + 0] = rt->d_kv12s_spill_ckpt[ckpt_slot] + (2 * g + 0);
            live_ptrs[2 * g + 1] = rt->global_v_kv12_spill_cnt[g];
            ckpt_ptrs[2 * g + 1] = rt->d_kv12s_spill_ckpt[ckpt_slot] + (2 * g + 1);
        }
        launch_snap_kv12s_spill_cnt_all8(live_ptrs, ckpt_ptrs, RT_GLOBAL_VISITS * 2, rt->stream);
        launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess) return static_cast<int>(launch_err);
    }
    return 0;
}

extern "C" int inkling_runtime_restore_prefix_ckpt(void* handle, int ckpt_slot) {
    if (!handle || ckpt_slot < 0 || ckpt_slot >= InklingRuntimeHandle::RT_NUM_PREFIX_CKPTS) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->d_sconv_ckpt[ckpt_slot]) return -1;
    if (rt->use_kv12s && !rt->d_kv12s_spill_ckpt[ckpt_slot]) return -1;
    constexpr int elems_per_visit = RT_SCONV_CH * 3;
    copy_sconv_all48_ckpt_kernel<<<dim3((elems_per_visit + 255) / 256, RT_VISITS), 256, 0, rt->stream>>>(
        rt->d_sconv_state_ptrs, rt->d_sconv_ckpt[ckpt_slot], 0);
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) return static_cast<int>(launch_err);
    if (rt->use_kv12s) {
        const int32_t* ckpt_ptrs[RT_GLOBAL_VISITS * 2];
        int32_t* live_ptrs[RT_GLOBAL_VISITS * 2];
        for (int g = 0; g < RT_GLOBAL_VISITS; ++g) {
            ckpt_ptrs[2 * g + 0] = rt->d_kv12s_spill_ckpt[ckpt_slot] + (2 * g + 0);
            live_ptrs[2 * g + 0] = rt->global_k_kv12_spill_cnt[g];
            ckpt_ptrs[2 * g + 1] = rt->d_kv12s_spill_ckpt[ckpt_slot] + (2 * g + 1);
            live_ptrs[2 * g + 1] = rt->global_v_kv12_spill_cnt[g];
        }
        launch_snap_kv12s_spill_cnt_all8(ckpt_ptrs, live_ptrs, RT_GLOBAL_VISITS * 2, rt->stream);
        launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess) return static_cast<int>(launch_err);
        if (rt->d_kv12_any_ovf) {
            cudaError_t me = cudaMemsetAsync(rt->d_kv12_any_ovf, 0, sizeof(int32_t), rt->stream);
            if (me != cudaSuccess) return static_cast<int>(me);
        }
        if (rt->h_kv12_any_ovf) {
            *rt->h_kv12_any_ovf = 0;
        }
    }
    return 0;
}

extern "C" int inkling_runtime_upload_root(
    void* handle,
    const void* embed, size_t embed_bytes,
    const void* embed_norm,
    const void* final_norm,
    const void* unembed, size_t unembed_bytes,
    const void* output_q,
    const void* cross_pass_q,
    const void* cross_pass_kv_q
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    rt->embed = static_cast<__nv_bfloat16*>(gpu_alloc_copy(embed, embed_bytes, rt->stream));
    rt->embed_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(embed_norm, RT_HIDDEN * 2, rt->stream));
    rt->final_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(final_norm, RT_HIDDEN * 2, rt->stream));
    rt->unembed = static_cast<__nv_bfloat16*>(gpu_alloc_copy(unembed, unembed_bytes, rt->stream));
    if (!rt->embed || !rt->embed_norm || !rt->final_norm || !rt->unembed)
        return static_cast<int>(cudaErrorMemoryAllocation);
    // Pre-quantize per-192-group Tensor-Core Certified INT6 unembed (356 MB vs 461 MB FP8!)
    constexpr int RT_VOCAB_PAD = 200064;
    constexpr size_t RT_I6_Q_BYTES = (size_t)(RT_VOCAB_PAD / 8) * (RT_HIDDEN / 64) * 384;
    if (cudaMalloc(&rt->unembed_i6_q, RT_I6_Q_BYTES) != cudaSuccess ||
        cudaMalloc(&rt->unembed_i6_sc, (size_t)(RT_HIDDEN / 192) * RT_VOCAB_PAD * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&rt->unembed_i6_rt, (size_t)(RT_HIDDEN / 192) * RT_VOCAB_PAD * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&rt->unembed_i6_nv, (size_t)RT_VOCAB_PAD * sizeof(float)) != cudaSuccess)
        return static_cast<int>(cudaErrorMemoryAllocation);
    quantize_unembed_certified_int6_tc_kernel<<<RT_VOCAB_PAD / 8, 256, 0, rt->stream>>>(
        rt->unembed, rt->unembed_i6_q, rt->unembed_i6_sc, rt->unembed_i6_rt, rt->unembed_i6_nv);
    const char* env_i4 = getenv("INKLING_CERT_LM_INT4");
    rt->use_cert_i4 = (env_i4 && (env_i4[0] == '1' || env_i4[0] == 't' || env_i4[0] == 'T'));
    if (rt->use_cert_i4) {
        constexpr size_t RT_I4_Q_BYTES = (size_t)(RT_VOCAB_PAD / 8) * (RT_HIDDEN / 64) * 256;
        if (cudaMalloc(&rt->unembed_i4_q, RT_I4_Q_BYTES) != cudaSuccess ||
            cudaMalloc(&rt->unembed_i4_sc, (size_t)(RT_HIDDEN / 64) * RT_VOCAB_PAD * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&rt->unembed_i4_rt, (size_t)(RT_HIDDEN / 64) * RT_VOCAB_PAD * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&rt->unembed_i4_nv, (size_t)RT_VOCAB_PAD * sizeof(float)) != cudaSuccess)
            return static_cast<int>(cudaErrorMemoryAllocation);
        quantize_unembed_certified_int4_tc_kernel<<<RT_VOCAB_PAD / 8, 256, 0, rt->stream>>>(
            rt->unembed, rt->unembed_i4_q, rt->unembed_i4_sc, rt->unembed_i4_rt, rt->unembed_i4_nv);
    }
    if (cert_screen_requested()) {
        const int rc = initialize_cert_score_table(rt->d_b_cert_max_lb, rt->d_b_logits, rt->stream);
        if (rc != 0) return rc;
        fprintf(stderr, "[CERT-LM] Enabled %s softcap envelope screening\n", rt->use_cert_i4 ? "INT4" : "INT6");
    }
    rt->attn_res_output_q = static_cast<float*>(gpu_alloc_copy(output_q, RT_HIDDEN * 4, rt->stream));

    // Stack cross-pass queries per core layer i in 0..12: [q[2i], kv[2i], kv[2i+1], q[2i+1]]
    const float* fq = static_cast<const float*>(cross_pass_q);
    const float* fkv = static_cast<const float*>(cross_pass_kv_q);
    std::vector<float> tmp(4 * RT_HIDDEN);
    for (int i = 0; i < 12; ++i) {
        memcpy(tmp.data() + 0 * RT_HIDDEN, fq  + (2 * i)     * RT_HIDDEN, RT_HIDDEN * 4);
        memcpy(tmp.data() + 1 * RT_HIDDEN, fkv + (2 * i)     * RT_HIDDEN, RT_HIDDEN * 4);
        memcpy(tmp.data() + 2 * RT_HIDDEN, fkv + (2 * i + 1) * RT_HIDDEN, RT_HIDDEN * 4);
        memcpy(tmp.data() + 3 * RT_HIDDEN, fq  + (2 * i + 1) * RT_HIDDEN, RT_HIDDEN * 4);
        rt->loop_msg_q[i] = static_cast<float*>(gpu_alloc_copy(tmp.data(), 4 * RT_HIDDEN * 4, rt->stream));
    }
    cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
    if (sync_err != cudaSuccess) {
        fprintf(stderr, "[ERROR] inkling_runtime_upload_loop_msg_queries sync failed: %s\n", cudaGetErrorString(sync_err));
        return static_cast<int>(sync_err);
    }
    return 0;
}

extern "C" int inkling_runtime_upload_attn_res_query(
    void* handle, int is_mlp, int idx, const void* data, size_t nbytes
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    float* p = static_cast<float*>(gpu_alloc_copy(data, nbytes, rt->stream));
    if (is_mlp) rt->attn_res_mlp_q[idx] = p;
    else rt->attn_res_attn_q[idx] = p;
    return 0;
}

extern "C" int inkling_runtime_upload_layer(
    void* handle,
    int phys,
    int is_global,
    const InklingLayerUpload* up
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    auto& L = rt->layers[phys];
    if (L.mxsp2_owner) return static_cast<int>(cudaErrorInvalidValue);
    L.is_global = (is_global != 0);

    if (!is_global) {
        L.attn_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->attn_norm, RT_HIDDEN * 2, rt->stream));
    } else {
        L.q_input_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->q_input_norm, RT_HIDDEN * 2, rt->stream));
        L.k_input_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->k_input_norm, RT_HIDDEN * 2, rt->stream));
        L.v_input_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->v_input_norm, RT_HIDDEN * 2, rt->stream));
    }
    L.mlp_norm = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->mlp_norm, RT_HIDDEN * 2, rt->stream));

    L.wq = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->wq, (size_t)RT_Q_DIM * RT_HIDDEN * 2, rt->stream));
    L.wk = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->wk, (size_t)RT_KV_DIM * RT_HIDDEN * 2, rt->stream));
    L.wv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->wv, (size_t)RT_KV_DIM * RT_HIDDEN * 2, rt->stream));
    L.wr = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->wr, (size_t)RT_REL_DIM * RT_HIDDEN * 2, rt->stream));
    L.gate_attn = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->gate_attn, (size_t)RT_Q_DIM * RT_HIDDEN * 2, rt->stream));
    L.wo = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->wo, (size_t)RT_HIDDEN * RT_Q_DIM * 2, rt->stream));
    // R12-A: Pack lossless 12-bit PICO12 copies (original BF16 stays resident for 15ms swap_inplace!)
    if (rt->use_pico12) {
        L.wq_p12 = pico12_pack_and_upload(up->wq, RT_Q_DIM, RT_HIDDEN, rt->stream);
        L.wk_p12 = pico12_pack_and_upload(up->wk, RT_KV_DIM, RT_HIDDEN, rt->stream);
        L.wv_p12 = pico12_pack_and_upload(up->wv, RT_KV_DIM, RT_HIDDEN, rt->stream);
        L.wr_p12 = pico12_pack_and_upload(up->wr, RT_REL_DIM, RT_HIDDEN, rt->stream);
        L.gate_attn_p12 = pico12_pack_and_upload(up->gate_attn, RT_Q_DIM, RT_HIDDEN, rt->stream);
        L.wo_p12 = pico12_pack_and_upload(up->wo, RT_HIDDEN, RT_Q_DIM, rt->stream);
    }
    L.attn_sink_proj = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->attn_sink_proj, (size_t)RT_Q_HEADS * RT_HIDDEN * 2, rt->stream));
    L.q_l2_clip = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->q_l2_clip, (size_t)RT_Q_DIM * 2, rt->stream));
    L.rel_l2_clip = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->rel_l2_clip, (size_t)RT_REL_DIM * 2, rt->stream));
    L.rel_logits_proj = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->rel_logits_proj, (size_t)RT_D_REL * RT_REL_EXT * 2, rt->stream));
    {
        std::vector<uint16_t> rt_proj((size_t)RT_REL_EXT * RT_D_REL);
        const uint16_t* src_rp = static_cast<const uint16_t*>(up->rel_logits_proj);
        for (int k = 0; k < RT_D_REL; ++k) {
            for (int d = 0; d < RT_REL_EXT; ++d) {
                rt_proj[(size_t)d * RT_D_REL + k] = src_rp[(size_t)k * RT_REL_EXT + d];
            }
        }
        L.rel_logits_proj_t = static_cast<__nv_bfloat16*>(
            gpu_alloc_copy(rt_proj.data(), (size_t)RT_REL_EXT * RT_D_REL * 2, rt->stream));
    }

    // SConv4: on global layers, k_sconv / v_sconv are stored as [4, 1024] (lag 0..3) -> flip(0).T to [1024, 4] (oldest..newest)
    if (is_global) {
        std::vector<uint16_t> kt(RT_KV_DIM * 4), vt(RT_KV_DIM * 4);
        const uint16_t* ks = static_cast<const uint16_t*>(up->k_sconv);
        const uint16_t* vs = static_cast<const uint16_t*>(up->v_sconv);
        for (int c = 0; c < RT_KV_DIM; ++c) {
            for (int lag = 0; lag < 4; ++lag) {
                kt[c * 4 + (3 - lag)] = ks[lag * RT_KV_DIM + c];
                vt[c * 4 + (3 - lag)] = vs[lag * RT_KV_DIM + c];
            }
        }
        L.k_sconv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(kt.data(), RT_KV_DIM * 4 * 2, rt->stream));
        L.v_sconv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(vt.data(), RT_KV_DIM * 4 * 2, rt->stream));
        L.k_sconv_proj = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->k_sconv_proj, 32 * RT_HIDDEN * 2, rt->stream));
        L.v_sconv_proj = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->v_sconv_proj, 32 * RT_HIDDEN * 2, rt->stream));
    } else {
        L.k_sconv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->k_sconv, RT_KV_DIM * 4 * 2, rt->stream));
        L.v_sconv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->v_sconv, RT_KV_DIM * 4 * 2, rt->stream));
    }
    L.attn_sconv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->attn_sconv, RT_HIDDEN * 4 * 2, rt->stream));
    L.mlp_sconv = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->mlp_sconv, RT_HIDDEN * 4 * 2, rt->stream));

    if (phys >= 6 && phys < 18) {
        for (int c = 0; c < 4; ++c) {
            L.ctrl_down[c] = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->ctrl_down[c], 64 * 4608 * 2, rt->stream));
            L.ctrl_forget[c] = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->ctrl_forget[c], RT_HIDDEN * 64 * 2, rt->stream));
            L.ctrl_gain[c] = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->ctrl_gain[c], RT_HIDDEN * 64 * 2, rt->stream));
            // R224/Astra P2#11: Pack contiguous [ctrl_forget; ctrl_gain] ([2 * RT_HIDDEN, 64]) to halve
            // prefill controller GEMMs; publish pointer only after verified D2D copies & sync.
            if (L.ctrl_forget[c] && L.ctrl_gain[c]) {
                size_t half_bytes = (size_t)RT_HIDDEN * 64 * 2;
                __nv_bfloat16* d_fg = nullptr;
                if (cudaMalloc(&d_fg, half_bytes * 2) == cudaSuccess && d_fg) {
                    cudaError_t c1 = cudaMemcpyAsync(d_fg, L.ctrl_forget[c], half_bytes, cudaMemcpyDeviceToDevice, rt->stream);
                    cudaError_t c2 = (c1 == cudaSuccess)
                        ? cudaMemcpyAsync(d_fg + (size_t)RT_HIDDEN * 64, L.ctrl_gain[c], half_bytes, cudaMemcpyDeviceToDevice, rt->stream)
                        : c1;
                    cudaError_t cs = (c2 == cudaSuccess) ? cudaStreamSynchronize(rt->stream) : c2;
                    if (cs == cudaSuccess) {
                        L.ctrl_fg[c] = d_fg;
                    } else {
                        cudaFree(d_fg);
                        fprintf(stderr, "[WARN] ctrl_fg pack failed for layer %d ctrl %d (%s); using 2-GEMM path\n",
                                phys, c, cudaGetErrorString(cs));
                    }
                }
            }
        }
    }

    L.is_mxfp8 = (up->is_mxfp8 != 0);
    L.mlp_gate_w = static_cast<__nv_bfloat16*>(gpu_alloc_copy(up->mlp_gate_w, 128 * RT_HIDDEN * 2, rt->stream));
    L.mlp_gate_bias = static_cast<float*>(gpu_alloc_copy(up->mlp_gate_bias, 128 * 4, rt->stream));
    if (L.is_mxfp8) {
        L.w13_fp4 = static_cast<uint8_t*>(gpu_alloc_copy(up->w13_fp4, 128ull * 2304 * 2304, rt->stream));
        L.w13_scale = static_cast<uint8_t*>(gpu_alloc_copy(up->w13_scale, 128ull * 2304 * 72, rt->stream));
        L.w2_fp4 = static_cast<uint8_t*>(gpu_alloc_copy(up->w2_fp4, 128ull * 2304 * 1152, rt->stream));
        L.w2_scale = static_cast<uint8_t*>(gpu_alloc_copy(up->w2_scale, 128ull * 2304 * 36, rt->stream));
        // R20.8b: Pack & upload lossless ExpPal3 for decode (keep raw FP8 resident for prefill TC & A/B!)
        L.has_ep3 = false;
        const char* ep3_env = getenv("INKLING_MXFP8_EXPPAL3");
        bool want_ep3 = (ep3_env && (ep3_env[0] == '1' || ep3_env[0] == 't' || ep3_env[0] == 'T'));
        if (want_ep3) {
            int rc1 = exppal3_pack_and_upload(
                static_cast<const uint8_t*>(up->w13_fp4), RT_NUM_EXPERTS, 2304, 2304, &L.w13_ep3, rt->stream);
            int rc2 = (rc1 == 0)
                ? exppal3_pack_and_upload(
                    static_cast<const uint8_t*>(up->w2_fp4), RT_NUM_EXPERTS, 2304, 1152, &L.w2_ep3, rt->stream)
                : rc1;
            if (rc1 == 0 && rc2 == 0) {
                L.has_ep3 = true;
                size_t raw_b = 128ull * 2304 * (2304 + 1152);
                size_t pk_b = 128ull * (8 + 8)
                    + 128ull * 2304 * ((2304 / 16) + (1152 / 16)) * (8 + 6)
                    + (128ull * 2304 + 1) * 4 * 2
                    + (L.w13_ep3.total_escapes + L.w2_ep3.total_escapes) * 2;
                fprintf(stderr, "[EXPPAL3] L%d packed %.2f MB / %.2f MB (%.2f%%, -%.2f%% DRAM, esc=%zu+%zu)\n",
                        phys, pk_b / 1048576.0, raw_b / 1048576.0,
                        100.0 * pk_b / raw_b, 100.0 * (1.0 - (double)pk_b / raw_b),
                        L.w13_ep3.total_escapes, L.w2_ep3.total_escapes);
            } else {
                exppal3_destroy(&L.w13_ep3);
                exppal3_destroy(&L.w2_ep3);
                fprintf(stderr, "[WARN] ExpPal3 pack/upload failed for phys layer %d (rc1=%d, rc2=%d); using raw FP8\n", phys, rc1, rc2);
            }
        }
    } else {
        L.w13_fp4 = static_cast<uint8_t*>(gpu_alloc_copy(up->w13_fp4, 128ull * 2304 * 1152, rt->stream));
        L.w13_amax = static_cast<float*>(gpu_alloc_copy(up->w13_amax, 128 * 4, rt->stream));
        L.w13_outer_denom = up->w13_outer_denom;
        L.w2_fp4 = static_cast<uint8_t*>(gpu_alloc_copy(up->w2_fp4, 128ull * 2304 * 576, rt->stream));
        L.w2_amax = static_cast<float*>(gpu_alloc_copy(up->w2_amax, 128 * 4, rt->stream));
        L.w2_outer_denom = up->w2_outer_denom;
        // R17-A: Pack & upload lossless ScalePal4 for BOTH decode & Tensor-Core prefill!
        // When ScalePal4 succeeds, skip uploading raw 1.274 GB w13_scale/w2_scale -> saves ~571 MB real VRAM.
        L.has_pal4 = false;
        static const bool keep_w13_sc = []() {
            const char* ev = getenv("INKLING_PF_WGEMM_W13");
            return !(ev && ev[0] == '0' && ev[1] == '\0');
        }();
        L.w13_scale = keep_w13_sc
            ? static_cast<uint8_t*>(gpu_alloc_copy(up->w13_scale, 128ull * 2304 * 144, rt->stream))
            : nullptr;
        L.w2_scale = nullptr;
        if (rt->use_scalepal4) {
            static const bool want_w2_t = []() {
                const char* ev = getenv("INKLING_SCALEPAL4_T_W2");
                return !(ev && ev[0] == '0' && ev[1] == '\0');
            }();
            static const bool want_w13_t = []() {
                const char* ev = getenv("INKLING_SCALEPAL4_T_W13");
                return !(ev && ev[0] == '0' && ev[1] == '\0');
            }();
            int rc1 = scalepal4_pack_and_upload(
                static_cast<const uint8_t*>(up->w13_scale), RT_NUM_EXPERTS, 2304, 144, &L.w13_pal4, rt->stream, want_w13_t);
            int rc2 = (rc1 == 0)
                ? scalepal4_pack_and_upload(
                    static_cast<const uint8_t*>(up->w2_scale), RT_NUM_EXPERTS, 2304, 72, &L.w2_pal4, rt->stream, want_w2_t)
                : rc1;
            if (rc1 == 0 && rc2 == 0) {
                L.has_pal4 = true;
            } else {
                scalepal4_destroy(&L.w13_pal4);
                scalepal4_destroy(&L.w2_pal4);
                fprintf(stderr, "[WARN] ScalePal4 pack/upload failed for phys layer %d (rc1=%d, rc2=%d); falling back to raw scales\n", phys, rc1, rc2);
            }
        }
        if (!L.has_pal4) {
            if (!L.w13_scale) {
                L.w13_scale = static_cast<uint8_t*>(gpu_alloc_copy(up->w13_scale, 128ull * 2304 * 144, rt->stream));
            }
            if (!L.w2_scale) {
                L.w2_scale = static_cast<uint8_t*>(gpu_alloc_copy(up->w2_scale, 128ull * 2304 * 72, rt->stream));
            }
            if (!L.w13_scale || !L.w2_scale) {
                fprintf(stderr, "[ERROR] inkling_runtime_upload_layer %d: raw scale fallback allocation failed\n", phys);
                return -1;
            }
        }
    }
    cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
    if (sync_err != cudaSuccess) {
        fprintf(stderr, "[ERROR] inkling_runtime_upload_layer %d sync failed: %s\n", phys, cudaGetErrorString(sync_err));
        return static_cast<int>(sync_err);
    }
    if (rt->sector_scratch && !(L.is_mxfp8 && !rt->sector_mxfp8)) {
        bool sec_ok = false;
        if (L.is_mxfp8) {
            sec_ok = sector_pack_layer_mxfp8(
                L.w13_fp4, L.w13_scale, L.w2_fp4, L.w2_scale, rt->stream, &L.sector);
        } else {
            sec_ok = sector_pack_layer_nvfp4(
                L.w13_fp4, up->w13_scale, up->w13_amax, L.w13_outer_denom,
                L.w2_fp4,  up->w2_scale,  up->w2_amax,  L.w2_outer_denom,
                rt->stream, &L.sector);
        }
        if (sec_ok) {
            fprintf(stderr, "[SECTOR-TR32] L%d %s packed %.1f MiB (raw_tiles=%d+%d)\n",
                    phys, L.is_mxfp8 ? "MXFP8" : "NVFP4",
                    L.sector.total_bytes / 1048576.0,
                    L.is_mxfp8 ? 0 : L.sector.nvfp4_up.raw_tiles,
                    L.is_mxfp8 ? 0 : L.sector.nvfp4_dn.raw_tiles);
        } else {
            fprintf(stderr, "[WARN] SECTOR-TR32 L%d %s pack failed (OOM or overflow); falling back to r257 MoE\n",
                    phys, L.is_mxfp8 ? "MXFP8" : "NVFP4");
        }
    }
    if (L.is_mxfp8) {
        if (!L.w13_scale || !L.w2_scale) return static_cast<int>(cudaErrorMemoryAllocation);
        L.mx13 = {L.w13_scale, nullptr, 0};
        L.mx2 = {L.w2_scale, nullptr, 0};
        const size_t a = up->mxsp2_bytes[0], b = up->mxsp2_bytes[1];
        if (!a && !b) return 0;
        constexpr size_t n13 = 128ull * 2304 * 72, n2 = 128ull * 2304 * 36;
        constexpr size_t f13 = 512 + n13 / 4 + n13 / 128;
        constexpr size_t f2 = 512 + n2 / 4 + n2 / 128;
        if (!up->mxsp2_data[0] || !up->mxsp2_data[1] ||
            a < f13 || a - f13 > n13 / 16 || b < f2 || b - f2 > n2 / 16) {
            fprintf(stderr, "[MXSCALEPAL2] L%d invalid sizes, using raw UE8M0\n", phys);
            return 0;
        }
        const size_t split = (a + 3) & ~size_t(3);
        uint8_t* d = nullptr;
        cudaError_t rc = cudaMalloc(&d, split + b);
        if (rc == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            fprintf(stderr, "[MXSCALEPAL2] L%d out of memory, using raw UE8M0\n", phys);
            return 0;
        }
        if (rc != cudaSuccess) return static_cast<int>(rc);
        rc = cudaMemcpyAsync(d, up->mxsp2_data[0], a, cudaMemcpyHostToDevice, rt->stream);
        if (rc == cudaSuccess)
            rc = cudaMemcpyAsync(d + split, up->mxsp2_data[1], b, cudaMemcpyHostToDevice, rt->stream);
        sync_err = cudaStreamSynchronize(rt->stream);
        if (rc != cudaSuccess || sync_err != cudaSuccess) {
            cudaFree(d);
            return static_cast<int>(rc != cudaSuccess ? rc : sync_err);
        }
        L.mxsp2_owner = d;
        L.mx13 = {L.w13_scale, d, static_cast<uint32_t>(a - f13)};
        L.mx2 = {L.w2_scale, d + split, static_cast<uint32_t>(b - f2)};
        fprintf(stderr, "[MXSCALEPAL2] L%d bytes=%zu+%zu escapes=%zu+%zu\n",
                phys, a, b, a - f13, b - f2);
    }
    return 0;
}

extern "C" int inkling_runtime_clear_lora_slot(void* handle, int slot) {
    if (!handle) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (slot < 0 || slot >= rt->max_lora_slots) return -1;
    auto& ls = rt->lora_slots[slot];
    cudaStreamSynchronize(rt->stream);
    void* zptr = nullptr;
    float zf = 0.0f;
    int32_t zi = 0;
    for (int l = 0; l < 24; ++l) {
        for (int p = 0; p < 5; ++p) {
            if (ls.attn_a[l][p]) { cudaFree(ls.attn_a[l][p]); ls.attn_a[l][p] = nullptr; }
            if (ls.attn_b[l][p]) { cudaFree(ls.attn_b[l][p]); ls.attn_b[l][p] = nullptr; }
            if (rt->d_attn_a_tbl[l][p]) cudaMemcpy(rt->d_attn_a_tbl[l][p] + slot, &zptr, sizeof(void*), cudaMemcpyHostToDevice);
            if (rt->d_attn_b_tbl[l][p]) cudaMemcpy(rt->d_attn_b_tbl[l][p] + slot, &zptr, sizeof(void*), cudaMemcpyHostToDevice);
        }
    }
    for (int i = 0; i < 12; ++i) {
        for (int c = 0; c < 4; ++c) {
            for (int p = 0; p < 3; ++p) {
                if (ls.ctrl_a[i][c][p]) { cudaFree(ls.ctrl_a[i][c][p]); ls.ctrl_a[i][c][p] = nullptr; }
                if (ls.ctrl_b[i][c][p]) { cudaFree(ls.ctrl_b[i][c][p]); ls.ctrl_b[i][c][p] = nullptr; }
                if (rt->d_ctrl_a_tbl[i][c][p]) cudaMemcpy(rt->d_ctrl_a_tbl[i][c][p] + slot, &zptr, sizeof(void*), cudaMemcpyHostToDevice);
                if (rt->d_ctrl_b_tbl[i][c][p]) cudaMemcpy(rt->d_ctrl_b_tbl[i][c][p] + slot, &zptr, sizeof(void*), cudaMemcpyHostToDevice);
            }
        }
    }
    if (rt->d_lora_attn_scales) cudaMemcpy(rt->d_lora_attn_scales + slot, &zf, sizeof(float), cudaMemcpyHostToDevice);
    if (rt->d_lora_ctrl_scales) cudaMemcpy(rt->d_lora_ctrl_scales + slot, &zf, sizeof(float), cudaMemcpyHostToDevice);
    if (rt->d_lora_attn_ranks) cudaMemcpy(rt->d_lora_attn_ranks + slot, &zi, sizeof(int32_t), cudaMemcpyHostToDevice);
    if (rt->d_lora_ctrl_ranks) cudaMemcpy(rt->d_lora_ctrl_ranks + slot, &zi, sizeof(int32_t), cudaMemcpyHostToDevice);
    ls.attn_rank = 0;
    ls.ctrl_rank = 0;
    ls.attn_scale = 0.0f;
    ls.ctrl_scale = 0.0f;
    ls.loaded = false;
    return 0;
}

extern "C" int inkling_runtime_upload_lora_module(
    void* handle,
    int slot,
    int is_ctrl,
    int phys_layer,
    int sub_idx,     // if !is_ctrl: 0..4 (q,k,v,gate,o); if is_ctrl: ctrl_idx*3 + proj (0..11)
    int rank,
    float scale,
    const void* a_bf16, size_t a_bytes,
    const void* b_bf16, size_t b_bytes
) {
    if (!handle || !a_bf16 || !b_bf16 || a_bytes == 0 || b_bytes == 0) return -1;
    if (!std::isfinite(scale)) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (slot < 0 || slot >= rt->max_lora_slots) return -1;
    if (!is_ctrl) {
        if (phys_layer < 0 || phys_layer >= 24 || sub_idx < 0 || sub_idx >= 5) return -1;
        if (rank <= 0 || rank > 64 || (rank & 7) != 0) return -1;
    } else {
        if (phys_layer < 6 || phys_layer >= 18 || sub_idx < 0 || sub_idx >= 12) return -1;
        if (rank <= 0 || rank > 16 || (rank & 7) != 0) return -1;
    }
    auto& ls = rt->lora_slots[slot];
    if (!is_ctrl && ls.loaded && ls.attn_rank != 0 && (ls.attn_rank != rank || ls.attn_scale != scale)) return -2;
    if (is_ctrl && ls.loaded && ls.ctrl_rank != 0 && (ls.ctrl_rank != rank || ls.ctrl_scale != scale)) return -2;

    __nv_bfloat16* da = static_cast<__nv_bfloat16*>(gpu_alloc_copy(a_bf16, a_bytes, rt->stream));
    __nv_bfloat16* db = static_cast<__nv_bfloat16*>(gpu_alloc_copy(b_bf16, b_bytes, rt->stream));
    if (!da || !db) {
        if (da) cudaFree(da);
        if (db) cudaFree(db);
        return -3;
    }
    cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
    if (sync_err != cudaSuccess) {
        cudaFree(da);
        cudaFree(db);
        return static_cast<int>(sync_err);
    }
    void* pa = da;
    void* pb = db;
    cudaError_t e1, e2, e3, e4;
    if (!is_ctrl) {
        e1 = cudaMemcpy(rt->d_attn_a_tbl[phys_layer][sub_idx] + slot, &pa, sizeof(void*), cudaMemcpyHostToDevice);
        e2 = cudaMemcpy(rt->d_attn_b_tbl[phys_layer][sub_idx] + slot, &pb, sizeof(void*), cudaMemcpyHostToDevice);
        e3 = cudaMemcpy(rt->d_lora_attn_scales + slot, &scale, sizeof(float), cudaMemcpyHostToDevice);
        e4 = cudaMemcpy(rt->d_lora_attn_ranks + slot, &rank, sizeof(int32_t), cudaMemcpyHostToDevice);
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess || e4 != cudaSuccess) {
            void* z = nullptr;
            cudaMemcpy(rt->d_attn_a_tbl[phys_layer][sub_idx] + slot, &z, sizeof(void*), cudaMemcpyHostToDevice);
            cudaMemcpy(rt->d_attn_b_tbl[phys_layer][sub_idx] + slot, &z, sizeof(void*), cudaMemcpyHostToDevice);
            cudaFree(da);
            cudaFree(db);
            return -4;
        }
        ls.attn_rank = rank;
        ls.attn_scale = scale;
        ls.attn_a[phys_layer][sub_idx] = da;
        ls.attn_b[phys_layer][sub_idx] = db;
    } else {
        int core_i = phys_layer - 6;
        int c = sub_idx / 3;
        int p = sub_idx % 3;
        e1 = cudaMemcpy(rt->d_ctrl_a_tbl[core_i][c][p] + slot, &pa, sizeof(void*), cudaMemcpyHostToDevice);
        e2 = cudaMemcpy(rt->d_ctrl_b_tbl[core_i][c][p] + slot, &pb, sizeof(void*), cudaMemcpyHostToDevice);
        e3 = cudaMemcpy(rt->d_lora_ctrl_scales + slot, &scale, sizeof(float), cudaMemcpyHostToDevice);
        e4 = cudaMemcpy(rt->d_lora_ctrl_ranks + slot, &rank, sizeof(int32_t), cudaMemcpyHostToDevice);
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess || e4 != cudaSuccess) {
            void* z = nullptr;
            cudaMemcpy(rt->d_ctrl_a_tbl[core_i][c][p] + slot, &z, sizeof(void*), cudaMemcpyHostToDevice);
            cudaMemcpy(rt->d_ctrl_b_tbl[core_i][c][p] + slot, &z, sizeof(void*), cudaMemcpyHostToDevice);
            cudaFree(da);
            cudaFree(db);
            return -4;
        }
        ls.ctrl_rank = rank;
        ls.ctrl_scale = scale;
        ls.ctrl_a[core_i][c][p] = da;
        ls.ctrl_b[core_i][c][p] = db;
    }
    ls.loaded = true;
    return 0;
}

// Permanently disabled: BF16 in-place delta merge/unmerge is irreversible and breaks base immutability.
extern "C" int inkling_runtime_swap_inplace_adapter(void* handle, int target_slot) {
    (void)handle;
    (void)target_slot;
    return -1;
}

extern "C" int inkling_runtime_forward_token(
    void* handle,
    int token_id,
    int pos,
    int adapter_slot,
    int compute_logits,
    int32_t* out_argmax_token,
    float* out_logits_host // optional [200058] if non-null
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (pos >= rt->max_global_pages * RT_PAGE_SIZE) return -2;

    // 1. Embed + embed_norm
    embed_lookup_rmsnorm_f32_kernel<<<1, 256, 0, rt->stream>>>(rt->embed, rt->embed_norm, token_id, rt->d_cur);

    int num_blocks = 0;
    int visit = 0;

    // 2. Prelude: layers 0..6
    for (int il = 0; il < 6; ++il) {
        run_visit(rt, visit++, il, 0, pos, adapter_slot, num_blocks);
    }

    // Save prelude state & prelude blocks (num_blocks == 1)
    int prelude_nblk = num_blocks;
    const bool use_dec_bank_alias = dec_bank_alias_enabled() && (prelude_nblk == 1) && rt->d_prelude && rt->d_bank && rt->d_bank_out;
    if (use_dec_bank_alias) {
        // R258: Block 0 is immutable after prelude; copy B0 once into d_bank[0]
        // and ping-pong (cur_in, cur_out, blocks, bank, bank_out) -> 1 D2D copy vs 10!
        cudaMemcpyAsync(rt->d_bank, rt->d_blocks, RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
    } else {
        cudaMemcpyAsync(rt->d_prelude, rt->d_cur, RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
        cudaMemcpyAsync(rt->d_prelude_blk, rt->d_blocks, (size_t)prelude_nblk * RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
    }

    // 3. Looped Core: 3 passes over physical layers 6..18 (36 visits)
    for (int pass = 0; pass < 3; ++pass) {
        int bank_n = 0;
        float* pass_cur_in = rt->d_cur;
        float* pass_cur_out = rt->d_cur;
        float* pass_blocks = rt->d_blocks;
        float* pass_bank = rt->d_bank;
        float* pass_bank_out = rt->d_bank_out;
        if (use_dec_bank_alias) {
            if (pass == 0) {
                pass_cur_in = rt->d_cur;       // untouched prelude P_cur (read-only at ip=6)
                pass_cur_out = rt->d_prelude;  // pass 0 output O0
                pass_blocks = rt->d_blocks;    // [B0, B1, B2_0]
            } else if (pass == 1) {
                bank_n = num_blocks - (prelude_nblk + 1);
                num_blocks = prelude_nblk;
                pass_cur_in = rt->d_cur;       // untouched prelude P_cur (read-only at ip=6)
                pass_cur_out = rt->d_bank_out; // pass 1 output O1
                pass_blocks = rt->d_bank;      // [B0, B1, B2_1]
                pass_bank = rt->d_blocks + (size_t)(prelude_nblk + 1) * RT_HIDDEN; // B2_0
                pass_bank_out = rt->d_prelude; // O0
            } else {
                bank_n = num_blocks - (prelude_nblk + 1);
                num_blocks = prelude_nblk;
                pass_cur_in = rt->d_cur;       // untouched prelude P_cur (read-only at ip=6; overwritten after)
                pass_cur_out = rt->d_cur;      // pass 2 final output O2
                pass_blocks = rt->d_blocks;    // [B0, B1, B2_2]
                pass_bank = rt->d_bank + (size_t)(prelude_nblk + 1) * RT_HIDDEN;   // B2_1
                pass_bank_out = rt->d_bank_out;// O1
            }
        } else if (pass > 0) {
            // bank = blocks[prelude_nblk + 1 .. num_blocks], bank_out = cur
            bank_n = num_blocks - (prelude_nblk + 1);
            if (bank_n > 0) {
                cudaMemcpyAsync(rt->d_bank, rt->d_blocks + (size_t)(prelude_nblk + 1) * RT_HIDDEN,
                    (size_t)bank_n * RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
            }
            cudaMemcpyAsync(rt->d_bank_out, rt->d_cur, RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
            // Reset cur & blocks to prelude
            cudaMemcpyAsync(rt->d_cur, rt->d_prelude, RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(rt->d_blocks, rt->d_prelude_blk, (size_t)prelude_nblk * RT_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream);
            num_blocks = prelude_nblk;
        }
        for (int ip = 6; ip < 18; ++ip) {
            if (pass > 0) {
                // Mix 4 cross-pass messages [Q, K, V, FFN] from (bank, bank_out)
                depth_mix_decode_kernel<<<4, 256, 0, rt->stream>>>(
                    pass_bank, pass_bank_out, rt->loop_msg_q[ip - 6], rt->d_msgs,
                    bank_n, 4, RT_HIDDEN);
            }
            if (use_dec_bank_alias) {
                run_visit(rt, visit++, ip, pass, pos, adapter_slot, num_blocks,
                    (ip == 6) ? pass_cur_in : pass_cur_out, pass_cur_out, pass_blocks, pass_bank, pass_bank_out);
            } else {
                run_visit(rt, visit++, ip, pass, pos, adapter_slot, num_blocks);
            }
        }
    }

    // 4. Postlude: layers 18..24
    for (int il = 18; il < 24; ++il) {
        run_visit(rt, visit++, il, 0, pos, adapter_slot, num_blocks);
    }

    if (!compute_logits && !rt->use_kv12s) return 0;
    // The KV12S check also waits for any host output copies on this stream.
    auto finish = [&]() -> int {
        if (rt->use_kv12s) {
            const int rc = inkling_runtime_check_kv12s_overflow(handle);
            if (rc != 0) return rc;
        } else if (out_logits_host || out_argmax_token) {
            const cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
            if (sync_err != cudaSuccess) return static_cast<int>(sync_err);
        }
        return static_cast<int>(cudaGetLastError());
    };
    if (!compute_logits) return finish();

    // 5. Final DepthMix -> Norm -> Unembed -> Logit Softcap 30.0
    depth_mix_decode_kernel<<<1, 256, 0, rt->stream>>>(
        rt->d_blocks, rt->d_cur, rt->attn_res_output_q, rt->d_mixed,
        num_blocks, 1, RT_HIDDEN);
    rms_norm_f32_to_bf16_kernel<<<1, 256, 0, rt->stream>>>(rt->d_mixed, rt->final_norm, rt->d_norm_q, RT_HIDDEN);
    lm_head_softcap_f32_kernel<<<(RT_VOCAB_UNPADDED + 3) / 4, 128, 0, rt->stream>>>(
        rt->d_norm_q, rt->unembed, rt->d_logits);

    if (out_logits_host) {
        const cudaError_t ce = cudaMemcpyAsync(out_logits_host, rt->d_logits, RT_VOCAB_UNPADDED * sizeof(float), cudaMemcpyDeviceToHost, rt->stream);
        if (ce != cudaSuccess) return static_cast<int>(ce);
    }
    if (out_argmax_token) {
        argmax_stage1_kernel<<<128, 256, 0, rt->stream>>>(
            rt->d_logits, RT_VOCAB_UNPADDED, rt->d_argmax_vals, rt->d_argmax_ids);
        argmax_stage2_kernel<<<1, 1, 0, rt->stream>>>(
            rt->d_argmax_vals, rt->d_argmax_ids, 128, rt->d_argmax_out);
        const cudaError_t ce = cudaMemcpyAsync(out_argmax_token, rt->d_argmax_out, sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (ce != cudaSuccess) return static_cast<int>(ce);
    }
    return finish();
}

extern "C" void inkling_runtime_destroy(void* handle) {
    if (!handle) return;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    cudaStreamSynchronize(rt->stream);
    inkling_cuda_moe_route_prof_dump(rt->stream);
    if (rt->dflash) {
        inkling::dflash_destroy(rt->dflash);
        rt->dflash = nullptr;
    }
    for (int l = 6; l < 18; ++l) {
        for (int c = 0; c < 4; ++c) {
            if (rt->layers[l].ctrl_fg[c]) {
                cudaFree(rt->layers[l].ctrl_fg[c]);
                rt->layers[l].ctrl_fg[c] = nullptr;
            }
        }
    }
    for (auto& kv : rt->graph_cache) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    rt->graph_cache.clear();
    for (auto& kv : rt->tree_graph_cache) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    rt->tree_graph_cache.clear();
    for (auto& kv : rt->multiseq_graph_cache) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    rt->multiseq_graph_cache.clear();
    for (auto& kv : rt->multiseq_spec_graph_cache) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    rt->multiseq_spec_graph_cache.clear();
    for (auto& kv : rt->pf_ctrl_graph_cache) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    rt->pf_ctrl_graph_cache.clear();
    rt->pf_ctrl_graph_state.clear();
    if (rt->d_b_logits) cudaFree(rt->d_b_logits);
    if (rt->d_b_argmax_out) cudaFree(rt->d_b_argmax_out);
    if (rt->d_b_cert_max_lb) cudaFree(rt->d_b_cert_max_lb);
    if (rt->d_b_cert_cands) cudaFree(rt->d_b_cert_cands);
    if (rt->d_b_cert_cnt) cudaFree(rt->d_b_cert_cnt);
    if (rt->d_b_cert_part_v) cudaFree(rt->d_b_cert_part_v);
    if (rt->d_b_cert_part_id) cudaFree(rt->d_b_cert_part_id);
    if (rt->d_b_cert_done_cnt) cudaFree(rt->d_b_cert_done_cnt);
    if (rt->unembed_i6_q) cudaFree(rt->unembed_i6_q);
    if (rt->unembed_i6_sc) cudaFree(rt->unembed_i6_sc);
    if (rt->unembed_i6_rt) cudaFree(rt->unembed_i6_rt);
    if (rt->unembed_i6_nv) cudaFree(rt->unembed_i6_nv);
    if (rt->unembed_i4_q) cudaFree(rt->unembed_i4_q);
    if (rt->unembed_i4_sc) cudaFree(rt->unembed_i4_sc);
    if (rt->unembed_i4_rt) cudaFree(rt->unembed_i4_rt);
    if (rt->unembed_i4_nv) cudaFree(rt->unembed_i4_nv);
    if (rt->d_b_ctrl_out) cudaFree(rt->d_b_ctrl_out);
    if (rt->d_tree_meta) cudaFree(rt->d_tree_meta);
    if (rt->d_sconv_ckpt_buf) cudaFree(rt->d_sconv_ckpt_buf);
    if (rt->d_kv12s_spill_ckpt_buf) cudaFree(rt->d_kv12s_spill_ckpt_buf);
    if (rt->d_kv12_any_ovf) cudaFree(rt->d_kv12_any_ovf);
    if (rt->h_kv12_any_ovf) cudaFreeHost(rt->h_kv12_any_ovf);
    if (rt->d_seq_block_tables) cudaFree(rt->d_seq_block_tables);
    if (rt->d_ms_meta) { cudaFree(rt->d_ms_meta); rt->d_ms_meta = nullptr; }
    if (rt->h_ms_meta) { cudaFreeHost(rt->h_ms_meta); rt->h_ms_meta = nullptr; }
    if (rt->d_ms_b_accepted) cudaFree(rt->d_ms_b_accepted);
    if (rt->d_swa_k_ptrs) cudaFree(rt->d_swa_k_ptrs);
    if (rt->d_swa_v_ptrs) cudaFree(rt->d_swa_v_ptrs);
    if (rt->d_tree_k_local_ptrs) cudaFree(rt->d_tree_k_local_ptrs);
    if (rt->d_tree_v_local_ptrs) cudaFree(rt->d_tree_v_local_ptrs);
    for (int l = 0; l < 24; ++l) {
        for (int p = 0; p < 5; ++p) {
            if (rt->d_attn_a_tbl[l][p]) cudaFree(rt->d_attn_a_tbl[l][p]);
            if (rt->d_attn_b_tbl[l][p]) cudaFree(rt->d_attn_b_tbl[l][p]);
        }
    }
    for (int i = 0; i < 12; ++i) {
        for (int c = 0; c < 4; ++c) {
            for (int p = 0; p < 3; ++p) {
                if (rt->d_ctrl_a_tbl[i][c][p]) cudaFree(rt->d_ctrl_a_tbl[i][c][p]);
                if (rt->d_ctrl_b_tbl[i][c][p]) cudaFree(rt->d_ctrl_b_tbl[i][c][p]);
            }
        }
    }
    if (rt->d_lora_attn_scales) cudaFree(rt->d_lora_attn_scales);
    if (rt->d_lora_ctrl_scales) cudaFree(rt->d_lora_ctrl_scales);
    if (rt->d_lora_attn_ranks) cudaFree(rt->d_lora_attn_ranks);
    if (rt->d_lora_ctrl_ranks) cudaFree(rt->d_lora_ctrl_ranks);
    for (int p = 0; p < RT_PHYS_LAYERS; ++p) {
        if (rt->layers[p].rel_logits_proj_t) {
            cudaFree(rt->layers[p].rel_logits_proj_t);
            rt->layers[p].rel_logits_proj_t = nullptr;
        }
        if (rt->layers[p].has_pal4) {
            scalepal4_destroy(&rt->layers[p].w13_pal4);
            scalepal4_destroy(&rt->layers[p].w2_pal4);
            rt->layers[p].has_pal4 = false;
        }
        if (rt->layers[p].mxsp2_owner) cudaFree(rt->layers[p].mxsp2_owner);
        if (rt->layers[p].has_ep3) {
            exppal3_destroy(&rt->layers[p].w13_ep3);
            exppal3_destroy(&rt->layers[p].w2_ep3);
            rt->layers[p].has_ep3 = false;
        }
        sector_destroy_layer_bank(&rt->layers[p].sector);
    }
    if (rt->sector_scratch) {
        sector_scratch_destroy(rt->sector_scratch);
        rt->sector_scratch = nullptr;
    }
    for (int v = 0; v < RT_VISITS; ++v) {
        if (rt->d_tree_k_stage[v]) cudaFree(rt->d_tree_k_stage[v]);
        if (rt->d_tree_v_stage[v]) cudaFree(rt->d_tree_v_stage[v]);
    }
    if (rt->pf_scratch) prefill_scratch_destroy(rt->pf_scratch);
    if (rt->vision) inkling::vision_destroy(rt->vision);
    if (rt->d_vis_embeds) cudaFree(rt->d_vis_embeds);
    if (rt->d_vis_pos) cudaFree(rt->d_vis_pos);
    if (rt->tc_moe_scratch) inkling::tc_moe_small_scratch_destroy(rt->tc_moe_scratch);
    for (auto& kv : rt->pf_lt_cache) {
        if (kv.second.valid) {
            if (kv.second.op) cublasLtMatmulDescDestroy(kv.second.op);
            if (kv.second.A) cublasLtMatrixLayoutDestroy(kv.second.A);
            if (kv.second.B) cublasLtMatrixLayoutDestroy(kv.second.B);
            if (kv.second.C) cublasLtMatrixLayoutDestroy(kv.second.C);
        }
    }
    rt->pf_lt_cache.clear();
    if (rt->cublas_lt) cublasLtDestroy(rt->cublas_lt);
    if (rt->cublas) cublasDestroy(rt->cublas);
    if (rt->d_cublas_ws) cudaFree(rt->d_cublas_ws);
    cudaStreamDestroy(rt->stream);
    delete[] rt->lora_slots;
    delete rt;
}

// ===========================================================================
// R15: Batched M=1..=16 CUDA-Graph-Capturable 48-Visit Runtime + DFlash2
// ===========================================================================
namespace inkling {

static void batch_apply_lora_if_active(
    InklingRuntimeHandle* rt,
    int M, int active_slot,
    const __nv_bfloat16* x_bf16, __nv_bfloat16* y_bf16,
    __nv_bfloat16* a_ptr, __nv_bfloat16* b_ptr,
    float scale, int in_f, int out_f, int rank
) {
    if (active_slot < 0 || rt->inplace_merged_slot == active_slot || !a_ptr || !b_ptr) return;
    launch_batch_lora_direct_sgmv(
        x_bf16, y_bf16, a_ptr, b_ptr, rt->d_b_lora_mid, scale, M, in_f, out_f, rank, rt->stream);
}

static void batch_run_loop_control(
    InklingRuntimeHandle* rt,
    int M, int phys_layer, int ctrl_idx, int active_slot,
    const float* cur_f32, const float* msg_f32, float* out_f32
) {
    const auto& L = rt->layers[phys_layer];
    int core_i = phys_layer - 6;
    const LoraSlotGpu* ls = (active_slot >= 0) ? &rt->lora_slots[active_slot] : nullptr;
    bool apply_lora = (ls && ls->loaded && active_slot >= 0 && rt->inplace_merged_slot != active_slot);

    batch_concat_two_rmsnorm_bf16_kernel<<<dim3(2, M), 256, 0, rt->stream>>>(cur_f32, msg_f32, rt->d_b_ctrl_in, M);
    launch_batch_loop_ctrl_down_1warp(rt->d_b_ctrl_in, L.ctrl_down[ctrl_idx], rt->d_b_ctrl_mid, M, rt->stream);
    if (apply_lora) {
        // Apply `down` LoRA BEFORE base `forget` and `gain` GEMMs consume `d_b_ctrl_mid`.
        inkling_cuda_lora_loop_ctrl_fused_batch_bf16(
            rt->d_b_ctrl_in, nullptr, rt->d_b_ctrl_mid, nullptr, nullptr,
            ls->ctrl_a[core_i][ctrl_idx][0], ls->ctrl_b[core_i][ctrl_idx][0],
            nullptr, nullptr, nullptr, nullptr,
            ls->ctrl_scale, active_slot, M, 4608, 64, RT_HIDDEN, ls->ctrl_rank, rt->stream);
        launch_dense_gemm_bf16(rt->d_b_ctrl_mid, L.ctrl_forget[ctrl_idx], rt->d_b_ctrl_f, M, RT_HIDDEN, 64, 1, rt->stream);
        launch_dense_gemm_bf16(rt->d_b_ctrl_mid, L.ctrl_gain[ctrl_idx], rt->d_b_ctrl_g, M, RT_HIDDEN, 64, 1, rt->stream);
        // Fuse `{forget, gain}` LoRA in 1 launch reading shared `d_b_ctrl_mid` once in SMEM.
        inkling_cuda_lora_loop_ctrl_fused_batch_bf16(
            nullptr, rt->d_b_ctrl_mid, nullptr, rt->d_b_ctrl_f, rt->d_b_ctrl_g,
            nullptr, nullptr,
            ls->ctrl_a[core_i][ctrl_idx][1], ls->ctrl_b[core_i][ctrl_idx][1],
            ls->ctrl_a[core_i][ctrl_idx][2], ls->ctrl_b[core_i][ctrl_idx][2],
            ls->ctrl_scale, active_slot, M, 0, 64, RT_HIDDEN, ls->ctrl_rank, rt->stream);
        int n = M * RT_HIDDEN;
        apply_loop_control_f32_kernel<<<((n + 3) / 4 + 255) / 256, 256, 0, rt->stream>>>(
            cur_f32, msg_f32, rt->d_b_ctrl_f, rt->d_b_ctrl_g, out_f32, n);
    } else {
        launch_batch_fused_loop_ctrl_fg_apply(
            rt->d_b_ctrl_mid, L.ctrl_forget[ctrl_idx], L.ctrl_gain[ctrl_idx],
            cur_f32, msg_f32, out_f32, M, rt->stream);
    }
}

static void batch_run_visit(
    InklingRuntimeHandle* rt,
    int M, int visit, int phys, int pass_idx,
    int global_splits, int swa_splits,
    int active_slot, int capture_sconv_hist,
    int& num_blocks,
    float* cur_in_ovr = nullptr,
    float* cur_out_ovr = nullptr,
    float* blocks_ovr = nullptr
) {
    float* cur_in = cur_in_ovr ? cur_in_ovr : rt->d_b_cur;
    float* cur_out = cur_out_ovr ? cur_out_ovr : rt->d_b_cur;
    float* blocks_p = blocks_ovr ? blocks_ovr : rt->d_b_blocks;
    const auto& L = rt->layers[phys];
    const LoraSlotGpu* ls = (active_slot >= 0) ? &rt->lora_slots[active_slot] : nullptr;
    bool is_global = L.is_global;
    size_t m_hid_bytes = (size_t)M * RT_HIDDEN * sizeof(float);

    // Capture target feature taps BEFORE visits {5, 23, 41} (exact SGLang inkling2.py _capture semantics!)
    if (visit == 5) {
        cudaMemcpyAsync(rt->d_t_feats + (size_t)0 * M * RT_HIDDEN, cur_in, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    } else if (visit == 23) {
        cudaMemcpyAsync(rt->d_t_feats + (size_t)1 * M * RT_HIDDEN, cur_in, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    } else if (visit == 41) {
        cudaMemcpyAsync(rt->d_t_feats + (size_t)2 * M * RT_HIDDEN, cur_in, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    }

    // 1. Attention Residuals DepthMix + 2. Cross-pass loop control + 3. Input RMSNorm
    // R20.6: fuse DepthMix + RMSNorm directly into d_b_norm_q on pass-0 non-global visits!
    const __nv_bfloat16* bx_k = rt->d_b_norm_q;
    const __nv_bfloat16* bx_v = rt->d_b_norm_q;
    if (phys > 0 && !is_global && pass_idx == 0) {
        batch_depth_mix_rmsnorm_bf16_kernel<<<M, 256, 0, rt->stream>>>(
            blocks_p, cur_in, rt->attn_res_attn_q[phys - 1], L.attn_norm,
            rt->d_b_norm_q, num_blocks, M, RT_HIDDEN);
    } else {
        float* inp_q = cur_in;
        float* inp_k = cur_in;
        float* inp_v = cur_in;
        if (phys > 0) {
            int q_cnt = is_global ? 3 : 1;
            batch_depth_mix_kernel<<<dim3(q_cnt, M), 256, 0, rt->stream>>>(
                blocks_p, cur_in, rt->attn_res_attn_q[phys - 1], rt->d_b_mixed,
                num_blocks, q_cnt, M, RT_HIDDEN);
            inp_q = rt->d_b_mixed;
            inp_k = is_global ? (rt->d_b_mixed + (size_t)M * RT_HIDDEN) : rt->d_b_mixed;
            inp_v = is_global ? (rt->d_b_mixed + (size_t)2 * M * RT_HIDDEN) : rt->d_b_mixed;
        }
        bool apply_lora = (ls && ls->loaded && active_slot >= 0 && rt->inplace_merged_slot != active_slot);
        if (pass_idx > 0 && !apply_lora) {
            // R20.9e: 3-way batched attention loop control + RMSNorm (-192 launches/step, bit-exact!).
            const float* m0 = rt->d_b_msgs;
            const float* m1 = rt->d_b_msgs + (size_t)M * RT_HIDDEN;
            const float* m2 = rt->d_b_msgs + (size_t)2 * M * RT_HIDDEN;
            float* o0 = rt->d_b_ctrl_out;
            float* o1 = rt->d_b_ctrl_out + (size_t)M * RT_HIDDEN;
            float* o2 = rt->d_b_ctrl_out + (size_t)2 * M * RT_HIDDEN;
            batch_concat_two_rmsnorm_bf16_3way_kernel<<<dim3(2, M, 3), 256, 0, rt->stream>>>(
                inp_q, inp_k, inp_v, m0, m1, m2, rt->d_b_ctrl_in, M);
            launch_batch_loop_ctrl_down_1warp_3way(
                rt->d_b_ctrl_in, L.ctrl_down[0], L.ctrl_down[1], L.ctrl_down[2], rt->d_b_ctrl_mid, M, rt->stream);
            launch_batch_fused_loop_ctrl_fg_apply_3way(
                rt->d_b_ctrl_mid,
                L.ctrl_forget[0], L.ctrl_forget[1], L.ctrl_forget[2],
                L.ctrl_gain[0], L.ctrl_gain[1], L.ctrl_gain[2],
                inp_q, inp_k, inp_v, m0, m1, m2, rt->d_b_ctrl_out, M, rt->stream);
            const __nv_bfloat16* g0 = is_global ? L.q_input_norm : L.attn_norm;
            const __nv_bfloat16* g1 = is_global ? L.k_input_norm : L.attn_norm;
            const __nv_bfloat16* g2 = is_global ? L.v_input_norm : L.attn_norm;
            batch_rms_norm_f32_to_bf16_3way_kernel<<<dim3(M, 3), 256, 0, rt->stream>>>(
                o0, o1, o2, g0, g1, g2, rt->d_b_norm_q, rt->d_b_norm_k, rt->d_b_norm_v, M, RT_HIDDEN);
            bx_k = rt->d_b_norm_k;
            bx_v = rt->d_b_norm_v;
        } else {
            if (pass_idx > 0) {
                float* c_q = rt->d_b_mixed;
                float* c_k = rt->d_b_mixed + (size_t)M * RT_HIDDEN;
                float* c_v = rt->d_b_mixed + (size_t)2 * M * RT_HIDDEN;
                batch_run_loop_control(rt, M, phys, 1, active_slot, inp_k, rt->d_b_msgs + (size_t)M * RT_HIDDEN, c_k);
                batch_run_loop_control(rt, M, phys, 2, active_slot, inp_v, rt->d_b_msgs + (size_t)2 * M * RT_HIDDEN, c_v);
                batch_run_loop_control(rt, M, phys, 0, active_slot, inp_q, rt->d_b_msgs, c_q);
                inp_q = c_q; inp_k = c_k; inp_v = c_v;
            }
            if (!is_global) {
                batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_q, L.attn_norm, rt->d_b_norm_q, M, RT_HIDDEN);
                if (pass_idx > 0) {
                    batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_k, L.attn_norm, rt->d_b_norm_k, M, RT_HIDDEN);
                    batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_v, L.attn_norm, rt->d_b_norm_v, M, RT_HIDDEN);
                    bx_k = rt->d_b_norm_k;
                    bx_v = rt->d_b_norm_v;
                }
            } else {
                batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_q, L.q_input_norm, rt->d_b_norm_q, M, RT_HIDDEN);
                batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_k, L.k_input_norm, rt->d_b_norm_k, M, RT_HIDDEN);
                batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_v, L.v_input_norm, rt->d_b_norm_v, M, RT_HIDDEN);
                bx_k = rt->d_b_norm_k;
                bx_v = rt->d_b_norm_v;
            }
        }
    }

    // 4. Fused 6-Projection Dense GEMM (R213: cuBLAS BF16 Tensor Cores for M>=64; PICO12 otherwise)
    bool use_cublas_dense = (M >= rt->cublas_dense_min_m && rt->cublas != nullptr);
    bool use_p12 = (!use_cublas_dense && rt->use_pico12 && rt->inplace_merged_slot < 0);
    if (use_cublas_dense) {
        // rt->cublas is bound exclusively to rt->stream at handle creation; avoid redundant
        // cublasSetStream() calls which reset cuBLAS workspace binding.
        int g_rc = pf_cublas_gemm_bf16(rt->cublas, rt->d_b_norm_q, L.wq, rt->d_b_q, M, RT_Q_DIM, RT_HIDDEN, 1.0f, 0.0f);
        if (g_rc == 0) g_rc = pf_cublas_gemm_bf16(rt->cublas, bx_k, L.wk, rt->d_b_k, M, RT_KV_DIM, RT_HIDDEN, 1.0f, 0.0f);
        if (g_rc == 0) g_rc = pf_cublas_gemm_bf16(rt->cublas, bx_v, L.wv, rt->d_b_v, M, RT_KV_DIM, RT_HIDDEN, 1.0f, 0.0f);
        if (g_rc == 0) g_rc = pf_cublas_gemm_bf16(rt->cublas, rt->d_b_norm_q, L.wr, rt->d_b_r, M, RT_REL_DIM, RT_HIDDEN, 1.0f, 0.0f);
        if (g_rc == 0) g_rc = pf_cublas_gemm_bf16(rt->cublas, rt->d_b_norm_q, L.gate_attn, rt->d_b_gate, M, RT_Q_DIM, RT_HIDDEN, 1.0f, 0.0f);
        if (g_rc == 0) g_rc = pf_cublas_gemm_bf16(rt->cublas, rt->d_b_norm_q, L.attn_sink_proj, rt->d_b_sinks, M, RT_Q_HEADS, RT_HIDDEN, 1.0f, 0.0f);
        if (g_rc != 0) {
            fprintf(stderr, "[ERROR] batch dense 6-proj cuBLAS failed (rc=%d, M=%d)\n", g_rc, M);
            use_cublas_dense = false;
            launch_batch_fused_attn_6proj(
                rt->d_b_norm_q, bx_k, bx_v,
                L.wq, L.wk, L.wv, L.wr, L.gate_attn, L.attn_sink_proj,
                rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_r, rt->d_b_gate, rt->d_b_sinks,
                M, rt->stream);
        }
    } else if (use_p12) {
        launch_batch_fused_attn_6proj_pico12(
            rt->d_b_norm_q, bx_k, bx_v,
            L.wq_p12, L.wk_p12, L.wv_p12, L.wr_p12, L.gate_attn_p12, L.attn_sink_proj,
            rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_r, rt->d_b_gate, rt->d_b_sinks,
            M, rt->stream);
    } else {
        launch_batch_fused_attn_6proj(
            rt->d_b_norm_q, bx_k, bx_v,
            L.wq, L.wk, L.wv, L.wr, L.gate_attn, L.attn_sink_proj,
            rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_r, rt->d_b_gate, rt->d_b_sinks,
            M, rt->stream);
    }

    if (ls && ls->loaded && active_slot >= 0 && rt->inplace_merged_slot != active_slot) {
        inkling_cuda_lora_qkvg_fused_batch_bf16(
            rt->d_b_norm_q, bx_k, bx_v,
            rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_gate,
            ls->attn_a[phys][0], ls->attn_b[phys][0],
            ls->attn_a[phys][1], ls->attn_b[phys][1],
            ls->attn_a[phys][2], ls->attn_b[phys][2],
            ls->attn_a[phys][3], ls->attn_b[phys][3],
            ls->attn_scale, active_slot, M, RT_HIDDEN, ls->attn_rank, rt->stream);
    }

    // 5. Batched Causal SConv4 on K & V (with exact per-step history snapshots if capture_sconv_hist!)
    float* st_visit = rt->sconv_state[visit];
    float* hist_base = capture_sconv_hist ? rt->d_sconv_hist[visit] : nullptr;
    float* hist_k = hist_base ? hist_base : nullptr;
    float* hist_v = hist_base ? (hist_base + (size_t)M * RT_KV_DIM * 3) : nullptr;
    float* hist_a = hist_base ? (hist_base + (size_t)M * (2 * RT_KV_DIM) * 3) : nullptr;
    float* hist_m = hist_base ? (hist_base + (size_t)M * (2 * RT_KV_DIM + RT_HIDDEN) * 3) : nullptr;

    if (is_global) {
        launch_dense_gemm_bf16(bx_k, L.k_sconv_proj, rt->d_b_dyn_bf16, M, 32, RT_HIDDEN, 1, rt->stream);
        bf16_to_f32_kernel<<<(M * 32 + 31) / 32, 32, 0, rt->stream>>>(rt->d_b_dyn_bf16, rt->d_b_dyn_f32, M * 32);
        batch_sconv4_causal_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_b_k, L.k_sconv, rt->d_b_dyn_f32, st_visit, hist_k, rt->d_b_k_conv, M, RT_KV_DIM, RT_KV_HEADS, 1.0f / 3.0f);

        launch_dense_gemm_bf16(bx_v, L.v_sconv_proj, rt->d_b_dyn_bf16, M, 32, RT_HIDDEN, 1, rt->stream);
        bf16_to_f32_kernel<<<(M * 32 + 31) / 32, 32, 0, rt->stream>>>(rt->d_b_dyn_bf16, rt->d_b_dyn_f32, M * 32);
        batch_sconv4_causal_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_b_v, L.v_sconv, rt->d_b_dyn_f32, st_visit + RT_KV_DIM * 3, hist_v, rt->d_b_v_conv, M, RT_KV_DIM, RT_KV_HEADS, 1.0f / 3.0f);

        // 6. QK/R L2-Clip (with device pos_base -> CUDA Graph safe!) + V RMSNorm
        batch_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, M), 128, 0, rt->stream>>>(
            rt->d_b_q, L.q_l2_clip, RT_QK_CLIP, rt->d_b_pos_base, 1, M, RT_Q_HEADS, RT_HEAD_DIM);
        batch_head_scale_l2_clip_kernel<<<dim3(RT_KV_HEADS, M), 128, 0, rt->stream>>>(
            rt->d_b_k_conv, nullptr, RT_QK_CLIP, rt->d_b_pos_base, 0, M, RT_KV_HEADS, RT_HEAD_DIM);
        batch_head_rmsnorm_no_gamma_kernel<<<dim3(RT_KV_HEADS, M), 128, 0, rt->stream>>>(
            rt->d_b_v_conv, M, RT_KV_HEADS, RT_HEAD_DIM);
        batch_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, M), 32, 0, rt->stream>>>(
            rt->d_b_r, L.rel_l2_clip, RT_REL_CLIP, rt->d_b_pos_base, 1, M, RT_Q_HEADS, RT_D_REL);

        // 7. Relative bias minus sinks (clamped to active window!)
        batch_compute_rel_bias_kernel<<<dim3((1025 + 127) / 128, RT_Q_HEADS, M), 128, 0, rt->stream>>>(
            rt->d_b_r, L.rel_logits_proj, rt->d_b_sinks, rt->d_b_pos_base, rt->d_b_rel_bias, M);

        // 8. Write KV + Shared-KV Paged GQA-3 Split Attention (mr2..mr8, BF16 or lossless KV12S!)
        int g_slot = visit / 6;
        if (rt->use_kv12s) {
            batch_write_kv12s_kernel<<<dim3(8, M), 64, 0, rt->stream>>>(
                rt->d_b_k_conv, rt->d_b_v_conv,
                rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                rt->global_k_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                rt->global_v_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                rt->max_kv12_spill_slots,
                rt->d_block_table, rt->d_b_pos_base, M);
            launch_batch_causal_attn_kv12s_stage1(
                rt->d_b_q, rt->d_b_rel_bias,
                rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                rt->d_block_table, rt->d_b_pos_base, global_splits, M,
                rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, rt->stream);
        } else {
            batch_write_kv_kernel<<<dim3((RT_KV_DIM + 255) / 256, M), 256, 0, rt->stream>>>(
                rt->d_b_k_conv, rt->d_b_v_conv, rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
                rt->d_block_table, rt->d_b_pos_base, 0, M);
            launch_batch_causal_attn_split_stage1(
                rt->d_b_q, rt->d_b_rel_bias, rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
                rt->d_block_table, rt->d_b_pos_base, 0, global_splits, M,
                rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, rt->stream);
        }
        batch_causal_attn_split_stage2<<<dim3(24, M), 128, 0, rt->stream>>>(
            rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, global_splits, rt->d_b_attn_out, rt->d_b_gate);
    } else {
        // R20.8b: Fused SWA K/V prologue (SConv4 + BF16 round + L2-clip/RMSNorm + ring write in 1 launch!)
        const float inv_s5 = 1.0f / sqrtf(5.0f);
        int l_slot = (visit / 6) * 5 + (visit % 6);
        batch_sconv4_kv_norm_write_swa_kernel<<<16, 128, 0, rt->stream>>>(
            rt->d_b_k, rt->d_b_v, L.k_sconv, L.v_sconv,
            st_visit, st_visit + RT_KV_DIM * 3, hist_k, hist_v,
            rt->swa_k_ring[l_slot], rt->swa_v_ring[l_slot],
            rt->d_b_pos_base, inv_s5, RT_QK_CLIP, M);
        batch_q_r_scale_l2_clip_swa_kernel<<<dim3(RT_Q_HEADS, M), 128, 0, rt->stream>>>(
            rt->d_b_q, L.q_l2_clip, RT_QK_CLIP, rt->d_b_r, L.rel_l2_clip, RT_REL_CLIP,
            M, RT_Q_HEADS, RT_HEAD_DIM, RT_D_REL);
        batch_compute_rel_bias_kernel<<<dim3((1025 + 127) / 128, RT_Q_HEADS, M), 128, 0, rt->stream>>>(
            rt->d_b_r, L.rel_logits_proj, rt->d_b_sinks, rt->d_b_pos_base, rt->d_b_rel_bias, M);
        launch_batch_causal_attn_split_stage1(
            rt->d_b_q, rt->d_b_rel_bias, rt->swa_k_ring[l_slot], rt->swa_v_ring[l_slot],
            nullptr, rt->d_b_pos_base, 1, swa_splits, M,
            rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, rt->stream);
        batch_causal_attn_split_stage2<<<dim3(24, M), 128, 0, rt->stream>>>(
            rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, swa_splits, rt->d_b_attn_out, rt->d_b_gate);
    }

    // 9. Wo (sigmoid gate folded into stage2!) + Fused Post-Attn SConv4 & Residual Add
    if (use_cublas_dense) {
        int wo_rc = pf_cublas_gemm_bf16(rt->cublas, rt->d_b_attn_out, L.wo, rt->d_b_wo_out, M, RT_HIDDEN, RT_Q_DIM, 1.0f, 0.0f);
        if (wo_rc != 0) {
            fprintf(stderr, "[ERROR] batch Wo cuBLAS failed (rc=%d, M=%d); falling back to BF16 kernel\n", wo_rc, M);
            launch_dense_gemm_bf16(rt->d_b_attn_out, L.wo, rt->d_b_wo_out, M, RT_HIDDEN, RT_Q_DIM, 1, rt->stream);
        }
    } else if (use_p12) {
        launch_batch_dense_gemm_pico12(rt->d_b_attn_out, L.wo_p12, rt->d_b_wo_out, M, rt->stream);
    } else {
        launch_dense_gemm_bf16(rt->d_b_attn_out, L.wo, rt->d_b_wo_out, M, RT_HIDDEN, RT_Q_DIM, 1, rt->stream);
    }
    if (ls && ls->loaded) {
        batch_apply_lora_if_active(rt, M, active_slot, rt->d_b_attn_out, rt->d_b_wo_out, ls->attn_a[phys][4], ls->attn_b[phys][4], ls->attn_scale, RT_Q_DIM, RT_HIDDEN, ls->attn_rank);
    }
    const float inv_s5 = 1.0f / sqrtf(5.0f);
    // 10. AttnRes block boundary or in-place residual add (fused into SConv4!)
    int attn_add_a = 1;
    if (phys % 6 == 0) {
        batch_rms_norm_f32_to_f32_kernel<<<M, 256, 0, rt->stream>>>(
            cur_in, blocks_p + (size_t)num_blocks * M * RT_HIDDEN, M, RT_HIDDEN);
        num_blocks++;
        attn_add_a = 0;
    }
    batch_sconv4_causal_residual_add_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_b_wo_out, L.attn_sconv, nullptr, st_visit + (2 * RT_KV_DIM) * 3, hist_a,
        cur_out, attn_add_a, M, RT_HIDDEN, 1, inv_s5);

    // 11. Batched MoE FFN (Grouped NVFP4 for layers 0..19, MXFP8 for layers 20..23; zero D2D copy!)
    if (pass_idx == 0) {
        batch_depth_mix_rmsnorm_bf16_kernel<<<M, 256, 0, rt->stream>>>(
            blocks_p, cur_out, rt->attn_res_mlp_q[phys], L.mlp_norm,
            rt->d_b_norm_q, num_blocks, M, RT_HIDDEN);
    } else {
        batch_depth_mix_kernel<<<dim3(1, M), 256, 0, rt->stream>>>(
            blocks_p, cur_out, rt->attn_res_mlp_q[phys], rt->d_b_mixed,
            num_blocks, 1, M, RT_HIDDEN);
        batch_run_loop_control(rt, M, phys, 3, active_slot, rt->d_b_mixed, rt->d_b_msgs + (size_t)3 * M * RT_HIDDEN, rt->d_b_mixed + (size_t)M * RT_HIDDEN);
        batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(rt->d_b_mixed + (size_t)M * RT_HIDDEN, L.mlp_norm, rt->d_b_norm_q, M, RT_HIDDEN);
    }

    batch_moe_router_logits_kernel<<<dim3(32, M), 128, 0, rt->stream>>>(
        rt->d_b_norm_q, L.mlp_gate_w, L.mlp_gate_bias, rt->d_b_router_sig, rt->d_b_router_sel, M);
    batch_moe_router_select_top8_kernel<<<M, 32, 0, rt->stream>>>(
        rt->d_b_router_sig, rt->d_b_router_sel, rt->d_b_top8_ids, rt->d_b_top8_w, M);

    if (rt->sector_scratch && M >= rt->sector_min_m && M <= rt->sector_max_m &&
        (L.is_mxfp8 ? L.sector.has_mxfp8 : L.sector.has_nvfp4)) {
        sector_launch_layer(
            rt->sector_scratch, L.sector, L.is_mxfp8, rt->sector_skip, rt->sector_det,
            rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
            rt->d_b_moe_out, M, rt->stream);
    } else if (M >= rt->tc_moe_min_m && M <= InklingRuntimeHandle::MAX_BM && rt->tc_moe_scratch &&
        !(L.is_mxfp8 && (L.has_ep3 || !rt->tc_moe_mxfp8))) {
        inkling::pf_run_moe_from_top8_pal4(
            rt->tc_moe_scratch, rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w, L.is_mxfp8,
            L.w13_fp4, L.w13_scale, L.has_pal4 ? &L.w13_pal4 : nullptr, L.w13_amax, L.w13_outer_denom,
            L.w2_fp4, L.w2_scale, L.has_pal4 ? &L.w2_pal4 : nullptr, L.w2_amax, L.w2_outer_denom,
            rt->d_b_moe_out, M, rt->stream);
    } else if (L.is_mxfp8) {
        if (L.has_ep3) {
            inkling_cuda_mxfp8_moe_layer_exppal3(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_ep3.d_pal, L.w13_ep3.d_sm4, L.w13_ep3.d_exp3, L.w13_ep3.d_row_esc_off, L.w13_ep3.d_esc_pairs, L.mx13,
                L.w2_ep3.d_pal, L.w2_ep3.d_sm4, L.w2_ep3.d_exp3, L.w2_ep3.d_row_esc_off, L.w2_ep3.d_esc_pairs, L.mx2,
                rt->d_b_moe_out, M, rt->stream);
        } else {
            inkling_cuda_mxfp8_moe_layer(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_fp4, L.mx13, L.w2_fp4, L.mx2,
                rt->d_b_moe_out, M, rt->stream);
        }
    } else {
        if (L.has_pal4) {
            const int w13t = L.w13_pal4.d_nibbles_t ? 1 : 0;
            const int w2t = L.w2_pal4.d_nibbles_t ? 1 : 0;
            inkling_cuda_nvfp4_moe_layer_pal4_wt(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_fp4, L.w13_pal4.d_pal, w13t ? L.w13_pal4.d_nibbles_t : L.w13_pal4.d_nibbles,
                L.w13_pal4.d_row_esc_off, L.w13_pal4.d_esc_pairs, L.w13_amax, L.w13_outer_denom,
                L.w2_fp4, L.w2_pal4.d_pal, w2t ? L.w2_pal4.d_nibbles_t : L.w2_pal4.d_nibbles,
                L.w2_pal4.d_row_esc_off, L.w2_pal4.d_esc_pairs, L.w2_amax, L.w2_outer_denom,
                rt->d_b_moe_out, M, w13t, w2t, rt->stream);
        } else {
            inkling_cuda_nvfp4_moe_layer(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_fp4, L.w13_scale, L.w13_amax, L.w13_outer_denom,
                L.w2_fp4, L.w2_scale, L.w2_amax, L.w2_outer_denom,
                rt->d_b_moe_out, M, 2, rt->stream);
        }
    }

    batch_sconv4_causal_residual_add_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_b_moe_out, L.mlp_sconv, nullptr, st_visit + (2 * RT_KV_DIM + RT_HIDDEN) * 3, hist_m,
        cur_out, 1, M, RT_HIDDEN, 1, inv_s5);
}

// Convert final BF16 norm output [M, 2304] -> F32 [M, 2304] for tap 3 (visit 48)
__global__ void copy_bf16_to_f32_kernel(const __nv_bfloat16* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// Emit full 48-visit batched graph body onto rt->stream (100% CUDA Graph capturable!)
static void emit_batch_48visit_graph_body(
    InklingRuntimeHandle* rt,
    int M, int global_splits, int swa_splits,
    int adapter_slot, int compute_logits, int capture_sconv_hist
) {
    size_t m_hid_bytes = (size_t)M * RT_HIDDEN * sizeof(float);
    batch_embed_rmsnorm_f32_kernel<<<M, 256, 0, rt->stream>>>(rt->embed, rt->embed_norm, rt->d_b_toks, rt->d_b_cur, M);

    int num_blocks = 0;
    int visit = 0;

    for (int il = 0; il < 6; ++il) {
        batch_run_visit(rt, M, visit++, il, 0, global_splits, swa_splits, adapter_slot, capture_sconv_hist, num_blocks);
    }

    int prelude_nblk = num_blocks;
    const bool use_dec_bank_alias = dec_bank_alias_enabled() && (prelude_nblk == 1) && rt->d_b_prelude && rt->d_b_bank && rt->d_b_bank_out;
    if (use_dec_bank_alias) {
        // R258: Block 0 is immutable after prelude; copy B0 once into d_b_bank[0]
        // and ping-pong (cur_in, cur_out, blocks, bank, bank_out) -> 1 D2D copy vs 10!
        cudaMemcpyAsync(rt->d_b_bank, rt->d_b_blocks, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    } else {
        cudaMemcpyAsync(rt->d_b_prelude, rt->d_b_cur, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
        cudaMemcpyAsync(rt->d_b_prelude_blk, rt->d_b_blocks, (size_t)prelude_nblk * m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    }

    for (int pass = 0; pass < 3; ++pass) {
        int bank_n = 0;
        float* pass_cur_in = rt->d_b_cur;
        float* pass_cur_out = rt->d_b_cur;
        float* pass_blocks = rt->d_b_blocks;
        float* pass_bank = rt->d_b_bank;
        float* pass_bank_out = rt->d_b_bank_out;
        if (use_dec_bank_alias) {
            if (pass == 0) {
                pass_cur_in = rt->d_b_cur;
                pass_cur_out = rt->d_b_prelude;
                pass_blocks = rt->d_b_blocks;
            } else if (pass == 1) {
                bank_n = num_blocks - (prelude_nblk + 1);
                num_blocks = prelude_nblk;
                pass_cur_in = rt->d_b_cur;
                pass_cur_out = rt->d_b_bank_out;
                pass_blocks = rt->d_b_bank;
                pass_bank = rt->d_b_blocks + (size_t)(prelude_nblk + 1) * M * RT_HIDDEN;
                pass_bank_out = rt->d_b_prelude;
            } else {
                bank_n = num_blocks - (prelude_nblk + 1);
                num_blocks = prelude_nblk;
                pass_cur_in = rt->d_b_cur;
                pass_cur_out = rt->d_b_cur;
                pass_blocks = rt->d_b_blocks;
                pass_bank = rt->d_b_bank + (size_t)(prelude_nblk + 1) * M * RT_HIDDEN;
                pass_bank_out = rt->d_b_bank_out;
            }
        } else if (pass > 0) {
            bank_n = num_blocks - (prelude_nblk + 1);
            if (bank_n > 0) {
                cudaMemcpyAsync(rt->d_b_bank, rt->d_b_blocks + (size_t)(prelude_nblk + 1) * M * RT_HIDDEN,
                    (size_t)bank_n * m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            }
            cudaMemcpyAsync(rt->d_b_bank_out, rt->d_b_cur, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(rt->d_b_cur, rt->d_b_prelude, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(rt->d_b_blocks, rt->d_b_prelude_blk, (size_t)prelude_nblk * m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            num_blocks = prelude_nblk;
        }
        for (int ip = 6; ip < 18; ++ip) {
            if (pass > 0) {
                batch_depth_mix_kernel<<<dim3(4, M), 256, 0, rt->stream>>>(
                    pass_bank, pass_bank_out, rt->loop_msg_q[ip - 6], rt->d_b_msgs,
                    bank_n, 4, M, RT_HIDDEN);
            }
            if (use_dec_bank_alias) {
                batch_run_visit(rt, M, visit++, ip, pass, global_splits, swa_splits, adapter_slot, capture_sconv_hist, num_blocks,
                    (ip == 6) ? pass_cur_in : pass_cur_out, pass_cur_out, pass_blocks);
            } else {
                batch_run_visit(rt, M, visit++, ip, pass, global_splits, swa_splits, adapter_slot, capture_sconv_hist, num_blocks);
            }
        }
    }

    for (int il = 18; il < 24; ++il) {
        batch_run_visit(rt, M, visit++, il, 0, global_splits, swa_splits, adapter_slot, capture_sconv_hist, num_blocks);
    }

    // Final DepthMix + Norm (ALWAYS compute so tap 3 / visit 48 is populated for DFlash2!)
    batch_depth_mix_rmsnorm_bf16_kernel<<<M, 256, 0, rt->stream>>>(
        rt->d_b_blocks, rt->d_b_cur, rt->attn_res_output_q, rt->final_norm,
        rt->d_b_norm_q, num_blocks, M, RT_HIDDEN);
    copy_bf16_to_f32_kernel<<<(M * RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_b_norm_q, rt->d_t_feats + (size_t)3 * M * RT_HIDDEN, M * RT_HIDDEN);

    if (compute_logits) {
        if (rt->use_cert_i4 && rt->unembed_i4_q) {
            launch_batch_certified_lm_head_argmax_i4(
                rt->d_b_norm_q, rt->unembed,
                rt->unembed_i4_q, rt->unembed_i4_sc, rt->unembed_i4_rt, rt->unembed_i4_nv,
                rt->d_b_logits, rt->d_b_cert_max_lb,
                rt->d_b_cert_cands, rt->d_b_cert_cnt,
                rt->d_b_cert_part_v, rt->d_b_cert_part_id,
                rt->d_b_cert_done_cnt, rt->d_b_argmax_out,
                M, rt->stream);
        } else {
            launch_batch_certified_lm_head_argmax(
                rt->d_b_norm_q, rt->unembed,
                rt->unembed_i6_q, rt->unembed_i6_sc, rt->unembed_i6_rt, rt->unembed_i6_nv,
                rt->d_b_logits, rt->d_b_cert_max_lb,
                rt->d_b_cert_cands, rt->d_b_cert_cnt,
                rt->d_b_cert_part_v, rt->d_b_cert_part_id,
                rt->d_b_cert_done_cnt, rt->d_b_argmax_out,
                M, rt->stream);
        }
    }
}

// R10-A: Fused 1-launch SConv4 rollback across ALL 48 visits with coalesced SoA history reads!
__global__ void restore_sconv_all48_from_hist_kernel(
    float* const* __restrict__ state_dst_ptrs, // [48] -> [6656 * 3] AoS state
    float* const* __restrict__ hist_src_ptrs,  // [48] -> K[M,3,1024] | V[M,3,1024] | A[M,3,2304] | F[M,3,2304] SoA
    int M, int step_idx                        // step_idx = accepted_count - 1
) {
    int v = blockIdx.y;
    int ch = blockIdx.x * blockDim.x + threadIdx.x; // [0, 6656)
    if (v >= RT_VISITS || ch >= RT_SCONV_CH) return;

    float* dst = state_dst_ptrs[v] + ch * 3;
    const float* hist = hist_src_ptrs[v];
    int seg_c, local_c;
    const float* seg_base;
    if (ch < 1024) {
        seg_c = 1024; local_c = ch;
        seg_base = hist;
    } else if (ch < 2048) {
        seg_c = 1024; local_c = ch - 1024;
        seg_base = hist + (size_t)M * 1024 * 3;
    } else if (ch < 4352) {
        seg_c = 2304; local_c = ch - 2048;
        seg_base = hist + (size_t)M * 2048 * 3;
    } else {
        seg_c = 2304; local_c = ch - 4352;
        seg_base = hist + (size_t)M * 4352 * 3;
    }
    const float* sh = seg_base + (size_t)step_idx * 3 * seg_c;
    // Coalesced SoA reads across warp lanes!
    float h0 = sh[0 * seg_c + local_c];
    float h1 = sh[1 * seg_c + local_c];
    float h2 = sh[2 * seg_c + local_c];
    dst[0] = h0;
    dst[1] = h1;
    dst[2] = h2;
}

struct Kv12sRollbackArgs {
    const Kv12sHead* heads[RT_GLOBAL_VISITS * 2];
    int32_t* cnt[RT_GLOBAL_VISITS * 2];
    const int32_t* snap[RT_GLOBAL_VISITS * 2];
};

// Reclaim KV12S spill slots allocated by rejected speculative drafts in 1 tiny launch!
__global__ void rollback_kv12s_spill_cnt_kernel(
    Kv12sRollbackArgs args,
    const int32_t* __restrict__ block_table,
    int pos_base,
    int accepted_count
) {
    int idx = blockIdx.x; // 0..15 (8 global visits x {K, V})
    int lane = threadIdx.x & 31;
    const Kv12sHead* heads = args.heads[idx];
    int32_t max_needed = *args.snap[idx];
    int total = accepted_count * RT_KV_HEADS;
    for (int i = lane; i < total; i += 32) {
        int a = i / RT_KV_HEADS;
        int kvh = i - a * RT_KV_HEADS;
        int pos = pos_base + a;
        size_t slot = block_table ? (((size_t)block_table[pos >> 7] << 7) | (size_t)(pos & 127)) : (size_t)pos;
        uint32_t w51 = heads[slot * RT_KV_HEADS + kvh].words[51];
        if ((w51 >> 24) == 0) {
            int32_t s_end = static_cast<int32_t>(w51 & 0x00FFFFFFu) + 1;
            if (s_end > max_needed) max_needed = s_end;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int32_t other = __shfl_xor_sync(0xFFFFFFFFu, max_needed, off);
        if (other > max_needed) max_needed = other;
    }
    if (lane == 0) *args.cnt[idx] = max_needed;
}

__global__ void compact_t_feats_kernel(
    const float* __restrict__ src, // [4, M, 2304]
    float* __restrict__ dst,       // [4, accepted, 2304]
    int M, int accepted
) {
    int tap = blockIdx.y;
    int a = blockIdx.z;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (tap >= 4 || a >= accepted || i >= RT_HIDDEN) return;
    dst[((size_t)tap * accepted + a) * RT_HIDDEN + i] = src[((size_t)tap * M + a) * RT_HIDDEN + i];
}

} // namespace inkling

extern "C" int inkling_runtime_upload_dflash(void* handle, const InklingDFlashUpload* up, int ctx_cap) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (rt->dflash) {
        inkling::dflash_destroy(rt->dflash);
        rt->dflash = nullptr;
    }
    rt->dflash = inkling::dflash_create_and_init(up, rt->unembed, ctx_cap, rt->stream);
    return rt->dflash ? 0 : -1;
}

extern "C" int inkling_runtime_upload_dflash2_v5(void* handle, const InklingDFlash2V5Upload* up, int ctx_cap) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (rt->dflash) {
        inkling::dflash_destroy(rt->dflash);
        rt->dflash = nullptr;
    }
    rt->dflash = inkling::dflash2_v5_create_and_init(up, rt->unembed, ctx_cap, rt->max_seqs, rt->stream);
    return rt->dflash ? 0 : -1;
}

extern "C" int inkling_runtime_forward_batch(
    void* handle,
    const int32_t* tokens_host,
    int M,
    int pos_base,
    int adapter_slot,
    int compute_logits,
    int capture_sconv_hist,
    int inject_dflash_ctx,
    int32_t* out_argmax_host
) {
    if (!handle || !tokens_host) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (M < 1 || M > InklingRuntimeHandle::MAX_BM) return -1;
    if (pos_base < 0 || (int64_t)pos_base + (int64_t)M > (int64_t)rt->max_global_pages * RT_PAGE_SIZE) return -2;
    if (adapter_slot < -1 || adapter_slot >= rt->max_lora_slots) return -1;
    if (adapter_slot >= 0 && !rt->lora_slots[adapter_slot].loaded) return -1;
    for (int i = 0; i < M; ++i) {
        if (tokens_host[i] < 0 || tokens_host[i] >= RT_VOCAB_UNPADDED) return -1;
    }
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_NONE;
    rt->last_ms_spec_valid = false;
    rt->last_tree_M = 0;
    rt->last_tree_pos_base = -1;

    rt->last_batch_M = M;
    rt->last_pos_base = pos_base;
    // R16-Lean: Multiples of 6 (48, 192, 384 CTAs across 48 GB10 SMs = 100% wave efficiency at 1/2/4 CTA/SM)
    // and keyed on pos_base (not pos_base + M) so M=1 and M=2..16 never pick different split buckets at boundaries!
    int split_bucket = (pos_base < 1024) ? 0 : ((pos_base < 16384) ? 1 : 2);
    int global_splits = (split_bucket == 0) ? 6 : ((split_bucket == 1) ? 24 : 48);
    // R13-A: Always use fixed swa_splits = 8 (eliminates pos+M < 256 parity flip!).
    int swa_split_bucket = 0;
    int swa_splits = 8;

    // Copy tiny [M] token IDs + [1] pos_base to GPU (always outside graph!)
    cudaMemcpyAsync(rt->d_b_toks, tokens_host, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
    cudaMemcpyAsync(rt->d_b_pos_base, &pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
    if (rt->use_kv12s && capture_sconv_hist) {
        const int32_t* live_ptrs[RT_GLOBAL_VISITS * 2];
        int32_t* snap_ptrs[RT_GLOBAL_VISITS * 2];
        for (int g = 0; g < RT_GLOBAL_VISITS; ++g) {
            live_ptrs[2 * g + 0] = rt->global_k_kv12_spill_cnt[g];
            snap_ptrs[2 * g + 0] = rt->global_k_kv12_spill_cnt_snap[g];
            live_ptrs[2 * g + 1] = rt->global_v_kv12_spill_cnt[g];
            snap_ptrs[2 * g + 1] = rt->global_v_kv12_spill_cnt_snap[g];
        }
        launch_snap_kv12s_spill_cnt_all8(live_ptrs, snap_ptrs, RT_GLOBAL_VISITS * 2, rt->stream);
    }

    // R15/R211/R228: CUDA Graph caching for ALL 17 widths M in {1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256}!
    bool use_graph = (M >= 1 && M <= 6) || (M == 8) || (M == 12) || (M == 16) || (M == 24) || (M == 32) || (M == 48) || (M == 64) || (M == 96) || (M == 128) || (M == 192) || (M == 256);
    if (use_graph) {
        auto key = std::make_tuple(M, adapter_slot, split_bucket, swa_split_bucket, compute_logits, capture_sconv_hist, rt->inplace_merged_slot);
        auto it = rt->graph_cache.find(key);
        if (it == rt->graph_cache.end()) {
            emit_batch_48visit_graph_body(rt, M, global_splits, swa_splits, adapter_slot, compute_logits, capture_sconv_hist);
            cudaError_t sync_w = cudaStreamSynchronize(rt->stream);
            if (sync_w != cudaSuccess) return static_cast<int>(sync_w);
            rt->graph_cache[key] = nullptr;
        } else if (it->second == nullptr) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cudaError_t beg_err = cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal);
            if (beg_err != cudaSuccess) return static_cast<int>(beg_err);
            emit_batch_48visit_graph_body(rt, M, global_splits, swa_splits, adapter_slot, compute_logits, capture_sconv_hist);
            cudaError_t cap_err = cudaStreamEndCapture(rt->stream, &graph);
            if (cap_err != cudaSuccess || graph == nullptr) {
                if (graph) cudaGraphDestroy(graph);
                return (cap_err != cudaSuccess) ? static_cast<int>(cap_err) : -5;
            }
            cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
            if (inst_err != cudaSuccess || exec == nullptr) {
                return (inst_err != cudaSuccess) ? static_cast<int>(inst_err) : -6;
            }
            it->second = exec;
            cudaError_t launch_err = cudaGraphLaunch(exec, rt->stream);
            if (launch_err != cudaSuccess) return static_cast<int>(launch_err);
        } else {
            cudaError_t launch_err = cudaGraphLaunch(it->second, rt->stream);
            if (launch_err != cudaSuccess) return static_cast<int>(launch_err);
        }
    } else {
        emit_batch_48visit_graph_body(rt, M, global_splits, swa_splits, adapter_slot, compute_logits, capture_sconv_hist);
    }

    if (inject_dflash_ctx && rt->dflash) {
        int drc = dflash_inject_context(rt->dflash, rt->d_t_feats, M, pos_base, rt->stream);
        if (drc != 0) return drc;
    }

    if (compute_logits && out_argmax_host) {
        cudaError_t ce = cudaMemcpyAsync(out_argmax_host, rt->d_b_argmax_out, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (ce != cudaSuccess) return static_cast<int>(ce);
    }
    if (rt->use_kv12s) {
        if (!rt->d_kv12_any_ovf || !rt->h_kv12_any_ovf) return -20;
        cudaError_t ce = cudaMemcpyAsync(rt->h_kv12_any_ovf, rt->d_kv12_any_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (ce != cudaSuccess) return static_cast<int>(ce);
    }
    if ((compute_logits && out_argmax_host) || rt->use_kv12s) {
        cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
        if (sync_err != cudaSuccess) return static_cast<int>(sync_err);
        if (rt->use_kv12s && *rt->h_kv12_any_ovf != 0) return -20;
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int inkling_runtime_commit_spec_state(void* handle, int accepted_count, int pos_base) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    int M = rt->last_batch_M;
    if (accepted_count < 1 || accepted_count > M) return -1;
    int step_idx = accepted_count - 1;
    // R10-A: ONE single fused launch restores exact SConv4 state across ALL 48 visits!
    if (accepted_count < M) {
        restore_sconv_all48_from_hist_kernel<<<dim3((RT_SCONV_CH + 255) / 256, RT_VISITS), 256, 0, rt->stream>>>(
            rt->d_sconv_state_ptrs, rt->d_sconv_hist_ptrs, M, step_idx);
        if (rt->use_kv12s) {
            Kv12sRollbackArgs rargs{};
            for (int g = 0; g < RT_GLOBAL_VISITS; ++g) {
                rargs.heads[2 * g + 0] = rt->global_k_kv12[g];
                rargs.cnt[2 * g + 0]   = rt->global_k_kv12_spill_cnt[g];
                rargs.snap[2 * g + 0]  = rt->global_k_kv12_spill_cnt_snap[g];
                rargs.heads[2 * g + 1] = rt->global_v_kv12[g];
                rargs.cnt[2 * g + 1]   = rt->global_v_kv12_spill_cnt[g];
                rargs.snap[2 * g + 1]  = rt->global_v_kv12_spill_cnt_snap[g];
            }
            rollback_kv12s_spill_cnt_kernel<<<RT_GLOBAL_VISITS * 2, 32, 0, rt->stream>>>(
                rargs, rt->d_block_table, pos_base, accepted_count);
        }
    }
    if (rt->dflash) {
        // Bypass redundant compact_t_feats_kernel copy via strided injector (src_stride=M, src_off=0).
        int drc = dflash_inject_context_seq_strided(
            rt->dflash, 0, 0, rt->d_t_feats, accepted_count, M, 0, pos_base, rt->stream);
        if (drc != 0) return drc;
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int inkling_runtime_draft_block8(
    void* handle,
    int anchor_tok,
    int anchor_pos,
    int last_f_rnn_idx,
    int32_t* out_draft8_host
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->dflash) return -1;
    int rc = dflash_draft_block8(rt->dflash, rt->embed, rt->embed_norm, anchor_tok, anchor_pos, last_f_rnn_idx, out_draft8_host, rt->stream);
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

extern "C" int inkling_runtime_draft_block8_conf(
    void* handle,
    int anchor_tok,
    int anchor_pos,
    int last_f_rnn_idx,
    int32_t* out_draft8_host,
    float* out_mean_margin_host
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->dflash) return -1;
    int rc = dflash_draft_block8_conf(rt->dflash, rt->embed, rt->embed_norm, anchor_tok, anchor_pos, last_f_rnn_idx, out_draft8_host, out_mean_margin_host, rt->stream);
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

extern "C" int inkling_runtime_dflash_block_size(void* handle) {
    if (!handle) return 0;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    return rt->dflash ? inkling::dflash_draft_block_size(rt->dflash) : 0;
}

extern "C" int inkling_runtime_draft_block16_conf(
    void* handle,
    int anchor_tok,
    int anchor_pos,
    int last_f_rnn_idx,
    int32_t* out_draft16_host,
    float* out_probs15_host,
    float* out_margins15_host,
    float* out_mean_margin_host
) {
    if (!handle || !out_draft16_host || !out_probs15_host || !out_margins15_host) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->dflash) return -1;
    return inkling::dflash_draft_block16_conf(
        rt->dflash, rt->embed, rt->embed_norm, anchor_tok, anchor_pos, last_f_rnn_idx,
        out_draft16_host, out_probs15_host, out_margins15_host, out_mean_margin_host, rt->stream);
}

extern "C" int inkling_runtime_dflash_last_draft_confidences(
    void* handle,
    float* out_probs,
    int max_n
) {
    if (!handle || !out_probs || max_n <= 0) return 0;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->dflash) return 0;
    return dflash_last_draft_confidences(rt->dflash, out_probs, max_n);
}

extern "C" int inkling_runtime_dflash_last_draft_margins(
    void* handle,
    float* out_margins,
    int max_n
) {
    if (!handle || !out_margins || max_n <= 0) return 0;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->dflash) return 0;
    return dflash_last_draft_margins(rt->dflash, out_margins, max_n);
}

extern "C" int inkling_runtime_dflash_set_recent_vocab(
    void* handle,
    const int32_t* tokens_host,
    int count
) {
    if (!handle) return 0;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->dflash) return 0;
    return dflash_set_recent_vocab(rt->dflash, tokens_host, count, rt->stream);
}

// r258 (Apache-2.0, chafreaky/spark-plug@4d9ee1bf): opt-in batched recent-256 cold vocab setter.
extern "C" int inkling_runtime_dflash_set_recent_vocab_slot(
    void* handle,
    int seq_slot,
    const int32_t* tokens_host,
    int count
) {
    if (!handle) return 0;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->dflash) return 0;
    return dflash_set_recent_vocab_slot(rt->dflash, seq_slot, tokens_host, count, rt->stream);
}

// ===========================================================================
// R16-B: DDTree Verify (Read-Only SConv4 + Staging KV Isolation) & Commit
// ===========================================================================
namespace inkling {

static void batch_run_visit_tree(
    InklingRuntimeHandle* rt,
    int M, int visit, int phys, int pass_idx,
    int global_splits, int swa_splits,
    int active_slot, const TreeVerifyMeta* d_meta,
    int& num_blocks,
    float* cur_in_ovr = nullptr,
    float* cur_out_ovr = nullptr,
    float* blocks_ovr = nullptr
) {
    float* cur_in = cur_in_ovr ? cur_in_ovr : rt->d_b_cur;
    float* cur_out = cur_out_ovr ? cur_out_ovr : rt->d_b_cur;
    float* blocks_p = blocks_ovr ? blocks_ovr : rt->d_b_blocks;
    const auto& L = rt->layers[phys];
    const LoraSlotGpu* ls = (active_slot >= 0) ? &rt->lora_slots[active_slot] : nullptr;
    bool is_global = L.is_global;
    size_t m_hid_bytes = (size_t)M * RT_HIDDEN * sizeof(float);

    if (visit == 5) {
        cudaMemcpyAsync(rt->d_t_feats + (size_t)0 * M * RT_HIDDEN, cur_in, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    } else if (visit == 23) {
        cudaMemcpyAsync(rt->d_t_feats + (size_t)1 * M * RT_HIDDEN, cur_in, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    } else if (visit == 41) {
        cudaMemcpyAsync(rt->d_t_feats + (size_t)2 * M * RT_HIDDEN, cur_in, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    }

    // 1. Attention Residuals DepthMix + 2. Cross-pass loop control + 3. Input RMSNorm
    // R20.8b: fuse DepthMix + RMSNorm directly into d_b_norm_q on pass-0 non-global tree visits!
    const __nv_bfloat16* bx_k = rt->d_b_norm_q;
    const __nv_bfloat16* bx_v = rt->d_b_norm_q;
    if (phys > 0 && !is_global && pass_idx == 0) {
        batch_depth_mix_rmsnorm_bf16_kernel<<<M, 256, 0, rt->stream>>>(
            blocks_p, cur_in, rt->attn_res_attn_q[phys - 1], L.attn_norm,
            rt->d_b_norm_q, num_blocks, M, RT_HIDDEN);
    } else {
        float* inp_q = cur_in;
        float* inp_k = cur_in;
        float* inp_v = cur_in;
        if (phys > 0) {
            int q_cnt = is_global ? 3 : 1;
            batch_depth_mix_kernel<<<dim3(q_cnt, M), 256, 0, rt->stream>>>(
                blocks_p, cur_in, rt->attn_res_attn_q[phys - 1], rt->d_b_mixed,
                num_blocks, q_cnt, M, RT_HIDDEN);
            inp_q = rt->d_b_mixed;
            inp_k = is_global ? (rt->d_b_mixed + (size_t)M * RT_HIDDEN) : rt->d_b_mixed;
            inp_v = is_global ? (rt->d_b_mixed + (size_t)2 * M * RT_HIDDEN) : rt->d_b_mixed;
        }
        bool apply_lora = (ls && ls->loaded && active_slot >= 0 && rt->inplace_merged_slot != active_slot);
        if (pass_idx > 0 && !apply_lora) {
            // R20.9e: 3-way batched attention loop control + RMSNorm (-192 launches/step, bit-exact!).
            const float* m0 = rt->d_b_msgs;
            const float* m1 = rt->d_b_msgs + (size_t)M * RT_HIDDEN;
            const float* m2 = rt->d_b_msgs + (size_t)2 * M * RT_HIDDEN;
            float* o0 = rt->d_b_ctrl_out;
            float* o1 = rt->d_b_ctrl_out + (size_t)M * RT_HIDDEN;
            float* o2 = rt->d_b_ctrl_out + (size_t)2 * M * RT_HIDDEN;
            batch_concat_two_rmsnorm_bf16_3way_kernel<<<dim3(2, M, 3), 256, 0, rt->stream>>>(
                inp_q, inp_k, inp_v, m0, m1, m2, rt->d_b_ctrl_in, M);
            launch_batch_loop_ctrl_down_1warp_3way(
                rt->d_b_ctrl_in, L.ctrl_down[0], L.ctrl_down[1], L.ctrl_down[2], rt->d_b_ctrl_mid, M, rt->stream);
            launch_batch_fused_loop_ctrl_fg_apply_3way(
                rt->d_b_ctrl_mid,
                L.ctrl_forget[0], L.ctrl_forget[1], L.ctrl_forget[2],
                L.ctrl_gain[0], L.ctrl_gain[1], L.ctrl_gain[2],
                inp_q, inp_k, inp_v, m0, m1, m2, rt->d_b_ctrl_out, M, rt->stream);
            const __nv_bfloat16* g0 = is_global ? L.q_input_norm : L.attn_norm;
            const __nv_bfloat16* g1 = is_global ? L.k_input_norm : L.attn_norm;
            const __nv_bfloat16* g2 = is_global ? L.v_input_norm : L.attn_norm;
            batch_rms_norm_f32_to_bf16_3way_kernel<<<dim3(M, 3), 256, 0, rt->stream>>>(
                o0, o1, o2, g0, g1, g2, rt->d_b_norm_q, rt->d_b_norm_k, rt->d_b_norm_v, M, RT_HIDDEN);
            bx_k = rt->d_b_norm_k;
            bx_v = rt->d_b_norm_v;
        } else {
            if (pass_idx > 0) {
                float* c_q = rt->d_b_mixed;
                float* c_k = rt->d_b_mixed + (size_t)M * RT_HIDDEN;
                float* c_v = rt->d_b_mixed + (size_t)2 * M * RT_HIDDEN;
                batch_run_loop_control(rt, M, phys, 1, active_slot, inp_k, rt->d_b_msgs + (size_t)M * RT_HIDDEN, c_k);
                batch_run_loop_control(rt, M, phys, 2, active_slot, inp_v, rt->d_b_msgs + (size_t)2 * M * RT_HIDDEN, c_v);
                batch_run_loop_control(rt, M, phys, 0, active_slot, inp_q, rt->d_b_msgs, c_q);
                inp_q = c_q; inp_k = c_k; inp_v = c_v;
            }
            if (!is_global) {
                batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_q, L.attn_norm, rt->d_b_norm_q, M, RT_HIDDEN);
                if (pass_idx > 0) {
                    batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_k, L.attn_norm, rt->d_b_norm_k, M, RT_HIDDEN);
                    batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_v, L.attn_norm, rt->d_b_norm_v, M, RT_HIDDEN);
                    bx_k = rt->d_b_norm_k;
                    bx_v = rt->d_b_norm_v;
                }
            } else {
                batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_q, L.q_input_norm, rt->d_b_norm_q, M, RT_HIDDEN);
                batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_k, L.k_input_norm, rt->d_b_norm_k, M, RT_HIDDEN);
                batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_v, L.v_input_norm, rt->d_b_norm_v, M, RT_HIDDEN);
                bx_k = rt->d_b_norm_k;
                bx_v = rt->d_b_norm_v;
            }
        }
    }

    // 4. Fused 6-Projection Dense GEMM (PICO12 or BF16) + Multi-LoRA SGMV
    bool use_p12 = (rt->use_pico12 && rt->inplace_merged_slot < 0);
    if (use_p12) {
        launch_batch_fused_attn_6proj_pico12(
            rt->d_b_norm_q, bx_k, bx_v,
            L.wq_p12, L.wk_p12, L.wv_p12, L.wr_p12, L.gate_attn_p12, L.attn_sink_proj,
            rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_r, rt->d_b_gate, rt->d_b_sinks,
            M, rt->stream);
    } else {
        launch_batch_fused_attn_6proj(
            rt->d_b_norm_q, bx_k, bx_v,
            L.wq, L.wk, L.wv, L.wr, L.gate_attn, L.attn_sink_proj,
            rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_r, rt->d_b_gate, rt->d_b_sinks,
            M, rt->stream);
    }
    if (ls && ls->loaded && active_slot >= 0 && rt->inplace_merged_slot != active_slot) {
        inkling_cuda_lora_qkvg_fused_batch_bf16(
            rt->d_b_norm_q, bx_k, bx_v,
            rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_gate,
            ls->attn_a[phys][0], ls->attn_b[phys][0],
            ls->attn_a[phys][1], ls->attn_b[phys][1],
            ls->attn_a[phys][2], ls->attn_b[phys][2],
            ls->attn_a[phys][3], ls->attn_b[phys][3],
            ls->attn_scale, active_slot, M, RT_HIDDEN, ls->attn_rank, rt->stream);
    }

    // 5. Tree-aware SConv4 on K & V (live state strictly READ-ONLY; writes state_hist[0..M-1])
    const float* st_visit = rt->sconv_state[visit];
    float* hist_base = rt->d_sconv_hist[visit];
    float* hist_k = hist_base;
    float* hist_v = hist_base + (size_t)M * RT_KV_DIM * 3;
    float* hist_a = hist_base + (size_t)M * (2 * RT_KV_DIM) * 3;
    float* hist_m = hist_base + (size_t)M * (2 * RT_KV_DIM + RT_HIDDEN) * 3;

    if (is_global) {
        launch_dense_gemm_bf16(bx_k, L.k_sconv_proj, rt->d_b_dyn_bf16, M, 32, RT_HIDDEN, 1, rt->stream);
        bf16_to_f32_kernel<<<(M * 32 + 31) / 32, 32, 0, rt->stream>>>(rt->d_b_dyn_bf16, rt->d_b_dyn_f32, M * 32);
        batch_sconv4_tree_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_b_k, L.k_sconv, rt->d_b_dyn_f32, st_visit, hist_k, rt->d_tree_k_stage[visit], d_meta, M, RT_KV_DIM, RT_KV_HEADS, 1.0f / 3.0f);

        launch_dense_gemm_bf16(bx_v, L.v_sconv_proj, rt->d_b_dyn_bf16, M, 32, RT_HIDDEN, 1, rt->stream);
        bf16_to_f32_kernel<<<(M * 32 + 31) / 32, 32, 0, rt->stream>>>(rt->d_b_dyn_bf16, rt->d_b_dyn_f32, M * 32);
        batch_sconv4_tree_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_b_v, L.v_sconv, rt->d_b_dyn_f32, st_visit + RT_KV_DIM * 3, hist_v, rt->d_tree_v_stage[visit], d_meta, M, RT_KV_DIM, RT_KV_HEADS, 1.0f / 3.0f);
    } else {
        const float inv_s5 = 1.0f / sqrtf(5.0f);
        batch_sconv4_tree_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_b_k, L.k_sconv, nullptr, st_visit, hist_k, rt->d_tree_k_stage[visit], d_meta, M, RT_KV_DIM, RT_KV_HEADS, inv_s5);
        batch_sconv4_tree_kernel<<<(RT_KV_DIM + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_b_v, L.v_sconv, nullptr, st_visit + RT_KV_DIM * 3, hist_v, rt->d_tree_v_stage[visit], d_meta, M, RT_KV_DIM, RT_KV_HEADS, inv_s5);
    }

    // 6. R20.9d: Fused Tree-aware Q+R L2-Clip (saves 48 launches/step) + in-place K/V staging norm (eliminates 96 D2D copies/step!)
    batch_q_r_scale_l2_clip_tree_kernel<<<dim3(RT_Q_HEADS, M), 128, 0, rt->stream>>>(
        rt->d_b_q, L.q_l2_clip, RT_QK_CLIP,
        rt->d_b_r, L.rel_l2_clip, RT_REL_CLIP,
        rt->d_b_pos_base, is_global ? 1 : 0, d_meta, M, RT_Q_HEADS, RT_HEAD_DIM, RT_D_REL);
    batch_head_scale_l2_clip_tree_kernel<<<dim3(RT_KV_HEADS, M), 128, 0, rt->stream>>>(
        rt->d_tree_k_stage[visit], nullptr, RT_QK_CLIP, rt->d_b_pos_base, 0, d_meta, M, RT_KV_HEADS, RT_HEAD_DIM);
    batch_head_rmsnorm_no_gamma_kernel<<<dim3(RT_KV_HEADS, M), 128, 0, rt->stream>>>(
        rt->d_tree_v_stage[visit], M, RT_KV_HEADS, RT_HEAD_DIM);

    // 7. Tree-aware Relative Bias
    batch_compute_rel_bias_tree_kernel<<<dim3((1025 + 127) / 128, RT_Q_HEADS, M), 128, 0, rt->stream>>>(
        rt->d_b_r, L.rel_logits_proj, rt->d_b_sinks, rt->d_b_pos_base, rt->d_b_rel_bias, d_meta, M);

    // 8. Tree Attention directly over staged K/V (0 live KV / KV12S spill mutations, 0 D2D staging copies!)

    if (is_global) {
        int g_slot = visit / 6;
        if (rt->use_kv12s) {
            launch_batch_causal_attn_kv12s_tree_stage1(
                rt->d_b_q, rt->d_b_rel_bias,
                rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                rt->d_tree_k_stage[visit], rt->d_tree_v_stage[visit],
                rt->d_block_table, rt->d_b_pos_base, global_splits, d_meta, M,
                rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, rt->stream);
        } else {
            launch_batch_causal_attn_tree_split_stage1(
                rt->d_b_q, rt->d_b_rel_bias,
                rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
                rt->d_tree_k_stage[visit], rt->d_tree_v_stage[visit],
                rt->d_block_table, rt->d_b_pos_base, 0, global_splits, d_meta, M,
                rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, rt->stream);
        }
        batch_causal_attn_split_stage2<<<dim3(24, M), 128, 0, rt->stream>>>(
            rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, global_splits, rt->d_b_attn_out, rt->d_b_gate);
    } else {
        int l_slot = (visit / 6) * 5 + (visit % 6);
        launch_batch_causal_attn_tree_split_stage1(
            rt->d_b_q, rt->d_b_rel_bias,
            rt->swa_k_ring[l_slot], rt->swa_v_ring[l_slot],
            rt->d_tree_k_stage[visit], rt->d_tree_v_stage[visit],
            nullptr, rt->d_b_pos_base, 1, swa_splits, d_meta, M,
            rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, rt->stream);
        batch_causal_attn_split_stage2<<<dim3(24, M), 128, 0, rt->stream>>>(
            rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, swa_splits, rt->d_b_attn_out, rt->d_b_gate);
    }

    // 9. Wo (sigmoid gate folded into stage2!) + Post-Attn Tree SConv4
    if (use_p12) {
        launch_batch_dense_gemm_pico12(rt->d_b_attn_out, L.wo_p12, rt->d_b_wo_out, M, rt->stream);
    } else {
        launch_dense_gemm_bf16(rt->d_b_attn_out, L.wo, rt->d_b_wo_out, M, RT_HIDDEN, RT_Q_DIM, 1, rt->stream);
    }
    if (ls && ls->loaded) {
        batch_apply_lora_if_active(rt, M, active_slot, rt->d_b_attn_out, rt->d_b_wo_out, ls->attn_a[phys][4], ls->attn_b[phys][4], ls->attn_scale, RT_Q_DIM, RT_HIDDEN, ls->attn_rank);
    }
    const float inv_s5 = 1.0f / sqrtf(5.0f);
    // 10. R20.9d: Fused Post-Attn Tree SConv4 + residual add (AttnRes block boundary runs first!)
    int add_attn = 1;
    if (phys % 6 == 0) {
        batch_rms_norm_f32_to_f32_kernel<<<M, 256, 0, rt->stream>>>(
            cur_in, blocks_p + (size_t)num_blocks * M * RT_HIDDEN, M, RT_HIDDEN);
        num_blocks++;
        add_attn = 0;
    }
    batch_sconv4_tree_residual_add_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_b_wo_out, L.attn_sconv, nullptr, st_visit + (2 * RT_KV_DIM) * 3, hist_a, cur_out, d_meta, add_attn, M, RT_HIDDEN, 1, inv_s5);

    // 11. Batched MoE FFN (ScalePal4 / ExpPal3 when available) + Post-MLP Tree SConv4
    if (pass_idx == 0) {
        batch_depth_mix_rmsnorm_bf16_kernel<<<M, 256, 0, rt->stream>>>(
            blocks_p, cur_out, rt->attn_res_mlp_q[phys], L.mlp_norm,
            rt->d_b_norm_q, num_blocks, M, RT_HIDDEN);
    } else {
        batch_depth_mix_kernel<<<dim3(1, M), 256, 0, rt->stream>>>(
            blocks_p, cur_out, rt->attn_res_mlp_q[phys], rt->d_b_mixed,
            num_blocks, 1, M, RT_HIDDEN);
        batch_run_loop_control(rt, M, phys, 3, active_slot, rt->d_b_mixed, rt->d_b_msgs + (size_t)3 * M * RT_HIDDEN, rt->d_b_mixed + (size_t)M * RT_HIDDEN);
        batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(rt->d_b_mixed + (size_t)M * RT_HIDDEN, L.mlp_norm, rt->d_b_norm_q, M, RT_HIDDEN);
    }

    batch_moe_router_logits_kernel<<<dim3(32, M), 128, 0, rt->stream>>>(
        rt->d_b_norm_q, L.mlp_gate_w, L.mlp_gate_bias, rt->d_b_router_sig, rt->d_b_router_sel, M);
    batch_moe_router_select_top8_kernel<<<M, 32, 0, rt->stream>>>(
        rt->d_b_router_sig, rt->d_b_router_sel, rt->d_b_top8_ids, rt->d_b_top8_w, M);

    if (rt->sector_scratch && M >= rt->sector_min_m && M <= rt->sector_max_m &&
        (L.is_mxfp8 ? L.sector.has_mxfp8 : L.sector.has_nvfp4)) {
        sector_launch_layer(
            rt->sector_scratch, L.sector, L.is_mxfp8, rt->sector_skip, rt->sector_det,
            rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
            rt->d_b_moe_out, M, rt->stream);
    } else if (M >= rt->tc_moe_min_m && M <= InklingRuntimeHandle::MAX_BM && rt->tc_moe_scratch &&
        !(L.is_mxfp8 && (L.has_ep3 || !rt->tc_moe_mxfp8))) {
        inkling::pf_run_moe_from_top8_pal4(
            rt->tc_moe_scratch, rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w, L.is_mxfp8,
            L.w13_fp4, L.w13_scale, L.has_pal4 ? &L.w13_pal4 : nullptr, L.w13_amax, L.w13_outer_denom,
            L.w2_fp4, L.w2_scale, L.has_pal4 ? &L.w2_pal4 : nullptr, L.w2_amax, L.w2_outer_denom,
            rt->d_b_moe_out, M, rt->stream);
    } else if (L.is_mxfp8) {
        if (L.has_ep3) {
            inkling_cuda_mxfp8_moe_layer_exppal3(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_ep3.d_pal, L.w13_ep3.d_sm4, L.w13_ep3.d_exp3, L.w13_ep3.d_row_esc_off, L.w13_ep3.d_esc_pairs, L.mx13,
                L.w2_ep3.d_pal, L.w2_ep3.d_sm4, L.w2_ep3.d_exp3, L.w2_ep3.d_row_esc_off, L.w2_ep3.d_esc_pairs, L.mx2,
                rt->d_b_moe_out, M, rt->stream);
        } else {
            inkling_cuda_mxfp8_moe_layer(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_fp4, L.mx13, L.w2_fp4, L.mx2,
                rt->d_b_moe_out, M, rt->stream);
        }
    } else if (L.has_pal4) {
        const int w13t = L.w13_pal4.d_nibbles_t ? 1 : 0;
        const int w2t = L.w2_pal4.d_nibbles_t ? 1 : 0;
        inkling_cuda_nvfp4_moe_layer_pal4_wt(
            rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
            L.w13_fp4, L.w13_pal4.d_pal, w13t ? L.w13_pal4.d_nibbles_t : L.w13_pal4.d_nibbles,
            L.w13_pal4.d_row_esc_off, L.w13_pal4.d_esc_pairs, L.w13_amax, L.w13_outer_denom,
            L.w2_fp4, L.w2_pal4.d_pal, w2t ? L.w2_pal4.d_nibbles_t : L.w2_pal4.d_nibbles,
            L.w2_pal4.d_row_esc_off, L.w2_pal4.d_esc_pairs, L.w2_amax, L.w2_outer_denom,
            rt->d_b_moe_out, M, w13t, w2t, rt->stream);
    } else {
        inkling_cuda_nvfp4_moe_layer(
            rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
            L.w13_fp4, L.w13_scale, L.w13_amax, L.w13_outer_denom,
            L.w2_fp4, L.w2_scale, L.w2_amax, L.w2_outer_denom,
            rt->d_b_moe_out, M, 2, rt->stream);
    }

    batch_sconv4_tree_residual_add_kernel<<<(RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_b_moe_out, L.mlp_sconv, nullptr, st_visit + (2 * RT_KV_DIM + RT_HIDDEN) * 3, hist_m, cur_out, d_meta, 1, M, RT_HIDDEN, 1, inv_s5);
}

static void emit_batch_48visit_tree_body(
    InklingRuntimeHandle* rt,
    int M, int global_splits, int swa_splits,
    int adapter_slot, int compute_logits, const TreeVerifyMeta* d_meta
) {
    size_t m_hid_bytes = (size_t)M * RT_HIDDEN * sizeof(float);
    batch_embed_rmsnorm_f32_kernel<<<M, 256, 0, rt->stream>>>(rt->embed, rt->embed_norm, rt->d_b_toks, rt->d_b_cur, M);

    int num_blocks = 0;
    int visit = 0;

    for (int il = 0; il < 6; ++il) {
        batch_run_visit_tree(rt, M, visit++, il, 0, global_splits, swa_splits, adapter_slot, d_meta, num_blocks);
    }

    int prelude_nblk = num_blocks;
    const bool use_dec_bank_alias = dec_bank_alias_enabled() && (prelude_nblk == 1) && rt->d_b_prelude && rt->d_b_bank && rt->d_b_bank_out;
    if (use_dec_bank_alias) {
        // R258: Block 0 is immutable after prelude; copy B0 once into d_b_bank[0]
        // and ping-pong (cur_in, cur_out, blocks, bank, bank_out) -> 1 D2D copy vs 10!
        cudaMemcpyAsync(rt->d_b_bank, rt->d_b_blocks, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    } else {
        cudaMemcpyAsync(rt->d_b_prelude, rt->d_b_cur, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
        cudaMemcpyAsync(rt->d_b_prelude_blk, rt->d_b_blocks, (size_t)prelude_nblk * m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    }

    for (int pass = 0; pass < 3; ++pass) {
        int bank_n = 0;
        float* pass_cur_in = rt->d_b_cur;
        float* pass_cur_out = rt->d_b_cur;
        float* pass_blocks = rt->d_b_blocks;
        float* pass_bank = rt->d_b_bank;
        float* pass_bank_out = rt->d_b_bank_out;
        if (use_dec_bank_alias) {
            if (pass == 0) {
                pass_cur_in = rt->d_b_cur;
                pass_cur_out = rt->d_b_prelude;
                pass_blocks = rt->d_b_blocks;
            } else if (pass == 1) {
                bank_n = num_blocks - (prelude_nblk + 1);
                num_blocks = prelude_nblk;
                pass_cur_in = rt->d_b_cur;
                pass_cur_out = rt->d_b_bank_out;
                pass_blocks = rt->d_b_bank;
                pass_bank = rt->d_b_blocks + (size_t)(prelude_nblk + 1) * M * RT_HIDDEN;
                pass_bank_out = rt->d_b_prelude;
            } else {
                bank_n = num_blocks - (prelude_nblk + 1);
                num_blocks = prelude_nblk;
                pass_cur_in = rt->d_b_cur;
                pass_cur_out = rt->d_b_cur;
                pass_blocks = rt->d_b_blocks;
                pass_bank = rt->d_b_bank + (size_t)(prelude_nblk + 1) * M * RT_HIDDEN;
                pass_bank_out = rt->d_b_bank_out;
            }
        } else if (pass > 0) {
            bank_n = num_blocks - (prelude_nblk + 1);
            if (bank_n > 0) {
                cudaMemcpyAsync(rt->d_b_bank, rt->d_b_blocks + (size_t)(prelude_nblk + 1) * M * RT_HIDDEN,
                    (size_t)bank_n * m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            }
            cudaMemcpyAsync(rt->d_b_bank_out, rt->d_b_cur, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(rt->d_b_cur, rt->d_b_prelude, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(rt->d_b_blocks, rt->d_b_prelude_blk, (size_t)prelude_nblk * m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            num_blocks = prelude_nblk;
        }
        for (int ip = 6; ip < 18; ++ip) {
            if (pass > 0) {
                batch_depth_mix_kernel<<<dim3(4, M), 256, 0, rt->stream>>>(
                    pass_bank, pass_bank_out, rt->loop_msg_q[ip - 6], rt->d_b_msgs,
                    bank_n, 4, M, RT_HIDDEN);
            }
            if (use_dec_bank_alias) {
                batch_run_visit_tree(rt, M, visit++, ip, pass, global_splits, swa_splits, adapter_slot, d_meta, num_blocks,
                    (ip == 6) ? pass_cur_in : pass_cur_out, pass_cur_out, pass_blocks);
            } else {
                batch_run_visit_tree(rt, M, visit++, ip, pass, global_splits, swa_splits, adapter_slot, d_meta, num_blocks);
            }
        }
    }

    for (int il = 18; il < 24; ++il) {
        batch_run_visit_tree(rt, M, visit++, il, 0, global_splits, swa_splits, adapter_slot, d_meta, num_blocks);
    }

    batch_depth_mix_rmsnorm_bf16_kernel<<<M, 256, 0, rt->stream>>>(
        rt->d_b_blocks, rt->d_b_cur, rt->attn_res_output_q, rt->final_norm,
        rt->d_b_norm_q, num_blocks, M, RT_HIDDEN);
    copy_bf16_to_f32_kernel<<<(M * RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_b_norm_q, rt->d_t_feats + (size_t)3 * M * RT_HIDDEN, M * RT_HIDDEN);

    if (compute_logits) {
        if (rt->use_cert_i4 && rt->unembed_i4_q) {
            launch_batch_certified_lm_head_argmax_i4(
                rt->d_b_norm_q, rt->unembed,
                rt->unembed_i4_q, rt->unembed_i4_sc, rt->unembed_i4_rt, rt->unembed_i4_nv,
                rt->d_b_logits, rt->d_b_cert_max_lb,
                rt->d_b_cert_cands, rt->d_b_cert_cnt,
                rt->d_b_cert_part_v, rt->d_b_cert_part_id,
                rt->d_b_cert_done_cnt, rt->d_b_argmax_out,
                M, rt->stream);
        } else {
            launch_batch_certified_lm_head_argmax(
                rt->d_b_norm_q, rt->unembed,
                rt->unembed_i6_q, rt->unembed_i6_sc, rt->unembed_i6_rt, rt->unembed_i6_nv,
                rt->d_b_logits, rt->d_b_cert_max_lb,
                rt->d_b_cert_cands, rt->d_b_cert_cnt,
                rt->d_b_cert_part_v, rt->d_b_cert_part_id,
                rt->d_b_cert_done_cnt, rt->d_b_argmax_out,
                M, rt->stream);
        }
    }
}

} // namespace inkling

extern "C" int inkling_runtime_dflash_draft_tree(
    void* handle,
    int32_t anchor_tok,
    int32_t anchor_pos,
    int max_nodes,
    int32_t* out_tokens16,
    int8_t* out_parent16,
    int8_t* out_depth16,
    uint16_t* out_anc_mask16,
    float* out_probs16,
    float* out_mean_margin
) {
    if (!handle || !out_tokens16 || !out_parent16 || !out_depth16 || !out_anc_mask16 || !out_probs16) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->dflash) return -1;
    inkling::D5TreeDraftOutput out{};
    int n = inkling::dflash_draft_tree_v5_ex(
        rt->dflash, rt->embed, rt->embed_norm, anchor_tok, anchor_pos, max_nodes, &out, rt->stream);
    if (n < 1) return n;
    int cap = max_nodes;
    if (cap < 1) cap = 1;
    if (cap > 16) cap = 16;
    if (n > cap || out.tokens[0] != anchor_tok ||
        out.parent[0] != -1 || out.depth[0] != 0 || out.anc_mask[0] != 1) {
        return -4;
    }
    memcpy(out_tokens16, out.tokens, sizeof(out.tokens));
    memcpy(out_parent16, out.parent, sizeof(out.parent));
    memcpy(out_depth16, out.depth, sizeof(out.depth));
    memcpy(out_anc_mask16, out.anc_mask, sizeof(out.anc_mask));
    memcpy(out_probs16, out.node_prob, sizeof(out.node_prob));
    if (out_mean_margin) *out_mean_margin = out.mean_margin;
    return n;
}

extern "C" int inkling_runtime_forward_tree(
    void* handle,
    const int32_t* tokens_host,
    const int8_t* parent16_host,
    const int8_t* depth16_host,
    const uint16_t* anc_mask16_host,
    int M,
    int32_t pos_base,
    int adapter_slot,
    int compute_logits,
    int32_t* out_argmax_host
) {
    if (!handle || !tokens_host || !parent16_host || !depth16_host || !anc_mask16_host) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    rt->last_tree_M = 0;
    rt->last_tree_pos_base = -1;
    if (M < 1 || M > 16) return -1;
    if (parent16_host[0] != -1 || depth16_host[0] != 0 || anc_mask16_host[0] != 1u) return -1;
    int max_depth = 0;
    for (int m = 1; m < M; ++m) {
        int p = (int)parent16_host[m];
        int d = (int)depth16_host[m];
        if (p < 0 || p >= m || d != (int)depth16_host[p] + 1 || d > 7) return -1;
        uint16_t expected_mask = static_cast<uint16_t>(anc_mask16_host[p] | (1u << m));
        if (anc_mask16_host[m] != expected_mask) return -1;
        if (d > max_depth) max_depth = d;
    }
    if (pos_base < 0 || (int64_t)pos_base + (int64_t)max_depth + 1 > (int64_t)rt->max_global_pages * RT_PAGE_SIZE) return -2;
    if (adapter_slot < -1 || adapter_slot >= rt->max_lora_slots) return -1;
    if (adapter_slot >= 0 && !rt->lora_slots[adapter_slot].loaded) return -1;
    for (int m = 0; m < M; ++m) {
        if (tokens_host[m] < 0 || tokens_host[m] >= RT_VOCAB_UNPADDED) return -1;
    }
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_NONE;
    rt->last_ms_spec_valid = false;
    rt->last_tree_M = 0;
    rt->last_tree_pos_base = -1;

    inkling::TreeVerifyMeta meta{};
    memcpy(meta.parent, parent16_host, 16 * sizeof(int8_t));
    memcpy(meta.depth, depth16_host, 16 * sizeof(int8_t));
    memcpy(meta.anc_mask, anc_mask16_host, 16 * sizeof(uint16_t));

    int split_bucket = (pos_base < 1024) ? 0 : ((pos_base < 16384) ? 1 : 2);
    int global_splits = (split_bucket == 0) ? 6 : ((split_bucket == 1) ? 24 : 48);
    int swa_splits = 8;

    cudaMemcpyAsync(rt->d_b_toks, tokens_host, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
    cudaMemcpyAsync(rt->d_b_pos_base, &pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
    cudaMemcpyAsync(rt->d_tree_meta, &meta, sizeof(meta), cudaMemcpyHostToDevice, rt->stream);

    // R17-B: 100% CUDA-Graphed DDTree verification using device-memory d_tree_meta!
    auto key = std::make_tuple(M, adapter_slot, split_bucket, compute_logits, rt->inplace_merged_slot);
    auto it = rt->tree_graph_cache.find(key);
    if (it == rt->tree_graph_cache.end()) {
        inkling::emit_batch_48visit_tree_body(rt, M, global_splits, swa_splits, adapter_slot, compute_logits, rt->d_tree_meta);
        cudaError_t sync_w = cudaStreamSynchronize(rt->stream);
        if (sync_w != cudaSuccess) return static_cast<int>(sync_w);
        rt->tree_graph_cache[key] = nullptr;
    } else if (it->second == nullptr) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaError_t beg_err = cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal);
        if (beg_err != cudaSuccess) return static_cast<int>(beg_err);
        inkling::emit_batch_48visit_tree_body(rt, M, global_splits, swa_splits, adapter_slot, compute_logits, rt->d_tree_meta);
        cudaError_t cap_err = cudaStreamEndCapture(rt->stream, &graph);
        if (cap_err != cudaSuccess || graph == nullptr) {
            if (graph) cudaGraphDestroy(graph);
            return (cap_err != cudaSuccess) ? static_cast<int>(cap_err) : -5;
        }
        cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (inst_err != cudaSuccess || exec == nullptr) {
            return (inst_err != cudaSuccess) ? static_cast<int>(inst_err) : -6;
        }
        it->second = exec;
        cudaError_t launch_err = cudaGraphLaunch(exec, rt->stream);
        if (launch_err != cudaSuccess) return static_cast<int>(launch_err);
    } else {
        cudaError_t launch_err = cudaGraphLaunch(it->second, rt->stream);
        if (launch_err != cudaSuccess) return static_cast<int>(launch_err);
    }

    if (compute_logits && out_argmax_host) {
        cudaError_t ce = cudaMemcpyAsync(out_argmax_host, rt->d_b_argmax_out, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (ce != cudaSuccess) return static_cast<int>(ce);
    }
    if (rt->use_kv12s) {
        if (!rt->d_kv12_any_ovf || !rt->h_kv12_any_ovf) return -20;
        cudaError_t ce = cudaMemcpyAsync(rt->h_kv12_any_ovf, rt->d_kv12_any_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (ce != cudaSuccess) return static_cast<int>(ce);
    }
    if ((compute_logits && out_argmax_host) || rt->use_kv12s) {
        cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
        if (sync_err != cudaSuccess) return static_cast<int>(sync_err);
        if (rt->use_kv12s && *rt->h_kv12_any_ovf != 0) return -20;
    }
    cudaError_t last_err = cudaGetLastError();
    if (last_err != cudaSuccess) return static_cast<int>(last_err);
    rt->last_tree_M = M;
    rt->last_tree_pos_base = pos_base;
    rt->last_pos_base = pos_base;
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_TREE;
    memcpy(rt->last_tree_parent, parent16_host, 16 * sizeof(int8_t));
    return 0;
}

extern "C" int inkling_runtime_commit_tree_state(
    void* handle,
    const int8_t* win_path_host,
    int accepted_len,
    int32_t pos_base,
    int inject_dflash_ctx
) {
    if (!handle || !win_path_host) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (rt->pending_spec_kind != InklingRuntimeHandle::PENDING_SPEC_TREE) return -1;
    int M = rt->last_tree_M;
    if (accepted_len < 1 || accepted_len > 8 || M < 1 || accepted_len > M) return -1;
    if (pos_base != rt->last_tree_pos_base) return -1;
    if (pos_base < 0 || (int64_t)pos_base + (int64_t)accepted_len > (int64_t)rt->max_global_pages * RT_PAGE_SIZE) return -2;
    if (win_path_host[0] != 0) return -1;

    inkling::TreeWinPath wp{};
    for (int a = 0; a < accepted_len; ++a) {
        if (win_path_host[a] < 0 || win_path_host[a] >= M) return -1;
        if (a > 0 && rt->last_tree_parent[win_path_host[a]] != win_path_host[a - 1]) return -1;
        wp.nodes[a] = win_path_host[a];
    }
    // Consume pending verified tree so stale metadata can never be committed twice.
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_NONE;
    rt->last_tree_M = 0;
    rt->last_tree_pos_base = -1;

    cudaMemcpyAsync(rt->d_b_pos_base, &pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);

    // 1. Restore live SConv4 across all 48 visits to exact post-win_path[accepted_len - 1] state.
    int step_idx = (int)wp.nodes[accepted_len - 1];
    restore_sconv_all48_from_hist_kernel<<<dim3((RT_SCONV_CH + 255) / 256, RT_VISITS), 256, 0, rt->stream>>>(
        rt->d_sconv_state_ptrs, rt->d_sconv_hist_ptrs, M, step_idx);

    // 2. Commit ONLY win_path[0..accepted_len-1] from per-visit staging buffers into live KV caches.
    for (int visit = 0; visit < RT_VISITS; ++visit) {
        bool is_global = (visit % 6 == 5);
        if (is_global) {
            int g_slot = visit / 6;
            if (rt->use_kv12s) {
                inkling::launch_commit_tree_win_path_kv12s(
                    rt->d_tree_k_stage[visit], rt->d_tree_v_stage[visit],
                    rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                    rt->global_k_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                    rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                    rt->global_v_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                    rt->max_kv12_spill_slots,
                    rt->d_block_table, rt->d_b_pos_base, wp, accepted_len, rt->stream);
            } else {
                inkling::launch_commit_tree_win_path_kv_bf16(
                    rt->d_tree_k_stage[visit], rt->d_tree_v_stage[visit],
                    rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
                    rt->d_block_table, rt->d_b_pos_base, wp, accepted_len, 0, rt->stream);
            }
        } else {
            int l_slot = (visit / 6) * 5 + (visit % 6);
            inkling::launch_commit_tree_win_path_kv_bf16(
                rt->d_tree_k_stage[visit], rt->d_tree_v_stage[visit],
                rt->swa_k_ring[l_slot], rt->swa_v_ring[l_slot],
                nullptr, rt->d_b_pos_base, wp, accepted_len, 1, rt->stream);
        }
    }

    // 3. Compact target feature taps along win_path and inject into DFlash2 context KV cache.
    if (inject_dflash_ctx && rt->dflash) {
        inkling::launch_compact_t_feats_tree(
            rt->d_t_feats, rt->d_t_feats_compact, wp, M, accepted_len, rt->stream);
        int drc = dflash_inject_context(rt->dflash, rt->d_t_feats_compact, accepted_len, pos_base, rt->stream);
        if (drc != 0) return drc;
    }
    if (rt->use_kv12s) {
        if (!rt->d_kv12_any_ovf || !rt->h_kv12_any_ovf) return -20;
        cudaError_t cpy_err = cudaMemcpyAsync(rt->h_kv12_any_ovf, rt->d_kv12_any_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (cpy_err != cudaSuccess) return static_cast<int>(cpy_err);
        cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
        if (sync_err != cudaSuccess) return static_cast<int>(sync_err);
        if (*rt->h_kv12_any_ovf != 0) return -20;
    }
    return static_cast<int>(cudaGetLastError());
}

// ===========================================================================
// R13-B: Fast M<=256 Chunked Prefill using cuBLAS Tensor Cores + Flash Attention
// ===========================================================================
namespace inkling {

static int pf_apply_lora_if_active(
    InklingRuntimeHandle* rt, PrefillScratch* pf,
    int M, int active_slot,
    const __nv_bfloat16* x, __nv_bfloat16* y,
    __nv_bfloat16* a_ptr, __nv_bfloat16* b_ptr,
    float scale, int in_f, int out_f, int rank
) {
    if (active_slot < 0 || rt->inplace_merged_slot == active_slot || !a_ptr || !b_ptr) return 0;
    return pf_lora_sgmv(rt->cublas, x, y, a_ptr, b_ptr, pf->d_lora_mid, scale, M, in_f, out_f, rank);
}

static int pf_run_loop_control(
    InklingRuntimeHandle* rt, PrefillScratch* pf,
    int M, int phys_layer, int ctrl_idx, int active_slot,
    const float* cur_f32, const float* msg_f32, float* out_f32
) {
    const auto& L = rt->layers[phys_layer];
    int core_i = phys_layer - 6;
    const LoraSlotGpu* ls = (active_slot >= 0) ? &rt->lora_slots[active_slot] : nullptr;
    int rc = 0;

    batch_concat_two_rmsnorm_bf16_kernel<<<dim3(2, M), 256, 0, rt->stream>>>(cur_f32, msg_f32, pf->d_ctrl_in, M);
    rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_in, L.ctrl_down[ctrl_idx], pf->d_ctrl_mid, M, 64, 4608, 1.0f, 0.0f);
    if (rc != 0) return rc;
    if (ls && ls->loaded) {
        rc = pf_apply_lora_if_active(rt, pf, M, active_slot, pf->d_ctrl_in, pf->d_ctrl_mid,
            ls->ctrl_a[core_i][ctrl_idx][0], ls->ctrl_b[core_i][ctrl_idx][0], ls->ctrl_scale, 4608, 64, ls->ctrl_rank);
        if (rc != 0) return rc;
    }

    if (!(ls && ls->loaded) && L.ctrl_fg[ctrl_idx] && pf->d_ctrl_fg) {
        // R224: Single fused forget+gain cuBLAS GEMM (cuts 96 -> 48 controller GEMMs per prefill slab!).
        rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_mid, L.ctrl_fg[ctrl_idx], pf->d_ctrl_fg, M, 2 * RT_HIDDEN, 64, 1.0f, 0.0f);
        if (rc != 0) return rc;
        dim3 grid((((RT_HIDDEN + 3) / 4) + 255) / 256, M);
        apply_loop_control_fg_f32_kernel<<<grid, 256, 0, rt->stream>>>(
            cur_f32, msg_f32, pf->d_ctrl_fg, out_f32, M);
        return 0;
    }

    rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_mid, L.ctrl_forget[ctrl_idx], pf->d_ctrl_f, M, RT_HIDDEN, 64, 1.0f, 0.0f);
    if (rc != 0) return rc;
    if (ls && ls->loaded) {
        rc = pf_apply_lora_if_active(rt, pf, M, active_slot, pf->d_ctrl_mid, pf->d_ctrl_f,
            ls->ctrl_a[core_i][ctrl_idx][1], ls->ctrl_b[core_i][ctrl_idx][1], ls->ctrl_scale, 64, RT_HIDDEN, ls->ctrl_rank);
        if (rc != 0) return rc;
    }

    rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_mid, L.ctrl_gain[ctrl_idx], pf->d_ctrl_g, M, RT_HIDDEN, 64, 1.0f, 0.0f);
    if (rc != 0) return rc;
    if (ls && ls->loaded) {
        rc = pf_apply_lora_if_active(rt, pf, M, active_slot, pf->d_ctrl_mid, pf->d_ctrl_g,
            ls->ctrl_a[core_i][ctrl_idx][2], ls->ctrl_b[core_i][ctrl_idx][2], ls->ctrl_scale, 64, RT_HIDDEN, ls->ctrl_rank);
        if (rc != 0) return rc;
    }

    int n = M * RT_HIDDEN;
    apply_loop_control_f32_kernel<<<((n + 3) / 4 + 255) / 256, 256, 0, rt->stream>>>(
        cur_f32, msg_f32, pf->d_ctrl_f, pf->d_ctrl_g, out_f32, n);
    return 0;
}

// R232: Bit-exact fused SWA K L2-clip + V RMSNorm + ring-buffer write prologue.
// Replaces 2 norm kernels + separate ring-copy kernel across all 40 local SWA visits (80 launches/chunk).
__global__ void pf_kv_norm_write_swa_ring_kernel(
    const __nv_bfloat16* __restrict__ k_in, // [sub_m, KV_HEADS * HEAD_DIM]
    const __nv_bfloat16* __restrict__ v_in, // [sub_m, KV_HEADS * HEAD_DIM]
    __nv_bfloat16* __restrict__ swa_k,      // [RT_SWA_RING, KV_HEADS * HEAD_DIM]
    __nv_bfloat16* __restrict__ swa_v,      // [RT_SWA_RING, KV_HEADS * HEAD_DIM]
    float k_threshold,
    int pos_base,
    int sub_m
) {
    int kv_pair = blockIdx.x; // 0..2*RT_KV_HEADS-1 (< RT_KV_HEADS: K, else: V)
    int m = blockIdx.y;
    int tid = threadIdx.x;    // 128
    if (m >= sub_m) return;
    bool is_v = (kv_pair >= RT_KV_HEADS);
    int h = is_v ? (kv_pair - RT_KV_HEADS) : kv_pair;
    const __nv_bfloat16* src = (is_v ? v_in : k_in) + ((size_t)m * RT_KV_HEADS + h) * RT_HEAD_DIM;
    int slot = (pos_base + m) & (RT_SWA_RING - 1);
    __nv_bfloat16* dst = (is_v ? swa_v : swa_k) + ((size_t)slot * RT_KV_HEADS + h) * RT_HEAD_DIM;

    float v = __bfloat162float(src[tid]);
    float sq = v * v;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    __shared__ float s_sq[4];
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_mult;
    if (tid == 0) {
        float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
        if (is_v) {
            s_mult = rsqrtf(tot / (float)RT_HEAD_DIM + 1e-6f);
        } else {
            float norm = sqrtf(tot);
            s_mult = (norm > k_threshold) ? (k_threshold / norm) : 1.0f;
        }
    }
    __syncthreads();
    dst[tid] = __float2bfloat16(v * s_mult);
}

// R231: Bit-exact half-concat RMSNorm reusing already-normalized `a` half in `out4608[m, 0..2303]`.
__global__ void pf_concat_norm_reuse_a_bf16_kernel(
    const float* __restrict__ b,         // [M, 2304]
    __nv_bfloat16* __restrict__ out4608, // [M, 4608]
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* src = b + (size_t)m * RT_HIDDEN;
    __nv_bfloat16* dst = out4608 + (size_t)m * (2 * RT_HIDDEN) + RT_HIDDEN;
    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < RT_HIDDEN; i += 256) {
        float v = src[i];
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sq[w];
        s_inv = rsqrtf(tot / (float)RT_HIDDEN + 1e-6f);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < RT_HIDDEN; i += 256) dst[i] = __float2bfloat16(src[i] * inv);
}

static int pf_run_loop_control_rmsnorm_bf16(
    InklingRuntimeHandle* rt, PrefillScratch* pf,
    int M, int phys_layer, int ctrl_idx, int active_slot,
    const float* cur_f32, const float* msg_f32,
    const __nv_bfloat16* gamma, __nv_bfloat16* out_bf16, float* scratch_f32,
    bool reuse_cur_norm = false
) {
    const auto& L = rt->layers[phys_layer];
    const LoraSlotGpu* ls = (active_slot >= 0) ? &rt->lora_slots[active_slot] : nullptr;
    if (!(ls && ls->loaded) && L.ctrl_fg[ctrl_idx] && pf->d_ctrl_fg) {
        static const bool fused_ctrl = []() {
            const char* env = getenv("INKLING_PF_FUSED_CTRL");
            return (env && env[0] == '1' && env[1] == '\0');
        }();
        if (fused_ctrl) {
            launch_pf_fused_ctrl_full_rmsnorm_bf16(
                cur_f32, msg_f32, L.ctrl_down[ctrl_idx], L.ctrl_fg[ctrl_idx],
                gamma, out_bf16, M, rt->stream);
            return 0;
        }
        int core_i = phys_layer - 6;
        (void)core_i;
        static const bool reuse_ctrl_norm = []() {
            const char* env = getenv("INKLING_PF_REUSE_CTRL_NORM");
            return !(env && env[0] == '0' && env[1] == '\0');
        }();
        static const int ctrl_strip = []() {
            const char* env = getenv("INKLING_PF_CTRL_STRIP");
            if (!env || !env[0]) return 0;
            int v = atoi(env);
            if (v <= 0) return 0;
            return (v >= 64 && v <= 4096) ? v : 384;
        }();
        if (ctrl_strip > 0 && M > ctrl_strip && !(reuse_ctrl_norm && reuse_cur_norm)) {
            for (int m0 = 0; m0 < M; m0 += ctrl_strip) {
                int sm = (m0 + ctrl_strip <= M) ? ctrl_strip : (M - m0);
                const float* cf = cur_f32 + (size_t)m0 * RT_HIDDEN;
                const float* mf = msg_f32 + (size_t)m0 * RT_HIDDEN;
                __nv_bfloat16* ob = out_bf16 + (size_t)m0 * RT_HIDDEN;
                batch_concat_two_rmsnorm_bf16_kernel<<<dim3(2, sm), 256, 0, rt->stream>>>(cf, mf, pf->d_ctrl_in, sm);
                int rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_in, L.ctrl_down[ctrl_idx], pf->d_ctrl_mid, sm, 64, 4608, 1.0f, 0.0f);
                if (rc != 0) return rc;
                rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_mid, L.ctrl_fg[ctrl_idx], pf->d_ctrl_fg, sm, 2 * RT_HIDDEN, 64, 1.0f, 0.0f);
                if (rc != 0) return rc;
                apply_loop_control_fg_rmsnorm_bf16_kernel<<<sm, 256, 0, rt->stream>>>(cf, mf, pf->d_ctrl_fg, gamma, ob, sm);
            }
            return 0;
        }
        if (reuse_ctrl_norm && reuse_cur_norm) {
            pf_concat_norm_reuse_a_bf16_kernel<<<M, 256, 0, rt->stream>>>(msg_f32, pf->d_ctrl_in, M);
        } else {
            batch_concat_two_rmsnorm_bf16_kernel<<<dim3(2, M), 256, 0, rt->stream>>>(cur_f32, msg_f32, pf->d_ctrl_in, M);
        }
        int rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_in, L.ctrl_down[ctrl_idx], pf->d_ctrl_mid, M, 64, 4608, 1.0f, 0.0f);
        if (rc != 0) return rc;
        static const int fg_strip = []() {
            const char* env = getenv("INKLING_PF_FG_STRIP");
            if (!env || !env[0]) return 512;
            int v = atoi(env);
            if (v <= 0) return 0;
            return (v >= 64 && v <= 4096) ? v : 512;
        }();
        static const bool fg_strip_verify = []() {
            const char* env = getenv("INKLING_PF_FG_STRIP_VERIFY");
            return (env && env[0] == '1' && env[1] == '\0');
        }();
        static int fg_verify_calls = 0;
        static int fg_verify_last_M = -1;
        static int fg_verify_M_cnt = 0;
        if (fg_strip > 0 && M > fg_strip) {
            bool do_fg_verify = false;
            if (fg_strip_verify && fg_verify_calls < 8) {
                if (M != fg_verify_last_M) {
                    fg_verify_last_M = M;
                    fg_verify_M_cnt = 0;
                }
                if (fg_verify_M_cnt < 2) {
                    fg_verify_M_cnt++;
                    do_fg_verify = true;
                }
            }
            if (do_fg_verify) {
                fg_verify_calls++;
                rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_mid, L.ctrl_fg[ctrl_idx], pf->d_ctrl_fg, M, 2 * RT_HIDDEN, 64, 1.0f, 0.0f);
                if (rc != 0) return rc;
                apply_loop_control_fg_rmsnorm_bf16_kernel<<<M, 256, 0, rt->stream>>>(
                    cur_f32, msg_f32, pf->d_ctrl_fg, gamma, out_bf16, M);
                size_t out_n = (size_t)M * RT_HIDDEN;
                size_t fg_n = (size_t)M * 2 * RT_HIDDEN;
                std::vector<uint16_t> ref_out(out_n), ref_fg(fg_n), got_out(out_n);
                cudaError_t ce = cudaMemcpyAsync(ref_out.data(), out_bf16, out_n * 2, cudaMemcpyDeviceToHost, rt->stream);
                if (ce != cudaSuccess) return static_cast<int>(ce);
                ce = cudaMemcpyAsync(ref_fg.data(), pf->d_ctrl_fg, fg_n * 2, cudaMemcpyDeviceToHost, rt->stream);
                if (ce != cudaSuccess) return static_cast<int>(ce);
                ce = cudaStreamSynchronize(rt->stream);
                if (ce != cudaSuccess) return static_cast<int>(ce);
                size_t fg_diff = 0, out_diff = 0;
                for (int m0 = 0; m0 < M; m0 += fg_strip) {
                    int sm = (m0 + fg_strip <= M) ? fg_strip : (M - m0);
                    rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_mid + (size_t)m0 * 64, L.ctrl_fg[ctrl_idx], pf->d_ctrl_fg, sm, 2 * RT_HIDDEN, 64, 1.0f, 0.0f);
                    if (rc != 0) return rc;
                    size_t sfg_n = (size_t)sm * 2 * RT_HIDDEN;
                    std::vector<uint16_t> got_fg(sfg_n);
                    ce = cudaMemcpyAsync(got_fg.data(), pf->d_ctrl_fg, sfg_n * 2, cudaMemcpyDeviceToHost, rt->stream);
                    if (ce != cudaSuccess) return static_cast<int>(ce);
                    ce = cudaStreamSynchronize(rt->stream);
                    if (ce != cudaSuccess) return static_cast<int>(ce);
                    const uint16_t* rfg = ref_fg.data() + (size_t)m0 * 2 * RT_HIDDEN;
                    for (size_t i = 0; i < sfg_n; ++i) if (got_fg[i] != rfg[i]) fg_diff++;
                    apply_loop_control_fg_rmsnorm_bf16_kernel<<<sm, 256, 0, rt->stream>>>(
                        cur_f32 + (size_t)m0 * RT_HIDDEN, msg_f32 + (size_t)m0 * RT_HIDDEN,
                        pf->d_ctrl_fg, gamma, out_bf16 + (size_t)m0 * RT_HIDDEN, sm);
                }
                ce = cudaMemcpyAsync(got_out.data(), out_bf16, out_n * 2, cudaMemcpyDeviceToHost, rt->stream);
                if (ce != cudaSuccess) return static_cast<int>(ce);
                ce = cudaStreamSynchronize(rt->stream);
                if (ce != cudaSuccess) return static_cast<int>(ce);
                for (size_t i = 0; i < out_n; ++i) if (got_out[i] != ref_out[i]) out_diff++;
                fprintf(stderr, "[FG_STRIP_VERIFY] call=%d L%d c%d M=%d strip=%d fg_diff=%zu out_diff=%zu\n",
                        fg_verify_calls, phys_layer, ctrl_idx, M, fg_strip, fg_diff, out_diff);
                if (fg_diff != 0 || out_diff != 0) return -1;
                return 0;
            }
            for (int m0 = 0; m0 < M; m0 += fg_strip) {
                int sm = (m0 + fg_strip <= M) ? fg_strip : (M - m0);
                rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_mid + (size_t)m0 * 64, L.ctrl_fg[ctrl_idx], pf->d_ctrl_fg, sm, 2 * RT_HIDDEN, 64, 1.0f, 0.0f);
                if (rc != 0) return rc;
                apply_loop_control_fg_rmsnorm_bf16_kernel<<<sm, 256, 0, rt->stream>>>(
                    cur_f32 + (size_t)m0 * RT_HIDDEN, msg_f32 + (size_t)m0 * RT_HIDDEN,
                    pf->d_ctrl_fg, gamma, out_bf16 + (size_t)m0 * RT_HIDDEN, sm);
            }
            return 0;
        }
        rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_mid, L.ctrl_fg[ctrl_idx], pf->d_ctrl_fg, M, 2 * RT_HIDDEN, 64, 1.0f, 0.0f);
        if (rc != 0) return rc;
        apply_loop_control_fg_rmsnorm_bf16_kernel<<<M, 256, 0, rt->stream>>>(
            cur_f32, msg_f32, pf->d_ctrl_fg, gamma, out_bf16, M);
        return 0;
    }
    int rc = pf_run_loop_control(rt, pf, M, phys_layer, ctrl_idx, active_slot, cur_f32, msg_f32, scratch_f32);
    if (rc != 0) return rc;
    batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(scratch_f32, gamma, out_bf16, M, RT_HIDDEN);
    return 0;
}

struct RtScopedEv {
    bool active;
    cudaStream_t stream;
    int bucket;
    cudaEvent_t e0, e1;
    RtScopedEv(bool on, cudaStream_t s, int b) : active(on), stream(s), bucket(b), e0(nullptr), e1(nullptr) {
        if (active) { cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventRecord(e0, stream); }
    }
    ~RtScopedEv() {
        if (active) {
            cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            pf_prof_add_ms(bucket, ms);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
    }
};

static int pf_ctrl_window_rows() {
    static const int w = []() {
        const int def_w = pf_gate_fused_ctrl_enabled() ? 8192 : 256;
        const char* env = getenv("INKLING_PF_CTRL_WINDOW");
        if (!env || !env[0]) return def_w;
        char* end = nullptr;
        long v = strtol(env, &end, 10);
        if (end == env || *end != '\0' || v < 0) return def_w;
        if (v == 0) return 0;
        return (v >= 32 && v <= 8192) ? static_cast<int>(v) : def_w;
    }();
    return w;
}

static int pf_ctrl_mlp_window_rows() {
    static const int w = []() {
        const int def_w = pf_gate_fused_ctrl_enabled() ? -1 : 256;
        const char* env = getenv("INKLING_PF_CTRL_MLP_WINDOW");
        if (!env || !env[0]) return def_w; // default: 256 for GFC=0 (9.03 MiB L2 set), 2*ctrl_win for GFC=1
        char* end = nullptr;
        long v = strtol(env, &end, 10);
        if (end == env || *end != '\0' || v < 0) return def_w;
        if (v == 0) return 0; // 0 = full-chunk MLP window (explicit msg-3 regen!)
        return (v >= 32 && v <= 8192) ? static_cast<int>(v) : def_w;
    }();
    return w;
}

static bool pf_fused_moe_sconv4_enabled() {
    static const bool en = []() {
        const char* env = getenv("INKLING_PF_FUSED_MOE_SCONV4");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return en;
}

static int pf_ctrl_graph_mode() {
    static const int m = []() {
        const char* env = getenv("INKLING_PF_CTRL_GRAPH");
        if (!env || !env[0]) return 2;
        if (env[0] == '0' && env[1] == '\0') return 0;
        if (env[0] == '1' && env[1] == '\0') return 1;
        if (env[0] == '2' && env[1] == '\0') return 2;
        return 2;
    }();
    return m;
}

static bool pf_ctrl_fuse_in_enabled() {
    static const bool en = []() {
        const char* env = getenv("INKLING_PF_CTRL_FUSE_IN");
        return (env && env[0] == '1' && env[1] == '\0');
    }();
    return en;
}

static bool pf_cublaslt_enabled() {
    static const bool en = []() {
        const char* env = getenv("INKLING_PF_CUBLASLT");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return en;
}

// R254H/R255-p1fix (Astra C4 P1-2): Bit-exact GB10 cublasLt algo pinning constrained to
// sm_121 + cublasLt 130101 + M==8192 + explicit splitK==1/REDUCTION_NONE/custom==0 readback.
static bool pf_cublaslt_env_qualified() {
    static const bool ok = []() {
        int dev = 0, maj = 0, min = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
        if (maj != 12 || min != 1) return false;
        return cublasLtGetVersion() == 130101;
    }();
    return ok;
}

static int pf_cublas_gemm_bf16_opt(
    InklingRuntimeHandle* rt,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M, int N, int K
) {
    if (!pf_cublaslt_enabled() || !pf_cublaslt_env_qualified() || !rt->cublas_lt || !rt->d_cublas_ws || M != 8192) {
        return pf_cublas_gemm_bf16(rt->cublas, x, w, y, M, N, K, 1.0f, 0.0f);
    }
    uint32_t tile_id = 0, stages_id = 0;
    if (N == 3072 && K == 2304)      { tile_id = 24; stages_id = 9; }  // Q / Gate
    else if (N == 1024 && K == 2304) { tile_id = 20; stages_id = 15; } // K / V
    else if (N == 384 && K == 2304)  { tile_id = 20; stages_id = 15; } // R
    else if (N == 24 && K == 2304)   { tile_id = 11; stages_id = 13; } // S
    else {
        return pf_cublas_gemm_bf16(rt->cublas, x, w, y, M, N, K, 1.0f, 0.0f);
    }

    auto key = std::make_tuple(M, N, K);
    auto it = rt->pf_lt_cache.find(key);
    if (it == rt->pf_lt_cache.end()) {
        InklingRuntimeHandle::PfLtPlan plan{};
        plan.valid = false;
        cublasOperation_t tr = CUBLAS_OP_T, nt = CUBLAS_OP_N;
        int32_t split_k = 1, split_k_rb = 0;
        uint32_t red_scheme = CUBLASLT_REDUCTION_SCHEME_NONE, red_scheme_rb = 999u;
        uint32_t custom_opt = 0u, custom_opt_rb = 999u;
        size_t sz_rb = 0;
        if (cublasLtMatmulDescCreate(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &tr, sizeof(tr)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &nt, sizeof(nt)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.A, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.B, CUDA_R_16BF, K, M, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.C, CUDA_R_16BF, N, M, N) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoInit(rt->cublas_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                                   CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                   21, &plan.algo) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id, sizeof(tile_id)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages_id, sizeof(stages_id)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k, sizeof(split_k)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme, sizeof(red_scheme)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &custom_opt, sizeof(custom_opt)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigGetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k_rb, sizeof(split_k_rb), &sz_rb) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigGetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme_rb, sizeof(red_scheme_rb), &sz_rb) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigGetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &custom_opt_rb, sizeof(custom_opt_rb), &sz_rb) == CUBLAS_STATUS_SUCCESS &&
            split_k_rb == 1 &&
            red_scheme_rb == CUBLASLT_REDUCTION_SCHEME_NONE &&
            custom_opt_rb == 0u) {
            cublasLtMatmulHeuristicResult_t hres{};
            if (cublasLtMatmulAlgoCheck(rt->cublas_lt, plan.op, plan.A, plan.B, plan.C, plan.C, &plan.algo, &hres) == CUBLAS_STATUS_SUCCESS &&
                hres.workspaceSize <= rt->cublas_ws_bytes) {
                plan.valid = true;
            }
        }
        if (!plan.valid) {
            if (plan.op) { cublasLtMatmulDescDestroy(plan.op); plan.op = nullptr; }
            if (plan.A)  { cublasLtMatrixLayoutDestroy(plan.A); plan.A = nullptr; }
            if (plan.B)  { cublasLtMatrixLayoutDestroy(plan.B); plan.B = nullptr; }
            if (plan.C)  { cublasLtMatrixLayoutDestroy(plan.C); plan.C = nullptr; }
        }
        it = rt->pf_lt_cache.emplace(key, plan).first;
    }
    if (!it->second.valid) {
        return pf_cublas_gemm_bf16(rt->cublas, x, w, y, M, N, K, 1.0f, 0.0f);
    }
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        rt->cublas_lt, it->second.op, &alpha,
        w, it->second.A, x, it->second.B, &beta,
        y, it->second.C, y, it->second.C,
        &it->second.algo, rt->d_cublas_ws, rt->cublas_ws_bytes, rt->stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return pf_cublas_gemm_bf16(rt->cublas, x, w, y, M, N, K, 1.0f, 0.0f);
    }
    return 0;
}

static bool pf_bank_alias_enabled() {
    static const bool en = []() {
        const char* env = getenv("INKLING_PF_BANK_ALIAS");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return en;
}

static bool pf_ctrl_graph_recoverable_err(cudaError_t err) {
    return err == cudaErrorStreamCaptureUnsupported ||
           err == cudaErrorStreamCaptureImplicit ||
           err == cudaErrorStreamCaptureUnjoined ||
           err == cudaErrorStreamCaptureUnmatched ||
           err == cudaErrorStreamCaptureIsolation;
}

template <typename EmitFn>
static int pf_run_ctrl_window_maybe_graphed(
    InklingRuntimeHandle* rt,
    int visit, int is_mlp, int M, int num_blocks, int pass_bank_n, int ctrl_win,
    EmitFn&& emit_fn
) {
    const int mode = pf_ctrl_graph_mode();
    if (mode == 0) return emit_fn();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaError_t cap_q = cudaStreamIsCapturing(rt->stream, &cap_st);
    if (cap_q != cudaSuccess) return static_cast<int>(cap_q);
    if (cap_st == cudaStreamCaptureStatusInvalidated) {
        return static_cast<int>(cudaErrorStreamCaptureInvalidated);
    }
    if (cap_st == cudaStreamCaptureStatusActive) {
        return emit_fn();
    }
    auto key = std::make_tuple(visit, is_mlp, M, num_blocks, pass_bank_n, ctrl_win);
    auto cit = rt->pf_ctrl_graph_cache.find(key);
    if (cit != rt->pf_ctrl_graph_cache.end() && cit->second != nullptr) {
        cudaError_t lerr = cudaGraphLaunch(cit->second, rt->stream);
        if (lerr != cudaSuccess) {
            cudaGraphExecDestroy(cit->second);
            rt->pf_ctrl_graph_cache.erase(cit);
            rt->pf_ctrl_graph_state[key] = -1;
            return static_cast<int>(lerr);
        }
        return 0;
    }
    auto sit = rt->pf_ctrl_graph_state.find(key);
    int st = (sit != rt->pf_ctrl_graph_state.end()) ? sit->second : 0;
    if (st == -1 || rt->pf_ctrl_graph_cache.size() >= 256 ||
        (sit == rt->pf_ctrl_graph_state.end() && rt->pf_ctrl_graph_state.size() >= 4096)) {
        return emit_fn();
    }
    if (mode == 2 && st == 0) {
        rt->pf_ctrl_graph_state[key] = 1;
        return emit_fn();
    }
    cudaError_t prior = cudaPeekAtLastError();
    if (prior != cudaSuccess) return static_cast<int>(prior);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaError_t beg = cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeThreadLocal);
    if (beg != cudaSuccess) {
        if (pf_ctrl_graph_recoverable_err(beg)) {
            cudaGetLastError();
            rt->pf_ctrl_graph_state[key] = -1;
            return emit_fn();
        }
        return static_cast<int>(beg);
    }
    int emit_rc = emit_fn();
    cudaError_t launch_st = cudaPeekAtLastError();
    cudaError_t end = cudaStreamEndCapture(rt->stream, &graph);
    if (emit_rc != 0) {
        if (graph) cudaGraphDestroy(graph);
        rt->pf_ctrl_graph_state[key] = -1;
        return emit_rc;
    }
    if (launch_st != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        rt->pf_ctrl_graph_state[key] = -1;
        return static_cast<int>(launch_st);
    }
    if (end != cudaSuccess || graph == nullptr) {
        if (graph) cudaGraphDestroy(graph);
        if (pf_ctrl_graph_recoverable_err(end)) {
            cudaGetLastError();
            rt->pf_ctrl_graph_state[key] = -1;
            return emit_fn();
        }
        rt->pf_ctrl_graph_state[key] = -1;
        return (end != cudaSuccess) ? static_cast<int>(end) : static_cast<int>(cudaErrorUnknown);
    }
    cudaError_t inst = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (inst != cudaSuccess || exec == nullptr) {
        if (pf_ctrl_graph_recoverable_err(inst)) {
            cudaGetLastError();
            rt->pf_ctrl_graph_state[key] = -1;
            return emit_fn();
        }
        rt->pf_ctrl_graph_state[key] = -1;
        return (inst != cudaSuccess) ? static_cast<int>(inst) : static_cast<int>(cudaErrorUnknown);
    }
    cudaError_t lerr = cudaGraphLaunch(exec, rt->stream);
    if (lerr != cudaSuccess) {
        cudaGraphExecDestroy(exec);
        rt->pf_ctrl_graph_state[key] = -1;
        return static_cast<int>(lerr);
    }
    rt->pf_ctrl_graph_cache[key] = exec;
    rt->pf_ctrl_graph_state[key] = 2;
    return 0;
}

static int pf_run_visit(
    InklingRuntimeHandle* rt, PrefillScratch* pf,
    int M, int pos_base, int visit, int phys, int pass_idx,
    int active_slot, int seq_slot, int use_seq_bt, int& num_blocks,
    int pass_bank_n = -1,
    float* cur_in_ovr = nullptr,
    float* cur_out_ovr = nullptr,
    float* blocks_ovr = nullptr,
    float* bank_ovr = nullptr,
    float* bank_out_ovr = nullptr,
    int ckpt_slot = -1,
    int ckpt_m = 0
) {
    float* cur_in = cur_in_ovr ? cur_in_ovr : pf->d_cur;
    float* cur_out = cur_out_ovr ? cur_out_ovr : pf->d_cur;
    float* blocks_p = blocks_ovr ? blocks_ovr : pf->d_blocks;
    float* bank_p = bank_ovr ? bank_ovr : pf->d_bank;
    float* bank_out_p = bank_out_ovr ? bank_out_ovr : pf->d_bank_out;
    const bool _prof = pf_prof_enabled();
    const auto& L = rt->layers[phys];
    const LoraSlotGpu* ls = (active_slot >= 0) ? &rt->lora_slots[active_slot] : nullptr;
    bool is_global = L.is_global;
    size_t m_hid_bytes = (size_t)M * RT_HIDDEN * sizeof(float);
    int rc = 0;

    if (visit == 5 || visit == 23 || visit == 41) {
        RtScopedEv _t(_prof, rt->stream, PFP_TAP_COPY);
        size_t slot = (visit == 5) ? 0 : ((visit == 23) ? 1 : 2);
        cudaMemcpyAsync(pf->d_t_feats + slot * M * RT_HIDDEN, cur_in, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    }

    // 1-3. Attention Residuals DepthMix + Cross-pass loop control + Input RMSNorm
    const __nv_bfloat16* bx_k = pf->d_norm_q;
    const __nv_bfloat16* bx_v = pf->d_norm_q;
    {
        RtScopedEv _t(_prof, rt->stream, PFP_DM_CTRL_NORM_ATTN);
        const bool use_fast_dm = !pf_legacy_dm_ctrl_enabled() && num_blocks <= 8;
        if (phys > 0 && !is_global && pass_idx == 0) {
            if (use_fast_dm) {
                launch_pf_depth_mix_multi_q_rmsnorm_bf16(
                    blocks_p, cur_in, rt->attn_res_attn_q[phys - 1],
                    L.attn_norm, nullptr, nullptr, pf->d_norm_q, nullptr, nullptr,
                    num_blocks, 1, M, rt->stream);
            } else {
                batch_depth_mix_rmsnorm_bf16_kernel<<<M, 256, 0, rt->stream>>>(
                    blocks_p, cur_in, rt->attn_res_attn_q[phys - 1], L.attn_norm,
                    pf->d_norm_q, num_blocks, M, RT_HIDDEN);
            }
        } else if (use_fast_dm && phys > 0 && is_global && pass_idx == 0) {
            launch_pf_depth_mix_multi_q_rmsnorm_bf16(
                blocks_p, cur_in, rt->attn_res_attn_q[phys - 1],
                L.q_input_norm, L.k_input_norm, L.v_input_norm,
                pf->d_norm_q, pf->d_norm_k, pf->d_norm_v,
                num_blocks, 3, M, rt->stream);
            bx_k = pf->d_norm_k;
            bx_v = pf->d_norm_v;
        } else {
            const int ctrl_win = pf_ctrl_window_rows();
            const bool use_gfc_attn = (pass_idx > 0 && pass_bank_n >= 0 && pass_bank_n <= 4 &&
                                       phys > 0 && num_blocks <= 8 && !(ls && ls->loaded) &&
                                       L.ctrl_down[0] && L.ctrl_down[1] && L.ctrl_down[2] &&
                                       L.ctrl_forget[0] && L.ctrl_forget[1] && L.ctrl_forget[2] &&
                                       L.ctrl_gain[0] && L.ctrl_gain[1] && L.ctrl_gain[2] &&
                                       !pf_legacy_dm_ctrl_enabled() &&
                                       pf_gate_fused_ctrl_enabled() &&
                                       pf_gate_fused_ctrl_ensure_attr());
            const bool use_ctrl_win = use_gfc_attn ||
                                      (pass_idx > 0 && ctrl_win > 0 && pass_bank_n >= 0 && pass_bank_n <= 4 &&
                                       phys > 0 && num_blocks <= 8 && !(ls && ls->loaded) &&
                                       L.ctrl_down[0] && L.ctrl_down[1] && L.ctrl_down[2] &&
                                       L.ctrl_fg[0] && L.ctrl_fg[1] && L.ctrl_fg[2] &&
                                       pf->d_ctrl_in && pf->d_ctrl_mid && pf->d_ctrl_fg &&
                                       !pf_legacy_dm_ctrl_enabled());
            if (use_ctrl_win) {
                const int eff_win = (ctrl_win > 0) ? ctrl_win : 512;
                // R243 / R254F: End-to-end L2-resident loop controller window (msg[0..2] + dest + ctrl{K,V,Q} + norm).
                const int q_cnt = is_global ? 3 : 1;
                const int c_ids[3] = {1, 2, 0};
                const __nv_bfloat16* gammas[3] = {
                    is_global ? L.k_input_norm : L.attn_norm,
                    is_global ? L.v_input_norm : L.attn_norm,
                    is_global ? L.q_input_norm : L.attn_norm,
                };
                const bool fuse_in = !use_gfc_attn && pf_ctrl_fuse_in_enabled() && (3 * eff_win <= PF_MAX) && (num_blocks <= 4);
                rc = pf_run_ctrl_window_maybe_graphed(
                    rt, visit, 0, M, num_blocks, pass_bank_n, eff_win, [&]() -> int {
                        for (int m0 = 0; m0 < M; m0 += eff_win) {
                            int sm = (m0 + eff_win <= M) ? eff_win : (M - m0);
                            __nv_bfloat16* outs[3] = {
                                pf->d_norm_k + (size_t)m0 * RT_HIDDEN,
                                pf->d_norm_v + (size_t)m0 * RT_HIDDEN,
                                pf->d_norm_q + (size_t)m0 * RT_HIDDEN,
                            };
                            if (use_gfc_attn) {
                                launch_pf_depth_mix_multi_q_window(
                                    bank_p, bank_out_p, rt->loop_msg_q[phys - 6], pf->d_msgs,
                                    pass_bank_n, 0, 3, M, sm, m0, sm, rt->stream);
                                launch_pf_depth_mix_multi_q_window(
                                    blocks_p, cur_in, rt->attn_res_attn_q[phys - 1], pf->d_mixed,
                                    num_blocks, 0, q_cnt, M, sm, m0, sm, rt->stream);
                                GateFusedRows rows{};
                                for (int wi = 0; wi < 3; ++wi) {
                                    int ci = c_ids[wi];
                                    rows.h[wi] = is_global
                                        ? (pf->d_mixed + (size_t)ci * sm * RT_HIDDEN)
                                        : pf->d_mixed;
                                    rows.msg[wi] = pf->d_msgs + (size_t)ci * sm * RT_HIDDEN;
                                    rows.w_down[wi] = L.ctrl_down[ci];
                                    rows.w_forget[wi] = L.ctrl_forget[ci];
                                    rows.w_gain[wi] = L.ctrl_gain[ci];
                                    rows.gamma[wi] = gammas[wi];
                                    rows.out[wi] = outs[wi];
                                }
                                int grc = launch_pf_gate_fused_ctrl_bf16(rows, 3, sm, rt->stream);
                                if (grc != 0) return grc;
                            } else if (fuse_in) {
                                launch_pf_dm_ctrl_input(
                                    bank_p, bank_out_p, rt->loop_msg_q[phys - 6],
                                    pf->d_msgs, pf->d_ctrl_in,
                                    pass_bank_n, 1, false, 0, 3, M, sm, m0, sm, rt->stream);
                                launch_pf_dm_ctrl_input(
                                    blocks_p, cur_in, rt->attn_res_attn_q[phys - 1],
                                    pf->d_mixed, pf->d_ctrl_in,
                                    num_blocks, 0, !is_global, 0, q_cnt, M, sm, m0, sm, rt->stream);
                                for (int wi = 0; wi < 3; ++wi) {
                                    int ci = c_ids[wi];
                                    const float* cf = is_global
                                        ? (pf->d_mixed + (size_t)ci * sm * RT_HIDDEN)
                                        : pf->d_mixed;
                                    const float* mf = pf->d_msgs + (size_t)ci * sm * RT_HIDDEN;
                                    const __nv_bfloat16* cin = pf->d_ctrl_in + (size_t)ci * sm * 4608;
                                    int grc = pf_cublas_gemm_bf16(rt->cublas, cin, L.ctrl_down[ci], pf->d_ctrl_mid, sm, 64, 4608, 1.0f, 0.0f);
                                    if (grc != 0) return grc;
                                    grc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_mid, L.ctrl_fg[ci], pf->d_ctrl_fg, sm, 2 * RT_HIDDEN, 64, 1.0f, 0.0f);
                                    if (grc != 0) return grc;
                                    apply_loop_control_fg_rmsnorm_bf16_kernel<<<sm, 256, 0, rt->stream>>>(cf, mf, pf->d_ctrl_fg, gammas[wi], outs[wi], sm);
                                }
                            } else {
                                launch_pf_depth_mix_multi_q_window(
                                    bank_p, bank_out_p, rt->loop_msg_q[phys - 6], pf->d_msgs,
                                    pass_bank_n, 0, 3, M, sm, m0, sm, rt->stream);
                                launch_pf_depth_mix_multi_q_window(
                                    blocks_p, cur_in, rt->attn_res_attn_q[phys - 1], pf->d_mixed,
                                    num_blocks, 0, q_cnt, M, sm, m0, sm, rt->stream);
                                for (int wi = 0; wi < 3; ++wi) {
                                    int ci = c_ids[wi];
                                    const float* cf = is_global
                                        ? (pf->d_mixed + (size_t)ci * sm * RT_HIDDEN)
                                        : pf->d_mixed;
                                    const float* mf = pf->d_msgs + (size_t)ci * sm * RT_HIDDEN;
                                    if (wi == 0 || is_global) {
                                        batch_concat_two_rmsnorm_bf16_kernel<<<dim3(2, sm), 256, 0, rt->stream>>>(cf, mf, pf->d_ctrl_in, sm);
                                    } else {
                                        pf_concat_norm_reuse_a_bf16_kernel<<<sm, 256, 0, rt->stream>>>(mf, pf->d_ctrl_in, sm);
                                    }
                                    int grc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_in, L.ctrl_down[ci], pf->d_ctrl_mid, sm, 64, 4608, 1.0f, 0.0f);
                                    if (grc != 0) return grc;
                                    grc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_mid, L.ctrl_fg[ci], pf->d_ctrl_fg, sm, 2 * RT_HIDDEN, 64, 1.0f, 0.0f);
                                    if (grc != 0) return grc;
                                    apply_loop_control_fg_rmsnorm_bf16_kernel<<<sm, 256, 0, rt->stream>>>(cf, mf, pf->d_ctrl_fg, gammas[wi], outs[wi], sm);
                                }
                            }
                        }
                        return 0;
                    });
                if (rc != 0) return rc;
                bx_k = pf->d_norm_k;
                bx_v = pf->d_norm_v;
            } else {
            float* inp_q = cur_in;
            float* inp_k = cur_in;
            float* inp_v = cur_in;
            if (phys > 0) {
                int q_cnt = is_global ? 3 : 1;
                if (use_fast_dm) {
                    launch_pf_depth_mix_multi_q(
                        blocks_p, cur_in, rt->attn_res_attn_q[phys - 1], pf->d_mixed,
                        num_blocks, q_cnt, M, rt->stream);
                } else {
                    batch_depth_mix_kernel<<<dim3(q_cnt, M), 256, 0, rt->stream>>>(
                        blocks_p, cur_in, rt->attn_res_attn_q[phys - 1], pf->d_mixed,
                        num_blocks, q_cnt, M, RT_HIDDEN);
                }
                inp_q = pf->d_mixed;
                inp_k = is_global ? (pf->d_mixed + (size_t)M * RT_HIDDEN) : pf->d_mixed;
                inp_v = is_global ? (pf->d_mixed + (size_t)2 * M * RT_HIDDEN) : pf->d_mixed;
            }

            if (pass_idx > 0) {
                float* c_q = pf->d_mixed;
                float* c_k = pf->d_mixed + (size_t)M * RT_HIDDEN;
                float* c_v = pf->d_mixed + (size_t)2 * M * RT_HIDDEN;
                const __nv_bfloat16* gq = is_global ? L.q_input_norm : L.attn_norm;
                const __nv_bfloat16* gk = is_global ? L.k_input_norm : L.attn_norm;
                const __nv_bfloat16* gv = is_global ? L.v_input_norm : L.attn_norm;
                static const int ctrl_strip_kvq = []() {
                    const char* env = getenv("INKLING_PF_CTRL_STRIP");
                    if (!env || !env[0]) return 0;
                    int v = atoi(env);
                    if (v <= 0) return 0;
                    return (v >= 64 && v <= 4096) ? v : 384;
                }();
                const LoraSlotGpu* ls_c = (active_slot >= 0) ? &rt->lora_slots[active_slot] : nullptr;
                static const bool fused_ctrl_c = []() {
                    const char* env = getenv("INKLING_PF_FUSED_CTRL");
                    return (env && env[0] == '1' && env[1] == '\0');
                }();
                if (!is_global && ctrl_strip_kvq > 0 && M > ctrl_strip_kvq && !fused_ctrl_c && !(ls_c && ls_c->loaded) && L.ctrl_fg[0] && L.ctrl_fg[1] && L.ctrl_fg[2] && pf->d_ctrl_fg) {
                    // R233 PF2-B: L2-resident joint {K,V,Q} strip loop (cur_f32 + cur_norm stay hot in 24 MiB L2!).
                    for (int m0 = 0; m0 < M; m0 += ctrl_strip_kvq) {
                        int sm = (m0 + ctrl_strip_kvq <= M) ? ctrl_strip_kvq : (M - m0);
                        const float* cf = inp_k + (size_t)m0 * RT_HIDDEN;
                        const int c_ids[3] = {1, 2, 0};
                        const float* msgs[3] = {
                            pf->d_msgs + (size_t)M * RT_HIDDEN + (size_t)m0 * RT_HIDDEN,
                            pf->d_msgs + (size_t)2 * M * RT_HIDDEN + (size_t)m0 * RT_HIDDEN,
                            pf->d_msgs + (size_t)m0 * RT_HIDDEN,
                        };
                        __nv_bfloat16* outs[3] = {
                            pf->d_norm_k + (size_t)m0 * RT_HIDDEN,
                            pf->d_norm_v + (size_t)m0 * RT_HIDDEN,
                            pf->d_norm_q + (size_t)m0 * RT_HIDDEN,
                        };
                        for (int wi = 0; wi < 3; ++wi) {
                            int ci = c_ids[wi];
                            if (wi == 0) {
                                batch_concat_two_rmsnorm_bf16_kernel<<<dim3(2, sm), 256, 0, rt->stream>>>(cf, msgs[wi], pf->d_ctrl_in, sm);
                            } else {
                                pf_concat_norm_reuse_a_bf16_kernel<<<sm, 256, 0, rt->stream>>>(msgs[wi], pf->d_ctrl_in, sm);
                            }
                            rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_in, L.ctrl_down[ci], pf->d_ctrl_mid, sm, 64, 4608, 1.0f, 0.0f);
                            if (rc != 0) return rc;
                            rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_mid, L.ctrl_fg[ci], pf->d_ctrl_fg, sm, 2 * RT_HIDDEN, 64, 1.0f, 0.0f);
                            if (rc != 0) return rc;
                            apply_loop_control_fg_rmsnorm_bf16_kernel<<<sm, 256, 0, rt->stream>>>(cf, msgs[wi], pf->d_ctrl_fg, gk, outs[wi], sm);
                        }
                    }
                } else {
                    rc = pf_run_loop_control_rmsnorm_bf16(rt, pf, M, phys, 1, active_slot, inp_k, pf->d_msgs + (size_t)M * RT_HIDDEN, gk, pf->d_norm_k, c_k, false);
                    if (rc != 0) return rc;
                    rc = pf_run_loop_control_rmsnorm_bf16(rt, pf, M, phys, 2, active_slot, inp_v, pf->d_msgs + (size_t)2 * M * RT_HIDDEN, gv, pf->d_norm_v, c_v, !is_global);
                    if (rc != 0) return rc;
                    rc = pf_run_loop_control_rmsnorm_bf16(rt, pf, M, phys, 0, active_slot, inp_q, pf->d_msgs, gq, pf->d_norm_q, c_q, !is_global);
                    if (rc != 0) return rc;
                }
                bx_k = pf->d_norm_k;
                bx_v = pf->d_norm_v;
            } else if (!is_global) {
                batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_q, L.attn_norm, pf->d_norm_q, M, RT_HIDDEN);
            } else {
                batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_q, L.q_input_norm, pf->d_norm_q, M, RT_HIDDEN);
                batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_k, L.k_input_norm, pf->d_norm_k, M, RT_HIDDEN);
                batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(inp_v, L.v_input_norm, pf->d_norm_v, M, RT_HIDDEN);
                bx_k = pf->d_norm_k;
                bx_v = pf->d_norm_v;
            }
            }
        }
    }

    // 4. Dense Q, K, V, R, Gate, Sink projections via cuBLAS / pinned bit-exact cuBLASLt Tensor Cores (+ LoRA)
    {
        RtScopedEv _t(_prof, rt->stream, PFP_DENSE_QKV_RGS);
        if ((rc = pf_cublas_gemm_bf16_opt(rt, pf->d_norm_q, L.wq, pf->d_q, M, RT_Q_DIM, RT_HIDDEN)) != 0) return rc;
        if ((rc = pf_cublas_gemm_bf16_opt(rt, bx_k, L.wk, pf->d_k, M, RT_KV_DIM, RT_HIDDEN)) != 0) return rc;
        if ((rc = pf_cublas_gemm_bf16_opt(rt, bx_v, L.wv, pf->d_v, M, RT_KV_DIM, RT_HIDDEN)) != 0) return rc;
        if ((rc = pf_cublas_gemm_bf16_opt(rt, pf->d_norm_q, L.wr, pf->d_r, M, RT_REL_DIM, RT_HIDDEN)) != 0) return rc;
        if ((rc = pf_cublas_gemm_bf16_opt(rt, pf->d_norm_q, L.gate_attn, pf->d_gate, M, RT_Q_DIM, RT_HIDDEN)) != 0) return rc;
        if ((rc = pf_cublas_gemm_bf16_opt(rt, pf->d_norm_q, L.attn_sink_proj, pf->d_sinks, M, RT_Q_HEADS, RT_HIDDEN)) != 0) return rc;

        if (ls && ls->loaded) {
            if ((rc = pf_apply_lora_if_active(rt, pf, M, active_slot, pf->d_norm_q, pf->d_q, ls->attn_a[phys][0], ls->attn_b[phys][0], ls->attn_scale, RT_HIDDEN, RT_Q_DIM, ls->attn_rank)) != 0) return rc;
            if ((rc = pf_apply_lora_if_active(rt, pf, M, active_slot, bx_k, pf->d_k, ls->attn_a[phys][1], ls->attn_b[phys][1], ls->attn_scale, RT_HIDDEN, RT_KV_DIM, ls->attn_rank)) != 0) return rc;
            if ((rc = pf_apply_lora_if_active(rt, pf, M, active_slot, bx_v, pf->d_v, ls->attn_a[phys][2], ls->attn_b[phys][2], ls->attn_scale, RT_HIDDEN, RT_KV_DIM, ls->attn_rank)) != 0) return rc;
            if ((rc = pf_apply_lora_if_active(rt, pf, M, active_slot, pf->d_norm_q, pf->d_gate, ls->attn_a[phys][3], ls->attn_b[phys][3], ls->attn_scale, RT_HIDDEN, RT_Q_DIM, ls->attn_rank)) != 0) return rc;
        }
    }

    // 5. Phase D: 2D Parallel Race-Free Causal SConv4 on K & V
    float* st_visit = rt->sconv_state[visit] + (size_t)seq_slot * RT_SCONV_CH * 3;
    const int32_t* bt = use_seq_bt
        ? (rt->d_seq_block_tables + (size_t)seq_slot * rt->max_global_pages)
        : rt->d_block_table;
    float* ckpt_st_visit = (ckpt_slot >= 0 && ckpt_m > 0 && ckpt_m <= M && rt->d_sconv_ckpt[ckpt_slot])
        ? (rt->d_sconv_ckpt[ckpt_slot] + (size_t)visit * (RT_SCONV_CH * 3))
        : nullptr;
    {
        RtScopedEv _t(_prof, rt->stream, PFP_SCONV_KV);
        if (is_global) {
            if ((rc = pf_cublas_gemm_bf16(rt->cublas, bx_k, L.k_sconv_proj, pf->d_dyn_bf16, M, 32, RT_HIDDEN, 1.0f, 0.0f)) != 0) return rc;
            bf16_to_f32_kernel<<<(M * 32 + 31) / 32, 32, 0, rt->stream>>>(pf->d_dyn_bf16, pf->d_dyn_f32, M * 32);
            launch_pf_sconv4_parallel(
                pf->d_k, L.k_sconv, pf->d_dyn_f32, st_visit, pf->d_k_conv,
                M, RT_KV_DIM, RT_KV_HEADS, 1.0f / 3.0f, rt->stream,
                ckpt_st_visit, ckpt_m);

            if ((rc = pf_cublas_gemm_bf16(rt->cublas, bx_v, L.v_sconv_proj, pf->d_dyn_bf16, M, 32, RT_HIDDEN, 1.0f, 0.0f)) != 0) return rc;
            bf16_to_f32_kernel<<<(M * 32 + 31) / 32, 32, 0, rt->stream>>>(pf->d_dyn_bf16, pf->d_dyn_f32, M * 32);
            launch_pf_sconv4_parallel(
                pf->d_v, L.v_sconv, pf->d_dyn_f32, st_visit + RT_KV_DIM * 3, pf->d_v_conv,
                M, RT_KV_DIM, RT_KV_HEADS, 1.0f / 3.0f, rt->stream,
                ckpt_st_visit ? (ckpt_st_visit + RT_KV_DIM * 3) : nullptr, ckpt_m);
        } else {
            const float inv_s5 = 1.0f / sqrtf(5.0f);
            launch_pf_sconv4_parallel(
                pf->d_k, L.k_sconv, nullptr, st_visit, pf->d_k_conv,
                M, RT_KV_DIM, RT_KV_HEADS, inv_s5, rt->stream,
                ckpt_st_visit, ckpt_m);
            launch_pf_sconv4_parallel(
                pf->d_v, L.v_sconv, nullptr, st_visit + RT_KV_DIM * 3, pf->d_v_conv,
                M, RT_KV_DIM, RT_KV_HEADS, inv_s5, rt->stream,
                ckpt_st_visit ? (ckpt_st_visit + RT_KV_DIM * 3) : nullptr, ckpt_m);
        }
    }

    // 6-8. QK/R L2-Clip + V RMSNorm + Write KV + Flash-style Shared-KV Causal Attention
    {
        RtScopedEv _t(_prof, rt->stream, is_global ? PFP_ATTN_GLOBAL : PFP_ATTN_SWA);
        static const bool fused_swa_pro = []() {
            const char* ev = getenv("INKLING_PF_FUSED_SWA_PROLOGUE");
            return !(ev && ev[0] == '0' && ev[1] == '\0');
        }();
        batch_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, M), 128, 0, rt->stream>>>(
            pf->d_q, L.q_l2_clip, RT_QK_CLIP, rt->d_b_pos_base, is_global ? 1 : 0, M, RT_Q_HEADS, RT_HEAD_DIM);
        if (is_global || !fused_swa_pro) {
            batch_head_scale_l2_clip_kernel<<<dim3(RT_KV_HEADS, M), 128, 0, rt->stream>>>(
                pf->d_k_conv, nullptr, RT_QK_CLIP, rt->d_b_pos_base, 0, M, RT_KV_HEADS, RT_HEAD_DIM);
            batch_head_rmsnorm_no_gamma_kernel<<<dim3(RT_KV_HEADS, M), 128, 0, rt->stream>>>(
                pf->d_v_conv, M, RT_KV_HEADS, RT_HEAD_DIM);
        }
        batch_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, M), 32, 0, rt->stream>>>(
            pf->d_r, L.rel_l2_clip, RT_REL_CLIP, rt->d_b_pos_base, is_global ? 1 : 0, M, RT_Q_HEADS, RT_D_REL);

        if (is_global) {
            int g_slot = visit / 6;
            if (rt->use_kv12s) {
                const bool inline_kv12_ckpt = (ckpt_slot >= 0 && ckpt_m > 0 && ckpt_m <= M && rt->d_kv12s_spill_ckpt[ckpt_slot]);
                if (inline_kv12_ckpt) {
                    // Two-phase write guarantees every spill slot allocated by m < ckpt_m sits below
                    // the saved spill watermark, preserving 0-ULP prefix-cache restore isolation!
                    batch_write_kv12s_kernel<<<dim3(8, ckpt_m), 64, 0, rt->stream>>>(
                        pf->d_k_conv, pf->d_v_conv,
                        rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                        rt->global_k_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                        rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                        rt->global_v_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                        rt->max_kv12_spill_slots,
                        bt, rt->d_b_pos_base, ckpt_m, 0);
                    const int32_t* live_ptrs[16]{};
                    int32_t* ckpt_ptrs[16]{};
                    live_ptrs[0] = rt->global_k_kv12_spill_cnt[g_slot];
                    ckpt_ptrs[0] = rt->d_kv12s_spill_ckpt[ckpt_slot] + (2 * g_slot + 0);
                    live_ptrs[1] = rt->global_v_kv12_spill_cnt[g_slot];
                    ckpt_ptrs[1] = rt->d_kv12s_spill_ckpt[ckpt_slot] + (2 * g_slot + 1);
                    launch_snap_kv12s_spill_cnt_all8(live_ptrs, ckpt_ptrs, 2, rt->stream);
                    if (ckpt_m < M) {
                        batch_write_kv12s_kernel<<<dim3(8, M - ckpt_m), 64, 0, rt->stream>>>(
                            pf->d_k_conv, pf->d_v_conv,
                            rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                            rt->global_k_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                            rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                            rt->global_v_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                            rt->max_kv12_spill_slots,
                            bt, rt->d_b_pos_base, M, ckpt_m);
                    }
                } else {
                    batch_write_kv12s_kernel<<<dim3(8, M), 64, 0, rt->stream>>>(
                        pf->d_k_conv, pf->d_v_conv,
                        rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                        rt->global_k_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                        rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                        rt->global_v_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                        rt->max_kv12_spill_slots,
                        bt, rt->d_b_pos_base, M);
                }
                launch_pf_attn_kv12s_gathered(
                    pf,
                    pf->d_q, pf->d_r, L.rel_logits_proj_t, pf->d_sinks,
                    rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                    rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                    bt, pos_base, M, pf->d_attn_out, rt->stream, pf->d_gate);
            } else {
                batch_write_kv_kernel<<<dim3((RT_KV_DIM + 255) / 256, M), 256, 0, rt->stream>>>(
                    pf->d_k_conv, pf->d_v_conv, rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
                    bt, rt->d_b_pos_base, 0, M);
                launch_pf_attn_bf16(
                    pf->d_q, pf->d_r, L.rel_logits_proj_t, pf->d_sinks,
                    rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
                    bt, pos_base, 0, M, pf->d_attn_out, rt->stream, pf->d_gate);
            }
        } else {
            int l_slot = (visit / 6) * 5 + (visit % 6);
            size_t swa_seq_off = (size_t)seq_slot * RT_SWA_RING * RT_KV_DIM;
            __nv_bfloat16* swa_k = rt->swa_k_ring[l_slot] + swa_seq_off;
            __nv_bfloat16* swa_v = rt->swa_v_ring[l_slot] + swa_seq_off;
            static std::atomic<int> swa_sub_a{-1};
            int swa_sub = swa_sub_a.load(std::memory_order_relaxed);
            if (swa_sub < 0) {
                const char* ev = getenv("INKLING_PF_SWA_SUBTILE");
                int v = (ev && ev[0]) ? atoi(ev) : 768;
                v = (v < 64) ? 64 : ((v > PF_SWA_SUBTILE) ? PF_SWA_SUBTILE : v);
                v = (v / 64) * 64;
                if (v < 64) v = 64;
                swa_sub = v;
                swa_sub_a.store(swa_sub, std::memory_order_relaxed);
            }
            for (int sub = 0; sub < M; sub += swa_sub) {
                int sub_m = (M - sub < swa_sub) ? (M - sub) : swa_sub;
                int sub_pos = pos_base + sub;
                if (fused_swa_pro) {
                    pf_kv_norm_write_swa_ring_kernel<<<dim3(RT_KV_HEADS * 2, sub_m), 128, 0, rt->stream>>>(
                        pf->d_k_conv + (size_t)sub * RT_KV_DIM,
                        pf->d_v_conv + (size_t)sub * RT_KV_DIM,
                        swa_k, swa_v, RT_QK_CLIP, sub_pos, sub_m);
                } else {
                    launch_pf_write_kv_swa_subtile(
                        pf->d_k_conv + (size_t)sub * RT_KV_DIM,
                        pf->d_v_conv + (size_t)sub * RT_KV_DIM,
                        swa_k, swa_v, sub_pos, sub_m, rt->stream);
                }
                launch_pf_attn_bf16(
                    pf->d_q + (size_t)sub * RT_Q_DIM,
                    pf->d_r + (size_t)sub * RT_REL_DIM,
                    L.rel_logits_proj_t,
                    pf->d_sinks + (size_t)sub * RT_Q_HEADS,
                    swa_k, swa_v, nullptr, sub_pos, 1, sub_m,
                    pf->d_attn_out + (size_t)sub * RT_Q_DIM, rt->stream,
                    pf->d_gate + (size_t)sub * RT_Q_DIM);
            }
        }
    }

    // 9-10. Wo (+ LoRA) + Parallel Fused Post-Attn SConv4 & Residual Add
    {
        RtScopedEv _t(_prof, rt->stream, PFP_DENSE_WO);
        if ((rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_attn_out, L.wo, pf->d_wo_out, M, RT_HIDDEN, RT_Q_DIM, 1.0f, 0.0f)) != 0) return rc;
        if (ls && ls->loaded) {
            if ((rc = pf_apply_lora_if_active(rt, pf, M, active_slot, pf->d_attn_out, pf->d_wo_out, ls->attn_a[phys][4], ls->attn_b[phys][4], ls->attn_scale, RT_Q_DIM, RT_HIDDEN, ls->attn_rank)) != 0) return rc;
        }
    }
    const float inv_s5 = 1.0f / sqrtf(5.0f);
    {
        RtScopedEv _t(_prof, rt->stream, PFP_POST_ATTN_SCONV);
        int attn_add_a = 1;
        if (phys % 6 == 0) {
            batch_rms_norm_f32_to_f32_kernel<<<M, 256, 0, rt->stream>>>(
                cur_in, blocks_p + (size_t)num_blocks * M * RT_HIDDEN, M, RT_HIDDEN);
            num_blocks++;
            attn_add_a = 0;
        }
        launch_pf_sconv4_residual_add_parallel(
            pf->d_wo_out, L.attn_sconv, nullptr, st_visit + (2 * RT_KV_DIM) * 3,
            cur_out, attn_add_a, M, RT_HIDDEN, 1, inv_s5, rt->stream,
            ckpt_st_visit ? (ckpt_st_visit + (2 * RT_KV_DIM) * 3) : nullptr, ckpt_m);
    }

    // 11. MoE FFN (Fused DepthMix+RMSNorm on pass 0 + L2-staged BM=128 TC GEMMs!)
    {
        RtScopedEv _t(_prof, rt->stream, PFP_DM_CTRL_NORM_MLP);
        const bool use_fast_dm = !pf_legacy_dm_ctrl_enabled() && num_blocks <= 8;
        if (pass_idx == 0) {
            if (use_fast_dm) {
                launch_pf_depth_mix_multi_q_rmsnorm_bf16(
                    blocks_p, cur_out, rt->attn_res_mlp_q[phys],
                    L.mlp_norm, nullptr, nullptr, pf->d_norm_q, nullptr, nullptr,
                    num_blocks, 1, M, rt->stream);
            } else {
                batch_depth_mix_rmsnorm_bf16_kernel<<<M, 256, 0, rt->stream>>>(
                    blocks_p, cur_out, rt->attn_res_mlp_q[phys], L.mlp_norm,
                    pf->d_norm_q, num_blocks, M, RT_HIDDEN);
            }
        } else {
            const int ctrl_win = pf_ctrl_window_rows();
            const int mlp_override = pf_ctrl_mlp_window_rows();
            const int mlp_win = (mlp_override == 0) ? M : ((mlp_override > 0) ? mlp_override : ((ctrl_win * 2 > 8192) ? 8192 : (ctrl_win * 2)));
            const bool use_gfc_mlp = (pass_bank_n >= 0 && pass_bank_n <= 4 && num_blocks <= 8 &&
                                      !(ls && ls->loaded) && L.ctrl_down[3] && L.ctrl_forget[3] && L.ctrl_gain[3] &&
                                      !pf_legacy_dm_ctrl_enabled() &&
                                      pf_gate_fused_ctrl_enabled() &&
                                      pf_gate_fused_ctrl_ensure_attr());
            const int eff_mlp_win = (mlp_win > 0) ? mlp_win : 512;
            if (use_gfc_mlp ||
                (ctrl_win > 0 && mlp_win > 0 && pass_bank_n >= 0 && pass_bank_n <= 4 && num_blocks <= 8 &&
                 !(ls && ls->loaded) && L.ctrl_down[3] && L.ctrl_fg[3] &&
                 pf->d_ctrl_in && pf->d_ctrl_mid && pf->d_ctrl_fg && !pf_legacy_dm_ctrl_enabled())) {
                const bool fuse_in_mlp = !use_gfc_mlp && pf_ctrl_fuse_in_enabled() && (eff_mlp_win <= PF_MAX) && (num_blocks <= 4);
                rc = pf_run_ctrl_window_maybe_graphed(
                    rt, visit, 1, M, num_blocks, pass_bank_n, eff_mlp_win, [&]() -> int {
                        for (int m0 = 0; m0 < M; m0 += eff_mlp_win) {
                            int sm = (m0 + eff_mlp_win <= M) ? eff_mlp_win : (M - m0);
                            if (use_gfc_mlp) {
                                launch_pf_depth_mix_multi_q_window(
                                    bank_p, bank_out_p, rt->loop_msg_q[phys - 6], pf->d_msgs,
                                    pass_bank_n, 3, 1, M, sm, m0, sm, rt->stream);
                                launch_pf_depth_mix_multi_q_window(
                                    blocks_p, cur_out, rt->attn_res_mlp_q[phys], pf->d_mixed,
                                    num_blocks, 0, 1, M, sm, m0, sm, rt->stream);
                                GateFusedRows rows{};
                                rows.h[0] = pf->d_mixed;
                                rows.msg[0] = pf->d_msgs;
                                rows.w_down[0] = L.ctrl_down[3];
                                rows.w_forget[0] = L.ctrl_forget[3];
                                rows.w_gain[0] = L.ctrl_gain[3];
                                rows.gamma[0] = L.mlp_norm;
                                rows.out[0] = pf->d_norm_q + (size_t)m0 * RT_HIDDEN;
                                int grc = launch_pf_gate_fused_ctrl_bf16(rows, 1, sm, rt->stream);
                                if (grc != 0) return grc;
                                continue;
                            }
                            if (fuse_in_mlp) {
                                launch_pf_dm_ctrl_input(
                                    bank_p, bank_out_p, rt->loop_msg_q[phys - 6],
                                    pf->d_msgs, pf->d_ctrl_in,
                                    pass_bank_n, 1, false, 3, 1, M, sm, m0, sm, rt->stream);
                                launch_pf_dm_ctrl_input(
                                    blocks_p, cur_out, rt->attn_res_mlp_q[phys],
                                    pf->d_mixed, pf->d_ctrl_in,
                                    num_blocks, 0, false, 0, 1, M, sm, m0, sm, rt->stream);
                            } else {
                                launch_pf_depth_mix_multi_q_window(
                                    bank_p, bank_out_p, rt->loop_msg_q[phys - 6], pf->d_msgs,
                                    pass_bank_n, 3, 1, M, sm, m0, sm, rt->stream);
                                launch_pf_depth_mix_multi_q_window(
                                    blocks_p, cur_out, rt->attn_res_mlp_q[phys], pf->d_mixed,
                                    num_blocks, 0, 1, M, sm, m0, sm, rt->stream);
                                batch_concat_two_rmsnorm_bf16_kernel<<<dim3(2, sm), 256, 0, rt->stream>>>(
                                    pf->d_mixed, pf->d_msgs, pf->d_ctrl_in, sm);
                            }
                            int grc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_in, L.ctrl_down[3], pf->d_ctrl_mid, sm, 64, 4608, 1.0f, 0.0f);
                            if (grc != 0) return grc;
                            grc = pf_cublas_gemm_bf16(rt->cublas, pf->d_ctrl_mid, L.ctrl_fg[3], pf->d_ctrl_fg, sm, 2 * RT_HIDDEN, 64, 1.0f, 0.0f);
                            if (grc != 0) return grc;
                            apply_loop_control_fg_rmsnorm_bf16_kernel<<<sm, 256, 0, rt->stream>>>(
                                pf->d_mixed, pf->d_msgs, pf->d_ctrl_fg, L.mlp_norm, pf->d_norm_q + (size_t)m0 * RT_HIDDEN, sm);
                        }
                        return 0;
                    });
                if (rc != 0) return rc;
            } else {
                if (use_fast_dm) {
                    launch_pf_depth_mix_multi_q(
                        blocks_p, cur_out, rt->attn_res_mlp_q[phys], pf->d_mixed,
                        num_blocks, 1, M, rt->stream);
                } else {
                    batch_depth_mix_kernel<<<dim3(1, M), 256, 0, rt->stream>>>(
                        blocks_p, cur_out, rt->attn_res_mlp_q[phys], pf->d_mixed,
                        num_blocks, 1, M, RT_HIDDEN);
                }
                rc = pf_run_loop_control_rmsnorm_bf16(rt, pf, M, phys, 3, active_slot, pf->d_mixed, pf->d_msgs + (size_t)3 * M * RT_HIDDEN, L.mlp_norm, pf->d_norm_q, pf->d_mixed + (size_t)M * RT_HIDDEN);
                if (rc != 0) return rc;
            }
        }
    }

    static const int fuse_min_m = []() {
        // Explicit opt-in floor override (default 0 preserves 4a19ede INKLING_PF_FUSE_127 behavior,
        // where fuse_min_m already defaults to 1 unless INKLING_PF_FUSE_127=0 sets 128).
        const char* m64 = getenv("INKLING_PF_FUSE_M64");
        if (m64 && m64[0] == '1' && m64[1] == '\0') return 64;
        const char* ev = getenv("INKLING_PF_FUSE_127");
        return (ev && ev[0] == '0' && ev[1] == '\0') ? 128 : 1;
    }();
    static const bool sector_pf_enabled = inkling::sector_env_prefill_enabled();
    const bool use_sector_pf = sector_pf_enabled && rt->sector_scratch &&
                               M >= rt->sector_min_m && M <= rt->sector_max_m &&
                               (L.is_mxfp8 ? L.sector.has_mxfp8 : L.sector.has_nvfp4);
    const bool fuse_post = !use_sector_pf &&
                           !(ckpt_st_visit && ckpt_m < M) &&
                           pf_fused_moe_sconv4_enabled() &&
                           M >= fuse_min_m && M <= PF_MAX && RT_HIDDEN == 2304 &&
                           pf->d_y_slots && pf->d_top8_w && pf->d_moe_out && cur_out &&
                           L.mlp_sconv && st_visit;
    if (use_sector_pf) {
        batch_moe_router_logits_kernel<<<dim3(32, M), 128, 0, rt->stream>>>(
            pf->d_norm_q, L.mlp_gate_w, L.mlp_gate_bias, rt->d_b_router_sig, rt->d_b_router_sel, M);
        batch_moe_router_select_top8_kernel<<<M, 32, 0, rt->stream>>>(
            rt->d_b_router_sig, rt->d_b_router_sel, rt->d_b_top8_ids, rt->d_b_top8_w, M);
        rc = sector_launch_layer(
            rt->sector_scratch, L.sector, L.is_mxfp8, rt->sector_skip, rt->sector_det,
            pf->d_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
            pf->d_moe_out, M, rt->stream);
    } else {
        rc = pf_run_moe_layer_pal4(
            rt->cublas, pf, pf->d_norm_q,
            L.mlp_gate_w, L.mlp_gate_bias, L.is_mxfp8,
            L.w13_fp4, L.w13_scale, L.has_pal4 ? &L.w13_pal4 : nullptr, L.w13_amax, L.w13_outer_denom,
            L.w2_fp4, L.w2_scale, L.has_pal4 ? &L.w2_pal4 : nullptr, L.w2_amax, L.w2_outer_denom,
            pf->d_moe_out, M, rt->stream, fuse_post);
    }
    if (rc != 0) return rc;

    {
        RtScopedEv _t(_prof, rt->stream, PFP_POST_MLP_SCONV);
        if (fuse_post) {
            launch_pf_fused_moe_reduce_sconv4_res(
                pf->d_y_slots, pf->d_top8_w, L.mlp_sconv,
                st_visit + (2 * RT_KV_DIM + RT_HIDDEN) * 3,
                pf->d_moe_out, cur_out, M, inv_s5, rt->stream,
                ckpt_st_visit ? (ckpt_st_visit + (2 * RT_KV_DIM + RT_HIDDEN) * 3) : nullptr, ckpt_m);
        } else {
            launch_pf_sconv4_residual_add_parallel(
                pf->d_moe_out, L.mlp_sconv, nullptr, st_visit + (2 * RT_KV_DIM + RT_HIDDEN) * 3,
                cur_out, 1, M, RT_HIDDEN, 1, inv_s5, rt->stream,
                ckpt_st_visit ? (ckpt_st_visit + (2 * RT_KV_DIM + RT_HIDDEN) * 3) : nullptr, ckpt_m);
        }
    }
    return 0;
}

} // namespace inkling

static int prefill_chunk_impl(
    void* handle,
    const int32_t* tokens_host,
    int count,
    int pos_base,
    int adapter_slot,
    int inject_dflash_ctx,
    const int32_t* next_tokens_host,
    float* out_logprobs_host,
    int seq_slot = 0,
    int use_seq_bt = 0,
    int ckpt_slot = -1,
    int ckpt_m = 0
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt || !tokens_host || count < 1 || count > PF_MAX) return -1;
    if (ckpt_slot != -1) {
        if (ckpt_slot < 0 || ckpt_slot >= InklingRuntimeHandle::RT_NUM_PREFIX_CKPTS) return -1;
        if (ckpt_m < 1 || ckpt_m > count || seq_slot != 0 || use_seq_bt != 0) return -1;
        if (!rt->d_sconv_ckpt[ckpt_slot]) return -1;
        if (rt->use_kv12s && !rt->d_kv12s_spill_ckpt[ckpt_slot]) return -1;
    }
    for (int i = 0; i < count; ++i) {
        if (tokens_host[i] < 0 || tokens_host[i] >= RT_VOCAB_UNPADDED) return -1;
    }
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_NONE;
    rt->last_ms_spec_valid = false;
    rt->last_tree_M = 0;
    rt->last_tree_pos_base = -1;
    if (seq_slot < 0 || seq_slot >= rt->max_seqs) return -1;
    if (adapter_slot < -1 || adapter_slot >= rt->max_lora_slots) return -1;
    if (adapter_slot >= 0 && !rt->lora_slots[adapter_slot].loaded) return -1;
    if (pos_base < 0 ||
        static_cast<int64_t>(pos_base) + static_cast<int64_t>(count) >
            static_cast<int64_t>(rt->max_global_pages) * static_cast<int64_t>(RT_PAGE_SIZE)) {
        return -2;
    }

    if (!rt->pf_scratch) {
        rt->pf_scratch = prefill_scratch_create();
        if (!rt->pf_scratch) return -3;
        const char* dis_pw = getenv("INKLING_DISABLE_PREWARM");
        if (!(dis_pw && dis_pw[0] == '1' && dis_pw[1] == '\0')) {
            pf_prewarm_cublas(rt->cublas, rt->pf_scratch, rt->stream);
        }
    }
    if (rt->l2_persist_win_bytes > 0) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        if (cudaStreamSetAttribute(rt->stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
            cudaGetLastError();
        }
    }
    PrefillScratch* pf = rt->pf_scratch;
    int M = count;
    size_t m_hid_bytes = (size_t)M * RT_HIDDEN * sizeof(float);

    cudaMemcpyAsync(pf->d_toks, tokens_host, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
    cudaMemcpyAsync(rt->d_b_pos_base, &pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);

    const bool _prof = pf_prof_enabled();
    if (_prof) pf_prof_reset();
    {
        RtScopedEv _t(_prof, rt->stream, PFP_EMBED);
        batch_embed_rmsnorm_f32_kernel<<<M, 256, 0, rt->stream>>>(rt->embed, rt->embed_norm, pf->d_toks, pf->d_cur, M);
    }
    if (rt->vis_override_count > 0 && seq_slot == rt->vis_override_seq_slot) {
        extern void launch_apply_vision_overrides(float*, int, int, const int32_t*, const __nv_bfloat16*, int, cudaStream_t);
        launch_apply_vision_overrides(pf->d_cur, pos_base, M, rt->d_vis_pos, rt->d_vis_embeds, rt->vis_override_count, rt->stream);
    }

    int num_blocks = 0;
    int visit = 0;
    int rc = 0;
    for (int il = 0; il < 6; ++il) {
        rc = pf_run_visit(rt, pf, M, pos_base, visit++, il, 0, adapter_slot, seq_slot, use_seq_bt, num_blocks,
                          -1, nullptr, nullptr, nullptr, nullptr, nullptr, ckpt_slot, ckpt_m);
        if (rc != 0) return rc;
    }

    int prelude_nblk = num_blocks;
    const bool use_bank_alias = pf_bank_alias_enabled() && (prelude_nblk == 1) && pf->d_prelude && pf->d_bank && pf->d_bank_out;
    if (use_bank_alias) {
        // R254F (Astra C3 C5): Block 0 is immutable after prelude; copy B0 once into d_bank[0]
        // and alias (cur_in, cur_out, blocks, bank, bank_out) across passes -> 1 copy vs 10!
        RtScopedEv _t(_prof, rt->stream, PFP_BANK_MEMCPY);
        cudaError_t ce = cudaMemcpyAsync(pf->d_bank, pf->d_blocks, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
        if (ce != cudaSuccess) return static_cast<int>(ce);
    } else {
        RtScopedEv _t(_prof, rt->stream, PFP_BANK_MEMCPY);
        cudaMemcpyAsync(pf->d_prelude, pf->d_cur, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
        cudaMemcpyAsync(pf->d_prelude_blk, pf->d_blocks, (size_t)prelude_nblk * m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    }

    for (int pass = 0; pass < 3; ++pass) {
        int bank_n = 0;
        float* pass_cur_in = pf->d_cur;
        float* pass_cur_out = pf->d_cur;
        float* pass_blocks = pf->d_blocks;
        float* pass_bank = pf->d_bank;
        float* pass_bank_out = pf->d_bank_out;
        if (use_bank_alias) {
            if (pass == 0) {
                pass_cur_in = pf->d_cur;      // untouched prelude P_cur (read-only at ip=6)
                pass_cur_out = pf->d_prelude; // pass 0 output O0
                pass_blocks = pf->d_blocks;   // [B0, P_cur, B2_0]
            } else if (pass == 1) {
                bank_n = num_blocks - (prelude_nblk + 1);
                num_blocks = prelude_nblk;
                pass_cur_in = pf->d_cur;      // untouched prelude P_cur (read-only at ip=6)
                pass_cur_out = pf->d_bank_out;// pass 1 output O1
                pass_blocks = pf->d_bank;     // [B0, P_cur, B2_1]
                pass_bank = pf->d_blocks + (size_t)(prelude_nblk + 1) * M * RT_HIDDEN; // B2_0
                pass_bank_out = pf->d_prelude;// O0
            } else {
                bank_n = num_blocks - (prelude_nblk + 1);
                num_blocks = prelude_nblk;
                pass_cur_in = pf->d_cur;      // untouched prelude P_cur (read-only at ip=6; overwritten after)
                pass_cur_out = pf->d_cur;     // pass 2 final output O2
                pass_blocks = pf->d_blocks;   // [B0, P_cur, B2_2]
                pass_bank = pf->d_bank + (size_t)(prelude_nblk + 1) * M * RT_HIDDEN;   // B2_1
                pass_bank_out = pf->d_bank_out;// O1
            }
        } else if (pass > 0) {
            RtScopedEv _t(_prof, rt->stream, PFP_BANK_MEMCPY);
            bank_n = num_blocks - (prelude_nblk + 1);
            if (bank_n > 0) {
                cudaMemcpyAsync(pf->d_bank, pf->d_blocks + (size_t)(prelude_nblk + 1) * M * RT_HIDDEN,
                    (size_t)bank_n * m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            }
            cudaMemcpyAsync(pf->d_bank_out, pf->d_cur, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(pf->d_cur, pf->d_prelude, m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(pf->d_blocks, pf->d_prelude_blk, (size_t)prelude_nblk * m_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            num_blocks = prelude_nblk;
        }
        const int ctrl_win_outer = pf_ctrl_window_rows();
        const LoraSlotGpu* ls_outer = (adapter_slot >= 0) ? &rt->lora_slots[adapter_slot] : nullptr;
        for (int ip = 6; ip < 18; ++ip) {
            const auto& L_ip = rt->layers[ip];
            const bool skip_outer_msgs = (pass > 0 && ctrl_win_outer > 0 && bank_n >= 0 && bank_n <= 4 &&
                                          num_blocks <= 7 && !(ls_outer && ls_outer->loaded) &&
                                          L_ip.ctrl_down[0] && L_ip.ctrl_down[1] && L_ip.ctrl_down[2] && L_ip.ctrl_down[3] &&
                                          L_ip.ctrl_fg[0] && L_ip.ctrl_fg[1] && L_ip.ctrl_fg[2] && L_ip.ctrl_fg[3] &&
                                          pf->d_ctrl_in && pf->d_ctrl_mid && pf->d_ctrl_fg && !pf_legacy_dm_ctrl_enabled());
            if (pass > 0 && !skip_outer_msgs) {
                RtScopedEv _t(_prof, rt->stream, PFP_DM_CTRL_NORM_ATTN);
                if (!pf_legacy_dm_ctrl_enabled() && bank_n <= 4) {
                    launch_pf_depth_mix_multi_q(
                        pass_bank, pass_bank_out, rt->loop_msg_q[ip - 6], pf->d_msgs,
                        bank_n, 4, M, rt->stream);
                } else {
                    batch_depth_mix_kernel<<<dim3(4, M), 256, 0, rt->stream>>>(
                        pass_bank, pass_bank_out, rt->loop_msg_q[ip - 6], pf->d_msgs,
                        bank_n, 4, M, RT_HIDDEN);
                }
            }
            float* ip_cur_in = (use_bank_alias && ip == 6) ? pass_cur_in : pass_cur_out;
            rc = pf_run_visit(rt, pf, M, pos_base, visit++, ip, pass, adapter_slot, seq_slot, use_seq_bt, num_blocks,
                              skip_outer_msgs ? bank_n : -1,
                              ip_cur_in, pass_cur_out, pass_blocks, pass_bank, pass_bank_out, ckpt_slot, ckpt_m);
            if (rc != 0) return rc;
        }
    }

    for (int il = 18; il < 24; ++il) {
        rc = pf_run_visit(rt, pf, M, pos_base, visit++, il, 0, adapter_slot, seq_slot, use_seq_bt, num_blocks,
                          -1, nullptr, nullptr, nullptr, nullptr, nullptr, ckpt_slot, ckpt_m);
        if (rc != 0) return rc;
    }

    if (inject_dflash_ctx && rt->dflash) {
        RtScopedEv _t(_prof, rt->stream, PFP_DFLASH_INJECT);
        batch_depth_mix_kernel<<<dim3(1, M), 256, 0, rt->stream>>>(
            pf->d_blocks, pf->d_cur, rt->attn_res_output_q, pf->d_mixed,
            num_blocks, 1, M, RT_HIDDEN);
        batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(pf->d_mixed, rt->final_norm, pf->d_norm_q, M, RT_HIDDEN);
        copy_bf16_to_f32_kernel<<<(M * RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
            pf->d_norm_q, pf->d_t_feats + (size_t)3 * M * RT_HIDDEN, M * RT_HIDDEN);
        int drc = dflash_inject_context_seq_strided(
            rt->dflash, seq_slot, use_seq_bt ? 1 : 0, pf->d_t_feats, M, M, 0, pos_base, rt->stream);
        if (drc != 0) return drc;
    }
    if (_prof) pf_prof_dump("PREFILL_CHUNK", M, pos_base);

    if (next_tokens_host && out_logprobs_host) {
        if (!(inject_dflash_ctx && rt->dflash)) {
            batch_depth_mix_kernel<<<dim3(1, M), 256, 0, rt->stream>>>(
                pf->d_blocks, pf->d_cur, rt->attn_res_output_q, pf->d_mixed,
                num_blocks, 1, M, RT_HIDDEN);
            batch_rms_norm_f32_to_bf16_kernel<<<M, 256, 0, rt->stream>>>(
                pf->d_mixed, rt->final_norm, pf->d_norm_q, M, RT_HIDDEN);
        }
        // pf->d_toks is unused after embedding; reuse it for target token IDs!
        // Use per-handle pf->d_lp_tile (eliminates process-wide static pointer race).
        cudaMemcpyAsync(pf->d_toks, next_tokens_host, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
        float* d_lp_tile = pf->d_lp_tile;
        const float alpha = 1.0f, beta = 0.0f;
        for (int m0 = 0; m0 < M; m0 += InklingRuntimeHandle::MAX_BM) {
            int B = M - m0;
            if (B > InklingRuntimeHandle::MAX_BM) B = InklingRuntimeHandle::MAX_BM;
            cublasStatus_t lp_st = cublasGemmEx(
                rt->cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                RT_VOCAB_UNPADDED, B, RT_HIDDEN,
                &alpha,
                rt->unembed, CUDA_R_16BF, RT_HIDDEN,
                pf->d_norm_q + (size_t)m0 * RT_HIDDEN, CUDA_R_16BF, RT_HIDDEN,
                &beta,
                rt->d_b_logits, CUDA_R_32F, RT_VOCAB_UNPADDED,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (lp_st != CUBLAS_STATUS_SUCCESS) {
                cudaStreamSynchronize(rt->stream);
                fprintf(stderr, "[ERROR] logprob cublasGemmEx failed: status=%d (B=%d)\n", static_cast<int>(lp_st), B);
                return -100 - static_cast<int>(lp_st);
            }
            launch_log_softmax_softcap_targets(
                rt->d_b_logits, pf->d_toks + m0, d_lp_tile, B, RT_VOCAB_UNPADDED, rt->stream);
            cudaMemcpyAsync(
                out_logprobs_host + m0, d_lp_tile, (size_t)B * sizeof(float),
                cudaMemcpyDeviceToHost, rt->stream);
        }
        cudaStreamSynchronize(rt->stream);
    }

    if (rt->l2_persist_win_bytes > 0 && rt->d_b_partial_out) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = rt->d_b_partial_out;
        attr.accessPolicyWindow.num_bytes = rt->l2_persist_win_bytes;
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(rt->stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
            cudaGetLastError();
        }
    }
    if (rt->use_kv12s) {
        if (!rt->d_kv12_any_ovf || !rt->h_kv12_any_ovf) return -20;
        cudaError_t cpy_e = cudaMemcpyAsync(rt->h_kv12_any_ovf, rt->d_kv12_any_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (cpy_e != cudaSuccess) return static_cast<int>(cpy_e);
        cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
        if (sync_err != cudaSuccess) return static_cast<int>(sync_err);
        if (*rt->h_kv12_any_ovf != 0) return -20;
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int inkling_runtime_prefill_seq_chunk(
    void* handle,
    int seq_slot,
    const int32_t* tokens_host,
    int count,
    int pos_base,
    int adapter_slot
) {
    return prefill_chunk_impl(handle, tokens_host, count, pos_base, adapter_slot, 0, nullptr, nullptr, seq_slot, 1);
}

extern "C" int inkling_runtime_prefill_seq_chunk_ex(
    void* handle,
    int seq_slot,
    const int32_t* tokens_host,
    int count,
    int pos_base,
    int adapter_slot,
    int inject_dflash_ctx
) {
    return prefill_chunk_impl(
        handle, tokens_host, count, pos_base, adapter_slot, inject_dflash_ctx, nullptr, nullptr, seq_slot, 1);
}

// R226f: 0-ULP Batched Short-Prompt Prefill (base model, pos_base=0, B in 2..=8, seg_len in 17..=512, sum<=PF_MAX).
// Packs all B prompts through ONE base-weight sweep across all 48 visits (eliminates 7/8 redundant
// 18.2 GB weight reads on C=8 barriers!), while reusing existing single-sequence SConv4, KV, and
// attention kernels per segment for 100% 0-ULP parity and zero new attention kernels.
static int pf_run_visit_short_batch(
    InklingRuntimeHandle* rt, PrefillScratch* pf,
    int T, int B,
    const int32_t* seq_slots_host,
    const int32_t* seg_starts_host,
    const int32_t* seg_lens_host,
    int visit, int phys, int pass_idx, int& num_blocks
) {
    const auto& L = rt->layers[phys];
    bool is_global = L.is_global;
    size_t t_hid_bytes = (size_t)T * RT_HIDDEN * sizeof(float);
    int rc = 0;

    if (visit == 5) {
        cudaMemcpyAsync(pf->d_t_feats + (size_t)0 * T * RT_HIDDEN, pf->d_cur, t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    } else if (visit == 23) {
        cudaMemcpyAsync(pf->d_t_feats + (size_t)1 * T * RT_HIDDEN, pf->d_cur, t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    } else if (visit == 41) {
        cudaMemcpyAsync(pf->d_t_feats + (size_t)2 * T * RT_HIDDEN, pf->d_cur, t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    }

    const __nv_bfloat16* bx_k = pf->d_norm_q;
    const __nv_bfloat16* bx_v = pf->d_norm_q;
    if (phys > 0 && !is_global && pass_idx == 0) {
        batch_depth_mix_rmsnorm_bf16_kernel<<<T, 256, 0, rt->stream>>>(
            pf->d_blocks, pf->d_cur, rt->attn_res_attn_q[phys - 1], L.attn_norm,
            pf->d_norm_q, num_blocks, T, RT_HIDDEN);
    } else {
        float* inp_q = pf->d_cur;
        float* inp_k = pf->d_cur;
        float* inp_v = pf->d_cur;
        if (phys > 0) {
            int q_cnt = is_global ? 3 : 1;
            batch_depth_mix_kernel<<<dim3(q_cnt, T), 256, 0, rt->stream>>>(
                pf->d_blocks, pf->d_cur, rt->attn_res_attn_q[phys - 1], pf->d_mixed,
                num_blocks, q_cnt, T, RT_HIDDEN);
            inp_q = pf->d_mixed;
            inp_k = is_global ? (pf->d_mixed + (size_t)T * RT_HIDDEN) : pf->d_mixed;
            inp_v = is_global ? (pf->d_mixed + (size_t)2 * T * RT_HIDDEN) : pf->d_mixed;
        }
        if (pass_idx > 0) {
            float* c_q = pf->d_mixed;
            float* c_k = pf->d_mixed + (size_t)T * RT_HIDDEN;
            float* c_v = pf->d_mixed + (size_t)2 * T * RT_HIDDEN;
            const __nv_bfloat16* gq = is_global ? L.q_input_norm : L.attn_norm;
            const __nv_bfloat16* gk = is_global ? L.k_input_norm : L.attn_norm;
            const __nv_bfloat16* gv = is_global ? L.v_input_norm : L.attn_norm;
            rc = pf_run_loop_control_rmsnorm_bf16(rt, pf, T, phys, 1, -1, inp_k, pf->d_msgs + (size_t)T * RT_HIDDEN, gk, pf->d_norm_k, c_k);
            if (rc != 0) return rc;
            rc = pf_run_loop_control_rmsnorm_bf16(rt, pf, T, phys, 2, -1, inp_v, pf->d_msgs + (size_t)2 * T * RT_HIDDEN, gv, pf->d_norm_v, c_v);
            if (rc != 0) return rc;
            rc = pf_run_loop_control_rmsnorm_bf16(rt, pf, T, phys, 0, -1, inp_q, pf->d_msgs, gq, pf->d_norm_q, c_q);
            if (rc != 0) return rc;
            bx_k = pf->d_norm_k;
            bx_v = pf->d_norm_v;
        } else if (!is_global) {
            batch_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, rt->stream>>>(inp_q, L.attn_norm, pf->d_norm_q, T, RT_HIDDEN);
        } else {
            batch_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, rt->stream>>>(inp_q, L.q_input_norm, pf->d_norm_q, T, RT_HIDDEN);
            batch_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, rt->stream>>>(inp_k, L.k_input_norm, pf->d_norm_k, T, RT_HIDDEN);
            batch_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, rt->stream>>>(inp_v, L.v_input_norm, pf->d_norm_v, T, RT_HIDDEN);
            bx_k = pf->d_norm_k;
            bx_v = pf->d_norm_v;
        }
    }

    if ((rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_norm_q, L.wq, pf->d_q, T, RT_Q_DIM, RT_HIDDEN, 1.0f, 0.0f)) != 0) return rc;
    if ((rc = pf_cublas_gemm_bf16(rt->cublas, bx_k, L.wk, pf->d_k, T, RT_KV_DIM, RT_HIDDEN, 1.0f, 0.0f)) != 0) return rc;
    if ((rc = pf_cublas_gemm_bf16(rt->cublas, bx_v, L.wv, pf->d_v, T, RT_KV_DIM, RT_HIDDEN, 1.0f, 0.0f)) != 0) return rc;
    if ((rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_norm_q, L.wr, pf->d_r, T, RT_REL_DIM, RT_HIDDEN, 1.0f, 0.0f)) != 0) return rc;
    if ((rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_norm_q, L.gate_attn, pf->d_gate, T, RT_Q_DIM, RT_HIDDEN, 1.0f, 0.0f)) != 0) return rc;
    if ((rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_norm_q, L.attn_sink_proj, pf->d_sinks, T, RT_Q_HEADS, RT_HIDDEN, 1.0f, 0.0f)) != 0) return rc;

    if (is_global) {
        if ((rc = pf_cublas_gemm_bf16(rt->cublas, bx_k, L.k_sconv_proj, pf->d_dyn_bf16, T, 32, RT_HIDDEN, 1.0f, 0.0f)) != 0) return rc;
        bf16_to_f32_kernel<<<(T * 32 + 31) / 32, 32, 0, rt->stream>>>(pf->d_dyn_bf16, pf->d_dyn_f32, T * 32);
        // Launch K SConv4 per sequence, then compute V dyn taps cleanly (avoid overwriting d_dyn_f32 before K finishes)
        for (int b = 0; b < B; ++b) {
            int ss = seg_starts_host[b];
            int sl = seg_lens_host[b];
            float* st_visit = rt->sconv_state[visit] + (size_t)seq_slots_host[b] * RT_SCONV_CH * 3;
            launch_pf_sconv4_parallel(
                pf->d_k + (size_t)ss * RT_KV_DIM, L.k_sconv, pf->d_dyn_f32 + (size_t)ss * 32, st_visit,
                pf->d_k_conv + (size_t)ss * RT_KV_DIM, sl, RT_KV_DIM, RT_KV_HEADS, 1.0f / 3.0f, rt->stream);
        }
        if ((rc = pf_cublas_gemm_bf16(rt->cublas, bx_v, L.v_sconv_proj, pf->d_dyn_bf16, T, 32, RT_HIDDEN, 1.0f, 0.0f)) != 0) return rc;
        bf16_to_f32_kernel<<<(T * 32 + 31) / 32, 32, 0, rt->stream>>>(pf->d_dyn_bf16, pf->d_dyn_f32, T * 32);
        for (int b = 0; b < B; ++b) {
            int ss = seg_starts_host[b];
            int sl = seg_lens_host[b];
            float* st_visit = rt->sconv_state[visit] + (size_t)seq_slots_host[b] * RT_SCONV_CH * 3;
            launch_pf_sconv4_parallel(
                pf->d_v + (size_t)ss * RT_KV_DIM, L.v_sconv, pf->d_dyn_f32 + (size_t)ss * 32, st_visit + RT_KV_DIM * 3,
                pf->d_v_conv + (size_t)ss * RT_KV_DIM, sl, RT_KV_DIM, RT_KV_HEADS, 1.0f / 3.0f, rt->stream);
        }
    } else {
        const float inv_s5 = 1.0f / sqrtf(5.0f);
        for (int b = 0; b < B; ++b) {
            int ss = seg_starts_host[b];
            int sl = seg_lens_host[b];
            float* st_visit = rt->sconv_state[visit] + (size_t)seq_slots_host[b] * RT_SCONV_CH * 3;
            launch_pf_sconv4_parallel(
                pf->d_k + (size_t)ss * RT_KV_DIM, L.k_sconv, nullptr, st_visit,
                pf->d_k_conv + (size_t)ss * RT_KV_DIM, sl, RT_KV_DIM, RT_KV_HEADS, inv_s5, rt->stream);
            launch_pf_sconv4_parallel(
                pf->d_v + (size_t)ss * RT_KV_DIM, L.v_sconv, nullptr, st_visit + RT_KV_DIM * 3,
                pf->d_v_conv + (size_t)ss * RT_KV_DIM, sl, RT_KV_DIM, RT_KV_HEADS, inv_s5, rt->stream);
        }
    }

    // Per-sequence L2-Clip, V RMSNorm, KV write, and Causal Attention (pos_base = 0, sl <= 512 < 1024)
    for (int b = 0; b < B; ++b) {
        int ss = seg_starts_host[b];
        int sl = seg_lens_host[b];
        int seq = seq_slots_host[b];
        __nv_bfloat16* qb = pf->d_q + (size_t)ss * RT_Q_DIM;
        __nv_bfloat16* kb = pf->d_k_conv + (size_t)ss * RT_KV_DIM;
        __nv_bfloat16* vb = pf->d_v_conv + (size_t)ss * RT_KV_DIM;
        __nv_bfloat16* rb = pf->d_r + (size_t)ss * RT_REL_DIM;
        __nv_bfloat16* sb = pf->d_sinks + (size_t)ss * RT_Q_HEADS;
        __nv_bfloat16* gb = pf->d_gate + (size_t)ss * RT_Q_DIM;
        __nv_bfloat16* ob = pf->d_attn_out + (size_t)ss * RT_Q_DIM;

        batch_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, sl), 128, 0, rt->stream>>>(
            qb, L.q_l2_clip, RT_QK_CLIP, rt->d_b_pos_base, is_global ? 1 : 0, sl, RT_Q_HEADS, RT_HEAD_DIM);
        batch_head_scale_l2_clip_kernel<<<dim3(RT_KV_HEADS, sl), 128, 0, rt->stream>>>(
            kb, nullptr, RT_QK_CLIP, rt->d_b_pos_base, 0, sl, RT_KV_HEADS, RT_HEAD_DIM);
        batch_head_rmsnorm_no_gamma_kernel<<<dim3(RT_KV_HEADS, sl), 128, 0, rt->stream>>>(
            vb, sl, RT_KV_HEADS, RT_HEAD_DIM);
        batch_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, sl), 32, 0, rt->stream>>>(
            rb, L.rel_l2_clip, RT_REL_CLIP, rt->d_b_pos_base, is_global ? 1 : 0, sl, RT_Q_HEADS, RT_D_REL);

        if (is_global) {
            int g_slot = visit / 6;
            const int32_t* bt = rt->d_seq_block_tables + (size_t)seq * rt->max_global_pages;
            if (rt->use_kv12s) {
                batch_write_kv12s_kernel<<<dim3(8, sl), 64, 0, rt->stream>>>(
                    kb, vb,
                    rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                    rt->global_k_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                    rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                    rt->global_v_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                    rt->max_kv12_spill_slots,
                    bt, rt->d_b_pos_base, sl);
                launch_pf_attn_kv12s_gathered(
                    pf, qb, rb, L.rel_logits_proj_t, sb,
                    rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                    rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                    bt, 0, sl, ob, rt->stream, gb);
            } else {
                batch_write_kv_kernel<<<dim3((RT_KV_DIM + 255) / 256, sl), 256, 0, rt->stream>>>(
                    kb, vb, rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
                    bt, rt->d_b_pos_base, 0, sl);
                launch_pf_attn_bf16(
                    qb, rb, L.rel_logits_proj_t, sb,
                    rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
                    bt, 0, 0, sl, ob, rt->stream, gb);
            }
        } else {
            int l_slot = (visit / 6) * 5 + (visit % 6);
            size_t swa_seq_off = (size_t)seq * RT_SWA_RING * RT_KV_DIM;
            __nv_bfloat16* swa_k = rt->swa_k_ring[l_slot] + swa_seq_off;
            __nv_bfloat16* swa_v = rt->swa_v_ring[l_slot] + swa_seq_off;
            launch_pf_write_kv_swa_subtile(kb, vb, swa_k, swa_v, 0, sl, rt->stream);
            launch_pf_attn_bf16(
                qb, rb, L.rel_logits_proj_t, sb,
                swa_k, swa_v, nullptr, 0, 1, sl, ob, rt->stream, gb);
        }
    }

    if ((rc = pf_cublas_gemm_bf16(rt->cublas, pf->d_attn_out, L.wo, pf->d_wo_out, T, RT_HIDDEN, RT_Q_DIM, 1.0f, 0.0f)) != 0) return rc;
    const float inv_s5 = 1.0f / sqrtf(5.0f);
    int attn_add_a = 1;
    if (phys % 6 == 0) {
        batch_rms_norm_f32_to_f32_kernel<<<T, 256, 0, rt->stream>>>(
            pf->d_cur, pf->d_blocks + (size_t)num_blocks * T * RT_HIDDEN, T, RT_HIDDEN);
        num_blocks++;
        attn_add_a = 0;
    }
    for (int b = 0; b < B; ++b) {
        int ss = seg_starts_host[b];
        int sl = seg_lens_host[b];
        float* st_visit = rt->sconv_state[visit] + (size_t)seq_slots_host[b] * RT_SCONV_CH * 3;
        launch_pf_sconv4_residual_add_parallel(
            pf->d_wo_out + (size_t)ss * RT_HIDDEN, L.attn_sconv, nullptr, st_visit + (2 * RT_KV_DIM) * 3,
            pf->d_cur + (size_t)ss * RT_HIDDEN, attn_add_a, sl, RT_HIDDEN, 1, inv_s5, rt->stream);
    }

    if (pass_idx == 0) {
        batch_depth_mix_rmsnorm_bf16_kernel<<<T, 256, 0, rt->stream>>>(
            pf->d_blocks, pf->d_cur, rt->attn_res_mlp_q[phys], L.mlp_norm,
            pf->d_norm_q, num_blocks, T, RT_HIDDEN);
    } else {
        batch_depth_mix_kernel<<<dim3(1, T), 256, 0, rt->stream>>>(
            pf->d_blocks, pf->d_cur, rt->attn_res_mlp_q[phys], pf->d_mixed,
            num_blocks, 1, T, RT_HIDDEN);
        rc = pf_run_loop_control_rmsnorm_bf16(rt, pf, T, phys, 3, -1, pf->d_mixed, pf->d_msgs + (size_t)3 * T * RT_HIDDEN, L.mlp_norm, pf->d_norm_q, pf->d_mixed + (size_t)T * RT_HIDDEN);
        if (rc != 0) return rc;
    }

    static const bool sector_pf_enabled = inkling::sector_env_prefill_enabled();
    if (sector_pf_enabled && rt->sector_scratch && T >= rt->sector_min_m && T <= rt->sector_max_m &&
        (L.is_mxfp8 ? L.sector.has_mxfp8 : L.sector.has_nvfp4)) {
        batch_moe_router_logits_kernel<<<dim3(32, T), 128, 0, rt->stream>>>(
            pf->d_norm_q, L.mlp_gate_w, L.mlp_gate_bias, rt->d_b_router_sig, rt->d_b_router_sel, T);
        batch_moe_router_select_top8_kernel<<<T, 32, 0, rt->stream>>>(
            rt->d_b_router_sig, rt->d_b_router_sel, rt->d_b_top8_ids, rt->d_b_top8_w, T);
        rc = sector_launch_layer(
            rt->sector_scratch, L.sector, L.is_mxfp8, rt->sector_skip, rt->sector_det,
            pf->d_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
            pf->d_moe_out, T, rt->stream);
    } else {
        rc = pf_run_moe_layer_pal4(
            rt->cublas, pf, pf->d_norm_q,
            L.mlp_gate_w, L.mlp_gate_bias, L.is_mxfp8,
            L.w13_fp4, L.w13_scale, L.has_pal4 ? &L.w13_pal4 : nullptr, L.w13_amax, L.w13_outer_denom,
            L.w2_fp4, L.w2_scale, L.has_pal4 ? &L.w2_pal4 : nullptr, L.w2_amax, L.w2_outer_denom,
            pf->d_moe_out, T, rt->stream);
    }
    if (rc != 0) return rc;

    for (int b = 0; b < B; ++b) {
        int ss = seg_starts_host[b];
        int sl = seg_lens_host[b];
        float* st_visit = rt->sconv_state[visit] + (size_t)seq_slots_host[b] * RT_SCONV_CH * 3;
        launch_pf_sconv4_residual_add_parallel(
            pf->d_moe_out + (size_t)ss * RT_HIDDEN, L.mlp_sconv, nullptr, st_visit + (2 * RT_KV_DIM + RT_HIDDEN) * 3,
            pf->d_cur + (size_t)ss * RT_HIDDEN, 1, sl, RT_HIDDEN, 1, inv_s5, rt->stream);
    }
    return 0;
}

extern "C" int inkling_runtime_prefill_short_batch(
    void* handle,
    const int32_t* tokens_host,
    const int32_t* seq_slots_host,
    const int32_t* seg_starts_host,
    const int32_t* seg_lens_host,
    int B,
    int T,
    int inject_dflash_ctx
) {
    if (!handle || !tokens_host || !seq_slots_host || !seg_starts_host || !seg_lens_host) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (B < 2 || B > 8 || B > rt->max_seqs || T < B || T > PF_MAX) return -1;
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_NONE;
    rt->last_ms_spec_valid = false;
    rt->last_tree_M = 0;
    rt->last_tree_pos_base = -1;

    int expected = 0;
    uint32_t seen_slots = 0u;
    int32_t seen_pages[32];
    int num_seen_pages = 0;
    for (int b = 0; b < B; ++b) {
        if (tokens_host[b] < 0 || tokens_host[b] >= RT_VOCAB_UNPADDED) return -1;
        int s = seq_slots_host[b];
        int ss = seg_starts_host[b];
        int sl = seg_lens_host[b];
        if (s < 0 || s >= rt->max_seqs || (seen_slots & (1u << s)) != 0u) return -1;
        seen_slots |= (1u << s);
        if (ss != expected || sl < 17 || sl > 512 || ss + sl > T) return -1;
        expected += sl;
        int need_pg = (sl + RT_PAGE_SIZE - 1) >> 7;
        if (need_pg > rt->max_global_pages) return -2;
        const int32_t* bt_h = rt->h_seq_block_tables.data() + (size_t)s * rt->max_global_pages;
        for (int pg = 0; pg < need_pg; ++pg) {
            int32_t p = bt_h[pg];
            if (p < 0 || p >= rt->max_global_pages) return -4;
            for (int k = 0; k < num_seen_pages; ++k) {
                if (seen_pages[k] == p) return -4;
            }
            if (num_seen_pages >= 32) return -4;
            seen_pages[num_seen_pages++] = p;
        }
    }
    if (expected != T) return -1;
    for (int i = 0; i < T; ++i) {
        if (tokens_host[i] < 0 || tokens_host[i] >= RT_VOCAB_UNPADDED) return -1;
    }

    if (!rt->pf_scratch) {
        rt->pf_scratch = prefill_scratch_create();
        if (!rt->pf_scratch) return -3;
        const char* dis_pw = getenv("INKLING_DISABLE_PREWARM");
        if (!(dis_pw && dis_pw[0] == '1' && dis_pw[1] == '\0')) {
            pf_prewarm_cublas(rt->cublas, rt->pf_scratch, rt->stream);
        }
    }
    if (rt->l2_persist_win_bytes > 0) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        if (cudaStreamSetAttribute(rt->stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
            cudaGetLastError();
        }
    }

    PrefillScratch* pf = rt->pf_scratch;
    int zero_pos = 0;
    size_t t_hid_bytes = (size_t)T * RT_HIDDEN * sizeof(float);
    cudaError_t err;
    if ((err = cudaMemcpyAsync(pf->d_toks, tokens_host, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream)) != cudaSuccess) return static_cast<int>(err);
    if ((err = cudaMemcpyAsync(rt->d_b_pos_base, &zero_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream)) != cudaSuccess) return static_cast<int>(err);

    batch_embed_rmsnorm_f32_kernel<<<T, 256, 0, rt->stream>>>(rt->embed, rt->embed_norm, pf->d_toks, pf->d_cur, T);

    int num_blocks = 0;
    int visit = 0;
    int rc = 0;
    for (int il = 0; il < 6; ++il) {
        rc = pf_run_visit_short_batch(rt, pf, T, B, seq_slots_host, seg_starts_host, seg_lens_host, visit++, il, 0, num_blocks);
        if (rc != 0) return rc;
    }
    if ((err = cudaMemcpyAsync(pf->d_prelude, pf->d_cur, t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream)) != cudaSuccess) return static_cast<int>(err);
    int prelude_nblk = num_blocks;
    if ((err = cudaMemcpyAsync(pf->d_prelude_blk, pf->d_blocks, (size_t)prelude_nblk * t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream)) != cudaSuccess) return static_cast<int>(err);

    for (int pass = 0; pass < 3; ++pass) {
        int bank_n = 0;
        if (pass > 0) {
            bank_n = num_blocks - (prelude_nblk + 1);
            if (bank_n > 0) {
                if ((err = cudaMemcpyAsync(pf->d_bank, pf->d_blocks + (size_t)(prelude_nblk + 1) * T * RT_HIDDEN,
                    (size_t)bank_n * t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream)) != cudaSuccess) return static_cast<int>(err);
            }
            if ((err = cudaMemcpyAsync(pf->d_bank_out, pf->d_cur, t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream)) != cudaSuccess) return static_cast<int>(err);
            if ((err = cudaMemcpyAsync(pf->d_cur, pf->d_prelude, t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream)) != cudaSuccess) return static_cast<int>(err);
            if ((err = cudaMemcpyAsync(pf->d_blocks, pf->d_prelude_blk, (size_t)prelude_nblk * t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream)) != cudaSuccess) return static_cast<int>(err);
            num_blocks = prelude_nblk;
        }
        for (int ip = 6; ip < 18; ++ip) {
            if (pass > 0) {
                batch_depth_mix_kernel<<<dim3(4, T), 256, 0, rt->stream>>>(
                    pf->d_bank, pf->d_bank_out, rt->loop_msg_q[ip - 6], pf->d_msgs,
                    bank_n, 4, T, RT_HIDDEN);
            }
            rc = pf_run_visit_short_batch(rt, pf, T, B, seq_slots_host, seg_starts_host, seg_lens_host, visit++, ip, pass, num_blocks);
            if (rc != 0) return rc;
        }
    }
    for (int il = 18; il < 24; ++il) {
        rc = pf_run_visit_short_batch(rt, pf, T, B, seq_slots_host, seg_starts_host, seg_lens_host, visit++, il, 0, num_blocks);
        if (rc != 0) return rc;
    }

    if (inject_dflash_ctx && rt->dflash) {
        batch_depth_mix_kernel<<<dim3(1, T), 256, 0, rt->stream>>>(
            pf->d_blocks, pf->d_cur, rt->attn_res_output_q, pf->d_mixed,
            num_blocks, 1, T, RT_HIDDEN);
        batch_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, rt->stream>>>(pf->d_mixed, rt->final_norm, pf->d_norm_q, T, RT_HIDDEN);
        copy_bf16_to_f32_kernel<<<(T * RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
            pf->d_norm_q, pf->d_t_feats + (size_t)3 * T * RT_HIDDEN, T * RT_HIDDEN);
        for (int b = 0; b < B; ++b) {
            int drc = dflash_inject_context_seq_strided(
                rt->dflash, seq_slots_host[b], 1, pf->d_t_feats,
                seg_lens_host[b], T, seg_starts_host[b], 0, rt->stream);
            if (drc != 0) return drc;
        }
    }

    if (rt->l2_persist_win_bytes > 0 && rt->d_b_partial_out) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = rt->d_b_partial_out;
        attr.accessPolicyWindow.num_bytes = rt->l2_persist_win_bytes;
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(rt->stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
            cudaGetLastError();
        }
    }
    if (rt->use_kv12s) {
        if (!rt->d_kv12_any_ovf || !rt->h_kv12_any_ovf) return -20;
        cudaError_t cpy_e = cudaMemcpyAsync(rt->h_kv12_any_ovf, rt->d_kv12_any_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (cpy_e != cudaSuccess) return static_cast<int>(cpy_e);
        cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
        if (sync_err != cudaSuccess) return static_cast<int>(sync_err);
        if (*rt->h_kv12_any_ovf != 0) return -20;
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int inkling_runtime_dflash_ms_global_cap(void* handle) {
    if (!handle) return 0;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    return rt->dflash ? inkling::dflash_ms_global_cap(rt->dflash) : 0;
}

extern "C" int inkling_runtime_draft_block8_conf_seq(
    void* handle,
    int seq_slot,
    int ms_mode,
    int anchor_tok,
    int anchor_pos,
    int32_t* out_draft8_host,
    float* out_mean_margin_host
) {
    if (!handle || !out_draft8_host) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->dflash) return -1;
    if (anchor_tok < 0 || anchor_tok >= RT_VOCAB_UNPADDED) return -1;
    if (seq_slot < 0 || seq_slot >= rt->max_seqs) return -1;
    if (ms_mode == 0 && seq_slot != 0) return -1;
    int rc = inkling::dflash_draft_block8_conf_seq(
        rt->dflash, rt->embed, rt->embed_norm, seq_slot, ms_mode,
        anchor_tok, anchor_pos, 0, out_draft8_host, out_mean_margin_host, rt->stream);
    if (rc != 0) return rc;
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" int inkling_runtime_draft_block8_batch_seq(
    void* handle,
    int B,
    const int32_t* seq_slots_host,
    const int32_t* anchor_toks_host,
    const int32_t* anchor_pos_host,
    int32_t* out_drafts8_host,
    float* out_pos_probs_host,
    float* out_pos_margins_host,
    float* out_mean_margins_host
) {
    if (!handle || !seq_slots_host || !anchor_toks_host || !anchor_pos_host || !out_drafts8_host) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt->dflash) return -1;
    if (B <= 0 || B > rt->max_seqs || B > 8) return -1;
    for (int b = 0; b < B; ++b) {
        if (anchor_toks_host[b] < 0 || anchor_toks_host[b] >= RT_VOCAB_UNPADDED) return -1;
        if (seq_slots_host[b] < 0 || seq_slots_host[b] >= rt->max_seqs) return -1;
    }
    int rc = inkling::dflash_draft_block8_batch_seq(
        rt->dflash, rt->embed, rt->embed_norm, B,
        seq_slots_host, anchor_toks_host, anchor_pos_host,
        out_drafts8_host, out_pos_probs_host, out_pos_margins_host, out_mean_margins_host,
        rt->stream);
    if (rc != 0) return rc;
    return static_cast<int>(cudaPeekAtLastError());
}

namespace inkling {

static void multiseq_run_loop_control(
    InklingRuntimeHandle* rt,
    int B, int phys_layer, int ctrl_idx, bool has_any_lora,
    const float* cur_f32, const float* msg_f32, float* out_f32
) {
    const auto& L = rt->layers[phys_layer];
    int core_i = phys_layer - 6;

    batch_concat_two_rmsnorm_bf16_kernel<<<dim3(2, B), 256, 0, rt->stream>>>(cur_f32, msg_f32, rt->d_b_ctrl_in, B);
    launch_batch_loop_ctrl_down_1warp(rt->d_b_ctrl_in, L.ctrl_down[ctrl_idx], rt->d_b_ctrl_mid, B, rt->stream);
    if (has_any_lora) {
        launch_multi_lora_hetero_sgmv(
            rt->d_b_ctrl_in, rt->d_b_ctrl_mid,
            rt->d_ctrl_a_tbl[core_i][ctrl_idx][0], rt->d_ctrl_b_tbl[core_i][ctrl_idx][0],
            rt->d_lora_ctrl_scales, rt->d_lora_ctrl_ranks, rt->d_ms_token_slots,
            rt->d_b_lora_mid, B, 4608, 64, 16, rt->stream);
        launch_dense_gemm_bf16(rt->d_b_ctrl_mid, L.ctrl_forget[ctrl_idx], rt->d_b_ctrl_f, B, RT_HIDDEN, 64, 1, rt->stream);
        launch_dense_gemm_bf16(rt->d_b_ctrl_mid, L.ctrl_gain[ctrl_idx], rt->d_b_ctrl_g, B, RT_HIDDEN, 64, 1, rt->stream);
        launch_multi_lora_hetero_loop_ctrl_fg_fused(
            rt->d_b_ctrl_mid, rt->d_b_ctrl_f, rt->d_b_ctrl_g,
            rt->d_ctrl_a_tbl[core_i][ctrl_idx][1], rt->d_ctrl_b_tbl[core_i][ctrl_idx][1],
            rt->d_ctrl_a_tbl[core_i][ctrl_idx][2], rt->d_ctrl_b_tbl[core_i][ctrl_idx][2],
            rt->d_lora_ctrl_scales, rt->d_lora_ctrl_ranks, rt->d_ms_token_slots,
            rt->d_b_lora_mid, B, 64, RT_HIDDEN, 16, rt->stream);
        int n = B * RT_HIDDEN;
        apply_loop_control_f32_kernel<<<((n + 3) / 4 + 255) / 256, 256, 0, rt->stream>>>(
            cur_f32, msg_f32, rt->d_b_ctrl_f, rt->d_b_ctrl_g, out_f32, n);
    } else {
        launch_batch_fused_loop_ctrl_fg_apply(
            rt->d_b_ctrl_mid, L.ctrl_forget[ctrl_idx], L.ctrl_gain[ctrl_idx],
            cur_f32, msg_f32, out_f32, B, rt->stream);
    }
}

static void multiseq_run_visit(
    InklingRuntimeHandle* rt,
    int B, int visit, int phys, int pass_idx,
    int max_global_splits, bool has_any_lora,
    int& num_blocks
) {
    const auto& L = rt->layers[phys];
    bool is_global = L.is_global;
    constexpr size_t st_seq_stride = (size_t)RT_SCONV_CH * 3;
    constexpr size_t swa_seq_stride = (size_t)RT_SWA_RING * RT_KV_DIM;
    const float inv_s5 = 1.0f / sqrtf(5.0f);
    const float inv_s3 = 1.0f / 3.0f;

    // 1. Attention Residuals DepthMix + Loop Control + RMSNorm
    const __nv_bfloat16* bx_k = rt->d_b_norm_q;
    const __nv_bfloat16* bx_v = rt->d_b_norm_q;
    if (phys > 0 && !is_global && pass_idx == 0) {
        batch_depth_mix_rmsnorm_bf16_kernel<<<B, 256, 0, rt->stream>>>(
            rt->d_b_blocks, rt->d_b_cur, rt->attn_res_attn_q[phys - 1], L.attn_norm,
            rt->d_b_norm_q, num_blocks, B, RT_HIDDEN);
    } else {
        float* inp_q = rt->d_b_cur;
        float* inp_k = rt->d_b_cur;
        float* inp_v = rt->d_b_cur;
        if (phys > 0) {
            int q_cnt = is_global ? 3 : 1;
            batch_depth_mix_kernel<<<dim3(q_cnt, B), 256, 0, rt->stream>>>(
                rt->d_b_blocks, rt->d_b_cur, rt->attn_res_attn_q[phys - 1], rt->d_b_mixed,
                num_blocks, q_cnt, B, RT_HIDDEN);
            inp_q = rt->d_b_mixed;
            inp_k = is_global ? (rt->d_b_mixed + (size_t)B * RT_HIDDEN) : rt->d_b_mixed;
            inp_v = is_global ? (rt->d_b_mixed + (size_t)2 * B * RT_HIDDEN) : rt->d_b_mixed;
        }
        if (pass_idx > 0 && !has_any_lora) {
            const float* m0 = rt->d_b_msgs;
            const float* m1 = rt->d_b_msgs + (size_t)B * RT_HIDDEN;
            const float* m2 = rt->d_b_msgs + (size_t)2 * B * RT_HIDDEN;
            float* o0 = rt->d_b_ctrl_out;
            float* o1 = rt->d_b_ctrl_out + (size_t)B * RT_HIDDEN;
            float* o2 = rt->d_b_ctrl_out + (size_t)2 * B * RT_HIDDEN;
            batch_concat_two_rmsnorm_bf16_3way_kernel<<<dim3(2, B, 3), 256, 0, rt->stream>>>(
                inp_q, inp_k, inp_v, m0, m1, m2, rt->d_b_ctrl_in, B);
            launch_batch_loop_ctrl_down_1warp_3way(
                rt->d_b_ctrl_in, L.ctrl_down[0], L.ctrl_down[1], L.ctrl_down[2], rt->d_b_ctrl_mid, B, rt->stream);
            launch_batch_fused_loop_ctrl_fg_apply_3way(
                rt->d_b_ctrl_mid,
                L.ctrl_forget[0], L.ctrl_forget[1], L.ctrl_forget[2],
                L.ctrl_gain[0], L.ctrl_gain[1], L.ctrl_gain[2],
                inp_q, inp_k, inp_v, m0, m1, m2, rt->d_b_ctrl_out, B, rt->stream);
            const __nv_bfloat16* g0 = is_global ? L.q_input_norm : L.attn_norm;
            const __nv_bfloat16* g1 = is_global ? L.k_input_norm : L.attn_norm;
            const __nv_bfloat16* g2 = is_global ? L.v_input_norm : L.attn_norm;
            batch_rms_norm_f32_to_bf16_3way_kernel<<<dim3(B, 3), 256, 0, rt->stream>>>(
                o0, o1, o2, g0, g1, g2, rt->d_b_norm_q, rt->d_b_norm_k, rt->d_b_norm_v, B, RT_HIDDEN);
            bx_k = rt->d_b_norm_k;
            bx_v = rt->d_b_norm_v;
        } else {
            if (pass_idx > 0) {
                float* c_q = rt->d_b_mixed;
                float* c_k = rt->d_b_mixed + (size_t)B * RT_HIDDEN;
                float* c_v = rt->d_b_mixed + (size_t)2 * B * RT_HIDDEN;
                multiseq_run_loop_control(rt, B, phys, 1, has_any_lora, inp_k, rt->d_b_msgs + (size_t)B * RT_HIDDEN, c_k);
                multiseq_run_loop_control(rt, B, phys, 2, has_any_lora, inp_v, rt->d_b_msgs + (size_t)2 * B * RT_HIDDEN, c_v);
                multiseq_run_loop_control(rt, B, phys, 0, has_any_lora, inp_q, rt->d_b_msgs, c_q);
                inp_q = c_q; inp_k = c_k; inp_v = c_v;
            }
            if (!is_global) {
                batch_rms_norm_f32_to_bf16_kernel<<<B, 256, 0, rt->stream>>>(inp_q, L.attn_norm, rt->d_b_norm_q, B, RT_HIDDEN);
                if (pass_idx > 0) {
                    batch_rms_norm_f32_to_bf16_kernel<<<B, 256, 0, rt->stream>>>(inp_k, L.attn_norm, rt->d_b_norm_k, B, RT_HIDDEN);
                    batch_rms_norm_f32_to_bf16_kernel<<<B, 256, 0, rt->stream>>>(inp_v, L.attn_norm, rt->d_b_norm_v, B, RT_HIDDEN);
                    bx_k = rt->d_b_norm_k;
                    bx_v = rt->d_b_norm_v;
                }
            } else {
                batch_rms_norm_f32_to_bf16_kernel<<<B, 256, 0, rt->stream>>>(inp_q, L.q_input_norm, rt->d_b_norm_q, B, RT_HIDDEN);
                batch_rms_norm_f32_to_bf16_kernel<<<B, 256, 0, rt->stream>>>(inp_k, L.k_input_norm, rt->d_b_norm_k, B, RT_HIDDEN);
                batch_rms_norm_f32_to_bf16_kernel<<<B, 256, 0, rt->stream>>>(inp_v, L.v_input_norm, rt->d_b_norm_v, B, RT_HIDDEN);
                bx_k = rt->d_b_norm_k;
                bx_v = rt->d_b_norm_v;
            }
        }
    }

    // 2. Shared base 6-proj dense GEMM (reads immutable base weights ONCE across all B concurrent tenants!)
    bool use_p12 = (rt->use_pico12 != 0 && rt->inplace_merged_slot < 0);
    if (use_p12) {
        launch_batch_fused_attn_6proj_pico12(
            rt->d_b_norm_q, bx_k, bx_v,
            L.wq_p12, L.wk_p12, L.wv_p12, L.wr_p12, L.gate_attn_p12, L.attn_sink_proj,
            rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_r, rt->d_b_gate, rt->d_b_sinks,
            B, rt->stream);
    } else {
        launch_batch_fused_attn_6proj(
            rt->d_b_norm_q, bx_k, bx_v,
            L.wq, L.wk, L.wv, L.wr, L.gate_attn, L.attn_sink_proj,
            rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_r, rt->d_b_gate, rt->d_b_sinks,
            B, rt->stream);
    }

    // Heterogeneous per-token Multi-LoRA SGMV (Base = -1 no-op, deduplicated slot weight reuse!)
    if (has_any_lora) {
        launch_multi_lora_hetero_qkvg_fused(
            rt->d_b_norm_q, bx_k, bx_v,
            rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_gate,
            rt->d_attn_a_tbl[phys][0], rt->d_attn_a_tbl[phys][1],
            rt->d_attn_a_tbl[phys][2], rt->d_attn_a_tbl[phys][3],
            rt->d_attn_b_tbl[phys][0], rt->d_attn_b_tbl[phys][1],
            rt->d_attn_b_tbl[phys][2], rt->d_attn_b_tbl[phys][3],
            rt->d_lora_attn_scales, rt->d_lora_attn_ranks, rt->d_ms_token_slots,
            rt->d_b_lora_mid, B, RT_HIDDEN, 64, rt->stream);
    }

    // 3. Per-sequence SConv4, L2-Clip, RelBias, KV Write & Split Attention
    float* st_visit = rt->sconv_state[visit];
    if (is_global) {
        launch_dense_gemm_bf16(bx_k, L.k_sconv_proj, rt->d_b_dyn_bf16, B, 32, RT_HIDDEN, 1, rt->stream);
        bf16_to_f32_kernel<<<(B * 32 + 31) / 32, 32, 0, rt->stream>>>(rt->d_b_dyn_bf16, rt->d_b_dyn_f32, B * 32);
        multiseq_sconv4_step_kernel<<<dim3((RT_KV_DIM + 255) / 256, B), 256, 0, rt->stream>>>(
            rt->d_b_k, L.k_sconv, rt->d_b_dyn_f32, st_visit, st_seq_stride, 0, rt->d_ms_seq_slots, rt->d_b_k_conv, B, RT_KV_DIM, RT_KV_HEADS, inv_s3);

        launch_dense_gemm_bf16(bx_v, L.v_sconv_proj, rt->d_b_dyn_bf16, B, 32, RT_HIDDEN, 1, rt->stream);
        bf16_to_f32_kernel<<<(B * 32 + 31) / 32, 32, 0, rt->stream>>>(rt->d_b_dyn_bf16, rt->d_b_dyn_f32, B * 32);
        multiseq_sconv4_step_kernel<<<dim3((RT_KV_DIM + 255) / 256, B), 256, 0, rt->stream>>>(
            rt->d_b_v, L.v_sconv, rt->d_b_dyn_f32, st_visit, st_seq_stride, RT_KV_DIM * 3, rt->d_ms_seq_slots, rt->d_b_v_conv, B, RT_KV_DIM, RT_KV_HEADS, inv_s3);

        multiseq_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, B), 128, 0, rt->stream>>>(
            rt->d_b_q, L.q_l2_clip, RT_QK_CLIP, rt->d_ms_seq_pos, 1, B, RT_Q_HEADS, RT_HEAD_DIM);
        multiseq_head_scale_l2_clip_kernel<<<dim3(RT_KV_HEADS, B), 128, 0, rt->stream>>>(
            rt->d_b_k_conv, nullptr, RT_QK_CLIP, rt->d_ms_seq_pos, 0, B, RT_KV_HEADS, RT_HEAD_DIM);
        batch_head_rmsnorm_no_gamma_kernel<<<dim3(RT_KV_HEADS, B), 128, 0, rt->stream>>>(
            rt->d_b_v_conv, B, RT_KV_HEADS, RT_HEAD_DIM);
        multiseq_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, B), 32, 0, rt->stream>>>(
            rt->d_b_r, L.rel_l2_clip, RT_REL_CLIP, rt->d_ms_seq_pos, 1, B, RT_Q_HEADS, RT_D_REL);
        static const bool onthefly_ms_rb = []() {
            const char* env = getenv("INKLING_ONTHEFLY_MS_REL_BIAS");
            return (env && env[0] == '1' && env[1] == '\0');
        }();
        const float* rb_ptr = onthefly_ms_rb ? nullptr : rt->d_b_rel_bias;
        if (!onthefly_ms_rb) {
            multiseq_compute_rel_bias_fast_kernel<<<dim3(RT_Q_HEADS, B), 256, 0, rt->stream>>>(
                rt->d_b_r, L.rel_logits_proj, rt->d_b_sinks, rt->d_ms_seq_pos, rt->d_b_rel_bias, B);
        }

        int g_slot = visit / 6;
        if (rt->use_kv12s) {
            multiseq_write_kv12s_kernel<<<dim3(8, B), 64, 0, rt->stream>>>(
                rt->d_b_k_conv, rt->d_b_v_conv,
                rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                rt->global_k_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                rt->global_v_kv12_spill_cnt[g_slot], rt->d_kv12_any_ovf,
                rt->max_kv12_spill_slots,
                rt->d_seq_block_tables, rt->max_global_pages,
                rt->d_ms_seq_slots, rt->d_ms_seq_pos, B);
            launch_multiseq_attn_kv12s_stage1(
                rt->d_b_q, rb_ptr, rt->d_b_r, L.rel_logits_proj_t, rt->d_b_sinks,
                rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                rt->d_seq_block_tables, rt->max_global_pages,
                rt->d_ms_seq_slots, rt->d_ms_seq_pos,
                max_global_splits, B,
                rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, rt->stream);
        } else {
            multiseq_write_kv_bf16_kernel<<<dim3((RT_KV_DIM + 255) / 256, B), 256, 0, rt->stream>>>(
                rt->d_b_k_conv, rt->d_b_v_conv, rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
                rt->d_seq_block_tables, rt->max_global_pages, swa_seq_stride,
                rt->d_ms_seq_slots, rt->d_ms_seq_pos, 0, B);
            launch_multiseq_attn_bf16_stage1(
                rt->d_b_q, rb_ptr, rt->d_b_r, L.rel_logits_proj_t, rt->d_b_sinks,
                rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
                rt->d_seq_block_tables, rt->max_global_pages, swa_seq_stride,
                rt->d_ms_seq_slots, rt->d_ms_seq_pos, 0, max_global_splits, B,
                rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, rt->stream);
        }
        batch_causal_attn_split_stage2<<<dim3(24, B), 128, 0, rt->stream>>>(
            rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, max_global_splits, rt->d_b_attn_out, rt->d_b_gate);
    } else {
        int l_slot = (visit / 6) * 5 + (visit % 6);
        multiseq_sconv4_step_kernel<<<dim3((RT_KV_DIM + 255) / 256, B), 256, 0, rt->stream>>>(
            rt->d_b_k, L.k_sconv, nullptr, st_visit, st_seq_stride, 0, rt->d_ms_seq_slots, rt->d_b_k_conv, B, RT_KV_DIM, RT_KV_HEADS, inv_s5);
        multiseq_sconv4_step_kernel<<<dim3((RT_KV_DIM + 255) / 256, B), 256, 0, rt->stream>>>(
            rt->d_b_v, L.v_sconv, nullptr, st_visit, st_seq_stride, RT_KV_DIM * 3, rt->d_ms_seq_slots, rt->d_b_v_conv, B, RT_KV_DIM, RT_KV_HEADS, inv_s5);
        multiseq_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, B), 128, 0, rt->stream>>>(
            rt->d_b_q, L.q_l2_clip, RT_QK_CLIP, rt->d_ms_seq_pos, 0, B, RT_Q_HEADS, RT_HEAD_DIM);
        multiseq_head_scale_l2_clip_kernel<<<dim3(RT_KV_HEADS, B), 128, 0, rt->stream>>>(
            rt->d_b_k_conv, nullptr, RT_QK_CLIP, rt->d_ms_seq_pos, 0, B, RT_KV_HEADS, RT_HEAD_DIM);
        batch_head_rmsnorm_no_gamma_kernel<<<dim3(RT_KV_HEADS, B), 128, 0, rt->stream>>>(
            rt->d_b_v_conv, B, RT_KV_HEADS, RT_HEAD_DIM);
        multiseq_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, B), 32, 0, rt->stream>>>(
            rt->d_b_r, L.rel_l2_clip, RT_REL_CLIP, rt->d_ms_seq_pos, 0, B, RT_Q_HEADS, RT_D_REL);
        static const bool onthefly_ms_rb = []() {
            const char* env = getenv("INKLING_ONTHEFLY_MS_REL_BIAS");
            return (env && env[0] == '1' && env[1] == '\0');
        }();
        const float* rb_ptr = onthefly_ms_rb ? nullptr : rt->d_b_rel_bias;
        if (!onthefly_ms_rb) {
            multiseq_compute_rel_bias_fast_kernel<<<dim3(RT_Q_HEADS, B), 256, 0, rt->stream>>>(
                rt->d_b_r, L.rel_logits_proj, rt->d_b_sinks, rt->d_ms_seq_pos, rt->d_b_rel_bias, B);
        }
        multiseq_write_kv_bf16_kernel<<<dim3((RT_KV_DIM + 255) / 256, B), 256, 0, rt->stream>>>(
            rt->d_b_k_conv, rt->d_b_v_conv, rt->swa_k_ring[l_slot], rt->swa_v_ring[l_slot],
            nullptr, rt->max_global_pages, swa_seq_stride,
            rt->d_ms_seq_slots, rt->d_ms_seq_pos, 1, B);
        const int swa_splits = inkling_varlen_swa_splits_override(B, 8);
        launch_multiseq_attn_bf16_stage1(
            rt->d_b_q, rb_ptr, rt->d_b_r, L.rel_logits_proj_t, rt->d_b_sinks,
            rt->swa_k_ring[l_slot], rt->swa_v_ring[l_slot],
            nullptr, rt->max_global_pages, swa_seq_stride,
            rt->d_ms_seq_slots, rt->d_ms_seq_pos, 1, swa_splits, B,
            rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, rt->stream);
        batch_causal_attn_split_stage2<<<dim3(24, B), 128, 0, rt->stream>>>(
            rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, swa_splits, rt->d_b_attn_out, rt->d_b_gate);
    }

    // 4. Shared Wo + Heterogeneous LoRA O + Per-seq Post-Attn SConv4 & Residual
    if (use_p12) {
        launch_batch_dense_gemm_pico12(rt->d_b_attn_out, L.wo_p12, rt->d_b_wo_out, B, rt->stream);
    } else {
        launch_dense_gemm_bf16(rt->d_b_attn_out, L.wo, rt->d_b_wo_out, B, RT_HIDDEN, RT_Q_DIM, 1, rt->stream);
    }
    if (has_any_lora) {
        launch_multi_lora_hetero_sgmv(rt->d_b_attn_out, rt->d_b_wo_out, rt->d_attn_a_tbl[phys][4], rt->d_attn_b_tbl[phys][4],
            rt->d_lora_attn_scales, rt->d_lora_attn_ranks, rt->d_ms_token_slots, rt->d_b_lora_mid, B, RT_Q_DIM, RT_HIDDEN, 64, rt->stream);
    }
    int attn_add_a = 1;
    if (phys % 6 == 0) {
        batch_rms_norm_f32_to_f32_kernel<<<B, 256, 0, rt->stream>>>(
            rt->d_b_cur, rt->d_b_blocks + (size_t)num_blocks * B * RT_HIDDEN, B, RT_HIDDEN);
        num_blocks++;
        attn_add_a = 0;
    }
    multiseq_sconv4_residual_add_kernel<<<dim3((RT_HIDDEN + 255) / 256, B), 256, 0, rt->stream>>>(
        rt->d_b_wo_out, L.attn_sconv, nullptr, st_visit, st_seq_stride, (2 * RT_KV_DIM) * 3,
        rt->d_ms_seq_slots, rt->d_b_cur, attn_add_a, B, RT_HIDDEN, 1, inv_s5);

    // 5. Shared MoE FFN across ALL B concurrent tenants (1 weight read!)
    if (pass_idx == 0) {
        batch_depth_mix_rmsnorm_bf16_kernel<<<B, 256, 0, rt->stream>>>(
            rt->d_b_blocks, rt->d_b_cur, rt->attn_res_mlp_q[phys], L.mlp_norm,
            rt->d_b_norm_q, num_blocks, B, RT_HIDDEN);
    } else {
        batch_depth_mix_kernel<<<dim3(1, B), 256, 0, rt->stream>>>(
            rt->d_b_blocks, rt->d_b_cur, rt->attn_res_mlp_q[phys], rt->d_b_mixed,
            num_blocks, 1, B, RT_HIDDEN);
        multiseq_run_loop_control(rt, B, phys, 3, has_any_lora, rt->d_b_mixed, rt->d_b_msgs + (size_t)3 * B * RT_HIDDEN, rt->d_b_mixed + (size_t)B * RT_HIDDEN);
        batch_rms_norm_f32_to_bf16_kernel<<<B, 256, 0, rt->stream>>>(rt->d_b_mixed + (size_t)B * RT_HIDDEN, L.mlp_norm, rt->d_b_norm_q, B, RT_HIDDEN);
    }

    batch_moe_router_logits_kernel<<<dim3(32, B), 128, 0, rt->stream>>>(
        rt->d_b_norm_q, L.mlp_gate_w, L.mlp_gate_bias, rt->d_b_router_sig, rt->d_b_router_sel, B);
    batch_moe_router_select_top8_kernel<<<B, 32, 0, rt->stream>>>(
        rt->d_b_router_sig, rt->d_b_router_sel, rt->d_b_top8_ids, rt->d_b_top8_w, B);

    if (rt->sector_scratch && B >= rt->sector_min_m && B <= rt->sector_max_m &&
        (L.is_mxfp8 ? L.sector.has_mxfp8 : L.sector.has_nvfp4)) {
        sector_launch_layer(
            rt->sector_scratch, L.sector, L.is_mxfp8, rt->sector_skip, rt->sector_det,
            rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
            rt->d_b_moe_out, B, rt->stream);
    } else if (L.is_mxfp8) {
        if (L.has_ep3) {
            inkling_cuda_mxfp8_moe_layer_exppal3(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_ep3.d_pal, L.w13_ep3.d_sm4, L.w13_ep3.d_exp3, L.w13_ep3.d_row_esc_off, L.w13_ep3.d_esc_pairs, L.mx13,
                L.w2_ep3.d_pal, L.w2_ep3.d_sm4, L.w2_ep3.d_exp3, L.w2_ep3.d_row_esc_off, L.w2_ep3.d_esc_pairs, L.mx2,
                rt->d_b_moe_out, B, rt->stream);
        } else {
            inkling_cuda_mxfp8_moe_layer(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_fp4, L.mx13, L.w2_fp4, L.mx2,
                rt->d_b_moe_out, B, rt->stream);
        }
    } else {
        if (L.has_pal4) {
            const int w13t = L.w13_pal4.d_nibbles_t ? 1 : 0;
            const int w2t = L.w2_pal4.d_nibbles_t ? 1 : 0;
            inkling_cuda_nvfp4_moe_layer_pal4_wt(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_fp4, L.w13_pal4.d_pal, w13t ? L.w13_pal4.d_nibbles_t : L.w13_pal4.d_nibbles,
                L.w13_pal4.d_row_esc_off, L.w13_pal4.d_esc_pairs, L.w13_amax, L.w13_outer_denom,
                L.w2_fp4, L.w2_pal4.d_pal, w2t ? L.w2_pal4.d_nibbles_t : L.w2_pal4.d_nibbles,
                L.w2_pal4.d_row_esc_off, L.w2_pal4.d_esc_pairs, L.w2_amax, L.w2_outer_denom,
                rt->d_b_moe_out, B, w13t, w2t, rt->stream);
        } else {
            inkling_cuda_nvfp4_moe_layer(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_fp4, L.w13_scale, L.w13_amax, L.w13_outer_denom,
                L.w2_fp4, L.w2_scale, L.w2_amax, L.w2_outer_denom,
                rt->d_b_moe_out, B, 2, rt->stream);
        }
    }
    multiseq_sconv4_residual_add_kernel<<<dim3((RT_HIDDEN + 255) / 256, B), 256, 0, rt->stream>>>(
        rt->d_b_moe_out, L.mlp_sconv, nullptr, st_visit, st_seq_stride, (2 * RT_KV_DIM + RT_HIDDEN) * 3,
        rt->d_ms_seq_slots, rt->d_b_cur, 1, B, RT_HIDDEN, 1, inv_s5);
}

} // namespace inkling

namespace inkling {

static void emit_multiseq_48visit_body(
    InklingRuntimeHandle* rt,
    int B,
    int max_global_splits,
    bool has_any_lora,
    bool do_logits
) {
    size_t b_hid_bytes = (size_t)B * RT_HIDDEN * sizeof(float);
    batch_embed_rmsnorm_f32_kernel<<<B, 256, 0, rt->stream>>>(rt->embed, rt->embed_norm, rt->d_b_toks, rt->d_b_cur, B);

    int num_blocks = 0;
    int visit = 0;
    for (int il = 0; il < 6; ++il) {
        multiseq_run_visit(rt, B, visit++, il, 0, max_global_splits, has_any_lora, num_blocks);
    }

    cudaMemcpyAsync(rt->d_b_prelude, rt->d_b_cur, b_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    int prelude_nblk = num_blocks;
    cudaMemcpyAsync(rt->d_b_prelude_blk, rt->d_b_blocks, (size_t)prelude_nblk * b_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);

    for (int pass = 0; pass < 3; ++pass) {
        int bank_n = 0;
        if (pass > 0) {
            bank_n = num_blocks - (prelude_nblk + 1);
            if (bank_n > 0) {
                cudaMemcpyAsync(rt->d_b_bank, rt->d_b_blocks + (size_t)(prelude_nblk + 1) * B * RT_HIDDEN,
                    (size_t)bank_n * b_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            }
            cudaMemcpyAsync(rt->d_b_bank_out, rt->d_b_cur, b_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(rt->d_b_cur, rt->d_b_prelude, b_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(rt->d_b_blocks, rt->d_b_prelude_blk, (size_t)prelude_nblk * b_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            num_blocks = prelude_nblk;
        }
        for (int ip = 6; ip < 18; ++ip) {
            if (pass > 0) {
                batch_depth_mix_kernel<<<dim3(4, B), 256, 0, rt->stream>>>(
                    rt->d_b_bank, rt->d_b_bank_out, rt->loop_msg_q[ip - 6], rt->d_b_msgs,
                    bank_n, 4, B, RT_HIDDEN);
            }
            multiseq_run_visit(rt, B, visit++, ip, pass, max_global_splits, has_any_lora, num_blocks);
        }
    }

    for (int il = 18; il < 24; ++il) {
        multiseq_run_visit(rt, B, visit++, il, 0, max_global_splits, has_any_lora, num_blocks);
    }

    if (do_logits) {
        batch_depth_mix_rmsnorm_bf16_kernel<<<B, 256, 0, rt->stream>>>(
            rt->d_b_blocks, rt->d_b_cur, rt->attn_res_output_q, rt->final_norm,
            rt->d_b_norm_q, num_blocks, B, RT_HIDDEN);
        if (rt->use_cert_i4 && rt->unembed_i4_q) {
            launch_batch_certified_lm_head_argmax_i4(
                rt->d_b_norm_q, rt->unembed,
                rt->unembed_i4_q, rt->unembed_i4_sc, rt->unembed_i4_rt, rt->unembed_i4_nv,
                rt->d_b_logits, rt->d_b_cert_max_lb,
                rt->d_b_cert_cands, rt->d_b_cert_cnt,
                rt->d_b_cert_part_v, rt->d_b_cert_part_id,
                rt->d_b_cert_done_cnt, rt->d_b_argmax_out,
                B, rt->stream);
        } else {
            launch_batch_certified_lm_head_argmax(
                rt->d_b_norm_q, rt->unembed,
                rt->unembed_i6_q, rt->unembed_i6_sc, rt->unembed_i6_rt, rt->unembed_i6_nv,
                rt->d_b_logits, rt->d_b_cert_max_lb,
                rt->d_b_cert_cands, rt->d_b_cert_cnt,
                rt->d_b_cert_part_v, rt->d_b_cert_part_id,
                rt->d_b_cert_done_cnt, rt->d_b_argmax_out,
                B, rt->stream);
        }
    }
}

} // namespace inkling

extern "C" int inkling_runtime_forward_multi_seq(
    void* handle,
    const int32_t* tokens_host,
    const int32_t* seq_slots_host,
    const int32_t* positions_host,
    const int32_t* adapter_slots_host,
    int B,
    int compute_logits,
    int32_t* out_argmax_host
) {
    if (!handle || !tokens_host || !seq_slots_host || !positions_host || !adapter_slots_host) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (B < 1 || B > rt->max_seqs || B > 16) return -1;
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_NONE;
    rt->last_ms_spec_valid = false;
    rt->last_tree_M = 0;
    rt->last_tree_pos_base = -1;
    int max_tok_pos = rt->max_global_pages * RT_PAGE_SIZE;
    bool has_any_lora = false;
    int max_global_splits = 6;
    uint32_t seen_seq_slots = 0u;
    for (int b = 0; b < B; ++b) {
        if (tokens_host[b] < 0 || tokens_host[b] >= RT_VOCAB_UNPADDED) return -1;
        int s = seq_slots_host[b];
        if (s < 0 || s >= rt->max_seqs) return -1;
        if ((seen_seq_slots & (1u << s)) != 0u) return -1;
        seen_seq_slots |= (1u << s);
        if (positions_host[b] < 0 || positions_host[b] >= max_tok_pos) return -2;
        int as = adapter_slots_host[b];
        if (as < -1 || as >= rt->max_lora_slots) return -1;
        if (as >= 0) {
            if (!rt->lora_slots[as].loaded) return -1;
            has_any_lora = true;
        }
        int sp = inkling::inkling_varlen_c4_splits_override(
            B, positions_host[b], (positions_host[b] < 1024) ? 6 : ((positions_host[b] < 16384) ? 24 : 48));
        if (sp > max_global_splits) max_global_splits = sp;
    }

    int split_bucket = (max_global_splits <= 6) ? 0 : ((max_global_splits <= 24) ? 1 : 2);
    bool do_logits = (compute_logits && out_argmax_host);

    cudaError_t h2d_err = cudaMemcpyAsync(rt->d_b_toks, tokens_host, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
    if (h2d_err == cudaSuccess) h2d_err = cudaMemcpyAsync(rt->d_ms_seq_slots, seq_slots_host, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
    if (h2d_err == cudaSuccess) h2d_err = cudaMemcpyAsync(rt->d_ms_seq_pos, positions_host, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
    if (h2d_err == cudaSuccess) h2d_err = cudaMemcpyAsync(rt->d_ms_token_slots, adapter_slots_host, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
    if (h2d_err != cudaSuccess) return static_cast<int>(h2d_err);

    // Phase B.1: 100% CUDA-Graphed 48-visit heterogeneous multi-seq decode!
    // All dynamic per-token inputs reside in device memory (d_b_toks, d_ms_seq_slots,
    // d_ms_seq_pos, d_ms_token_slots, d_seq_block_tables), so one graph serves every
    // adapter mix and sequence position inside the split bucket.
    auto key = std::make_tuple(B, split_bucket, has_any_lora ? 1 : 0, do_logits ? 1 : 0);
    auto it = rt->multiseq_graph_cache.find(key);
    if (it == rt->multiseq_graph_cache.end()) {
        inkling::emit_multiseq_48visit_body(rt, B, max_global_splits, has_any_lora, do_logits);
        cudaError_t sync_w = cudaStreamSynchronize(rt->stream);
        if (sync_w != cudaSuccess) return static_cast<int>(sync_w);
        rt->multiseq_graph_cache[key] = nullptr;
    } else if (it->second == nullptr) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaError_t beg_err = cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal);
        if (beg_err != cudaSuccess) return static_cast<int>(beg_err);
        inkling::emit_multiseq_48visit_body(rt, B, max_global_splits, has_any_lora, do_logits);
        cudaError_t cap_err = cudaStreamEndCapture(rt->stream, &graph);
        if (cap_err != cudaSuccess || graph == nullptr) {
            if (graph) cudaGraphDestroy(graph);
            return (cap_err != cudaSuccess) ? static_cast<int>(cap_err) : -5;
        }
        cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (inst_err != cudaSuccess || exec == nullptr) {
            return (inst_err != cudaSuccess) ? static_cast<int>(inst_err) : -6;
        }
        it->second = exec;
        cudaError_t launch_err = cudaGraphLaunch(exec, rt->stream);
        if (launch_err != cudaSuccess) return static_cast<int>(launch_err);
    } else {
        cudaError_t launch_err = cudaGraphLaunch(it->second, rt->stream);
        if (launch_err != cudaSuccess) return static_cast<int>(launch_err);
    }
    static uint64_t s_ms_route_step = 0;
    if ((++s_ms_route_step % 200) == 0) {
        inkling_cuda_moe_route_prof_dump(rt->stream);
    }

    if (do_logits) {
        cudaError_t d2h_err = cudaMemcpyAsync(out_argmax_host, rt->d_b_argmax_out, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (d2h_err != cudaSuccess) return static_cast<int>(d2h_err);
    }
    if (rt->use_kv12s) {
        if (!rt->d_kv12_any_ovf || !rt->h_kv12_any_ovf) return -20;
        cudaError_t d2h_err = cudaMemcpyAsync(rt->h_kv12_any_ovf, rt->d_kv12_any_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (d2h_err != cudaSuccess) return static_cast<int>(d2h_err);
    }
    if (do_logits || rt->use_kv12s) {
        cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
        if (sync_err != cudaSuccess) return static_cast<int>(sync_err);
        if (rt->use_kv12s && *rt->h_kv12_any_ovf != 0) return -20;
    }
    return static_cast<int>(cudaGetLastError());
}

// ===========================================================================
// R222: Ragged Multi-Sequence Linear Speculative Verify & Accepted-Only Commit
// ===========================================================================
namespace inkling {

static inline int ms_spec_splits_for_pos(int pos) {
    return (pos < 1024) ? 6 : ((pos < 16384) ? 24 : 48);
}

struct MsKernelProf {
    bool active;
    cudaEvent_t a, b;
    double dm_ctrl, dense6, kv12s, swa, wo_sc, moe, lm_head;
    void rec_start(cudaStream_t s) { if (active) cudaEventRecord(a, s); }
    void rec_end(cudaStream_t s, double& acc) {
        if (!active) return;
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        acc += static_cast<double>(ms);
    }
};

static int multiseq_spec_run_visit(
    InklingRuntimeHandle* rt,
    int T, int B, int max_l_gt4, int visit, int phys, int pass_idx,
    int max_global_splits, bool has_any_lora,
    int& num_blocks,
    MsKernelProf* kprof = nullptr
) {
    const auto& L = rt->layers[phys];
    bool is_global = L.is_global;
    constexpr size_t st_seq_stride = (size_t)RT_SCONV_CH * 3;
    constexpr size_t swa_seq_stride = (size_t)RT_SWA_RING * RT_KV_DIM;
    const float inv_s5 = 1.0f / sqrtf(5.0f);
    const float inv_s3 = 1.0f / 3.0f;

    // Capture 4-tap target features BEFORE visits {5, 23, 41}
    size_t t_hid_bytes = (size_t)T * RT_HIDDEN * sizeof(float);
    if (visit == 5) {
        cudaMemcpyAsync(rt->d_t_feats + (size_t)0 * T * RT_HIDDEN, rt->d_b_cur, t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    } else if (visit == 23) {
        cudaMemcpyAsync(rt->d_t_feats + (size_t)1 * T * RT_HIDDEN, rt->d_b_cur, t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    } else if (visit == 41) {
        cudaMemcpyAsync(rt->d_t_feats + (size_t)2 * T * RT_HIDDEN, rt->d_b_cur, t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    }

    // 1. Attention Residuals DepthMix + Loop Control + RMSNorm
    if (kprof) kprof->rec_start(rt->stream);
    const __nv_bfloat16* bx_k = rt->d_b_norm_q;
    const __nv_bfloat16* bx_v = rt->d_b_norm_q;
    if (phys > 0 && !is_global && pass_idx == 0) {
        batch_depth_mix_rmsnorm_bf16_kernel<<<T, 256, 0, rt->stream>>>(
            rt->d_b_blocks, rt->d_b_cur, rt->attn_res_attn_q[phys - 1], L.attn_norm,
            rt->d_b_norm_q, num_blocks, T, RT_HIDDEN);
    } else {
        float* inp_q = rt->d_b_cur;
        float* inp_k = rt->d_b_cur;
        float* inp_v = rt->d_b_cur;
        if (phys > 0) {
            int q_cnt = is_global ? 3 : 1;
            batch_depth_mix_kernel<<<dim3(q_cnt, T), 256, 0, rt->stream>>>(
                rt->d_b_blocks, rt->d_b_cur, rt->attn_res_attn_q[phys - 1], rt->d_b_mixed,
                num_blocks, q_cnt, T, RT_HIDDEN);
            inp_q = rt->d_b_mixed;
            inp_k = is_global ? (rt->d_b_mixed + (size_t)T * RT_HIDDEN) : rt->d_b_mixed;
            inp_v = is_global ? (rt->d_b_mixed + (size_t)2 * T * RT_HIDDEN) : rt->d_b_mixed;
        }
        if (pass_idx > 0 && !has_any_lora) {
            const float* m0 = rt->d_b_msgs;
            const float* m1 = rt->d_b_msgs + (size_t)T * RT_HIDDEN;
            const float* m2 = rt->d_b_msgs + (size_t)2 * T * RT_HIDDEN;
            float* o0 = rt->d_b_ctrl_out;
            float* o1 = rt->d_b_ctrl_out + (size_t)T * RT_HIDDEN;
            float* o2 = rt->d_b_ctrl_out + (size_t)2 * T * RT_HIDDEN;
            batch_concat_two_rmsnorm_bf16_3way_kernel<<<dim3(2, T, 3), 256, 0, rt->stream>>>(
                inp_q, inp_k, inp_v, m0, m1, m2, rt->d_b_ctrl_in, T);
            launch_batch_loop_ctrl_down_1warp_3way(
                rt->d_b_ctrl_in, L.ctrl_down[0], L.ctrl_down[1], L.ctrl_down[2], rt->d_b_ctrl_mid, T, rt->stream);
            launch_batch_fused_loop_ctrl_fg_apply_3way(
                rt->d_b_ctrl_mid,
                L.ctrl_forget[0], L.ctrl_forget[1], L.ctrl_forget[2],
                L.ctrl_gain[0], L.ctrl_gain[1], L.ctrl_gain[2],
                inp_q, inp_k, inp_v, m0, m1, m2, rt->d_b_ctrl_out, T, rt->stream);
            const __nv_bfloat16* g0 = is_global ? L.q_input_norm : L.attn_norm;
            const __nv_bfloat16* g1 = is_global ? L.k_input_norm : L.attn_norm;
            const __nv_bfloat16* g2 = is_global ? L.v_input_norm : L.attn_norm;
            batch_rms_norm_f32_to_bf16_3way_kernel<<<dim3(T, 3), 256, 0, rt->stream>>>(
                o0, o1, o2, g0, g1, g2, rt->d_b_norm_q, rt->d_b_norm_k, rt->d_b_norm_v, T, RT_HIDDEN);
            bx_k = rt->d_b_norm_k;
            bx_v = rt->d_b_norm_v;
        } else {
            if (pass_idx > 0) {
                float* c_q = rt->d_b_mixed;
                float* c_k = rt->d_b_mixed + (size_t)T * RT_HIDDEN;
                float* c_v = rt->d_b_mixed + (size_t)2 * T * RT_HIDDEN;
                multiseq_run_loop_control(rt, T, phys, 1, has_any_lora, inp_k, rt->d_b_msgs + (size_t)T * RT_HIDDEN, c_k);
                multiseq_run_loop_control(rt, T, phys, 2, has_any_lora, inp_v, rt->d_b_msgs + (size_t)2 * T * RT_HIDDEN, c_v);
                multiseq_run_loop_control(rt, T, phys, 0, has_any_lora, inp_q, rt->d_b_msgs, c_q);
                inp_q = c_q; inp_k = c_k; inp_v = c_v;
            }
            if (!is_global) {
                batch_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, rt->stream>>>(inp_q, L.attn_norm, rt->d_b_norm_q, T, RT_HIDDEN);
                if (pass_idx > 0) {
                    batch_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, rt->stream>>>(inp_k, L.attn_norm, rt->d_b_norm_k, T, RT_HIDDEN);
                    batch_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, rt->stream>>>(inp_v, L.attn_norm, rt->d_b_norm_v, T, RT_HIDDEN);
                    bx_k = rt->d_b_norm_k;
                    bx_v = rt->d_b_norm_v;
                }
            } else {
                batch_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, rt->stream>>>(inp_q, L.q_input_norm, rt->d_b_norm_q, T, RT_HIDDEN);
                batch_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, rt->stream>>>(inp_k, L.k_input_norm, rt->d_b_norm_k, T, RT_HIDDEN);
                batch_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, rt->stream>>>(inp_v, L.v_input_norm, rt->d_b_norm_v, T, RT_HIDDEN);
                bx_k = rt->d_b_norm_k;
                bx_v = rt->d_b_norm_v;
            }
        }
    }

    // 2. Shared base 6-proj dense GEMM — preserve exact M=1 lossless PICO12/BF16 arithmetic!
    if (kprof) kprof->rec_end(rt->stream, kprof->dm_ctrl);
    if (kprof) kprof->rec_start(rt->stream);
    //    (TC dense / MXFP8 TC MoE are opt-in via INKLING_MS_SPEC_TC_MOE=1 only.)
    bool use_p12 = (rt->use_pico12 != 0 && rt->inplace_merged_slot < 0);
    if (use_p12) {
        launch_batch_fused_attn_6proj_pico12(
            rt->d_b_norm_q, bx_k, bx_v,
            L.wq_p12, L.wk_p12, L.wv_p12, L.wr_p12, L.gate_attn_p12, L.attn_sink_proj,
            rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_r, rt->d_b_gate, rt->d_b_sinks,
            T, rt->stream);
    } else {
        launch_batch_fused_attn_6proj(
            rt->d_b_norm_q, bx_k, bx_v,
            L.wq, L.wk, L.wv, L.wr, L.gate_attn, L.attn_sink_proj,
            rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_r, rt->d_b_gate, rt->d_b_sinks,
            T, rt->stream);
    }

    if (has_any_lora) {
        launch_multi_lora_hetero_qkvg_fused(
            rt->d_b_norm_q, bx_k, bx_v,
            rt->d_b_q, rt->d_b_k, rt->d_b_v, rt->d_b_gate,
            rt->d_attn_a_tbl[phys][0], rt->d_attn_a_tbl[phys][1],
            rt->d_attn_a_tbl[phys][2], rt->d_attn_a_tbl[phys][3],
            rt->d_attn_b_tbl[phys][0], rt->d_attn_b_tbl[phys][1],
            rt->d_attn_b_tbl[phys][2], rt->d_attn_b_tbl[phys][3],
            rt->d_lora_attn_scales, rt->d_lora_attn_ranks, rt->d_ms_token_slots,
            rt->d_b_lora_mid, T, RT_HIDDEN, 64, rt->stream);
    }

    // 3. Read-only SConv4 -> private staging KV + SoA history + Shared-KV Ragged Attention
    if (kprof) kprof->rec_end(rt->stream, kprof->dense6);
    if (kprof) kprof->rec_start(rt->stream);
    float* st_visit = rt->sconv_state[visit];
    float* hist_base = rt->d_sconv_hist[visit];
    float* hist_k = hist_base;
    float* hist_v = hist_base + (size_t)T * RT_KV_DIM * 3;
    float* hist_a = hist_base + (size_t)T * (2 * RT_KV_DIM) * 3;
    float* hist_m = hist_base + (size_t)T * (2 * RT_KV_DIM + RT_HIDDEN) * 3;
    __nv_bfloat16* k_stage = rt->d_tree_k_stage[visit];
    __nv_bfloat16* v_stage = rt->d_tree_v_stage[visit];

    if (is_global) {
        launch_dense_gemm_bf16(bx_k, L.k_sconv_proj, rt->d_b_dyn_bf16, T, 32, RT_HIDDEN, 1, rt->stream);
        bf16_to_f32_kernel<<<(T * 32 + 31) / 32, 32, 0, rt->stream>>>(rt->d_b_dyn_bf16, rt->d_b_dyn_f32, T * 32);
        multiseq_spec_sconv4_causal_kernel<<<dim3((RT_KV_DIM + 255) / 256, B), 256, 0, rt->stream>>>(
            rt->d_b_k, L.k_sconv, rt->d_b_dyn_f32, st_visit, st_seq_stride, 0,
            rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_seg_len,
            hist_k, k_stage, B, RT_KV_DIM, RT_KV_HEADS, inv_s3);

        launch_dense_gemm_bf16(bx_v, L.v_sconv_proj, rt->d_b_dyn_bf16, T, 32, RT_HIDDEN, 1, rt->stream);
        bf16_to_f32_kernel<<<(T * 32 + 31) / 32, 32, 0, rt->stream>>>(rt->d_b_dyn_bf16, rt->d_b_dyn_f32, T * 32);
        multiseq_spec_sconv4_causal_kernel<<<dim3((RT_KV_DIM + 255) / 256, B), 256, 0, rt->stream>>>(
            rt->d_b_v, L.v_sconv, rt->d_b_dyn_f32, st_visit, st_seq_stride, RT_KV_DIM * 3,
            rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_seg_len,
            hist_v, v_stage, B, RT_KV_DIM, RT_KV_HEADS, inv_s3);

        multiseq_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, T), 128, 0, rt->stream>>>(
            rt->d_b_q, L.q_l2_clip, RT_QK_CLIP, rt->d_ms_seq_pos, 1, T, RT_Q_HEADS, RT_HEAD_DIM);
        multiseq_head_scale_l2_clip_kernel<<<dim3(RT_KV_HEADS, T), 128, 0, rt->stream>>>(
            k_stage, nullptr, RT_QK_CLIP, rt->d_ms_seq_pos, 0, T, RT_KV_HEADS, RT_HEAD_DIM);
        batch_head_rmsnorm_no_gamma_kernel<<<dim3(RT_KV_HEADS, T), 128, 0, rt->stream>>>(
            v_stage, T, RT_KV_HEADS, RT_HEAD_DIM);
        multiseq_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, T), 32, 0, rt->stream>>>(
            rt->d_b_r, L.rel_l2_clip, RT_REL_CLIP, rt->d_ms_seq_pos, 1, T, RT_Q_HEADS, RT_D_REL);
        static const bool onthefly_ms_rb = []() {
            const char* env = getenv("INKLING_ONTHEFLY_MS_REL_BIAS");
            return (env && env[0] == '1' && env[1] == '\0');
        }();
        const float* rb_ptr = onthefly_ms_rb ? nullptr : rt->d_b_rel_bias;
        if (!onthefly_ms_rb) {
            multiseq_compute_rel_bias_fast_kernel<<<dim3(RT_Q_HEADS, T), 256, 0, rt->stream>>>(
                rt->d_b_r, L.rel_logits_proj, rt->d_b_sinks, rt->d_ms_seq_pos, rt->d_b_rel_bias, T);
        }

        int g_slot = visit / 6;
        if (rt->use_kv12s) {
            launch_multiseq_spec_attn_kv12s_stage1(
                rt->d_b_q, rb_ptr, rt->d_b_r, L.rel_logits_proj_t, rt->d_b_sinks,
                rt->global_k_kv12[g_slot], rt->global_k_kv12_spill[g_slot],
                rt->global_v_kv12[g_slot], rt->global_v_kv12_spill[g_slot],
                k_stage, v_stage,
                rt->d_seq_block_tables, rt->max_global_pages,
                rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_seg_len, rt->d_ms_b_pos_base,
                max_global_splits, max_l_gt4, B,
                rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, rt->stream);
        } else {
            launch_multiseq_spec_attn_bf16_stage1(
                rt->d_b_q, rb_ptr, rt->d_b_r, L.rel_logits_proj_t, rt->d_b_sinks,
                rt->global_k_pages[g_slot], rt->global_v_pages[g_slot],
                k_stage, v_stage,
                rt->d_seq_block_tables, rt->max_global_pages, swa_seq_stride,
                rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_seg_len, rt->d_ms_b_pos_base,
                0, max_global_splits, max_l_gt4, B,
                rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, rt->stream);
        }
        batch_causal_attn_split_stage2<<<dim3(24, T), 128, 0, rt->stream>>>(
            rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, max_global_splits, rt->d_b_attn_out, rt->d_b_gate);
    } else {
        int l_slot = (visit / 6) * 5 + (visit % 6);
        multiseq_spec_sconv4_causal_kernel<<<dim3((RT_KV_DIM + 255) / 256, B), 256, 0, rt->stream>>>(
            rt->d_b_k, L.k_sconv, nullptr, st_visit, st_seq_stride, 0,
            rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_seg_len,
            hist_k, k_stage, B, RT_KV_DIM, RT_KV_HEADS, inv_s5);
        multiseq_spec_sconv4_causal_kernel<<<dim3((RT_KV_DIM + 255) / 256, B), 256, 0, rt->stream>>>(
            rt->d_b_v, L.v_sconv, nullptr, st_visit, st_seq_stride, RT_KV_DIM * 3,
            rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_seg_len,
            hist_v, v_stage, B, RT_KV_DIM, RT_KV_HEADS, inv_s5);
        multiseq_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, T), 128, 0, rt->stream>>>(
            rt->d_b_q, L.q_l2_clip, RT_QK_CLIP, rt->d_ms_seq_pos, 0, T, RT_Q_HEADS, RT_HEAD_DIM);
        multiseq_head_scale_l2_clip_kernel<<<dim3(RT_KV_HEADS, T), 128, 0, rt->stream>>>(
            k_stage, nullptr, RT_QK_CLIP, rt->d_ms_seq_pos, 0, T, RT_KV_HEADS, RT_HEAD_DIM);
        batch_head_rmsnorm_no_gamma_kernel<<<dim3(RT_KV_HEADS, T), 128, 0, rt->stream>>>(
            v_stage, T, RT_KV_HEADS, RT_HEAD_DIM);
        multiseq_head_scale_l2_clip_kernel<<<dim3(RT_Q_HEADS, T), 32, 0, rt->stream>>>(
            rt->d_b_r, L.rel_l2_clip, RT_REL_CLIP, rt->d_ms_seq_pos, 0, T, RT_Q_HEADS, RT_D_REL);
        static const bool onthefly_ms_rb = []() {
            const char* env = getenv("INKLING_ONTHEFLY_MS_REL_BIAS");
            return (env && env[0] == '1' && env[1] == '\0');
        }();
        const float* rb_ptr = onthefly_ms_rb ? nullptr : rt->d_b_rel_bias;
        if (!onthefly_ms_rb) {
            multiseq_compute_rel_bias_fast_kernel<<<dim3(RT_Q_HEADS, T), 256, 0, rt->stream>>>(
                rt->d_b_r, L.rel_logits_proj, rt->d_b_sinks, rt->d_ms_seq_pos, rt->d_b_rel_bias, T);
        }
        const int swa_splits = inkling_varlen_swa_splits_override(B, 8);
        launch_multiseq_spec_attn_bf16_stage1(
            rt->d_b_q, rb_ptr, rt->d_b_r, L.rel_logits_proj_t, rt->d_b_sinks,
            rt->swa_k_ring[l_slot], rt->swa_v_ring[l_slot],
            k_stage, v_stage,
            nullptr, rt->max_global_pages, swa_seq_stride,
            rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_seg_len, rt->d_ms_b_pos_base,
            1, swa_splits, max_l_gt4, B,
            rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, rt->stream);
        batch_causal_attn_split_stage2<<<dim3(24, T), 128, 0, rt->stream>>>(
            rt->d_b_partial_out, rt->d_b_partial_m, rt->d_b_partial_l, swa_splits, rt->d_b_attn_out, rt->d_b_gate);
    }

    // 4. Shared Wo + Heterogeneous LoRA O + Read-Only Post-Attn SConv4 & Residual
    if (kprof) kprof->rec_end(rt->stream, is_global ? kprof->kv12s : kprof->swa);
    if (kprof) kprof->rec_start(rt->stream);
    if (use_p12) {
        launch_batch_dense_gemm_pico12(rt->d_b_attn_out, L.wo_p12, rt->d_b_wo_out, T, rt->stream);
    } else {
        launch_dense_gemm_bf16(rt->d_b_attn_out, L.wo, rt->d_b_wo_out, T, RT_HIDDEN, RT_Q_DIM, 1, rt->stream);
    }
    if (has_any_lora) {
        launch_multi_lora_hetero_sgmv(rt->d_b_attn_out, rt->d_b_wo_out, rt->d_attn_a_tbl[phys][4], rt->d_attn_b_tbl[phys][4],
            rt->d_lora_attn_scales, rt->d_lora_attn_ranks, rt->d_ms_token_slots, rt->d_b_lora_mid, T, RT_Q_DIM, RT_HIDDEN, 64, rt->stream);
    }
    int attn_add_a = 1;
    if (phys % 6 == 0) {
        batch_rms_norm_f32_to_f32_kernel<<<T, 256, 0, rt->stream>>>(
            rt->d_b_cur, rt->d_b_blocks + (size_t)num_blocks * T * RT_HIDDEN, T, RT_HIDDEN);
        num_blocks++;
        attn_add_a = 0;
    }
    multiseq_spec_sconv4_residual_add_kernel<<<dim3((RT_HIDDEN + 255) / 256, B), 256, 0, rt->stream>>>(
        rt->d_b_wo_out, L.attn_sconv, nullptr, st_visit, st_seq_stride, (2 * RT_KV_DIM) * 3,
        rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_seg_len,
        hist_a, rt->d_b_cur, attn_add_a, B, RT_HIDDEN, 1, inv_s5);

    // 5. Shared MoE FFN across ALL T ragged tokens (1 weight read; TC MoE when T >= tc_moe_min_m!)
    if (kprof) kprof->rec_end(rt->stream, kprof->wo_sc);
    if (kprof) kprof->rec_start(rt->stream);
    if (pass_idx == 0) {
        batch_depth_mix_rmsnorm_bf16_kernel<<<T, 256, 0, rt->stream>>>(
            rt->d_b_blocks, rt->d_b_cur, rt->attn_res_mlp_q[phys], L.mlp_norm,
            rt->d_b_norm_q, num_blocks, T, RT_HIDDEN);
    } else {
        batch_depth_mix_kernel<<<dim3(1, T), 256, 0, rt->stream>>>(
            rt->d_b_blocks, rt->d_b_cur, rt->attn_res_mlp_q[phys], rt->d_b_mixed,
            num_blocks, 1, T, RT_HIDDEN);
        multiseq_run_loop_control(rt, T, phys, 3, has_any_lora, rt->d_b_mixed, rt->d_b_msgs + (size_t)3 * T * RT_HIDDEN, rt->d_b_mixed + (size_t)T * RT_HIDDEN);
        batch_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, rt->stream>>>(rt->d_b_mixed + (size_t)T * RT_HIDDEN, L.mlp_norm, rt->d_b_norm_q, T, RT_HIDDEN);
    }

    batch_moe_router_logits_kernel<<<dim3(32, T), 128, 0, rt->stream>>>(
        rt->d_b_norm_q, L.mlp_gate_w, L.mlp_gate_bias, rt->d_b_router_sig, rt->d_b_router_sel, T);
    batch_moe_router_select_top8_kernel<<<T, 32, 0, rt->stream>>>(
        rt->d_b_router_sig, rt->d_b_router_sel, rt->d_b_top8_ids, rt->d_b_top8_w, T);

    // Preserve exact M=1 lossless GEMV MoE arithmetic by default (NVFP4 FP16 / MXFP8 FP16).
    // MXFP8 TC MoE rounds intermediates to BF16 -> opt-in only via INKLING_MS_SPEC_TC_MOE=1.
    static int allow_tc_moe = -1;
    if (allow_tc_moe < 0) {
        const char* ev = getenv("INKLING_MS_SPEC_TC_MOE");
        allow_tc_moe = (ev && ev[0] == '1' && ev[1] == '\0') ? 1 : 0;
    }
    int moe_rc = 0;
    if (rt->sector_scratch && T >= rt->sector_min_m && T <= rt->sector_max_m &&
        (L.is_mxfp8 ? L.sector.has_mxfp8 : L.sector.has_nvfp4)) {
        moe_rc = sector_launch_layer(
            rt->sector_scratch, L.sector, L.is_mxfp8, rt->sector_skip, rt->sector_det,
            rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
            rt->d_b_moe_out, T, rt->stream);
    } else if (allow_tc_moe && T >= rt->tc_moe_min_m && T <= InklingRuntimeHandle::MAX_BM && rt->tc_moe_scratch &&
        !(L.is_mxfp8 && (L.has_ep3 || !rt->tc_moe_mxfp8))) {
        inkling::pf_run_moe_from_top8_pal4(
            rt->tc_moe_scratch, rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w, L.is_mxfp8,
            L.w13_fp4, L.w13_scale, L.has_pal4 ? &L.w13_pal4 : nullptr, L.w13_amax, L.w13_outer_denom,
            L.w2_fp4, L.w2_scale, L.has_pal4 ? &L.w2_pal4 : nullptr, L.w2_amax, L.w2_outer_denom,
            rt->d_b_moe_out, T, rt->stream);
        cudaError_t tc_e = cudaPeekAtLastError();
        moe_rc = (tc_e == cudaSuccess) ? 0 : static_cast<int>(tc_e);
    } else if (L.is_mxfp8) {
        if (L.has_ep3) {
            moe_rc = inkling_cuda_mxfp8_moe_layer_exppal3(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_ep3.d_pal, L.w13_ep3.d_sm4, L.w13_ep3.d_exp3, L.w13_ep3.d_row_esc_off, L.w13_ep3.d_esc_pairs, L.mx13,
                L.w2_ep3.d_pal, L.w2_ep3.d_sm4, L.w2_ep3.d_exp3, L.w2_ep3.d_row_esc_off, L.w2_ep3.d_esc_pairs, L.mx2,
                rt->d_b_moe_out, T, rt->stream);
        } else {
            moe_rc = inkling_cuda_mxfp8_moe_layer(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_fp4, L.mx13, L.w2_fp4, L.mx2,
                rt->d_b_moe_out, T, rt->stream);
        }
    } else {
        if (L.has_pal4) {
            const int w13t = L.w13_pal4.d_nibbles_t ? 1 : 0;
            const int w2t = L.w2_pal4.d_nibbles_t ? 1 : 0;
            moe_rc = inkling_cuda_nvfp4_moe_layer_pal4_wt(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_fp4, L.w13_pal4.d_pal, w13t ? L.w13_pal4.d_nibbles_t : L.w13_pal4.d_nibbles,
                L.w13_pal4.d_row_esc_off, L.w13_pal4.d_esc_pairs, L.w13_amax, L.w13_outer_denom,
                L.w2_fp4, L.w2_pal4.d_pal, w2t ? L.w2_pal4.d_nibbles_t : L.w2_pal4.d_nibbles,
                L.w2_pal4.d_row_esc_off, L.w2_pal4.d_esc_pairs, L.w2_amax, L.w2_outer_denom,
                rt->d_b_moe_out, T, w13t, w2t, rt->stream);
        } else {
            moe_rc = inkling_cuda_nvfp4_moe_layer(
                rt->d_b_norm_q, rt->d_b_top8_ids, rt->d_b_top8_w,
                L.w13_fp4, L.w13_scale, L.w13_amax, L.w13_outer_denom,
                L.w2_fp4, L.w2_scale, L.w2_amax, L.w2_outer_denom,
                rt->d_b_moe_out, T, 2, rt->stream);
        }
    }
    if (moe_rc != 0) return moe_rc;

    multiseq_spec_sconv4_residual_add_kernel<<<dim3((RT_HIDDEN + 255) / 256, B), 256, 0, rt->stream>>>(
        rt->d_b_moe_out, L.mlp_sconv, nullptr, st_visit, st_seq_stride, (2 * RT_KV_DIM + RT_HIDDEN) * 3,
        rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_seg_len,
        hist_m, rt->d_b_cur, 1, B, RT_HIDDEN, 1, inv_s5);
    if (kprof) kprof->rec_end(rt->stream, kprof->moe);
    cudaError_t v_err = cudaPeekAtLastError();
    return (v_err == cudaSuccess) ? 0 : static_cast<int>(v_err);
}

static int emit_multiseq_spec_48visit_body(
    InklingRuntimeHandle* rt,
    int T, int B, int max_l_gt4,
    int max_global_splits,
    bool has_any_lora,
    bool do_logits,
    bool do_kprof = false
) {
    MsKernelProf kp{};
    if (do_kprof) {
        kp.active = true;
        cudaEventCreate(&kp.a);
        cudaEventCreate(&kp.b);
    }
    MsKernelProf* kpp = do_kprof ? &kp : nullptr;
    size_t t_hid_bytes = (size_t)T * RT_HIDDEN * sizeof(float);
    const auto* ms_toks = reinterpret_cast<const int32_t*>(
        reinterpret_cast<const unsigned char*>(rt->d_ms_meta) + offsetof(MsMeta, toks));
    batch_embed_rmsnorm_f32_kernel<<<T, 256, 0, rt->stream>>>(rt->embed, rt->embed_norm, ms_toks, rt->d_b_cur, T);

    int num_blocks = 0;
    int visit = 0;
    int rc = 0;
    for (int il = 0; il < 6; ++il) {
        rc = multiseq_spec_run_visit(rt, T, B, max_l_gt4, visit++, il, 0, max_global_splits, has_any_lora, num_blocks, kpp);
        if (rc != 0) return rc;
    }

    cudaMemcpyAsync(rt->d_b_prelude, rt->d_b_cur, t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
    int prelude_nblk = num_blocks;
    cudaMemcpyAsync(rt->d_b_prelude_blk, rt->d_b_blocks, (size_t)prelude_nblk * t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);

    for (int pass = 0; pass < 3; ++pass) {
        int bank_n = 0;
        if (pass > 0) {
            bank_n = num_blocks - (prelude_nblk + 1);
            if (bank_n > 0) {
                cudaMemcpyAsync(rt->d_b_bank, rt->d_b_blocks + (size_t)(prelude_nblk + 1) * T * RT_HIDDEN,
                    (size_t)bank_n * t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            }
            cudaMemcpyAsync(rt->d_b_bank_out, rt->d_b_cur, t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(rt->d_b_cur, rt->d_b_prelude, t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            cudaMemcpyAsync(rt->d_b_blocks, rt->d_b_prelude_blk, (size_t)prelude_nblk * t_hid_bytes, cudaMemcpyDeviceToDevice, rt->stream);
            num_blocks = prelude_nblk;
        }
        for (int ip = 6; ip < 18; ++ip) {
            if (pass > 0) {
                batch_depth_mix_kernel<<<dim3(4, T), 256, 0, rt->stream>>>(
                    rt->d_b_bank, rt->d_b_bank_out, rt->loop_msg_q[ip - 6], rt->d_b_msgs,
                    bank_n, 4, T, RT_HIDDEN);
            }
            rc = multiseq_spec_run_visit(rt, T, B, max_l_gt4, visit++, ip, pass, max_global_splits, has_any_lora, num_blocks, kpp);
            if (rc != 0) return rc;
        }
    }

    for (int il = 18; il < 24; ++il) {
        rc = multiseq_spec_run_visit(rt, T, B, max_l_gt4, visit++, il, 0, max_global_splits, has_any_lora, num_blocks, kpp);
        if (rc != 0) return rc;
    }

    // Final DepthMix + Norm (always compute so tap 3 / visit 48 is ready for accepted-only drafter inject!)
    batch_depth_mix_rmsnorm_bf16_kernel<<<T, 256, 0, rt->stream>>>(
        rt->d_b_blocks, rt->d_b_cur, rt->attn_res_output_q, rt->final_norm,
        rt->d_b_norm_q, num_blocks, T, RT_HIDDEN);
    copy_bf16_to_f32_kernel<<<(T * RT_HIDDEN + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_b_norm_q, rt->d_t_feats + (size_t)3 * T * RT_HIDDEN, T * RT_HIDDEN);

    if (do_logits) {
        if (kpp) kpp->rec_start(rt->stream);
        if (rt->use_cert_i4 && rt->unembed_i4_q) {
            launch_batch_certified_lm_head_argmax_i4(
                rt->d_b_norm_q, rt->unembed,
                rt->unembed_i4_q, rt->unembed_i4_sc, rt->unembed_i4_rt, rt->unembed_i4_nv,
                rt->d_b_logits, rt->d_b_cert_max_lb,
                rt->d_b_cert_cands, rt->d_b_cert_cnt,
                rt->d_b_cert_part_v, rt->d_b_cert_part_id,
                rt->d_b_cert_done_cnt, rt->d_b_argmax_out,
                T, rt->stream);
        } else {
            launch_batch_certified_lm_head_argmax(
                rt->d_b_norm_q, rt->unembed,
                rt->unembed_i6_q, rt->unembed_i6_sc, rt->unembed_i6_rt, rt->unembed_i6_nv,
                rt->d_b_logits, rt->d_b_cert_max_lb,
                rt->d_b_cert_cands, rt->d_b_cert_cnt,
                rt->d_b_cert_part_v, rt->d_b_cert_part_id,
                rt->d_b_cert_done_cnt, rt->d_b_argmax_out,
                T, rt->stream);
        }
        if (kpp) kpp->rec_end(rt->stream, kpp->lm_head);
    }
    if (kpp) {
        double tot = kp.dm_ctrl + kp.dense6 + kp.kv12s + kp.swa + kp.wo_sc + kp.moe + kp.lm_head;
        fprintf(stderr, "[MSKPROF] B=%d T=%d gt4=%d gsp=%d dm_ctrl=%.2f dense6=%.2f kv12s=%.2f swa=%.2f wo_sc=%.2f moe=%.2f lm_head=%.2f sum=%.2fms\n",
                B, T, max_l_gt4, max_global_splits, kp.dm_ctrl, kp.dense6, kp.kv12s, kp.swa, kp.wo_sc, kp.moe, kp.lm_head, tot);
        cudaEventDestroy(kp.a);
        cudaEventDestroy(kp.b);
    }
    cudaError_t err = cudaPeekAtLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

static cudaError_t upload_ms_meta(
    InklingRuntimeHandle* rt, int T, int B,
    const int32_t* toks, const int32_t* slots, const int32_t* pos, const int32_t* adapters,
    const int32_t* seq, const int32_t* start, const int32_t* len, const int32_t* base
) {
    if (!rt || !rt->h_ms_meta || !rt->d_ms_meta ||
        B < 1 || B > 16 || T < B || T > 64 ||
        !toks || !slots || !pos || !adapters || !seq || !start || !len || !base) {
        return cudaErrorInvalidValue;
    }
    if (rt->ms_meta_pending) {
        cudaError_t e = cudaStreamSynchronize(rt->stream);
        if (e != cudaSuccess) return e;
        rt->ms_meta_pending = false;
    }
    MsMeta& h = *rt->h_ms_meta;
    const size_t tb = static_cast<size_t>(T) * sizeof(int32_t);
    const size_t bb = static_cast<size_t>(B) * sizeof(int32_t);
    memcpy(h.toks, toks, tb);
    memcpy(h.slots, slots, tb);
    memcpy(h.pos, pos, tb);
    memcpy(h.adapters, adapters, tb);
    memcpy(h.seq, seq, bb);
    memcpy(h.start, start, bb);
    memcpy(h.len, len, bb);
    memcpy(h.base, base, bb);
    cudaError_t e = cudaMemcpyAsync(rt->d_ms_meta, rt->h_ms_meta, sizeof(MsMeta), cudaMemcpyHostToDevice, rt->stream);
    if (e == cudaSuccess) rt->ms_meta_pending = true;
    return e;
}

} // namespace inkling

extern "C" int inkling_runtime_forward_multi_seq_spec(
    void* handle,
    const int32_t* tokens_host,
    const int32_t* seq_slots_host,
    const int32_t* seg_starts_host,
    const int32_t* seg_lens_host,
    const int32_t* pos_bases_host,
    const int32_t* adapter_slots_host,
    int B,
    int T,
    int compute_logits,
    int32_t* out_argmax_host
) {
    if (!handle || !tokens_host || !seq_slots_host || !seg_starts_host ||
        !seg_lens_host || !pos_bases_host || !adapter_slots_host) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (B < 1 || B > rt->max_seqs || B > 16) return -1;
    if (T < B || T > InklingRuntimeHandle::MAX_MS_SPEC_T) return -1;
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_NONE;
    rt->last_ms_spec_valid = false;
    rt->last_tree_M = 0;
    rt->last_tree_pos_base = -1;

    // P1 #1: Validate every token ID against unpadded vocab bounds before embedding read!
    for (int i = 0; i < T; ++i) {
        if (tokens_host[i] < 0 || tokens_host[i] >= RT_VOCAB_UNPADDED) return -1;
    }

    int max_tok_pos = rt->max_global_pages * RT_PAGE_SIZE;
    bool has_any_lora = false;
    int max_global_splits = 6;
    int max_l_gt4 = 0;
    uint32_t seen_seq_slots = 0u;
    int32_t h_tok_seq_slots[InklingRuntimeHandle::MAX_MS_SPEC_T];
    int32_t h_tok_pos[InklingRuntimeHandle::MAX_MS_SPEC_T];
    int32_t h_tok_adapter_slots[InklingRuntimeHandle::MAX_MS_SPEC_T];

    int expected_start = 0;
    for (int b = 0; b < B; ++b) {
        if (tokens_host[b] < 0 || tokens_host[b] >= RT_VOCAB_UNPADDED) return -1;
        int s = seq_slots_host[b];
        if (s < 0 || s >= rt->max_seqs) return -1;
        if ((seen_seq_slots & (1u << s)) != 0u) return -1;
        seen_seq_slots |= (1u << s);

        int ss = seg_starts_host[b];
        int sl = seg_lens_host[b];
        if (ss != expected_start || sl < 1 || sl > 8 || ss + sl > T) return -1;
        expected_start += sl;
        if (sl > 4) max_l_gt4 = 1;

        int pb = pos_bases_host[b];
        if (pb < 0 || static_cast<int64_t>(pb) + static_cast<int64_t>(sl) > static_cast<int64_t>(max_tok_pos)) {
            return -2;
        }
        // P1 #5: Validate readable prefix pages are mapped in host mirror!
        const int32_t* bt_host = rt->h_seq_block_tables.data() + (size_t)s * rt->max_global_pages;
        int prefix_pages = (pb + RT_PAGE_SIZE - 1) >> 7;
        for (int pg = 0; pg < prefix_pages; ++pg) {
            if (bt_host[pg] < 0 || bt_host[pg] >= rt->max_global_pages) return -4;
        }
        // Strict split-boundary safety: no segment may cross {1024, 16384}
        int sp0 = inkling::inkling_varlen_c4_splits_override(B, pb, inkling::ms_spec_splits_for_pos(pb));
        int sp1 = inkling::inkling_varlen_c4_splits_override(B, pb + sl - 1, inkling::ms_spec_splits_for_pos(pb + sl - 1));
        if (sp0 != sp1) return -3;
        if (sp0 > max_global_splits) max_global_splits = sp0;

        int as = adapter_slots_host[b];
        if (as < -1 || as >= rt->max_lora_slots) return -1;
        if (as >= 0) {
            if (!rt->lora_slots[as].loaded) return -1;
            has_any_lora = true;
        }
        for (int l = 0; l < sl; ++l) {
            h_tok_seq_slots[ss + l] = s;
            h_tok_pos[ss + l] = pb + l;
            h_tok_adapter_slots[ss + l] = as;
        }
    }
    if (expected_start != T) return -1;

    int split_bucket = (max_global_splits <= 6) ? 0 : ((max_global_splits <= 24) ? 1 : 2);
    bool do_logits = (compute_logits && out_argmax_host);

    cudaError_t h2d = inkling::upload_ms_meta(
        rt, T, B, tokens_host, h_tok_seq_slots, h_tok_pos, h_tok_adapter_slots,
        seq_slots_host, seg_starts_host, seg_lens_host, pos_bases_host);
    if (h2d != cudaSuccess) return static_cast<int>(h2d);

    static uint64_t s_ms_hits = 0, s_ms_caps = 0, s_ms_eager = 0, s_ms_full = 0;
    auto key = std::make_tuple(T, B, max_l_gt4, split_bucket, has_any_lora ? 1 : 0, do_logits ? 1 : 0);
    auto it = rt->multiseq_spec_graph_cache.find(key);
    if (it == rt->multiseq_spec_graph_cache.end()) {
        if (rt->multiseq_spec_graph_cache.size() >= 512) s_ms_full++;
        else s_ms_eager++;
        static const int s_kprof_mode = []() {
            const char* e = getenv("INKLING_MS_KERNEL_PROF");
            if (!e || !e[0]) return 0;
            if (e[0] == '2' && e[1] == '\0') return 2;
            if (e[0] == '1' && e[1] == '\0') return 1;
            return 0;
        }();
        static std::atomic<int> s_kprof_cnt{0};
        bool do_kp = ((s_kprof_mode == 1 && B == 4 && max_global_splits >= 16) ||
                      (s_kprof_mode == 2 && B >= 6)) &&
                     s_kprof_cnt.fetch_add(1) < 3;
        int emit_rc = inkling::emit_multiseq_spec_48visit_body(rt, T, B, max_l_gt4, max_global_splits, has_any_lora, do_logits, do_kp);
        if (emit_rc != 0) {
            cudaStreamSynchronize(rt->stream);
            return emit_rc;
        }
        cudaError_t sync_w = cudaStreamSynchronize(rt->stream);
        if (sync_w != cudaSuccess) return static_cast<int>(sync_w);
        if (rt->multiseq_spec_graph_cache.size() < 512) {
            rt->multiseq_spec_graph_cache[key] = nullptr;
        }
    } else if (it->second == nullptr) {
        s_ms_caps++;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaError_t beg_err = cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal);
        if (beg_err != cudaSuccess) return static_cast<int>(beg_err);
        int emit_rc = inkling::emit_multiseq_spec_48visit_body(rt, T, B, max_l_gt4, max_global_splits, has_any_lora, do_logits);
        cudaError_t cap_err = cudaStreamEndCapture(rt->stream, &graph);
        if (emit_rc != 0 || cap_err != cudaSuccess || graph == nullptr) {
            if (graph) cudaGraphDestroy(graph);
            if (emit_rc != 0) return emit_rc;
            return (cap_err != cudaSuccess) ? static_cast<int>(cap_err) : -5;
        }
        cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (inst_err != cudaSuccess || exec == nullptr) {
            return (inst_err != cudaSuccess) ? static_cast<int>(inst_err) : -6;
        }
        it->second = exec;
        cudaError_t launch_err = cudaGraphLaunch(exec, rt->stream);
        if (launch_err != cudaSuccess) return static_cast<int>(launch_err);
    } else {
        s_ms_hits++;
        cudaError_t launch_err = cudaGraphLaunch(it->second, rt->stream);
        if (launch_err != cudaSuccess) return static_cast<int>(launch_err);
    }
    static const bool s_ms_gprof = []() {
        const char* e = getenv("INKLING_MS_PROF");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    if (s_ms_gprof && ((s_ms_hits + s_ms_caps + s_ms_eager + s_ms_full) % 25 == 0)) {
        fprintf(stderr, "[MSGRAPH] size=%zu hits=%llu caps=%llu eager=%llu full_miss=%llu\n",
                rt->multiseq_spec_graph_cache.size(),
                (unsigned long long)s_ms_hits, (unsigned long long)s_ms_caps,
                (unsigned long long)s_ms_eager, (unsigned long long)s_ms_full);
    }
    if (((s_ms_hits + s_ms_caps + s_ms_eager + s_ms_full) % 200) == 0) {
        inkling_cuda_moe_route_prof_dump(rt->stream);
    }

    if (do_logits) {
        cudaError_t d2h = cudaMemcpyAsync(out_argmax_host, rt->d_b_argmax_out, (size_t)T * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (d2h != cudaSuccess) return static_cast<int>(d2h);
    }
    if (rt->use_kv12s) {
        if (!rt->d_kv12_any_ovf || !rt->h_kv12_any_ovf) return -20;
        cudaError_t ovf_cpy = cudaMemcpyAsync(rt->h_kv12_any_ovf, rt->d_kv12_any_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (ovf_cpy != cudaSuccess) return static_cast<int>(ovf_cpy);
    }
    cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
    if (sync_err != cudaSuccess) return static_cast<int>(sync_err);
    rt->ms_meta_pending = false;
    if (rt->use_kv12s && *rt->h_kv12_any_ovf != 0) return -20;

    rt->last_ms_spec_B = B;
    rt->last_ms_spec_T = T;
    memcpy(rt->last_ms_spec_seq_slots, seq_slots_host, (size_t)B * sizeof(int32_t));
    memcpy(rt->last_ms_spec_seg_start, seg_starts_host, (size_t)B * sizeof(int32_t));
    memcpy(rt->last_ms_spec_seg_len, seg_lens_host, (size_t)B * sizeof(int32_t));
    memcpy(rt->last_ms_spec_pos_base, pos_bases_host, (size_t)B * sizeof(int32_t));
    rt->last_ms_spec_valid = true;
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_MS;
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" int inkling_runtime_commit_multi_seq_spec(
    void* handle,
    const int32_t* accepted_lens_host,
    int B,
    int inject_dflash_ctx
) {
    if (!handle || !accepted_lens_host) return -1;
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (rt->pending_spec_kind != InklingRuntimeHandle::PENDING_SPEC_MS ||
        !rt->last_ms_spec_valid || B != rt->last_ms_spec_B || B < 1 || B > 16) {
        return -1;
    }
    // Consume pending commit token immediately so any error fails closed without double commit.
    rt->pending_spec_kind = InklingRuntimeHandle::PENDING_SPEC_NONE;
    rt->last_ms_spec_valid = false;

    int max_acc = 0;
    size_t n_writes = 0;
    uint64_t write_addrs[InklingRuntimeHandle::MAX_MS_SPEC_T];
    for (int b = 0; b < B; ++b) {
        int a = accepted_lens_host[b];
        if (a < 0 || a > rt->last_ms_spec_seg_len[b]) return -1;
        if (a > max_acc) max_acc = a;
        int seq = rt->last_ms_spec_seq_slots[b];
        int pb = rt->last_ms_spec_pos_base[b];
        const int32_t* bt_host = rt->h_seq_block_tables.data() + (size_t)seq * rt->max_global_pages;
        for (int j = 0; j < a; ++j) {
            int pos = pb + j;
            int log_pg = pos >> 7;
            if (log_pg < 0 || log_pg >= rt->max_global_pages) return -2;
            int phys_pg = bt_host[log_pg];
            if (phys_pg < 0 || phys_pg >= rt->max_global_pages) return -4;
            uint64_t dst_slot = (static_cast<uint64_t>(phys_pg) << 7) | static_cast<uint64_t>(pos & 127);
            for (size_t k = 0; k < n_writes; ++k) {
                if (write_addrs[k] == dst_slot) return -4;
            }
            if (n_writes < InklingRuntimeHandle::MAX_MS_SPEC_T) {
                write_addrs[n_writes++] = dst_slot;
            }
        }
    }

    if (max_acc > 0) {
        cudaError_t h2d = cudaMemcpyAsync(rt->d_ms_b_accepted, accepted_lens_host, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
        if (h2d != cudaSuccess) return static_cast<int>(h2d);
        // 1. Accepted-only global KV commit (8 global visits; ZERO rejected tokens touch KV12S!)
        for (int g = 0; g < RT_GLOBAL_VISITS; ++g) {
            int visit = g * 6 + 5;
            if (rt->use_kv12s) {
                inkling::launch_multiseq_commit_kv12s(
                    rt->d_tree_k_stage[visit], rt->d_tree_v_stage[visit],
                    rt->global_k_kv12[g], rt->global_k_kv12_spill[g],
                    rt->global_k_kv12_spill_cnt[g], rt->d_kv12_any_ovf,
                    rt->global_v_kv12[g], rt->global_v_kv12_spill[g],
                    rt->global_v_kv12_spill_cnt[g], rt->d_kv12_any_ovf,
                    rt->max_kv12_spill_slots,
                    rt->d_seq_block_tables, rt->max_global_pages,
                    rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_pos_base, rt->d_ms_b_accepted,
                    B, max_acc, rt->stream);
            } else {
                inkling::launch_multiseq_commit_kv_global_bf16(
                    rt->d_tree_k_stage[visit], rt->d_tree_v_stage[visit],
                    rt->global_k_pages[g], rt->global_v_pages[g],
                    rt->d_seq_block_tables, rt->max_global_pages,
                    rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_pos_base, rt->d_ms_b_accepted,
                    B, max_acc, rt->stream);
            }
        }
        // 2. 1-launch accepted-only SWA-2048 ring commit across all 40 local visits
        constexpr size_t swa_seq_stride = (size_t)RT_SWA_RING * RT_KV_DIM;
        inkling::launch_multiseq_commit_kv_swa_all40(
            rt->d_tree_k_local_ptrs, rt->d_tree_v_local_ptrs,
            rt->d_swa_k_ptrs, rt->d_swa_v_ptrs,
            swa_seq_stride,
            rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_pos_base, rt->d_ms_b_accepted,
            B, max_acc, rt->stream);
        // 3. 1-launch accepted-only SConv4 state commit across all 48 visits
        constexpr size_t st_seq_stride = (size_t)RT_SCONV_CH * 3;
        inkling::launch_multiseq_commit_sconv_all48(
            rt->d_sconv_state_ptrs, rt->d_sconv_hist_ptrs,
            st_seq_stride,
            rt->d_ms_b_seq_slots, rt->d_ms_b_seg_start, rt->d_ms_b_accepted,
            rt->last_ms_spec_T, B, rt->stream);
        // 4. Inject accepted-only 4-tap target features into each sequence's drafter context
        //    R225: Use single gather/project/scatter batched call when B > 1!
        if (inject_dflash_ctx && rt->dflash) {
            static const bool use_batch_inj = [] {
                const char* ev = getenv("INKLING_MS_SPEC_BATCH_DRAFT");
                return !(ev && ev[0] == '0' && ev[1] == '\0');
            }();
            if (use_batch_inj && B > 1 && B <= 8) {
                int inj_rc = inkling::dflash_inject_context_batch_strided(
                    rt->dflash, B,
                    rt->last_ms_spec_seq_slots,
                    rt->last_ms_spec_seg_start,
                    rt->last_ms_spec_pos_base,
                    accepted_lens_host,
                    rt->last_ms_spec_T,
                    rt->d_t_feats,
                    rt->stream);
                if (inj_rc != 0) {
                    cudaStreamSynchronize(rt->stream);
                    return inj_rc;
                }
            } else {
                for (int b = 0; b < B; ++b) {
                    int acc = accepted_lens_host[b];
                    if (acc > 0) {
                        int inj_rc = inkling::dflash_inject_context_seq_strided(
                            rt->dflash,
                            rt->last_ms_spec_seq_slots[b],
                            1,
                            rt->d_t_feats,
                            acc,
                            rt->last_ms_spec_T,
                            rt->last_ms_spec_seg_start[b],
                            rt->last_ms_spec_pos_base[b],
                            rt->stream);
                        if (inj_rc != 0) {
                            cudaStreamSynchronize(rt->stream);
                            return inj_rc;
                        }
                    }
                }
            }
        }
    }

    if (rt->use_kv12s) {
        if (!rt->d_kv12_any_ovf || !rt->h_kv12_any_ovf) return -20;
        cudaError_t d2h = cudaMemcpyAsync(rt->h_kv12_any_ovf, rt->d_kv12_any_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream);
        if (d2h != cudaSuccess) return static_cast<int>(d2h);
    }
    if (max_acc > 0 || rt->use_kv12s) {
        cudaError_t sync_err = cudaStreamSynchronize(rt->stream);
        if (sync_err != cudaSuccess) return static_cast<int>(sync_err);
        if (rt->use_kv12s && *rt->h_kv12_any_ovf != 0) return -20;
    }
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" int inkling_runtime_prefill_chunk(
    void* handle,
    const int32_t* tokens_host,
    int count,
    int pos_base,
    int adapter_slot,
    int inject_dflash_ctx
) {
    return prefill_chunk_impl(handle, tokens_host, count, pos_base, adapter_slot, inject_dflash_ctx, nullptr, nullptr);
}

extern "C" int inkling_runtime_prefill_chunk_ckpt(
    void* handle,
    const int32_t* tokens_host,
    int count,
    int pos_base,
    int adapter_slot,
    int inject_dflash_ctx,
    int ckpt_slot,
    int ckpt_m
) {
    return prefill_chunk_impl(handle, tokens_host, count, pos_base, adapter_slot, inject_dflash_ctx, nullptr, nullptr, 0, 0, ckpt_slot, ckpt_m);
}

extern "C" int inkling_runtime_prefill_chunk_logprobs(
    void* handle,
    const int32_t* tokens_host,
    const int32_t* next_tokens_host,
    int count,
    int pos_base,
    int adapter_slot,
    float* out_logprobs_host
) {
    return prefill_chunk_impl(handle, tokens_host, count, pos_base, adapter_slot, 0, next_tokens_host, out_logprobs_host);
}

static __global__ void apply_vision_overrides_kernel(
    float* __restrict__ cur_f32,
    int pos_base,
    int M,
    const int32_t* __restrict__ vis_pos,
    const __nv_bfloat16* __restrict__ vis_embeds,
    int count
) {
    int idx = blockIdx.x;
    if (idx >= count) return;
    int p = vis_pos[idx];
    if (p < pos_base || p >= pos_base + M) return;
    int local_m = p - pos_base;
    const __nv_bfloat16* src = vis_embeds + (size_t)idx * RT_HIDDEN;
    float* dst = cur_f32 + (size_t)local_m * RT_HIDDEN;
    for (int c = threadIdx.x; c < RT_HIDDEN; c += blockDim.x) {
        dst[c] = __bfloat162float(src[c]);
    }
}

void launch_apply_vision_overrides(
    float* cur_f32, int pos_base, int M,
    const int32_t* vis_pos, const __nv_bfloat16* vis_embeds,
    int count, cudaStream_t stream
) {
    if (count > 0 && vis_pos && vis_embeds) {
        apply_vision_overrides_kernel<<<count, 256, 0, stream>>>(
            cur_f32, pos_base, M, vis_pos, vis_embeds, count);
    }
}

extern "C" int inkling_runtime_upload_vision(void* handle, const InklingVisionUpload* up) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt || !up) return -1;
    if (rt->vision) {
        inkling::vision_destroy(rt->vision);
        rt->vision = nullptr;
    }
    inkling::InklingVisionUploadRaw raw{};
    raw.patch_embed_w = up->patch_embed_w;
    raw.pos_embed = up->pos_embed;
    raw.class_embed = up->class_embed;
    raw.cls_pos_embed = up->cls_pos_embed;
    raw.ln_pre_w = up->ln_pre_w;
    raw.ln_pre_b = up->ln_pre_b;
    raw.proj_in_w = up->proj_in_w;
    raw.proj_out_w = up->proj_out_w;
    for (int l = 0; l < inkling::VIS_LAYERS; ++l) {
        const auto& S = up->layers[l];
        auto& D = raw.layers[l];
        D.ln1_w = S.ln1_w; D.ln1_b = S.ln1_b;
        D.q_w = S.q_w; D.q_b = S.q_b;
        D.k_w = S.k_w; D.k_b = S.k_b;
        D.v_w = S.v_w; D.v_b = S.v_b;
        D.o_w = S.o_w; D.o_b = S.o_b;
        D.ls1 = S.ls1;
        D.ln2_w = S.ln2_w; D.ln2_b = S.ln2_b;
        D.fc1_w = S.fc1_w; D.fc1_b = S.fc1_b;
        D.fc2_w = S.fc2_w; D.fc2_b = S.fc2_b;
        D.ls2 = S.ls2;
    }
    rt->vision = inkling::vision_create_and_init(&raw, rt->stream);
    if (!rt->vision) return -2;
    cudaStreamSynchronize(rt->stream);
    return 0;
}

extern "C" int inkling_runtime_has_vision(void* handle) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    return (rt && rt->vision && rt->vision->loaded) ? 1 : 0;
}

extern "C" int inkling_runtime_set_vision_overrides_from_images(
    void* handle,
    int seq_slot,
    int num_images,
    const float* const* patches_host,
    const int32_t* grid_h_tok_host,
    const int32_t* grid_w_tok_host,
    const int32_t* prompt_start_pos_host
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt || !rt->vision || !rt->vision->loaded) return -1;
    rt->vis_override_count = 0;
    if (num_images <= 0) return 0;
    if (seq_slot < 0 || seq_slot >= rt->max_seqs) return -2;

    int total_tok = 0;
    std::vector<int32_t> pos_vec;
    for (int i = 0; i < num_images; ++i) {
        int nt = grid_h_tok_host[i] * grid_w_tok_host[i];
        if (nt <= 0) return -3;
        total_tok += nt;
        for (int t = 0; t < nt; ++t) {
            pos_vec.push_back(prompt_start_pos_host[i] + t);
        }
    }
    if (total_tok > rt->vis_override_cap) {
        if (rt->d_vis_embeds) cudaFree(rt->d_vis_embeds);
        if (rt->d_vis_pos) cudaFree(rt->d_vis_pos);
        rt->d_vis_embeds = nullptr;
        rt->d_vis_pos = nullptr;
        rt->vis_override_cap = 0;
        if (cudaMalloc(&rt->d_vis_embeds, (size_t)total_tok * RT_HIDDEN * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&rt->d_vis_pos, (size_t)total_tok * sizeof(int32_t)) != cudaSuccess) {
            if (rt->d_vis_embeds) { cudaFree(rt->d_vis_embeds); rt->d_vis_embeds = nullptr; }
            if (rt->d_vis_pos) { cudaFree(rt->d_vis_pos); rt->d_vis_pos = nullptr; }
            cudaGetLastError();
            return -4;
        }
        rt->vis_override_cap = total_tok;
    }

    int offset = 0;
    for (int i = 0; i < num_images; ++i) {
        int gh = grid_h_tok_host[i];
        int gw = grid_w_tok_host[i];
        int rc = inkling::vision_encode_image_bf16(
            rt->vision,
            patches_host[i],
            gh,
            gw,
            rt->d_vis_embeds + (size_t)offset * RT_HIDDEN,
            rt->stream);
        if (rc != 0) return -10 + rc;
        offset += gh * gw;
    }
    cudaMemcpyAsync(rt->d_vis_pos, pos_vec.data(), (size_t)total_tok * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
    rt->vis_override_seq_slot = seq_slot;
    rt->vis_override_count = total_tok;
    return 0;
}

extern "C" void inkling_runtime_clear_vision_overrides(void* handle) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt) return;
    rt->vis_override_count = 0;
}

extern "C" int inkling_runtime_encode_vision_debug(
    void* handle,
    const float* patches_host,
    int grid_h_tok,
    int grid_w_tok,
    uint16_t* out_bf16_host
) {
    auto* rt = static_cast<InklingRuntimeHandle*>(handle);
    if (!rt || !rt->vision || !rt->vision->loaded || !out_bf16_host) return -1;
    int nt = grid_h_tok * grid_w_tok;
    __nv_bfloat16* d_tmp = nullptr;
    size_t bytes = (size_t)nt * RT_HIDDEN * sizeof(__nv_bfloat16);
    if (cudaMalloc(&d_tmp, bytes) != cudaSuccess) return -2;
    int rc = inkling::vision_encode_image_bf16(rt->vision, patches_host, grid_h_tok, grid_w_tok, d_tmp, rt->stream);
    if (rc == 0) {
        cudaMemcpyAsync(out_bf16_host, d_tmp, bytes, cudaMemcpyDeviceToHost, rt->stream);
        cudaStreamSynchronize(rt->stream);
    }
    cudaFree(d_tmp);
    return rc;
}
