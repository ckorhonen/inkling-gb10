#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int device_id;
    int sm_major;
    int sm_minor;
    int sm_count;
    uint64_t total_global_mem;
    uint64_t free_global_mem;
    int l2_cache_bytes;
    int memory_clock_khz;
    int memory_bus_width_bits;
} InklingGpuInfo;

typedef struct {
    // Sustained memory copy bandwidth measured on GB10 (GB/s)
    double measured_dram_bw_gbps;

    // NVFP4 MoE GEMV (top-8 of 128, w13 [2304,1152] + SiTU + w2 [2304,576], single layer)
    double moe_v0_scalar_us;
    double moe_v1_vec128_us;
    double moe_v2_fused_ptx_us;
    double moe_v2_effective_bw_gbps;
    // M=8 DFlash2 verify step (8 tokens amortized across shared/unique experts, single layer)
    double moe_m8_verify_us;

    // Dense BF16 Attention QKV+Gate+RelProj ([2304] -> [8576]) + Wo ([3072] -> [2304])
    double dense_m1_v0_us;
    double dense_m1_v1_vec128_us;
    double dense_m1_effective_bw_gbps;
    double dense_m8_verify_us;

    // Multi-LoRA SGMV (heterogeneous batch: base + tyche + code-review, 264 modules full 48-visit pass)
    double multi_lora_sgmv_m1_total_us;
    double multi_lora_sgmv_m8_total_us;
    // Fast In-Place BF16 Delta Swap across all 264 ToggleLoRALinear modules (milliseconds)
    double inplace_delta_swap_ms;

    // Global Paged Attention (8 visits, BF16 KV, per-token decode) at 4K / 32K / 256K / 1M context
    double global_attn_4k_8visits_us;
    double global_attn_32k_8visits_us;
    double global_attn_256k_8visits_us;
    double global_attn_1m_8visits_us;

    // SWA-1024 (40 visits) + SConv4 (48 visits) + DepthMix (48 visits)
    double swa_40visits_us;
    double sconv4_48visits_us;
    double depth_mix_48visits_us;

    // Full 48-visit projected single-stream decode latency (excluding/including DFlash2 M=8)
    double full_48visit_m1_ms;
    double full_48visit_m8_verify_ms;

    // Numerical self-check max abs error across v0 vs v1 vs v2 kernels
    float max_abs_err_moe;
    float max_abs_err_dense;
    float max_abs_err_lora;
    int status_code;
} InklingKernelBenchReport;

int inkling_cuda_get_gpu_info(InklingGpuInfo* out_info);

int inkling_cuda_run_kernel_bench(
    int warmup_iters,
    int bench_iters,
    int include_1m_kv_test,
    InklingKernelBenchReport* out_report
);

// Direct kernel launch entrypoints (for full runtime & unit verification)
int inkling_cuda_nvfp4_moe_layer(
    const void* x_bf16,            // [M, 2304]
    const int32_t* expert_ids,     // [M, 8]
    const float* expert_weights,   // [M, 8]
    const uint8_t* w13_fp4,        // [128, 2304, 1152]
    const uint8_t* w13_scale_fp8,  // [128, 2304, 144]
    const float* w13_amax,         // [128]
    float w13_outer_denom,
    const uint8_t* w2_fp4,         // [128, 2304, 576]
    const uint8_t* w2_scale_fp8,   // [128, 2304, 72]
    const float* w2_amax,          // [128]
    float w2_outer_denom,
    void* out_bf16,                // [M, 2304]
    int M,
    int kernel_variant,            // 0=scalar, 1=vec128, 2=fused_ptx
    void* cuda_stream
);

int inkling_cuda_nvfp4_moe_layer_pal4(
    const void* x_bf16,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_fp4,
    const uint8_t* w13_pal,
    const uint8_t* w13_nibbles,
    const uint32_t* w13_row_esc_off,
    const uint16_t* w13_esc_pairs,
    const float* w13_amax,
    float w13_outer_denom,
    const uint8_t* w2_fp4,
    const uint8_t* w2_pal,
    const uint8_t* w2_nibbles,
    const uint32_t* w2_row_esc_off,
    const uint16_t* w2_esc_pairs,
    const float* w2_amax,
    float w2_outer_denom,
    void* out_bf16,
    int M,
    void* cuda_stream
);

int inkling_cuda_nvfp4_moe_layer_pal4_w2t(
    const void* x_bf16,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_fp4,
    const uint8_t* w13_pal,
    const uint8_t* w13_nibbles,
    const uint32_t* w13_row_esc_off,
    const uint16_t* w13_esc_pairs,
    const float* w13_amax,
    float w13_outer_denom,
    const uint8_t* w2_fp4,
    const uint8_t* w2_pal,
    const uint8_t* w2_nibbles_t,
    const uint32_t* w2_row_esc_off,
    const uint16_t* w2_esc_pairs,
    const float* w2_amax,
    float w2_outer_denom,
    void* out_bf16,
    int M,
    void* cuda_stream
);

int inkling_cuda_nvfp4_moe_layer_pal4_wt(
    const void* x_bf16,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_fp4,
    const uint8_t* w13_pal,
    const uint8_t* w13_nibbles,
    const uint32_t* w13_row_esc_off,
    const uint16_t* w13_esc_pairs,
    const float* w13_amax,
    float w13_outer_denom,
    const uint8_t* w2_fp4,
    const uint8_t* w2_pal,
    const uint8_t* w2_nibbles,
    const uint32_t* w2_row_esc_off,
    const uint16_t* w2_esc_pairs,
    const float* w2_amax,
    float w2_outer_denom,
    void* out_bf16,
    int M,
    int w13_transposed,
    int w2_transposed,
    void* cuda_stream
);

void inkling_cuda_moe_route_prof_dump(void* cuda_stream);

typedef struct {
    const uint8_t* raw;
    const uint8_t* packed;
    uint32_t tail_bytes;
} InklingMxScaleView;

int inkling_cuda_mxfp8_moe_layer(
    const void* x_bf16,            // [M, 2304]
    const int32_t* expert_ids,     // [M, 8]
    const float* expert_weights,   // [M, 8]
    const uint8_t* w13_fp8,        // [128, 2304, 2304] F8_E4M3
    InklingMxScaleView w13_scale_ue8m0,
    const uint8_t* w2_fp8,         // [128, 2304, 1152] F8_E4M3
    InklingMxScaleView w2_scale_ue8m0,
    void* out_bf16,                // [M, 2304]
    int M,
    void* cuda_stream
);

int inkling_cuda_mxfp8_moe_layer_exppal3(
    const void* x_bf16,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* w13_pal,
    const uint64_t* w13_sm4,
    const uint16_t* w13_exp3,
    const uint32_t* w13_row_esc_off,
    const uint16_t* w13_esc_pairs,
    InklingMxScaleView w13_scale_ue8m0,
    const uint8_t* w2_pal,
    const uint64_t* w2_sm4,
    const uint16_t* w2_exp3,
    const uint32_t* w2_row_esc_off,
    const uint16_t* w2_esc_pairs,
    InklingMxScaleView w2_scale_ue8m0,
    void* out_bf16,
    int M,
    void* cuda_stream
);

int inkling_cuda_multi_lora_sgmv_bf16(
    const void* x_bf16,            // [M, in_features]
    void* y_bf16,                  // [M, out_features] (in-place accumulate)
    const void* const* lora_a_ptrs,// [num_slots] -> BF16 [rank, in_features]
    const void* const* lora_b_ptrs,// [num_slots] -> BF16 [out_features, rank]
    const float* scales,           // [num_slots]
    const int32_t* token_slots,    // [M], -1 = base (skip)
    int M,
    int in_features,
    int out_features,
    int rank,
    void* cuda_stream
);

int inkling_cuda_multi_lora_qkvg_fused_bf16(
    const void* x_bf16,               // [M, 2304]
    void* y_qkvg_bf16,                // [M, 8192] (Q:3072 | K:1024 | V:1024 | Gate:3072)
    const void* const* lora_a_ptrs_4x,// [4 * num_slots]
    const void* const* lora_b_ptrs_4x,// [4 * num_slots]
    const float* scales,              // [num_slots]
    const int32_t* token_slots,       // [M]
    int M,
    int num_slots,
    int rank,
    void* cuda_stream
);

int inkling_cuda_lora_qkvg_fused_batch_bf16(
    const void* x_q_bf16,
    const void* x_k_bf16,      // nullable -> defaults to x_q_bf16
    const void* x_v_bf16,      // nullable -> defaults to x_q_bf16
    void* y_q_bf16,            // [M, 3072] in-place accumulate (nullable to skip)
    void* y_k_bf16,            // [M, 1024] in-place accumulate (nullable to skip)
    void* y_v_bf16,            // [M, 1024] in-place accumulate (nullable to skip)
    void* y_gate_bf16,         // [M, 3072] in-place accumulate (nullable to skip)
    const void* a_q_bf16,      // [rank, in_features]
    const void* b_q_bf16,      // [3072, rank]
    const void* a_k_bf16,      // [rank, in_features]
    const void* b_k_bf16,      // [1024, rank]
    const void* a_v_bf16,      // [rank, in_features]
    const void* b_v_bf16,      // [1024, rank]
    const void* a_gate_bf16,   // [rank, in_features]
    const void* b_gate_bf16,   // [3072, rank]
    float scale,
    int active_slot,
    int M,
    int in_features,
    int rank,
    void* cuda_stream
);

int inkling_cuda_lora_loop_ctrl_fused_batch_bf16(
    const void* x_down_bf16,
    const void* x_fg_bf16,     // nullable -> defaults to y_down_bf16
    void* y_down_bf16,         // [M, mid_dim] in-place accumulate (nullable to skip down)
    void* y_forget_bf16,       // [M, out_fg] in-place accumulate (nullable to skip forget)
    void* y_gain_bf16,         // [M, out_fg] in-place accumulate (nullable to skip gain)
    const void* a_down_bf16,   // [rank, in_down]
    const void* b_down_bf16,   // [mid_dim, rank]
    const void* a_forget_bf16, // [rank, mid_dim]
    const void* b_forget_bf16, // [out_fg, rank]
    const void* a_gain_bf16,   // [rank, mid_dim]
    const void* b_gain_bf16,   // [out_fg, rank]
    float scale,
    int active_slot,
    int M,
    int in_down,
    int mid_dim,
    int out_fg,
    int rank,
    void* cuda_stream
);

int inkling_cuda_inplace_delta_apply_bf16(
    void* w_base_bf16,             // [out_features, in_features]
    const void* lora_a_bf16,       // [rank, in_features]
    const void* lora_b_bf16,       // [out_features, rank]
    float signed_scale,            // +(alpha/r) to merge, -(alpha/r) to unmerge
    int out_features,
    int in_features,
    int rank,
    void* cuda_stream
);

// End-to-End 48-Visit Inkling-2-Mini GPU Runtime C ABI
typedef struct {
    const void* attn_norm;
    const void* q_input_norm;
    const void* k_input_norm;
    const void* v_input_norm;
    const void* mlp_norm;
    const void* wq;
    const void* wk;
    const void* wv;
    const void* wr;
    const void* gate_attn;
    const void* wo;
    const void* attn_sink_proj;
    const void* q_l2_clip;
    const void* rel_l2_clip;
    const void* rel_logits_proj;
    const void* k_sconv;
    const void* v_sconv;
    const void* k_sconv_proj;
    const void* v_sconv_proj;
    const void* attn_sconv;
    const void* mlp_sconv;
    const void* ctrl_down[4];
    const void* ctrl_forget[4];
    const void* ctrl_gain[4];
    const void* mlp_gate_w;
    const void* mlp_gate_bias;
    int is_mxfp8;
    const void* w13_fp4;
    const void* w13_scale;
    const void* w13_amax;
    float w13_outer_denom;
    const void* w2_fp4;
    const void* w2_scale;
    const void* w2_amax;
    float w2_outer_denom;
    const uint8_t* mxsp2_data[2]; // Verified host slabs, W13 then W2
    size_t mxsp2_bytes[2];
} InklingLayerUpload;

void* inkling_runtime_create(int max_global_pages, int max_lora_slots);
void* inkling_runtime_create_ex(int max_global_pages, int max_lora_slots, int use_pico12, int use_kv12s);
void* inkling_runtime_create_multi_ex(int max_global_pages, int max_lora_slots, int max_seqs, int use_pico12, int use_kv12s);
int inkling_runtime_reset_kv(void* handle);
int inkling_runtime_reset_seq_state(void* handle, int seq_slot);
int inkling_runtime_set_seq_block_table(void* handle, int seq_slot, const int32_t* pages_host, int num_pages);
int inkling_runtime_prefill_seq_chunk(void* handle, int seq_slot, const int32_t* tokens_host, int count, int pos_base, int adapter_slot);
int inkling_runtime_prefill_seq_chunk_ex(void* handle, int seq_slot, const int32_t* tokens_host, int count, int pos_base, int adapter_slot, int inject_dflash_ctx);
int inkling_runtime_forward_multi_seq(
    void* handle,
    const int32_t* tokens_host,
    const int32_t* seq_slots_host,
    const int32_t* positions_host,
    const int32_t* adapter_slots_host,
    int B,
    int compute_logits,
    int32_t* out_argmax_host
);
int inkling_runtime_dflash_ms_global_cap(void* handle);
int inkling_runtime_draft_block8_conf_seq(
    void* handle,
    int seq_slot,
    int ms_mode,
    int anchor_tok,
    int anchor_pos,
    int32_t* out_draft8_host,
    float* out_mean_margin_host
);
int inkling_runtime_draft_block8_batch_seq(
    void* handle,
    int B,
    const int32_t* seq_slots_host,
    const int32_t* anchor_toks_host,
    const int32_t* anchor_pos_host,
    int32_t* out_drafts8_host,
    float* out_pos_probs_host,
    float* out_pos_margins_host,
    float* out_mean_margins_host
);
int inkling_runtime_forward_multi_seq_spec(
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
);
int inkling_runtime_commit_multi_seq_spec(
    void* handle,
    const int32_t* accepted_lens_host,
    int B,
    int inject_dflash_ctx
);
int inkling_runtime_save_prefix_ckpt(void* handle, int ckpt_slot);
int inkling_runtime_restore_prefix_ckpt(void* handle, int ckpt_slot);
int inkling_runtime_kv12s_spill_stats(void* handle, int32_t* out_max_cnt, int32_t* out_max_slots, int32_t* out_ovf_sum);
int inkling_runtime_check_kv12s_overflow(void* handle);
int inkling_runtime_upload_root(
    void* handle,
    const void* embed, size_t embed_bytes,
    const void* embed_norm,
    const void* final_norm,
    const void* unembed, size_t unembed_bytes,
    const void* output_q,
    const void* cross_pass_q,
    const void* cross_pass_kv_q
);
int inkling_runtime_upload_attn_res_query(
    void* handle, int is_mlp, int idx, const void* data, size_t nbytes
);
int inkling_runtime_upload_layer(
    void* handle, int phys, int is_global, const InklingLayerUpload* up
);
int inkling_runtime_upload_lora_module(
    void* handle, int slot, int is_ctrl, int phys_layer, int sub_idx,
    int rank, float scale,
    const void* a_bf16, size_t a_bytes,
    const void* b_bf16, size_t b_bytes
);
int inkling_runtime_swap_inplace_adapter(void* handle, int target_slot);
int inkling_runtime_forward_token(
    void* handle,
    int token_id,
    int pos,
    int adapter_slot,
    int compute_logits,
    int32_t* out_argmax_token,
    float* out_logits_host
);
typedef struct {
    const void* dflare_norm;
    const void* input_ln;
    const void* post_attn_ln;
    const void* q_proj;
    const void* k_proj;
    const void* v_proj;
    const void* o_proj;
    const void* k_proj_ctx;
    const void* v_proj_ctx;
    const void* q_norm;
    const void* k_norm;
    const void* k_norm_ctx;
    const void* gate_proj;
    const void* up_proj;
    const void* down_proj;
} InklingDFlashLayerUpload;

typedef struct {
    const void* fuse_weight;
    const void* mask_embed;
    const void* final_norm;
    InklingDFlashLayerUpload layers[3];
    const void* mkv_dflare_norm;
    const void* mkv_w1;
    const void* mkv_rnn_proj_w;
    const void* mkv_rnn_proj_b;
    const void* mkv_hidden_out_w;
    const void* mkv_hidden_out_b;
    const int32_t* hot_vocab_ids; // optional [hot_vocab_n] frequency-sorted token IDs!
    int hot_vocab_n;              // e.g. 49152 (0 => fallback full 200,058 FP8)
} InklingDFlashUpload;

int inkling_runtime_upload_dflash(void* handle, const InklingDFlashUpload* up, int ctx_cap);

typedef struct {
    const void* input_ln;
    const void* post_attn_ln;
    const void* q_proj;
    const void* k_proj;
    const void* v_proj;
    const void* o_proj;
    const void* q_norm;
    const void* k_norm;
    const void* attn_conv_base; // [2, 2, 2304] BF16
    const void* attn_conv_proj; // [576, 2304] BF16
    const void* mlp_conv_base;  // [2, 2, 2304] BF16
    const void* mlp_conv_proj;  // [576, 2304] BF16
    const void* gate_proj;      // [6912, 2304] BF16
    const void* up_proj;        // [6912, 2304] BF16
    const void* down_proj;      // [2304, 6912] BF16
} InklingDFlash2V5LayerUpload;

typedef struct {
    const void* fc_weight;       // [2304, 9216] BF16
    const void* hidden_norm;     // [2304] BF16
    const void* final_norm;      // [2304] BF16
    InklingDFlash2V5LayerUpload layers[5];
    const void* sel_hidden_proj; // [256, 2304] BF16
    const void* sel_pred_cb;     // [201024, 256] BF16
    const void* sel_succ_cb;     // [201024, 256] BF16
    float final_logit_softcap;   // 30.0
    int mask_token_id;           // 200056
    const int32_t* hot_vocab_ids;// optional [hot_vocab_n] (e.g. 65536)
    int hot_vocab_n;             // 0 => fallback full 200,058 FP8
    // Optional Looped-DFlash2 fields (zero/null => legacy v5/v7/v8 block_size=8 path).
    // See THIRD_PARTY_NOTICES.md (Apache-2.0 cfkydev/Inkling-2-Mini-Looped-DFlash2).
    int block_size;              // 0 or 8 => 8 (7 draft slots); 16 => 16 (15 draft slots)
    int all_swa;                 // 0 => layers [1,3] global theta=1e6; 1 => all 5 SWA theta=1e4
    int swa_window;              // 0 => 2048
    int has_loop_ctrl;           // 0 => absent (81 tensors); 1 => present (86 tensors)
    int loop_rank;               // 64
    int loop_max_loops;          // 3
    float loop_h_blend;          // 0.5
    int dloop_passes;            // 0/1 => single-pass; 2 => 2-pass DLOOP + tree stitch
    const void* loop_msg_norm;   // [2304] BF16
    const void* loop_down;       // [64, 4608] BF16
    const void* loop_forget;     // [2304, 64] BF16
    const void* loop_gain;       // [2304, 64] BF16
    const void* loop_step_emb;   // [3, 2304] BF16
} InklingDFlash2V5Upload;

int inkling_runtime_upload_dflash2_v5(void* handle, const InklingDFlash2V5Upload* up, int ctx_cap);
int inkling_runtime_forward_batch(
    void* handle,
    const int32_t* tokens_host, // [M], M in 1..=16
    int M,
    int pos_base,
    int adapter_slot,
    int compute_logits,
    int capture_sconv_hist,
    int inject_dflash_ctx,
    int32_t* out_argmax_host    // [M] if compute_logits != 0
);
int inkling_runtime_commit_spec_state(
    void* handle,
    int accepted_count,         // in 1..=16
    int pos_base
);
int inkling_runtime_draft_block8(
    void* handle,
    int anchor_tok,
    int anchor_pos,
    int last_f_rnn_idx,
    int32_t* out_draft8_host    // [8]
);
int inkling_runtime_draft_block8_conf(
    void* handle,
    int anchor_tok,
    int anchor_pos,
    int last_f_rnn_idx,
    int32_t* out_draft8_host,   // [8]
    float* out_mean_margin_host // optional [1] mean top1-top2 margin (0.0 if v3)
);
int inkling_runtime_dflash_block_size(void* handle);
int inkling_runtime_draft_block16_conf(
    void* handle,
    int anchor_tok,
    int anchor_pos,
    int last_f_rnn_idx,
    int32_t* out_draft16_host,  // [16]
    float* out_probs15_host,    // [15]
    float* out_margins15_host,  // [15]
    float* out_mean_margin_host // optional [1]
);
int inkling_runtime_dflash_last_draft_confidences(
    void* handle,
    float* out_probs,           // [max_n], 7 for v5
    int max_n
);
int inkling_runtime_dflash_last_draft_margins(
    void* handle,
    float* out_margins,         // [max_n], 7 for v5
    int max_n
);
int inkling_runtime_dflash_set_recent_vocab(
    void* handle,
    const int32_t* tokens_host,
    int count
);
// r258 (Apache-2.0, chafreaky/spark-plug@4d9ee1bf): opt-in batched recent-256 cold-vocab setter.
int inkling_runtime_dflash_set_recent_vocab_slot(
    void* handle,
    int seq_slot,
    const int32_t* tokens_host,
    int count
);
int inkling_runtime_dflash_draft_tree(
    void* handle,
    int32_t anchor_tok,
    int32_t anchor_pos,
    int max_nodes,
    int32_t* out_tokens16,      // [16]
    int8_t* out_parent16,       // [16]
    int8_t* out_depth16,        // [16]
    uint16_t* out_anc_mask16,   // [16]
    float* out_probs16,         // [16]
    float* out_mean_margin      // optional [1]
);
int inkling_runtime_forward_tree(
    void* handle,
    const int32_t* tokens_host,   // [M], M in 1..=16
    const int8_t* parent16_host,  // [16]
    const int8_t* depth16_host,   // [16]
    const uint16_t* anc_mask16_host, // [16]
    int M,
    int32_t pos_base,
    int adapter_slot,
    int compute_logits,
    int32_t* out_argmax_host      // [M] if compute_logits != 0
);
int inkling_runtime_commit_tree_state(
    void* handle,
    const int8_t* win_path_host,  // [accepted_len], 1 <= accepted_len <= 8
    int accepted_len,
    int32_t pos_base,
    int inject_dflash_ctx
);
int inkling_runtime_prefill_chunk_ckpt(
    void* handle,
    const int32_t* tokens_host,
    int count,
    int pos_base,
    int adapter_slot,
    int inject_dflash_ctx,
    int ckpt_slot,
    int ckpt_m
);
int inkling_runtime_prefill_chunk_logprobs(
    void* handle,
    const int32_t* tokens_host,
    const int32_t* next_tokens_host,
    int count,
    int pos_base,
    int adapter_slot,
    float* out_logprobs_host
);

// Native BF16 Inkling-2-Mini vision tower (422 tensors, ~636.5 MB)
typedef struct {
    const void* ln1_w;
    const void* ln1_b;
    const void* q_w;
    const void* q_b;
    const void* k_w;
    const void* k_b;
    const void* v_w;
    const void* v_b;
    const void* o_w;
    const void* o_b;
    const void* ls1;
    const void* ln2_w;
    const void* ln2_b;
    const void* fc1_w;
    const void* fc1_b;
    const void* fc2_w;
    const void* fc2_b;
    const void* ls2;
} InklingVisionLayerUpload;

typedef struct {
    const void* patch_embed_w;
    const void* pos_embed;
    const void* class_embed;
    const void* cls_pos_embed;
    const void* ln_pre_w;
    const void* ln_pre_b;
    InklingVisionLayerUpload layers[23];
    const void* proj_in_w;
    const void* proj_out_w;
} InklingVisionUpload;

int inkling_runtime_upload_vision(void* handle, const InklingVisionUpload* up);
int inkling_runtime_has_vision(void* handle);
int inkling_runtime_set_vision_overrides_from_images(
    void* handle,
    int seq_slot,
    int num_images,
    const float* const* patches_host,
    const int32_t* grid_h_tok_host,
    const int32_t* grid_w_tok_host,
    const int32_t* prompt_start_pos_host
);
void inkling_runtime_clear_vision_overrides(void* handle);
int inkling_runtime_encode_vision_debug(
    void* handle,
    const float* patches_host,
    int grid_h_tok,
    int grid_w_tok,
    uint16_t* out_bf16_host
);
void inkling_runtime_destroy(void* handle);

#ifdef __cplusplus
}
#endif
