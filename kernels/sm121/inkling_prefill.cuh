#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace inkling {

constexpr int PF_MAX = 256;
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
constexpr float PF_ROUTE_SCALE = 8.0f;
constexpr float PF_GATE_CAP = 4.0f;
constexpr float PF_UP_CAP = 25.0f;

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
    float* d_rel_bias;        // [PF_MAX, 24, 1025]
    __nv_bfloat16* d_attn_out;// [PF_MAX, 3072]
    __nv_bfloat16* d_wo_out;  // [PF_MAX, 2304]
    __nv_bfloat16* d_wo_conv; // [PF_MAX, 2304]
    __nv_bfloat16* d_ctrl_in; // [PF_MAX, 4608]
    __nv_bfloat16* d_ctrl_mid;// [PF_MAX, 64]
    __nv_bfloat16* d_ctrl_f;  // [PF_MAX, 2304]
    __nv_bfloat16* d_ctrl_g;  // [PF_MAX, 2304]
    __nv_bfloat16* d_lora_mid;// [PF_MAX, 64]
    float* d_router_logits;   // [PF_MAX, 128]
    int32_t* d_top8_ids;      // [PF_MAX, 8]
    float* d_top8_w;          // [PF_MAX, 8]
    int32_t* d_exp_tokens;    // [PF_MAX * 8]
    float* d_exp_weights;     // [PF_MAX * 8]
    __nv_bfloat16* d_stage_w13_bf16; // [2304, 2304] (10.6 MB L2-resident!)
    __nv_bfloat16* d_stage_w2_bf16;  // [2304, 1152] (5.3 MB L2-resident!)
    __nv_bfloat16* d_exp_x;   // [PF_MAX, 2304]
    __nv_bfloat16* d_exp_gu;  // [PF_MAX, 2304]
    __nv_bfloat16* d_exp_act; // [PF_MAX, 1152]
    __nv_bfloat16* d_exp_out; // [PF_MAX, 2304]
    float* d_moe_f32;         // [PF_MAX, 2304]
    __nv_bfloat16* d_moe_out; // [PF_MAX, 2304]
    __nv_bfloat16* d_moe_conv;// [PF_MAX, 2304]
    float* d_t_feats;         // [4, PF_MAX, 2304]
    // Reusable host staging for tiny MoE CSR bucket build (<= 8 KB/visit)
    int32_t h_top8_ids[PF_MAX * PF_TOP_K];
    float h_top8_w[PF_MAX * PF_TOP_K];
    int32_t h_exp_tokens[PF_MAX * PF_TOP_K];
    float h_exp_weights[PF_MAX * PF_TOP_K];
};

} // namespace inkling
