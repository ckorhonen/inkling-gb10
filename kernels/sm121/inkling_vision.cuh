#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdint>

namespace inkling {

constexpr int VIS_HIDDEN = 1024;
constexpr int VIS_INTER = 4096;
constexpr int VIS_HEADS = 16;
constexpr int VIS_HEAD_DIM = 64;
constexpr int VIS_LAYERS = 23;
constexpr int VIS_PATCH_SIZE = 20;
constexpr int VIS_MERGE = 2;
constexpr int VIS_CELL = 40;
constexpr int VIS_PATCH_DIM = 1200; // 20 * 20 * 3
constexpr int VIS_POS_GRID = 32;    // 32 * 32 = 1024
constexpr int VIS_PROJ_HIDDEN = 4096;
constexpr int VIS_OUT_HIDDEN = 2304;
constexpr float VIS_LN_EPS = 1e-5f;
constexpr float VIS_ROPE_THETA = 10000.0f;

struct VisionLayerGpu {
    __nv_bfloat16* ln1_w;
    __nv_bfloat16* ln1_b;
    __nv_bfloat16* q_w;
    __nv_bfloat16* q_b;
    __nv_bfloat16* k_w;
    __nv_bfloat16* k_b;
    __nv_bfloat16* v_w;
    __nv_bfloat16* v_b;
    __nv_bfloat16* o_w;
    __nv_bfloat16* o_b;
    __nv_bfloat16* ls1;
    __nv_bfloat16* ln2_w;
    __nv_bfloat16* ln2_b;
    __nv_bfloat16* fc1_w;
    __nv_bfloat16* fc1_b;
    __nv_bfloat16* fc2_w;
    __nv_bfloat16* fc2_b;
    __nv_bfloat16* ls2;
};

struct VisionTowerGpu {
    __nv_bfloat16* patch_embed_w;   // [1024, 1200]
    __nv_bfloat16* pos_embed;       // [1024, 1024]
    __nv_bfloat16* class_embed;     // [1024]
    __nv_bfloat16* cls_pos_embed;   // [1024]
    __nv_bfloat16* ln_pre_w;        // [1024]
    __nv_bfloat16* ln_pre_b;        // [1024]
    VisionLayerGpu layers[VIS_LAYERS];
    __nv_bfloat16* proj_in_w;       // [4096, 4096]
    __nv_bfloat16* proj_out_w;      // [2304, 4096]

    // Reusable workspace (grown dynamically on demand)
    int ws_max_s;
    __nv_bfloat16* d_patches;       // [max_s, 1200]
    __nv_bfloat16* d_hidden;        // [max_s, 1024]
    __nv_bfloat16* d_norm;          // [max_s, 1024]
    __nv_bfloat16* d_q;             // [max_s, 1024]
    __nv_bfloat16* d_k;             // [max_s, 1024]
    __nv_bfloat16* d_v;             // [max_s, 1024]
    __nv_bfloat16* d_attn;          // [max_s, 1024]
    __nv_bfloat16* d_proj;          // [max_s, 1024]
    __nv_bfloat16* d_mlp;           // [max_s, 4096]
    __nv_bfloat16* d_merger_h;      // [max_tok, 4096]
    float* d_cos;                   // [max_s, 64]
    float* d_sin;                   // [max_s, 64]
    float* d_patches_f32;           // [max_s, 1200]
    cublasHandle_t cublas;
    bool loaded;
};

struct InklingVisionLayerUploadRaw {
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
};

struct InklingVisionUploadRaw {
    const void* patch_embed_w;
    const void* pos_embed;
    const void* class_embed;
    const void* cls_pos_embed;
    const void* ln_pre_w;
    const void* ln_pre_b;
    InklingVisionLayerUploadRaw layers[VIS_LAYERS];
    const void* proj_in_w;
    const void* proj_out_w;
};

VisionTowerGpu* vision_create_and_init(const InklingVisionUploadRaw* up, cudaStream_t stream);
void vision_destroy(VisionTowerGpu* vt);
int vision_encode_image_bf16(
    VisionTowerGpu* vt,
    const float* patches_host, // [grid_h_tok * grid_w_tok * 4, 1200] FP32
    int grid_h_tok,
    int grid_w_tok,
    __nv_bfloat16* out_dev,    // [grid_h_tok * grid_w_tok, 2304] BF16 device pointer
    cudaStream_t stream
);

} // namespace inkling
