#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace inkling {

constexpr float HEAD_LOGIT_SOFTCAP = 30.0f;

__device__ __forceinline__
float head_score_f32(float raw) {
    return HEAD_LOGIT_SOFTCAP * tanhf(raw / HEAD_LOGIT_SOFTCAP);
}

__device__ __forceinline__
bool head_better(float a, int ai, float b, int bi) {
    return a > b || (a == b && ai < bi);
}

// Shared scratch layout: mutable per-row lower bounds, then immutable cut keys.
constexpr uint32_t CERT_LB_WORDS = 32u;
constexpr uint32_t CERT_SCORE_BINS = 65536u;
bool cert_screen_requested();
int initialize_cert_score_table(float* max_lb, float* temporary_logits, cudaStream_t stream);

} // namespace inkling
