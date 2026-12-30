// ScalePal4: 0-ULP Bit-Exact Lossless NVFP4 Block-16 `ue4m3` Scale Codec for SM121 (GB10)
// Matches crates/inkling-core/src/scalepal4.rs & verification/smt/07_scalepal4_lossless_roundtrip.smt2
//
// Format per matrix [num_experts, N, K_sc] (K_sc even, K_sc <= 256: 144 for W13, 72 for W2):
//   - pal[num_experts * 16]              : Top-15 most frequent distinct ue4m3 bytes per expert
//                                          (descending count, tie-break ascending byte; pal[15] = 0).
//   - nibbles[num_experts * N * K_sc/2]  : packed pair byte = lo | (hi << 4), code 15 = escape.
//   - row_esc_off[num_experts * N + 1]   : global monotonically non-decreasing escape offsets.
//   - esc_pairs[total_escapes]           : uint16_t = (col_idx) | (raw_ue4m3 << 8), sorted by col_idx per row.
//
// Hot-path property (99.26% of all blocks on Inkling-2-Mini):
//   - Unconditional in-bounds SMEM lookup `s_pal[lo]` / `s_pal[hi]`.
//   - `row_esc_off` and `esc_pairs` are touched ONLY inside the cold `if ((lo == 15) | (hi == 15))`
//     branch (0.74% of iterations), keeping peak register count <= 64 (0 B spills at (256, 4))!
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define SCALEPAL4_HD __host__ __device__
#define SCALEPAL4_FORCEINLINE __forceinline__
#else
#define SCALEPAL4_HD
#define SCALEPAL4_FORCEINLINE inline
struct ScalePal4Uchar2 {
    uint8_t x;
    uint8_t y;
};
using uchar2 = ScalePal4Uchar2;
static inline uchar2 make_uchar2(uint8_t x, uint8_t y) {
    return uchar2{x, y};
}
#endif

namespace inkling {

constexpr int SCALEPAL4_PALETTE_ENTRIES = 15;
constexpr int SCALEPAL4_PALETTE_STRIDE = 16;
constexpr uint8_t SCALEPAL4_ESCAPE_CODE = 15u;
constexpr int SCALEPAL4_MAX_K_SC = 256;

struct ScalePal4Host {
    std::vector<uint8_t> pal;          // [num_experts * 16]
    std::vector<uint8_t> nibbles;      // [num_experts * N * (K_sc / 2)]
    std::vector<uint32_t> row_esc_off; // [num_experts * N + 1]
    std::vector<uint16_t> esc_pairs;   // [total_escapes]
    int num_experts = 0;
    int N = 0;
    int K_sc = 0;
};

struct ScalePal4Gpu {
    uint8_t* d_pal = nullptr;
    uint8_t* d_nibbles = nullptr;
    uint8_t* d_nibbles_t = nullptr; // Optional transposed [E][K_sc/8][N][4] for coalesced loads
    uint32_t* d_row_esc_off = nullptr;
    uint16_t* d_esc_pairs = nullptr;
    int num_experts = 0;
    int N = 0;
    int K_sc = 0;
    size_t total_escapes = 0;
};

// Host packer matching crates/inkling-core/src/scalepal4.rs::encode_scalepal4 verbatim.
// Returns 0 on success, non-zero on invalid dimensions or overflow.
inline int scalepal4_pack_host(
    const uint8_t* raw_scales_host,
    int num_experts,
    int N,
    int K_sc,
    ScalePal4Host* out
) {
    if (!raw_scales_host || !out) return -1;
    if (num_experts <= 0 || N <= 0 || K_sc <= 0 || (K_sc & 1) != 0 || K_sc > SCALEPAL4_MAX_K_SC) {
        return -2;
    }

    const size_t n_exp = static_cast<size_t>(num_experts);
    const size_t n_rows = static_cast<size_t>(N);
    const size_t k_cols = static_cast<size_t>(K_sc);
    const size_t k_half = k_cols >> 1;
    const size_t u32_max = static_cast<size_t>(std::numeric_limits<uint32_t>::max());

    if (n_exp > (u32_max - 1u) / n_rows) return -3;
    const size_t total_rows = n_exp * n_rows;
    const size_t max_size = std::numeric_limits<size_t>::max();
    if (total_rows > max_size / k_cols || n_exp > max_size / SCALEPAL4_PALETTE_STRIDE) {
        return -3;
    }
    const size_t expert_elems = n_rows * k_cols;

    out->pal.assign(n_exp * SCALEPAL4_PALETTE_STRIDE, 0u);
    out->nibbles.assign(total_rows * k_half, 0u);
    out->row_esc_off.clear();
    out->row_esc_off.reserve(total_rows + 1u);
    out->esc_pairs.clear();
    out->num_experts = num_experts;
    out->N = N;
    out->K_sc = K_sc;

    std::array<int, 256> order;
    for (size_t e = 0; e < n_exp; ++e) {
        const uint8_t* exp_src = raw_scales_host + e * expert_elems;
        std::array<size_t, 256> counts{};
        for (size_t i = 0; i < expert_elems; ++i) {
            counts[exp_src[i]]++;
        }

        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return (counts[a] == counts[b]) ? (a < b) : (counts[a] > counts[b]);
        });

        std::array<uint8_t, 256> byte_to_code;
        byte_to_code.fill(SCALEPAL4_ESCAPE_CODE);
        uint8_t* pal_dst = out->pal.data() + e * SCALEPAL4_PALETTE_STRIDE;
        for (int code = 0; code < SCALEPAL4_PALETTE_ENTRIES; ++code) {
            int val = order[static_cast<size_t>(code)];
            if (counts[static_cast<size_t>(val)] == 0) break;
            pal_dst[code] = static_cast<uint8_t>(val);
            byte_to_code[static_cast<size_t>(val)] = static_cast<uint8_t>(code);
        }
        pal_dst[SCALEPAL4_ESCAPE_CODE] = 0u;

        for (size_t r = 0; r < n_rows; ++r) {
            if (out->esc_pairs.size() > u32_max) return -4;
            out->row_esc_off.push_back(static_cast<uint32_t>(out->esc_pairs.size()));

            const uint8_t* row_src = exp_src + r * k_cols;
            const size_t global_row = e * n_rows + r;
            uint8_t* row_nib = out->nibbles.data() + global_row * k_half;

            for (size_t c = 0; c < k_half; ++c) {
                size_t col0 = c << 1;
                size_t col1 = col0 + 1u;
                uint8_t b0 = row_src[col0];
                uint8_t b1 = row_src[col1];
                uint8_t lo = byte_to_code[b0];
                uint8_t hi = byte_to_code[b1];
                row_nib[c] = static_cast<uint8_t>(lo | (hi << 4));
                if (lo == SCALEPAL4_ESCAPE_CODE) {
                    out->esc_pairs.push_back(
                        static_cast<uint16_t>(col0) | (static_cast<uint16_t>(b0) << 8));
                }
                if (hi == SCALEPAL4_ESCAPE_CODE) {
                    out->esc_pairs.push_back(
                        static_cast<uint16_t>(col1) | (static_cast<uint16_t>(b1) << 8));
                }
            }
        }
    }

    if (out->esc_pairs.size() > u32_max) return -4;
    out->row_esc_off.push_back(static_cast<uint32_t>(out->esc_pairs.size()));
    return 0;
}

SCALEPAL4_HD SCALEPAL4_FORCEINLINE uint8_t scalepal4_find_esc(
    const uint16_t* __restrict__ esc_pairs,
    uint32_t beg,
    uint32_t end,
    uint8_t col
) {
    uint32_t lo = beg;
    uint32_t hi = end;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
#ifdef __CUDA_ARCH__
        uint16_t pair = __ldg(esc_pairs + mid);
#else
        uint16_t pair = esc_pairs[mid];
#endif
        uint8_t c = static_cast<uint8_t>(pair & 0xFFu);
        if (c < col) {
            lo = mid + 1u;
        } else if (c > col) {
            hi = mid;
        } else {
            return static_cast<uint8_t>(pair >> 8);
        }
    }
    return 0u;
}

// Decode adjacent scale pair (col_even, col_even + 1) using 16-byte SMEM palette `s_pal`.
// Loads `row_esc_off` and searches `esc_pairs` ONLY inside the rare escape branch (<0.74%).
SCALEPAL4_HD SCALEPAL4_FORCEINLINE uchar2 scalepal4_decode_pair(
    uint8_t nib_byte,
    const uint8_t* __restrict__ s_pal,
    const uint32_t* __restrict__ row_esc_off,
    const uint16_t* __restrict__ esc_pairs,
    uint32_t row,
    uint8_t col_even
) {
    uint32_t lo = nib_byte & 0x0Fu;
    uint32_t hi = nib_byte >> 4;
    uint8_t s0 = s_pal[lo];
    uint8_t s1 = s_pal[hi];
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_expect((lo == 15u) | (hi == 15u), 0)) {
#else
    if ((lo == 15u) | (hi == 15u)) {
#endif
#ifdef __CUDA_ARCH__
        uint32_t beg = __ldg(row_esc_off + row);
        uint32_t end = __ldg(row_esc_off + row + 1u);
#else
        uint32_t beg = row_esc_off[row];
        uint32_t end = row_esc_off[row + 1u];
#endif
        if (lo == 15u) {
            s0 = scalepal4_find_esc(esc_pairs, beg, end, col_even);
        }
        if (hi == 15u) {
            s1 = scalepal4_find_esc(
                esc_pairs, beg, end, static_cast<uint8_t>(col_even + 1u));
        }
    }
    return make_uchar2(s0, s1);
}

#ifdef __CUDA_ARCH__
// R20.6 fast path: decode adjacent scale pair directly to `float2` using CTA-predecoded
// `__shared__ float s_pal_f[16]` (eliminates inner-loop FP8->FP32 bit-twiddling on 99.26% hits).
__device__ __forceinline__ float scalepal4_ue4m3_to_f32_fast(uint8_t raw) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3);
    return __half2float(static_cast<__half>(hr));
}

__device__ __forceinline__ float2 scalepal4_decode_pair_f32(
    uint8_t nib_byte,
    const float* __restrict__ s_pal_f,
    const uint32_t* __restrict__ row_esc_off,
    const uint16_t* __restrict__ esc_pairs,
    uint32_t row,
    uint8_t col_even
) {
    uint32_t lo = nib_byte & 0x0Fu;
    uint32_t hi = nib_byte >> 4;
    float s0 = s_pal_f[lo];
    float s1 = s_pal_f[hi];
    if (__builtin_expect((lo == 15u) | (hi == 15u), 0)) {
        uint32_t beg = __ldg(row_esc_off + row);
        uint32_t end = __ldg(row_esc_off + row + 1u);
        if (lo == 15u) {
            s0 = scalepal4_ue4m3_to_f32_fast(scalepal4_find_esc(esc_pairs, beg, end, col_even));
        }
        if (hi == 15u) {
            s1 = scalepal4_ue4m3_to_f32_fast(
                scalepal4_find_esc(esc_pairs, beg, end, static_cast<uint8_t>(col_even + 1u)));
        }
    }
    return make_float2(s0, s1);
}
#endif

// Host decode helper mirroring exact device decode path.
inline void scalepal4_decode_host(const ScalePal4Host& packed, uint8_t* out_raw) {
    const size_t n_exp = static_cast<size_t>(packed.num_experts);
    const size_t n_rows = static_cast<size_t>(packed.N);
    const size_t k_cols = static_cast<size_t>(packed.K_sc);
    const size_t k_half = k_cols >> 1;

    for (size_t e = 0; e < n_exp; ++e) {
        const uint8_t* pal16 = packed.pal.data() + e * SCALEPAL4_PALETTE_STRIDE;
        for (size_t r = 0; r < n_rows; ++r) {
            const size_t global_row = e * n_rows + r;
            const uint8_t* row_nib = packed.nibbles.data() + global_row * k_half;
            uint8_t* row_out = out_raw + global_row * k_cols;
            for (size_t c = 0; c < k_half; ++c) {
                uchar2 p = scalepal4_decode_pair(
                    row_nib[c],
                    pal16,
                    packed.row_esc_off.data(),
                    packed.esc_pairs.data(),
                    static_cast<uint32_t>(global_row),
                    static_cast<uint8_t>(c << 1));
                row_out[c << 1] = p.x;
                row_out[(c << 1) + 1u] = p.y;
            }
        }
    }
}

#ifdef __CUDACC__
inline void scalepal4_destroy(ScalePal4Gpu* p) {
    if (!p) return;
    if (p->d_pal) cudaFree(p->d_pal);
    if (p->d_nibbles) cudaFree(p->d_nibbles);
    if (p->d_nibbles_t) cudaFree(p->d_nibbles_t);
    if (p->d_row_esc_off) cudaFree(p->d_row_esc_off);
    if (p->d_esc_pairs) cudaFree(p->d_esc_pairs);
    *p = ScalePal4Gpu{};
}

// Pack raw host ue4m3 scales [num_experts, N, K_sc] and upload synchronously (zero UAF).
// When build_nibbles_t=true and (K_sc/2)%4==0, also builds & uploads transposed nibbles
// [num_experts][K_sc/8][N][4] (leaving d_nibbles untouched for legacy consumers).
// Returns 0 on success; non-zero error code on failure (cleaning up any partial allocations).
inline int scalepal4_pack_and_upload(
    const uint8_t* raw_scales_host,
    int num_experts,
    int N,
    int K_sc,
    ScalePal4Gpu* out,
    cudaStream_t stream = nullptr,
    bool build_nibbles_t = false
) {
    if (!out) return static_cast<int>(cudaErrorInvalidValue);
    *out = ScalePal4Gpu{};

    ScalePal4Host host;
    int rc = scalepal4_pack_host(raw_scales_host, num_experts, N, K_sc, &host);
    if (rc != 0) return rc;

    out->num_experts = num_experts;
    out->N = N;
    out->K_sc = K_sc;
    out->total_escapes = host.esc_pairs.size();

    cudaError_t err = cudaMalloc(&out->d_pal, host.pal.size() * sizeof(uint8_t));
    if (err != cudaSuccess) { scalepal4_destroy(out); return static_cast<int>(err); }
    err = cudaMalloc(&out->d_nibbles, host.nibbles.size() * sizeof(uint8_t));
    if (err != cudaSuccess) { scalepal4_destroy(out); return static_cast<int>(err); }
    err = cudaMalloc(&out->d_row_esc_off, host.row_esc_off.size() * sizeof(uint32_t));
    if (err != cudaSuccess) { scalepal4_destroy(out); return static_cast<int>(err); }
    if (!host.esc_pairs.empty()) {
        err = cudaMalloc(&out->d_esc_pairs, host.esc_pairs.size() * sizeof(uint16_t));
        if (err != cudaSuccess) { scalepal4_destroy(out); return static_cast<int>(err); }
    }

    err = cudaMemcpyAsync(
        out->d_pal, host.pal.data(), host.pal.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) { scalepal4_destroy(out); return static_cast<int>(err); }
    err = cudaMemcpyAsync(
        out->d_nibbles, host.nibbles.data(), host.nibbles.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) { scalepal4_destroy(out); return static_cast<int>(err); }
    if (build_nibbles_t) {
        const size_t k_half = static_cast<size_t>(K_sc) >> 1;
        if ((k_half & 3u) == 0u) {
            const size_t k_groups = k_half >> 2;
            const size_t n_exp = static_cast<size_t>(num_experts);
            const size_t n_rows = static_cast<size_t>(N);
            std::vector<uint8_t> nib_t(host.nibbles.size());
            for (size_t e = 0; e < n_exp; ++e) {
                for (size_t r = 0; r < n_rows; ++r) {
                    const size_t src_row = (e * n_rows + r) * k_half;
                    for (size_t c = 0; c < k_half; ++c) {
                        const size_t dst = ((e * k_groups + (c >> 2)) * n_rows + r) * 4u + (c & 3u);
                        nib_t[dst] = host.nibbles[src_row + c];
                    }
                }
            }
            err = cudaMalloc(&out->d_nibbles_t, nib_t.size() * sizeof(uint8_t));
            if (err != cudaSuccess) { scalepal4_destroy(out); return static_cast<int>(err); }
            err = cudaMemcpyAsync(
                out->d_nibbles_t, nib_t.data(), nib_t.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) { scalepal4_destroy(out); return static_cast<int>(err); }
            // Ensure host nib_t remains alive until copy finishes before returning (sync below).
            cudaError_t se = cudaStreamSynchronize(stream);
            if (se != cudaSuccess) { scalepal4_destroy(out); return static_cast<int>(se); }
        }
    }
    err = cudaMemcpyAsync(
        out->d_row_esc_off, host.row_esc_off.data(), host.row_esc_off.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) { scalepal4_destroy(out); return static_cast<int>(err); }
    if (!host.esc_pairs.empty()) {
        err = cudaMemcpyAsync(
            out->d_esc_pairs, host.esc_pairs.data(), host.esc_pairs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) { scalepal4_destroy(out); return static_cast<int>(err); }
    }

    // Synchronous completion guarantees host vectors can be freed safely on return (no UAF).
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) { scalepal4_destroy(out); return static_cast<int>(err); }
    return 0;
}
#endif // __CUDACC__

} // namespace inkling
