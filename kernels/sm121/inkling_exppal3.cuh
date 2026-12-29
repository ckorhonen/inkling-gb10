// ExpPal3: 0-ULP Bit-Exact Lossless MXFP8 (`F8_E4M3`) Exponent-Palette Codec for SM121 (GB10)
//
// Each E4M3 weight byte is split losslessly into:
//   - sm4 (4 bits)  : (sign << 3) | mantissa  (bits {7, 2, 1, 0})
//   - exp (4 bits)  : raw exponent (bits {6, 5, 4, 3})
//
// Format per matrix [num_experts, N, K] (K multiple of 16, K <= 4096: 2304 for W13, 1152 for W2):
//   - pal[num_experts * 8]                : Top-7 most frequent 4-bit exponents per expert,
//                                           PRE-SHIFTED left by 3 (`raw_exp << 3`), pal[7] = 0.
//   - sm4[num_experts * N * (K / 16)]     : uint64_t packing 16x 4-bit (sign|mant) nibbles.
//   - exp3[num_experts * N * (K / 16) * 3]: uint16_t[3] (6 bytes) packing 16x 3-bit palette codes;
//                                           code 7 = cold escape.
//   - row_esc_off[num_experts * N + 1]    : monotonic global escape offsets per row.
//   - esc_pairs[total_escapes]            : uint16_t = (col & 0x0FFFu) | (raw_exp << 12), sorted by col.
//
// Hot-path property (layers 20..23: top-7 covers ~97.84% of weights):
//   - Single 4-op SWAR check tests all 16 3-bit codes for `== 7` simultaneously:
//       (e48 & (e48 >> 1) & (e48 >> 2) & 0x0000249249249249ULL) != 0
//   - `row_esc_off` and `esc_pairs` are touched ONLY inside the cold escape branch!
//   - Reconstructs bit-identical `F8_E4M3` bytes (0-ULP exact for all 256 byte values 0x00..0xFF).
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
#include <cuda_fp8.h>
#define EXPPAL3_HD __host__ __device__
#define EXPPAL3_FORCEINLINE __forceinline__
#else
#define EXPPAL3_HD
#define EXPPAL3_FORCEINLINE inline
#endif

namespace inkling {

constexpr int EXPPAL3_PALETTE_ENTRIES = 7;
constexpr int EXPPAL3_PALETTE_STRIDE = 8;
constexpr uint8_t EXPPAL3_ESCAPE_CODE = 7u;
constexpr int EXPPAL3_MAX_K = 4096;
constexpr uint64_t EXPPAL3_ALL7_MASK = 0x0000249249249249ULL; // sum_{i=0..15} 2^(3*i), *7 = 0xFFFFFFFFFFFF

struct ExpPal3Host {
    std::vector<uint8_t> pal;          // [num_experts * 8], pre-shifted (raw_exp << 3)
    std::vector<uint64_t> sm4;         // [num_experts * N * (K / 16)]
    std::vector<uint16_t> exp3;        // [num_experts * N * (K / 16) * 3]
    std::vector<uint32_t> row_esc_off; // [num_experts * N + 1]
    std::vector<uint16_t> esc_pairs;   // [total_escapes]
    int num_experts = 0;
    int N = 0;
    int K = 0;
};

struct ExpPal3Gpu {
    uint8_t* d_pal = nullptr;
    uint64_t* d_sm4 = nullptr;
    uint16_t* d_exp3 = nullptr;
    uint32_t* d_row_esc_off = nullptr;
    uint16_t* d_esc_pairs = nullptr;
    int num_experts = 0;
    int N = 0;
    int K = 0;
    size_t total_escapes = 0;
    bool valid = false;
};

// Host packer for [num_experts, N, K] raw F8_E4M3 bytes.
// Returns 0 on success, non-zero on invalid args / overflow.
inline int exppal3_pack_host(
    const uint8_t* raw_fp8_host,
    int num_experts,
    int N,
    int K,
    ExpPal3Host* out
) {
    if (!raw_fp8_host || !out) return -1;
    if (num_experts <= 0 || N <= 0 || K <= 0 || (K & 15) != 0 || K > EXPPAL3_MAX_K) {
        return -2;
    }

    const size_t n_exp = static_cast<size_t>(num_experts);
    const size_t n_rows = static_cast<size_t>(N);
    const size_t k_cols = static_cast<size_t>(K);
    const size_t k_blk16 = k_cols >> 4;
    const size_t u32_max = static_cast<size_t>(std::numeric_limits<uint32_t>::max());

    if (n_exp > (u32_max - 1u) / n_rows) return -3;
    const size_t total_rows = n_exp * n_rows;
    const size_t total_blk16 = total_rows * k_blk16;
    const size_t expert_elems = n_rows * k_cols;

    out->pal.assign(n_exp * EXPPAL3_PALETTE_STRIDE, 0u);
    out->sm4.assign(total_blk16, 0ULL);
    out->exp3.assign(total_blk16 * 3u, 0u);
    out->row_esc_off.clear();
    out->row_esc_off.reserve(total_rows + 1u);
    out->esc_pairs.clear();
    out->num_experts = num_experts;
    out->N = N;
    out->K = K;

    std::array<int, 16> order;
    for (size_t e = 0; e < n_exp; ++e) {
        const uint8_t* exp_src = raw_fp8_host + e * expert_elems;
        std::array<size_t, 16> counts{};
        for (size_t i = 0; i < expert_elems; ++i) {
            counts[(exp_src[i] >> 3) & 0xFu]++;
        }

        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return (counts[a] == counts[b]) ? (a < b) : (counts[a] > counts[b]);
        });

        std::array<uint8_t, 16> exp_to_code;
        exp_to_code.fill(EXPPAL3_ESCAPE_CODE);
        uint8_t* pal_dst = out->pal.data() + e * EXPPAL3_PALETTE_STRIDE;
        for (int code = 0; code < EXPPAL3_PALETTE_ENTRIES; ++code) {
            int val = order[static_cast<size_t>(code)];
            if (counts[static_cast<size_t>(val)] == 0) break;
            pal_dst[code] = static_cast<uint8_t>(val << 3);
            exp_to_code[static_cast<size_t>(val)] = static_cast<uint8_t>(code);
        }
        pal_dst[EXPPAL3_ESCAPE_CODE] = 0u;

        for (size_t r = 0; r < n_rows; ++r) {
            if (out->esc_pairs.size() > u32_max) return -4;
            out->row_esc_off.push_back(static_cast<uint32_t>(out->esc_pairs.size()));

            const uint8_t* row_src = exp_src + r * k_cols;
            const size_t global_row = e * n_rows + r;
            const size_t row_blk_base = global_row * k_blk16;

            for (size_t b = 0; b < k_blk16; ++b) {
                uint64_t sm4 = 0ULL;
                uint64_t e48 = 0ULL;
                size_t col_base = b << 4;
                for (int i = 0; i < 16; ++i) {
                    uint8_t raw = row_src[col_base + static_cast<size_t>(i)];
                    uint8_t sm = static_cast<uint8_t>(((raw >> 4) & 0x8u) | (raw & 0x7u));
                    uint8_t raw_exp = static_cast<uint8_t>((raw >> 3) & 0xFu);
                    uint8_t code = exp_to_code[raw_exp];
                    sm4 |= static_cast<uint64_t>(sm) << (4 * i);
                    e48 |= static_cast<uint64_t>(code) << (3 * i);
                    if (code == EXPPAL3_ESCAPE_CODE) {
                        uint16_t col = static_cast<uint16_t>(col_base + static_cast<size_t>(i));
                        out->esc_pairs.push_back(
                            static_cast<uint16_t>((col & 0x0FFFu) | (static_cast<uint16_t>(raw_exp) << 12)));
                    }
                }
                size_t blk_idx = row_blk_base + b;
                out->sm4[blk_idx] = sm4;
                out->exp3[blk_idx * 3u + 0u] = static_cast<uint16_t>(e48 & 0xFFFFULL);
                out->exp3[blk_idx * 3u + 1u] = static_cast<uint16_t>((e48 >> 16) & 0xFFFFULL);
                out->exp3[blk_idx * 3u + 2u] = static_cast<uint16_t>((e48 >> 32) & 0xFFFFULL);
            }
        }
    }

    if (out->esc_pairs.size() > u32_max) return -4;
    out->row_esc_off.push_back(static_cast<uint32_t>(out->esc_pairs.size()));
    return 0;
}

EXPPAL3_HD EXPPAL3_FORCEINLINE uint8_t exppal3_find_esc_shifted(
    const uint16_t* __restrict__ esc_pairs,
    uint32_t beg,
    uint32_t end,
    uint16_t col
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
        uint16_t c = static_cast<uint16_t>(pair & 0x0FFFu);
        if (c < col) {
            lo = mid + 1u;
        } else if (c > col) {
            hi = mid;
        } else {
            return static_cast<uint8_t>((pair >> 12) << 3);
        }
    }
    return 0u;
}

// Reconstruct 16 exact F8_E4M3 bytes packed into 4 uint32_t words (byte layout identical to uint4).
// `s_pal` holds 8 bytes where s_pal[c] = raw_exp << 3 for c in 0..6.
EXPPAL3_HD EXPPAL3_FORCEINLINE void exppal3_decode_blk16(
    uint64_t sm4,
    uint16_t e0,
    uint16_t e1,
    uint16_t e2,
    const uint8_t* __restrict__ s_pal,
    const uint32_t* __restrict__ row_esc_off,
    const uint16_t* __restrict__ esc_pairs,
    uint32_t row,
    uint16_t col_base,
    uint32_t (&out_w)[4]
) {
    uint64_t e48 = static_cast<uint64_t>(e0)
                 | (static_cast<uint64_t>(e1) << 16)
                 | (static_cast<uint64_t>(e2) << 32);
    uint64_t esc_mask = e48 & (e48 >> 1) & (e48 >> 2) & EXPPAL3_ALL7_MASK;

    uint32_t beg = 0u, end = 0u;
#if defined(__GNUC__) || defined(__clang__)
    bool has_esc = __builtin_expect(esc_mask != 0ULL, 0);
#else
    bool has_esc = (esc_mask != 0ULL);
#endif
    if (has_esc) {
#ifdef __CUDA_ARCH__
        beg = __ldg(row_esc_off + row);
        end = __ldg(row_esc_off + row + 1u);
#else
        beg = row_esc_off[row];
        end = row_esc_off[row + 1u];
#endif
    }

    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t packed = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int i = w * 4 + j;
            uint32_t sm = static_cast<uint32_t>((sm4 >> (4 * i)) & 0xFULL);
            uint32_t code = static_cast<uint32_t>((e48 >> (3 * i)) & 0x7ULL);
            uint8_t exp_sh = s_pal[code];
            if (has_esc && code == EXPPAL3_ESCAPE_CODE) {
                exp_sh = exppal3_find_esc_shifted(
                    esc_pairs, beg, end, static_cast<uint16_t>(col_base + i));
            }
            uint32_t b = ((sm & 0x8u) << 4) | static_cast<uint32_t>(exp_sh) | (sm & 0x7u);
            packed |= b << (8 * j);
        }
        out_w[w] = packed;
    }
}

// Host 0-ULP round-trip verifier. Returns 0 on exact byte-for-byte match.
inline int exppal3_verify_roundtrip_host(const uint8_t* raw_fp8_host, const ExpPal3Host& pk) {
    if (!raw_fp8_host) return -1;
    const size_t n_exp = static_cast<size_t>(pk.num_experts);
    const size_t n_rows = static_cast<size_t>(pk.N);
    const size_t k_cols = static_cast<size_t>(pk.K);
    const size_t k_blk16 = k_cols >> 4;
    for (size_t e = 0; e < n_exp; ++e) {
        const uint8_t* pal = pk.pal.data() + e * EXPPAL3_PALETTE_STRIDE;
        for (size_t r = 0; r < n_rows; ++r) {
            size_t row = e * n_rows + r;
            for (size_t b = 0; b < k_blk16; ++b) {
                size_t blk_idx = row * k_blk16 + b;
                uint32_t out_w[4];
                exppal3_decode_blk16(
                    pk.sm4[blk_idx],
                    pk.exp3[blk_idx * 3u + 0u],
                    pk.exp3[blk_idx * 3u + 1u],
                    pk.exp3[blk_idx * 3u + 2u],
                    pal,
                    pk.row_esc_off.data(),
                    pk.esc_pairs.empty() ? nullptr : pk.esc_pairs.data(),
                    static_cast<uint32_t>(row),
                    static_cast<uint16_t>(b << 4),
                    out_w);
                const uint8_t* rec = reinterpret_cast<const uint8_t*>(out_w);
                const uint8_t* orig = raw_fp8_host + row * k_cols + (b << 4);
                for (int i = 0; i < 16; ++i) {
                    if (rec[i] != orig[i]) return -10;
                }
            }
        }
    }
    return 0;
}

#ifdef __CUDACC__
inline void exppal3_destroy(ExpPal3Gpu* gpu) {
    if (!gpu) return;
    if (gpu->d_pal) cudaFree(gpu->d_pal);
    if (gpu->d_sm4) cudaFree(gpu->d_sm4);
    if (gpu->d_exp3) cudaFree(gpu->d_exp3);
    if (gpu->d_row_esc_off) cudaFree(gpu->d_row_esc_off);
    if (gpu->d_esc_pairs) cudaFree(gpu->d_esc_pairs);
    *gpu = ExpPal3Gpu{};
}

inline int exppal3_pack_and_upload(
    const uint8_t* raw_fp8_host,
    int num_experts,
    int N,
    int K,
    ExpPal3Gpu* out_gpu,
    cudaStream_t stream
) {
    if (!raw_fp8_host || !out_gpu) return -1;
    *out_gpu = ExpPal3Gpu{};
    ExpPal3Host host;
    int rc = exppal3_pack_host(raw_fp8_host, num_experts, N, K, &host);
    if (rc != 0) return rc;
    rc = exppal3_verify_roundtrip_host(raw_fp8_host, host);
    if (rc != 0) return rc;

    size_t pal_b = host.pal.size() * sizeof(uint8_t);
    size_t sm4_b = host.sm4.size() * sizeof(uint64_t);
    size_t exp3_b = host.exp3.size() * sizeof(uint16_t);
    size_t off_b = host.row_esc_off.size() * sizeof(uint32_t);
    size_t esc_b = host.esc_pairs.size() * sizeof(uint16_t);

    if (cudaMalloc(&out_gpu->d_pal, pal_b) != cudaSuccess ||
        cudaMalloc(&out_gpu->d_sm4, sm4_b) != cudaSuccess ||
        cudaMalloc(&out_gpu->d_exp3, exp3_b) != cudaSuccess ||
        cudaMalloc(&out_gpu->d_row_esc_off, off_b) != cudaSuccess) {
        exppal3_destroy(out_gpu);
        return -5;
    }
    if (esc_b > 0 && cudaMalloc(&out_gpu->d_esc_pairs, esc_b) != cudaSuccess) {
        exppal3_destroy(out_gpu);
        return -5;
    }

    if (cudaMemcpyAsync(out_gpu->d_pal, host.pal.data(), pal_b, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(out_gpu->d_sm4, host.sm4.data(), sm4_b, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(out_gpu->d_exp3, host.exp3.data(), exp3_b, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(out_gpu->d_row_esc_off, host.row_esc_off.data(), off_b, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        (esc_b > 0 && cudaMemcpyAsync(out_gpu->d_esc_pairs, host.esc_pairs.data(), esc_b, cudaMemcpyHostToDevice, stream) != cudaSuccess)) {
        exppal3_destroy(out_gpu);
        return -6;
    }
    out_gpu->num_experts = num_experts;
    out_gpu->N = N;
    out_gpu->K = K;
    out_gpu->total_escapes = host.esc_pairs.size();
    out_gpu->valid = true;
    return 0;
}
#endif

} // namespace inkling
