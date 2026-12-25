// Lossless 12-bit BF16 Codecs for NVIDIA GB10 (sm_121a) — R12
// Matches crates/inkling-core/src/pico12.rs & verification/smt/06_pico12_kv12s_lossless_roundtrip.smt2
// BIT-FOR-BIT (0-ULP lossless across all 65,536 BF16 bit patterns!):
//
//   1. PICO12 (dense attention weights: wq, wk, wv, wr, gate_attn, wo):
//      - Dense stream: 32-col padded [bf_low: padded B][hi4: padded/2 B] (~1.333x smaller DRAM!)
//      - 8-entry exponent LUT in lut[0..2]; sparse mode reserves code 0 for CSR outliers
//      - Exact inline restore when escape_markers != 0 -> BITWISE-IDENTICAL FMA order to BF16!
//
//   2. KV12S (global KV heads, 128 BF16 dims per head-token):
//      - Primary Head: 208 B (vs 256 B BF16 = -18.75% read DRAM on compressed path!)
//        bytes[0..128] = sm, bytes[128..192] = exp codes, bytes[192..207] = escaped exps, byte[207] = base (>=1) or 0 (raw)
//      - Spill: 52 B raw fallback (touched ONLY when byte[207] == 0!)
//      - Wrap-free decode invariant: exp = (c == 0) ? 0 : (c == 15) ? esc[rank++] : (uint8_t)(base - (c - 1))
#pragma once

#include "inkling_l2.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <array>
#include <numeric>
#include <vector>

namespace inkling {

// ---------------------------------------------------------------------------
// 1. PICO12 (Lossless 12-bit BF16 Weight Matrix Codec)
// ---------------------------------------------------------------------------
constexpr int PICO12_TILE = 32;
constexpr int PICO12_CHUNK = 8;

struct Pico12GpuView {
    uint8_t* dense;        // [rows * rbytes]
    uint32_t lut[4];       // first 2 words hold 8 x E[7:1]
    uint32_t* row_ptr;     // [rows + 1] if escapes
    uint32_t* entries;     // [nnz] compact (bits << 16) | col (all dense mats have cols <= 3072)
    int rows;
    int cols;
    int padded;
    int rbytes;
    int escapes;
};

__host__ __device__ __forceinline__ size_t pico12_padded_cols(int cols) {
    return ((size_t)cols + PICO12_TILE - 1) / PICO12_TILE * PICO12_TILE;
}

__host__ __device__ __forceinline__ size_t pico12_row_bytes(size_t padded) {
    return padded + padded / 2;
}

__host__ __device__ __forceinline__ uint32_t pico12_escape_markers(uint32_t codes) {
    return ~(codes | (codes >> 1) | (codes >> 2)) & 0x11111111u;
}

__host__ __device__ __forceinline__ uint8_t pico12_exp_hi(uint16_t bits) {
    return static_cast<uint8_t>((bits >> 8) & 0x7Fu);
}

// Host packer matching crates/inkling-core/src/pico12.rs::pack_pico12 bit-for-bit (compact cols <= 65536).
// R13-A GPU layout: contiguous 48-byte interleaved 32-weight tiles [32 B bf_low | 16 B hi4]
// so each warp streams ONE contiguous DRAM range per row instead of two split streams!
inline Pico12GpuView pico12_pack_and_upload(const void* bf16_host, int rows, int cols, cudaStream_t stream) {
    Pico12GpuView v{};
    if (!bf16_host || rows <= 0 || cols <= 0 || cols > 65536) return v;

    const uint16_t* src = static_cast<const uint16_t*>(bf16_host);
    const size_t total = (size_t)rows * cols;
    const size_t padded = pico12_padded_cols(cols);
    const size_t rbytes = pico12_row_bytes(padded);
    const size_t dense_bytes = (size_t)rows * rbytes;

    // 1. Histogram of 128 possible 7-bit upper exponent fields E[7:1]
    std::array<size_t, 128> counts{};
    for (size_t i = 0; i < total; ++i) counts[pico12_exp_hi(src[i])]++;
    size_t unique = 0;
    for (size_t n : counts) if (n != 0) unique++;
    bool escapes = (unique > 8);

    std::array<int, 128> order;
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin() + 1, order.end(), [&](int a, int b) {
        return (counts[a] == counts[b]) ? (a < b) : (counts[a] > counts[b]);
    });
    int start = (!escapes && unique == 8 && counts[0] == 0) ? 1 : 0;

    uint32_t lut[4] = {0u, 0u, 0u, 0u};
    uint8_t exp_to_code[128] = {};
    int first_code = escapes ? 1 : 0;
    for (int code = first_code; code < 8; ++code) {
        int e = order[start + code];
        exp_to_code[e] = static_cast<uint8_t>(code);
        lut[code / 4] |= static_cast<uint32_t>(e) << (8 * (code % 4));
    }

    uint8_t high_to_nibble[256];
    for (int e = 0; e < 128; ++e) {
        uint8_t c = exp_to_code[e];
        high_to_nibble[e] = c;
        high_to_nibble[e + 128] = (escapes && c == 0) ? uint8_t(0) : uint8_t(c | 0x8u);
    }

    size_t nnz = 0;
    if (escapes) {
        for (int e = 0; e < 128; ++e) {
            if (exp_to_code[e] == 0) nnz += counts[e];
        }
    }

    std::vector<uint8_t> dense(dense_bytes, 0);
    std::vector<uint32_t> row_ptr(escapes ? (size_t)rows + 1 : 0, 0);
    std::vector<uint32_t> entries;
    if (escapes) entries.reserve(nnz);

    for (int r = 0; r < rows; ++r) {
        if (escapes) row_ptr[r] = static_cast<uint32_t>(entries.size());
        const uint16_t* in_row = src + (size_t)r * cols;
        uint8_t* row_base = dense.data() + (size_t)r * rbytes;
        for (int c = 0; c < cols; ++c) {
            uint16_t bits = in_row[c];
            uint8_t nib = high_to_nibble[bits >> 8];
            int tile = c >> 5;
            int off = c & 31;
            uint8_t* tile_base = row_base + (size_t)tile * 48;
            if (escapes && nib == 0) {
                tile_base[off] = 0;
                entries.push_back((static_cast<uint32_t>(bits) << 16) | static_cast<uint32_t>(c));
            } else {
                tile_base[off] = static_cast<uint8_t>(bits & 0xFFu);
                tile_base[32 + (off >> 1)] |= static_cast<uint8_t>(nib << (4 * (off & 1)));
            }
        }
    }
    if (escapes) row_ptr[rows] = static_cast<uint32_t>(entries.size());

    v.rows = rows;
    v.cols = cols;
    v.padded = static_cast<int>(padded);
    v.rbytes = static_cast<int>(rbytes);
    v.escapes = escapes ? 1 : 0;
    memcpy(v.lut, lut, sizeof(lut));

    cudaMalloc(&v.dense, dense_bytes);
    cudaMemcpy(v.dense, dense.data(), dense_bytes, cudaMemcpyHostToDevice);
    if (escapes) {
        cudaMalloc(&v.row_ptr, row_ptr.size() * sizeof(uint32_t));
        cudaMemcpy(v.row_ptr, row_ptr.data(), row_ptr.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
        if (!entries.empty()) {
            cudaMalloc(&v.entries, entries.size() * sizeof(uint32_t));
            cudaMemcpy(v.entries, entries.data(), entries.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
        }
    }
    (void)stream;
    return v;
}

struct Pico12Chunk {
    uint2 bf_low;
    uint32_t codes;
};

__device__ __forceinline__ Pico12Chunk pico12_load8_stream(
    const uint8_t* row, int /*padded*/, int col, uint64_t l2_pol
) {
    // Contiguous 48-byte interleaved 32-weight tile: [32 B bf_low | 16 B hi4]
    const uint8_t* tile = row + ((col >> 5) * 48);
    int off = col & 31;
    Pico12Chunk ch;
    ch.bf_low = ld_stream_evict_first_u2(tile + off, l2_pol);
    ch.codes = ld_stream_evict_first_u32(tile + 32 + (off >> 1), l2_pol);
    return ch;
}

__device__ __forceinline__ uint2 pico12_decode4(
    uint32_t lut0, uint32_t lut1, uint32_t bf_low, uint32_t hi4
) {
    uint32_t exponent = __byte_perm(lut0, lut1, hi4 & 0x7777u);
    uint32_t sign;
    asm("prmt.b32 %0, 0, -1, %1;" : "=r"(sign) : "r"(hi4 >> 1));
    uint32_t bf_high = exponent | (sign & 0x80808080u);
    return make_uint2(__byte_perm(bf_low, bf_high, 0x5140), __byte_perm(bf_low, bf_high, 0x7362));
}

__device__ __forceinline__ uint4 pico12_decode8_exact(
    const Pico12Chunk& ch,
    uint32_t lut0, uint32_t lut1,
    int escapes,
    const uint32_t* row_ptr,
    const uint32_t* entries,
    int row, int col
) {
    uint2 lo = pico12_decode4(lut0, lut1, ch.bf_low.x, ch.codes);
    uint2 hi = pico12_decode4(lut0, lut1, ch.bf_low.y, ch.codes >> 16);
    uint4 out = make_uint4(lo.x, lo.y, hi.x, hi.y);
    if (!escapes) return out;

    uint32_t markers = pico12_escape_markers(ch.codes);
    if (!markers) return out;

    // Binary search CSR row for first entry >= col, then restore in exact column order
    uint32_t first = __ldg(row_ptr + row);
    uint32_t last = __ldg(row_ptr + row + 1);
    while (first < last) {
        uint32_t mid = first + ((last - first) >> 1);
        uint32_t entry_col = __ldg(entries + mid) & 0xFFFFu;
        if (entry_col < static_cast<uint32_t>(col)) first = mid + 1;
        else last = mid;
    }
    auto restore_pair = [&](uint32_t bits, uint32_t pm) {
        if (pm & 1u)  bits |= (__ldg(entries + first++) >> 16);
        if (pm & 16u) bits |= (__ldg(entries + first++) >> 16) << 16;
        return bits;
    };
    out.x = restore_pair(out.x, markers);
    out.y = restore_pair(out.y, markers >> 8);
    out.z = restore_pair(out.z, markers >> 16);
    out.w = restore_pair(out.w, markers >> 24);
    return out;
}

// ---------------------------------------------------------------------------
// 2. KV12S (Lossless 12-bit-core BF16 Global KV Head Codec)
// ---------------------------------------------------------------------------
constexpr int KV12S_DIMS = 128;
constexpr int KV12S_INLINE_ESCAPES = 15;

struct alignas(16) Kv12sHead {
    uint32_t words[52]; // 208 bytes
};

struct Kv12sSpill {
    uint32_t words[13]; // 52 bytes
};

static_assert(sizeof(Kv12sHead) == 208, "Kv12sHead must be exactly 208 bytes");
static_assert(sizeof(Kv12sSpill) == 52, "Kv12sSpill must be exactly 52 bytes");

__device__ __forceinline__ uint8_t kv12s_exponent(uint16_t bits) {
    return static_cast<uint8_t>((bits >> 7) & 0xFFu);
}

__device__ __forceinline__ uint8_t kv12s_sign_fraction(uint16_t bits) {
    return static_cast<uint8_t>(((bits >> 8) & 0x80u) | (bits & 0x7Fu));
}

__device__ __forceinline__ int kv12s_code(uint8_t exp, uint8_t base) {
    if (exp == 0) return 0;
    uint8_t diff = static_cast<uint8_t>(base - exp);
    return (diff < 14) ? (1 + static_cast<int>(diff)) : 15;
}

__device__ __forceinline__ uint16_t kv12s_restore(uint8_t sm, uint8_t exp) {
    return static_cast<uint16_t>(((sm & 0x80u) << 8) | (static_cast<uint16_t>(exp) << 7) | (sm & 0x7Fu));
}

__device__ __forceinline__ int kv12s_count_escapes(uint32_t codes) {
    uint32_t ones = (codes & (codes >> 1) & (codes >> 2) & (codes >> 3)) & 0x11111111u;
    return __popc(ones);
}

__device__ __forceinline__ uint32_t kv12s_ld_u32_stream(const uint32_t* p, uint64_t l2_pol) {
    return ld_stream_evict_first_u32(p, l2_pol);
}

__device__ __forceinline__ uint8_t kv12s_ld_u8(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return static_cast<uint8_t>(v);
#else
    return *p;
#endif
}

// Warp-cooperative packer: 1 warp (32 lanes), each lane supplies 4 consecutive BF16s in `bits` (2 u32 pairs).
// Uses a compact 1/32 spill pool: raw fallback stores the 24-bit pool slot index in words[51] low 24 bits
// while keeping byte[207] (bits 24..31) == 0 (exact raw sentinel matching budget.rs & Z3 theorem 06!).
__device__ __forceinline__ void kv12s_pack4_warp(
    uint2 bits,
    Kv12sHead& h,
    Kv12sSpill* spill_pool,
    int32_t* spill_cnt,
    int32_t* spill_overflow,
    int max_spill_slots
) {
    constexpr unsigned mask = 0xFFFFFFFFu;
    int lane = threadIdx.x & 31;
    uint16_t val[4] = {
        static_cast<uint16_t>(bits.x & 0xFFFFu),
        static_cast<uint16_t>(bits.x >> 16),
        static_cast<uint16_t>(bits.y & 0xFFFFu),
        static_cast<uint16_t>(bits.y >> 16)
    };
    int local_max = 1;
    #pragma unroll
    for (int j = 0; j < 4; ++j) local_max = max(local_max, static_cast<int>(kv12s_exponent(val[j])));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint8_t base = static_cast<uint8_t>(__reduce_max_sync(mask, local_max));
#else
    int bm = local_max;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) bm = max(bm, __shfl_xor_sync(mask, bm, off));
    uint8_t base = static_cast<uint8_t>(bm);
#endif
    int n_esc = 0;
    uint32_t sm = 0u, nibbles = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = kv12s_code(kv12s_exponent(val[j]), base);
        n_esc += (c == 15) ? 1 : 0;
        sm |= static_cast<uint32_t>(kv12s_sign_fraction(val[j])) << (8 * j);
        nibbles |= static_cast<uint32_t>(c) << (4 * j);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int total_esc = __reduce_add_sync(mask, n_esc);
#else
    int total_esc = n_esc;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) total_esc += __shfl_xor_sync(mask, total_esc, off);
#endif
    if (total_esc > KV12S_INLINE_ESCAPES) {
        uint32_t s = 0u;
        if (lane == 0) {
            int raw_idx = atomicAdd(spill_cnt, 1);
            if (raw_idx >= max_spill_slots) {
                if (spill_overflow) atomicOr(spill_overflow, 1);
                s = static_cast<uint32_t>(max_spill_slots - 1);
            } else {
                s = static_cast<uint32_t>(raw_idx);
            }
        }
        s = __shfl_sync(mask, s, 0) & 0x00FFFFFFu;
        Kv12sSpill& sp = spill_pool[s];
        int p = 2 * lane;
        if (p < 51) h.words[p] = bits.x; else sp.words[p - 51] = bits.x;
        if (p + 1 < 51) h.words[p + 1] = bits.y; else sp.words[p + 1 - 51] = bits.y;
        // Store 24-bit pool index in low bytes [204..206]; byte[207] remains 0 (raw sentinel)!
        if (lane == 0) h.words[51] = s;
        return;
    }
    h.words[lane] = sm;
    uint32_t other = __shfl_xor_sync(mask, nibbles, 1);
    if ((lane & 1) == 0) h.words[32 + (lane >> 1)] = nibbles | (other << 16);
    uint8_t* bytes = reinterpret_cast<uint8_t*>(&h);
    if (lane == 15) bytes[207] = base;
    if (lane >= total_esc && lane < KV12S_INLINE_ESCAPES) bytes[192 + lane] = 0u;
    if (total_esc > 0) {
        int prefix = n_esc;
        #pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
            int left = __shfl_up_sync(mask, prefix, delta);
            if (lane >= delta) prefix += left;
        }
        int rank = prefix - n_esc;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (((nibbles >> (4 * j)) & 0xFu) == 15u) {
                bytes[192 + rank++] = kv12s_exponent(val[j]);
            }
        }
    }
}

// Warp-free 8-channel streaming decode (`chunk in 0..16`) returning 4 packed BF16 pairs (uint4).
// Uses wrap-free formula `base - (c - 1)` to stay exact even when base == 255 (Inf/NaN).
__device__ __forceinline__ uint4 kv12s_load8_stream(
    const Kv12sHead* head_cache,
    const Kv12sSpill* spill_pool,
    size_t head_idx,
    int chunk,
    uint64_t l2_pol
) {
    const Kv12sHead& h = head_cache[head_idx];
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&h);
    uint32_t w51 = kv12s_ld_u32_stream(&h.words[51], l2_pol);
    uint8_t base = static_cast<uint8_t>(w51 >> 24);
    if (base == 0) {
        const Kv12sSpill& s = spill_pool[w51 & 0x00FFFFFFu];
        uint32_t out[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int p = chunk * 4 + j;
            out[j] = (p < 51) ? kv12s_ld_u32_stream(&h.words[p], l2_pol)
                              : kv12s_ld_u32_stream(&s.words[p - 51], l2_pol);
        }
        return make_uint4(out[0], out[1], out[2], out[3]);
    }
    uint32_t codes = kv12s_ld_u32_stream(h.words + 32 + chunk, l2_pol);
    int rank = 0;
    if (kv12s_count_escapes(codes) != 0) {
        for (int c = 0; c < chunk; ++c) {
            rank += kv12s_count_escapes(kv12s_ld_u32_stream(h.words + 32 + c, l2_pol));
        }
    }
    uint2 sm_words = ld_stream_evict_first_u2(h.words + 2 * chunk, l2_pol);
    uint32_t out[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t sm_pair = ((p < 2) ? sm_words.x : sm_words.y) >> (16 * (p & 1));
        uint32_t pair = 0u;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint8_t c = static_cast<uint8_t>((codes >> (8 * p + 4 * j)) & 0xFu);
            uint8_t exp = (c == 15) ? kv12s_ld_u8(bytes + 192 + rank++)
                        : (c == 0)  ? uint8_t(0)
                        : static_cast<uint8_t>(base - (c - 1));
            uint8_t sm = static_cast<uint8_t>((sm_pair >> (8 * j)) & 0xFFu);
            pair |= static_cast<uint32_t>(kv12s_restore(sm, exp)) << (16 * j);
        }
        out[p] = pair;
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

} // namespace inkling
