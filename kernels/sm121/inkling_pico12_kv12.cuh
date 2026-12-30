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
    uint2* frag_low;       // [(rows/8) * (cols/32) * 32] MMA-B 8-byte low mantissas (256 B/tile!)
    uint32_t* frag_hi4;    // [(rows/8) * (cols/32) * 32] MMA-B 8-nibble exp/sign (128 B/tile!)
    uint32_t lut[4];       // first 2 words hold 8 x E[7:1]
    uint32_t* tile_ptr;    // [(rows/8) * (cols/32) + 1] if escapes
    uint32_t* entries;     // [nnz] compact (bits << 16) | (lane << 3) | q_idx
    int rows;
    int cols;
    int n_tiles;           // rows / 8
    int k_tiles32;         // cols / 32
    int escapes;
};

__host__ __device__ __forceinline__ uint32_t pico12_escape_markers(uint32_t codes) {
    return ~(codes | (codes >> 1) | (codes >> 2)) & 0x11111111u;
}

__host__ __device__ __forceinline__ uint8_t pico12_exp_hi(uint16_t bits) {
    return static_cast<uint8_t>((bits >> 8) & 0x7Fu);
}

// Host packer (R20.7b): packs directly into 8x32 split-K MMA-B fragment tiles
// using contiguous per-lane K-order (lane l: g=l>>2, t=l&3 owns columns kt32*32 + 8*t + 0..7).
// Activations A load in the exact same single uint4 per lane -> zero SMEM staging, 100% coalesced!
// 100% 0-ULP bit-exact across all 65,536 BF16 bit patterns!
inline Pico12GpuView pico12_pack_and_upload(const void* bf16_host, int rows, int cols, cudaStream_t stream) {
    Pico12GpuView v{};
    if (!bf16_host || rows <= 0 || cols <= 0 || (rows % 8) != 0 || (cols % 32) != 0) return v;

    const uint16_t* src = static_cast<const uint16_t*>(bf16_host);
    const size_t total = (size_t)rows * cols;
    const int n_tiles = rows / 8;
    const int k_tiles32 = cols / 32;
    const size_t num_tiles = (size_t)n_tiles * k_tiles32;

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

    std::vector<uint2> frag_low(num_tiles * 32, make_uint2(0u, 0u));
    std::vector<uint32_t> frag_hi4(num_tiles * 32, 0u);
    std::vector<uint32_t> tile_ptr(escapes ? (num_tiles + 1) : 0, 0u);
    std::vector<uint32_t> entries;
    if (escapes) entries.reserve(nnz);

    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int kt = 0; kt < k_tiles32; ++kt) {
            size_t t_idx = (size_t)nt * k_tiles32 + kt;
            if (escapes) tile_ptr[t_idx] = static_cast<uint32_t>(entries.size());
            size_t base_out = t_idx * 32;
            for (int l = 0; l < 32; ++l) {
                int g = l >> 2;
                int t = l & 3;
                int r = nt * 8 + g;
                int c0 = kt * 32 + 8 * t;
                uint32_t lo0 = 0u, lo1 = 0u, hi = 0u;
                for (int q = 0; q < 8; ++q) {
                    uint16_t bits = src[(size_t)r * cols + c0 + q];
                    uint8_t nib = high_to_nibble[bits >> 8];
                    if (escapes && nib == 0) {
                        entries.push_back((static_cast<uint32_t>(bits) << 16) | static_cast<uint32_t>((l << 3) | q));
                    } else {
                        if (q < 4) lo0 |= static_cast<uint32_t>(bits & 0xFFu) << (8 * q);
                        else       lo1 |= static_cast<uint32_t>(bits & 0xFFu) << (8 * (q - 4));
                        hi |= static_cast<uint32_t>(nib) << (4 * q);
                    }
                }
                frag_low[base_out + l] = make_uint2(lo0, lo1);
                frag_hi4[base_out + l] = hi;
            }
        }
    }
    if (escapes) tile_ptr[num_tiles] = static_cast<uint32_t>(entries.size());

    v.rows = rows;
    v.cols = cols;
    v.n_tiles = n_tiles;
    v.k_tiles32 = k_tiles32;
    v.escapes = escapes ? 1 : 0;
    memcpy(v.lut, lut, sizeof(lut));

    cudaMalloc(&v.frag_low, frag_low.size() * sizeof(uint2));
    cudaMemcpy(v.frag_low, frag_low.data(), frag_low.size() * sizeof(uint2), cudaMemcpyHostToDevice);
    cudaMalloc(&v.frag_hi4, frag_hi4.size() * sizeof(uint32_t));
    cudaMemcpy(v.frag_hi4, frag_hi4.data(), frag_hi4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    if (escapes) {
        cudaMalloc(&v.tile_ptr, tile_ptr.size() * sizeof(uint32_t));
        cudaMemcpy(v.tile_ptr, tile_ptr.data(), tile_ptr.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
        if (!entries.empty()) {
            cudaMalloc(&v.entries, entries.size() * sizeof(uint32_t));
            cudaMemcpy(v.entries, entries.data(), entries.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
        }
    }
    (void)stream;
    return v;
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

__device__ __forceinline__ uint4 pico12_decode_frag_b8_exact(
    uint2 bf_low,
    uint32_t hi4,
    uint32_t lut0,
    uint32_t lut1,
    int escapes,
    const uint32_t* tile_ptr,
    const uint32_t* entries,
    size_t tile_idx,
    int lane
) {
    uint2 out0 = pico12_decode4(lut0, lut1, bf_low.x, hi4 & 0xFFFFu);
    uint2 out1 = pico12_decode4(lut0, lut1, bf_low.y, hi4 >> 16);
    if (!escapes) return make_uint4(out0.x, out0.y, out1.x, out1.y);
    uint32_t markers = ~(hi4 | (hi4 >> 1) | (hi4 >> 2)) & 0x11111111u;
    if (!markers) return make_uint4(out0.x, out0.y, out1.x, out1.y);

    uint32_t beg = __ldg(tile_ptr + tile_idx);
    uint32_t end = __ldg(tile_ptr + tile_idx + 1);
    uint32_t lane_key = static_cast<uint32_t>(lane << 3);
    for (uint32_t i = beg; i < end; ++i) {
        uint32_t e = __ldg(entries + i);
        uint32_t tag = e & 0xFFu;
        if ((tag & ~7u) == lane_key) {
            uint32_t bits = e >> 16;
            uint32_t q = tag & 7u;
            if (q == 0u) out0.x |= bits;
            else if (q == 1u) out0.x |= (bits << 16);
            else if (q == 2u) out0.y |= bits;
            else if (q == 3u) out0.y |= (bits << 16);
            else if (q == 4u) out1.x |= bits;
            else if (q == 5u) out1.x |= (bits << 16);
            else if (q == 6u) out1.y |= bits;
            else out1.y |= (bits << 16);
        }
    }
    return make_uint4(out0.x, out0.y, out1.x, out1.y);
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

__device__ __forceinline__ uint32_t kv12s_escape_mask(uint32_t codes) {
    return (codes & (codes >> 1) & (codes >> 2) & (codes >> 3)) & 0x11111111u;
}

__device__ __forceinline__ int kv12s_count_escapes(uint32_t codes) {
    return __popc(kv12s_escape_mask(codes));
}

// Counts all 32 nibble escapes across 4 contiguous codes words in ONE __popc!
__device__ __forceinline__ int kv12s_count_escapes_u4(uint4 v) {
    uint32_t m0 = kv12s_escape_mask(v.x);
    uint32_t m1 = kv12s_escape_mask(v.y);
    uint32_t m2 = kv12s_escape_mask(v.z);
    uint32_t m3 = kv12s_escape_mask(v.w);
    return __popc(m0 | (m1 << 1) | (m2 << 2) | (m3 << 3));
}

// Pure-register escape byte lookup (rank in 0..14) from preloaded h.words[48..51].
__device__ __forceinline__ uint8_t kv12s_get_escape_byte(uint4 esc_w, int rank) {
    uint32_t w = (rank < 8)
        ? ((rank < 4) ? esc_w.x : esc_w.y)
        : ((rank < 12) ? esc_w.z : esc_w.w);
    return static_cast<uint8_t>((w >> (8 * (rank & 3))) & 0xFFu);
}

// Bit-exact (0-ULP, Z3 Theorem #6) 8-BF16 decode from preloaded registers.
// Uses wrap-free formula `base - (c - 1)` to stay exact even when base == 255 (Inf/NaN).
__device__ __forceinline__ uint4 kv12s_decode8_from_regs(
    uint32_t codes,
    uint2 sm_words,
    uint8_t base,
    uint4 esc_w,
    int rank
) {
    uint32_t out[4];
    if (kv12s_escape_mask(codes) == 0u) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t sm_pair = ((p < 2) ? sm_words.x : sm_words.y) >> (16 * (p & 1));
            uint32_t pair = 0u;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint8_t c = static_cast<uint8_t>((codes >> (8 * p + 4 * j)) & 0xFu);
                uint8_t exp = (c == 0) ? uint8_t(0) : static_cast<uint8_t>(base - (c - 1));
                uint8_t sm = static_cast<uint8_t>((sm_pair >> (8 * j)) & 0xFFu);
                pair |= static_cast<uint32_t>(kv12s_restore(sm, exp)) << (16 * j);
            }
            out[p] = pair;
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t sm_pair = ((p < 2) ? sm_words.x : sm_words.y) >> (16 * (p & 1));
            uint32_t pair = 0u;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint8_t c = static_cast<uint8_t>((codes >> (8 * p + 4 * j)) & 0xFu);
                uint8_t exp = (c == 15) ? kv12s_get_escape_byte(esc_w, rank++)
                            : (c == 0)  ? uint8_t(0)
                            : static_cast<uint8_t>(base - (c - 1));
                uint8_t sm = static_cast<uint8_t>((sm_pair >> (8 * j)) & 0xFFu);
                pair |= static_cast<uint32_t>(kv12s_restore(sm, exp)) << (16 * j);
            }
            out[p] = pair;
        }
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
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
        if (max_spill_slots <= 1) {
            if (lane == 0 && spill_overflow) atomicOr(spill_overflow, 1);
            return;
        }
        uint32_t s = 0u;
        int overflow = 0;
        if (lane == 0) {
            int raw_idx = atomicAdd(spill_cnt, 1);
            int usable_slots = max_spill_slots - 1; // Reserve final slot strictly as overflow sink.
            if (raw_idx < 0 || raw_idx >= usable_slots) {
                overflow = 1;
                if (spill_overflow) atomicOr(spill_overflow, 1);
                s = static_cast<uint32_t>(usable_slots);
            } else {
                s = static_cast<uint32_t>(raw_idx);
            }
        }
        overflow = __shfl_sync(mask, overflow, 0);
        s = __shfl_sync(mask, s, 0) & 0x00FFFFFFu;
        if (overflow) {
            // Do NOT clobber accepted live spill slots [0 .. max_spill_slots - 2] and
            // do NOT race writing payload bytes into the shared final overflow sink slot.
            // Keep the reserved sink slot zero-initialized and record its index + sticky overflow flag.
            if (lane == 0) h.words[51] = s;
            return;
        }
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
// Eliminates O(16^2) serial `codes` re-scans & per-byte escape loads via 128-bit `uint4` loads
// of `h.words[48..51]` and at most 3 prior `uint4` codes groups (issued with ILP).
// Uses wrap-free formula `base - (c - 1)` to stay exact even when base == 255 (Inf/NaN).
__device__ __forceinline__ uint4 kv12s_load8_stream(
    const Kv12sHead* head_cache,
    const Kv12sSpill* spill_pool,
    size_t head_idx,
    int chunk,
    uint64_t l2_pol
) {
    const Kv12sHead& h = head_cache[head_idx];
    // Single 128-bit load brings in esc[0..14] AND base (byte[207]) / 24-bit raw spill slot (w51[23:0]).
    uint4 esc_w = ld_stream_evict_first_u4(h.words + 48, l2_pol);
    uint32_t w51 = esc_w.w;
    uint8_t base = static_cast<uint8_t>(w51 >> 24);
    if (base == 0) {
        const Kv12sSpill& s = spill_pool[w51 & 0x00FFFFFFu];
        int p0 = chunk * 4;
        if (p0 < 48) {
            return ld_stream_evict_first_u4(h.words + p0, l2_pol);
        }
        if (p0 == 48) {
            return make_uint4(esc_w.x, esc_w.y, esc_w.z, kv12s_ld_u32_stream(&s.words[0], l2_pol));
        }
        int sp0 = p0 - 51;
        return make_uint4(
            kv12s_ld_u32_stream(&s.words[sp0 + 0], l2_pol),
            kv12s_ld_u32_stream(&s.words[sp0 + 1], l2_pol),
            kv12s_ld_u32_stream(&s.words[sp0 + 2], l2_pol),
            kv12s_ld_u32_stream(&s.words[sp0 + 3], l2_pol));
    }
    int cgrp = chunk >> 2;  // 0..3 (which 16B codes uint4 contains this chunk)
    int clane = chunk & 3;  // 0..3 (word index inside that uint4)
    uint4 cur_c = ld_stream_evict_first_u4(h.words + 32 + (cgrp << 2), l2_pol);
    uint32_t codes = (clane < 2) ? ((clane == 0) ? cur_c.x : cur_c.y)
                                 : ((clane == 2) ? cur_c.z : cur_c.w);
    uint2 sm_words = ld_stream_evict_first_u2(h.words + 2 * chunk, l2_pol);
    int rank = 0;
    if (kv12s_escape_mask(codes) != 0u) {
        // Earlier words already in `cur_c` (0 extra DRAM loads!).
        if (clane > 0) rank += kv12s_count_escapes(cur_c.x);
        if (clane > 1) rank += kv12s_count_escapes(cur_c.y);
        if (clane > 2) rank += kv12s_count_escapes(cur_c.z);
        // Earlier 16B codes groups: at most 3 vectorized uint4 loads with ILP.
        if (cgrp == 1) {
            rank += kv12s_count_escapes_u4(ld_stream_evict_first_u4(h.words + 32, l2_pol));
        } else if (cgrp == 2) {
            uint4 prev0 = ld_stream_evict_first_u4(h.words + 32, l2_pol);
            uint4 prev1 = ld_stream_evict_first_u4(h.words + 36, l2_pol);
            rank += kv12s_count_escapes_u4(prev0) + kv12s_count_escapes_u4(prev1);
        } else if (cgrp == 3) {
            uint4 prev0 = ld_stream_evict_first_u4(h.words + 32, l2_pol);
            uint4 prev1 = ld_stream_evict_first_u4(h.words + 36, l2_pol);
            uint4 prev2 = ld_stream_evict_first_u4(h.words + 40, l2_pol);
            rank += kv12s_count_escapes_u4(prev0) + kv12s_count_escapes_u4(prev1) + kv12s_count_escapes_u4(prev2);
        }
    }
    return kv12s_decode8_from_regs(codes, sm_words, base, esc_w, rank);
}

// Split fetch/decode for register-level software pipelining in KV12S attention.
__device__ __forceinline__ uint4 kv12s_fetch_raw16(
    const Kv12sHead* head_cache,
    size_t head_idx,
    uint64_t l2_pol
) {
    const uint4* h4 = reinterpret_cast<const uint4*>(&head_cache[head_idx]);
    int lane16 = threadIdx.x & 15;
    if (lane16 < 13) {
        return ld_stream_evict_first_u4(h4 + lane16, l2_pol);
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ uint4 kv12s_decode_raw16(
    uint4 raw,
    const Kv12sSpill* spill_pool,
    uint64_t l2_pol
) {
    int lane16 = threadIdx.x & 15;
    unsigned mask16 = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    uint4 esc_w;
    esc_w.x = __shfl_sync(mask16, raw.x, 12, 16);
    esc_w.y = __shfl_sync(mask16, raw.y, 12, 16);
    esc_w.z = __shfl_sync(mask16, raw.z, 12, 16);
    esc_w.w = __shfl_sync(mask16, raw.w, 12, 16);

    uint8_t base = static_cast<uint8_t>(esc_w.w >> 24);
    if (base == 0) {
        const Kv12sSpill& s = spill_pool[esc_w.w & 0x00FFFFFFu];
        if (lane16 < 12) return raw;
        if (lane16 == 12) {
            return make_uint4(raw.x, raw.y, raw.z, kv12s_ld_u32_stream(&s.words[0], l2_pol));
        }
        int sp0 = lane16 * 4 - 51; // lane 13->1, 14->5, 15->9
        return make_uint4(
            kv12s_ld_u32_stream(&s.words[sp0 + 0], l2_pol),
            kv12s_ld_u32_stream(&s.words[sp0 + 1], l2_pol),
            kv12s_ld_u32_stream(&s.words[sp0 + 2], l2_pol),
            kv12s_ld_u32_stream(&s.words[sp0 + 3], l2_pol));
    }

    int sm_src = lane16 >> 1;
    uint32_t sx = __shfl_sync(mask16, raw.x, sm_src, 16);
    uint32_t sy = __shfl_sync(mask16, raw.y, sm_src, 16);
    uint32_t sz = __shfl_sync(mask16, raw.z, sm_src, 16);
    uint32_t sw = __shfl_sync(mask16, raw.w, sm_src, 16);
    uint2 sm_words = (lane16 & 1) ? make_uint2(sz, sw) : make_uint2(sx, sy);

    int c_src = 8 + (lane16 >> 2);
    uint32_t cx = __shfl_sync(mask16, raw.x, c_src, 16);
    uint32_t cy = __shfl_sync(mask16, raw.y, c_src, 16);
    uint32_t cz = __shfl_sync(mask16, raw.z, c_src, 16);
    uint32_t cw = __shfl_sync(mask16, raw.w, c_src, 16);
    int clane = lane16 & 3;
    uint32_t codes = (clane < 2) ? ((clane == 0) ? cx : cy) : ((clane == 2) ? cz : cw);

    // Exact escape rank across all 16 chunks in ONE 4-step subwarp-16 prefix sum.
    int n_esc = kv12s_count_escapes(codes);
    int rank = 0;
    if (__ballot_sync(mask16, n_esc != 0) != 0u) {
        int prefix = n_esc;
        #pragma unroll
        for (int delta = 1; delta < 16; delta <<= 1) {
            int left = __shfl_up_sync(mask16, prefix, delta, 16);
            if (lane16 >= delta) prefix += left;
        }
        rank = prefix - n_esc;
    }
    return kv12s_decode8_from_regs(codes, sm_words, base, esc_w, rank);
}

// 16-lane subwarp-cooperative streaming decode (ZERO re-loads of codes/esc, ZERO SMEM!).
// All 16 lanes in the calling half-warp (lanes 0..15 or 16..31) must call together;
// lane16 receives chunk `lane16` (8 BF16 elements = uint4) directly in registers.
__device__ __forceinline__ uint4 kv12s_load8_subwarp16_stream(
    const Kv12sHead* head_cache,
    const Kv12sSpill* spill_pool,
    size_t head_idx,
    uint64_t l2_pol
) {
    uint4 raw = kv12s_fetch_raw16(head_cache, head_idx, l2_pol);
    return kv12s_decode_raw16(raw, spill_pool, l2_pol);
}

// Warp-cooperative 208 B Kv12sHead decode into caller-provided `out_smem[16]` (256 B = 128 BF16).
// All 32 lanes of the warp must call together. Loads 13 x uint4 = 208 B ONCE using L2::evict_first,
// computes all 16 chunk escape ranks in ONE 4-step __shfl_up_sync prefix sum (ZERO re-loads of
// `codes`, zero per-byte escape loads), and preserves 100% 0-ULP bit-exact BF16 reconstruction
// matching Z3 Theorem #6 (`base - (c - 1)`, byte[207] == 0 raw sentinel, 24-bit pool slot index).
__device__ __forceinline__ void kv12s_decode_head_warp_smem(
    const Kv12sHead* head_cache,
    const Kv12sSpill* spill_pool,
    size_t head_idx,
    uint4 out_smem[16],
    uint64_t l2_pol
) {
    constexpr unsigned mask = 0xFFFFFFFFu;
    const Kv12sHead& h = head_cache[head_idx];
    const uint4* h4 = reinterpret_cast<const uint4*>(&h);
    int lane = threadIdx.x & 31;

    // Single coalesced wave: lanes 0..12 load ALL 13 x uint4 = 208 B of Kv12sHead ONCE.
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    if (lane < 13) {
        raw = ld_stream_evict_first_u4(h4 + lane, l2_pol);
    }

    uint4 esc_w;
    esc_w.x = __shfl_sync(mask, raw.x, 12);
    esc_w.y = __shfl_sync(mask, raw.y, 12);
    esc_w.z = __shfl_sync(mask, raw.z, 12);
    esc_w.w = __shfl_sync(mask, raw.w, 12);

    uint8_t base = static_cast<uint8_t>(esc_w.w >> 24);
    if (base == 0) {
        const Kv12sSpill& s = spill_pool[esc_w.w & 0x00FFFFFFu];
        if (lane < 12) {
            out_smem[lane] = raw;
        } else if (lane == 12) {
            out_smem[12] = make_uint4(raw.x, raw.y, raw.z, kv12s_ld_u32_stream(&s.words[0], l2_pol));
        } else if (lane < 16) {
            int sp0 = lane * 4 - 51; // lane 13->1, 14->5, 15->9
            out_smem[lane] = make_uint4(
                kv12s_ld_u32_stream(&s.words[sp0 + 0], l2_pol),
                kv12s_ld_u32_stream(&s.words[sp0 + 1], l2_pol),
                kv12s_ld_u32_stream(&s.words[sp0 + 2], l2_pol),
                kv12s_ld_u32_stream(&s.words[sp0 + 3], l2_pol));
        }
        return;
    }

    // Gather sm_words (lanes 0..7) and codes (lanes 8..11) from registers (ZERO re-loads!).
    int sm_src = (lane < 16) ? (lane >> 1) : 0;
    uint32_t sx = __shfl_sync(mask, raw.x, sm_src);
    uint32_t sy = __shfl_sync(mask, raw.y, sm_src);
    uint32_t sz = __shfl_sync(mask, raw.z, sm_src);
    uint32_t sw = __shfl_sync(mask, raw.w, sm_src);
    uint2 sm_words = (lane & 1) ? make_uint2(sz, sw) : make_uint2(sx, sy);

    int c_src = (lane < 16) ? (8 + (lane >> 2)) : 8;
    uint32_t cx = __shfl_sync(mask, raw.x, c_src);
    uint32_t cy = __shfl_sync(mask, raw.y, c_src);
    uint32_t cz = __shfl_sync(mask, raw.z, c_src);
    uint32_t cw = __shfl_sync(mask, raw.w, c_src);
    int clane = lane & 3;
    uint32_t codes = (clane < 2) ? ((clane == 0) ? cx : cy) : ((clane == 2) ? cz : cw);

    // Exact escape rank for all 16 chunks in ONE 4-step __shfl_up_sync prefix sum.
    int n_esc = (lane < 16) ? kv12s_count_escapes(codes) : 0;
    int rank = 0;
    if (__any_sync(mask, n_esc != 0)) {
        int prefix = n_esc;
        #pragma unroll
        for (int delta = 1; delta < 16; delta <<= 1) {
            int left = __shfl_up_sync(mask, prefix, delta);
            if (lane >= delta) prefix += left;
        }
        rank = prefix - n_esc;
    }

    if (lane < 16) {
        out_smem[lane] = kv12s_decode8_from_regs(codes, sm_words, base, esc_w, rank);
    }
}

} // namespace inkling
