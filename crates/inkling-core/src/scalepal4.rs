//! Lossless 4-bit palette-indexed NVFP4 block-16 `ue4m3` scale codec (`ScalePal4`).
//!
//! Empirically, across `Inkling-2-Mini`'s 20 NVFP4 MoE layers, the per-expert Top-15
//! `ue4m3` block-16 scale bytes cover **99.26%** of all scales. `ScalePal4` exploits this
//! with **0-ULP bit-exact lossless** compression (`~44.82%` DRAM/VRAM reduction):
//!
//! - `pal`: `[num_experts, 16]` bytes (16-byte aligned per expert). Slots `0..15` store the
//!   expert's 15 most frequent distinct `ue4m3` byte values (descending count, tie-break
//!   ascending byte value); slot `15` is always `0` (unused sentinel so unconditional
//!   palette indexing `pal[nibble]` is always in-bounds).
//! - `nibbles`: `[num_experts, N, K_sc / 2]` bytes (contiguous). Each byte packs two
//!   adjacent scale codes `(2*t, 2*t + 1)` as `lo | (hi << 4)`, where `lo, hi ∈ 0..=15`.
//!   Code `0..=14` indexes `pal[code]`; code `15` (`0xF`) denotes an escaped value.
//! - `row_esc_off`: `[num_experts * N + 1]` monotonically non-decreasing `u32` offsets
//!   across all global rows `r = e * N + row`. Escapes for row `r` occupy
//!   `esc_pairs[row_esc_off[r] .. row_esc_off[r + 1]]`.
//! - `esc_pairs`: `[total_escapes]` `u16` entries sorted ascending by `col_idx` within each
//!   row, packed as `(col_idx as u16) | ((raw_ue4m3 as u16) << 8)`.
//!
//! Formally proved bit-exact across all 256 byte values, all column indices `0..=255`,
//! and all 15-entry palettes in `verification/smt/07_scalepal4_lossless_roundtrip.smt2`
//! (Z3 `QF_BV`, `unsat` QED).

use thiserror::Error;

/// Number of palette entries per expert (codes `0..=14`).
pub const SCALEPAL4_PALETTE_ENTRIES: usize = 15;
/// Stride of each expert's palette buffer in bytes (16-byte aligned; slot 15 is sentinel `0`).
pub const SCALEPAL4_PALETTE_STRIDE: usize = 16;
/// Reserved 4-bit nibble code marking an escaped scale byte.
pub const SCALEPAL4_ESCAPE_CODE: u8 = 15;
/// Maximum `K_sc` supported by 8-bit `col_idx` inside `esc_pairs: u16`.
pub const SCALEPAL4_MAX_K_SC: usize = 256;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ScalePal4Error {
    #[error("invalid ScalePal4 dimensions: num_experts={num_experts}, n={n}, k_sc={k_sc} (require >0, even k_sc <= 256)")]
    InvalidDims {
        num_experts: usize,
        n: usize,
        k_sc: usize,
    },
    #[error("input length {got} does not match num_experts*n*k_sc ({expected})")]
    LengthMismatch { got: usize, expected: usize },
    #[error("escape count {count} exceeds u32 offset range")]
    EscapeOverflow { count: usize },
    #[error("size arithmetic overflow in ScalePal4")]
    Overflow,
}

/// Packed `ScalePal4` representation mirroring CUDA `ScalePal4Gpu` verbatim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalePal4Packed {
    /// `[num_experts * 16]` bytes (16 B/expert; slot 15 is `0`).
    pub pal: Vec<u8>,
    /// `[num_experts * n * (k_sc / 2)]` bytes (low nibble = even col, high nibble = odd col).
    pub nibbles: Vec<u8>,
    /// `[num_experts * n + 1]` global monotonically non-decreasing offsets into `esc_pairs`.
    pub row_esc_off: Vec<u32>,
    /// `[total_escapes]` entries `(col_idx as u16) | ((raw_ue4m3 as u16) << 8)`, sorted by `col_idx` per row.
    pub esc_pairs: Vec<u16>,
    pub num_experts: usize,
    pub n: usize,
    pub k_sc: usize,
}

impl ScalePal4Packed {
    /// Total encoded storage size in bytes (all 4 buffers).
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.pal.len()
            + self.nibbles.len()
            + self.row_esc_off.len() * core::mem::size_of::<u32>()
            + self.esc_pairs.len() * core::mem::size_of::<u16>()
    }

    /// Original uncompressed `ue4m3` scale storage in bytes.
    #[inline]
    pub fn original_bytes(&self) -> usize {
        self.num_experts * self.n * self.k_sc
    }

    /// Total number of escaped scale bytes across all experts and rows.
    #[inline]
    pub fn total_escapes(&self) -> usize {
        self.esc_pairs.len()
    }

    /// Fractional byte savings `1.0 - total_bytes / original_bytes`.
    #[inline]
    pub fn savings_fraction(&self) -> f64 {
        let orig = self.original_bytes();
        if orig == 0 {
            0.0
        } else {
            1.0 - (self.total_bytes() as f64 / orig as f64)
        }
    }
}

/// Binary search a row's sorted escape slice for `col`.
#[inline]
pub fn scalepal4_find_esc(esc_pairs: &[u16], beg: usize, end: usize, col: u8) -> u8 {
    let mut lo = beg;
    let mut hi = end;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let pair = esc_pairs[mid];
        let c = (pair & 0xFF) as u8;
        if c < col {
            lo = mid + 1;
        } else if c > col {
            hi = mid;
        } else {
            return (pair >> 8) as u8;
        }
    }
    0
}

/// Decode one adjacent pair `(col_even, col_even + 1)` from a packed nibble byte.
#[inline]
pub fn scalepal4_decode_pair(
    nib_byte: u8,
    pal16: &[u8],
    row_esc_off: &[u32],
    esc_pairs: &[u16],
    row: usize,
    col_even: u8,
) -> (u8, u8) {
    let lo = (nib_byte & 0x0F) as usize;
    let hi = (nib_byte >> 4) as usize;
    let mut s0 = pal16[lo];
    let mut s1 = pal16[hi];
    if lo == SCALEPAL4_ESCAPE_CODE as usize || hi == SCALEPAL4_ESCAPE_CODE as usize {
        let beg = row_esc_off[row] as usize;
        let end = row_esc_off[row + 1] as usize;
        if lo == SCALEPAL4_ESCAPE_CODE as usize {
            s0 = scalepal4_find_esc(esc_pairs, beg, end, col_even);
        }
        if hi == SCALEPAL4_ESCAPE_CODE as usize {
            s1 = scalepal4_find_esc(esc_pairs, beg, end, col_even + 1);
        }
    }
    (s0, s1)
}

/// Losslessly encode `[num_experts, n, k_sc]` raw `ue4m3` scale bytes into `ScalePal4Packed`.
pub fn encode_scalepal4(
    raw_scales: &[u8],
    num_experts: usize,
    n: usize,
    k_sc: usize,
) -> Result<ScalePal4Packed, ScalePal4Error> {
    if num_experts == 0 || n == 0 || k_sc == 0 || (k_sc & 1) != 0 || k_sc > SCALEPAL4_MAX_K_SC {
        return Err(ScalePal4Error::InvalidDims {
            num_experts,
            n,
            k_sc,
        });
    }
    let total_rows = num_experts
        .checked_mul(n)
        .ok_or(ScalePal4Error::Overflow)?;
    if total_rows >= u32::MAX as usize {
        return Err(ScalePal4Error::Overflow);
    }
    let expected = total_rows
        .checked_mul(k_sc)
        .ok_or(ScalePal4Error::Overflow)?;
    if raw_scales.len() != expected {
        return Err(ScalePal4Error::LengthMismatch {
            got: raw_scales.len(),
            expected,
        });
    }

    let k_half = k_sc / 2;
    let expert_elems = n * k_sc;
    let pal_len = num_experts
        .checked_mul(SCALEPAL4_PALETTE_STRIDE)
        .ok_or(ScalePal4Error::Overflow)?;
    let nib_len = total_rows
        .checked_mul(k_half)
        .ok_or(ScalePal4Error::Overflow)?;

    let mut pal = vec![0u8; pal_len];
    let mut nibbles = vec![0u8; nib_len];
    let mut row_esc_off = Vec::with_capacity(total_rows + 1);
    let mut esc_pairs = Vec::new();

    let mut order: [usize; 256] = core::array::from_fn(|i| i);

    for e in 0..num_experts {
        let exp_src = &raw_scales[e * expert_elems..(e + 1) * expert_elems];
        let mut counts = [0usize; 256];
        for &b in exp_src {
            counts[b as usize] += 1;
        }

        // Reset and sort all 256 byte values by descending frequency, tie-break ascending value.
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i;
        }
        order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));

        let mut byte_to_code = [SCALEPAL4_ESCAPE_CODE; 256];
        let pal_dst = &mut pal[e * SCALEPAL4_PALETTE_STRIDE..(e + 1) * SCALEPAL4_PALETTE_STRIDE];
        for (code, &val) in order.iter().take(SCALEPAL4_PALETTE_ENTRIES).enumerate() {
            if counts[val] == 0 {
                break;
            }
            pal_dst[code] = val as u8;
            byte_to_code[val] = code as u8;
        }
        pal_dst[SCALEPAL4_ESCAPE_CODE as usize] = 0;

        for r in 0..n {
            let global_row = e * n + r;
            if esc_pairs.len() > u32::MAX as usize {
                return Err(ScalePal4Error::EscapeOverflow {
                    count: esc_pairs.len(),
                });
            }
            row_esc_off.push(esc_pairs.len() as u32);

            let row_src = &exp_src[r * k_sc..(r + 1) * k_sc];
            let row_nib = &mut nibbles[global_row * k_half..(global_row + 1) * k_half];

            for (c, nib_slot) in row_nib.iter_mut().enumerate() {
                let col0 = c * 2;
                let col1 = col0 + 1;
                let b0 = row_src[col0];
                let b1 = row_src[col1];
                let lo = byte_to_code[b0 as usize];
                let hi = byte_to_code[b1 as usize];
                *nib_slot = lo | (hi << 4);
                if lo == SCALEPAL4_ESCAPE_CODE {
                    esc_pairs.push((col0 as u16) | ((b0 as u16) << 8));
                }
                if hi == SCALEPAL4_ESCAPE_CODE {
                    esc_pairs.push((col1 as u16) | ((b1 as u16) << 8));
                }
            }
        }
    }

    if esc_pairs.len() > u32::MAX as usize {
        return Err(ScalePal4Error::EscapeOverflow {
            count: esc_pairs.len(),
        });
    }
    row_esc_off.push(esc_pairs.len() as u32);

    Ok(ScalePal4Packed {
        pal,
        nibbles,
        row_esc_off,
        esc_pairs,
        num_experts,
        n,
        k_sc,
    })
}

/// Losslessly decode a `ScalePal4Packed` blob back to its exact original `[num_experts, n, k_sc]` bytes.
pub fn decode_scalepal4(packed: &ScalePal4Packed) -> Vec<u8> {
    let k_half = packed.k_sc / 2;
    let total = packed.num_experts * packed.n * packed.k_sc;
    let mut out = vec![0u8; total];

    for e in 0..packed.num_experts {
        let pal16 = &packed.pal[e * SCALEPAL4_PALETTE_STRIDE..(e + 1) * SCALEPAL4_PALETTE_STRIDE];
        for r in 0..packed.n {
            let global_row = e * packed.n + r;
            let row_nib = &packed.nibbles[global_row * k_half..(global_row + 1) * k_half];
            let row_out = &mut out[global_row * packed.k_sc..(global_row + 1) * packed.k_sc];
            for (c, &nib_byte) in row_nib.iter().enumerate() {
                let col_even = (c * 2) as u8;
                let (s0, s1) = scalepal4_decode_pair(
                    nib_byte,
                    pal16,
                    &packed.row_esc_off,
                    &packed.esc_pairs,
                    global_row,
                    col_even,
                );
                row_out[c * 2] = s0;
                row_out[c * 2 + 1] = s1;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_dimensions_and_lengths() {
        assert!(matches!(
            encode_scalepal4(&[], 0, 4, 4),
            Err(ScalePal4Error::InvalidDims { .. })
        ));
        assert!(matches!(
            encode_scalepal4(&[0u8; 6], 1, 2, 3),
            Err(ScalePal4Error::InvalidDims { .. })
        ));
        assert!(matches!(
            encode_scalepal4(&[0u8; 516], 1, 2, 258),
            Err(ScalePal4Error::InvalidDims { .. })
        ));
        assert!(matches!(
            encode_scalepal4(&[0u8; 10], 1, 4, 4),
            Err(ScalePal4Error::LengthMismatch {
                got: 10,
                expected: 16
            })
        ));
    }

    #[test]
    fn roundtrip_le_15_distinct_values_has_zero_escapes() {
        // Test 1, 7, and exactly 15 distinct values including 0x00 and 0xFF (NaN in E4M3).
        for distinct in [1usize, 7, 15] {
            let mut raw = vec![0u8; 2 * 16 * 16];
            for (i, slot) in raw.iter_mut().enumerate() {
                let e = i / (16 * 16);
                let v = (i * 17 + e * 3) % distinct;
                *slot = if v == distinct - 1 && distinct >= 2 {
                    0xFF
                } else {
                    (v * 13) as u8
                };
            }
            let packed = encode_scalepal4(&raw, 2, 16, 16).expect("encode <=15 distinct");
            assert_eq!(packed.total_escapes(), 0, "distinct={distinct}");
            assert_eq!(packed.row_esc_off.len(), 2 * 16 + 1);
            assert!(packed.row_esc_off.iter().all(|&o| o == 0));
            assert_eq!(packed.pal[15], 0);
            assert_eq!(packed.pal[31], 0);
            assert_eq!(decode_scalepal4(&packed), raw, "distinct={distinct}");
        }
    }

    #[test]
    fn roundtrip_all_256_ue4m3_bytes_and_full_escape_rows() {
        // Contains all 256 possible byte values (0x00..=0xFF) repeated across rows,
        // plus one row composed exclusively of rare (escaped) values and one row with 0 escapes.
        let k_sc = 256;
        let n = 4;
        let mut raw = vec![0u8; n * k_sc];

        // Row 0: dominant palette values (15 values repeated heavily -> 0 escapes)
        for c in 0..k_sc {
            raw[c] = (c % 15) as u8;
        }
        // Row 1: exact sweep of all 256 byte patterns 0x00..=0xFF
        for c in 0..k_sc {
            raw[k_sc + c] = c as u8;
        }
        // Row 2: 100% escaped values (none in 0..15)
        for c in 0..k_sc {
            raw[2 * k_sc + c] = (15 + (c % (256 - 15))) as u8;
        }
        // Row 3: reverse sweep 0xFF..=0x00
        for c in 0..k_sc {
            raw[3 * k_sc + c] = (255 - c) as u8;
        }

        let packed = encode_scalepal4(&raw, 1, n, k_sc).expect("encode all 256 bytes");
        assert!(packed.total_escapes() > 0);
        // Row 0 must have 0 escapes (values 0..15 are the top 15 by frequency).
        assert_eq!(packed.row_esc_off[0], packed.row_esc_off[1]);
        // Row 2 must have 100% escapes (all 256 columns).
        assert_eq!(
            (packed.row_esc_off[3] - packed.row_esc_off[2]) as usize,
            k_sc
        );
        // Verify escapes within each row are strictly sorted ascending by col_idx.
        for r in 0..n {
            let beg = packed.row_esc_off[r] as usize;
            let end = packed.row_esc_off[r + 1] as usize;
            for w in packed.esc_pairs[beg..end].windows(2) {
                assert!((w[0] & 0xFF) < (w[1] & 0xFF), "escapes not sorted in row {r}");
            }
        }
        assert_eq!(decode_scalepal4(&packed), raw);
    }

    #[test]
    fn roundtrip_16_to_256_distinct_values() {
        for distinct in [16usize, 32, 64, 128, 256] {
            let raw: Vec<u8> = (0..distinct * 3).map(|i| (i % distinct) as u8).collect();
            let k_sc = 64;
            let padded_len = ((raw.len() + k_sc - 1) / k_sc) * k_sc;
            let mut mat = raw.clone();
            mat.resize(padded_len, 0x00);
            let n = padded_len / k_sc;
            let packed = encode_scalepal4(&mat, 1, n, k_sc).expect("encode");
            assert_eq!(packed.total_escapes(), (distinct - 15) * 3, "distinct={distinct}");
            assert_eq!(decode_scalepal4(&packed), mat, "distinct={distinct}");
        }
    }

    #[test]
    fn roundtrip_w13_and_w2_exact_shapes_realistic_distribution() {
        // W13 shape: [1, 2304, 144], W2 shape: [1, 2304, 72] with ~99.26% Top-15 coverage.
        for (name, n, k_sc) in [("W13", 2304usize, 144usize), ("W2", 2304usize, 72usize)] {
            let mut raw = vec![0u8; n * k_sc];
            let mut rng: u64 = 0x5CA1_E4A1_0000_0001 ^ (k_sc as u64);
            for slot in &mut raw {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let bucket = (rng >> 33) % 10000;
                *slot = if bucket < 9926 {
                    // Top-15 typical ue4m3 scale bytes around 0x30..0x3E
                    0x30u8 + (((rng >> 48) % 15) as u8)
                } else {
                    // Rare outlier across all 256 possible byte values
                    ((rng >> 56) & 0xFF) as u8
                };
            }
            let packed = encode_scalepal4(&raw, 1, n, k_sc).expect("encode realistic");
            assert_eq!(decode_scalepal4(&packed), raw, "{name} roundtrip mismatch");
            assert!(
                packed.savings_fraction() > 0.40,
                "{name} expected >40% savings, got {:.4}",
                packed.savings_fraction()
            );
        }
    }
}
