//! Lossless 12-bit BF16 codecs for SM121 (GB10):
//!
//! - **`PICO12` (weights):** Splits each BF16 word into its raw low byte (`E[0] | M[6:0]`)
//!   and a 4-bit upper nibble (`S | code[2:0]`), where `code` indexes an 8-entry LUT of
//!   7-bit upper exponent fields `E[7:1]`. When a matrix has `<= 8` unique `E[7:1]` fields,
//!   it uses **direct mode** (zero CSR tail). When `> 8` unique fields occur, `code == 0` is
//!   reserved for escapes (zeroed in the dense stream so MMA sees exact `+0.0`, and stored
//!   verbatim in a per-row CSR outlier table with `row_mask` + `outlier_rows`).
//!   Dense row layout is 32-column padded: `[bf_low: padded B][hi4 nibbles: padded/2 B]`.
//!   Dense compression ratio: `16 / 12 = 1.333x` (exact **0-ULP bitwise identity** for all
//!   65,536 possible BF16 bit patterns).
//!
//! - **`KV12S` (global KV):** Lossless 12-bit-core encoding of each 128-element BF16 K or V
//!   head vector. Splits each BF16 word into `sm = (S << 7) | M[6:0]` (8 bits) and
//!   `exp = E[7:0]` (8 bits). Relative to `base = max(1, max_i exp_i) in [1, 255]`,
//!   each exponent encodes to a 4-bit nibble:
//!   - `0`: `exp == 0` (covers `±0.0` and all BF16 subnormals with zero escape cost)
//!   - `1..=14`: `exp in [base - 13, base]` (`code = 1 + (base - exp)`)
//!   - `15` (`0xF`): escaped exponent stored inline in `Head.bytes[192..207]` (up to 15 escapes)
//!   If a head has `> 15` escaped exponents, it falls back to **raw mode** (`Head.words[51] = 0`,
//!   hence `Head.bytes[207] = 0`), storing the 64 BF16 pairs verbatim across `Head.words[0..51]`
//!   and `Spill.words[0..13]` (`51 + 13 = 64 u32 = 128 u16`).
//!
//! Both formats are formally proved 100% bit-exact across ALL 65,536 BF16 bit patterns in
//! `verification/smt/06_pico12_kv12s_lossless_roundtrip.smt2` (Z3 `QF_BV`, `unsat` QED).

use thiserror::Error;

// ---------------------------------------------------------------------------
// PICO12 (Lossless 12-bit BF16 weight matrix codec)
// ---------------------------------------------------------------------------

/// Column tile alignment for `PICO12` rows.
pub const PICO12_TILE_COLS: usize = 32;
/// Elements per `PICO12` nibble word (`uint32_t` = 8 nibbles = 4 bytes).
pub const PICO12_CHUNK_ELEMS: usize = 8;
/// Reserved 3-bit code for CSR outliers in sparse (`escapes = true`) matrices.
pub const PICO12_ESCAPE_CODE: u8 = 0;
/// Maximum columns using compact single-word CSR entries `(bits << 16) | col`.
/// Matrices with `cols > 65_536` use wide two-word entries `[col, bits]`.
pub const PICO12_COMPACT_MAX_COLS: usize = 1 << 16;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum Pico12Error {
    #[error("invalid PICO12 matrix dimensions: rows={rows}, cols={cols}")]
    InvalidDims { rows: usize, cols: usize },
    #[error("BF16 input length {got} does not match rows*cols ({expected})")]
    LengthMismatch { got: usize, expected: usize },
    #[error("PICO12 outlier count {count} exceeds u32 CSR index range")]
    OutlierOverflow { count: usize },
    #[error("size arithmetic overflow in PICO12")]
    Overflow,
}

/// Padded column count (rounded up to a multiple of [`PICO12_TILE_COLS`]).
#[inline]
pub const fn pico12_padded_cols(cols: usize) -> usize {
    cols.div_ceil(PICO12_TILE_COLS) * PICO12_TILE_COLS
}

/// Dense byte stride of one `PICO12` row (`padded` low bytes + `padded / 2` nibble bytes).
#[inline]
pub const fn pico12_row_bytes(padded: usize) -> usize {
    padded + padded / 2
}

/// Extract the 7-bit upper exponent field `E[7:1]` from a BF16 bit pattern.
#[inline]
pub const fn pico12_exponent_hi(bits: u16) -> u8 {
    ((bits >> 8) & 0x7F) as u8
}

/// Compute the 1-bit-per-nibble mask marking every nibble whose 3-bit code is `0` (escape).
/// Bit `4*i` of the returned `u32` is `1` iff nibble `i` has `(nibble & 0x7) == 0`.
#[inline]
pub const fn pico12_escape_markers(codes: u32) -> u32 {
    !(codes | (codes >> 1) | (codes >> 2)) & 0x1111_1111
}

/// Lookup one 7-bit upper exponent entry `code in 0..8` from packed LUT words `lut[0..2]`.
#[inline]
pub const fn pico12_lut_get(lut: &[u32; 4], code: u8) -> u8 {
    let c = (code & 7) as usize;
    ((lut[c / 4] >> (8 * (c % 4))) & 0xFF) as u8
}

/// Reconstruct one BF16 bit pattern from its low byte, 4-bit nibble `(sign << 3) | code`, and LUT.
#[inline]
pub const fn pico12_decode_elem(lut: &[u32; 4], bf_low: u8, nibble: u8) -> u16 {
    let sign = ((nibble & 0x8) as u16) << 12;
    let exp_hi = (pico12_lut_get(lut, nibble & 0x7) as u16) << 8;
    sign | exp_hi | (bf_low as u16)
}

/// Metadata describing a packed `PICO12` blob (directly mirrors CUDA `DeviceView` header).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pico12Layout {
    /// First two words hold the 8 upper exponent fields (`code` 0..4 in `lut[0]`, 4..8 in `lut[1]`).
    /// In sparse mode (`escapes = true`), byte 0 of `lut[0]` is always `0` (escape sentinel).
    pub lut: [u32; 4],
    pub rows: usize,
    pub cols: usize,
    pub escapes: bool,
    pub row_ptr_offset: usize,
    pub entries_offset: usize,
    pub row_mask_offset: usize,
    pub outlier_rows_offset: usize,
    pub num_outlier_rows: usize,
    pub num_outliers: usize,
}

impl Pico12Layout {
    #[inline]
    pub const fn wide_entries(&self) -> bool {
        self.cols > PICO12_COMPACT_MAX_COLS
    }
}

/// Single contiguous `PICO12`-encoded matrix blob (ready for a single H2D upload).
///
/// Layout:
/// - `[0 .. rows * row_bytes(padded))`: dense rows (`[bf_low: padded B][hi4: padded/2 B]`)
/// - If `layout.escapes`:
///   - `row_ptr`: `(rows + 1)` little-endian `u32` CSR offsets
///   - `entries`: `nnz` entries in ascending column order per row:
///     - compact (`cols <= 65_536`): `u32 = (bf16_bits << 16) | col`
///     - wide (`cols > 65_536`): two `u32` words `[col, bf16_bits]`
///   - If `nnz > 0`:
///     - `row_mask`: `rows.div_ceil(32)` little-endian `u32` words
///     - `outlier_rows`: `num_outlier_rows` little-endian `i32` sorted nonempty row indices
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pico12Packed {
    pub data: Vec<u8>,
    pub layout: Pico12Layout,
}

impl Pico12Packed {
    /// Total packed blob size in bytes.
    #[inline]
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// Original unpacked BF16 matrix size in bytes.
    #[inline]
    pub fn original_bytes(&self) -> usize {
        self.layout.rows * self.layout.cols * 2
    }

    /// Overall compression ratio (`original_bytes / packed_bytes`, `~1.333x` dense).
    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        if self.data.is_empty() {
            0.0
        } else {
            self.original_bytes() as f64 / self.data.len() as f64
        }
    }
}

#[inline]
fn write_u32_le(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

/// Encode a row-major slice of BF16 bit patterns (`rows * cols`) into a lossless `PICO12` blob.
pub fn pack_pico12(bf16: &[u16], rows: usize, cols: usize) -> Result<Pico12Packed, Pico12Error> {
    if rows == 0 || cols == 0 {
        return Err(Pico12Error::InvalidDims { rows, cols });
    }
    let expected = rows.checked_mul(cols).ok_or(Pico12Error::Overflow)?;
    if bf16.len() != expected {
        return Err(Pico12Error::LengthMismatch {
            got: bf16.len(),
            expected,
        });
    }

    let padded = pico12_padded_cols(cols);
    let rbytes = pico12_row_bytes(padded);
    let dense_bytes = rows.checked_mul(rbytes).ok_or(Pico12Error::Overflow)?;

    // Histogram of the 128 possible 7-bit upper exponent fields E[7:1].
    let mut counts = [0usize; 128];
    for &bits in bf16 {
        counts[pico12_exponent_hi(bits) as usize] += 1;
    }
    let unique = counts.iter().filter(|&&n| n != 0).count();
    let escapes = unique > 8;

    // Sort indices 1..128 by descending frequency (tie-break ascending exponent for determinism).
    // Index 0 stays fixed at position 0 so in sparse mode code 0 is always reserved for escapes
    // and lut[0] byte 0 stays 0.
    let mut order: [usize; 128] = core::array::from_fn(|i| i);
    order[1..].sort_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));

    // In direct mode with exactly 8 unique nonzero fields, shift start to 1 so all 8 fit.
    let start = if !escapes && unique == 8 && counts[0] == 0 {
        1
    } else {
        0
    };

    let mut lut = [0u32; 4];
    let mut exp_to_code = [0u8; 128];
    let first_code = if escapes { 1 } else { 0 };
    for code in first_code..8 {
        let e = order[start + code];
        exp_to_code[e] = code as u8;
        lut[code / 4] |= (e as u32) << (8 * (code % 4));
    }

    // Build 256-entry high-byte -> 4-bit nibble table.
    let mut high_to_nibble = [0u8; 256];
    for e in 0..128 {
        let c = exp_to_code[e];
        high_to_nibble[e] = c;
        high_to_nibble[e + 128] = if escapes && c == PICO12_ESCAPE_CODE {
            PICO12_ESCAPE_CODE
        } else {
            c | 0x8
        };
    }

    let nnz: usize = if escapes {
        counts
            .iter()
            .enumerate()
            .filter(|(e, _)| exp_to_code[*e] == PICO12_ESCAPE_CODE)
            .map(|(_, &n)| n)
            .sum()
    } else {
        0
    };
    if escapes && nnz > u32::MAX as usize {
        return Err(Pico12Error::OutlierOverflow { count: nnz });
    }

    let wide = cols > PICO12_COMPACT_MAX_COLS;
    let entry_bytes = if wide { 8usize } else { 4usize };
    let row_ptr_bytes = if escapes {
        (rows + 1).checked_mul(4).ok_or(Pico12Error::Overflow)?
    } else {
        0
    };
    let entries_bytes = nnz.checked_mul(entry_bytes).ok_or(Pico12Error::Overflow)?;
    let row_ptr_offset = dense_bytes;
    let entries_offset = row_ptr_offset
        .checked_add(row_ptr_bytes)
        .ok_or(Pico12Error::Overflow)?;
    let row_mask_offset = entries_offset
        .checked_add(entries_bytes)
        .ok_or(Pico12Error::Overflow)?;
    let row_mask_bytes = if nnz > 0 {
        rows.div_ceil(32).checked_mul(4).ok_or(Pico12Error::Overflow)?
    } else {
        0
    };
    let outlier_rows_offset = row_mask_offset
        .checked_add(row_mask_bytes)
        .ok_or(Pico12Error::Overflow)?;
    let max_outlier_rows = if nnz > 0 { rows.min(nnz) } else { 0 };
    let capacity = outlier_rows_offset
        .checked_add(
            max_outlier_rows
                .checked_mul(4)
                .ok_or(Pico12Error::Overflow)?,
        )
        .ok_or(Pico12Error::Overflow)?;

    let mut data = vec![0u8; capacity];
    let mut next_entry = 0usize;
    let mut num_outlier_rows = 0usize;

    for row in 0..rows {
        let row_start_entry = next_entry;
        if escapes {
            write_u32_le(&mut data, row_ptr_offset + row * 4, next_entry as u32);
        }
        let in_row = &bf16[row * cols..(row + 1) * cols];
        let bf_low_base = row * rbytes;
        let hi4_base = bf_low_base + padded;

        for (col, &bits) in in_row.iter().enumerate() {
            let nibble = high_to_nibble[(bits >> 8) as usize];
            if escapes && nibble == PICO12_ESCAPE_CODE {
                // Zero dense representation (exact +0.0) and emit CSR outlier entry.
                data[bf_low_base + col] = 0;
                let off = entries_offset + next_entry * entry_bytes;
                if wide {
                    write_u32_le(&mut data, off, col as u32);
                    write_u32_le(&mut data, off + 4, bits as u32);
                } else {
                    write_u32_le(&mut data, off, ((bits as u32) << 16) | (col as u32));
                }
                next_entry += 1;
            } else {
                data[bf_low_base + col] = (bits & 0xFF) as u8;
                data[hi4_base + col / 2] |= nibble << (4 * (col % 2));
            }
        }

        if nnz > 0 && next_entry > row_start_entry {
            let word_off = row_mask_offset + (row >> 5) * 4;
            let prev = read_u32_le(&data, word_off);
            write_u32_le(&mut data, word_off, prev | (1u32 << (row & 31)));
            write_u32_le(
                &mut data,
                outlier_rows_offset + num_outlier_rows * 4,
                row as i32 as u32,
            );
            num_outlier_rows += 1;
        }
    }

    if escapes {
        write_u32_le(&mut data, row_ptr_offset + rows * 4, next_entry as u32);
    }
    debug_assert_eq!(next_entry, nnz);

    let final_len = if nnz > 0 {
        outlier_rows_offset + num_outlier_rows * 4
    } else {
        row_mask_offset
    };
    data.truncate(final_len);

    Ok(Pico12Packed {
        data,
        layout: Pico12Layout {
            lut,
            rows,
            cols,
            escapes,
            row_ptr_offset,
            entries_offset,
            row_mask_offset,
            outlier_rows_offset,
            num_outlier_rows,
            num_outliers: nnz,
        },
    })
}

/// Losslessly decode a `PICO12` blob back to its exact original BF16 bit patterns.
pub fn unpack_pico12(packed: &Pico12Packed) -> Vec<u16> {
    let layout = &packed.layout;
    let padded = pico12_padded_cols(layout.cols);
    let rbytes = pico12_row_bytes(padded);
    let wide = layout.wide_entries();
    let entry_bytes = if wide { 8usize } else { 4usize };
    let mut out = vec![0u16; layout.rows * layout.cols];

    for row in 0..layout.rows {
        let bf_low_base = row * rbytes;
        let hi4_base = bf_low_base + padded;
        let dst = &mut out[row * layout.cols..(row + 1) * layout.cols];
        for (col, slot) in dst.iter_mut().enumerate() {
            let nibble = (packed.data[hi4_base + col / 2] >> (4 * (col % 2))) & 0xF;
            *slot = pico12_decode_elem(&layout.lut, packed.data[bf_low_base + col], nibble);
        }
        if layout.escapes {
            let begin = read_u32_le(&packed.data, layout.row_ptr_offset + row * 4) as usize;
            let end = read_u32_le(&packed.data, layout.row_ptr_offset + (row + 1) * 4) as usize;
            for i in begin..end {
                let off = layout.entries_offset + i * entry_bytes;
                if wide {
                    let col = read_u32_le(&packed.data, off) as usize;
                    let bits = read_u32_le(&packed.data, off + 4) as u16;
                    dst[col] = bits;
                } else {
                    let entry = read_u32_le(&packed.data, off);
                    dst[(entry & 0xFFFF) as usize] = (entry >> 16) as u16;
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// KV12S (Lossless 12-bit-core BF16 global KV head codec)
// ---------------------------------------------------------------------------

/// Channels per global K or V head vector in `Inkling-2-Mini`.
pub const KV12S_DIMS: usize = 128;
/// Maximum number of inline escaped exponents stored in `Head.bytes[192..207]`.
pub const KV12S_INLINE_ESCAPES: usize = 15;
/// Exact byte size of a `KV12S` primary head record (16-byte aligned in CUDA).
pub const KV12S_HEAD_BYTE_SIZE: usize = 208;
/// Exact byte size of a `KV12S` raw-mode spill record.
pub const KV12S_SPILL_BYTE_SIZE: usize = 52;

/// Primary 208-byte `KV12S` head record (16-byte aligned, mirrors CUDA `alignas(16) Head`).
///
/// - **Compressed mode** (`byte[207] = base in 1..=255`):
///   - `bytes[0..128]`: sign + 7-bit fraction `(S << 7) | M[6:0]`
///   - `bytes[128..192]`: 4-bit exponent codes (low nibble first, `words[32..48]`)
///   - `bytes[192..207]`: up to 15 escaped 8-bit exponents in channel order
///   - `bytes[207]`: `base` maximum biased exponent (`>= 1`)
/// - **Raw fallback mode** (`words[51] == 0`, hence `bytes[207] == 0`):
///   - `words[0..51]` hold BF16 pairs `0..51` (channels `0..102`)
///   - `Spill.words[0..13]` hold BF16 pairs `51..64` (channels `102..128`)
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kv12sHead {
    pub words: [u32; 52],
}

/// Separate 52-byte `KV12S` spill record (touched only in raw fallback mode).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kv12sSpill {
    pub words: [u32; 13],
}

impl Default for Kv12sHead {
    fn default() -> Self {
        Self { words: [0u32; 52] }
    }
}

impl Default for Kv12sSpill {
    fn default() -> Self {
        Self { words: [0u32; 13] }
    }
}

const _: () = {
    assert!(core::mem::size_of::<Kv12sHead>() == KV12S_HEAD_BYTE_SIZE);
    assert!(core::mem::size_of::<Kv12sSpill>() == KV12S_SPILL_BYTE_SIZE);
};

impl Kv12sHead {
    #[inline]
    pub fn byte(&self, idx: usize) -> u8 {
        ((self.words[idx / 4] >> (8 * (idx % 4))) & 0xFF) as u8
    }

    #[inline]
    pub fn set_byte(&mut self, idx: usize, val: u8) {
        let shift = 8 * (idx % 4);
        self.words[idx / 4] = (self.words[idx / 4] & !(0xFFu32 << shift)) | ((val as u32) << shift);
    }

    #[inline]
    pub fn is_raw(&self) -> bool {
        self.byte(207) == 0
    }
}

/// Extract 8-bit biased exponent `E[7:0]` from a BF16 word.
#[inline]
pub const fn kv12s_exponent(bits: u16) -> u8 {
    ((bits >> 7) & 0xFF) as u8
}

/// Extract packed sign+fraction byte `(S << 7) | M[6:0]` from a BF16 word.
#[inline]
pub const fn kv12s_sign_fraction(bits: u16) -> u8 {
    (((bits >> 8) & 0x80) | (bits & 0x7F)) as u8
}

/// Encode an 8-bit exponent `exp` relative to `base in 1..=255` into a 4-bit code.
/// - `0`: `exp == 0`
/// - `1..=14`: `exp in [base - 13, base]` (`code = 1 + (base - exp)`)
/// - `15` (`0xF`): escaped exponent stored in `Head.bytes[192..207]`
#[inline]
pub const fn kv12s_code(exp: u8, base: u8) -> u8 {
    if exp == 0 {
        0
    } else if base.wrapping_sub(exp) < 14 {
        1 + base.wrapping_sub(exp)
    } else {
        15
    }
}

/// Reconstruct one BF16 bit pattern from `sm = (S << 7) | M[6:0]` and `exp = E[7:0]`.
#[inline]
pub const fn kv12s_restore(sm: u8, exp: u8) -> u16 {
    (((sm & 0x80) as u16) << 8) | ((exp as u16) << 7) | ((sm & 0x7F) as u16)
}

/// Count how many 4-bit nibbles in `codes` equal `0xF` (escape marker).
#[inline]
pub const fn kv12s_count_escapes(codes: u32) -> u32 {
    let ones = (codes & (codes >> 1) & (codes >> 2) & (codes >> 3)) & 0x1111_1111;
    ones.count_ones()
}

/// Losslessly pack one 128-element BF16 K or V head vector into `(Kv12sHead, Kv12sSpill)`.
pub fn kv12s_pack(bf16: &[u16; KV12S_DIMS]) -> (Kv12sHead, Kv12sSpill) {
    let mut base: u8 = 1;
    for &bits in bf16 {
        let e = kv12s_exponent(bits);
        if e > base {
            base = e;
        }
    }

    let mut head = Kv12sHead::default();
    let mut spill = Kv12sSpill::default();
    let mut escapes = 0usize;

    for (i, &bits) in bf16.iter().enumerate() {
        let exp = kv12s_exponent(bits);
        let c = kv12s_code(exp, base);
        if c == 15 {
            if escapes == KV12S_INLINE_ESCAPES {
                // Raw fallback: store all 64 BF16 pairs across head.words[0..51] + spill.words[0..13].
                head = Kv12sHead::default();
                for p in 0..(KV12S_DIMS / 2) {
                    let pair = (bf16[2 * p] as u32) | ((bf16[2 * p + 1] as u32) << 16);
                    if p < 51 {
                        head.words[p] = pair;
                    } else {
                        spill.words[p - 51] = pair;
                    }
                }
                head.words[51] = 0; // guarantees byte 207 == 0 (raw sentinel)
                return (head, spill);
            }
            head.set_byte(192 + escapes, exp);
            escapes += 1;
        }
        head.set_byte(i, kv12s_sign_fraction(bits));
        head.words[32 + i / 8] |= (c as u32) << (4 * (i % 8));
    }
    head.set_byte(207, base);
    (head, spill)
}

/// Independent 8-channel `KV12S` chunk decode (`chunk in 0..16`), mirroring the warp-free SM121 path.
/// Returns 4 packed `u32` BF16 pairs (8 elements in little-endian channel order).
pub fn kv12s_unpack8(head: &Kv12sHead, spill: &Kv12sSpill, chunk: usize) -> [u32; 4] {
    debug_assert!(chunk < KV12S_DIMS / 8);
    let base = head.byte(207);
    if base == 0 {
        let mut out = [0u32; 4];
        for (j, slot) in out.iter_mut().enumerate() {
            let p = chunk * 4 + j;
            *slot = if p < 51 {
                head.words[p]
            } else {
                spill.words[p - 51]
            };
        }
        return out;
    }

    let codes = head.words[32 + chunk];
    let mut rank = 0usize;
    if kv12s_count_escapes(codes) != 0 {
        for c in 0..chunk {
            rank += kv12s_count_escapes(head.words[32 + c]) as usize;
        }
    }
    let sm_words = [head.words[2 * chunk], head.words[2 * chunk + 1]];
    let mut out = [0u32; 4];
    for (p, slot) in out.iter_mut().enumerate() {
        let sm_pair = sm_words[p / 2] >> (16 * (p % 2));
        let mut pair = 0u32;
        for j in 0..2 {
            let c = ((codes >> (8 * p + 4 * j)) & 0xF) as u8;
            let exp = if c == 15 {
                let e = head.byte(192 + rank);
                rank += 1;
                e
            } else if c == 0 {
                0
            } else {
                // Equivalent to `base + 1 - c` without intermediate u8 overflow when base == 255 (Inf/NaN).
                base - (c - 1)
            };
            let sm = ((sm_pair >> (8 * j)) & 0xFF) as u8;
            pair |= (kv12s_restore(sm, exp) as u32) << (16 * j);
        }
        *slot = pair;
    }
    out
}

/// Losslessly unpack all 128 BF16 bit patterns from `(Kv12sHead, Kv12sSpill)`.
pub fn kv12s_unpack(head: &Kv12sHead, spill: &Kv12sSpill) -> [u16; KV12S_DIMS] {
    let mut out = [0u16; KV12S_DIMS];
    for chunk in 0..(KV12S_DIMS / 8) {
        let pairs = kv12s_unpack8(head, spill, chunk);
        for (p, &pair) in pairs.iter().enumerate() {
            let idx = chunk * 8 + p * 2;
            out[idx] = (pair & 0xFFFF) as u16;
            out[idx + 1] = (pair >> 16) as u16;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pico12_exhaustive_all_65536_bf16_sparse_roundtrip() {
        // Contains EVERY possible 16-bit BF16 pattern: normals, subnormals, +-0, +-Inf, all NaNs!
        let all: Vec<u16> = (0u32..=u16::MAX as u32).map(|v| v as u16).collect();
        let packed = pack_pico12(&all, 256, 256).expect("pack all 65536 BF16 values");
        assert!(packed.layout.escapes);
        assert_eq!(pico12_lut_get(&packed.layout.lut, 0), 0);
        assert!(packed.layout.num_outliers > 0);
        assert!(packed.layout.num_outlier_rows > 0);
        let decoded = unpack_pico12(&packed);
        assert_eq!(decoded, all, "PICO12 sparse roundtrip MUST be 0-ULP bit-exact for all 65,536 BF16 values");
    }

    #[test]
    fn pico12_direct_mode_all_patterns_with_le_8_exponents() {
        // 8 distinct upper exponents (including E_hi == 0 and negative values / subnormals / +-0).
        let exps: [u8; 8] = [0x00, 0x3D, 0x3E, 0x3F, 0x40, 0x41, 0x7F, 0x7E];
        let mut matrix = Vec::with_capacity(4 * 45);
        for r in 0..4usize {
            for c in 0..45usize {
                let sign = (((r + c) & 1) as u16) << 15;
                let e_hi = (exps[(r * 7 + c * 3) % 8] as u16) << 8;
                let low = ((r * 31 + c * 17) & 0xFF) as u16;
                matrix.push(sign | e_hi | low);
            }
        }
        let packed = pack_pico12(&matrix, 4, 45).expect("pack direct matrix");
        assert!(!packed.layout.escapes);
        assert_eq!(packed.layout.num_outliers, 0);
        // Padded to 64 cols -> 64 * 1.5 = 96 B/row * 4 = 384 B total.
        assert_eq!(packed.bytes(), 4 * 96);
        let decoded = unpack_pico12(&packed);
        assert_eq!(decoded, matrix);
    }

    #[test]
    fn pico12_wide_csr_roundtrip_gt_65536_cols() {
        // Test cols > 65_536 wide two-word CSR entries with rare outlier at col 66_000.
        let cols = 66_048;
        let mut row = vec![0x3F80u16; cols]; // 1.0 BF16
        // Introduce >8 distinct E_hi values so sparse mode activates.
        for i in 0..10u16 {
            row[i as usize * 100] = ((0x20 + i * 4) << 8) | 0x55;
        }
        row[66_000] = 0xFF81; // signaling NaN outlier past 65,536 boundary
        let packed = pack_pico12(&row, 1, cols).expect("pack wide matrix");
        assert!(packed.layout.escapes);
        assert!(packed.layout.wide_entries());
        let decoded = unpack_pico12(&packed);
        assert_eq!(decoded, row);
        // Verify ~1.33x compression ratio on sparse real-like matrix.
        assert!(packed.compression_ratio() > 1.32);
    }

    #[test]
    fn pico12_direct_mode_8_nonzero_exponents_no_zero() {
        // Edge case: exactly 8 unique E_hi values and NONE of them is 0.
        let exps: [u8; 8] = [0x3B, 0x3C, 0x3D, 0x3E, 0x3F, 0x40, 0x41, 0x42];
        let mut matrix = Vec::with_capacity(64);
        for i in 0..64usize {
            matrix.push(((exps[i % 8] as u16) << 8) | (i as u16));
        }
        let packed = pack_pico12(&matrix, 2, 32).expect("pack 8-nonzero direct");
        assert!(!packed.layout.escapes);
        assert_eq!(unpack_pico12(&packed), matrix);
    }

    #[test]
    fn kv12s_exhaustive_all_65536_bf16_roundtrip() {
        // Sweep 1 (sequential): ALL 65,536 BF16 bit patterns share 1 exponent per head -> compressed mode.
        let mut heads_compressed = 0usize;
        for h in 0..512usize {
            let mut vec128 = [0u16; KV12S_DIMS];
            for (i, slot) in vec128.iter_mut().enumerate() {
                *slot = (h * KV12S_DIMS + i) as u16;
            }
            let (head, spill) = kv12s_pack(&vec128);
            assert!(!head.is_raw(), "sequential head {h} has only 1 exponent");
            heads_compressed += 1;
            let decoded = kv12s_unpack(&head, &spill);
            assert_eq!(decoded, vec128, "KV12S compressed roundtrip mismatch at head {h}");
        }
        assert_eq!(heads_compressed, 512);

        // Sweep 2 (bijective stride mod 65536): mixes 128 distinct exponents per head -> hits raw fallback
        // AND covers all 65,536 BF16 bit patterns again in raw mode.
        let mut heads_raw = 0usize;
        for h in 0..512usize {
            let mut vec128 = [0u16; KV12S_DIMS];
            for (i, slot) in vec128.iter_mut().enumerate() {
                let idx = (h * KV12S_DIMS + i) as u16;
                *slot = idx.wrapping_mul(257).wrapping_add(0x3D);
            }
            let (head, spill) = kv12s_pack(&vec128);
            if head.is_raw() {
                heads_raw += 1;
            }
            let decoded = kv12s_unpack(&head, &spill);
            assert_eq!(decoded, vec128, "KV12S strided roundtrip mismatch at head {h}");
        }
        assert!(heads_raw > 0);
    }

    #[test]
    fn kv12s_exercises_zero_inline_escapes_and_raw_boundary() {
        // Case 1: 0 escapes (normal BF16 values within 14 exponents of base + subnormals + +-0).
        let mut v0 = [0u16; KV12S_DIMS];
        for (i, slot) in v0.iter_mut().enumerate() {
            *slot = match i {
                0 => 0x0000, // +0.0
                1 => 0x8000, // -0.0
                2 => 0x0001, // smallest positive subnormal
                3 => 0x807F, // largest negative subnormal
                _ => {
                    let exp = (127 - (i % 14)) as u16;
                    (((i & 1) as u16) << 15) | (exp << 7) | (i as u16 & 0x7F)
                }
            };
        }
        let (h0, s0) = kv12s_pack(&v0);
        assert!(!h0.is_raw());
        assert_eq!(kv12s_unpack(&h0, &s0), v0);

        // Case 2: exactly 15 escapes (max inline capacity -> still compressed!).
        let mut v15 = [0x3F80u16; KV12S_DIMS]; // exp = 127
        for i in 0..15 {
            // exp = 1..=15 -> base - exp >= 112 >= 14 -> escape
            v15[i * 7] = (((i & 1) as u16) << 15) | (((i + 1) as u16) << 7) | (i as u16);
        }
        let (h15, s15) = kv12s_pack(&v15);
        assert!(!h15.is_raw(), "15 escapes MUST fit inline in KV12S Head");
        assert_eq!(kv12s_unpack(&h15, &s15), v15);

        // Case 3: exactly 16 escapes (triggers raw fallback with Head + Spill!).
        let mut v16 = [0x3F80u16; KV12S_DIMS];
        for i in 0..16 {
            v16[i * 7] = (((i & 1) as u16) << 15) | (((i + 1) as u16) << 7) | (i as u16);
        }
        let (h16, s16) = kv12s_pack(&v16);
        assert!(h16.is_raw(), "16 escapes MUST trigger raw fallback");
        assert_eq!(h16.words[51], 0);
        assert_eq!(kv12s_unpack(&h16, &s16), v16);
    }

    #[test]
    fn kv12s_escape_marker_exact_for_all_16_nibbles() {
        for nib in 0u32..16 {
            let word = nib * 0x1111_1111;
            let expected = if nib == 15 { 8 } else { 0 };
            assert_eq!(kv12s_count_escapes(word), expected);
        }
    }

    #[test]
    fn pico12_escape_marker_exact_for_all_16_nibbles() {
        for nib in 0u32..16 {
            let word = nib * 0x1111_1111;
            let expected = if (nib & 7) == 0 { 0x1111_1111 } else { 0 };
            assert_eq!(pico12_escape_markers(word), expected);
        }
    }
}
