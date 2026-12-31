//! End-to-End 48-Visit `Inkling-2-Mini` (`inkling2_loop`) Runtime Loader + Multi-LoRA Execution.

use anyhow::{Context, Result};
use inkling_core::budget::{plan_memory_budget, KvDtype, MemoryBudgetPlan, MemoryBudgetRequest};
use inkling_core::config::Inkling2Config;
use inkling_core::lora_pool::AdapterDescriptor;
use inkling_cuda::{
    GpuRuntime, InklingDFlash2V5LayerUpload, InklingDFlash2V5Upload, InklingDFlashLayerUpload,
    InklingDFlashUpload, InklingLayerUpload,
};
use inkling_weights::lora_loader::IloraBundle;
use inkling_weights::safetensors::SafeTensorsFile;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

pub const DEFAULT_DFLASH2_V5_DIR: &str =
    "/home/ckorhonen/inkling-posttrain/serving/diffbot-t5a-stack/drafter";

/// Maximum speculative verify width supported by the CUDA runtime (`inkling_runtime.cu` `MAX_BM`).
/// Runtime gate for maximum speculative verify width (capped at 8 in R18 so SAM-16 does not
/// pay M=12/16 MoE DRAM reads on GB10; flip back to 16 only if a faster MoE kernel justifies it).
pub const MAX_VERIFY_M: usize = 8;

/// Maximum verbatim suffix-match (SAM-256) verify width (1 anchor + 255 continuation tokens).
/// R221/R224/R226: Configurable max logical prefill chunk (default 8192; subtiled SWA-1024 inside CUDA).
/// Set `INKLING_PF_MAX_CHUNK=4096`, `2048`, or `1024` to A/B on the exact same binary.
pub fn pf_max_chunk() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("INKLING_PF_MAX_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8192)
            .clamp(256, 8192)
    })
}

fn pf_single_pass_8k_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var("INKLING_PF_SINGLE_PASS_8K").ok().as_deref() != Some("0")
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefillChunkPlan {
    pub start: usize,
    pub end: usize,
    /// Optional absolute token offset (`start < ckpt_pos <= end`) to snapshot prefix-cache slot 1 inline.
    pub ckpt_slot1_pos: Option<usize>,
}

/// Plans chunked prefill ranges `[start_pos, end_pos)` with chunks `<= max_chunk`.
/// When `single_pass_8k == true`, avoids splitting a chunk solely for `ckpt_slot1_pos` (`n - 128`),
/// attaching it inline to the enclosing chunk so zero extra MoE reload (`M=127`) occurs.
pub(crate) fn plan_prefill_chunks(
    start_pos: usize,
    end_pos: usize,
    max_chunk: usize,
    ckpt_slot1_pos: Option<usize>,
    single_pass_8k: bool,
) -> Vec<PrefillChunkPlan> {
    let mut out = Vec::new();
    if start_pos >= end_pos || max_chunk == 0 {
        return out;
    }
    let ckpt = ckpt_slot1_pos.filter(|&c| c > start_pos && c <= end_pos);
    let mut emit_span = |mut p: usize, span_end: usize, inline_ckpt: Option<usize>| {
        while p < span_end {
            let e = (p + max_chunk).min(span_end);
            let c = inline_ckpt.filter(|&cp| cp > p && cp <= e);
            out.push(PrefillChunkPlan {
                start: p,
                end: e,
                ckpt_slot1_pos: c,
            });
            p = e;
        }
    };
    if single_pass_8k {
        emit_span(start_pos, end_pos, ckpt);
    } else if let Some(mid) = ckpt {
        emit_span(start_pos, mid, Some(mid));
        emit_span(mid, end_pos, None);
    } else {
        emit_span(start_pos, end_pos, None);
    }
    out
}

/// Safe under the SWA-2048 physical ring (Z3 Theorem #14 allows up to M=2048 with <=1024 subtiles).
pub const MAX_SAM_VERIFY_M: usize = 256;

/// Measured GB10 verify latency curve (ms) for CUDA-Graph widths `{1..6,8,12,16,24,32,48,64,96,128,192,256}`.
/// Anchored to R212/R213 `nsys` breakdown (NVFP4 FP16-MMA + MXFP8 BF16-MMA TC MoE + cuBLAS BF16 dense).
pub const GB10_VERIFY_WIDTHS_MS: [(usize, f64); 17] = [
    (1, 23.0),
    (2, 28.0),
    (3, 32.0),
    (4, 35.5),
    (5, 39.5),
    (6, 43.0),
    (8, 48.0),
    (12, 55.0),
    (16, 64.0),
    (24, 72.0),
    (32, 78.0),
    (48, 82.0),
    (64, 86.0),
    (96, 94.0),
    (128, 100.0),
    (192, 110.0),
    (256, 120.0),
];
/// Calibrated R228 5-layer all-NVFP4 `dflash2-v5` draft latency (ms, measured avg=2.441 ms).
pub const GB10_DRAFT_MS: f64 = 2.44;
/// Expected per-token continuation acceptance probability for verbatim 12-gram SAM hits.
#[allow(dead_code)]
pub const SAM_CONTINUE_PROB: f64 = 0.94;
/// Expected per-token continuation acceptance probability for verified repeating-record Graft hits (R214).
pub const SAM_RECORD_GRAFT_CONTINUE_PROB: f64 = 0.985;
/// Conservative continuation probability for non-record neural-prefix `gram12` extensions (prevents Code overshoot).
pub const GRAM12_EXT_CONTINUE_PROB: f64 = 0.90;
/// Maximum verify width for non-record neural-prefix `gram12` extensions.
const MAX_GRAM12_EXT_M: usize = 16;

/// Allowed CUDA-Graph verify widths (sorted ascending).
const GRAPH_VERIFY_WIDTHS: [usize; 17] = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256];

#[inline]
fn ddtree_max_nodes() -> usize {
    static MAX_N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_N.get_or_init(|| {
        std::env::var("INKLING_DDTREE_MAX_NODES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(1, 16)
    })
}

/// R20.9e (`LoopFill`): extract highest-probability root-to-leaf primary path (up to 8 tokens)
/// from a branching `DFlashTreeDraft` so `SAM`/`Graft` can extend it past `node_count`.
fn extract_tree_primary_path(tree: &inkling_cuda::DFlashTreeDraft) -> ([u32; 8], [f32; 7], usize) {
    let mut toks = [0u32; 8];
    let mut probs = [0.0f32; 7];
    let n = tree.node_count.min(16);
    if n == 0 {
        return (toks, probs, 0);
    }
    let mut cur = 0usize;
    let mut cur_prob = if tree.probs[0].is_finite() { tree.probs[0].max(1e-6) } else { 1.0 };
    toks[0] = tree.tokens[0];
    let mut len = 1usize;
    while len < 8 {
        let mut best_child: Option<usize> = None;
        let mut best_p = -1.0f32;
        for c in (cur + 1)..n {
            if tree.parent[c] as usize == cur {
                let p = if tree.probs[c].is_finite() { tree.probs[c] } else { 0.0 };
                if p > best_p {
                    best_p = p;
                    best_child = Some(c);
                }
            }
        }
        let Some(next) = best_child else { break };
        toks[len] = tree.tokens[next];
        probs[len - 1] = (best_p / cur_prob).clamp(0.0, 1.0);
        cur_prob = best_p.max(1e-6);
        cur = next;
        len += 1;
    }
    (toks, probs, len)
}

/// Empirical GB10 greedy `(slot, raw_prob)` survival table from `df-r1b2.json` band-0 (7 slots x 9 bins).
/// Bin edges: `[0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995]`.
const VCAP_M_EDGES: [f32; 8] = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995];
const VCAP_CALIB_GREEDY: [[f64; 9]; 7] = [
    [0.2209, 0.4293, 0.5958, 0.7106, 0.8072, 0.8927, 0.9282, 0.9748, 0.9914],
    [0.2037, 0.3570, 0.5988, 0.7173, 0.8495, 0.9153, 0.9483, 0.9797, 0.9908],
    [0.2551, 0.3707, 0.5776, 0.7540, 0.8004, 0.8963, 0.9286, 0.9542, 0.9937],
    [0.2389, 0.3591, 0.6042, 0.7003, 0.8445, 0.9169, 0.9635, 0.9759, 0.9950],
    [0.2919, 0.4781, 0.6177, 0.7414, 0.8443, 0.9003, 0.9462, 0.9595, 0.9913],
    [0.2950, 0.4828, 0.5744, 0.7562, 0.8323, 0.8848, 0.9174, 0.9738, 0.9919],
    [0.3203, 0.5054, 0.6256, 0.7552, 0.8707, 0.9148, 0.9697, 0.9781, 0.9932],
];

#[inline]
fn vcap_calibrated_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("INKLING_VCAP_MODE")
                .unwrap_or_else(|_| "calibrated".to_string())
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "legacy" | "raw" | "0" | "off" | "false"
        )
    })
}

#[inline]
fn spec_min_p1_env() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("INKLING_SPEC_MIN_P1")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.20)
            .clamp(0.0, 0.95)
    })
}

/// Map `(slot, raw_prob, _margin)` to empirically calibrated greedy acceptance probability
/// from `df-r1b2.json` band-0 (rejects non-finite `raw_prob` safely).
#[inline]
pub fn calibrate_draft_slot_prob(slot: usize, raw_prob: f32, _margin: f32) -> f64 {
    if !raw_prob.is_finite() {
        return 0.0;
    }
    let s = slot.min(6);
    let p = raw_prob.clamp(0.0, 1.0);
    let mut bin = 0usize;
    for &edge in &VCAP_M_EDGES {
        if p >= edge {
            bin += 1;
        }
    }
    VCAP_CALIB_GREEDY[s][bin].clamp(0.0, 1.0)
}

/// Cap verify width `desired_m` so `[pos, pos + m)` never crosses global attention split
/// boundaries (`1024`, `16384`) or `max_kv_toks`, rounding down to `GRAPH_VERIFY_WIDTHS`.
#[inline]
pub fn cap_verify_m_for_pos(pos: usize, desired_m: usize, max_kv_toks: usize) -> usize {
    if pos >= max_kv_toks {
        return 1;
    }
    let mut limit = desired_m.max(1).min(max_kv_toks - pos);
    for boundary in [1024usize, 16384usize] {
        if pos < boundary && pos + limit > boundary {
            limit = boundary - pos;
        }
    }
    GRAPH_VERIFY_WIDTHS
        .iter()
        .copied()
        .filter(|&w| w <= limit)
        .last()
        .unwrap_or(1)
}

/// True iff `[pos, pos + span)` stays within a single global attention split bucket and `max_kv_toks`.
#[inline]
pub fn span_stays_in_split_bucket(pos: usize, span: usize, max_kv_toks: usize) -> bool {
    if pos + span > max_kv_toks {
        return false;
    }
    for boundary in [1024usize, 16384usize] {
        if pos < boundary && pos + span > boundary {
            return false;
        }
    }
    true
}

/// Predicted GB10 target verify latency in milliseconds for verify width `m`.
#[inline]
pub fn gb10_verify_latency_ms(m: usize) -> f64 {
    let mc = m.max(1);
    for &(w, ms) in &GB10_VERIFY_WIDTHS_MS {
        if mc == w {
            return ms;
        }
    }
    if mc <= GB10_VERIFY_WIDTHS_MS[0].0 {
        return GB10_VERIFY_WIDTHS_MS[0].1;
    }
    for pair in GB10_VERIFY_WIDTHS_MS.windows(2) {
        let (w0, t0) = pair[0];
        let (w1, t1) = pair[1];
        if mc > w0 && mc < w1 {
            let frac = (mc - w0) as f64 / (w1 - w0) as f64;
            return t0 + frac * (t1 - t0);
        }
    }
    let last = GB10_VERIFY_WIDTHS_MS[GB10_VERIFY_WIDTHS_MS.len() - 1];
    last.1 + (mc.saturating_sub(last.0) as f64) * 3.25
}

/// Exact canonical pure-ASCII decimal digit codec built once from the model tokenizer.
/// Inkling-2-Mini uses `\p{N}{1,3}` BPE pre-tokenization: all `'0'..'999'` plus zero-padded
/// `'01'..'99'` / `'001'..'099'` are single tokens, and multi-chunk integers split left-to-right
/// in 3-digit chunks (e.g. `"1024"` -> `["102", "4"]`).
#[derive(Debug, Clone, Default)]
pub struct DigitCodec {
    tok_to_digits: HashMap<u32, ([u8; 3], u8)>,
    str_to_tok: HashMap<([u8; 3], u8), u32>,
}

impl DigitCodec {
    #[inline]
    fn key_from_bytes(bytes: &[u8]) -> Option<([u8; 3], u8)> {
        if bytes.is_empty() || bytes.len() > 3 || !bytes.iter().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let mut buf = [0u8; 3];
        buf[..bytes.len()].copy_from_slice(bytes);
        Some((buf, bytes.len() as u8))
    }

    /// Build from explicit `(token_id, decimal_str)` pairs (useful for unit tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn from_pairs<'a>(pairs: impl IntoIterator<Item = (u32, &'a str)>) -> Self {
        let mut codec = Self::default();
        for (id, s) in pairs {
            if let Some(key) = Self::key_from_bytes(s.as_bytes()) {
                codec.tok_to_digits.insert(id, key);
                codec.str_to_tok.entry(key).or_insert(id);
            }
        }
        codec
    }

    /// Build from a HuggingFace `Tokenizer` by scanning its vocab for pure ASCII digit tokens (`1..=3` digits).
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        let mut codec = Self::default();
        for (s, id) in tokenizer.get_vocab(false) {
            if let Some(key) = Self::key_from_bytes(s.as_bytes()) {
                codec.tok_to_digits.insert(id, key);
                codec.str_to_tok.entry(key).or_insert(id);
            }
        }
        codec
    }

    #[inline]
    pub fn get_digits(&self, tok: u32) -> Option<(&[u8], usize)> {
        self.tok_to_digits
            .get(&tok)
            .map(|(buf, len)| (&buf[..*len as usize], *len as usize))
    }

    #[inline]
    pub fn is_digit_tok(&self, tok: u32) -> bool {
        self.tok_to_digits.contains_key(&tok)
    }

    /// Encode non-negative integer `val` (optionally zero-padded to `pad_width`) into exact
    /// `\p{N}{1,3}` left-to-right token IDs. Returns `false` if out of range or any chunk is missing.
    pub fn encode_number(&self, val: i64, pad_width: Option<usize>, out: &mut Vec<u32>) -> bool {
        if !(0..=999_999).contains(&val) {
            return false;
        }
        let mut raw = [0u8; 6];
        let mut n = val;
        let mut raw_len = 0usize;
        if n == 0 {
            raw[0] = b'0';
            raw_len = 1;
        } else {
            while n > 0 {
                raw[raw_len] = b'0' + (n % 10) as u8;
                n /= 10;
                raw_len += 1;
            }
            raw[..raw_len].reverse();
        }
        let target_len = pad_width.unwrap_or(0).clamp(raw_len, 6);
        let mut buf = [b'0'; 6];
        buf[target_len - raw_len..target_len].copy_from_slice(&raw[..raw_len]);
        let s = &buf[..target_len];

        let start_out = out.len();
        for chunk in s.chunks(3) {
            let Some(key) = Self::key_from_bytes(chunk) else {
                out.truncate(start_out);
                return false;
            };
            let Some(&tok) = self.str_to_tok.get(&key) else {
                out.truncate(start_out);
                return false;
            };
            out.push(tok);
        }
        !out[start_out..].is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RecItem {
    Tok(u32),
    Num { val: i64, pad_width: Option<u8> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotRule {
    ConstTok(u32),
    /// `(next_step1, next_step2)` for period-2 cycling non-digit token slots.
    Cycle2Tok(u32, u32),
    /// `(next_step1, next_step2, next_step3)` for period-3 cycling non-digit token slots.
    Cycle3Tok(u32, u32, u32),
    NumField,
    Wildcard,
}

#[inline]
fn sam_max_m_env() -> usize {
    static MAX_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_M.get_or_init(|| {
        std::env::var("INKLING_SAM_MAX_M")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(MAX_SAM_VERIFY_M)
            .clamp(8, MAX_SAM_VERIFY_M)
    })
}

#[inline]
fn sam_record_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("INKLING_SAM_RECORD")
                .unwrap_or_else(|_| "1".to_string())
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

fn sam_match_depth_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("INKLING_SAM_MATCH_DEPTH")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

fn sam_relax_cont_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("INKLING_SAM_RELAX_CONT")
            .map(|v| v.trim() == "1")
            .unwrap_or(false)
    })
}

/// Read-once env toggle for `A1` short-span (`span >= 3-4`) ContextSuffixAutomaton boost + prompt-copy rescue.
#[inline]
fn sam_short_boost_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("INKLING_SAM_SHORT_BOOST")
            .ok()
            .as_deref()
            == Some("1")
    })
}

/// A1: Lossless short-span (`span >= 4`, or `>= 3` when margin `< 2.0`) suffix boost
/// and low-confidence prompt-copy rescue using read-only `ContextSuffixAutomaton`.
/// Exact greedy target verification guarantees identical output (`diff=None`).
fn apply_sam_short_boost(
    csam: &crate::suffix_automaton::ContextSuffixAutomaton,
    anchor_tok: u32,
    draft_block: &mut [u32; MAX_SAM_VERIFY_M],
    raw_probs: &[f32; 7],
    raw_margins: &[f32; 7],
    eff_probs: &mut [f32; 7],
) -> usize {
    let mut prefix = [0u32; 8];
    prefix[0] = anchor_tok;
    let mut copy_buf = [0u32; 4];
    let mut touched = 0usize;

    for k in 1..8usize {
        let slot = k - 1;
        let (n_prop, mlen) = csam.propose_after(&prefix[..k], 3, &mut copy_buf);
        if n_prop == 0 {
            prefix[k] = draft_block[k];
            continue;
        }
        let copy_tok = copy_buf[0];
        let raw_p = if raw_probs[slot].is_finite() {
            raw_probs[slot].clamp(0.0, 1.0)
        } else {
            0.0
        };
        let marg = if raw_margins[slot].is_finite() {
            raw_margins[slot]
        } else {
            0.0
        };

        if draft_block[k] == copy_tok && (mlen >= 4 || (mlen == 3 && marg < 2.0)) {
            let floor = (0.70 + 0.05 * (mlen.saturating_sub(3).min(5) as f32)).min(0.94);
            if eff_probs[slot] < floor {
                eff_probs[slot] = floor;
                touched += 1;
            }
            prefix[k] = copy_tok;
        } else if mlen >= 4 && raw_p < 0.45 && marg < 1.8 {
            draft_block[k] = copy_tok;
            let rescue_p = if mlen >= 6 {
                0.55
            } else if mlen >= 5 {
                0.45
            } else {
                0.35
            };
            eff_probs[slot] = rescue_p;
            touched += 1;
            for j in 1..n_prop {
                let kk = k + j;
                if kk >= 8 {
                    break;
                }
                let s2 = kk - 1;
                let rp2 = if raw_probs[s2].is_finite() {
                    raw_probs[s2].clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let mg2 = if raw_margins[s2].is_finite() {
                    raw_margins[s2]
                } else {
                    0.0
                };
                if draft_block[kk] != copy_buf[j] && rp2 < 0.50 && mg2 < 2.0 {
                    draft_block[kk] = copy_buf[j];
                    eff_probs[s2] = eff_probs[s2].max(rescue_p);
                }
            }
            break;
        } else {
            prefix[k] = draft_block[k];
        }
    }
    touched
}

/// Fast O(1) hash-indexed 12-gram rolling suffix matcher (SAM-64) plus a strictly-verified
/// schema-free repeating-record predictor supporting cycling enums, bounded wildcards, and
/// linear/quadratic counters (R20.9d).
///
/// NOTE: `gram4` is NEVER used for standalone verbatim matching or low-confidence neural
/// extension — ONLY to propose candidate periods for `match_repeating_record_16`.
#[derive(Debug, Default)]
pub struct RollingSuffixMatcher {
    /// Stores up to 8 recent exclusive end indices per 12-gram hash (`[oldest..newest]`).
    gram12: HashMap<u64, [usize; 8]>,
    /// Stores up to 8 recent exclusive end indices per 4-gram hash (period proposals ONLY).
    gram4: HashMap<u64, [usize; 8]>,
    /// Stores up to 8 recent exclusive end indices per digit-masked 4-gram hash (period proposals ONLY).
    masked_gram4: HashMap<u64, [usize; 8]>,
    indexed_len: usize,
}

impl RollingSuffixMatcher {
    #[inline]
    fn mask_tok(tok: u32, digits: &DigitCodec) -> u32 {
        if digits.is_digit_tok(tok) {
            u32::MAX
        } else {
            tok
        }
    }

    #[inline]
    fn mask_slice4(pat: &[u32], digits: &DigitCodec) -> [u32; 4] {
        [
            Self::mask_tok(pat[0], digits),
            Self::mask_tok(pat[1], digits),
            Self::mask_tok(pat[2], digits),
            Self::mask_tok(pat[3], digits),
        ]
    }
    pub fn new() -> Self {
        Self::default()
    }

    /// Maximum SAM verify width enabled for verified 12-gram / repeating-record hits (`MAX_SAM_VERIFY_M = 16`).
    /// DFlash2 neural drafting remains capped at `MAX_VERIFY_M = 8`.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub const fn max_sam_verify_m() -> usize {
        MAX_SAM_VERIFY_M
    }

    #[inline]
    fn hash_slice(tokens: &[u32]) -> u64 {
        let mut h: u64 = 0x9e37_79b9_7f4a_7c15u64;
        for &t in tokens {
            let mut x = (t as u64).wrapping_add(0x9e37_79b9_7f4a_7c15u64);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11ebu64);
            x ^= x >> 31;
            h = h.rotate_left(13).wrapping_mul(0x517c_c1b7_2722_0a95u64) ^ x;
        }
        h
    }

    #[inline]
    fn push_occ(map: &mut HashMap<u64, [usize; 8]>, h: u64, end: usize) {
        map.entry(h)
            .and_modify(|slot| {
                if slot[7] != end {
                    slot.copy_within(1..8, 0);
                    slot[7] = end;
                }
            })
            .or_insert([0, 0, 0, 0, 0, 0, 0, end]);
    }

    /// Incrementally index newly finalized 12-gram suffixes (and bounded tail 4-grams for
    /// repeating-record period proposals) in `history` up to `history.len()`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn sync_history(&mut self, history: &[u32]) {
        self.sync_history_with_digits(history, None);
    }

    /// Like `sync_history`, additionally populating `masked_gram4` when `digits` is provided.
    pub fn sync_history_with_digits(&mut self, history: &[u32], digits: Option<&DigitCodec>) {
        let target = history.len();
        if target <= self.indexed_len {
            return;
        }
        while self.indexed_len < target {
            let end = self.indexed_len + 1; // exclusive end
            if end >= 12 {
                let h12 = Self::hash_slice(&history[end - 12..end]);
                Self::push_occ(&mut self.gram12, h12, end);
            }
            if end >= 4 && target - end <= 4096 {
                let s4 = &history[end - 4..end];
                let h4 = Self::hash_slice(s4);
                Self::push_occ(&mut self.gram4, h4, end);
                if let Some(dc) = digits {
                    let mpat = Self::mask_slice4(s4, dc);
                    if mpat.iter().any(|&x| x != u32::MAX) {
                        let hm = Self::hash_slice(&mpat);
                        Self::push_occ(&mut self.masked_gram4, hm, end);
                    }
                }
            }
            self.indexed_len = end;
        }
    }

    /// Parse `history[start..end]` into a sequence of structural tokens and contiguous digit runs.
    /// Returns `None` if any digit run exceeds 6 decimal digits (cannot be predicted safely).
    fn parse_items(tokens: &[u32], digits: &DigitCodec, out: &mut Vec<RecItem>) -> bool {
        out.clear();
        let mut i = 0usize;
        while i < tokens.len() {
            if digits.is_digit_tok(tokens[i]) {
                let mut val: i64 = 0;
                let mut total_len = 0usize;
                let mut first_byte: Option<u8> = None;
                while i < tokens.len() {
                    if let Some((bs, _)) = digits.get_digits(tokens[i]) {
                        if total_len + bs.len() > 6 {
                            return false;
                        }
                        for &b in bs {
                            if first_byte.is_none() {
                                first_byte = Some(b);
                            }
                            val = val * 10 + (b - b'0') as i64;
                        }
                        total_len += bs.len();
                        i += 1;
                    } else {
                        break;
                    }
                }
                let pad_width = if total_len >= 2 && first_byte == Some(b'0') {
                    Some(total_len as u8)
                } else {
                    None
                };
                out.push(RecItem::Num { val, pad_width });
            } else {
                out.push(RecItem::Tok(tokens[i]));
                i += 1;
            }
        }
        true
    }

    /// Extrapolate a numeric field `s >= 1` records ahead from consecutive values (oldest -> newest).
    /// Supports verified linear (`d1` constant across >=2 deltas) and quadratic (`d2` constant across
    /// >=2 second deltas) recurrences, or matching a verified single delta only for the tail check.
    #[inline]
    fn predict_num_field(vals: &[i64], step: i64) -> Option<i64> {
        let n = vals.len();
        if n < 3 {
            return None;
        }
        let last = vals[n - 1];
        let d1_prev = vals[n - 1] - vals[n - 2];
        let d1_prev2 = vals[n - 2] - vals[n - 3];
        if d1_prev == d1_prev2 && d1_prev.abs() <= 1000 {
            let next = last.checked_add(d1_prev.checked_mul(step)?)?;
            return (0..=999_999).contains(&next).then_some(next);
        }
        if n >= 4 {
            let d1_prev3 = vals[n - 3] - vals[n - 4];
            let d2_a = d1_prev - d1_prev2;
            let d2_b = d1_prev2 - d1_prev3;
            if d2_a == d2_b && d2_a.abs() <= 100 {
                // next = last + step * d1_prev + step * (step + 1) / 2 * d2_a
                let tri = step.checked_mul(step + 1)? / 2;
                let term1 = step.checked_mul(d1_prev)?;
                let term2 = tri.checked_mul(d2_a)?;
                let next = last.checked_add(term1)?.checked_add(term2)?;
                return (0..=999_999).contains(&next).then_some(next);
            }
        }
        None
    }

    /// Portions of the opt-in `WideStructured` V2 anchor fallback below are adapted
/// from `chafreaky/spark-plug` (`4d9ee1bf`, Apache License 2.0),
/// `src/inkling_engine/wide_drafter.rs`. See `THIRD_PARTY_NOTICES.md`.
/// Modifications: integrated with `RollingSuffixMatcher` / `DigitCodec`,
/// gated behind `INKLING_WIDE_STRUCT_V2=0/1` (default `1`, `=0` kill-switch).
#[inline]
fn wide_struct_v2_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| {
        !matches!(
            std::env::var("INKLING_WIDE_STRUCT_V2").as_deref(),
            Ok("0") | Ok("false") | Ok("FALSE") | Ok("no")
        )
    })
}

/// LiteTree V2 MoE saturation verify cost model adapted from `chafreaky/spark-plug`
/// (`4d9ee1bf`, Apache License 2.0), `kernels/dactyl_dflash2_bridge.cu`:
/// `cost(m) = T0 + alpha * 128 * (1 - (120/128)^m)`.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn litetree_v2_cost_ms(m: usize, t0: f32, alpha: f32) -> f32 {
    let u_m = 128.0f32 * (1.0f32 - (120.0f32 / 128.0f32).powf(m as f32));
    t0 + alpha * u_m
}

/// LiteTree V2 high-confidence secondary-branch suppression check.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn litetree_v2_skip_secondary(top1_prob: f32, branch_thr: f32) -> bool {
    top1_prob >= branch_thr
}

/// LiteTree V2 calibrated edge probability (`p^conf_pow`).
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn litetree_v2_cal_prob(p_edge: f32, conf_pow: f32) -> f32 {
    if conf_pow > 0.0f32 && conf_pow != 1.0f32 {
        p_edge.clamp(0.0f32, 1.0f32).powf(conf_pow)
    } else {
        p_edge
    }
}

/// Schema-free repeating-record & linear/quadratic finite-difference predictor (R20.8a).
///
/// Finds a repeating structural template across 3–4 consecutive records separated by a
/// `gram4` anchor (period in `[5, 256]`, allowing ±2 token drift for digit-width growth like
/// `99 -> 100` or `961 -> 1024`). Requires 100% identical non-digit tokens (>= 4 structural
/// tokens, >= 60% of record) and at least one verified progressing numeric field.
/// Returns `Some((draft, total_m))` only when at least 7 continuation tokens can be synthesized.
pub fn match_repeating_record_16(
        &self,
        history: &[u32],
        anchor_tok: u32,
        digits: &DigitCodec,
        max_m: usize,
    ) -> Option<([u32; MAX_SAM_VERIFY_M], usize)> {
        if digits.tok_to_digits.is_empty() {
            return None;
        }
        let hlen = history.len();
        let cap_m = max_m.clamp(1, MAX_SAM_VERIFY_M);
        if hlen < 18 || cap_m < 8 {
            return None;
        }
        let cont_limit = cap_m - 1;

        // Collect anchor end candidates from recent tail (prefer rightmost non-digit 4-gram).
        let mut anchor_ends = [0usize; 6];
        let mut n_anchors = 0usize;
        let max_back = 10usize.min(hlen.saturating_sub(4));
        for back in 0..=max_back {
            let e = hlen - back;
            if e < 4 {
                break;
            }
            let pat = &history[e - 4..e];
            if pat.iter().any(|&t| !digits.is_digit_tok(t)) {
                anchor_ends[n_anchors] = e;
                n_anchors += 1;
                if n_anchors == anchor_ends.len() {
                    break;
                }
            }
        }
        if n_anchors == 0 {
            return None;
        }

        let mut recs: [Vec<RecItem>; 4] = [
            Vec::with_capacity(64),
            Vec::with_capacity(64),
            Vec::with_capacity(64),
            Vec::with_capacity(64),
        ];
        let mut tail_items: Vec<RecItem> = Vec::with_capacity(16);
        let mut rules: Vec<SlotRule> = Vec::with_capacity(64);
        let mut encoded: Vec<u32> = Vec::with_capacity(MAX_SAM_VERIFY_M);
        let mut best_draft: Option<([u32; MAX_SAM_VERIFY_M], usize)> = None;

        for &e0 in &anchor_ends[..n_anchors] {
            let pat = &history[e0 - 4..e0];
            let mpat = Self::mask_slice4(pat, digits);
            let h4 = Self::hash_slice(pat);
            let hm = Self::hash_slice(&mpat);
            let has_non_digit = mpat.iter().any(|&x| x != u32::MAX);
            // Gather collision-verified anchor positions strictly before e0 from both
            // exact gram4 and digit-masked masked_gram4 (deduplicated, newest-first).
            let mut occs = [0usize; 16];
            let mut n_occ = 0usize;
            if let Some(&ring) = self.gram4.get(&h4) {
                for &pos in ring.iter().rev() {
                    if pos >= 4 && pos < e0 && &history[pos - 4..pos] == pat && n_occ < occs.len() {
                        occs[n_occ] = pos;
                        n_occ += 1;
                    }
                }
            }
            if has_non_digit {
                if let Some(&ring) = self.masked_gram4.get(&hm) {
                    for &pos in ring.iter().rev() {
                        if pos >= 4
                            && pos < e0
                            && Self::mask_slice4(&history[pos - 4..pos], digits) == mpat
                            && !occs[..n_occ].contains(&pos)
                            && n_occ < occs.len()
                        {
                            occs[n_occ] = pos;
                            n_occ += 1;
                        }
                    }
                }
            }
            if n_occ < 2 {
                continue;
            }
            // Keep descending order (newest-first) when exact & masked hits merge.
            occs[..n_occ].sort_unstable_by(|a, b| b.cmp(a));
            // Try consecutive anchor chains starting at occs[i] (period p = e0 - occs[i]).
            for i in 0..n_occ {
                let e1 = occs[i];
                let p = e0 - e1;
                if !(4..=256).contains(&p) {
                    continue;
                }
                // Find e2 (approx e1 - p, allowing ±4 token drift for digit width changes) and optional e3.
                let mut e2 = 0usize;
                for &cand in &occs[i + 1..n_occ] {
                    let p2 = e1 - cand;
                    if p2 + 4 >= p && p + 4 >= p2 {
                        e2 = cand;
                        break;
                    }
                }
                if e2 == 0 {
                    continue;
                }
                let mut e3 = 0usize;
                for &cand in &occs[i + 2..n_occ] {
                    if cand < e2 {
                        let p3 = e2 - cand;
                        if p3 + 4 >= p && p + 4 >= p3 {
                            e3 = cand;
                            break;
                        }
                    }
                }
                // Parse full records:
                //   rec0 = [e1, e0) (most recent complete record ending at e0)
                //   rec1 = [e2, e1)
                //   rec2 = [e3, e2) (optional 3rd complete record for quadratic verification)
                //   tail = [e0, hlen) (partial current record after anchor e0)
                if !Self::parse_items(&history[e1..e0], digits, &mut recs[0])
                    || !Self::parse_items(&history[e2..e1], digits, &mut recs[1])
                {
                    continue;
                }
                let n_complete = if e3 != 0 && Self::parse_items(&history[e3..e2], digits, &mut recs[2]) {
                    3usize
                } else {
                    2usize
                };
                if !Self::parse_items(&history[e0..hlen], digits, &mut tail_items) {
                    continue;
                }
                let rlen = recs[0].len();
                let min_rlen = if n_complete >= 3 { 4 } else { 5 };
                if rlen < min_rlen {
                    continue;
                }
                if recs[1].len() != rlen {
                    if let Some((v_draft, v_m)) = Self::match_varlen_record(
                        &recs[0],
                        &recs[1],
                        (n_complete >= 3).then_some(&recs[2]),
                        &tail_items,
                        anchor_tok,
                        digits,
                        cap_m,
                    ) {
                        if best_draft.is_none_or(|(_, bm)| v_m > bm) {
                            best_draft = Some((v_draft, v_m));
                            if v_m == cap_m {
                                return best_draft;
                            }
                        }
                    }
                    continue;
                }
                if n_complete >= 3 && recs[2].len() != rlen {
                    continue;
                }
                if tail_items.len() >= rlen {
                    continue;
                }
                // Optional 4th older anchor strictly for quadratic check inside synthesis.
                let mut has_r3 = false;
                if n_complete >= 3 {
                    let est_start = e3.saturating_sub(p + 4);
                    for back in est_start..e3.saturating_sub(3) {
                        let s4 = &history[back..back + 4];
                        let anchor_ok = s4 == pat
                            || (has_non_digit && Self::mask_slice4(s4, digits) == mpat);
                        if anchor_ok && (e3 - (back + 4)) + 4 >= p && p + 4 >= (e3 - (back + 4)) {
                            if Self::parse_items(&history[back + 4..e3], digits, &mut recs[3])
                                && recs[3].len() == rlen
                            {
                                has_r3 = true;
                            }
                            break;
                        }
                    }
                }

                // Classify each record slot: ConstTok, Cycle2Tok, Cycle3Tok, NumField, or bounded Wildcard.
                let mut struct_toks = 0usize;
                let mut cycle_toks = 0usize;
                let mut wildcards = 0usize;
                let mut progressing_nums = 0usize;
                let mut ok = true;
                let max_wildcards = if rlen <= 4 { 0 } else { rlen / 4 };
                rules.clear();
                for idx in 0..rlen {
                    let a = recs[0][idx];
                    let b = recs[1][idx];
                    match (a, b) {
                        (RecItem::Tok(ta), RecItem::Tok(tb)) => {
                            if ta == tb {
                                if n_complete >= 3 && recs[2][idx] != RecItem::Tok(ta) {
                                    // Period-2? No, r2 != r0=r1 => treat as Wildcard if budget allows.
                                    if wildcards < max_wildcards {
                                        wildcards += 1;
                                        rules.push(SlotRule::Wildcard);
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                } else {
                                    struct_toks += 1;
                                    rules.push(SlotRule::ConstTok(ta));
                                }
                            } else if n_complete >= 3 {
                                if let RecItem::Tok(tc) = recs[2][idx] {
                                    if ta == tc && (!has_r3 || recs[3][idx] == RecItem::Tok(tb)) {
                                        // Chronological: [r3=tb], r2=ta, r1=tb, r0=ta -> step1=tb, step2=ta
                                        struct_toks += 1;
                                        cycle_toks += 1;
                                        rules.push(SlotRule::Cycle2Tok(tb, ta));
                                    } else if has_r3 {
                                        if let RecItem::Tok(td) = recs[3][idx] {
                                            if ta == td && ta != tb && tb != tc && ta != tc {
                                                // Chronological: r3=ta, r2=tc, r1=tb, r0=ta -> step1=tc, step2=tb, step3=ta
                                                struct_toks += 1;
                                                cycle_toks += 1;
                                                rules.push(SlotRule::Cycle3Tok(tc, tb, ta));
                                            } else if wildcards < max_wildcards {
                                                wildcards += 1;
                                                rules.push(SlotRule::Wildcard);
                                            } else {
                                                ok = false;
                                                break;
                                            }
                                        } else if wildcards < max_wildcards {
                                            wildcards += 1;
                                            rules.push(SlotRule::Wildcard);
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    } else if wildcards < max_wildcards {
                                        wildcards += 1;
                                        rules.push(SlotRule::Wildcard);
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                } else if wildcards < max_wildcards {
                                    wildcards += 1;
                                    rules.push(SlotRule::Wildcard);
                                } else {
                                    ok = false;
                                    break;
                                }
                            } else if wildcards < max_wildcards {
                                wildcards += 1;
                                rules.push(SlotRule::Wildcard);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        (RecItem::Num { val: va, .. }, RecItem::Num { val: vb, .. }) => {
                            if n_complete >= 3 {
                                let RecItem::Num { val: vc, .. } = recs[2][idx] else {
                                    if wildcards < max_wildcards {
                                        wildcards += 1;
                                        rules.push(SlotRule::Wildcard);
                                        continue;
                                    }
                                    ok = false;
                                    break;
                                };
                                let mut vals = [vc, vb, va, 0];
                                let mut nv = 3usize;
                                if has_r3 {
                                    if let RecItem::Num { val: vd, .. } = recs[3][idx] {
                                        vals = [vd, vc, vb, va];
                                        nv = 4;
                                    }
                                }
                                if Self::predict_num_field(&vals[..nv], 1).is_none() {
                                    if wildcards < max_wildcards {
                                        wildcards += 1;
                                        rules.push(SlotRule::Wildcard);
                                        continue;
                                    }
                                    ok = false;
                                    break;
                                }
                                if va != vb || vb != vc {
                                    progressing_nums += 1;
                                }
                                rules.push(SlotRule::NumField);
                            } else {
                                let d1 = va - vb;
                                if d1.abs() > 1000 {
                                    if wildcards < max_wildcards {
                                        wildcards += 1;
                                        rules.push(SlotRule::Wildcard);
                                        continue;
                                    }
                                    ok = false;
                                    break;
                                }
                                if d1 != 0 {
                                    progressing_nums += 1;
                                }
                                rules.push(SlotRule::NumField);
                            }
                        }
                        _ => {
                            if wildcards < max_wildcards {
                                wildcards += 1;
                                rules.push(SlotRule::Wildcard);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                let min_struct = if n_complete >= 3 && wildcards == 0 && progressing_nums >= 1 {
                    2
                } else {
                    4
                };
                if !ok
                    || struct_toks < min_struct
                    || struct_toks * 2 < rlen
                    || (wildcards > 0 && struct_toks * 3 < rlen * 2)
                    || (wildcards > 0 && n_complete < 3)
                    || (progressing_nums == 0 && cycle_toks == 0)
                {
                    continue;
                }

                // Also verify the partial tail [e0, hlen) matches the predicted next record prefix!
                for (idx, &ti) in tail_items.iter().enumerate() {
                    match rules[idx] {
                        SlotRule::ConstTok(t0) => {
                            if ti != RecItem::Tok(t0) {
                                ok = false;
                                break;
                            }
                        }
                        SlotRule::Cycle2Tok(next1, _) => {
                            if ti != RecItem::Tok(next1) {
                                ok = false;
                                break;
                            }
                        }
                        SlotRule::Cycle3Tok(next1, _, _) => {
                            if ti != RecItem::Tok(next1) {
                                ok = false;
                                break;
                            }
                        }
                        SlotRule::Wildcard => {}
                        SlotRule::NumField => {
                            let (
                                RecItem::Num { val: vt, .. },
                                RecItem::Num { val: v0, .. },
                                RecItem::Num { val: v1, .. },
                            ) = (ti, recs[0][idx], recs[1][idx])
                            else {
                                ok = false;
                                break;
                            };
                            let expected = if n_complete >= 3 {
                                let RecItem::Num { val: v2, .. } = recs[2][idx] else {
                                    ok = false;
                                    break;
                                };
                                let mut vals = [v2, v1, v0, 0];
                                let mut nv = 3usize;
                                if has_r3 {
                                    if let RecItem::Num { val: v3, .. } = recs[3][idx] {
                                        vals = [v3, v2, v1, v0];
                                        nv = 4;
                                    }
                                }
                                Self::predict_num_field(&vals[..nv], 1)
                            } else {
                                Some(v0 + (v0 - v1))
                            };
                            if expected != Some(vt) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if !ok {
                    continue;
                }

                // Synthesize up to `cont_limit` continuation tokens starting at `tail_items.len()`,
                // stopping cleanly at the first `Wildcard`.
                encoded.clear();
                let mut cur_idx = tail_items.len();
                let mut rec_step = 1i64;
                while encoded.len() < cont_limit {
                    match rules[cur_idx] {
                        SlotRule::ConstTok(t) => encoded.push(t),
                        SlotRule::Cycle2Tok(s1, s2) => {
                            encoded.push(if rec_step % 2 == 1 { s1 } else { s2 });
                        }
                        SlotRule::Cycle3Tok(s1, s2, s3) => {
                            encoded.push(match (rec_step - 1) % 3 {
                                0 => s1,
                                1 => s2,
                                _ => s3,
                            });
                        }
                        SlotRule::Wildcard => break,
                        SlotRule::NumField => {
                            let (
                                RecItem::Num { val: v0, pad_width: pw0 },
                                RecItem::Num { val: v1, pad_width: pw1 },
                            ) = (recs[0][cur_idx], recs[1][cur_idx])
                            else {
                                break;
                            };
                            let pred = if n_complete >= 3 {
                                let RecItem::Num { val: v2, .. } = recs[2][cur_idx] else {
                                    break;
                                };
                                let mut vals = [v2, v1, v0, 0];
                                let mut nv = 3usize;
                                if has_r3 {
                                    if let RecItem::Num { val: v3, .. } = recs[3][cur_idx] {
                                        vals = [v3, v2, v1, v0];
                                        nv = 4;
                                    }
                                }
                                Self::predict_num_field(&vals[..nv], rec_step)
                            } else {
                                // Only 2 complete records: allow linear extrapolation with verified non-huge stride.
                                let d1 = v0 - v1;
                                (d1.abs() <= 1000)
                                    .then(|| v0.checked_add(d1.checked_mul(rec_step)?))
                                    .flatten()
                                    .filter(|&v| (0..=999_999).contains(&v))
                            };
                            let Some(next_val) = pred else {
                                break;
                            };
                            let pad = match (pw0, pw1) {
                                (Some(a), Some(b)) if a == b => Some(a as usize),
                                _ => None,
                            };
                            let before = encoded.len();
                            if !digits.encode_number(next_val, pad, &mut encoded) {
                                encoded.truncate(before);
                                break;
                            }
                        }
                    }
                    cur_idx += 1;
                    if cur_idx == rlen {
                        cur_idx = 0;
                        rec_step += 1;
                    }
                }
                let produced = encoded.len().min(cont_limit);
                if produced >= 7 {
                    let mut draft = [anchor_tok; MAX_SAM_VERIFY_M];
                    draft[1..1 + produced].copy_from_slice(&encoded[..produced]);
                    let total_m = 1 + produced;
                    if best_draft.is_none_or(|(_, bm)| total_m > bm) {
                        best_draft = Some((draft, total_m));
                        if total_m == cap_m {
                            return best_draft;
                        }
                    }
                }
            }
        }
        if Self::wide_struct_v2_enabled() {
            if let Some((v2_draft, v2_m)) =
                self.match_repeating_record_16_v2(history, anchor_tok, digits, cap_m)
            {
                if best_draft.is_none_or(|(_, bm)| v2_m > bm) {
                    best_draft = Some((v2_draft, v2_m));
                }
            }
        }
        best_draft
    }

    /// Opt-in `WideStructured` V2 repeating-record predictor (`INKLING_WIDE_STRUCT_V2=1`).
    ///
    /// Adapted from `chafreaky/spark-plug` (`4d9ee1bf`, Apache License 2.0),
    /// `src/inkling_engine/wide_drafter.rs`. Expands anchor search depth from `max_back=10`
    /// to `48` with 3-gram (`>= 2` structural), 2-gram (all structural), and 1-gram (structural,
    /// requiring 4-record confirmation + advancing numeric field) fallbacks, period drift `<= 6`,
    /// and record synthesis cap `step <= 80`. Every drafted token is still verified bit-exact
    /// by the unmodified target model.
    pub fn match_repeating_record_16_v2(
        &self,
        history: &[u32],
        anchor_tok: u32,
        digits: &DigitCodec,
        max_m: usize,
    ) -> Option<([u32; MAX_SAM_VERIFY_M], usize)> {
        if digits.tok_to_digits.is_empty() {
            return None;
        }
        let hlen = history.len();
        let cap_m = max_m.clamp(1, MAX_SAM_VERIFY_M);
        if hlen < 16 || cap_m < 8 {
            return None;
        }
        let cont_limit = cap_m - 1;
        let is_struct = |tok: u32| !digits.is_digit_tok(tok);

        // Collect (end, pattern_len) candidates across 3/2/1-gram structural anchors.
        let mut anchor_cands: Vec<(usize, usize)> = Vec::with_capacity(28);
        let scan_back3 = 48usize.min(hlen.saturating_sub(4));
        for back in 0..=scan_back3 {
            let e = hlen - back;
            if e < 3 {
                break;
            }
            let pat = &history[e - 3..e];
            if pat.iter().filter(|&&t| is_struct(t)).count() >= 2 {
                anchor_cands.push((e, 3));
                if anchor_cands.len() >= 12 {
                    break;
                }
            }
        }
        let scan_back2 = 24usize.min(hlen.saturating_sub(3));
        for back in 0..=scan_back2 {
            let e = hlen - back;
            if e < 2 {
                break;
            }
            let pat = &history[e - 2..e];
            if pat.iter().all(|&t| is_struct(t)) {
                anchor_cands.push((e, 2));
                if anchor_cands.len() >= 20 {
                    break;
                }
            }
        }
        let scan_back1 = 16usize.min(hlen.saturating_sub(2));
        for back in 0..=scan_back1 {
            let e = hlen - back;
            if e < 1 {
                break;
            }
            if is_struct(history[e - 1]) {
                anchor_cands.push((e, 1));
                if anchor_cands.len() >= 28 {
                    break;
                }
            }
        }
        if anchor_cands.is_empty() {
            return None;
        }

        let mut recs: [Vec<RecItem>; 4] = [
            Vec::with_capacity(64),
            Vec::with_capacity(64),
            Vec::with_capacity(64),
            Vec::with_capacity(64),
        ];
        let mut tail_items: Vec<RecItem> = Vec::with_capacity(32);
        let mut rules: Vec<SlotRule> = Vec::with_capacity(64);
        let mut encoded: Vec<u32> = Vec::with_capacity(MAX_SAM_VERIFY_M);
        let mut best_draft: Option<([u32; MAX_SAM_VERIFY_M], usize)> = None;

        for (e0, plen) in anchor_cands {
            let pat = &history[e0 - plen..e0];
            // Find up to 4 prior occurrences of `pat` separated by [3, 256] tokens, drift <= 6.
            let mut ends = [0usize; 5];
            ends[0] = e0;
            let mut found = 1usize;
            let mut cur = e0;
            while found < 5 && cur >= plen + 3 {
                let min_p = cur.saturating_sub(256).max(plen);
                let max_p = cur.saturating_sub(3);
                let mut hit = None;
                let mut p = max_p;
                while p >= min_p {
                    if &history[p - plen..p] == pat {
                        hit = Some(p);
                        break;
                    }
                    if p == min_p {
                        break;
                    }
                    p -= 1;
                }
                if let Some(hp) = hit {
                    if found >= 2 {
                        let prev_per = ends[found - 2] - ends[found - 1];
                        let cur_per = cur - hp;
                        if prev_per.abs_diff(cur_per) > 6 {
                            break;
                        }
                    }
                    ends[found] = hp;
                    found += 1;
                    cur = hp;
                } else {
                    break;
                }
            }
            // Require at least 3 completed records (R2=[e3,e2), R1=[e2,e1), R0=[e1,e0)).
            if found < 4 {
                continue;
            }
            let (e1, e2, e3) = (ends[1], ends[2], ends[3]);
            if !Self::parse_items(&history[e1..e0], digits, &mut recs[0])
                || !Self::parse_items(&history[e2..e1], digits, &mut recs[1])
                || !Self::parse_items(&history[e3..e2], digits, &mut recs[2])
                || !Self::parse_items(&history[e0..hlen], digits, &mut tail_items)
            {
                continue;
            }
            let rlen = recs[0].len();
            if rlen < 3 || recs[1].len() != rlen || recs[2].len() != rlen || tail_items.len() >= rlen
            {
                continue;
            }
            let has_r3 = found >= 5
                && Self::parse_items(&history[ends[4]..e3], digits, &mut recs[3])
                && recs[3].len() == rlen;

            let mut struct_toks = 0usize;
            let mut progressing_nums = 0usize;
            let mut cycle_toks = 0usize;
            let mut ok = true;
            rules.clear();
            for idx in 0..rlen {
                match (recs[0][idx], recs[1][idx], recs[2][idx]) {
                    (RecItem::Tok(ta), RecItem::Tok(tb), RecItem::Tok(tc)) => {
                        if ta == tb && tb == tc {
                            struct_toks += 1;
                            rules.push(SlotRule::ConstTok(ta));
                        } else if ta == tc && has_r3 && recs[3][idx] == RecItem::Tok(tb) {
                            struct_toks += 1;
                            cycle_toks += 1;
                            rules.push(SlotRule::Cycle2Tok(tb, ta));
                        } else if has_r3 {
                            if let RecItem::Tok(td) = recs[3][idx] {
                                if ta == td && ta != tb && tb != tc && ta != tc {
                                    struct_toks += 1;
                                    cycle_toks += 1;
                                    rules.push(SlotRule::Cycle3Tok(tc, tb, ta));
                                } else {
                                    ok = false;
                                    break;
                                }
                            } else {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    (
                        RecItem::Num { val: va, .. },
                        RecItem::Num { val: vb, .. },
                        RecItem::Num { val: vc, .. },
                    ) => {
                        let mut vals = [vc, vb, va, 0];
                        let mut nv = 3usize;
                        if has_r3 {
                            if let RecItem::Num { val: vd, .. } = recs[3][idx] {
                                vals = [vd, vc, vb, va];
                                nv = 4;
                            }
                        }
                        if Self::predict_num_field(&vals[..nv], 1).is_none() {
                            ok = false;
                            break;
                        }
                        if va != vb || vb != vc {
                            progressing_nums += 1;
                        }
                        rules.push(SlotRule::NumField);
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            let min_fs = if plen <= 2 { 2 } else { 3 };
            if plen == 1 && (!has_r3 || progressing_nums == 0) {
                continue;
            }
            if !ok || struct_toks < min_fs || struct_toks * 2 < rlen || (progressing_nums == 0 && cycle_toks == 0) {
                continue;
            }

            // Synthesize step 1 and verify the partial current tail [e0, hlen) matches verbatim.
            encoded.clear();
            let mut cur_prefix_ok = true;
            for idx in 0..rlen {
                match rules[idx] {
                    SlotRule::ConstTok(t) => encoded.push(t),
                    SlotRule::Cycle2Tok(s1, _) => encoded.push(s1),
                    SlotRule::Cycle3Tok(s1, _, _) => encoded.push(s1),
                    SlotRule::Wildcard => {
                        cur_prefix_ok = false;
                        break;
                    }
                    SlotRule::NumField => {
                        let (
                            RecItem::Num { val: v0, pad_width: pw0 },
                            RecItem::Num { val: v1, pad_width: pw1 },
                            RecItem::Num { val: v2, .. },
                        ) = (recs[0][idx], recs[1][idx], recs[2][idx])
                        else {
                            cur_prefix_ok = false;
                            break;
                        };
                        let mut vals = [v2, v1, v0, 0];
                        let mut nv = 3usize;
                        if has_r3 {
                            if let RecItem::Num { val: v3, .. } = recs[3][idx] {
                                vals = [v3, v2, v1, v0];
                                nv = 4;
                            }
                        }
                        let Some(next_val) = Self::predict_num_field(&vals[..nv], 1) else {
                            cur_prefix_ok = false;
                            break;
                        };
                        let pad = match (pw0, pw1) {
                            (Some(a), Some(b)) if a == b => Some(a as usize),
                            _ => None,
                        };
                        if !digits.encode_number(next_val, pad, &mut encoded) {
                            cur_prefix_ok = false;
                            break;
                        }
                    }
                }
            }
            let cur_prefix = &history[e0..hlen];
            if !cur_prefix_ok || cur_prefix.len() > encoded.len() || &encoded[..cur_prefix.len()] != cur_prefix {
                continue;
            }

            // Keep continuation after the matched tail prefix, then synthesize steps 2..=80.
            let mut synth: Vec<u32> = Vec::with_capacity(cont_limit + 32);
            synth.extend_from_slice(&encoded[cur_prefix.len()..]);
            let mut rec_step = 2i64;
            while synth.len() < cont_limit && rec_step <= 80 {
                let mut step_ok = true;
                let before_step = synth.len();
                for idx in 0..rlen {
                    match rules[idx] {
                        SlotRule::ConstTok(t) => synth.push(t),
                        SlotRule::Cycle2Tok(s1, s2) => {
                            synth.push(if rec_step % 2 == 1 { s1 } else { s2 });
                        }
                        SlotRule::Cycle3Tok(s1, s2, s3) => {
                            synth.push(match (rec_step - 1) % 3 {
                                0 => s1,
                                1 => s2,
                                _ => s3,
                            });
                        }
                        SlotRule::Wildcard => {
                            step_ok = false;
                            break;
                        }
                        SlotRule::NumField => {
                            let (
                                RecItem::Num { val: v0, pad_width: pw0 },
                                RecItem::Num { val: v1, pad_width: pw1 },
                                RecItem::Num { val: v2, .. },
                            ) = (recs[0][idx], recs[1][idx], recs[2][idx])
                            else {
                                step_ok = false;
                                break;
                            };
                            let mut vals = [v2, v1, v0, 0];
                            let mut nv = 3usize;
                            if has_r3 {
                                if let RecItem::Num { val: v3, .. } = recs[3][idx] {
                                    vals = [v3, v2, v1, v0];
                                    nv = 4;
                                }
                            }
                            let Some(next_val) = Self::predict_num_field(&vals[..nv], rec_step) else {
                                step_ok = false;
                                break;
                            };
                            let pad = match (pw0, pw1) {
                                (Some(a), Some(b)) if a == b => Some(a as usize),
                                _ => None,
                            };
                            if !digits.encode_number(next_val, pad, &mut synth) {
                                step_ok = false;
                                break;
                            }
                        }
                    }
                    if synth.len() >= cont_limit {
                        break;
                    }
                }
                if !step_ok {
                    synth.truncate(before_step);
                    break;
                }
                rec_step += 1;
            }
            let produced = synth.len().min(cont_limit);
            if produced >= 7 {
                let mut draft = [anchor_tok; MAX_SAM_VERIFY_M];
                draft[1..1 + produced].copy_from_slice(&synth[..produced]);
                let total_m = 1 + produced;
                if best_draft.is_none_or(|(_, bm)| total_m > bm) {
                    best_draft = Some((draft, total_m));
                    if total_m == cap_m {
                        return best_draft;
                    }
                }
            }
        }
        best_draft
    }

    /// R211: Delimiter-aligned variable-length record predictor.
    /// When consecutive records have differing lengths (e.g., variable-length strings or descriptions),
    /// matches a >= 3-token structural tail suffix inside `rec0` and `rec1` and emits deterministic
    /// tokens/linear-counter fields immediately following that suffix (wrapping cleanly across record
    /// boundaries while both records agree).
    #[allow(clippy::too_many_arguments)]
    fn match_varlen_record(
        rec0: &[RecItem],
        rec1: &[RecItem],
        rec2: Option<&Vec<RecItem>>,
        tail_items: &[RecItem],
        anchor_tok: u32,
        digits: &DigitCodec,
        cap_m: usize,
    ) -> Option<([u32; MAX_SAM_VERIFY_M], usize)> {
        if rec0.len() < 8 || rec1.len() < 8 || cap_m < 8 {
            return None;
        }
        let cont_limit = cap_m - 1;
        // Require a trailing structural suffix of >= 3 consecutive non-digit tokens in tail_items.
        if tail_items.len() < 3 {
            return None;
        }
        let t_suf = &tail_items[tail_items.len() - 3..];
        if !t_suf.iter().all(|it| matches!(it, RecItem::Tok(_))) {
            return None;
        }
        // Find rightmost occurrence of t_suf inside rec0 and rec1.
        let find_suffix_end = |rec: &[RecItem]| -> Option<usize> {
            if rec.len() < 3 {
                return None;
            }
            (3..=rec.len()).rev().find(|&e| &rec[e - 3..e] == t_suf)
        };
        let p0 = find_suffix_end(rec0)?;
        let p1 = find_suffix_end(rec1)?;
        let p2_opt = rec2.and_then(|r2| find_suffix_end(r2.as_slice()));

        let mut encoded: Vec<u32> = Vec::with_capacity(cont_limit);
        let mut i0 = p0;
        let mut i1 = p1;
        let mut i2_opt = p2_opt;
        let mut wrapped = false;
        let mut matched_struct = 3usize; // trailing 3 structural anchor tokens

        while encoded.len() < cont_limit {
            if i0 >= rec0.len() || i1 >= rec1.len() {
                if !wrapped && i0 == rec0.len() && i1 == rec1.len() {
                    i0 = 0;
                    i1 = 0;
                    if let Some(r2) = rec2 {
                        i2_opt = if i2_opt == Some(r2.len()) { Some(0) } else { None };
                    }
                    wrapped = true;
                } else {
                    break;
                }
            }
            match (rec0[i0], rec1[i1]) {
                (RecItem::Tok(t0), RecItem::Tok(t1)) if t0 == t1 => {
                    if let (Some(r2), Some(i2)) = (rec2, i2_opt) {
                        if i2 >= r2.len() || r2[i2] != RecItem::Tok(t0) {
                            break;
                        }
                    }
                    encoded.push(t0);
                    matched_struct += 1;
                }
                (RecItem::Num { val: v0, pad_width: pw0 }, RecItem::Num { val: v1, pad_width: pw1 }) => {
                    let d1 = v0 - v1;
                    if d1.abs() > 1000 {
                        break;
                    }
                    if let (Some(r2), Some(i2)) = (rec2, i2_opt) {
                        if i2 >= r2.len() {
                            break;
                        }
                        if let RecItem::Num { val: v2, .. } = r2[i2] {
                            if v1 - v2 != d1 {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    let step = if wrapped { 2i64 } else { 1i64 };
                    let Some(next_val) = d1
                        .checked_mul(step)
                        .and_then(|off| v0.checked_add(off))
                        .filter(|&v| (0..=999_999).contains(&v))
                    else {
                        break;
                    };
                    let pad = match (pw0, pw1) {
                        (Some(a), Some(b)) if a == b => Some(a as usize),
                        _ => None,
                    };
                    let before = encoded.len();
                    if !digits.encode_number(next_val, pad, &mut encoded) {
                        encoded.truncate(before);
                        break;
                    }
                }
                _ => break,
            }
            i0 += 1;
            i1 += 1;
            i2_opt = i2_opt.map(|v| v + 1);
        }

        let produced = encoded.len().min(cont_limit);
        if produced >= 7 && matched_struct >= 4 {
            let mut draft = [anchor_tok; MAX_SAM_VERIFY_M];
            draft[1..1 + produced].copy_from_slice(&encoded[..produced]);
            Some((draft, 1 + produced))
        } else {
            None
        }
    }

    /// Query strict 12-gram suffix match against `history` (excluding self at `history.len()`).
    pub fn match_draft_16(
        &self,
        history: &[u32],
        anchor_tok: u32,
        max_m: usize,
    ) -> Option<([u32; MAX_SAM_VERIFY_M], usize)> {
        let hlen = history.len();
        let cap_m = max_m.clamp(1, MAX_SAM_VERIFY_M);
        if hlen < 19 || cap_m < 2 {
            return None;
        }
        let max_cont = cap_m - 1;
        let order = 12usize;
        let use_depth = sam_match_depth_enabled();
        let use_relax = sam_relax_cont_enabled();
        self.match_draft_16_inner(history, anchor_tok, max_cont, order, use_depth, use_relax)
    }

    fn match_draft_16_inner(
        &self,
        history: &[u32],
        anchor_tok: u32,
        max_cont: usize,
        order: usize,
        use_depth: bool,
        use_relax: bool,
    ) -> Option<([u32; MAX_SAM_VERIFY_M], usize)> {
        if max_cont == 0 {
            return None;
        }
        let hlen = history.len();
        let min_cont = if use_relax && max_cont < 7 {
            2.min(max_cont)
        } else {
            7
        };
        if hlen < order + min_cont {
            return None;
        }
        let pat = &history[hlen - order..hlen];
        let h = Self::hash_slice(pat);
        if let Some(&ring) = self.gram12.get(&h) {
            let mut best_end: Option<usize> = None;
            let mut best_cont = 0usize;
            let mut best_depth = 0usize;
            for &cand_end in ring.iter().rev() {
                if cand_end >= order
                    && cand_end < hlen
                    && cand_end + min_cont <= hlen
                    && &history[cand_end - order..cand_end] == pat
                {
                    let cont = (hlen - cand_end).min(max_cont);
                    if use_depth {
                        let max_extra = (cand_end - order).min(hlen - order).min(64);
                        let mut extra = 0usize;
                        while extra < max_extra
                            && history[cand_end - order - 1 - extra]
                                == history[hlen - order - 1 - extra]
                        {
                            extra += 1;
                        }
                        let depth = order + extra;
                        if depth > best_depth || (depth == best_depth && cont > best_cont) {
                            best_depth = depth;
                            best_cont = cont;
                            best_end = Some(cand_end);
                        }
                    } else if cont > best_cont {
                        best_cont = cont;
                        best_end = Some(cand_end);
                        if cont == max_cont {
                            break;
                        }
                    }
                }
            }
            if let Some(cand_end) = best_end {
                let mut draft = [anchor_tok; MAX_SAM_VERIFY_M];
                for k in 0..best_cont {
                    draft[k + 1] = history[cand_end + k];
                }
                return Some((draft, 1 + best_cont));
            }
        }
        None
    }

    /// Neural-prefix continuation retrieval + conservative `Graft` (`arXiv:2605.20104`):
    /// After DFlash2 drafts `[anchor, d1..d7]`, probe `gram12` on tentative prefixes
    /// `[..history_tail, d1..dk]` (`k = 1..=7`) while the neural prefix stays confident.
    /// Additionally, when `raw_p >= 0.80 && cum_prob >= 0.50` and `digits` is provided,
    /// probe `match_repeating_record_16` on the tentative tail (keeping Prose M_avg unbloated).
    /// When a match extends total draft length beyond 8 (up to `min(max_m, 16)`), returns
    /// `(extended_draft, valid_m, extended_probs)`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn extend_neural_draft_16(
        &self,
        history: &[u32],
        neural_draft: &[u32; 8],
        pos_probs: Option<&[f32]>,
        pos_margins: Option<&[f32]>,
        use_calibrated: bool,
        max_m: usize,
    ) -> Option<([u32; MAX_SAM_VERIFY_M], usize, [f32; MAX_SAM_VERIFY_M - 1])> {
        self.extend_neural_draft_16_with_digits(
            history,
            neural_draft,
            pos_probs,
            pos_margins,
            use_calibrated,
            None,
            max_m,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn extend_neural_draft_16_with_digits(
        &self,
        history: &[u32],
        neural_draft: &[u32; 8],
        pos_probs: Option<&[f32]>,
        pos_margins: Option<&[f32]>,
        use_calibrated: bool,
        digits: Option<&DigitCodec>,
        max_m: usize,
    ) -> Option<([u32; MAX_SAM_VERIFY_M], usize, [f32; MAX_SAM_VERIFY_M - 1])> {
        let hlen = history.len();
        let cap_m = max_m.clamp(1, MAX_SAM_VERIFY_M);
        if hlen < 11 || cap_m <= 8 {
            return None;
        }
        const ORDER: usize = 12;
        let mut cum_prob = 1.0f64;
        let mut base_probs = [0.0f32; 7];
        for i in 0..7 {
            let raw_p = pos_probs
                .and_then(|ps| ps.get(i).copied())
                .filter(|p| p.is_finite())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            let marg = pos_margins
                .and_then(|ms| ms.get(i).copied())
                .filter(|m| m.is_finite())
                .unwrap_or(0.0);
            base_probs[i] = if use_calibrated {
                calibrate_draft_slot_prob(i, raw_p, marg) as f32
            } else {
                raw_p
            };
        }

        let mut graft_buf: Vec<u32> = Vec::new();
        for k in 1..=7usize {
            let raw_p = pos_probs
                .and_then(|ps| ps.get(k - 1).copied())
                .filter(|p| p.is_finite())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            cum_prob *= base_probs[k - 1] as f64;
            if cum_prob < 0.30 {
                break;
            }
            let need_cont = (9usize).saturating_sub(k + 1); // total length > 8
            let max_cont = cap_m - (k + 1);
            // Cap non-record gram12 neural extensions to M <= 16 to avoid Code overshoot.
            let gram_max_cont = cap_m.min(MAX_GRAM12_EXT_M).saturating_sub(k + 1);

            let mut best_end: Option<usize> = None;
            let mut best_cont = 0usize;

            // 12-gram-only collision-verified continuation match (gated on raw_p >= 0.70 && cum_prob >= 0.35).
            if raw_p >= 0.70 && cum_prob >= 0.35 && hlen + k >= ORDER && gram_max_cont >= need_cont {
                let hist_take = ORDER - k;
                let mut pat = [0u32; ORDER];
                pat[..hist_take].copy_from_slice(&history[hlen - hist_take..hlen]);
                pat[hist_take..].copy_from_slice(&neural_draft[1..=k]);
                let h = Self::hash_slice(&pat);
                if let Some(&ring) = self.gram12.get(&h) {
                    for &cand_end in ring.iter().rev() {
                        if cand_end >= ORDER
                            && cand_end < hlen
                            && &history[cand_end - ORDER..cand_end] == &pat
                        {
                            let avail = (hlen - cand_end).min(gram_max_cont);
                            if avail >= need_cont && avail > best_cont {
                                best_end = Some(cand_end);
                                best_cont = avail;
                                if avail == gram_max_cont {
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            if let Some(cand_end) = best_end {
                let total_m = k + 1 + best_cont;
                let mut draft = [neural_draft[0]; MAX_SAM_VERIFY_M];
                draft[..=k].copy_from_slice(&neural_draft[..=k]);
                for j in 0..best_cont {
                    draft[k + 1 + j] = history[cand_end + j];
                }
                let mut ext_probs = [0.0f32; MAX_SAM_VERIFY_M - 1];
                for j in 0..k {
                    ext_probs[j] = base_probs[j];
                }
                for j in 0..best_cont {
                    ext_probs[k + j] = GRAM12_EXT_CONTINUE_PROB as f32;
                }
                return Some((draft, total_m, ext_probs));
            }

            // Post-wildcard Graft: allow a single lower-confidence token earlier in the neural prefix
            // if a subsequent structural token recovers high confidence (raw_p >= 0.75 && cum_prob >= 0.35).
            if let Some(dc) = digits.filter(|_| raw_p >= 0.75 && cum_prob >= 0.35 && sam_record_enabled()) {
                let tail_take = hlen.min(512);
                graft_buf.clear();
                graft_buf.extend_from_slice(&history[hlen - tail_take..hlen]);
                graft_buf.extend_from_slice(&neural_draft[1..=k]);
                let mut graft_sam = RollingSuffixMatcher::new();
                // Index only the recent window for period proposals (bounded <= 519 tokens).
                graft_sam.sync_history_with_digits(&graft_buf[..graft_buf.len().saturating_sub(1)], Some(dc));
                if let Some((rec_draft, rec_m)) =
                    graft_sam.match_repeating_record_16(&graft_buf, neural_draft[k], dc, 1 + max_cont)
                {
                    let rec_cont = rec_m - 1;
                    if rec_cont >= need_cont {
                        let total_m = k + 1 + rec_cont;
                        let mut draft = [neural_draft[0]; MAX_SAM_VERIFY_M];
                        draft[..=k].copy_from_slice(&neural_draft[..=k]);
                        draft[k + 1..total_m].copy_from_slice(&rec_draft[1..rec_m]);
                        let mut ext_probs = [0.0f32; MAX_SAM_VERIFY_M - 1];
                        for j in 0..k {
                            ext_probs[j] = base_probs[j];
                        }
                        for j in 0..rec_cont {
                            ext_probs[k + j] = SAM_RECORD_GRAFT_CONTINUE_PROB as f32;
                        }
                        return Some((draft, total_m, ext_probs));
                    }
                }
            }
        }
        None
    }

    /// Query 12-gram suffix match against `history` (excluding self at `history.len()`).
    /// Returns `[anchor_tok, d1..d7]` if a collision-verified match with >= 7 continuation tokens exists.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn match_draft(&self, history: &[u32], anchor_tok: u32) -> Option<[u32; 8]> {
        let (draft16, _) = self.match_draft_16(history, anchor_tok, 8)?;
        let mut draft8 = [anchor_tok; 8];
        draft8.copy_from_slice(&draft16[..8]);
        Some(draft8)
    }

    /// Insert all tokens in `history[..history.len().saturating_sub(1)]` before querying `history` tail.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn sync_before_query(&mut self, history: &[u32]) {
        let safe_len = history.len().saturating_sub(1);
        if safe_len > self.indexed_len {
            self.sync_history(&history[..safe_len]);
        }
    }

    /// Insert all tokens in `history[..history.len().saturating_sub(1)]` with digit-masked 4-gram indexing.
    pub fn sync_before_query_with_digits(&mut self, history: &[u32], digits: &DigitCodec) {
        let safe_len = history.len().saturating_sub(1);
        if safe_len > self.indexed_len {
            self.sync_history_with_digits(&history[..safe_len], Some(digits));
        }
    }
}

/// Expected accepted tokens (including guaranteed anchor token at index 0) for verify width `m`
/// under a geometric acceptance rate `p`.
#[inline]
fn expected_accept_geometric(p: f64, m: usize) -> f64 {
    if p >= 0.999_999 {
        return m as f64;
    }
    if p <= 0.0 {
        return 1.0;
    }
    (1.0 - p.powi(m as i32)) / (1.0 - p)
}

/// Expected accepted tokens (including guaranteed anchor token) using SpecDec++ per-position
/// draft probabilities `probs` (cumulative product survival `prod_{i=0..k-1} probs[i]`).
#[inline]
fn expected_accept_from_probs(probs: &[f32], m: usize) -> f64 {
    let mut expected = 1.0f64;
    let mut cum_prob = 1.0f64;
    let limit = m.saturating_sub(1);
    for k in 0..limit {
        let p = probs.get(k).copied().unwrap_or(0.0) as f64;
        let p = p.clamp(0.0, 1.0);
        cum_prob *= p;
        expected += cum_prob;
    }
    expected
}

/// SpecDec++ (`arXiv:2405.19715`) cost-calibrated adaptive verify-width controller.
///
/// Maximizes expected throughput `E[accepted(M)] / (draft_ms + v(M))` over the cached CUDA-Graph
/// width set `{1, 2, 3, 4, 5, 6, 8, 12, 16}` using the measured GB10 verify curve.
///
/// For verified 12-gram SAM hits (`used_sam == true`), selects `{16, 12, 8}` (`draft_ms = 0`).
/// For neural DFlash2 hits, optionally calibrates per-slot raw probabilities using the
/// empirical `df-SLDF2x` survival table (`INKLING_VCAP_MODE=calibrated|legacy`).
/// Preserves 100% bitwise exact greedy parity.
/// Same as `select_adaptive_verify_width_specdec_cal`, accepting an explicit neural
/// block cap (`8` for v5/v7/v8, `16` for Looped-DFlash2 `block_size=16`).
#[allow(clippy::too_many_arguments)]
pub fn select_adaptive_verify_width_specdec_cal_cap(
    accepted_ema: f64,
    used_sam: bool,
    mean_margin: f32,
    pos_probs: Option<&[f32]>,
    pos_margins: Option<&[f32]>,
    use_calibrated: bool,
    remaining_tokens: usize,
    neural_cap: usize,
) -> usize {
    let cap_max = if used_sam { MAX_SAM_VERIFY_M } else { neural_cap.clamp(1, 16) };
    let cap = remaining_tokens.clamp(1, cap_max);

    if used_sam {
        for &w in &[256usize, 192, 128, 96, 64, 48, 32, 24, 16, 12, 8] {
            if cap >= w {
                return w;
            }
        }
        return GRAPH_VERIFY_WIDTHS
            .iter()
            .copied()
            .filter(|&w| w <= cap)
            .last()
            .unwrap_or(1);
    }

    let draft_ms = GB10_DRAFT_MS;
    if let Some(probs) = pos_probs.filter(|p| !p.is_empty()) {
        if probs.iter().any(|p| !p.is_finite())
            || pos_margins.is_some_and(|ms| ms.iter().any(|m| !m.is_finite()))
            || probs.iter().all(|&p| p <= 0.0)
        {
            return 1;
        }
        let cal_buf: Vec<f32>;
        let eff_probs: &[f32] = if use_calibrated {
            cal_buf = probs
                .iter()
                .enumerate()
                .map(|(k, &raw_p)| {
                    let marg = pos_margins
                        .and_then(|ms| ms.get(k).copied())
                        .unwrap_or(mean_margin);
                    calibrate_draft_slot_prob(k, raw_p, marg) as f32
                })
                .collect();
            &cal_buf
        } else {
            probs
        };
        let min_p1 = spec_min_p1_env();
        if min_p1 > 0.0 && (eff_probs[0] as f64) < min_p1 {
            return 1;
        }
        let mut best_m = 1usize;
        let mut best_tps = -1.0f64;
        for &m in &GRAPH_VERIFY_WIDTHS {
            if m > cap {
                break;
            }
            let exp_acc = expected_accept_from_probs(eff_probs, m);
            let tps = exp_acc / (draft_ms + gb10_verify_latency_ms(m));
            if tps > best_tps {
                best_tps = tps;
                best_m = m;
            }
        }
        return best_m;
    }

    select_adaptive_verify_width_specdec_cal(
        accepted_ema,
        used_sam,
        mean_margin,
        pos_probs,
        pos_margins,
        use_calibrated,
        remaining_tokens,
    )
}

pub fn select_adaptive_verify_width_specdec_cal(
    accepted_ema: f64,
    used_sam: bool,
    mean_margin: f32,
    pos_probs: Option<&[f32]>,
    pos_margins: Option<&[f32]>,
    use_calibrated: bool,
    remaining_tokens: usize,
) -> usize {
    let cap_max = if used_sam { MAX_SAM_VERIFY_M } else { MAX_VERIFY_M };
    let cap = remaining_tokens.clamp(1, cap_max);

    if used_sam {
        // Verified 12-gram / repeating-record SAM lookup is O(1) (~us, draft_ms = 0.0) with high verbatim continuation.
        for &w in &[256usize, 192, 128, 96, 64, 48, 32, 24, 16, 12, 8] {
            if cap >= w {
                return w;
            }
        }
        return GRAPH_VERIFY_WIDTHS
            .iter()
            .copied()
            .filter(|&w| w <= cap)
            .last()
            .unwrap_or(1);
    }

    let draft_ms = GB10_DRAFT_MS;
    if let Some(probs) = pos_probs.filter(|p| !p.is_empty()) {
        // Reject non-finite or all-zero confidence vectors cleanly (no silent M=2/M=8 mis-selection).
        if probs.iter().any(|p| !p.is_finite())
            || pos_margins.is_some_and(|ms| ms.iter().any(|m| !m.is_finite()))
            || probs.iter().all(|&p| p <= 0.0)
        {
            return 1;
        }
        let cal_buf: Vec<f32>;
        let eff_probs: &[f32] = if use_calibrated {
            cal_buf = probs
                .iter()
                .enumerate()
                .map(|(k, &raw_p)| {
                    let marg = pos_margins
                        .and_then(|ms| ms.get(k).copied())
                        .unwrap_or(mean_margin);
                    calibrate_draft_slot_prob(k, raw_p, marg) as f32
                })
                .collect();
            &cal_buf
        } else {
            probs
        };
        let min_p1 = spec_min_p1_env();
        if min_p1 > 0.0 && (eff_probs[0] as f64) < min_p1 {
            return 1;
        }
        let mut best_m = 1usize;
        let mut best_tps = -1.0f64;
        for &m in &GRAPH_VERIFY_WIDTHS {
            if m > cap {
                break;
            }
            let exp_acc = expected_accept_from_probs(eff_probs, m);
            let tps = exp_acc / (draft_ms + gb10_verify_latency_ms(m));
            if tps > best_tps {
                best_tps = tps;
                best_m = m;
            }
        }
        return best_m;
    }

    // Geometric EMA + margin fallback when per-position probabilities are not yet provided.
    let margin_boost = if mean_margin >= 4.0 {
        0.75
    } else if mean_margin >= 2.5 {
        0.35
    } else {
        0.0
    };
    let eff = (accepted_ema + margin_boost).max(1.0);
    let p_ema = (1.0 - 1.0 / eff).clamp(0.0, 0.985);
    let min_m = if cap >= 3 { 3 } else { 1 };
    let mut best_m = min_m.min(cap);
    let mut best_tps = -1.0f64;
    for &m in &GRAPH_VERIFY_WIDTHS {
        if m > cap {
            break;
        }
        if m < min_m {
            continue;
        }
        let tps = expected_accept_geometric(p_ema, m) / (draft_ms + gb10_verify_latency_ms(m));
        if tps > best_tps {
            best_tps = tps;
            best_m = m;
        }
    }
    best_m
}

pub fn select_adaptive_verify_width_specdec(
    accepted_ema: f64,
    used_sam: bool,
    mean_margin: f32,
    pos_probs: Option<&[f32]>,
    remaining_tokens: usize,
) -> usize {
    select_adaptive_verify_width_specdec_cal(
        accepted_ema,
        used_sam,
        mean_margin,
        pos_probs,
        None,
        false,
        remaining_tokens,
    )
}

/// Choose adaptive verify-width `M in {1, 2, 3, 4, 5, 6, 8, 12, 16}` from acceptance EMA and drafter margin.
/// Backwards-compatible wrapper over [`select_adaptive_verify_width_specdec`].
#[cfg_attr(not(test), allow(dead_code))]
pub fn select_adaptive_verify_width(
    accepted_ema: f64,
    used_sam: bool,
    mean_margin: f32,
    remaining_tokens: usize,
) -> usize {
    select_adaptive_verify_width_specdec(accepted_ema, used_sam, mean_margin, None, remaining_tokens)
}

fn parse_hot_vocab_json(raw: &str, max_take: usize, env_cap: Option<usize>, src_label: &str) -> Result<Vec<i32>> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum HotVocabFile {
        Array(Vec<i32>),
        V7 {
            k_size: usize,
            valid_vocab_size: usize,
            hot_token_ids: Vec<i32>,
        },
    }

    let (parsed, is_v7): (Vec<i32>, bool) = match serde_json::from_str::<HotVocabFile>(raw)
        .with_context(|| format!("invalid hot-vocab JSON in {}", src_label))?
    {
        HotVocabFile::Array(ids) => (ids, false),
        HotVocabFile::V7 {
            k_size,
            valid_vocab_size,
            hot_token_ids,
        } => {
            anyhow::ensure!(valid_vocab_size == 200_058, "unexpected valid_vocab_size {} in {}", valid_vocab_size, src_label);
            anyhow::ensure!(hot_token_ids.len() == k_size, "hot_token_ids len {} != k_size {} in {}", hot_token_ids.len(), k_size, src_label);
            let uniq: HashSet<i32> = hot_token_ids.iter().copied().collect();
            anyhow::ensure!(uniq.len() == k_size, "duplicate hot_token_ids in {}", src_label);
            anyhow::ensure!(uniq.iter().all(|&id| (0..200_058).contains(&id)), "out-of-range token id in {}", src_label);
            anyhow::ensure!((199_000..200_058).all(|id| uniq.contains(&id)), "missing special token range [199000,200058) in {}", src_label);
            (hot_token_ids, true)
        }
    };

    let mut seen = HashSet::with_capacity(max_take.max(parsed.len()) + 64);
    let mut hot_ids = Vec::with_capacity(max_take.max(parsed.len()) + 64);
    if is_v7 {
        if let Some(cap) = env_cap {
            if cap < 1058 {
                anyhow::bail!(
                    "INKLING_DFLASH2_HOT_VOCAB_CAP={} is below minimum 1058 required for V7 special tokens 199000..200058",
                    cap
                );
            }
        }
        // Reserve full [199000, 200058) special block so capping never drops v7 specials.
        for sp in 199_000..200_058 {
            if seen.insert(sp) {
                hot_ids.push(sp);
            }
        }
    } else {
        // Reserve special tokens first so frequency-ordered capping never drops 200_000..200_057.
        for sp in 200_000..200_058 {
            if seen.insert(sp) {
                hot_ids.push(sp);
            }
        }
    }
    let body_take = match env_cap {
        Some(cap) => cap.saturating_sub(hot_ids.len()).min(max_take),
        None => if is_v7 { parsed.len() } else { max_take },
    };
    let mut body_added = 0usize;
    for &id in &parsed {
        if body_added >= body_take {
            break;
        }
        if (0..200_058).contains(&id) && seen.insert(id) {
            hot_ids.push(id);
            body_added += 1;
        }
    }
    hot_ids.sort_unstable();
    Ok(hot_ids)
}

fn load_hot_vocab_ids(hot_vocab_path: Option<&Path>, max_take: usize) -> Result<Vec<i32>> {
    let default_candidates = [
        "/home/ckorhonen/inkling-posttrain/serving/diffbot-t5a-stack/recipe/stack/cands/n419j3-2416d17a/recipe/overlay/inkling_draftbytes/hotvocab/inkling2-mini-hot-r2.json",
        "/home/ckorhonen/inkling-posttrain/serving/diffbot-t5a-stack/recipe/stack/cands/n419j3-2416d17a/recipe/serve/sl.json",
    ];
    let try_parse = |hp: &Path| -> Result<Vec<i32>> {
        let raw = std::fs::read_to_string(hp)
            .with_context(|| format!("failed reading hot-vocab JSON {}", hp.display()))?;
        let env_cap = std::env::var("INKLING_DFLASH2_HOT_VOCAB_CAP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0);
        parse_hot_vocab_json(&raw, max_take, env_cap, &hp.display().to_string())
    };

    if let Some(hp) = hot_vocab_path {
        let hot_ids = try_parse(hp)?;
        eprintln!(
            "[DFLASH2] Loaded {} frequency-sorted hot-vocab IDs from {}",
            hot_ids.len(),
            hp.display()
        );
        return Ok(hot_ids);
    }

    for cand in default_candidates {
        let hp = Path::new(cand);
        if !hp.exists() {
            continue;
        }
        match try_parse(hp) {
            Ok(hot_ids) => {
                eprintln!(
                    "[DFLASH2] Loaded {} frequency-sorted hot-vocab IDs from {}",
                    hot_ids.len(),
                    hp.display()
                );
                return Ok(hot_ids);
            }
            Err(e) => {
                eprintln!(
                    "[DFLASH2] Warning: skipping hot-vocab candidate {} ({}); trying fallback",
                    hp.display(),
                    e
                );
            }
        }
    }
    Ok(Vec::new())
}

/// Maximum number of tokens that may be written past a saved prefix checkpoint
/// without overwriting any live slot in the 2048-slot physical SWA ring
/// (logical window = 1024, speculative overhang <= MAX_SAM_VERIFY_M = 16 -> 2048 - 1024 - 16 = 1008).
/// Maximum tokens written past a prefix checkpoint before SWA-2048 could alias on `spec_m <= 256`
/// (`768 + 256 = 1024 < 1025`, proven `unsat` in Z3 Theorem 09!).
pub const PREFIX_CACHE_MAX_DELTA: usize = 768;

/// Metadata for a single 0-ULP exact GPU prefix-cache checkpoint slot.
#[derive(Debug, Clone, Default)]
pub struct PrefixCkptMeta {
    pub valid: bool,
    pub tokens: Vec<u32>,
    pub adapter_slot: i32,
    pub cache_salt: Option<String>,
    pub max_written_pos: usize,
}

/// Two-slot `cache_salt`-isolated prefix-cache tracker matching `InklingRuntimeHandle::RT_NUM_PREFIX_CKPTS`.
/// - Slot 0: `n - 1` checkpoint (immediate replay / exact shared prefix).
/// - Slot 1: `n - 128` checkpoint when `n >= 256` (shared-prefix 2-hop needle queries).
#[derive(Debug, Clone, Default)]
pub struct PrefixCacheState {
    pub slots: [PrefixCkptMeta; 2],
}

impl PrefixCacheState {
    pub fn find_best_hit(
        &self,
        prompt_ids: &[u32],
        adapter_slot: i32,
        cache_salt: Option<&str>,
    ) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, s) in self.slots.iter().enumerate() {
            if !s.valid || s.tokens.is_empty() {
                continue;
            }
            if s.adapter_slot != adapter_slot {
                continue;
            }
            if s.cache_salt.as_deref() != cache_salt {
                continue;
            }
            if s.max_written_pos.saturating_sub(s.tokens.len()) > PREFIX_CACHE_MAX_DELTA {
                continue;
            }
            if prompt_ids.len() <= s.tokens.len() {
                continue;
            }
            if prompt_ids[..s.tokens.len()] == s.tokens[..] {
                let len = s.tokens.len();
                if best.is_none_or(|(_, best_len)| len > best_len) {
                    best = Some((idx, len));
                }
            }
        }
        best
    }

    pub fn invalidate_all(&mut self) {
        for s in &mut self.slots {
            s.valid = false;
            s.tokens.clear();
            s.cache_salt = None;
            s.max_written_pos = 0;
        }
    }

    /// Restoring `restored_slot` will overwrite KV/spill/SWA positions starting at its length,
    /// so invalidate any other checkpoint strictly longer than the restored position.
    pub fn on_restore(&mut self, restored_slot: usize) {
        let restored_len = self.slots[restored_slot].tokens.len();
        for (idx, s) in self.slots.iter_mut().enumerate() {
            if idx != restored_slot && s.valid && s.tokens.len() > restored_len {
                s.valid = false;
                s.tokens.clear();
                s.cache_salt = None;
                s.max_written_pos = 0;
            }
        }
    }

    pub fn record_save(
        &mut self,
        slot_idx: usize,
        tokens: &[u32],
        adapter_slot: i32,
        cache_salt: Option<&str>,
    ) {
        let s = &mut self.slots[slot_idx];
        s.valid = !tokens.is_empty();
        s.tokens.clear();
        s.tokens.extend_from_slice(tokens);
        s.adapter_slot = adapter_slot;
        s.cache_salt = cache_salt.map(|v| v.to_string());
        s.max_written_pos = tokens.len();
    }

    pub fn update_max_written(&mut self, final_pos: usize) {
        for s in &mut self.slots {
            if !s.valid {
                continue;
            }
            if final_pos > s.max_written_pos {
                s.max_written_pos = final_pos;
            }
            if s.max_written_pos.saturating_sub(s.tokens.len()) > PREFIX_CACHE_MAX_DELTA {
                s.valid = false;
                s.tokens.clear();
                s.cache_salt = None;
                s.max_written_pos = 0;
            }
        }
    }
}

pub struct InklingEngineRuntime {
    pub budget: MemoryBudgetPlan,
    pub gpu: GpuRuntime,
    pub tokenizer: Tokenizer,
    pub digit_codec: DigitCodec,
    pub adapter_slots: BTreeMap<String, i32>,
    pub adapter_descriptors: BTreeMap<String, AdapterDescriptor>,
    pub max_lora_slots: usize,
    pub max_concurrent_seqs: usize,
    #[allow(dead_code)]
    pub active_inplace_slot: i32,
    pub dflash_loaded: bool,
    pub drafter_kind: &'static str,
    pub drafter_ctx_cap: usize,
    pub ddtree: bool,
    pub prefix_cache: PrefixCacheState,
}

#[derive(Debug, Clone)]
pub struct ParallelLoraRequest {
    pub label: String,
    pub prompt_tokens: Vec<u32>,
    pub adapter_slot: i32,
    pub max_new_tokens: usize,
    pub ignore_eos: bool,
}

const MAX_OUTPUT_VEC_PREALLOC: usize = 65_536;

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ParallelLoraResult {
    pub label: String,
    pub adapter_slot: i32,
    pub generated_tokens: Vec<u32>,
    pub hit_eos: bool,
    pub per_seq_tps: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub wall_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IloraModuleSpec {
    is_ctrl: bool,
    phys_layer: i32,
    sub_idx: i32,
    in_features: usize,
    out_features: usize,
    max_rank: usize,
}

fn expected_ilora_module_spec(key: &str) -> Option<IloraModuleSpec> {
    let rest = key.strip_prefix("model.llm.layers.")?;
    let (layer_str, suf) = rest.split_once('.')?;
    let phys_layer: i32 = layer_str.parse().ok()?;
    match suf {
        "attn.wq_du.weight" if (0..24).contains(&phys_layer) => Some(IloraModuleSpec {
            is_ctrl: false, phys_layer, sub_idx: 0, in_features: 2304, out_features: 3072, max_rank: 64,
        }),
        "attn.wk_dv.weight" if (0..24).contains(&phys_layer) => Some(IloraModuleSpec {
            is_ctrl: false, phys_layer, sub_idx: 1, in_features: 2304, out_features: 1024, max_rank: 64,
        }),
        "attn.wv_dv.weight" if (0..24).contains(&phys_layer) => Some(IloraModuleSpec {
            is_ctrl: false, phys_layer, sub_idx: 2, in_features: 2304, out_features: 1024, max_rank: 64,
        }),
        "attn.gate_attn.weight" if (0..24).contains(&phys_layer) => Some(IloraModuleSpec {
            is_ctrl: false, phys_layer, sub_idx: 3, in_features: 2304, out_features: 3072, max_rank: 64,
        }),
        "attn.wo_ud.weight" if (0..24).contains(&phys_layer) => Some(IloraModuleSpec {
            is_ctrl: false, phys_layer, sub_idx: 4, in_features: 3072, out_features: 2304, max_rank: 64,
        }),
        _ if (6..18).contains(&phys_layer) => {
            let ctrl_table = [
                ("controllers.attn.down_weight", 0, 4608, 64),
                ("controllers.attn.forget_weight", 1, 64, 2304),
                ("controllers.attn.gain_weight", 2, 64, 2304),
                ("controllers.k.down_weight", 3, 4608, 64),
                ("controllers.k.forget_weight", 4, 64, 2304),
                ("controllers.k.gain_weight", 5, 64, 2304),
                ("controllers.v.down_weight", 6, 4608, 64),
                ("controllers.v.forget_weight", 7, 64, 2304),
                ("controllers.v.gain_weight", 8, 64, 2304),
                ("controllers.mlp.down_weight", 9, 4608, 64),
                ("controllers.mlp.forget_weight", 10, 64, 2304),
                ("controllers.mlp.gain_weight", 11, 64, 2304),
            ];
            for (csuf, sub_idx, in_f, out_f) in ctrl_table {
                if suf == csuf {
                    return Some(IloraModuleSpec {
                        is_ctrl: true, phys_layer, sub_idx, in_features: in_f, out_features: out_f, max_rank: 16,
                    });
                }
            }
            None
        }
        _ => None,
    }
}

/// Strictly validate a single module's ABI & enforce uniform `(rank, scale)` within each family.
#[allow(clippy::too_many_arguments)]
fn validate_ilora_abi_entry(
    alias: &str,
    key: &str,
    rank: usize,
    in_features: usize,
    out_features: usize,
    scale: f32,
    a_bytes: usize,
    b_bytes: usize,
    attn_family: &mut Option<(usize, u32)>,
    ctrl_family: &mut Option<(usize, u32)>,
) -> Result<IloraModuleSpec> {
    let spec = expected_ilora_module_spec(key)
        .ok_or_else(|| anyhow::anyhow!("adapter '{}' contains unrecognized or misplaced module '{}'", alias, key))?;
    anyhow::ensure!(
        scale.is_finite(),
        "adapter '{}' module {} has non-finite scale {}",
        alias, key, scale
    );
    anyhow::ensure!(
        rank > 0 && rank <= spec.max_rank && rank % 8 == 0,
        "adapter '{}' module {} has invalid rank {} (must be multiple of 8 in 8..={})",
        alias, key, rank, spec.max_rank
    );
    anyhow::ensure!(
        in_features == spec.in_features && out_features == spec.out_features,
        "adapter '{}' module {} has shape mismatch (in={}, out={}; expected in={}, out={})",
        alias, key, in_features, out_features, spec.in_features, spec.out_features
    );
    let exp_a = rank
        .checked_mul(spec.in_features)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("adapter '{}' module {} A-matrix byte size overflow", alias, key))?;
    let exp_b = spec
        .out_features
        .checked_mul(rank)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("adapter '{}' module {} B-matrix byte size overflow", alias, key))?;
    anyhow::ensure!(
        a_bytes == exp_a && b_bytes == exp_b,
        "adapter '{}' module {} has wrong BF16 byte count (got A={}, B={}; expected A={}, B={})",
        alias, key, a_bytes, b_bytes, exp_a, exp_b
    );
    let fam = if spec.is_ctrl { ctrl_family } else { attn_family };
    let scale_bits = scale.to_bits();
    match fam {
        None => *fam = Some((rank, scale_bits)),
        Some((er, es)) => {
            anyhow::ensure!(
                *er == rank && *es == scale_bits,
                "adapter '{}' module {} has non-uniform family (rank={}, scale={}; expected rank={}, scale={})",
                alias, key, rank, scale, *er, f32::from_bits(*es)
            );
        }
    }
    Ok(spec)
}

/// Validate a proposed adapter alias against existing registrations and capacity.
fn validate_new_adapter_alias(
    alias: &str,
    existing: &BTreeMap<String, i32>,
    max_slots: usize,
) -> Result<i32> {
    anyhow::ensure!(!alias.trim().is_empty(), "adapter alias must be non-empty");
    anyhow::ensure!(
        alias != "base" && alias != "Inkling-2-Mini",
        "adapter alias '{}' is reserved for the base model",
        alias
    );
    anyhow::ensure!(
        !existing.contains_key(alias),
        "duplicate adapter alias '{}' is already loaded",
        alias
    );
    let slot = existing.len();
    anyhow::ensure!(
        slot < max_slots,
        "adapter pool full ({}/{} slots used); cannot load '{}'",
        slot,
        max_slots,
        alias
    );
    Ok(slot as i32)
}

/// Strict model/adapter alias resolution (unknown names fail closed with `Err`).
#[allow(dead_code)]
fn resolve_adapter_slot_strict(model_name: &str, existing: &BTreeMap<String, i32>) -> Result<i32> {
    if model_name == "base" || model_name == "Inkling-2-Mini" {
        return Ok(-1);
    }
    existing
        .get(model_name)
        .copied()
        .ok_or_else(|| anyhow::anyhow!("unknown model or adapter '{}'", model_name))
}

/// Returns true when `INKLING_DDTREE=1` is set in the environment.
pub fn ddtree_env_enabled() -> bool {
    std::env::var("INKLING_DDTREE").as_deref() == Ok("1")
}

/// Greedy tree-walk acceptance for DDTree speculative decoding (`B <= 16`, max depth `<= 7`).
///
/// Starts at anchor root `u = 0` (`win_path = [0]`). While `win_path.len() < 8`, checks if
/// `pred = target_preds[u]` matches any child `c` in `1..node_count` with `parent[c] == u` and
/// `tokens[c] == pred`. Returns `(win_path, bonus_tok)` where `bonus_tok = target_preds[*win_path.last()]`.
pub fn walk_tree_greedy_accept(
    parent: &[i8],
    tokens: &[u32],
    target_preds: &[u32],
    node_count: usize,
) -> (Vec<i8>, u32) {
    let n = node_count.min(16).min(parent.len()).min(tokens.len()).min(target_preds.len());
    debug_assert!(n >= 1);
    let mut win_path = Vec::with_capacity(8);
    win_path.push(0i8);
    let mut u = 0usize;
    while win_path.len() < 8 {
        let pred = target_preds[u];
        let mut next_child = None;
        for c in (u + 1)..n {
            if parent[c] == u as i8 && tokens[c] == pred {
                next_child = Some(c);
                break;
            }
        }
        if let Some(c) = next_child {
            win_path.push(c as i8);
            u = c;
        } else {
            break;
        }
    }
    let bonus_tok = target_preds[u];
    (win_path, bonus_tok)
}

#[derive(Debug, Clone)]
pub struct SpecDecodeMetrics {
    pub generated_tokens: Vec<u32>,
    pub ttft_ms: f64,
    pub decode_tps: f64,
    pub mean_accept_len: f64,
    pub mean_verify_m: f64,
    pub verify_steps: usize,
    pub sam_hits: usize,
    pub mean_draft_ms: f64,
    pub mean_verify_ms: f64,
}

#[derive(Debug, Clone)]
pub struct StreamGenResult {
    pub generated_tokens: Vec<u32>,
    pub ttft_ms: f64,
    pub decode_tps: f64,
    pub mean_accept_len: Option<f64>,
    pub mean_verify_m: Option<f64>,
    pub sam_hits: usize,
    pub ext_hits: usize,
    pub mean_draft_ms: f64,
    pub mean_verify_ms: f64,
    pub cached_prompt_tokens: usize,
    pub hit_eos: bool,
}

/// Auto-detected DFlash2 configuration metadata supporting both standard `v5`/`v7`/`v8`
/// (`block_size=8`, layers `[1,3]` global) and Apache-2.0 `cfkydev/Inkling-2-Mini-Looped-DFlash2`
/// (`block_size=16`, all 5 layers `sliding_attention`, `gated_hidden_recurrence` controller).
/// See `THIRD_PARTY_NOTICES.md`.
#[derive(Debug, Clone, PartialEq)]
struct DFlash2ConfigMeta {
    softcap: f32,
    mask_token_id: i32,
    block_size: i32,
    all_swa: bool,
    swa_window: i32,
    has_loop_ctrl: bool,
    loop_rank: i32,
    loop_max_loops: i32,
    loop_h_blend: f32,
}

fn parse_dflash2_config_meta(cfg_json: &serde_json::Value) -> Result<DFlash2ConfigMeta> {
    let dcfg = if cfg_json.get("dflash_config").is_some_and(|v| v.is_object()) {
        &cfg_json["dflash_config"]
    } else {
        cfg_json
    };
    let softcap = dcfg["final_logit_softcapping"].as_f64().unwrap_or(30.0) as f32;
    let mask_token_id_i64 = dcfg["mask_token_id"].as_i64().unwrap_or(200_056);
    let mask_token_id = i32::try_from(mask_token_id_i64)
        .ok()
        .filter(|&id| (0..200_058).contains(&id))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "invalid dflash2 mask_token_id={} (expected [0, 200058))",
                mask_token_id_i64
            )
        })?;
    let block_size_i64 = dcfg
        .get("block_size")
        .or_else(|| cfg_json.get("block_size"))
        .and_then(|v| v.as_i64())
        .unwrap_or(8);
    let block_size = match block_size_i64 {
        8 | 16 => block_size_i64 as i32,
        other => anyhow::bail!("unsupported dflash2 block_size={other} (expected 8 or 16)"),
    };
    let layer_types = dcfg
        .get("layer_types")
        .or_else(|| cfg_json.get("layer_types"))
        .and_then(|v| v.as_array());
    let all_swa = layer_types.is_some_and(|arr| {
        arr.len() == 5
            && arr
                .iter()
                .all(|x| x.as_str() == Some("sliding_attention"))
    });
    let swa_window_i64 = match dcfg
        .get("sliding_window")
        .or_else(|| cfg_json.get("sliding_window"))
    {
        None => 2048,
        Some(v) => v.as_i64().ok_or_else(|| {
            anyhow::anyhow!("invalid dflash2 sliding_window={v} (expected integer 1..=262144)")
        })?,
    };
    if !(1..=262_144).contains(&swa_window_i64) {
        anyhow::bail!("unsupported dflash2 sliding_window={swa_window_i64} (expected 1..=262144)");
    }
    let swa_window = swa_window_i64 as i32;

    let lc = dcfg
        .get("loop_controller")
        .or_else(|| cfg_json.get("loop_controller"))
        .filter(|v| v.is_object());
    let (has_loop_ctrl, loop_rank, loop_max_loops, loop_h_blend) = if let Some(lc) = lc {
        let ty = lc.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if ty != "gated_hidden_recurrence" {
            anyhow::bail!(
                "unsupported dflash2 loop_controller.type={ty:?} (expected \"gated_hidden_recurrence\")"
            );
        }
        let rank_i64 = match lc.get("rank") {
            None => 64,
            Some(v) => v.as_i64().ok_or_else(|| {
                anyhow::anyhow!("invalid dflash2 loop_controller.rank={v} (expected integer 64)")
            })?,
        };
        if rank_i64 != 64 {
            anyhow::bail!("unsupported dflash2 loop_controller.rank={rank_i64} (expected 64)");
        }
        let rank = rank_i64 as i32;
        let max_loops_i64 = match lc.get("max_loops") {
            None => 3,
            Some(v) => v.as_i64().ok_or_else(|| {
                anyhow::anyhow!(
                    "invalid dflash2 loop_controller.max_loops={v} (expected integer 1..=3)"
                )
            })?,
        };
        if !(1..=3).contains(&max_loops_i64) {
            anyhow::bail!(
                "unsupported dflash2 loop_controller.max_loops={max_loops_i64} (expected 1..=3)"
            );
        }
        let max_loops = max_loops_i64 as i32;
        let h_blend = (lc.get("h_blend").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32)
            .clamp(0.0, 1.0);
        (true, rank, max_loops, h_blend)
    } else {
        (false, 0, 0, 1.0)
    };

    Ok(DFlash2ConfigMeta {
        softcap,
        mask_token_id,
        block_size,
        all_swa,
        swa_window,
        has_loop_ctrl,
        loop_rank,
        loop_max_loops,
        loop_h_blend,
    })
}

fn d5_dloop_passes_env(has_loop_ctrl: bool) -> i32 {
    if !has_loop_ctrl {
        return 0;
    }
    match std::env::var("INKLING_D5_DLOOP_PASSES") {
        Ok(v) => v.trim().parse::<i32>().unwrap_or(2).clamp(0, 2),
        Err(_) => 2,
    }
}

impl InklingEngineRuntime {
    /// Load `Inkling-2-Mini` (`model-00001-of-00001.safetensors` + `tokenizer.json`) onto GB10
    /// under a formally verified unified memory budget plan.
    pub fn load(model_dir: &Path, budget_req: &MemoryBudgetRequest) -> Result<Self> {
        Self::load_ex(model_dir, budget_req, true)
    }

    pub fn load_ex(
        model_dir: &Path,
        budget_req: &MemoryBudgetRequest,
        use_pico12: bool,
    ) -> Result<Self> {
        let mut req = budget_req.clone();
        req.max_concurrent_seqs = 1;
        Self::load_multi_ex(model_dir, &req, use_pico12)
    }

    pub fn load_multi_ex(
        model_dir: &Path,
        budget_req: &MemoryBudgetRequest,
        use_pico12: bool,
    ) -> Result<Self> {
        let cfg = Inkling2Config::INKLING_2_MINI;
        let budget = plan_memory_budget(&cfg, budget_req)?;

        let t0 = Instant::now();
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("failed loading {}: {}", tok_path.display(), e))?;

        let st_path = model_dir.join("model-00001-of-00001.safetensors");
        let st = SafeTensorsFile::open(&st_path)
            .with_context(|| format!("failed opening {}", st_path.display()))?;
        let audit = st.audit_inkling2_mini()?;
        eprintln!(
            "[LOAD] Audited {} ({} tensors, {:.2} GiB) in {:.2}s",
            st_path.display(),
            audit.tensor_count,
            audit.total_file_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );

        let mut budget = budget;
        if budget.allocated_global_kv_pages > 8192 {
            let max_loader_tokens = 8192u64 * (budget.page_size as u64);
            if budget_req.min_global_kv_tokens > max_loader_tokens {
                anyhow::bail!(
                    "requested min_global_kv_tokens={} exceeds CUDA loader 8192-page cap ({} tokens)",
                    budget_req.min_global_kv_tokens,
                    max_loader_tokens
                );
            }
            budget.allocated_global_kv_pages = 8192;
            budget.allocated_global_kv_tokens = max_loader_tokens;
        }
        let max_pages = budget.allocated_global_kv_pages as i32;
        let max_loras = budget.max_resident_loras.max(2) as i32;
        let max_seqs = budget.max_concurrent_seqs.clamp(1, 16) as i32;
        let use_kv12s = budget.kv_dtype == KvDtype::Kv12S;
        let mut gpu = GpuRuntime::create_multi_ex(max_pages, max_loras, max_seqs, use_pico12, use_kv12s)?;
        eprintln!(
            "[LOAD] R12 lossless modes: PICO12={} | KV12S={} ({:?}) | max_concurrent_seqs={}",
            use_pico12, use_kv12s, budget.kv_dtype, max_seqs
        );

        // Upload root tensors
        gpu.upload_root(
            st.tensor_bytes("model.llm.embed.weight")?,
            st.tensor_bytes("model.llm.embed_norm.weight")?,
            st.tensor_bytes("model.llm.norm.weight")?,
            st.tensor_bytes("model.llm.unembed.weight")?,
            st.tensor_bytes("model.llm.attn_res.output_query")?,
            st.tensor_bytes("model.llm.middle_cycle_cross_pass_queries")?,
            st.tensor_bytes("model.llm.middle_cycle_cross_pass_kv_queries")?,
        )?;

        for i in 0..23 {
            let b = st.tensor_bytes(&format!("model.llm.attn_res.attn_queries.{}", i))?;
            gpu.upload_attn_res_query(false, i as i32, b)?;
        }
        for i in 0..24 {
            let b = st.tensor_bytes(&format!("model.llm.attn_res.mlp_queries.{}", i))?;
            gpu.upload_attn_res_query(true, i as i32, b)?;
        }

        // Upload all 24 physical layers (NVFP4 experts + BF16 attention + loop controllers)
        for phys in 0..24 {
            let is_global = cfg.is_physical_layer_global(phys);
            let p = format!("model.llm.layers.{}", phys);
            let read_f32 = |name: &str| -> Result<f32> {
                let b = st.tensor_bytes(name)?;
                Ok(f32::from_le_bytes(b[0..4].try_into().unwrap()))
            };

            let (attn_norm, q_in, k_in, v_in) = if !is_global {
                (
                    st.tensor_bytes(&format!("{}.attn_norm.weight", p))?.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                )
            } else {
                (
                    std::ptr::null(),
                    st.tensor_bytes(&format!("{}.q_input_norm.weight", p))?.as_ptr(),
                    st.tensor_bytes(&format!("{}.k_input_norm.weight", p))?.as_ptr(),
                    st.tensor_bytes(&format!("{}.v_input_norm.weight", p))?.as_ptr(),
                )
            };

            let (k_sconv, v_sconv, k_sconv_proj, v_sconv_proj) = if is_global {
                (
                    st.tensor_bytes(&format!("{}.attn.k_sconv.static_w", p))?.as_ptr(),
                    st.tensor_bytes(&format!("{}.attn.v_sconv.static_w", p))?.as_ptr(),
                    st.tensor_bytes(&format!("{}.attn.k_sconv.weight_proj", p))?.as_ptr(),
                    st.tensor_bytes(&format!("{}.attn.v_sconv.weight_proj", p))?.as_ptr(),
                )
            } else {
                (
                    st.tensor_bytes(&format!("{}.attn.k_sconv.weight", p))?.as_ptr(),
                    st.tensor_bytes(&format!("{}.attn.v_sconv.weight", p))?.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                )
            };

            let mut ctrl_down = [std::ptr::null(); 4];
            let mut ctrl_forget = [std::ptr::null(); 4];
            let mut ctrl_gain = [std::ptr::null(); 4];
            if (6..18).contains(&phys) {
                let names = ["attn", "k", "v", "mlp"];
                for (ci, cn) in names.iter().enumerate() {
                    ctrl_down[ci] = st.tensor_bytes(&format!("{}.controllers.{}.down_weight", p, cn))?.as_ptr();
                    ctrl_forget[ci] = st.tensor_bytes(&format!("{}.controllers.{}.forget_weight", p, cn))?.as_ptr();
                    ctrl_gain[ci] = st.tensor_bytes(&format!("{}.controllers.{}.gain_weight", p, cn))?.as_ptr();
                }
            }

            let is_mxfp8 = st
                .get_info(&format!("{}.mlp.experts.w13_weight_amax", p))
                .is_err();

            let s13 = st.tensor_bytes(&format!("{}.mlp.experts.w13_weight_scale", p))?;
            let s2 = st.tensor_bytes(&format!("{}.mlp.experts.w2_weight_scale", p))?;
            let mut packed = [Vec::new(), Vec::new()];
            if is_mxfp8 {
                anyhow::ensure!(s13.len() == 128 * 2304 * 72 && s2.len() == 128 * 2304 * 36,
                    "invalid raw MX scale lengths at layer {phys}");
                if std::env::var("INKLING_MXSCALEPAL2").as_deref() != Ok("0") {
                    use inkling_cuda::mxscalepal2::pack;
                    if let Some((a, b)) = pack(s13, 72).zip(pack(s2, 36)) {
                        packed = [a, b];
                    } else {
                        eprintln!("[MXSCALEPAL2] L{phys} pack or verification failed, using raw UE8M0");
                    }
                }
            }
            // Both owners live through upload_layer's stream synchronization.
            let up = InklingLayerUpload {
                attn_norm,
                q_input_norm: q_in,
                k_input_norm: k_in,
                v_input_norm: v_in,
                mlp_norm: st.tensor_bytes(&format!("{}.mlp_norm.weight", p))?.as_ptr(),
                wq: st.tensor_bytes(&format!("{}.attn.wq_du.weight", p))?.as_ptr(),
                wk: st.tensor_bytes(&format!("{}.attn.wk_dv.weight", p))?.as_ptr(),
                wv: st.tensor_bytes(&format!("{}.attn.wv_dv.weight", p))?.as_ptr(),
                wr: st.tensor_bytes(&format!("{}.attn.wr_du.weight", p))?.as_ptr(),
                gate_attn: st.tensor_bytes(&format!("{}.attn.gate_attn.weight", p))?.as_ptr(),
                wo: st.tensor_bytes(&format!("{}.attn.wo_ud.weight", p))?.as_ptr(),
                attn_sink_proj: st.tensor_bytes(&format!("{}.attn.attn_sink_proj.weight", p))?.as_ptr(),
                q_l2_clip: st.tensor_bytes(&format!("{}.attn.q_l2_clip.scale", p))?.as_ptr(),
                rel_l2_clip: st.tensor_bytes(&format!("{}.attn.rel_l2_clip.scale", p))?.as_ptr(),
                rel_logits_proj: st.tensor_bytes(&format!("{}.attn.rel_logits_proj.proj", p))?.as_ptr(),
                k_sconv,
                v_sconv,
                k_sconv_proj,
                v_sconv_proj,
                attn_sconv: st.tensor_bytes(&format!("{}.attn_sconv.weight", p))?.as_ptr(),
                mlp_sconv: st.tensor_bytes(&format!("{}.mlp_sconv.weight", p))?.as_ptr(),
                ctrl_down,
                ctrl_forget,
                ctrl_gain,
                mlp_gate_w: st.tensor_bytes(&format!("{}.mlp.gate.weight", p))?.as_ptr(),
                mlp_gate_bias: st.tensor_bytes(&format!("{}.mlp.gate.bias", p))?.as_ptr(),
                is_mxfp8: if is_mxfp8 { 1 } else { 0 },
                w13_fp4: st.tensor_bytes(&format!("{}.mlp.experts.w13_weight", p))?.as_ptr(),
                w13_scale: s13.as_ptr(),
                w13_amax: if is_mxfp8 { std::ptr::null() } else { st.tensor_bytes(&format!("{}.mlp.experts.w13_weight_amax", p))?.as_ptr() },
                w13_outer_denom: if is_mxfp8 { 1.0 } else { read_f32(&format!("{}.mlp.experts.w13_weight_outer_scale_denominator", p))? },
                w2_fp4: st.tensor_bytes(&format!("{}.mlp.experts.w2_weight", p))?.as_ptr(),
                w2_scale: s2.as_ptr(),
                w2_amax: if is_mxfp8 { std::ptr::null() } else { st.tensor_bytes(&format!("{}.mlp.experts.w2_weight_amax", p))?.as_ptr() },
                w2_outer_denom: if is_mxfp8 { 1.0 } else { read_f32(&format!("{}.mlp.experts.w2_weight_outer_scale_denominator", p))? },
                mxsp2_data: packed.each_ref().map(|v| if v.is_empty() { std::ptr::null() } else { v.as_ptr() }),
                mxsp2_bytes: packed.each_ref().map(Vec::len),
            };
            gpu.upload_layer(phys as i32, is_global, &up)?;
        }

        eprintln!(
            "[LOAD] Uploaded all 24 Inkling-2-Mini NVFP4+BF16 layers onto GB10 in {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        // R227: Auto-load native BF16 Inkling2Vision tower (422 tensors, 636.5 MB) when present.
        if st.tensor_bytes("model.visual.proj_out.weight").is_ok() {
            let tv0 = Instant::now();
            let mut vis_layers = [inkling_cuda::VisionLayerUploadRaw {
                ln1_w: std::ptr::null(),
                ln1_b: std::ptr::null(),
                q_w: std::ptr::null(),
                q_b: std::ptr::null(),
                k_w: std::ptr::null(),
                k_b: std::ptr::null(),
                v_w: std::ptr::null(),
                v_b: std::ptr::null(),
                o_w: std::ptr::null(),
                o_b: std::ptr::null(),
                ls1: std::ptr::null(),
                ln2_w: std::ptr::null(),
                ln2_b: std::ptr::null(),
                fc1_w: std::ptr::null(),
                fc1_b: std::ptr::null(),
                fc2_w: std::ptr::null(),
                fc2_b: std::ptr::null(),
                ls2: std::ptr::null(),
            }; 23];
            let ptr = |name: &str| -> Result<*const std::ffi::c_void> {
                Ok(st.tensor_bytes(name)?.as_ptr() as *const std::ffi::c_void)
            };
            for l in 0..23 {
                let p = format!("model.visual.backbone.layers.{}", l);
                vis_layers[l] = inkling_cuda::VisionLayerUploadRaw {
                    ln1_w: ptr(&format!("{}.ln_1.weight", p))?,
                    ln1_b: ptr(&format!("{}.ln_1.bias", p))?,
                    q_w: ptr(&format!("{}.self_attn.q_proj.weight", p))?,
                    q_b: ptr(&format!("{}.self_attn.q_proj.bias", p))?,
                    k_w: ptr(&format!("{}.self_attn.k_proj.weight", p))?,
                    k_b: ptr(&format!("{}.self_attn.k_proj.bias", p))?,
                    v_w: ptr(&format!("{}.self_attn.v_proj.weight", p))?,
                    v_b: ptr(&format!("{}.self_attn.v_proj.bias", p))?,
                    o_w: ptr(&format!("{}.self_attn.out_proj.weight", p))?,
                    o_b: ptr(&format!("{}.self_attn.out_proj.bias", p))?,
                    ls1: ptr(&format!("{}.ls_1.gamma", p))?,
                    ln2_w: ptr(&format!("{}.ln_2.weight", p))?,
                    ln2_b: ptr(&format!("{}.ln_2.bias", p))?,
                    fc1_w: ptr(&format!("{}.mlp.c_fc.weight", p))?,
                    fc1_b: ptr(&format!("{}.mlp.c_fc.bias", p))?,
                    fc2_w: ptr(&format!("{}.mlp.c_proj.weight", p))?,
                    fc2_b: ptr(&format!("{}.mlp.c_proj.bias", p))?,
                    ls2: ptr(&format!("{}.ls_2.gamma", p))?,
                };
            }
            let up = inkling_cuda::VisionUploadRaw {
                patch_embed_w: ptr("model.visual.backbone.embeddings.patch_embedding.weight")?,
                pos_embed: ptr("model.visual.backbone.embeddings.position_embedding")?,
                class_embed: ptr("model.visual.backbone.embeddings.class_embedding")?,
                cls_pos_embed: ptr("model.visual.backbone.embeddings.cls_position_embedding")?,
                ln_pre_w: ptr("model.visual.backbone.ln_pre.weight")?,
                ln_pre_b: ptr("model.visual.backbone.ln_pre.bias")?,
                layers: vis_layers,
                proj_in_w: ptr("model.visual.proj_in.weight")?,
                proj_out_w: ptr("model.visual.proj_out.weight")?,
            };
            gpu.upload_vision(&up)?;
            eprintln!(
                "[VISION] Loaded 422 native BF16 Inkling2Vision tensors (636.5 MB) in {:.2}s",
                tv0.elapsed().as_secs_f64()
            );
        }

        let digit_codec = DigitCodec::from_tokenizer(&tokenizer);
        eprintln!(
            "[LOAD] Built DigitCodec with {} pure-ASCII 1..3-digit tokens",
            digit_codec.tok_to_digits.len()
        );

        Ok(Self {
            budget,
            gpu,
            tokenizer,
            digit_codec,
            adapter_slots: BTreeMap::new(),
            adapter_descriptors: BTreeMap::new(),
            max_lora_slots: max_loras as usize,
            max_concurrent_seqs: max_seqs as usize,
            active_inplace_slot: -1,
            dflash_loaded: false,
            drafter_kind: "none",
            drafter_ctx_cap: 0,
            ddtree: ddtree_env_enabled(),
            prefix_cache: PrefixCacheState::default(),
        })
    }

    /// Auto-select drafter: explicit `--drafter-dir` > Spark 5-layer `DFlash2DraftModel` > bundled 3-layer `mtp.safetensors`.
    pub fn load_dflash_auto(
        &mut self,
        model_dir: &Path,
        drafter_dir: Option<&Path>,
        hot_vocab_path: Option<&Path>,
        ctx_cap: i32,
    ) -> Result<()> {
        if let Some(dir) = drafter_dir {
            if dir.join("model.safetensors").exists() {
                return self.load_dflash2_v5(dir, hot_vocab_path, ctx_cap);
            }
            if dir.join("mtp.safetensors").exists() {
                return self.load_dflash(dir, hot_vocab_path, ctx_cap);
            }
            anyhow::bail!("--drafter-dir {} contains neither model.safetensors nor mtp.safetensors", dir.display());
        }
        let default_v5 = Path::new(DEFAULT_DFLASH2_V5_DIR);
        if default_v5.join("model.safetensors").exists() && default_v5.join("config.json").exists() {
            return self.load_dflash2_v5(default_v5, hot_vocab_path, ctx_cap);
        }
        self.load_dflash(model_dir, hot_vocab_path, ctx_cap)
    }

/// R11: Load the 5-layer `incoai/Inkling-2-Mini-DFlash2` drafter (`model.safetensors`, 81 tensors)
/// or auto-detected Apache-2.0 `cfkydev/Inkling-2-Mini-Looped-DFlash2` (86 tensors, `block_size=16`),
/// quantize its linear layers to FP8 E4M3 on GPU, and build the 64K FP8 hot-vocab head.
pub fn load_dflash2_v5(
    &mut self,
    drafter_dir: &Path,
    hot_vocab_path: Option<&Path>,
    ctx_cap: i32,
) -> Result<()> {
    let t0 = Instant::now();
    let cfg_path = drafter_dir.join("config.json");
    let cfg_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("failed reading {}", cfg_path.display()))?,
    )
    .with_context(|| format!("invalid JSON in {}", cfg_path.display()))?;
    let meta = parse_dflash2_config_meta(&cfg_json)?;

    let st_path = drafter_dir.join("model.safetensors");
    let st = SafeTensorsFile::open(&st_path)
        .with_context(|| format!("failed opening {}", st_path.display()))?;
    let has_loop_ctrl = st
        .validate_dflash2_v5_or_looped()
        .with_context(|| format!("incompatible DFlash2 checkpoint {}", st_path.display()))?;
    if has_loop_ctrl != meta.has_loop_ctrl {
        anyhow::bail!(
            "DFlash2 config/checkpoint mismatch in {}: config loop_controller={}, safetensors loop_controller={}",
            drafter_dir.display(),
            meta.has_loop_ctrl,
            has_loop_ctrl
        );
    }
    let dloop_passes = d5_dloop_passes_env(has_loop_ctrl);
    let (loop_msg_norm, loop_down, loop_forget, loop_gain, loop_step_emb) = if has_loop_ctrl {
        (
            st.tensor_bytes("loop_controller.msg_norm.weight")?.as_ptr(),
            st.tensor_bytes("loop_controller.down.weight")?.as_ptr(),
            st.tensor_bytes("loop_controller.forget.weight")?.as_ptr(),
            st.tensor_bytes("loop_controller.gain.weight")?.as_ptr(),
            st.tensor_bytes("loop_controller.step_emb")?.as_ptr(),
        )
    } else {
        (
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    let hot_limit = std::env::var("INKLING_HOT_VOCAB_LIMIT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| (1024..=200_058).contains(&n))
        .unwrap_or(65_536);
    let hot_ids = load_hot_vocab_ids(hot_vocab_path, hot_limit)?;

    let layer_up = |l: usize| -> Result<InklingDFlash2V5LayerUpload> {
        let p = format!("layers.{}", l);
        Ok(InklingDFlash2V5LayerUpload {
            input_ln: st.tensor_bytes(&format!("{}.input_layernorm.weight", p))?.as_ptr(),
            post_attn_ln: st.tensor_bytes(&format!("{}.post_attention_layernorm.weight", p))?.as_ptr(),
            q_proj: st.tensor_bytes(&format!("{}.self_attn.q_proj.weight", p))?.as_ptr(),
            k_proj: st.tensor_bytes(&format!("{}.self_attn.k_proj.weight", p))?.as_ptr(),
            v_proj: st.tensor_bytes(&format!("{}.self_attn.v_proj.weight", p))?.as_ptr(),
            o_proj: st.tensor_bytes(&format!("{}.self_attn.o_proj.weight", p))?.as_ptr(),
            q_norm: st.tensor_bytes(&format!("{}.self_attn.q_norm.weight", p))?.as_ptr(),
            k_norm: st.tensor_bytes(&format!("{}.self_attn.k_norm.weight", p))?.as_ptr(),
            attn_conv_base: st.tensor_bytes(&format!("{}.attention_conv.base_kernel", p))?.as_ptr(),
            attn_conv_proj: st.tensor_bytes(&format!("{}.attention_conv.kernel_projection.weight", p))?.as_ptr(),
            mlp_conv_base: st.tensor_bytes(&format!("{}.mlp_conv.base_kernel", p))?.as_ptr(),
            mlp_conv_proj: st.tensor_bytes(&format!("{}.mlp_conv.kernel_projection.weight", p))?.as_ptr(),
            gate_proj: st.tensor_bytes(&format!("{}.mlp.gate_proj.weight", p))?.as_ptr(),
            up_proj: st.tensor_bytes(&format!("{}.mlp.up_proj.weight", p))?.as_ptr(),
            down_proj: st.tensor_bytes(&format!("{}.mlp.down_proj.weight", p))?.as_ptr(),
        })
    };

    let up = InklingDFlash2V5Upload {
        fc_weight: st.tensor_bytes("fc.weight")?.as_ptr(),
        hidden_norm: st.tensor_bytes("hidden_norm.weight")?.as_ptr(),
        final_norm: st.tensor_bytes("norm.weight")?.as_ptr(),
        layers: [layer_up(0)?, layer_up(1)?, layer_up(2)?, layer_up(3)?, layer_up(4)?],
        sel_hidden_proj: st.tensor_bytes("candidate_selector.hidden_projection.weight")?.as_ptr(),
        sel_pred_cb: st.tensor_bytes("candidate_selector.predecessor_codebook")?.as_ptr(),
        sel_succ_cb: st.tensor_bytes("candidate_selector.successor_codebook")?.as_ptr(),
        final_logit_softcap: meta.softcap,
        mask_token_id: meta.mask_token_id,
        hot_vocab_ids: if hot_ids.is_empty() { std::ptr::null() } else { hot_ids.as_ptr() },
        hot_vocab_n: hot_ids.len() as i32,
        block_size: meta.block_size,
        all_swa: i32::from(meta.all_swa),
        swa_window: meta.swa_window,
        has_loop_ctrl: i32::from(has_loop_ctrl),
        loop_rank: meta.loop_rank,
        loop_max_loops: meta.loop_max_loops,
        loop_h_blend: meta.loop_h_blend,
        dloop_passes,
        loop_msg_norm,
        loop_down,
        loop_forget,
        loop_gain,
        loop_step_emb,
    };

    self.gpu.upload_dflash2_v5(&up, ctx_cap)?;
    self.dflash_loaded = true;
    self.drafter_kind = if has_loop_ctrl {
        "dflash2-looped-fp8"
    } else {
        "dflash2-v5-fp8"
    };
    self.drafter_ctx_cap = ctx_cap.max(0) as usize;
    if has_loop_ctrl {
        eprintln!(
            "[runtime] Loaded Looped-DFlash2 (block_size={}, all_swa={}, W={}, rank={}, max_loops={}, h_blend={:.3}, dloop_passes={})",
            meta.block_size, meta.all_swa, meta.swa_window, meta.loop_rank, meta.loop_max_loops, meta.loop_h_blend, dloop_passes
        );
    }
        eprintln!(
            "[DFLASH2-V5] Loaded 5-layer FP8 DFlash2DraftModel + {}-token FP8 hot-vocab head (ctx_cap={}, mask_id={}, softcap={:.1}) in {:.2}s",
            if hot_ids.is_empty() { 200_058 } else { hot_ids.len() },
            ctx_cap,
            meta.mask_token_id,
            meta.softcap,
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Load the native 3-layer DFlash2 / DSpark speculative drafter (`mtp.safetensors`, 607 MiB)
    /// and quantize the frequency-sorted FP8 hot-vocab draft head on GB10.
    pub fn load_dflash(
        &mut self,
        model_dir: &Path,
        hot_vocab_path: Option<&Path>,
        ctx_cap: i32,
    ) -> Result<()> {
        let t0 = Instant::now();
        let mtp_path = model_dir.join("mtp.safetensors");
        let st = SafeTensorsFile::open(&mtp_path)
            .with_context(|| format!("failed opening {}", mtp_path.display()))?;

        let hot_ids = load_hot_vocab_ids(hot_vocab_path, 32_768)?;

        let layer_up = |l: usize| -> Result<InklingDFlashLayerUpload> {
            let p = format!("layers.{}", l);
            Ok(InklingDFlashLayerUpload {
                dflare_norm: st.tensor_bytes(&format!("{}.dflare_norm.weight", p))?.as_ptr(),
                input_ln: st.tensor_bytes(&format!("{}.input_layernorm.weight", p))?.as_ptr(),
                post_attn_ln: st.tensor_bytes(&format!("{}.post_attention_layernorm.weight", p))?.as_ptr(),
                q_proj: st.tensor_bytes(&format!("{}.self_attn.q_proj.weight", p))?.as_ptr(),
                k_proj: st.tensor_bytes(&format!("{}.self_attn.k_proj.weight", p))?.as_ptr(),
                v_proj: st.tensor_bytes(&format!("{}.self_attn.v_proj.weight", p))?.as_ptr(),
                o_proj: st.tensor_bytes(&format!("{}.self_attn.o_proj.weight", p))?.as_ptr(),
                k_proj_ctx: st.tensor_bytes(&format!("{}.self_attn.k_proj_ctx.weight", p))?.as_ptr(),
                v_proj_ctx: st.tensor_bytes(&format!("{}.self_attn.v_proj_ctx.weight", p))?.as_ptr(),
                q_norm: st.tensor_bytes(&format!("{}.self_attn.q_norm.weight", p))?.as_ptr(),
                k_norm: st.tensor_bytes(&format!("{}.self_attn.k_norm.weight", p))?.as_ptr(),
                k_norm_ctx: st.tensor_bytes(&format!("{}.self_attn.k_norm_ctx.weight", p))?.as_ptr(),
                gate_proj: st.tensor_bytes(&format!("{}.mlp.gate_proj.weight", p))?.as_ptr(),
                up_proj: st.tensor_bytes(&format!("{}.mlp.up_proj.weight", p))?.as_ptr(),
                down_proj: st.tensor_bytes(&format!("{}.mlp.down_proj.weight", p))?.as_ptr(),
            })
        };

        let up = InklingDFlashUpload {
            fuse_weight: st.tensor_bytes("fuse_weight")?.as_ptr(),
            mask_embed: st.tensor_bytes("mask_embed")?.as_ptr(),
            final_norm: st.tensor_bytes("norm.weight")?.as_ptr(),
            layers: [layer_up(0)?, layer_up(1)?, layer_up(2)?],
            mkv_dflare_norm: st.tensor_bytes("markov_head.dflare_norm.weight")?.as_ptr(),
            mkv_w1: st.tensor_bytes("markov_head.markov_w1.weight")?.as_ptr(),
            mkv_rnn_proj_w: st.tensor_bytes("markov_head.rnn_proj.weight")?.as_ptr(),
            mkv_rnn_proj_b: st.tensor_bytes("markov_head.rnn_proj.bias")?.as_ptr(),
            mkv_hidden_out_w: st.tensor_bytes("markov_head.hidden_out.weight")?.as_ptr(),
            mkv_hidden_out_b: st.tensor_bytes("markov_head.hidden_out.bias")?.as_ptr(),
            hot_vocab_ids: if hot_ids.is_empty() { std::ptr::null() } else { hot_ids.as_ptr() },
            hot_vocab_n: hot_ids.len() as i32,
        };

        self.gpu.upload_dflash(&up, ctx_cap)?;
        self.dflash_loaded = true;
        self.drafter_kind = "dflash2-v3-mtp";
        self.drafter_ctx_cap = ctx_cap.max(0) as usize;
        eprintln!(
            "[DFLASH2] Loaded 3-layer MTP/DFlash2 drafter + {}-token FP8 hot-vocab head (ctx_cap={}) in {:.2}s",
            if hot_ids.is_empty() { 200_058 } else { hot_ids.len() },
            ctx_cap,
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Load a `.ilora` fine-tune into a resident GB10 GPU slot with strict ABI validation & rollback.
    /// Enforces exact per-projection dimensions, BF16 byte lengths, 8-aligned ranks, uniform family
    /// `(rank, scale)`, rejects unrecognized modules, and clears the GPU slot on any mid-upload failure.
    pub fn load_ilora(&mut self, alias: &str, ilora_path: &Path) -> Result<i32> {
        let slot = validate_new_adapter_alias(alias, &self.adapter_slots, self.max_lora_slots)?;
        let t0 = Instant::now();
        let bundle = IloraBundle::open((slot + 1) as u32, ilora_path)?;
        anyhow::ensure!(
            !bundle.modules.is_empty(),
            "adapter '{}' contains zero LoRA modules",
            alias
        );

        // Phase 1: Validate every module descriptor, exact ABI dims, aligned rank, family uniformity, and payload size.
        let mut attn_family: Option<(usize, u32)> = None;
        let mut ctrl_family: Option<(usize, u32)> = None;
        let mut uploads: Vec<(bool, i32, i32, i32, f32, &[u8], &[u8])> = Vec::with_capacity(bundle.modules.len());
        for (key, m) in &bundle.modules {
            let a = bundle.tensor_bytes(&m.a_key)?;
            let b = bundle.tensor_bytes(&m.b_key)?;
            let spec = validate_ilora_abi_entry(
                alias,
                key,
                m.rank,
                m.in_features,
                m.out_features,
                m.scale,
                a.len(),
                b.len(),
                &mut attn_family,
                &mut ctrl_family,
            )?;
            uploads.push((
                spec.is_ctrl,
                spec.phys_layer,
                spec.sub_idx,
                m.rank as i32,
                m.scale,
                a,
                b,
            ));
        }

        // Phase 2: Upload validated tensors transactionally; clear GPU slot on any error.
        let uploaded = uploads.len();
        for (is_ctrl, phys, si, rank, scale, a, b) in uploads {
            if let Err(e) = self.gpu.upload_lora_module(slot, is_ctrl, phys, si, rank, scale, a, b) {
                let _ = self.gpu.clear_lora_slot(slot);
                return Err(e.into());
            }
        }

        self.adapter_slots.insert(alias.to_string(), slot);
        self.adapter_descriptors.insert(alias.to_string(), bundle.descriptor.clone());
        eprintln!(
            "[LORA] Loaded '{}' (run_id={}, {}/{} modules, {:.2} MiB) -> GPU slot {} in {:.1} ms",
            alias,
            bundle.descriptor.name,
            uploaded,
            bundle.descriptor.num_modules,
            bundle.descriptor.size_bytes as f64 / (1024.0 * 1024.0),
            slot,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(slot)
    }

    #[allow(dead_code)]
    pub fn resolve_slot(&self, model_name: &str) -> Result<i32> {
        resolve_adapter_slot_strict(model_name, &self.adapter_slots)
    }

    /// Disabled in-place BF16 delta swap: BF16 merge/unmerge is mathematically irreversible and
    /// diverges from immutable `PICO12` weights. Always keep base immutable and route via SGMV.
    #[allow(dead_code)]
    pub fn swap_inplace(&mut self, _slot: i32) -> Result<f64> {
        anyhow::bail!(
            "in-place BF16 LoRA mutation is disabled to keep base weights strictly immutable (BF16 merge/unmerge is irreversible and diverges from PICO12); route per-request via resident Multi-LoRA SGMV"
        )
    }

    /// Run exact teacher-forced prefill on `tokens` and return `(next_argmax, logits_f32 [200058])`.
    pub fn eval_next_token_logits(
        &mut self,
        tokens: &[u32],
        adapter_slot: i32,
    ) -> Result<(u32, Vec<f32>)> {
        anyhow::ensure!(!tokens.is_empty(), "tokens must be non-empty");
        self.prefix_cache.invalidate_all();
        self.gpu.reset_kv()?;
        for (pos, &tok) in tokens[..tokens.len() - 1].iter().enumerate() {
            let _ = self.gpu.forward_token(tok, pos, adapter_slot, false, None)?;
        }
        let mut logits = vec![0.0f32; 200_058];
        let next_tok = self.gpu.forward_token(
            *tokens.last().unwrap(),
            tokens.len() - 1,
            adapter_slot,
            true,
            Some(&mut logits),
        )?;
        Ok((next_tok, logits))
    }

    /// Greedy end-to-end generation returning `(generated_tokens, ttft_ms, decode_tps)`.
    pub fn generate_greedy(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
    ) -> Result<(Vec<u32>, f64, f64)> {
        anyhow::ensure!(!prompt_tokens.is_empty(), "prompt_tokens must be non-empty");
        self.prefix_cache.invalidate_all();
        self.gpu.reset_kv()?;

        let t0 = Instant::now();
        for (pos, &tok) in prompt_tokens[..prompt_tokens.len() - 1].iter().enumerate() {
            let _ = self.gpu.forward_token(tok, pos, adapter_slot, false, None)?;
        }
        let mut cur_tok = self.gpu.forward_token(
            *prompt_tokens.last().unwrap(),
            prompt_tokens.len() - 1,
            adapter_slot,
            true,
            None,
        )?;
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut out = Vec::with_capacity(max_new_tokens);
        out.push(cur_tok);
        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;

        let t_dec = Instant::now();
        let mut pos = prompt_tokens.len();
        while out.len() < max_new_tokens && cur_tok != eos {
            cur_tok = self.gpu.forward_token(cur_tok, pos, adapter_slot, true, None)?;
            out.push(cur_tok);
            pos += 1;
        }
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
        let decode_tps = if out.len() > 1 {
            (out.len() - 1) as f64 / dec_s
        } else {
            1000.0 / ttft_ms.max(1e-3)
        };
        Ok((out, ttft_ms, decode_tps))
    }

    /// R7: Fast chunked-M8 prefill + CUDA-Graph-captured `M=1` unspeculated greedy decode.
    pub fn generate_greedy_graph(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
    ) -> Result<(Vec<u32>, f64, f64)> {
        anyhow::ensure!(!prompt_tokens.is_empty(), "prompt_tokens must be non-empty");
        self.prefix_cache.invalidate_all();
        self.gpu.reset_kv()?;

        let t0 = Instant::now();
        let n = prompt_tokens.len();
        let mut pos = 0usize;
        while n - pos >= 64 {
            let chunk = (n - pos - 1).min(pf_max_chunk());
            self.gpu.prefill_chunk(&prompt_tokens[pos..pos + chunk], pos, adapter_slot, false)?;
            pos += chunk;
        }
        let mut argmax = [0u32; 8];
        let mut last_chunk_len = 1usize;
        while pos < n {
            let chunk = (n - pos).min(8);
            let is_last = pos + chunk == n;
            self.gpu.forward_batch(
                &prompt_tokens[pos..pos + chunk],
                pos,
                adapter_slot,
                is_last,
                false,
                false,
                if is_last { Some(&mut argmax[..chunk]) } else { None },
            )?;
            last_chunk_len = chunk;
            pos += chunk;
        }
        let mut cur_tok = argmax[last_chunk_len - 1];
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut out = Vec::with_capacity(max_new_tokens);
        out.push(cur_tok);
        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;

        let t_dec = Instant::now();
        while out.len() < max_new_tokens && cur_tok != eos {
            let tok_arr = [cur_tok];
            let mut pred = [0u32; 1];
            self.gpu.forward_batch(&tok_arr, pos, adapter_slot, true, false, false, Some(&mut pred))?;
            cur_tok = pred[0];
            out.push(cur_tok);
            pos += 1;
        }
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
        let decode_tps = if out.len() > 1 {
            (out.len() - 1) as f64 / dec_s
        } else {
            1000.0 / ttft_ms.max(1e-3)
        };
        Ok((out, ttft_ms, decode_tps))
    }

    /// R8/R16: Lossless Speculative Decoding (Native DFlash2 + SAM 12->8->4-gram Hybrid +
    /// optional DDTree branching verify + CUDA-Graph Target Verification + Exact SConv4 Rollback).
    /// Mathematically guaranteed to match `generate_greedy_graph` token-for-token!
    pub fn generate_speculative_dflash2(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
        enable_sam: bool,
    ) -> Result<SpecDecodeMetrics> {
        let use_ddtree = self.ddtree;
        self.generate_speculative_dflash2_ex(
            prompt_tokens,
            max_new_tokens,
            adapter_slot,
            enable_sam,
            use_ddtree,
        )
    }

    pub fn generate_speculative_dflash2_ex(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
        enable_sam: bool,
        enable_ddtree: bool,
    ) -> Result<SpecDecodeMetrics> {
        let mut noop = |_ids: &[u32]| true;
        let mut never_yield = || false;
        let (res, verify_steps, _yielded) = self.generate_speculative_core(
            prompt_tokens,
            max_new_tokens,
            adapter_slot,
            false, // non-streaming callers start clean with reset_kv
            false,
            enable_sam,
            enable_ddtree,
            None,
            &mut noop,
            &mut never_yield,
        )?;
        Ok(SpecDecodeMetrics {
            generated_tokens: res.generated_tokens,
            ttft_ms: res.ttft_ms,
            decode_tps: res.decode_tps,
            mean_accept_len: res.mean_accept_len.unwrap_or(1.0),
            mean_verify_m: res.mean_verify_m.unwrap_or(8.0),
            verify_steps,
            sam_hits: res.sam_hits,
            mean_draft_ms: res.mean_draft_ms,
            mean_verify_ms: res.mean_verify_ms,
        })
    }

    fn prefill_range(
        &mut self,
        prompt_tokens: &[u32],
        start_pos: usize,
        end_pos: usize,
        adapter_slot: i32,
        inject_dflash_ctx: bool,
    ) -> Result<()> {
        let mut pos = start_pos;
        while end_pos.saturating_sub(pos) >= 64 {
            let chunk = (end_pos - pos).min(pf_max_chunk());
            let inj = inject_dflash_ctx && (pos + chunk <= self.drafter_ctx_cap);
            if let Err(e) = self.gpu.prefill_chunk(
                &prompt_tokens[pos..pos + chunk],
                pos,
                adapter_slot,
                inj,
            ) {
                self.prefix_cache.invalidate_all();
                return Err(e.into());
            }
            pos += chunk;
        }
        while pos < end_pos {
            let chunk = (end_pos - pos).min(8);
            let inj = inject_dflash_ctx && (pos + chunk <= self.drafter_ctx_cap);
            if let Err(e) = self.gpu.forward_batch(
                &prompt_tokens[pos..pos + chunk],
                pos,
                adapter_slot,
                false,
                false,
                inj,
                None,
            ) {
                self.prefix_cache.invalidate_all();
                return Err(e.into());
            }
            pos += chunk;
        }
        Ok(())
    }

    /// Prefill `prompt_tokens` using 0-ULP `cache_salt`-isolated prefix-cache checkpoints
    /// (slot 1 at `n - 128` when `n >= 256`, slot 0 at `n - 1` when `n >= 2`).
    /// Returns `(first_tok, last_f_rnn_idx, cached_prompt_tokens)`.
    fn prefill_prompt_with_prefix_cache(
        &mut self,
        prompt_tokens: &[u32],
        adapter_slot: i32,
        cache_salt: Option<&str>,
        inject_dflash_ctx: bool,
        use_prefix_cache: bool,
    ) -> Result<(u32, usize, usize)> {
        let n = prompt_tokens.len();
        let mut cached_prompt_tokens = 0usize;
        let mut pos = 0usize;

        if use_prefix_cache {
            if let Some((slot_idx, hit_len)) =
                self.prefix_cache.find_best_hit(prompt_tokens, adapter_slot, cache_salt)
            {
                if let Err(e) = self.gpu.restore_prefix_ckpt(slot_idx as i32) {
                    self.prefix_cache.invalidate_all();
                    return Err(e.into());
                }
                self.prefix_cache.on_restore(slot_idx);
                pos = hit_len;
                cached_prompt_tokens = hit_len;
            } else {
                self.prefix_cache.invalidate_all();
                self.gpu.reset_kv()?;
            }
        } else {
            self.prefix_cache.invalidate_all();
            self.gpu.reset_kv()?;
        }

        let drafter_ctx_cap = self.drafter_ctx_cap;
        let ckpt_slot1 = (use_prefix_cache && n >= 256).then(|| n - 128);
        let can_save_ckpt_with_draft = |end_pos: usize| !inject_dflash_ctx || end_pos <= drafter_ctx_cap;
        if use_prefix_cache && pf_single_pass_8k_enabled() && n >= 2 && pos < n - 1 {
            let plan = plan_prefill_chunks(pos, n - 1, pf_max_chunk(), ckpt_slot1, true);
            for step in plan {
                let len = step.end - step.start;
                let inj = inject_dflash_ctx && (step.end <= self.drafter_ctx_cap);
                let allow_ckpt_save = step.ckpt_slot1_pos.is_some() && can_save_ckpt_with_draft(step.end);
                if allow_ckpt_save {
                    let cp = step.ckpt_slot1_pos.unwrap();
                    let ckpt_m = cp - step.start;
                    if let Err(e) = self.gpu.prefill_chunk_ckpt(
                        &prompt_tokens[step.start..step.end],
                        step.start,
                        adapter_slot,
                        inj,
                        1,
                        ckpt_m,
                    ) {
                        self.prefix_cache.invalidate_all();
                        return Err(e.into());
                    }
                    self.prefix_cache.record_save(1, &prompt_tokens[..cp], adapter_slot, cache_salt);
                } else if len >= 64 {
                    if let Err(e) = self.gpu.prefill_chunk(
                        &prompt_tokens[step.start..step.end],
                        step.start,
                        adapter_slot,
                        inj,
                    ) {
                        self.prefix_cache.invalidate_all();
                        return Err(e.into());
                    }
                } else {
                    self.prefill_range(prompt_tokens, step.start, step.end, adapter_slot, inject_dflash_ctx)?;
                }
            }
            if can_save_ckpt_with_draft(n - 1) {
                if let Err(e) = self.gpu.save_prefix_ckpt(0) {
                    self.prefix_cache.invalidate_all();
                    return Err(e.into());
                }
                self.prefix_cache.record_save(0, &prompt_tokens[..n - 1], adapter_slot, cache_salt);
            }
        } else {
            if let Some(mid) = ckpt_slot1 {
                if pos < mid {
                    self.prefill_range(prompt_tokens, pos, mid, adapter_slot, inject_dflash_ctx)?;
                    pos = mid;
                    if can_save_ckpt_with_draft(mid) {
                        if let Err(e) = self.gpu.save_prefix_ckpt(1) {
                            self.prefix_cache.invalidate_all();
                            return Err(e.into());
                        }
                        self.prefix_cache.record_save(1, &prompt_tokens[..mid], adapter_slot, cache_salt);
                    }
                }
            }

            if use_prefix_cache && n >= 2 && pos < n - 1 {
                self.prefill_range(prompt_tokens, pos, n - 1, adapter_slot, inject_dflash_ctx)?;
                if can_save_ckpt_with_draft(n - 1) {
                    if let Err(e) = self.gpu.save_prefix_ckpt(0) {
                        self.prefix_cache.invalidate_all();
                        return Err(e.into());
                    }
                    self.prefix_cache.record_save(0, &prompt_tokens[..n - 1], adapter_slot, cache_salt);
                }
            } else if !use_prefix_cache && n > 1 {
                self.prefill_range(prompt_tokens, pos, n - 1, adapter_slot, inject_dflash_ctx)?;
            }
        }

        let mut argmax = [0u32; 1];
        let inj_last = inject_dflash_ctx && (n <= self.drafter_ctx_cap);
        if let Err(e) = self.gpu.forward_batch(
            &prompt_tokens[n - 1..n],
            n - 1,
            adapter_slot,
            true,
            false,
            inj_last,
            Some(&mut argmax),
        ) {
            self.prefix_cache.invalidate_all();
            return Err(e.into());
        }
        // Fail closed before emitting the first token if any KV12S spill pool overflowed during prefill.
        // When INKLING_SKIP_DUP_OVF_SYNC!=0 (default 1, =0 kill-switch), rely on forward_batch having already
        // synced and returned -20 if any KV12S spill pool overflowed (inkling_runtime.cu:3824-3834).
        static SKIP_DUP_OVF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let skip_dup_ovf = *SKIP_DUP_OVF.get_or_init(|| {
            std::env::var("INKLING_SKIP_DUP_OVF_SYNC").ok().as_deref() != Some("0")
        });
        if !skip_dup_ovf {
            if let Err(e) = self.gpu.check_kv12s_overflow() {
                self.prefix_cache.invalidate_all();
                return Err(e.into());
            }
        }
        Ok((argmax[0], 0, cached_prompt_tokens))
    }

    /// True token-streaming M=1 CUDA-Graph greedy decode with 0-ULP `cache_salt`-isolated prefix caching.
    pub fn generate_greedy_graph_stream(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
        ignore_eos: bool,
        cache_salt: Option<&str>,
        on_tokens: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<StreamGenResult> {
        anyhow::ensure!(!prompt_tokens.is_empty(), "prompt_tokens must be non-empty");
        let t0 = Instant::now();
        let (mut cur_tok, _last_f_rnn_idx, cached_prompt_tokens) =
            self.prefill_prompt_with_prefix_cache(prompt_tokens, adapter_slot, cache_salt, false, true)?;
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let n = prompt_tokens.len();
        if max_new_tokens == 0 {
            self.prefix_cache.update_max_written(n);
            return Ok(StreamGenResult {
                generated_tokens: Vec::new(),
                ttft_ms,
                decode_tps: 0.0,
                mean_accept_len: None,
                mean_verify_m: None,
                sam_hits: 0,
                ext_hits: 0,
                mean_draft_ms: 0.0,
                mean_verify_ms: 0.0,
                cached_prompt_tokens,
                hit_eos: false,
            });
        }

        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;
        let mut out = Vec::with_capacity(max_new_tokens.min(MAX_OUTPUT_VEC_PREALLOC));
        out.push(cur_tok);
        let mut client_ok = on_tokens(&[cur_tok]);
        let mut hit_eos = !ignore_eos && cur_tok == eos;

        let t_dec = Instant::now();
        let mut pos = n;
        while client_ok && out.len() < max_new_tokens && (ignore_eos || !hit_eos) {
            let tok_arr = [cur_tok];
            let mut pred = [0u32; 1];
            if let Err(e) = self.gpu.forward_batch(&tok_arr, pos, adapter_slot, true, false, false, Some(&mut pred)) {
                self.prefix_cache.invalidate_all();
                return Err(e.into());
            }
            cur_tok = pred[0];
            out.push(cur_tok);
            client_ok = on_tokens(&[cur_tok]);
            pos += 1;
            if !ignore_eos && cur_tok == eos {
                hit_eos = true;
            }
        }
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
        let decode_tps = if out.len() > 1 {
            (out.len() - 1) as f64 / dec_s
        } else {
            1000.0 / ttft_ms.max(1e-3)
        };
        self.prefix_cache.update_max_written(pos);

        Ok(StreamGenResult {
            generated_tokens: out,
            ttft_ms,
            decode_tps,
            mean_accept_len: None,
            mean_verify_m: None,
            sam_hits: 0,
            ext_hits: 0,
            mean_draft_ms: 0.0,
            mean_verify_ms: 0.0,
            cached_prompt_tokens,
            hit_eos,
        })
    }

    /// True token-streaming DFlash2 + SAM (+ optional DDTree) speculative decode
    /// with 0-ULP `cache_salt`-isolated prefix caching and `ignore_eos` support.
    #[allow(dead_code)]
    pub fn generate_speculative_stream(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
        ignore_eos: bool,
        cache_salt: Option<&str>,
        on_tokens: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<StreamGenResult> {
        let mut never_yield = || false;
        let (res, _yielded) = self.generate_speculative_stream_yieldable(
            prompt_tokens,
            max_new_tokens,
            adapter_slot,
            ignore_eos,
            cache_salt,
            on_tokens,
            &mut never_yield,
        )?;
        Ok(res)
    }

    /// Yieldable variant of `generate_speculative_stream`: if `should_yield()` returns `true`
    /// after a committed step, stops cleanly leaving slot 0's KV/SWA/SConv intact and returns
    /// `Some((pos, next_anchor_tok))` so the continuous-batching scheduler can promote it to C>=2!
    #[allow(clippy::too_many_arguments)]
    pub fn generate_speculative_stream_yieldable(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
        ignore_eos: bool,
        cache_salt: Option<&str>,
        on_tokens: &mut dyn FnMut(&[u32]) -> bool,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<(StreamGenResult, Option<(usize, u32)>)> {
        let enable_ddtree = self.ddtree;
        let (res, _verify_steps, yielded) = self.generate_speculative_core(
            prompt_tokens,
            max_new_tokens,
            adapter_slot,
            true,
            ignore_eos,
            true,
            enable_ddtree,
            cache_salt,
            on_tokens,
            should_yield,
        )?;
        Ok((res, yielded))
    }

    /// Unified speculative decode state machine (single source of truth for streaming & non-streaming callers).
    #[allow(clippy::too_many_arguments)]
    fn generate_speculative_core(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
        use_prefix_cache: bool,
        ignore_eos: bool,
        enable_sam: bool,
        enable_ddtree: bool,
        cache_salt: Option<&str>,
        on_tokens: &mut dyn FnMut(&[u32]) -> bool,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<(StreamGenResult, usize, Option<(usize, u32)>)> {
        anyhow::ensure!(self.dflash_loaded, "DFlash2 drafter not loaded; call load_dflash() first");
        anyhow::ensure!(!prompt_tokens.is_empty(), "prompt_tokens must be non-empty");

        let t0 = Instant::now();
        let (mut anchor_tok, mut last_f_rnn_idx, cached_prompt_tokens) =
            self.prefill_prompt_with_prefix_cache(
                prompt_tokens,
                adapter_slot,
                cache_salt,
                true,
                use_prefix_cache,
            )?;
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let n = prompt_tokens.len();
        if max_new_tokens == 0 {
            if use_prefix_cache {
                self.prefix_cache.update_max_written(n);
            }
            return Ok((
                StreamGenResult {
                    generated_tokens: Vec::new(),
                    ttft_ms,
                    decode_tps: 0.0,
                    mean_accept_len: Some(1.0),
                    mean_verify_m: Some(1.0),
                    sam_hits: 0,
                    ext_hits: 0,
                    mean_draft_ms: 0.0,
                    mean_verify_ms: 0.0,
                    cached_prompt_tokens,
                    hit_eos: false,
                },
                0,
                None,
            ));
        }

        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;
        let cap_new = max_new_tokens.min(MAX_OUTPUT_VEC_PREALLOC);
        let mut history: Vec<u32> = Vec::with_capacity(n.saturating_add(cap_new));
        history.extend_from_slice(prompt_tokens);
        history.push(anchor_tok);
        let use_short_boost = enable_sam && sam_short_boost_enabled();
        let mut csam = if use_short_boost {
            let mut c = crate::suffix_automaton::ContextSuffixAutomaton::new();
            let safe_len = history.len().saturating_sub(1);
            c.sync_to(&history[..safe_len]);
            Some(c)
        } else {
            None
        };
        let use_online_budget = crate::online_budget::online_budget_enabled();
        let mut online_budget = if use_online_budget {
            Some(crate::online_budget::OnlineBudget::new())
        } else {
            None
        };
        let mut sam = RollingSuffixMatcher::new();
        if enable_sam {
            sam.sync_before_query_with_digits(&history, &self.digit_codec);
        }

        let mut out = Vec::with_capacity(cap_new);
        out.push(anchor_tok);
        let mut client_ok = on_tokens(&[anchor_tok]);
        let mut hit_eos = !ignore_eos && anchor_tok == eos;

        let mut pos = n;
        let mut max_written_pos = pos;
        let mut verify_steps = 0usize;
        let mut total_accepted = 0usize;
        let mut total_verify_m = 0usize;
        let mut sam_hits = 0usize;
        let mut sam_streak = 0usize;
        let mut non_sam_streak = 0usize;
        let mut ext_hits = 0usize;
        let mut total_draft_ms = 0.0f64;
        let mut total_verify_ms = 0.0f64;
        let mut accepted_ema = 5.0f64;
        let is_v5 =
            self.drafter_kind == "dflash2-v5-fp8" || self.drafter_kind == "dflash2-looped-fp8";
        let drafter_blk = if is_v5 {
            self.gpu.dflash_block_size().clamp(8, 16)
        } else {
            MAX_VERIFY_M
        };
        let sam_cap_m = if is_v5 { sam_max_m_env() } else { MAX_VERIFY_M };
        let max_kv_toks = (self.budget.allocated_global_kv_pages as usize) * 128;
        let ddtree_auto_margin: Option<f32> = match std::env::var("INKLING_DDTREE_AUTO_MARGIN") {
            Ok(v) => v
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|&x| x.is_finite() && x > 0.0),
            Err(_) => {
                if enable_ddtree {
                    None
                } else {
                    Some(2.3)
                }
            }
        };
        let ddtree_active = (enable_ddtree || ddtree_auto_margin.is_some()) && is_v5;
        let mut margin_ema = 3.0f32;
        let mut auto_tree_on = false;
        let mut yielded_state: Option<(usize, u32)> = None;

        let t_dec = Instant::now();
        while client_ok && out.len() < max_new_tokens && (ignore_eos || !hit_eos) {
            let td = Instant::now();
            let mut draft_block = [anchor_tok; MAX_SAM_VERIFY_M];
            let mut sam_len = 0usize;
            let mut used_sam = false;
            let mut used_sam_record = false;
            let mut used_draft = false;
            let mut mean_margin = 0.0f32;
            let mut looped16_probs: Option<[f32; 15]> = None;
            let mut looped16_margins: Option<[f32; 15]> = None;
            let mut tree_opt = None;

            if enable_sam {
                sam.sync_before_query_with_digits(&history, &self.digit_codec);
                if let Some(cs) = csam.as_mut() {
                    let safe_len = history.len().saturating_sub(1);
                    cs.sync_to(&history[..safe_len]);
                }
                if let Some((sam_draft, len)) = sam.match_draft_16(&history, anchor_tok, sam_cap_m) {
                    draft_block = sam_draft;
                    sam_len = len;
                    used_sam = true;
                    sam_hits += 1;
                } else if sam_record_enabled() {
                    if let Some((rec_draft, len)) = sam.match_repeating_record_16(
                        &history,
                        anchor_tok,
                        &self.digit_codec,
                        sam_cap_m,
                    ) {
                        draft_block = rec_draft;
                        sam_len = len;
                        used_sam = true;
                        used_sam_record = true;
                        sam_hits += 1;
                    }
                }
            }

            // Fail-safe guard: never attend drafter past its allocated ctx_cap (v3, v5, or looped-16).
            let drafter_oob = self.drafter_ctx_cap == 0 || pos + drafter_blk >= self.drafter_ctx_cap;
            if !used_sam && !drafter_oob {
                used_draft = true;
                {
                    static RECENT_VOCAB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    if *RECENT_VOCAB.get_or_init(|| {
                        std::env::var("INKLING_DFLASH2_RECENT_VOCAB").ok().as_deref() != Some("0")
                    }) {
                        let tail_start = history.len().saturating_sub(2048);
                        if self.gpu.dflash_set_recent_vocab(&history[tail_start..]) < 0 {
                            eprintln!("[WARN] dflash_set_recent_vocab failed; recent shortlist disabled for this step");
                        }
                    }
                }
                let use_tree_step = ddtree_active && match ddtree_auto_margin {
                    Some(_thr) => auto_tree_on,
                    None => true,
                };
                if use_tree_step {
                    match self.gpu.dflash_draft_tree(anchor_tok, pos, ddtree_max_nodes()) {
                        Ok(tree) => {
                            mean_margin = tree.mean_margin;
                            if mean_margin.is_finite() {
                                margin_ema = 0.7 * margin_ema + 0.3 * mean_margin;
                                if let Some(thr) = ddtree_auto_margin {
                                    auto_tree_on = if auto_tree_on {
                                        margin_ema <= thr + 0.15
                                    } else {
                                        margin_ema < thr - 0.15
                                    };
                                }
                            } else {
                                margin_ema = 3.0;
                                auto_tree_on = false;
                            }
                            tree_opt = Some(tree);
                        }
                        Err(e) => {
                            self.prefix_cache.invalidate_all();
                            return Err(e.into());
                        }
                    }
                } else if drafter_blk == 16 {
                    // Looped-DFlash2 P0 fix: fetch ALL 16 draft tokens + 15 probs/margins
                    // so Pass-1's refined [lp+1..16) tail reaches target verification!
                    match self.gpu.draft_block16_conf(anchor_tok, pos, last_f_rnn_idx) {
                        Ok((toks, probs15, margins15, margin)) => {
                            draft_block[..16].copy_from_slice(&toks);
                            looped16_probs = Some(probs15);
                            looped16_margins = Some(margins15);
                            mean_margin = margin;
                            if mean_margin.is_finite() {
                                margin_ema = 0.7 * margin_ema + 0.3 * mean_margin;
                                if let Some(thr) = ddtree_auto_margin {
                                    auto_tree_on = if auto_tree_on {
                                        margin_ema <= thr + 0.15
                                    } else {
                                        margin_ema < thr - 0.15
                                    };
                                }
                            } else {
                                margin_ema = 3.0;
                                auto_tree_on = false;
                            }
                        }
                        Err(e) => {
                            self.prefix_cache.invalidate_all();
                            return Err(e.into());
                        }
                    }
                } else {
                    match self.gpu.draft_block8_conf(anchor_tok, pos, last_f_rnn_idx) {
                        Ok((toks, margin)) => {
                            draft_block[..8].copy_from_slice(&toks);
                            mean_margin = margin;
                            if mean_margin.is_finite() {
                                margin_ema = 0.7 * margin_ema + 0.3 * mean_margin;
                                if let Some(thr) = ddtree_auto_margin {
                                    auto_tree_on = if auto_tree_on {
                                        margin_ema <= thr + 0.15
                                    } else {
                                        margin_ema < thr - 0.15
                                    };
                                }
                            } else {
                                margin_ema = 3.0;
                                auto_tree_on = false;
                            }
                        }
                        Err(e) => {
                            self.prefix_cache.invalidate_all();
                            return Err(e.into());
                        }
                    }
                }
            }
            let step_draft_ms = td.elapsed().as_secs_f64() * 1000.0;
            total_draft_ms += step_draft_ms;
            let mut remember_tail_info: Option<([u32; 8], [f32; 7])> = None;

            let remaining = max_new_tokens.saturating_sub(out.len()) + 1;
            let tokens_left = max_new_tokens.saturating_sub(out.len());

            // LoopFill: probe SAM/Graft on the primary path of a branching DDTree before tree verify.
            let mut tree_graft_m: Option<usize> = None;
            if enable_sam && sam_cap_m > MAX_VERIFY_M {
                if let Some(tree) = tree_opt.as_ref().filter(|t| !t.is_linear() && tokens_left > 2) {
                    let (prim_toks, prim_probs, prim_len) = extract_tree_primary_path(tree);
                    if prim_len == 8 {
                        if let Some((ext_draft, ext_len, ext_probs)) = sam.extend_neural_draft_16_with_digits(
                            &history,
                            &prim_toks,
                            Some(&prim_probs),
                            None,
                            vcap_calibrated_enabled(),
                            Some(&self.digit_codec),
                            remaining.min(sam_cap_m),
                        ) {
                            let ext_cap = cap_verify_m_for_pos(pos, remaining.min(ext_len), max_kv_toks);
                            let mut best_m = 1usize;
                            let mut best_tps = -1.0f64;
                            for &m in &GRAPH_VERIFY_WIDTHS {
                                if m > ext_cap {
                                    break;
                                }
                                let tps = expected_accept_from_probs(&ext_probs, m)
                                    / (GB10_DRAFT_MS + gb10_verify_latency_ms(m));
                                if tps > best_tps {
                                    best_tps = tps;
                                    best_m = m;
                                }
                            }
                            let tree_exp_acc: f64 = tree.probs[..tree.node_count]
                                .iter()
                                .map(|&p| if p.is_finite() { p.clamp(0.0, 1.0) as f64 } else { 0.0 })
                                .sum();
                            let tree_tps = tree_exp_acc / (GB10_DRAFT_MS + gb10_verify_latency_ms(tree.node_count));
                            if best_m >= 12 && best_tps > tree_tps * 1.05 {
                                ext_hits += 1;
                                draft_block = ext_draft;
                                tree_graft_m = Some(best_m);
                                tree_opt = None;
                            }
                        }
                    }
                }
            }

            // Branching DDTree verify path.
            if let Some(tree) = tree_opt.as_ref().filter(|t| {
                if t.is_linear() || tokens_left <= 2 {
                    return false;
                }
                let max_d = t.depth[..t.node_count].iter().copied().max().unwrap_or(0) as usize;
                span_stays_in_split_bucket(pos, max_d + 1, max_kv_toks)
            }) {
                let verify_m = tree.node_count;
                let max_d = tree.depth[..verify_m].iter().copied().max().unwrap_or(0) as usize;
                max_written_pos = max_written_pos.max(pos + max_d + 1);
                let tv = Instant::now();
                let mut target_preds = [0u32; MAX_SAM_VERIFY_M];
                if let Err(e) = self.gpu.forward_tree(
                    tree,
                    pos,
                    adapter_slot,
                    true,
                    Some(&mut target_preds[..verify_m]),
                ) {
                    self.prefix_cache.invalidate_all();
                    return Err(e.into());
                }
                total_verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
                verify_steps += 1;
                total_verify_m += verify_m;

                let (mut win_path, mut bonus_tok) = walk_tree_greedy_accept(
                    &tree.parent,
                    &tree.tokens,
                    &target_preds,
                    verify_m,
                );
                if win_path.len() > tokens_left {
                    win_path.truncate(tokens_left.max(1));
                    bonus_tok = target_preds[win_path[win_path.len() - 1] as usize];
                }
                let accepted = win_path.len();
                accepted_ema = 0.65 * accepted_ema + 0.35 * (accepted as f64);
                non_sam_streak += 1;
                if non_sam_streak >= 2 {
                    sam_streak = 0;
                }

                if let Err(e) = self.gpu.commit_tree_state(&win_path, pos, true) {
                    self.prefix_cache.invalidate_all();
                    return Err(e.into());
                }
                pos += accepted;
                last_f_rnn_idx = accepted - 1;
                total_accepted += accepted;

                let mut step_toks = [0u32; MAX_SAM_VERIFY_M];
                let mut step_n = 0usize;
                for &node_idx in &win_path[1..] {
                    if out.len() >= max_new_tokens { break; }
                    let tok = tree.tokens[node_idx as usize];
                    out.push(tok);
                    history.push(tok);
                    step_toks[step_n] = tok;
                    step_n += 1;
                    if !ignore_eos && tok == eos {
                        hit_eos = true;
                        break;
                    }
                }
                if (ignore_eos || !hit_eos) && out.len() < max_new_tokens {
                    out.push(bonus_tok);
                    history.push(bonus_tok);
                    step_toks[step_n] = bonus_tok;
                    step_n += 1;
                    if !ignore_eos && bonus_tok == eos {
                        hit_eos = true;
                    }
                }
                if step_n > 0 {
                    client_ok = on_tokens(&step_toks[..step_n]);
                }
                anchor_tok = bonus_tok;
                if client_ok && out.len() < max_new_tokens && (ignore_eos || !hit_eos) && should_yield() {
                    yielded_state = Some((pos, anchor_tok));
                    break;
                }
                continue;
            }

            // Linear fast-path: SAM, linear DFlash2 (+ neural-prefix extension), LoopFill graft, or safe M=1 fallback.
            let verify_m = if !used_sam && !used_draft {
                1
            } else if let Some(gm) = tree_graft_m {
                gm
            } else if let Some(tree) = tree_opt.as_ref() {
                let (prim_toks, prim_probs, prim_len) = extract_tree_primary_path(tree);
                let tn = prim_len.max(1).min(MAX_SAM_VERIFY_M);
                draft_block[..tn].copy_from_slice(&prim_toks[..tn]);
                if enable_sam && sam_cap_m > MAX_VERIFY_M && tn == 8 {
                    let mut neural8 = [anchor_tok; 8];
                    neural8.copy_from_slice(&prim_toks[..8]);
                    if let Some((ext_draft, ext_len, ext_probs)) = sam.extend_neural_draft_16_with_digits(
                        &history,
                        &neural8,
                        Some(&prim_probs),
                        None,
                        vcap_calibrated_enabled(),
                        Some(&self.digit_codec),
                        remaining.min(sam_cap_m),
                    ) {
                        ext_hits += 1;
                        draft_block = ext_draft;
                        let ext_cap = cap_verify_m_for_pos(pos, remaining.min(ext_len), max_kv_toks);
                        let mut best_m = 1usize;
                        let mut best_tps = -1.0f64;
                        for &m in &GRAPH_VERIFY_WIDTHS {
                            if m > ext_cap {
                                break;
                            }
                            let exp_acc = expected_accept_from_probs(&ext_probs, m);
                            let tps = exp_acc / (GB10_DRAFT_MS + gb10_verify_latency_ms(m));
                            if tps > best_tps {
                                best_tps = tps;
                                best_m = m;
                            }
                        }
                        best_m
                    } else {
                        cap_verify_m_for_pos(pos, remaining.min(tn), max_kv_toks)
                    }
                } else {
                    cap_verify_m_for_pos(pos, remaining.min(tn), max_kv_toks)
                }
            } else if !used_sam && drafter_oob {
                1
            } else if !used_sam && looped16_probs.is_some() {
                let p15 = looped16_probs.as_ref().unwrap();
                let m15 = looped16_margins.as_ref().unwrap();
                let desired = select_adaptive_verify_width_specdec_cal_cap(
                    accepted_ema,
                    false,
                    mean_margin,
                    Some(p15.as_slice()),
                    Some(m15.as_slice()),
                    vcap_calibrated_enabled(),
                    remaining.min(16),
                    16,
                );
                cap_verify_m_for_pos(pos, desired, max_kv_toks)
            } else {
                let (pos_probs, pos_margins) = if !used_sam {
                    (
                        self.gpu.dflash_last_draft_confidences(),
                        self.gpu.dflash_last_draft_margins(),
                    )
                } else {
                    (None, None)
                };
                if !used_sam && enable_sam && sam_cap_m > MAX_VERIFY_M {
                    let mut neural8 = [anchor_tok; 8];
                    neural8.copy_from_slice(&draft_block[..8]);
                    if let Some((ext_draft, ext_len, ext_probs)) = sam.extend_neural_draft_16_with_digits(
                        &history,
                        &neural8,
                        pos_probs.as_ref().map(|p| p.as_slice()),
                        pos_margins.as_ref().map(|m| m.as_slice()),
                        vcap_calibrated_enabled(),
                        Some(&self.digit_codec),
                        remaining.min(sam_cap_m),
                    ) {
                        ext_hits += 1;
                        draft_block = ext_draft;
                        let ext_cap = cap_verify_m_for_pos(pos, remaining.min(ext_len), max_kv_toks);
                        let mut best_m = 1usize;
                        let mut best_tps = -1.0f64;
                        for &m in &GRAPH_VERIFY_WIDTHS {
                            if m > ext_cap {
                                break;
                            }
                            let exp_acc = expected_accept_from_probs(&ext_probs, m);
                            let tps = exp_acc / (GB10_DRAFT_MS + gb10_verify_latency_ms(m));
                            if tps > best_tps {
                                best_tps = tps;
                                best_m = m;
                            }
                        }
                        best_m
                    } else {
                        let desired = if use_short_boost || use_online_budget {
                            if let Some(probs_arr) = pos_probs.as_ref() {
                                if probs_arr.iter().any(|p| !p.is_finite())
                                    || pos_margins
                                        .as_ref()
                                        .is_some_and(|ms| ms.iter().any(|m| !m.is_finite()))
                                    || probs_arr.iter().all(|&p| p <= 0.0)
                                {
                                    1
                                } else {
                                    let margins_arr = pos_margins.unwrap_or([mean_margin; 7]);
                                    let mut eff_probs = [0.0f32; 7];
                                    let cal_on = vcap_calibrated_enabled();
                                    for k in 0..7 {
                                        let base_p = if cal_on {
                                            calibrate_draft_slot_prob(k, probs_arr[k], margins_arr[k]) as f32
                                        } else {
                                            probs_arr[k].clamp(0.0, 1.0)
                                        };
                                        let scaled = if let Some(ob) = online_budget.as_ref() {
                                            (base_p as f64 * ob.tail_scale(k)).clamp(0.0, 1.0) as f32
                                        } else {
                                            base_p
                                        };
                                        eff_probs[k] = scaled;
                                    }
                                    if let Some(cs) = csam.as_ref() {
                                        let _ = apply_sam_short_boost(
                                            cs,
                                            anchor_tok,
                                            &mut draft_block,
                                            probs_arr,
                                            &margins_arr,
                                            &mut eff_probs,
                                        );
                                    }
                                    let min_p1 = spec_min_p1_env();
                                    if min_p1 > 0.0 && (eff_probs[0] as f64) < min_p1 {
                                        1
                                    } else {
                                        let draft_ms = online_budget
                                            .as_ref()
                                            .map(|ob| ob.draft_ms(GB10_DRAFT_MS))
                                            .unwrap_or(GB10_DRAFT_MS);
                                        let cap = remaining.min(MAX_VERIFY_M);
                                        let mut best_m = 1usize;
                                        let mut best_tps = -1.0f64;
                                        for &m in &GRAPH_VERIFY_WIDTHS {
                                            if m > cap {
                                                break;
                                            }
                                            let v_prior = gb10_verify_latency_ms(m);
                                            let v_ms = online_budget
                                                .as_ref()
                                                .map(|ob| ob.verify_ms(m, v_prior))
                                                .unwrap_or(v_prior);
                                            let exp_acc = expected_accept_from_probs(&eff_probs, m);
                                            let tps = exp_acc / (draft_ms + v_ms);
                                            if tps > best_tps {
                                                best_tps = tps;
                                                best_m = m;
                                            }
                                        }
                                        if online_budget.is_some() {
                                            let mut d8 = [anchor_tok; 8];
                                            d8.copy_from_slice(&draft_block[..8]);
                                            remember_tail_info = Some((d8, eff_probs));
                                        }
                                        best_m
                                    }
                                }
                            } else {
                                select_adaptive_verify_width_specdec_cal(
                                    accepted_ema,
                                    false,
                                    mean_margin,
                                    None,
                                    pos_margins.as_ref().map(|m| m.as_slice()),
                                    vcap_calibrated_enabled(),
                                    remaining.min(MAX_VERIFY_M),
                                )
                            }
                        } else {
                            select_adaptive_verify_width_specdec_cal(
                                accepted_ema,
                                false,
                                mean_margin,
                                pos_probs.as_ref().map(|p| p.as_slice()),
                                pos_margins.as_ref().map(|m| m.as_slice()),
                                vcap_calibrated_enabled(),
                                remaining.min(MAX_VERIFY_M),
                            )
                        };
                        cap_verify_m_for_pos(pos, desired, max_kv_toks)
                    }
                } else {
                    let step_sam_cap = if used_sam_record {
                        match sam_streak {
                            0 => sam_cap_m.min(128),
                            _ => sam_cap_m,
                        }
                    } else {
                        match sam_streak {
                            0 => sam_cap_m.min(16),
                            1 => sam_cap_m.min(64),
                            _ => sam_cap_m,
                        }
                    };
                    let max_step_m = if used_sam { step_sam_cap.min(sam_len) } else { MAX_VERIFY_M };
                    let desired = select_adaptive_verify_width_specdec_cal(
                        accepted_ema,
                        used_sam,
                        mean_margin,
                        pos_probs.as_ref().map(|p| p.as_slice()),
                        pos_margins.as_ref().map(|m| m.as_slice()),
                        vcap_calibrated_enabled(),
                        remaining.min(max_step_m),
                    );
                    cap_verify_m_for_pos(pos, desired, max_kv_toks)
                }
            };

            max_written_pos = max_written_pos.max(pos + verify_m);
            let tv = Instant::now();
            let mut target_preds = [0u32; MAX_SAM_VERIFY_M];
            if let Err(e) = self.gpu.forward_batch(
                &draft_block[..verify_m],
                pos,
                adapter_slot,
                true,
                true,
                false,
                Some(&mut target_preds[..verify_m]),
            ) {
                self.prefix_cache.invalidate_all();
                return Err(e.into());
            }
            let step_verify_ms = tv.elapsed().as_secs_f64() * 1000.0;
            total_verify_ms += step_verify_ms;
            if let Some(ob) = online_budget.as_mut() {
                let d_opt = if used_draft { Some(step_draft_ms) } else { None };
                ob.observe_step(verify_m, step_verify_ms, d_opt, gb10_verify_latency_ms(verify_m), GB10_DRAFT_MS);
            }
            verify_steps += 1;
            total_verify_m += verify_m;

            let mut accepted = 1usize;
            while accepted < verify_m && target_preds[accepted - 1] == draft_block[accepted] {
                accepted += 1;
            }
            let bonus_tok = target_preds[accepted - 1];
            accepted_ema = 0.65 * accepted_ema + 0.35 * (accepted as f64);
            if used_sam {
                if accepted >= 14 || (accepted == verify_m && verify_m >= 8) {
                    sam_streak = (sam_streak + 1).min(4);
                    non_sam_streak = 0;
                } else {
                    sam_streak = 0;
                }
            } else {
                non_sam_streak += 1;
                if non_sam_streak >= 2 {
                    sam_streak = 0;
                }
            }

            if let Err(e) = self.gpu.commit_spec_state(accepted, pos) {
                self.prefix_cache.invalidate_all();
                return Err(e.into());
            }
            let step_pos_base = pos;
            pos += accepted;
            last_f_rnn_idx = accepted - 1;
            total_accepted += accepted;

            let mut step_toks = [0u32; MAX_SAM_VERIFY_M];
            let mut step_n = 0usize;
            for &tok in &draft_block[1..accepted] {
                if out.len() >= max_new_tokens { break; }
                if let Some(ob) = online_budget.as_mut() {
                    ob.observe_emitted(step_pos_base + 1 + step_n, tok);
                }
                out.push(tok);
                history.push(tok);
                step_toks[step_n] = tok;
                step_n += 1;
                if !ignore_eos && tok == eos {
                    hit_eos = true;
                    break;
                }
            }
            if (ignore_eos || !hit_eos) && out.len() < max_new_tokens {
                if let Some(ob) = online_budget.as_mut() {
                    if let Some((d8, ep)) = remember_tail_info.take() {
                        if accepted == verify_m && verify_m < 8 {
                            // Remember tail starting at `step_pos_base + verify_m`, then immediately
                            // score `bonus_tok` (which IS the exact target token at that position!).
                            ob.remember_truncated_tail(step_pos_base, verify_m, &d8, &ep);
                        } else {
                            ob.reset_tail();
                        }
                    }
                    ob.observe_emitted(step_pos_base + 1 + step_n, bonus_tok);
                }
                out.push(bonus_tok);
                history.push(bonus_tok);
                step_toks[step_n] = bonus_tok;
                step_n += 1;
                if !ignore_eos && bonus_tok == eos {
                    hit_eos = true;
                }
            } else if let Some(ob) = online_budget.as_mut() {
                ob.reset_tail();
            }
            if step_n > 0 {
                client_ok = on_tokens(&step_toks[..step_n]);
            }
            anchor_tok = bonus_tok;
            if client_ok && out.len() < max_new_tokens && (ignore_eos || !hit_eos) && should_yield() {
                yielded_state = Some((pos, anchor_tok));
                break;
            }
        }

        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
        let decode_tps = if out.len() > 1 {
            (out.len() - 1) as f64 / dec_s
        } else {
            1000.0 / ttft_ms.max(1e-3)
        };
        let mean_accept_len = if verify_steps > 0 {
            total_accepted as f64 / verify_steps as f64
        } else {
            1.0
        };
        let mean_verify_m = if verify_steps > 0 {
            total_verify_m as f64 / verify_steps as f64
        } else {
            1.0
        };
        let (mean_draft_ms, mean_verify_ms) = if verify_steps > 0 {
            (total_draft_ms / verify_steps as f64, total_verify_ms / verify_steps as f64)
        } else {
            (0.0, 0.0)
        };
        if let Err(e) = self.gpu.check_kv12s_overflow() {
            self.prefix_cache.invalidate_all();
            return Err(e.into());
        }
        if yielded_state.is_some() {
            self.prefix_cache.invalidate_all();
        } else if use_prefix_cache {
            self.prefix_cache.update_max_written(max_written_pos);
        }

        Ok((
            StreamGenResult {
                generated_tokens: out,
                ttft_ms,
                decode_tps,
                mean_accept_len: Some(mean_accept_len),
                mean_verify_m: Some(mean_verify_m),
                sam_hits,
                ext_hits,
                mean_draft_ms,
                mean_verify_ms,
                cached_prompt_tokens,
                hit_eos,
            },
            verify_steps,
            yielded_state,
        ))
    }

    /// Phase B: Run a heterogeneous batch of concurrent queries (potentially targeting different
    /// resident LoRA adapters + Base simultaneously) in shared `forward_multi_seq` GPU steps!
    pub fn generate_parallel_multi_lora_batch(
        &mut self,
        requests: &[ParallelLoraRequest],
    ) -> Result<Vec<ParallelLoraResult>> {
        use crate::scheduler::MultiLoraScheduler;
        anyhow::ensure!(!requests.is_empty(), "parallel batch must be non-empty");
        anyhow::ensure!(
            requests.len() <= self.max_concurrent_seqs,
            "batch size {} exceeds max_concurrent_seqs {}",
            requests.len(),
            self.max_concurrent_seqs
        );
        self.prefix_cache.invalidate_all();
        self.gpu.reset_kv()?;

        let mut req_budget = MemoryBudgetRequest::preset_1m_bf16_multi_lora();
        req_budget.min_global_kv_tokens = (self.budget.allocated_global_kv_pages as usize * 128) as u64;
        req_budget.max_global_kv_tokens = Some(req_budget.min_global_kv_tokens);
        req_budget.max_concurrent_seqs = self.max_concurrent_seqs as u32;
        req_budget.max_resident_loras = self.max_lora_slots as u32;
        req_budget.kv_dtype = self.budget.kv_dtype;
        let mut sched = MultiLoraScheduler::new(&req_budget)?;

        struct ActiveItem {
            idx: usize,
            seq_id: u64,
            seq_slot: i32,
            adapter_slot: i32,
            adapter_id: Option<u32>,
            pos: usize,
            next_tok: u32,
            max_new_tokens: usize,
            ignore_eos: bool,
            out: Vec<u32>,
            hit_eos: bool,
            t_start: Instant,
        }

        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;
        let mut active: Vec<ActiveItem> = Vec::with_capacity(requests.len());
        let mut results: Vec<Option<ParallelLoraResult>> = vec![None; requests.len()];

        let make_desc = |slot: i32| -> Option<AdapterDescriptor> {
            if slot < 0 {
                return None;
            }
            Some(AdapterDescriptor {
                id: (slot + 1) as u32,
                name: format!("slot-{}", slot),
                num_modules: 264,
                attn_rank: 64,
                ctrl_rank: 16,
                size_bytes: Inkling2Config::DEFAULT_LORA_ADAPTER_BYTES,
            })
        };

        for (idx, r) in requests.iter().enumerate() {
            anyhow::ensure!(!r.prompt_tokens.is_empty(), "request {} prompt must be non-empty", r.label);
            anyhow::ensure!(
                r.adapter_slot >= -1 && r.adapter_slot < self.max_lora_slots as i32,
                "invalid adapter_slot {} for request {}",
                r.adapter_slot, r.label
            );
            let desc = make_desc(r.adapter_slot);
            let adapter_id = desc.as_ref().map(|d| d.id);
            let seq_id = sched.admit_sequence(desc, r.prompt_tokens.len())?;
            let st = sched.kv.get_sequence(seq_id).unwrap();
            let seq_slot = st.swa_slot as i32;
            let pages = st.global_blocks.clone();
            self.gpu.reset_seq_state(seq_slot)?;
            self.gpu.set_seq_block_table(seq_slot, &pages)?;

            let t_start = Instant::now();
            let n = r.prompt_tokens.len();
            let mut pos = 0usize;
            while n.saturating_sub(pos) >= 65 {
                let chunk = (n - 1 - pos).min(pf_max_chunk());
                self.gpu.prefill_seq_chunk(seq_slot, &r.prompt_tokens[pos..pos + chunk], pos, r.adapter_slot)?;
                pos += chunk;
            }
            while pos < n - 1 {
                self.gpu.forward_multi_seq(
                    &[r.prompt_tokens[pos]],
                    &[seq_slot],
                    &[pos],
                    &[r.adapter_slot],
                    false,
                    None,
                )?;
                pos += 1;
            }
            let mut first = [0u32; 1];
            self.gpu.forward_multi_seq(
                &[r.prompt_tokens[n - 1]],
                &[seq_slot],
                &[n - 1],
                &[r.adapter_slot],
                true,
                Some(&mut first),
            )?;
            let mut out = Vec::with_capacity(r.max_new_tokens.min(MAX_OUTPUT_VEC_PREALLOC));
            let mut hit_eos = false;
            if r.max_new_tokens > 0 {
                out.push(first[0]);
                hit_eos = !r.ignore_eos && first[0] == eos;
            }
            if out.len() >= r.max_new_tokens || hit_eos {
                let wall_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                results[idx] = Some(ParallelLoraResult {
                    label: r.label.clone(),
                    adapter_slot: r.adapter_slot,
                    per_seq_tps: if out.len() > 1 { (out.len() - 1) as f64 / (wall_ms / 1000.0).max(1e-6) } else { 0.0 },
                    prefill_ms: wall_ms,
                    decode_ms: 0.0,
                    generated_tokens: out,
                    hit_eos,
                    wall_ms,
                });
                sched.finish_sequence(seq_id)?;
            } else {
                active.push(ActiveItem {
                    idx,
                    seq_id,
                    seq_slot,
                    adapter_slot: r.adapter_slot,
                    adapter_id,
                    pos: n,
                    next_tok: first[0],
                    max_new_tokens: r.max_new_tokens,
                    ignore_eos: r.ignore_eos,
                    out,
                    hit_eos,
                    t_start,
                });
            }
        }

        let t_decode_all = Instant::now();
        let mut prefill_ms_map = vec![0.0f64; requests.len()];
        for item in &active {
            prefill_ms_map[item.idx] = item.t_start.elapsed().as_secs_f64() * 1000.0;
        }
        let mut toks = Vec::with_capacity(active.len());
        let mut sslots = Vec::with_capacity(active.len());
        let mut positions = Vec::with_capacity(active.len());
        let mut aslots = Vec::with_capacity(active.len());
        let mut argmax = vec![0u32; requests.len()];

        while !active.is_empty() {
            toks.clear();
            sslots.clear();
            positions.clear();
            aslots.clear();
            for item in &active {
                let old_pages = sched.kv.get_sequence(item.seq_id).unwrap().global_blocks.len();
                let updated = sched.append_tokens(item.seq_id, item.adapter_id, 1)?;
                if updated.len() > old_pages {
                    let pages_vec = updated.to_vec();
                    self.gpu.set_seq_block_table(item.seq_slot, &pages_vec)?;
                }
                toks.push(item.next_tok);
                sslots.push(item.seq_slot);
                positions.push(item.pos);
                aslots.push(item.adapter_slot);
            }
            let b = active.len();
            self.gpu.forward_multi_seq(&toks, &sslots, &positions, &aslots, true, Some(&mut argmax[..b]))?;

            let mut still_active = Vec::with_capacity(b);
            for (i, mut item) in active.into_iter().enumerate() {
                let tok = argmax[i];
                item.out.push(tok);
                item.pos += 1;
                item.next_tok = tok;
                if !item.ignore_eos && tok == eos {
                    item.hit_eos = true;
                }
                if item.out.len() >= item.max_new_tokens || item.hit_eos {
                    let wall_ms = item.t_start.elapsed().as_secs_f64() * 1000.0;
                    let decode_ms = t_decode_all.elapsed().as_secs_f64() * 1000.0;
                    results[item.idx] = Some(ParallelLoraResult {
                        label: requests[item.idx].label.clone(),
                        adapter_slot: item.adapter_slot,
                        per_seq_tps: if item.out.len() > 1 {
                            (item.out.len() - 1) as f64 / (decode_ms / 1000.0).max(1e-6)
                        } else {
                            0.0
                        },
                        prefill_ms: prefill_ms_map[item.idx],
                        decode_ms,
                        generated_tokens: item.out,
                        hit_eos: item.hit_eos,
                        wall_ms,
                    });
                    sched.finish_sequence(item.seq_id)?;
                } else {
                    still_active.push(item);
                }
            }
            active = still_active;
        }
        sched.kv.check_invariants().map_err(|e| anyhow::anyhow!(e))?;
        self.gpu.check_kv12s_overflow()?;
        Ok(results.into_iter().map(|o| o.expect("all requests finished")).collect())
    }

    /// R222: Verify & benchmark ragged multi-sequence linear speculative decoding
    /// (`forward_multi_seq_spec` + accepted-only `commit_multi_seq_spec`) with mixed LoRAs,
    /// mixed draft lengths `K_i` (including `0` and forced mismatch/rollback continuations).
    pub fn generate_parallel_multi_lora_spec_batch(
        &mut self,
        requests: &[ParallelLoraRequest],
        draft_lens_override: Option<&[usize]>,
        force_mismatch_every: Option<usize>,
    ) -> Result<Vec<ParallelLoraResult>> {
        use crate::scheduler::MultiLoraScheduler;
        anyhow::ensure!(!requests.is_empty(), "parallel spec batch must be non-empty");
        anyhow::ensure!(
            requests.len() <= self.max_concurrent_seqs,
            "batch size {} exceeds max_concurrent_seqs {}",
            requests.len(),
            self.max_concurrent_seqs
        );
        self.prefix_cache.invalidate_all();
        self.gpu.reset_kv()?;

        let mut req_budget = MemoryBudgetRequest::preset_1m_bf16_multi_lora();
        req_budget.min_global_kv_tokens = (self.budget.allocated_global_kv_pages as usize * 128) as u64;
        req_budget.max_global_kv_tokens = Some(req_budget.min_global_kv_tokens);
        req_budget.max_concurrent_seqs = self.max_concurrent_seqs as u32;
        req_budget.max_resident_loras = self.max_lora_slots as u32;
        req_budget.kv_dtype = self.budget.kv_dtype;
        let mut sched = MultiLoraScheduler::new(&req_budget)?;

        struct ActiveSpecItem {
            idx: usize,
            seq_id: u64,
            seq_slot: i32,
            adapter_slot: i32,
            adapter_id: Option<u32>,
            pos: usize,
            next_tok: u32,
            max_new_tokens: usize,
            ignore_eos: bool,
            out: Vec<u32>,
            hit_eos: bool,
            t_start: Instant,
            dflash_valid: bool,
            draft_k: usize,
            history: Vec<u32>,
            sam: RollingSuffixMatcher,
        }

        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;
        let ms_global_cap = self.gpu.dflash_ms_global_cap();
        let max_kv_toks = (self.budget.allocated_global_kv_pages as usize) * 128;
        let use_dflash = self.dflash_loaded && ms_global_cap > 0;
        let mut active: Vec<ActiveSpecItem> = Vec::with_capacity(requests.len());
        let mut results: Vec<Option<ParallelLoraResult>> = vec![None; requests.len()];

        let make_desc = |slot: i32| -> Option<AdapterDescriptor> {
            if slot < 0 {
                return None;
            }
            Some(AdapterDescriptor {
                id: (slot + 1) as u32,
                name: format!("slot-{}", slot),
                num_modules: 264,
                attn_rank: 64,
                ctrl_rank: 16,
                size_bytes: Inkling2Config::DEFAULT_LORA_ADAPTER_BYTES,
            })
        };

        for (idx, r) in requests.iter().enumerate() {
            anyhow::ensure!(!r.prompt_tokens.is_empty(), "request {} prompt must be non-empty", r.label);
            anyhow::ensure!(
                r.adapter_slot >= -1 && r.adapter_slot < self.max_lora_slots as i32,
                "invalid adapter_slot {} for request {}",
                r.adapter_slot, r.label
            );
            let desc = make_desc(r.adapter_slot);
            let adapter_id = desc.as_ref().map(|d| d.id);
            let seq_id = sched.admit_sequence(desc, r.prompt_tokens.len())?;
            let st = sched.kv.get_sequence(seq_id).unwrap();
            let seq_slot = st.swa_slot as i32;
            let pages = st.global_blocks.clone();
            self.gpu.reset_seq_state(seq_slot)?;
            self.gpu.set_seq_block_table(seq_slot, &pages)?;

            let t_start = Instant::now();
            let n = r.prompt_tokens.len();
            let mut pos = 0usize;
            while n.saturating_sub(pos) >= 65 {
                let chunk = (n - 1 - pos).min(pf_max_chunk());
                self.gpu.prefill_seq_chunk_ex(
                    seq_slot,
                    &r.prompt_tokens[pos..pos + chunk],
                    pos,
                    r.adapter_slot,
                    use_dflash,
                )?;
                pos += chunk;
            }
            while pos < n - 1 {
                self.gpu.forward_multi_seq_spec(
                    &[r.prompt_tokens[pos]],
                    &[seq_slot],
                    &[0],
                    &[1],
                    &[pos],
                    &[r.adapter_slot],
                    false,
                    None,
                )?;
                self.gpu.commit_multi_seq_spec(&[1], use_dflash)?;
                pos += 1;
            }
            let mut first = [0u32; 1];
            self.gpu.forward_multi_seq_spec(
                &[r.prompt_tokens[n - 1]],
                &[seq_slot],
                &[0],
                &[1],
                &[n - 1],
                &[r.adapter_slot],
                true,
                Some(&mut first),
            )?;
            self.gpu.commit_multi_seq_spec(&[1], use_dflash)?;
            let mut out = Vec::with_capacity(r.max_new_tokens.min(MAX_OUTPUT_VEC_PREALLOC));
            let mut hit_eos = false;
            if r.max_new_tokens > 0 {
                out.push(first[0]);
                hit_eos = !r.ignore_eos && first[0] == eos;
            }
            let draft_k = draft_lens_override
                .and_then(|s| s.get(idx).copied())
                .unwrap_or_else(|| if requests.len() <= 2 { 5 } else if requests.len() <= 6 { 3 } else { 5 })
                .min(7);
            if out.len() >= r.max_new_tokens || hit_eos {
                let wall_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                results[idx] = Some(ParallelLoraResult {
                    label: r.label.clone(),
                    adapter_slot: r.adapter_slot,
                    per_seq_tps: if out.len() > 1 { (out.len() - 1) as f64 / (wall_ms / 1000.0).max(1e-6) } else { 0.0 },
                    prefill_ms: wall_ms,
                    decode_ms: 0.0,
                    generated_tokens: out,
                    hit_eos,
                    wall_ms,
                });
                sched.finish_sequence(seq_id)?;
            } else {
                let mut history = Vec::with_capacity(n + r.max_new_tokens.min(MAX_OUTPUT_VEC_PREALLOC));
                history.extend_from_slice(&r.prompt_tokens);
                history.push(first[0]);
                let mut sam = RollingSuffixMatcher::new();
                sam.sync_before_query_with_digits(&history, &self.digit_codec);
                active.push(ActiveSpecItem {
                    idx,
                    seq_id,
                    seq_slot,
                    adapter_slot: r.adapter_slot,
                    adapter_id,
                    pos: n,
                    next_tok: first[0],
                    max_new_tokens: r.max_new_tokens,
                    ignore_eos: r.ignore_eos,
                    out,
                    hit_eos,
                    t_start,
                    dflash_valid: use_dflash && n <= ms_global_cap,
                    draft_k,
                    history,
                    sam,
                });
            }
        }

        let t_decode_all = Instant::now();
        let mut prefill_ms_map = vec![0.0f64; requests.len()];
        for item in &active {
            prefill_ms_map[item.idx] = item.t_start.elapsed().as_secs_f64() * 1000.0;
        }
        let mut step_num = 0usize;

        while !active.is_empty() {
            step_num += 1;
            let b = active.len();
            let mut toks: Vec<u32> = Vec::with_capacity(64);
            let mut sslots: Vec<i32> = Vec::with_capacity(b);
            let mut seg_starts: Vec<usize> = Vec::with_capacity(b);
            let mut pos_bases: Vec<usize> = Vec::with_capacity(b);
            let mut aslots: Vec<i32> = Vec::with_capacity(b);
            let mut seg_drafts: Vec<[u32; 8]> = Vec::with_capacity(b);
            let mut seg_lens: Vec<usize> = Vec::with_capacity(b);
            let mut neural_misses: Vec<(usize, i32, u32, usize, usize)> = Vec::new();
            let use_batch_draft = std::env::var("INKLING_MS_SPEC_BATCH_DRAFT")
                .ok()
                .as_deref()
                != Some("0");

            for (i, item) in active.iter_mut().enumerate() {
                let tokens_left = item.max_new_tokens.saturating_sub(item.out.len()).max(1);
                let reserve_rest = b - 1 - i;
                let max_t_here = 64usize.saturating_sub(i + reserve_rest).max(1);
                let mut max_l = (1 + item.draft_k).min(tokens_left).min(max_t_here).min(8);
                max_l = max_l.min(max_kv_toks.saturating_sub(item.pos)).max(1);
                for boundary in [1024usize, 16384usize] {
                    if item.pos < boundary && item.pos + max_l > boundary {
                        max_l = (boundary - item.pos).max(1);
                    }
                }
                let mut d8 = [item.next_tok; 8];
                let mut seg_len = 1usize;
                if max_l > 1 {
                    if force_mismatch_every.map_or(false, |ev| ev > 0 && step_num % ev == 0) {
                        for j in 1..max_l {
                            // Alternate distinct sentinel token IDs unlikely to match any prediction
                            // to stress rollback & accepted-only commit!
                            d8[j] = if j % 2 == 1 { 199_991 } else { 199_993 };
                        }
                        seg_len = max_l;
                    } else {
                        item.sam.sync_before_query_with_digits(&item.history, &self.digit_codec);
                        if let Some((sam_draft, slen)) = item.sam.match_draft_16(&item.history, item.next_tok, max_l) {
                            let eff = slen.min(max_l).max(1);
                            d8[..eff].copy_from_slice(&sam_draft[..eff]);
                            seg_len = eff;
                        } else if item.dflash_valid && item.pos + max_l <= ms_global_cap {
                            neural_misses.push((i, item.seq_slot, item.next_tok, item.pos, max_l));
                        }
                    }
                }
                seg_drafts.push(d8);
                seg_lens.push(seg_len);
            }

            // R225/Astra P1#2: Chunk neural misses in batches of <= 8 so >8 concurrent misses never abort.
            for chunk in neural_misses.chunks(8) {
                if use_batch_draft && chunk.len() >= 2 {
                    // r258 (Apache-2.0, chafreaky/spark-plug@4d9ee1bf): opt-in batched recent-256 cold vocab.
                    static D5_HOT_RECENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    if *D5_HOT_RECENT.get_or_init(|| {
                        std::env::var("INKLING_D5_HOT_RECENT").ok().as_deref() != Some("0")
                    }) {
                        for &(idx, slot, _anchor, _pos, _max_l) in chunk {
                            let hist = &active[idx].history;
                            let tail_start = hist.len().saturating_sub(2048);
                            if self.gpu.dflash_set_recent_vocab_slot(slot, &hist[tail_start..]) < 0 {
                                eprintln!("[WARN] dflash_set_recent_vocab_slot(slot={slot}) failed; shortlist suppressed");
                            }
                        }
                    }
                    let b_slots: Vec<i32> = chunk.iter().map(|x| x.1).collect();
                    let b_toks: Vec<u32> = chunk.iter().map(|x| x.2).collect();
                    let b_pos: Vec<usize> = chunk.iter().map(|x| x.3).collect();
                    let (drafts, probs, _margins, _means) = self.gpu.draft_block8_batch_seq(&b_slots, &b_toks, &b_pos)?;
                    let bsam = crate::suffix_automaton::batch_sam_config();
                    let mut conf_lens = [0usize; 16];
                    for (k, &(idx, _slot, anchor, _pos, max_l)) in chunk.iter().enumerate() {
                        anyhow::ensure!(
                            drafts[k][0] == anchor,
                            "batched drafter anchor mismatch (got {}, expected {})",
                            drafts[k][0],
                            anchor
                        );
                        seg_drafts[idx][..max_l].copy_from_slice(&drafts[k][..max_l]);
                        seg_lens[idx] = max_l;
                        if bsam.enabled && b <= 8 {
                            let mut conf_l = 1usize;
                            while conf_l < max_l && probs[k][conf_l - 1] >= 0.50 {
                                conf_l += 1;
                            }
                            conf_lens[idx] = conf_l;
                        }
                    }
                    // r258 (Apache-2.0, chafreaky/spark-plug@4d9ee1bf): opt-in greedy-only BatchSamMatcher.
                    // Only replace the full draft when SAM actually produces an extension beyond conf_l (P2-R02).
                    if bsam.enabled && b <= 8 {
                        let max_total = if b <= 4 { 32usize } else { 64usize };
                        let mut cur_total: usize = seg_lens.iter().sum();
                        for &(idx, _slot, anchor, _pos, max_l) in chunk {
                            let conf_l = conf_lens[idx].max(1).min(max_l);
                            if conf_l >= max_l {
                                continue;
                            }
                            if let Some(merged) = crate::suffix_automaton::batch_sam_match_draft(
                                &active[idx].history,
                                anchor,
                                &seg_drafts[idx][..conf_l],
                                max_l,
                                bsam.min_match,
                                bsam.max_k,
                                bsam.max_pos,
                            ) {
                                if merged.len() > seg_lens[idx] || merged.len() > conf_l {
                                    let old_l = seg_lens[idx];
                                    let base_total = cur_total.saturating_sub(old_l);
                                    let room = max_total.saturating_sub(base_total);
                                    let new_l = merged.len().min(room).max(conf_l);
                                    if new_l > old_l {
                                        seg_drafts[idx][..new_l].copy_from_slice(&merged[..new_l]);
                                        seg_lens[idx] = new_l;
                                        cur_total = base_total + new_l;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for &(idx, slot, anchor, pos, max_l) in chunk {
                        let (draft8, _margin) = self.gpu.draft_block8_conf_seq(slot, true, anchor, pos)?;
                        anyhow::ensure!(
                            draft8[0] == anchor,
                            "drafter anchor mismatch (got {}, expected {})",
                            draft8[0],
                            anchor
                        );
                        seg_drafts[idx][..max_l].copy_from_slice(&draft8[..max_l]);
                        seg_lens[idx] = max_l;
                    }
                }
            }

            for (i, item) in active.iter().enumerate() {
                let seg_start = toks.len();
                let seg_len = seg_lens[i].min(64usize.saturating_sub(toks.len() + (b - 1 - i))).max(1);
                toks.extend_from_slice(&seg_drafts[i][..seg_len]);
                sslots.push(item.seq_slot);
                seg_starts.push(seg_start);
                seg_lens[i] = seg_len;
                pos_bases.push(item.pos);
                aslots.push(item.adapter_slot);
            }

            let t_total = toks.len();
            let mut argmax = vec![0u32; t_total];
            self.gpu.forward_multi_seq_spec(
                &toks, &sslots, &seg_starts, &seg_lens, &pos_bases, &aslots, true, Some(&mut argmax),
            )?;

            let mut commit_lens = vec![0usize; b];
            let mut post: Vec<(ActiveSpecItem, Vec<u32>, usize, u32, bool)> = Vec::with_capacity(b);
            for (i, mut item) in active.into_iter().enumerate() {
                let ss = seg_starts[i];
                let sl = seg_lens[i];
                let mut emitted = Vec::with_capacity(sl);
                let mut finished = false;
                let mut next_tok = item.next_tok;
                for j in 0..sl {
                    let pred = argmax[ss + j];
                    emitted.push(pred);
                    next_tok = pred;
                    if !item.ignore_eos && pred == eos {
                        item.hit_eos = true;
                        finished = true;
                        break;
                    }
                    if item.out.len() + emitted.len() >= item.max_new_tokens {
                        finished = true;
                        break;
                    }
                    if j + 1 < sl && pred == toks[ss + j + 1] {
                        continue;
                    }
                    break;
                }
                let accepted = emitted.len().max(1);
                let commit_n = if finished { 0 } else { accepted };
                if commit_n > 0 {
                    let old_pages = sched.kv.get_sequence(item.seq_id).unwrap().global_blocks.len();
                    let updated = sched.append_tokens(item.seq_id, item.adapter_id, commit_n)?;
                    if updated.len() > old_pages {
                        let pvec = updated.to_vec();
                        self.gpu.set_seq_block_table(item.seq_slot, &pvec)?;
                    }
                }
                commit_lens[i] = commit_n;
                post.push((item, emitted, accepted, next_tok, finished));
            }
            self.gpu.commit_multi_seq_spec(&commit_lens, use_dflash)?;
            if std::env::var_os("INKLING_D5_AL_PROBE").is_some() {
                for chunk in neural_misses.chunks(8) {
                    if use_batch_draft && (4..=8).contains(&chunk.len()) {
                        let accepted: usize = chunk.iter().map(|&(i, _, _, _, _)| post[i].2).sum();
                        eprintln!("[D5AL] b={} accepted={} rows={}", chunk.len(), accepted, chunk.len());
                    }
                }
            }

            let mut still_active = Vec::with_capacity(b);
            for (mut item, emitted, accepted, next_tok, finished) in post {
                item.out.extend_from_slice(&emitted);
                item.history.extend_from_slice(&emitted);
                item.pos += accepted;
                item.next_tok = next_tok;
                item.dflash_valid &= item.pos <= ms_global_cap;
                if finished || item.out.len() >= item.max_new_tokens || item.hit_eos {
                    let wall_ms = item.t_start.elapsed().as_secs_f64() * 1000.0;
                    let decode_ms = t_decode_all.elapsed().as_secs_f64() * 1000.0;
                    results[item.idx] = Some(ParallelLoraResult {
                        label: requests[item.idx].label.clone(),
                        adapter_slot: item.adapter_slot,
                        per_seq_tps: if item.out.len() > 1 {
                            (item.out.len() - 1) as f64 / (decode_ms / 1000.0).max(1e-6)
                        } else {
                            0.0
                        },
                        prefill_ms: prefill_ms_map[item.idx],
                        decode_ms,
                        generated_tokens: item.out,
                        hit_eos: item.hit_eos,
                        wall_ms,
                    });
                    sched.finish_sequence(item.seq_id)?;
                } else {
                    still_active.push(item);
                }
            }
            active = still_active;
        }
        sched.kv.check_invariants().map_err(|e| anyhow::anyhow!(e))?;
        self.gpu.check_kv12s_overflow()?;
        Ok(results.into_iter().map(|o| o.expect("all requests finished")).collect())
    }

    /// Compute exact teacher-forced prompt token logprobs (`out[0] = None`, `out[i] = ln P(tok[i] | tok[..i])`).
    /// Protocol 6 exact greedy M=1 chat generation with full-vocab f64 log-softmax token traces.
    pub fn generate_chat_greedy_with_logprobs(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
        ignore_eos: bool,
        top_k: usize,
    ) -> Result<GreedyLogprobsResult> {
        anyhow::ensure!(!prompt_tokens.is_empty(), "prompt_tokens must be non-empty");
        self.prefix_cache.invalidate_all();
        self.gpu.reset_kv()?;

        let t0 = Instant::now();
        let n = prompt_tokens.len();
        let mut pos = 0usize;
        while n - pos >= 64 {
            let chunk = (n - pos - 1).min(pf_max_chunk());
            self.gpu.prefill_chunk(&prompt_tokens[pos..pos + chunk], pos, adapter_slot, false)?;
            pos += chunk;
        }
        while pos < n - 1 {
            let chunk = (n - 1 - pos).min(8);
            self.gpu.forward_batch(
                &prompt_tokens[pos..pos + chunk],
                pos,
                adapter_slot,
                false,
                false,
                false,
                None,
            )?;
            pos += chunk;
        }

        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;
        let k = top_k.min(20);
        let mut logits = vec![0.0f32; 200_058];
        let mut generated_tokens = Vec::with_capacity(max_new_tokens.min(4096));
        let mut traces = Vec::with_capacity(max_new_tokens.min(4096));
        let mut cur_tok = prompt_tokens[n - 1];
        let mut ttft_ms = 0.0f64;
        let mut t_dec = Instant::now();
        let mut hit_eos = false;

        for step in 0..max_new_tokens {
            let next_tok = self.gpu.forward_token(
                cur_tok,
                pos,
                adapter_slot,
                true,
                Some(&mut logits),
            )?;
            if step == 0 {
                ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                t_dec = Instant::now();
            }
            traces.push(compute_f64_log_softmax_topk(&logits, next_tok, k));
            generated_tokens.push(next_tok);
            pos += 1;
            cur_tok = next_tok;
            if next_tok == eos && !ignore_eos {
                hit_eos = true;
                break;
            }
        }
        let decode_tps = if generated_tokens.len() > 1 {
            (generated_tokens.len() - 1) as f64 / t_dec.elapsed().as_secs_f64().max(1e-6)
        } else {
            1000.0 / ttft_ms.max(1e-3)
        };
        if let Err(e) = self.gpu.check_kv12s_overflow() {
            self.prefix_cache.invalidate_all();
            return Err(e.into());
        }
        Ok(GreedyLogprobsResult {
            generated_tokens,
            traces,
            hit_eos,
            ttft_ms,
            decode_tps,
        })
    }

    /// Invalidates prefix cache and runs chunked prefill with exact BF16 unembed + FP32 softcap log-softmax.
    pub fn score_prompt_logprobs(
        &mut self,
        prompt_tokens: &[u32],
        adapter_slot: i32,
    ) -> Result<Vec<Option<f32>>> {
        let n = prompt_tokens.len();
        let mut out = vec![None; n];
        if n <= 1 {
            return Ok(out);
        }
        self.prefix_cache.invalidate_all();
        self.gpu.reset_kv()?;
        let mut pos = 0usize;
        let pf_chunk = pf_max_chunk();
        let mut next_ids = Vec::with_capacity(pf_chunk);
        let mut lps = Vec::with_capacity(pf_chunk);
        while pos < n {
            let chunk = (n - pos).min(pf_chunk);
            next_ids.clear();
            for i in 0..chunk {
                let nxt = if pos + i + 1 < n {
                    prompt_tokens[pos + i + 1] as i32
                } else {
                    -1
                };
                next_ids.push(nxt);
            }
            lps.resize(chunk, 0.0f32);
            self.gpu.prefill_chunk_logprobs(
                &prompt_tokens[pos..pos + chunk],
                &next_ids,
                pos,
                adapter_slot,
                &mut lps,
            )?;
            for i in 0..chunk {
                if pos + i + 1 < n {
                    out[pos + i + 1] = Some(lps[i]);
                }
            }
            pos += chunk;
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub struct TokenLogprobTrace {
    pub token_id: u32,
    pub logprob: f64,
    pub top_logprobs: Vec<(u32, f64)>,
}

#[derive(Debug, Clone)]
pub struct GreedyLogprobsResult {
    pub generated_tokens: Vec<u32>,
    pub traces: Vec<TokenLogprobTrace>,
    pub hit_eos: bool,
    pub ttft_ms: f64,
    pub decode_tps: f64,
}

pub fn compute_f64_log_softmax_topk(logits: &[f32], chosen: u32, k: usize) -> TokenLogprobTrace {
    let mut max_v = f64::NEG_INFINITY;
    for &v in logits {
        let fv = v as f64;
        if fv > max_v {
            max_v = fv;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v as f64) - max_v).exp();
    }
    let log_z = max_v + sum_exp.ln();
    let chosen_lp = ((logits[chosen as usize] as f64) - log_z).min(0.0);

    let mut top: Vec<(u32, f64)> = Vec::with_capacity(k);
    if k > 0 {
        for (idx, &v) in logits.iter().enumerate() {
            let fv = v as f64;
            if top.len() < k || fv > top[top.len() - 1].1 {
                let pos = top.iter().position(|&(_, s)| fv > s).unwrap_or(top.len());
                if pos < k {
                    top.insert(pos, (idx as u32, fv));
                    if top.len() > k {
                        top.pop();
                    }
                }
            }
        }
        for entry in &mut top {
            entry.1 = (entry.1 - log_z).min(0.0);
        }
    }
    TokenLogprobTrace {
        token_id: chosen,
        logprob: chosen_lp,
        top_logprobs: top,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        calibrate_draft_slot_prob, gb10_verify_latency_ms, parse_hot_vocab_json,
        select_adaptive_verify_width, select_adaptive_verify_width_specdec,
        select_adaptive_verify_width_specdec_cal, walk_tree_greedy_accept, RollingSuffixMatcher,
        MAX_SAM_VERIFY_M,
    };

    #[test]
    fn sam_matches_12gram_only_and_rejects_4_and_8_gram() {
        let mut sam = RollingSuffixMatcher::new();
        let mut history: Vec<u32> = Vec::new();
        // Pattern A (4-gram ending with [10,11,12,13]) followed by 900..906
        history.extend_from_slice(&[1, 2, 3, 4, 10, 11, 12, 13, 900, 901, 902, 903, 904, 905, 906]);
        // Pattern B (12-gram ending with [20..27,10,11,12,13]) followed by 700..706
        history.extend_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27, 10, 11, 12, 13, 700, 701, 702, 703, 704, 705, 706]);
        // Repeat Pattern A's 4-gram tail later
        history.extend_from_slice(&[99, 98, 97, 96, 10, 11, 12, 13, 800, 801, 802, 803, 804, 805, 806]);
        // Query with the 12-gram ending in [20..27, 10..13] -> matches Pattern B!
        history.extend_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27, 10, 11, 12, 13]);
        sam.sync_before_query(&history);
        let d = sam.match_draft(&history, 13).expect("expected 12-gram match");
        assert_eq!(d, [13, 700, 701, 702, 703, 704, 705, 706]);
    }

    #[test]
    fn sam_rejects_short_4gram_and_8gram_matches() {
        // 4-gram only match must return None so DFlash2 is not hijacked on long code traces.
        let mut sam4 = RollingSuffixMatcher::new();
        let mut h4 = vec![50, 51, 52, 53, 60, 61, 62, 63, 64, 65, 66];
        h4.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 50, 51, 52, 53]);
        sam4.sync_before_query(&h4);
        assert!(sam4.match_draft_16(&h4, 53, 16).is_none());

        // 8-gram only match must also return None.
        let mut sam8 = RollingSuffixMatcher::new();
        let mut h8 = vec![101, 102, 103, 104, 105, 106, 107, 108];
        h8.extend_from_slice(&(500..515).collect::<Vec<u32>>());
        h8.extend_from_slice(&[999, 998, 997, 996, 101, 102, 103, 104, 105, 106, 107, 108]);
        sam8.sync_before_query(&h8);
        assert!(sam8.match_draft_16(&h8, 108, 16).is_none());
    }

    #[test]
    fn sam16_returns_up_to_15_verbatim_tokens_and_never_self_matches() {
        let mut sam = RollingSuffixMatcher::new();
        assert_eq!(RollingSuffixMatcher::max_sam_verify_m(), MAX_SAM_VERIFY_M);

        // 1. 12-gram match with 15+ verbatim continuation tokens -> returns M=16 (anchor + 15).
        let mut history: Vec<u32> = Vec::new();
        history.extend_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]);
        let cont15: Vec<u32> = (700..715).collect();
        history.extend_from_slice(&cont15);
        history.extend_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]);
        sam.sync_before_query(&history);

        let (d16, m16) = sam.match_draft_16(&history, 31, 16).expect("expected SAM-16 12-gram match");
        assert_eq!(m16, 16);
        assert_eq!(d16[0], 31);
        assert_eq!(&d16[1..16], &cont15[..]);

        // Gated max_m=8 caps cleanly to 8.
        let (d8, m8) = sam.match_draft_16(&history, 31, 8).expect("expected gated M=8 match");
        assert_eq!(m8, 8);
        assert_eq!(&d8[1..8], &cont15[..7]);

        // 2. Even if sync_history(&history) indexed the full tail, self-match is strictly forbidden.
        sam.sync_history(&history);
        let (d_noself, m_noself) = sam.match_draft_16(&history, 31, 16).expect("expected non-self match");
        assert_eq!(m_noself, 16);
        assert_eq!(&d_noself[1..16], &cont15[..]);

        // 3. Unique 12-gram with NO earlier occurrence must return None (never self-match).
        let mut unique_sam = RollingSuffixMatcher::new();
        let uniq: Vec<u32> = (1000..1024).collect();
        unique_sam.sync_history(&uniq);
        assert!(unique_sam.match_draft_16(&uniq, 1023, 16).is_none());

        // 4. Partial 12-gram continuation (< 15 tokens strictly before hlen): returns exact length (11).
        let mut sam_part = RollingSuffixMatcher::new();
        let mut hp = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        hp.extend_from_slice(&[500, 501, 502, 503, 504, 505, 506, 507, 508, 509]);
        hp.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        sam_part.sync_before_query(&hp);
        let (d_part, m_part) = sam_part.match_draft_16(&hp, 12, 12).expect("expected partial 12-gram match");
        assert_eq!(m_part, 12);
        assert_eq!(d_part[0], 12);
        assert_eq!(&d_part[1..11], &[500, 501, 502, 503, 504, 505, 506, 507, 508, 509]);
    }

    #[test]
    fn adaptive_verify_width_maps_to_allowed_graph_set() {
        // Verify measured GB10 latency curve values.
        for &(m, expected_ms) in &[(1, 23.0), (2, 28.0), (3, 32.0), (4, 35.5), (5, 39.5), (6, 43.0), (8, 48.0), (12, 55.0), (16, 64.0)] {
            let err = (gb10_verify_latency_ms(m) - expected_ms).abs();
            assert!(err < 1e-6, "M={m}: pred={} expected={expected_ms} err={err}", gb10_verify_latency_ms(m));
        }

        // Low-confidence Prose -> M=3..4
        assert!((3..=4).contains(&select_adaptive_verify_width(1.5, false, 0.5, 8)));
        assert!((3..=4).contains(&select_adaptive_verify_width(2.2, false, 1.0, 8)));

        // JSON -> M=4..5
        assert!((4..=5).contains(&select_adaptive_verify_width(2.8, false, 1.5, 8)));
        assert!((4..=5).contains(&select_adaptive_verify_width(3.5, false, 2.0, 8)));

        // Math/Code -> M=6..8
        assert!((6..=8).contains(&select_adaptive_verify_width(4.2, false, 3.0, 8)));
        assert_eq!(select_adaptive_verify_width(5.2, false, 4.0, 8), 8);

        // High-length verified 12-gram SAM hits -> M=8 / 12 / 16 depending on remaining continuation
        assert_eq!(select_adaptive_verify_width(1.5, true, 0.0, 8), 8);
        assert_eq!(select_adaptive_verify_width(1.5, true, 0.0, 12), 12);
        assert_eq!(select_adaptive_verify_width(1.5, true, 0.0, 16), 16);

        // Remaining-token clamping snaps to cached CUDA-Graph width set (skipping 7)
        assert_eq!(select_adaptive_verify_width(6.0, false, 0.0, 7), 6);
        assert_eq!(select_adaptive_verify_width(6.0, false, 0.0, 2), 2);
        assert_eq!(select_adaptive_verify_width(6.0, true, 0.0, 15), 12);
    }

    #[test]
    fn calibrated_specdec_pp_shrinks_overconfident_deep_slots() {
        // Empirical df-r1b2 band-0 table matches exact survival probabilities and rejects NaN/Inf.
        assert!((calibrate_draft_slot_prob(0, 0.999, 5.0) - 0.9914).abs() < 1e-4);
        assert!((calibrate_draft_slot_prob(5, 0.85, 2.0) - 0.8323).abs() < 1e-4);
        assert!((calibrate_draft_slot_prob(6, 0.85, 0.15) - 0.8707).abs() < 1e-4);
        assert_eq!(calibrate_draft_slot_prob(0, f32::NAN, 1.0), 0.0);
        assert_eq!(calibrate_draft_slot_prob(0, f32::INFINITY, 1.0), 0.0);

        // Moderate raw probs (0.75 across all 7 slots) stay bounded and strictly <= raw width.
        let overconf = [0.75f32; 7];
        let low_margins = [0.4f32; 7];
        let m_raw = select_adaptive_verify_width_specdec_cal(
            5.0, false, 0.4, Some(&overconf), Some(&low_margins), false, 8,
        );
        let m_cal = select_adaptive_verify_width_specdec_cal(
            5.0, false, 0.4, Some(&overconf), Some(&low_margins), true, 8,
        );
        assert!(m_cal <= m_raw, "expected calibrated m_cal={m_cal} <= m_raw={m_raw}");
        assert!((2..=6).contains(&m_cal), "unexpected calibrated width {m_cal}");

        // Truly confident span (0.999 prob + high margin) still extends to M=8!
        let rock_solid = [0.999f32; 7];
        let high_margins = [5.0f32; 7];
        assert_eq!(
            select_adaptive_verify_width_specdec_cal(
                5.0, false, 5.0, Some(&rock_solid), Some(&high_margins), true, 8,
            ),
            8
        );
    }

    #[test]
    fn specdec_pp_per_position_probs_early_stops_on_cliff_and_extends_on_confident_span() {
        // High confidence for 3 draft tokens, cliff drop at position 4 -> stops at M=4 even if EMA=5.5!
        let cliff_probs = [0.95f32, 0.92, 0.90, 0.25, 0.15, 0.10, 0.05];
        assert_eq!(
            select_adaptive_verify_width_specdec(5.5, false, 4.0, Some(&cliff_probs), 8),
            4
        );

        // Uniformly high confidence across all 7 draft positions -> extends to M=8 even if EMA=2.0!
        let high_probs = [0.98f32, 0.96, 0.95, 0.94, 0.92, 0.91, 0.90];
        assert_eq!(
            select_adaptive_verify_width_specdec(2.0, false, 1.0, Some(&high_probs), 8),
            8
        );

        // Immediate collapse at position 1 -> falls back to M=1 or M=2!
        let collapse_probs = [0.05f32, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05];
        assert!(
            select_adaptive_verify_width_specdec(5.0, false, 3.0, Some(&collapse_probs), 8) <= 2
        );
    }

    #[test]
    fn ddtree_walk_accepts_linear_early_deep_fork_and_root_mismatch() {
        // 1. Linear chain of length 6, mismatch at depth 3 -> win_path = [0,1,2,3], bonus = 999
        let lin_parent = [-1i8, 0, 1, 2, 3, 4];
        let lin_toks = [10u32, 20, 30, 40, 50, 60];
        let lin_preds = [20u32, 30, 40, 999, 60, 70];
        let (wp, bonus) = walk_tree_greedy_accept(&lin_parent, &lin_toks, &lin_preds, 6);
        assert_eq!(wp, vec![0, 1, 2, 3]);
        assert_eq!(bonus, 999);

        // 2. Early fork onto alt branch (root -> node 2 -> node 4)
        let early_parent = [-1i8, 0, 0, 1, 2, 2];
        let early_toks = [10u32, 20, 21, 30, 31, 32];
        let early_preds = [21u32, 30, 31, 90, 777, 91];
        let (wp, bonus) = walk_tree_greedy_accept(&early_parent, &early_toks, &early_preds, 6);
        assert_eq!(wp, vec![0, 2, 4]);
        assert_eq!(bonus, 777);

        // 3. Deep fork onto 2nd alt branch (0 -> 1 -> 2 -> 5 -> 7)
        let deep_parent = [-1i8, 0, 1, 2, 2, 2, 3, 5];
        let deep_toks = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let deep_preds = [2u32, 3, 6, 7, 90, 8, 91, 888];
        let (wp, bonus) = walk_tree_greedy_accept(&deep_parent, &deep_toks, &deep_preds, 8);
        assert_eq!(wp, vec![0, 1, 2, 5, 7]);
        assert_eq!(bonus, 888);

        // 4. Immediate mismatch at root -> win_path = [0], accepted = 1
        let root_preds = [555u32, 3, 4, 5, 6, 7];
        let (wp, bonus) = walk_tree_greedy_accept(&lin_parent, &lin_toks, &root_preds, 6);
        assert_eq!(wp, vec![0]);
        assert_eq!(bonus, 555);

        // 5. Full depth-7 linear chain caps cleanly at accepted = 8
        let full_parent = [-1i8, 0, 1, 2, 3, 4, 5, 6, 7];
        let full_toks = [10u32, 11, 12, 13, 14, 15, 16, 17, 18];
        let full_preds = [11u32, 12, 13, 14, 15, 16, 17, 18, 19];
        let (wp, bonus) = walk_tree_greedy_accept(&full_parent, &full_toks, &full_preds, 9);
        assert_eq!(wp, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(bonus, 18);
    }

    #[test]
    fn prefix_cache_salt_isolation_and_swa_window_safety() {
        use super::{PrefixCacheState, PREFIX_CACHE_MAX_DELTA};
        let mut pc = PrefixCacheState::default();
        let prompt_a: Vec<u32> = (0..500).collect();

        // Save slot 1 at n - 128 (372) and slot 0 at n - 1 (499) under salt "run-1".
        pc.record_save(1, &prompt_a[..372], -1, Some("run-1"));
        pc.record_save(0, &prompt_a[..499], -1, Some("run-1"));

        // Exact replay with same salt hits slot 0 (longest match = 499).
        assert_eq!(pc.find_best_hit(&prompt_a, -1, Some("run-1")), Some((0, 499)));

        // Different salt OR None MUST NEVER hit!
        assert_eq!(pc.find_best_hit(&prompt_a, -1, Some("run-2")), None);
        assert_eq!(pc.find_best_hit(&prompt_a, -1, None), None);

        // Different adapter slot MUST NEVER hit!
        assert_eq!(pc.find_best_hit(&prompt_a, 0, Some("run-1")), None);

        // Shared-prefix 2-hop needle diverging at token 400 hits slot 1 (372).
        let mut prompt_b = prompt_a.clone();
        prompt_b[400] = 9999;
        assert_eq!(pc.find_best_hit(&prompt_b, -1, Some("run-1")), Some((1, 372)));

        // Restoring slot 1 invalidates longer slot 0, preserving slot 1.
        pc.on_restore(1);
        assert!(!pc.slots[0].valid);
        assert!(pc.slots[1].valid);

        // Generating within SWA-2048 speculative-safe margin (<= PREFIX_CACHE_MAX_DELTA = 768 past ckpt) keeps slot 1 valid.
        pc.update_max_written(372 + PREFIX_CACHE_MAX_DELTA);
        assert_eq!(pc.find_best_hit(&prompt_b, -1, Some("run-1")), Some((1, 372)));

        // Writing 1 token past PREFIX_CACHE_MAX_DELTA invalidates slot 1.
        pc.update_max_written(372 + PREFIX_CACHE_MAX_DELTA + 1);
        assert_eq!(pc.find_best_hit(&prompt_b, -1, Some("run-1")), None);
        assert_eq!(PREFIX_CACHE_MAX_DELTA, 768);
        assert!(PREFIX_CACHE_MAX_DELTA + MAX_SAM_VERIFY_M <= 1024);
    }

    #[test]
    fn single_pass_8k_chunk_planner_eliminates_m127_tail_and_preserves_ckpt() {
        use super::plan_prefill_chunks;

        // Legacy mode splits 8191 into [8064, 127].
        let legacy = plan_prefill_chunks(0, 8191, 8192, Some(8064), false);
        assert_eq!(legacy.len(), 2);
        assert_eq!(legacy[0].end - legacy[0].start, 8064);
        assert_eq!(legacy[0].ckpt_slot1_pos, Some(8064));
        assert_eq!(legacy[1].end - legacy[1].start, 127);
        assert_eq!(legacy[1].ckpt_slot1_pos, None);

        // Single-pass 8K mode emits zero tiny <=256 tail chunks across all target prompt lengths
        // while attaching the exact slot-1 checkpoint offset (n - 128) inline.
        for &end in &[8191usize, 15476, 32767, 65535, 131071, 262143] {
            let n = end + 1;
            let mid = n - 128;
            let plan = plan_prefill_chunks(0, end, 8192, Some(mid), true);
            assert!(!plan.is_empty());
            assert_eq!(plan.first().unwrap().start, 0);
            assert_eq!(plan.last().unwrap().end, end);
            let mut ckpts = Vec::new();
            let mut prev = 0usize;
            for step in &plan {
                assert_eq!(step.start, prev);
                let len = step.end - step.start;
                assert!(len > 256 && len <= 8192, "unexpected chunk len {len} for end={end}");
                if let Some(cp) = step.ckpt_slot1_pos {
                    assert!(cp > step.start && cp <= step.end);
                    ckpts.push(cp);
                }
                prev = step.end;
            }
            assert_eq!(ckpts, vec![mid], "exact slot-1 ckpt missing for end={end}");
            assert_eq!(plan.len(), (end + 8191) / 8192, "unexpected pass count for end={end}");
        }

        // Exact 8191 is strictly [8191] inline ckpt; exact 32767 is strictly [8192, 8192, 8192, 8191].
        let p8 = plan_prefill_chunks(0, 8191, 8192, Some(8064), true);
        let lens8: Vec<usize> = p8.iter().map(|s| s.end - s.start).collect();
        assert_eq!(lens8, vec![8191]);
        assert_eq!(p8[0].ckpt_slot1_pos, Some(8064));
        let p32 = plan_prefill_chunks(0, 32767, 8192, Some(32640), true);
        let lens32: Vec<usize> = p32.iter().map(|s| s.end - s.start).collect();
        assert_eq!(lens32, vec![8192, 8192, 8192, 8191]);
        assert_eq!(p32[3].ckpt_slot1_pos, Some(32640));

        // Partial cache hit at slot 1 (pos = 8064) resumes cleanly with no redundant slot-1 ckpt.
        let warm = plan_prefill_chunks(8064, 8191, 8192, Some(8064), true);
        assert_eq!(warm.len(), 1);
        assert_eq!((warm[0].start, warm[0].end, warm[0].ckpt_slot1_pos), (8064, 8191, None));
    }

    #[test]
    fn adapter_alias_validation_and_strict_resolution() {
        use super::{resolve_adapter_slot_strict, validate_new_adapter_alias};
        use std::collections::BTreeMap;
        let mut map = BTreeMap::new();
        assert_eq!(validate_new_adapter_alias("tyche", &map, 2).unwrap(), 0);
        map.insert("tyche".to_string(), 0);
        // Reject duplicate, reserved, empty, and over-capacity aliases
        assert!(validate_new_adapter_alias("tyche", &map, 2).is_err());
        assert!(validate_new_adapter_alias("base", &map, 2).is_err());
        assert!(validate_new_adapter_alias("Inkling-2-Mini", &map, 2).is_err());
        assert!(validate_new_adapter_alias("  ", &map, 2).is_err());
        assert_eq!(validate_new_adapter_alias("code-review", &map, 2).unwrap(), 1);
        map.insert("code-review".to_string(), 1);
        assert!(validate_new_adapter_alias("third", &map, 2).is_err());

        // Strict resolution accepts base, canonical name, and loaded adapters; rejects unknown names.
        assert_eq!(resolve_adapter_slot_strict("base", &map).unwrap(), -1);
        assert_eq!(resolve_adapter_slot_strict("Inkling-2-Mini", &map).unwrap(), -1);
        assert_eq!(resolve_adapter_slot_strict("tyche", &map).unwrap(), 0);
        assert_eq!(resolve_adapter_slot_strict("code-review", &map).unwrap(), 1);
        assert!(resolve_adapter_slot_strict("typo-model", &map).is_err());
    }

    #[test]
    fn cap_verify_m_respects_split_boundaries_and_invalid_confidences() {
        use super::{cap_verify_m_for_pos, span_stays_in_split_bucket};
        assert_eq!(cap_verify_m_for_pos(1016, 16, 65536), 8);
        assert_eq!(cap_verify_m_for_pos(1023, 8, 65536), 1);
        assert_eq!(cap_verify_m_for_pos(16376, 16, 65536), 8);
        assert_eq!(cap_verify_m_for_pos(65530, 16, 65536), 6);
        assert!(!span_stays_in_split_bucket(1020, 8, 65536));
        assert!(span_stays_in_split_bucket(1016, 8, 65536));

        // All-zero, NaN, and +Inf confidences must return M=1 safely (never M=2/M=8).
        let zeros = [0.0f32; 7];
        assert_eq!(select_adaptive_verify_width_specdec_cal(5.0, false, 1.0, Some(&zeros), None, true, 8), 1);
        let nans = [f32::NAN; 7];
        assert_eq!(select_adaptive_verify_width_specdec_cal(5.0, false, 1.0, Some(&nans), None, true, 8), 1);
        let infs = [f32::INFINITY; 7];
        assert_eq!(select_adaptive_verify_width_specdec_cal(5.0, false, 1.0, Some(&infs), None, true, 8), 1);
    }

    #[test]
    fn ddtree_truncate_bonus_and_neural_prefix_sam_extension() {
        // 1. Truncating win_path [0,1,2,3] to len 2 must recompute bonus from node 1 (not node 3!).
        let parent = [-1i8, 0, 1, 2];
        let toks = [10u32, 11, 12, 13];
        let preds = [11u32, 12, 13, 99];
        let (mut wp, mut bonus) = walk_tree_greedy_accept(&parent, &toks, &preds, 4);
        assert_eq!(wp, vec![0, 1, 2, 3]);
        assert_eq!(bonus, 99);
        wp.truncate(2);
        bonus = preds[wp[wp.len() - 1] as usize];
        assert_eq!(wp, vec![0, 1]);
        assert_eq!(bonus, 12);

        // 2. 8-entry recency ring prefers an earlier >=15 continuation match over a newer short (8-tok) match.
        let mut sam_ring = RollingSuffixMatcher::new();
        let pat = [10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
        let mut rh = Vec::new();
        rh.extend_from_slice(&pat); // end = 12, 44 - 12 = 32 >= 15 avail
        rh.extend_from_slice(&(200..220).collect::<Vec<u32>>()); // 20..32
        rh.extend_from_slice(&pat); // end = 44 (only 8 tok before hlen = 52!)
        // Insert an 8-tok gap ending in query? Use direct ring entry for exact synthetic recency ordering.
        rh.extend_from_slice(&[901, 902, 903, 904, 905, 906, 907, 908]); // 44..52
        rh.extend_from_slice(&pat); // 52..64
        let h = RollingSuffixMatcher::hash_slice(&pat);
        // Simulate hlen where newer entry (56) has only 8 tokens left (<15) and older (12) has 52 (>=15).
        let rh_sim = &rh[..64];
        sam_ring.gram12.insert(h, [0, 0, 0, 0, 0, 0, 12, 56]);
        let (d, m) = sam_ring.match_draft_16(rh_sim, 21, 16).expect("expected long match");
        assert_eq!(m, 16);
        assert_eq!(&d[1..16], &(200..215).collect::<Vec<u32>>()[..]);

        // 3. Neural-prefix continuation extends DFlash2 [anchor, d1..d7] out to M=16.
        let mut nh = Vec::new();
        let prefix12 = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        nh.extend_from_slice(&prefix12);
        nh.extend_from_slice(&(500..515).collect::<Vec<u32>>());
        nh.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]); // ends 2 tokens shy of 12-gram!
        let mut nsam = RollingSuffixMatcher::new();
        nsam.sync_before_query(&nh);
        let neural8 = [10u32, 11, 12, 500, 501, 502, 503, 504];
        let probs = [0.99f32; 7];
        let (ext, em, _) = nsam
            .extend_neural_draft_16(&nh, &neural8, Some(&probs), None, false, 16)
            .expect("expected neural-prefix extension to M=16");
        assert_eq!(em, 16);
        assert_eq!(&ext[0..3], &[10, 11, 12]);
        assert_eq!(&ext[3..16], &(500..513).collect::<Vec<u32>>()[..]);

        // 4. 8-gram-only pattern must NOT trigger neural-prefix extension (prevents M=12/16 bloat).
        let mut h8 = Vec::new();
        h8.extend_from_slice(&[31, 32, 33, 34, 35, 36, 37, 38]);
        h8.extend_from_slice(&(800..815).collect::<Vec<u32>>());
        h8.extend_from_slice(&[901, 902, 903, 904, 31, 32, 33, 34]);
        let mut s8 = RollingSuffixMatcher::new();
        s8.sync_before_query(&h8);
        assert!(s8.match_draft_16(&h8, 34, 16).is_none());
        let d8 = [34u32, 35, 36, 37, 38, 800, 801, 802];
        let high_p = [0.92f32; 7];
        assert!(s8.extend_neural_draft_16(&h8, &d8, Some(&high_p), None, false, 16).is_none());
    }

    fn make_test_digit_codec() -> super::DigitCodec {
        let mut pairs: Vec<(u32, String)> = Vec::new();
        for v in 0..=999u32 {
            pairs.push((10_000 + v, v.to_string()));
        }
        for v in 0..=99u32 {
            pairs.push((20_000 + v, format!("{v:02}")));
        }
        for v in 0..=99u32 {
            pairs.push((30_000 + v, format!("{v:03}")));
        }
        let borrowed: Vec<(u32, &str)> = pairs.iter().map(|(id, s)| (*id, s.as_str())).collect();
        super::DigitCodec::from_pairs(borrowed)
    }

    #[test]
    fn digit_codec_encodes_1_to_3_digits_zero_padded_and_multi_token_1024() {
        let dc = make_test_digit_codec();
        let mut out = Vec::new();
        assert!(dc.encode_number(0, None, &mut out));
        assert_eq!(out, vec![10_000]);
        out.clear();
        assert!(dc.encode_number(42, None, &mut out));
        assert_eq!(out, vec![10_042]);
        out.clear();
        assert!(dc.encode_number(7, Some(2), &mut out));
        assert_eq!(out, vec![20_007]);
        out.clear();
        assert!(dc.encode_number(5, Some(3), &mut out));
        assert_eq!(out, vec![30_005]);
        out.clear();
        // \p{N}{1,3} left-to-right split: "1024" -> ["102", "4"]
        assert!(dc.encode_number(1024, None, &mut out));
        assert_eq!(out, vec![10_102, 10_004]);
        out.clear();
        assert!(!dc.encode_number(-1, None, &mut out));
        assert!(!dc.encode_number(1_000_000, None, &mut out));
    }

    #[test]
    fn repeating_record_predicts_linear_and_quadratic_json_records() {
        let dc = make_test_digit_codec();
        let d = |n: u32| 10_000 + n;
        // Structural tokens: {"size":=1, ,"area":=2, },=3, extra_sep=4, k=5
        // {"size":10,"area":100},{"size":11,"area":121},{"size":12,"area":144},{"size":13,"area":169},
        const OPEN_SZ: u32 = 1;
        const MID_AREA: u32 = 2;
        const CLOSE: u32 = 3;
        const QUOTE: u32 = 4;
        const COMMA: u32 = 5;
        let mut h = Vec::new();
        for n in 8..=12u32 {
            h.extend_from_slice(&[QUOTE, OPEN_SZ, COMMA, d(n), MID_AREA, d(n * n), CLOSE]);
        }
        // End partway into next record (right after n=13)
        h.extend_from_slice(&[QUOTE, OPEN_SZ, COMMA, d(13)]);
        let mut sam = RollingSuffixMatcher::new();
        sam.sync_before_query(&h);
        let (draft, m) = sam
            .match_repeating_record_16(&h, d(13), &dc, 16)
            .expect("expected quadratic JSON record match");
        assert_eq!(m, 16);
        assert_eq!(draft[0], d(13));
        // Expected continuation: ,"area": 169 }, " size , 14 ,"area": 196 }, " size , 15 ,"area":
        assert_eq!(
            &draft[1..16],
            &[
                MID_AREA, d(169), CLOSE,
                QUOTE, OPEN_SZ, COMMA, d(14), MID_AREA, d(196), CLOSE,
                QUOTE, OPEN_SZ, COMMA, d(15), MID_AREA,
            ]
        );

        // Also verify digit-width transition 961 (1 tok) -> 1024 (2 toks: ["102", "4"])!
        let mut h_wide = Vec::new();
        for n in 27..=31u32 {
            h_wide.extend_from_slice(&[QUOTE, OPEN_SZ, COMMA, d(n), MID_AREA, d(n * n), CLOSE]);
        }
        h_wide.extend_from_slice(&[QUOTE, OPEN_SZ, COMMA, d(32)]);
        let mut sam_w = RollingSuffixMatcher::new();
        sam_w.sync_before_query(&h_wide);
        let (dw, mw) = sam_w
            .match_repeating_record_16(&h_wide, d(32), &dc, 16)
            .expect("expected quadratic match across 961 -> 1024 transition");
        assert_eq!(mw, 16);
        assert_eq!(
            &dw[1..10],
            &[MID_AREA, d(102), d(4), CLOSE, QUOTE, OPEN_SZ, COMMA, d(33), MID_AREA]
        );
        assert_eq!(&dw[10..12], &[d(108), d(9)]);
    }

    #[test]
    fn repeating_record_predicts_csv_linear_ids_and_rejects_prose() {
        let dc = make_test_digit_codec();
        let d = |n: u32| 10_000 + n;
        // CSV: id , name , status \n -> 4 non-digit tokens + 1 linear ID
        const ID_PFX: u32 = 100;
        const C1: u32 = 101;
        const C2: u32 = 102;
        const C3: u32 = 103;
        const NL: u32 = 104;
        let mut h = Vec::new();
        for id in 1..=3u32 {
            h.extend_from_slice(&[ID_PFX, d(id), C1, C2, C3, NL]);
        }
        h.extend_from_slice(&[ID_PFX, d(4)]);
        let mut sam = RollingSuffixMatcher::new();
        sam.sync_before_query(&h);
        let (draft, m) = sam
            .match_repeating_record_16(&h, d(4), &dc, 16)
            .expect("expected CSV linear match");
        assert_eq!(m, 16);
        assert_eq!(
            &draft[1..13],
            &[C1, C2, C3, NL, ID_PFX, d(5), C1, C2, C3, NL, ID_PFX, d(6)]
        );

        // Non-repeating prose with numbers must return None (zero false positives).
        let prose = vec![
            1, 2, 3, d(2024), 4, 5, 6, 7, d(15), 8, 9, 10, 11,
            12, 13, 14, d(47), 15, 16, 17, 18, 19, d(2025), 20, 21, 22,
        ];
        let mut psam = RollingSuffixMatcher::new();
        psam.sync_before_query(&prose);
        assert!(psam.match_repeating_record_16(&prose, 22, &dc, 16).is_none());
    }

    #[test]
    fn graft_extends_confident_neural_prefix_and_refuses_low_conf_prose() {
        let dc = make_test_digit_codec();
        let d = |n: u32| 10_000 + n;
        const K1: u32 = 201;
        const K2: u32 = 202;
        const K3: u32 = 203;
        const K4: u32 = 204;
        const K5: u32 = 205;
        let mut h = Vec::new();
        for id in 10..=12u32 {
            h.extend_from_slice(&[K1, K2, d(id), K3, K4, K5]);
        }
        // Stop 1 token before completing the anchor/record boundary; neural draft fills K2, d(13).
        h.extend_from_slice(&[K1]);
        let mut sam = RollingSuffixMatcher::new();
        sam.sync_before_query(&h);
        let neural8 = [K1, K2, d(13), K3, K4, K5, K1, K2];

        // Low-confidence (raw_p=0.65 < 0.80) MUST NOT graft!
        let low_p = [0.65f32; 7];
        assert!(sam
            .extend_neural_draft_16_with_digits(&h, &neural8, Some(&low_p), None, false, Some(&dc), 16)
            .is_none());

        // High-confidence (raw_p=0.95) MUST graft out to M=16 with predicted id=14, 15!
        let hi_p = [0.95f32; 7];
        let (ext, em, _) = sam
            .extend_neural_draft_16_with_digits(&h, &neural8, Some(&hi_p), None, false, Some(&dc), 16)
            .expect("expected conservative Graft extension");
        assert_eq!(em, 16);
        assert_eq!(&ext[0..6], &[K1, K2, d(13), K3, K4, K5]);
        assert_eq!(&ext[6..12], &[K1, K2, d(14), K3, K4, K5]);
        assert_eq!(&ext[12..16], &[K1, K2, d(15), K3]);
    }

    #[test]
    fn repeating_record_supports_cycle2_and_cycle3_enums() {
        let dc = make_test_digit_codec();
        let d = |n: u32| 10_000 + n;
        const PFX: u32 = 301;
        const PFX2: u32 = 305;
        const PFX3: u32 = 306;
        const MID: u32 = 302;
        const MID2: u32 = 303;
        const END: u32 = 304;
        const EVEN: u32 = 310;
        const ODD: u32 = 311;
        const R: u32 = 320;
        const G: u32 = 321;
        const B: u32 = 322;

        // Period-2 cycling enum: odd/even alternating across 3 complete records + partial tail.
        let mut h2 = Vec::new();
        for id in 1..=3u32 {
            let parity = if id % 2 == 0 { EVEN } else { ODD };
            h2.extend_from_slice(&[PFX, PFX2, PFX3, MID, d(id), MID2, parity, END]);
        }
        h2.extend_from_slice(&[PFX, PFX2, PFX3, MID, d(4)]);
        let mut s2 = RollingSuffixMatcher::new();
        s2.sync_before_query(&h2);
        let (d2, m2) = s2
            .match_repeating_record_16(&h2, d(4), &dc, 16)
            .expect("expected period-2 cycling match");
        assert_eq!(m2, 16);
        assert_eq!(
            &d2[1..12],
            &[
                MID2, EVEN, END,
                PFX, PFX2, PFX3, MID, d(5), MID2, ODD, END,
            ]
        );

        // Period-3 cycling enum: R -> G -> B -> R (4 complete records so wraparound is verified).
        let colors = [R, G, B, R];
        let mut h3 = Vec::new();
        for (idx, &c) in colors.iter().enumerate() {
            h3.extend_from_slice(&[PFX, PFX2, PFX3, MID, d((idx + 1) as u32), MID2, c, END]);
        }
        h3.extend_from_slice(&[PFX, PFX2, PFX3, MID, d(5)]);
        let mut s3 = RollingSuffixMatcher::new();
        s3.sync_before_query(&h3);
        let (d3, m3) = s3
            .match_repeating_record_16(&h3, d(5), &dc, 16)
            .expect("expected period-3 cycling match");
        assert_eq!(m3, 16);
        assert_eq!(
            &d3[1..12],
            &[
                MID2, G, END,
                PFX, PFX2, PFX3, MID, d(6), MID2, B, END,
            ]
        );
    }

    #[test]
    fn repeating_record_wildcard_stops_cleanly_at_wildcard() {
        let dc = make_test_digit_codec();
        let d = |n: u32| 10_000 + n;
        // 4-token anchor [K1, K2, K3, K4], then id, sep, K5, K6, K7, <wildcard>, END
        const K1: u32 = 401;
        const K2: u32 = 402;
        const K3: u32 = 403;
        const K4: u32 = 404;
        const K5: u32 = 405;
        const K6: u32 = 406;
        const K7: u32 = 407;
        const K8: u32 = 408;
        const END: u32 = 409;
        let wilds = [501u32, 502, 503, 504];
        let mut h = Vec::new();
        for (i, &w) in wilds.iter().enumerate() {
            h.extend_from_slice(&[K1, K2, K3, K4, d((i + 1) as u32), K5, K6, K7, K8, w, END]);
        }
        // Partial record already ends with K4, wait: anchor is [K1,K2,K3,K4], tail is [d(5)]
        // Next deterministic tokens before wildcard: K5, K6, K7, K8 (only 4 < 7).
        // Put wildcard at the end AFTER END so >= 7 deterministic tokens precede it.
        h.clear();
        for (i, &w) in wilds.iter().enumerate() {
            h.extend_from_slice(&[K1, K2, K3, K4, w, K5, K6, K7, K8, d((i + 1) as u32), END]);
        }
        // Current record has wildcard=599 already present in tail!
        h.extend_from_slice(&[K1, K2, K3, K4, 599]);
        let mut sam = RollingSuffixMatcher::new();
        sam.sync_before_query(&h);
        let (draft, m) = sam
            .match_repeating_record_16(&h, 599, &dc, 64)
            .expect("expected wildcard prefix synthesis");
        // Should emit K5, K6, K7, K8, d(5), END, K1, K2, K3, K4 (10 tokens) and stop before next wildcard!
        assert_eq!(m, 11);
        assert_eq!(&draft[1..11], &[K5, K6, K7, K8, d(5), END, K1, K2, K3, K4]);
    }

    #[test]
    fn repeating_record_synthesizes_sam64_and_rejects_prose_8gram() {
        let dc = make_test_digit_codec();
        let d = |n: u32| 10_000 + n;
        const A: u32 = 601;
        const B: u32 = 602;
        const C: u32 = 603;
        const D: u32 = 604;
        const E: u32 = 605;
        let mut h = Vec::new();
        for id in 1..=3u32 {
            h.extend_from_slice(&[A, B, C, D, d(id), E]);
        }
        h.extend_from_slice(&[A, B, C, D, d(4)]);
        let mut sam = RollingSuffixMatcher::new();
        sam.sync_before_query(&h);
        let (draft, m) = sam
            .match_repeating_record_16(&h, d(4), &dc, MAX_SAM_VERIFY_M)
            .expect("expected SAM-256 synthesis");
        assert_eq!(m, 256);
        assert_eq!(&draft[1..7], &[E, A, B, C, D, d(5)]);
        assert_eq!(&draft[7..13], &[E, A, B, C, D, d(6)]);

        // Strict 12-gram matcher must reject 8-gram-only matches (prevents Code SAM overshoot).
        let mut p = vec![10, 11, 12, 13, 14, 15, 16, 17];
        p.extend_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27, 28, 29]);
        p.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17]);
        let mut psam = RollingSuffixMatcher::new();
        psam.sync_before_query(&p);
        assert!(psam.match_draft_16(&p, 17, 32).is_none());

        // Repeating boilerplate with wildcards but no progressing nums or cycling enums MUST return None.
        let mut bp = Vec::new();
        for w in [701u32, 702, 703, 704] {
            bp.extend_from_slice(&[A, B, C, D, w, E, 606, 607]);
        }
        bp.extend_from_slice(&[A, B, C, D, 799]);
        let mut bsam = RollingSuffixMatcher::new();
        bsam.sync_before_query(&bp);
        assert!(bsam.match_repeating_record_16(&bp, 799, &dc, 64).is_none());
    }

    #[test]
    fn extract_tree_primary_path_skips_sibling_branches_on_fallback() {
        let mut tree = inkling_cuda::DFlashTreeDraft {
            tokens: [0; 16],
            parent: [-1; 16],
            depth: [0; 16],
            anc_mask: [0; 16],
            probs: [0.0; 16],
            node_count: 4,
            mean_margin: 0.5,
        };
        // Branching tree: anchor(10) -> A(20, p=0, prob=0.7), B(30, p=0, prob=0.2), C(40, p=1, prob=0.6)
        tree.tokens[..4].copy_from_slice(&[10, 20, 30, 40]);
        tree.parent[..4].copy_from_slice(&[-1, 0, 0, 1]);
        tree.depth[..4].copy_from_slice(&[0, 1, 1, 2]);
        tree.anc_mask[..4].copy_from_slice(&[0b0001, 0b0011, 0b0101, 0b1011]);
        tree.probs[..4].copy_from_slice(&[1.0, 0.7, 0.2, 0.6]);

        let (pt, pp, plen) = super::extract_tree_primary_path(&tree);
        assert_eq!(plen, 3);
        assert_eq!(&pt[..3], &[10, 20, 40]);
        assert!((pp[0] - 0.7).abs() < 1e-5);
        assert!((pp[1] - (0.6 / 0.7)).abs() < 1e-5);
    }

    #[test]
    fn extract_tree_primary_path_selects_highest_prob_and_grafts() {
        let dc = make_test_digit_codec();
        let d = |n: u32| 10_000 + n;
        const K1: u32 = 801;
        const K2: u32 = 802;
        const K3: u32 = 803;
        const K4: u32 = 804;
        const K5: u32 = 805;

        // Branching tree of 10 nodes where root->1->2->3->4->5->6->7 has highest prob at every fork.
        let mut tree = inkling_cuda::DFlashTreeDraft {
            tokens: [0u32; 16],
            parent: [-1i8; 16],
            depth: [0i8; 16],
            anc_mask: [0u16; 16],
            probs: [0.0f32; 16],
            node_count: 10,
            mean_margin: 3.0,
        };
        let path_toks = [K1, K2, d(13), K3, K4, K5, K1, K2];
        tree.tokens[0] = path_toks[0];
        tree.probs[0] = 1.0;
        // Decoy low-prob fork off root at idx=1
        tree.tokens[1] = 999;
        tree.parent[1] = 0;
        tree.depth[1] = 1;
        tree.probs[1] = 0.04;
        // Main high-prob chain at indices 2..=8 with cumulative probs 0.96^step
        for step in 1..8 {
            let idx = step + 1;
            tree.tokens[idx] = path_toks[step];
            tree.parent[idx] = if step == 1 { 0 } else { (idx - 1) as i8 };
            tree.depth[idx] = step as i8;
            tree.probs[idx] = 0.96f32.powi(step as i32);
        }
        // Second decoy fork off idx=3
        tree.tokens[9] = 998;
        tree.parent[9] = 3;
        tree.depth[9] = 3;
        tree.probs[9] = 0.02;

        let (pt, pp, plen) = super::extract_tree_primary_path(&tree);
        assert_eq!(plen, 8);
        assert_eq!(pt, path_toks);
        assert!(pp.iter().all(|&p| (p - 0.96).abs() < 1e-4));

        let mut h = Vec::new();
        for id in 10..=12u32 {
            h.extend_from_slice(&[K1, K2, d(id), K3, K4, K5]);
        }
        h.push(K1);
        let mut sam = RollingSuffixMatcher::new();
        sam.sync_before_query(&h);
        let (ext, em, _) = sam
            .extend_neural_draft_16_with_digits(&h, &pt, Some(&pp), None, false, Some(&dc), 32)
            .expect("expected LoopFill Graft on branching tree primary path");
        assert_eq!(em, 32);
        assert_eq!(&ext[6..12], &[K1, K2, d(14), K3, K4, K5]);
    }

    #[test]
    fn varlen_record_predicts_across_boundary_and_rejects_prose() {
        let dc = make_test_digit_codec();
        let d = |n: u32| 10_000 + n;
        const HDR: u32 = 901;
        const K1: u32 = 902;
        const K2: u32 = 903;
        const K3: u32 = 904;
        const K4: u32 = 905;
        const K5: u32 = 906;
        const K6: u32 = 907;
        const END: u32 = 908;
        const V1: u32 = 950;
        const V2: u32 = 951;
        const V3: u32 = 952;
        const V4: u32 = 953;

        // Three records with DIFFERENT variable-length descriptions between HDR and K1..K3.
        let mut h = Vec::new();
        h.extend_from_slice(&[HDR, K1, K2, K3, K4, d(1), V1, K5, K6, K1, K2, K3, K4, END]);
        h.extend_from_slice(&[HDR, K1, K2, K3, K4, d(2), V2, V3, K5, K6, K1, K2, K3, K4, END]);
        h.extend_from_slice(&[HDR, K1, K2, K3, K4, d(3), V4, V1, V2, K5, K6, K1, K2, K3, K4, END]);
        // Current record has a 1-token variable desc (960) followed by K5, K6, K1 (3 structural tokens).
        h.extend_from_slice(&[HDR, K1, K2, K3, K4, d(4), 960, K5, K6, K1]);
        let mut sam = RollingSuffixMatcher::new();
        sam.sync_before_query(&h);
        let (draft, m) = sam
            .match_repeating_record_16(&h, K1, &dc, 64)
            .expect("expected varlen delimited record match");
        // Emits K2, K3, K4, END (wrap) HDR, K1, K2, K3, K4, d(5) = 10 tokens -> m=11.
        assert_eq!(m, 11);
        assert_eq!(&draft[1..11], &[K2, K3, K4, END, HDR, K1, K2, K3, K4, d(5)]);

        // Unstructured prose without matching structural continuation returns None.
        let prose: Vec<u32> = (1000..1040).collect();
        let mut psam = RollingSuffixMatcher::new();
        psam.sync_before_query(&prose);
        assert!(psam.match_repeating_record_16(&prose, 1039, &dc, 64).is_none());
    }

    #[test]
    fn masked_gram4_predicts_compact_math_and_csv_and_rejects_prose() {
        let dc = make_test_digit_codec();
        let d = |n: u32| 10_000 + n;
        const COLON: u32 = 801;
        const COMMA: u32 = 802;
        const CARET: u32 = 803;
        const EQ: u32 = 804;
        const NL: u32 = 805;

        // 1. Compact quadratic table: "22: 484, 23: 529, 24: 576, 25: 625, 26: 676, 27: " (period 4, rlen=4!)
        let mut h1 = Vec::new();
        for n in 22..=26u32 {
            h1.extend_from_slice(&[d(n), COLON, d(n * n), COMMA]);
        }
        h1.extend_from_slice(&[d(27), COLON]);
        let mut s1 = RollingSuffixMatcher::new();
        s1.sync_before_query_with_digits(&h1, &dc);
        let (draft1, m1) = s1
            .match_repeating_record_16(&h1, COLON, &dc, 64)
            .expect("expected masked_gram4 quadratic table prediction");
        assert!(m1 >= 10);
        assert_eq!(
            &draft1[1..11],
            &[d(729), COMMA, d(28), COLON, d(784), COMMA, d(29), COLON, d(841), COMMA]
        );

        // 2. Compact exponent table: "9^2=81\n10^2=100\n11^2=121\n12^2=144\n13^2=169\n14^2="
        let mut h2 = Vec::new();
        for n in 9..=13u32 {
            h2.extend_from_slice(&[d(n), CARET, d(2), EQ, d(n * n), NL]);
        }
        h2.extend_from_slice(&[d(14), CARET, d(2), EQ]);
        let mut s2 = RollingSuffixMatcher::new();
        s2.sync_before_query_with_digits(&h2, &dc);
        let (draft2, m2) = s2
            .match_repeating_record_16(&h2, EQ, &dc, 64)
            .expect("expected masked_gram4 exponent table prediction");
        assert!(m2 >= 12);
        assert_eq!(
            &draft2[1..13],
            &[d(196), NL, d(15), CARET, d(2), EQ, d(225), NL, d(16), CARET, d(2), EQ]
        );

        // 3. Prose with incidental non-arithmetic numbers must return None.
        let p = vec![
            100, d(2021), COMMA, d(5), 101, 102, d(12), 103,
            100, d(2022), COMMA, d(7), 101, 102, d(19), 103,
            100, d(2023), COMMA, d(4), 101, 102, d(8), 103,
            100, d(2024), COMMA, d(9), 101, 102,
        ];
        let mut s3 = RollingSuffixMatcher::new();
        s3.sync_before_query_with_digits(&p, &dc);
        assert!(s3.match_repeating_record_16(&p, 102, &dc, 64).is_none());
    }

    #[test]
    fn looped_dflash2_verify_width_uses_all_16_slots_and_preserves_v8_cap8() {
        let p15 = [0.99f32; 15];
        let m15 = [5.0f32; 15];
        // Looped-DFlash2 (`neural_cap=16`) selects M=16 when all 15 draft slots are confident.
        let m_loop = super::select_adaptive_verify_width_specdec_cal_cap(
            12.0, false, 5.0, Some(&p15), Some(&m15), false, 64, 16,
        );
        assert_eq!(m_loop, 16, "expected full M=16 verify width for Looped-DFlash2");

        // Standard v5/v7/v8 (`neural_cap=8`) stays strictly capped at M=8.
        let m_v8 = super::select_adaptive_verify_width_specdec_cal_cap(
            12.0, false, 5.0, Some(&p15), Some(&m15), false, 64, 8,
        );
        assert_eq!(m_v8, 8, "expected v5/v7/v8 neural verify capped at M=8");

        // Non-finite confidence fails closed to M=1.
        let mut bad = p15;
        bad[10] = f32::NAN;
        assert_eq!(
            super::select_adaptive_verify_width_specdec_cal_cap(
                12.0, false, 5.0, Some(&bad), Some(&m15), false, 64, 16,
            ),
            1
        );
    }

    #[test]
    fn dflash2_config_meta_detects_v7_and_looped_and_rejects_bad_block_size() {
        let v7_cfg: serde_json::Value = serde_json::json!({
            "dflash_config": {
                "block_size": 8,
                "final_logit_softcapping": 30.0,
                "mask_token_id": 200056,
                "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention", "sliding_attention"],
                "sliding_window": 2048
            }
        });
        let m7 = super::parse_dflash2_config_meta(&v7_cfg).unwrap();
        assert_eq!(m7.block_size, 8);
        assert!(!m7.all_swa);
        assert!(!m7.has_loop_ctrl);

        let looped_cfg: serde_json::Value = serde_json::json!({
            "block_size": 16,
            "sliding_window": 2048,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
            "dflash_config": {
                "block_size": 16,
                "final_logit_softcapping": 30.0,
                "mask_token_id": 200056,
                "loop_controller": {
                    "type": "gated_hidden_recurrence",
                    "rank": 64,
                    "max_loops": 3,
                    "h_blend": 0.5
                }
            }
        });
        let ml = super::parse_dflash2_config_meta(&looped_cfg).unwrap();
        assert_eq!(ml.block_size, 16);
        assert!(ml.all_swa);
        assert_eq!(ml.swa_window, 2048);
        assert!(ml.has_loop_ctrl);
        assert_eq!(ml.loop_rank, 64);
        assert_eq!(ml.loop_max_loops, 3);
        assert!((ml.loop_h_blend - 0.5).abs() < 1e-6);

        let bad_bs: serde_json::Value = serde_json::json!({
            "dflash_config": { "block_size": 12, "mask_token_id": 200056 }
        });
        assert!(super::parse_dflash2_config_meta(&bad_bs).is_err());

        let bad_rank: serde_json::Value = serde_json::json!({
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 200056,
                "loop_controller": { "type": "gated_hidden_recurrence", "rank": 32 }
            }
        });
        assert!(super::parse_dflash2_config_meta(&bad_rank).is_err());

        let bad_swa: serde_json::Value = serde_json::json!({
            "dflash_config": { "block_size": 16, "mask_token_id": 200056, "sliding_window": 0 }
        });
        assert!(super::parse_dflash2_config_meta(&bad_swa).is_err());

        let bad_swa_big: serde_json::Value = serde_json::json!({
            "dflash_config": { "block_size": 16, "mask_token_id": 200056, "sliding_window": 999999 }
        });
        assert!(super::parse_dflash2_config_meta(&bad_swa_big).is_err());

        let bad_loops: serde_json::Value = serde_json::json!({
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 200056,
                "loop_controller": { "type": "gated_hidden_recurrence", "rank": 64, "max_loops": 4 }
            }
        });
        assert!(super::parse_dflash2_config_meta(&bad_loops).is_err());
    }

    #[test]
    fn wide_struct_v2_recovers_deep_tail_and_123gram_anchors() {
        let dc = make_test_digit_codec();
        let d = |n: u32| 10_000 + n;
        const OPEN: u32 = 1;
        const MID: u32 = 2;
        const CLOSE: u32 = 3;
        const SEP: u32 = 4;
        const S1: u32 = 5;
        const S2: u32 = 6;
        const S3: u32 = 7;
        const S4: u32 = 8;
        const S5: u32 = 9;

        // Build 4 complete records followed by a 13-token partial tail (> V1 max_back=10!).
        // Only V2's max_back=48 + 3/2/1-gram anchor fallback reaches the record delimiter.
        let mut h = Vec::new();
        for n in 1..=4u32 {
            h.extend_from_slice(&[
                OPEN, d(n), MID, d(n * 2), S1, S2, S3, S4, S5, SEP, S1, S2, S3, S4, S5, CLOSE,
            ]);
        }
        // 13-token partial tail matching record 5 up through S4:
        let tail = [OPEN, d(5), MID, d(10), S1, S2, S3, S4, S5, SEP, S1, S2, S3];
        h.extend_from_slice(&tail);
        let mut sam = RollingSuffixMatcher::new();
        sam.sync_before_query_with_digits(&h, &dc);

        // V1 (4-gram, max_back=10) still works only if an interior 4-gram repeats inside the last 10 tokens.
        // Instead verify V2 synthesizes exact record-5 tail + record-6 start verbatim.
        let (draft, m) = sam
            .match_repeating_record_16_v2(&h, S3, &dc, 32)
            .expect("WideStructured V2 should match deep 13-token partial tail");
        assert!(m >= 16, "expected >=16 drafted tokens, got {m}");
        assert_eq!(draft[0], S3);
        assert_eq!(
            &draft[1..10],
            &[S4, S5, CLOSE, OPEN, d(6), MID, d(12), S1, S2]
        );

        // Verify 1-gram anchor fallback with 4 complete records + advancing numeric field.
        // Each record has only a single structural delimiter `OPEN` followed by progressing digits.
        let mut h1 = Vec::new();
        for n in 10..=13u32 {
            h1.extend_from_slice(&[OPEN, d(n), MID, d(n + 20), CLOSE]);
        }
        h1.extend_from_slice(&[OPEN, d(14)]);
        let mut sam1 = RollingSuffixMatcher::new();
        sam1.sync_before_query_with_digits(&h1, &dc);
        let (d1, m1) = sam1
            .match_repeating_record_16_v2(&h1, d(14), &dc, 24)
            .expect("WideStructured V2 should match with 1/2/3-gram structural anchors");
        assert_eq!(m1, 24);
        assert_eq!(
            &d1[1..9],
            &[MID, d(34), CLOSE, OPEN, d(15), MID, d(35), CLOSE]
        );

        // Verify V2 rejects incidental non-arithmetic prose.
        let prose = vec![
            S1, d(20), SEP, d(5), S2, S3, d(12), S4,
            S1, d(21), SEP, d(7), S2, S3, d(19), S4,
            S1, d(22), SEP, d(4), S2, S3, d(8), S4,
            S1, d(23), SEP, d(9), S2, S3,
        ];
        let mut sp = RollingSuffixMatcher::new();
        sp.sync_before_query_with_digits(&prose, &dc);
        assert!(sp.match_repeating_record_16_v2(&prose, S3, &dc, 32).is_none());
    }

    #[test]
    fn litetree_v2_cost_and_branch_threshold_formulas() {
        // MoE saturation curve: T0=11.0, alpha=0.40, U(m)=128*(1-(120/128)^m).
        let c1 = super::RollingSuffixMatcher::litetree_v2_cost_ms(1, 11.0, 0.40);
        let c4 = super::RollingSuffixMatcher::litetree_v2_cost_ms(4, 11.0, 0.40);
        let c8 = super::RollingSuffixMatcher::litetree_v2_cost_ms(8, 11.0, 0.40);
        let c16 = super::RollingSuffixMatcher::litetree_v2_cost_ms(16, 11.0, 0.40);
        assert!((c1 - 14.2).abs() < 1e-4, "expected c1=14.2, got {c1}");
        assert!(c1 < c4 && c4 < c8 && c8 < c16, "cost curve must be strictly increasing");
        // Concave diminishing marginal cost (MoE expert overlap saturation).
        assert!((c8 - c4) > (c16 - c8) / 2.0 && (c8 - c4) / 4.0 < (c4 - c1) / 3.0);

        // High-confidence skip threshold 0.93.
        assert!(!super::RollingSuffixMatcher::litetree_v2_skip_secondary(0.929, 0.93));
        assert!(super::RollingSuffixMatcher::litetree_v2_skip_secondary(0.93, 0.93));
        assert!(super::RollingSuffixMatcher::litetree_v2_skip_secondary(0.99, 0.93));

        // Confidence power calibration 1.3.
        let p_hi = super::RollingSuffixMatcher::litetree_v2_cal_prob(0.9, 1.3);
        let p_lo = super::RollingSuffixMatcher::litetree_v2_cal_prob(0.3, 1.3);
        assert!(p_hi < 0.9 && p_lo < 0.3);
        assert!((p_hi / 0.9) > (p_lo / 0.3), "conf_pow=1.3 must penalize low-conf edges harder");
    }

    use super::validate_ilora_abi_entry;

    #[test]
    fn ilora_abi_validation_enforces_dims_alignment_and_uniform_family() {
        let mut af = None;
        let mut cf = None;
        // Valid attention rank 64 + controller rank 16.
        assert!(validate_ilora_abi_entry(
            "ok", "model.llm.layers.0.attn.wq_du.weight",
            64, 2304, 3072, 2.0, 64 * 2304 * 2, 3072 * 64 * 2, &mut af, &mut cf,
        ).is_ok());
        assert!(validate_ilora_abi_entry(
            "ok", "model.llm.layers.6.controllers.attn.down_weight",
            16, 4608, 64, 2.0, 16 * 4608 * 2, 64 * 16 * 2, &mut af, &mut cf,
        ).is_ok());

        // Reject mixed rank inside same family (rank 8 after rank 64).
        assert!(validate_ilora_abi_entry(
            "mix-r", "model.llm.layers.1.attn.wk_dv.weight",
            8, 2304, 1024, 2.0, 8 * 2304 * 2, 1024 * 8 * 2, &mut af, &mut cf,
        ).is_err());

        // Reject mixed scale inside same family.
        assert!(validate_ilora_abi_entry(
            "mix-s", "model.llm.layers.1.attn.wk_dv.weight",
            64, 2304, 1024, 1.0, 64 * 2304 * 2, 1024 * 64 * 2, &mut af, &mut cf,
        ).is_err());

        // Reject non-multiple-of-8 rank (would misalign uint4 loads).
        let (mut af2, mut cf2) = (None, None);
        assert!(validate_ilora_abi_entry(
            "align", "model.llm.layers.0.attn.wq_du.weight",
            12, 2304, 3072, 2.0, 12 * 2304 * 2, 3072 * 12 * 2, &mut af2, &mut cf2,
        ).is_err());

        // Reject wrong projection dims.
        assert!(validate_ilora_abi_entry(
            "dims", "model.llm.layers.0.attn.wk_dv.weight",
            64, 2304, 3072, 2.0, 64 * 2304 * 2, 3072 * 64 * 2, &mut af2, &mut cf2,
        ).is_err());

        // Reject wrong BF16 byte count.
        assert!(validate_ilora_abi_entry(
            "bytes", "model.llm.layers.0.attn.wq_du.weight",
            64, 2304, 3072, 2.0, 64 * 2304 * 2 - 2, 3072 * 64 * 2, &mut af2, &mut cf2,
        ).is_err());

        // Reject unrecognized module key / misplaced controller layer.
        assert!(validate_ilora_abi_entry(
            "unk", "model.llm.layers.0.controllers.attn.down_weight",
            16, 4608, 64, 2.0, 16 * 4608 * 2, 64 * 16 * 2, &mut af2, &mut cf2,
        ).is_err());
    }

    #[test]
    fn sam_match_depth_and_relaxed_continuation() {
        let mut sam = RollingSuffixMatcher::new();
        // Two earlier matches for 12-gram [10..22]:
        //   - older match at end=20 has 20 tokens of common suffix (depth=20, extra=8: [2..10] == [2..10])
        //     and 7+ tokens of continuation ([22, 23, 24, 25, 26, 27, 28, ...])
        //   - newer match at end=44 has only 12 tokens of common suffix (depth=12)
        //     and also 7+ tokens of continuation ([99, 98, 97, 96, 95, 94, 93, ...])
        let mut hist = Vec::new();
        hist.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]); // idx 0..8
        hist.extend(10u32..22u32);                          // idx 8..20 (cand_end=20, deep prefix [1..8])
        hist.extend_from_slice(&[22, 23, 24, 25, 26, 27, 28, 29, 30]); // idx 20..29
        hist.extend_from_slice(&[70, 71, 72, 73, 74, 75, 76, 77]);     // idx 29..37 (different prefix)
        hist.extend(10u32..22u32);                          // idx 37..49 (cand_end=49, shallow depth=12)
        hist.extend_from_slice(&[99, 98, 97, 96, 95, 94, 93, 92, 91]); // idx 49..58
        // Current tail matches [1..8] + [10..22] (deep match!)
        hist.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        hist.extend(10u32..22u32);
        sam.sync_before_query(&hist);

        // With use_depth=false, most-recent max-cont match (99, 98, ...) wins.
        let (d_nodepth, n_nd) = sam.match_draft_16_inner(&hist, 500, 7, 12, false, false).unwrap();
        assert_eq!(n_nd, 8);
        assert_eq!(d_nodepth[1], 99);

        // With use_depth=true, deeper suffix match (22, 23, ...) wins!
        let (d_depth, n_d) = sam.match_draft_16_inner(&hist, 500, 7, 12, true, false).unwrap();
        assert_eq!(n_d, 8);
        assert_eq!(&d_depth[1..8], &[22, 23, 24, 25, 26, 27, 28]);

        // Test relaxed <7 continuation when max_cont < 7 (e.g. max_cont=4, only 3 tokens follow match).
        // Periodic sequence [1,2,3]*5 (len=15): only match is cand_end=12 matching tail [3..15], cont=3 (<7).
        let mut periodic = Vec::new();
        for _ in 0..5 {
            periodic.extend_from_slice(&[1, 2, 3]);
        }
        let mut psam = RollingSuffixMatcher::new();
        psam.sync_before_query(&periodic);
        assert!(psam.match_draft_16_inner(&periodic, 999, 4, 12, false, false).is_none());
        let (dr, nr) = psam.match_draft_16_inner(&periodic, 999, 4, 12, false, true).unwrap();
        assert_eq!(nr, 4); // anchor + 3 continuation tokens
        assert_eq!(&dr[1..4], &[1, 2, 3]);
        // When max_cont >= 7, min_cont remains 7 even with use_relax=true.
        assert!(psam.match_draft_16_inner(&periodic, 999, 7, 12, false, true).is_none());
    }

    #[test]
    fn parse_hot_vocab_supports_array_and_v7_object() {
        let arr = parse_hot_vocab_json("[10, 5, 10, 999999, -1]", 4, None, "arr").unwrap();
        assert_eq!(arr.len(), 58 + 2);
        assert!(arr.contains(&5) && arr.contains(&10) && arr.contains(&200_057));

        let mut v7_ids: Vec<i32> = (199_000..200_058).collect();
        v7_ids.extend_from_slice(&[7, 42, 100]);
        let v7_json = format!(
            r#"{{"k_size":{},"valid_vocab_size":200058,"hot_token_ids":{:?}}}"#,
            v7_ids.len(),
            v7_ids
        );
        let parsed = parse_hot_vocab_json(&v7_json, 49152, None, "v7").unwrap();
        assert_eq!(parsed.len(), 1058 + 3);
        assert!(parsed.contains(&199_000) && parsed.contains(&200_057) && parsed.contains(&42));

        // Missing a special in [199000, 200058) must fail.
        let bad = r#"{"k_size":2,"valid_vocab_size":200058,"hot_token_ids":[1,2]}"#;
        assert!(parse_hot_vocab_json(bad, 49152, None, "bad").is_err());
    }
}
