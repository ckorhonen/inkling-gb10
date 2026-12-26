//! End-to-End 48-Visit `Inkling-2-Mini` (`inkling2_loop`) Runtime Loader + Multi-LoRA Execution.

use anyhow::{Context, Result};
use inkling_core::budget::{plan_memory_budget, KvDtype, MemoryBudgetPlan, MemoryBudgetRequest};
use inkling_core::config::Inkling2Config;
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

/// Maximum verbatim suffix-match (SAM-16) verify width (1 anchor + 15 continuation tokens).
/// Safe under the SWA-2048 physical ring (Z3 Theorem #2 allows up to M=1024).
pub const MAX_SAM_VERIFY_M: usize = 16;

/// Calibrated GB10 verify latency curve parameters (`v(M) = fixed_ms + exp_ms * 8 * M^0.72`).
/// Fitted to R14/R15 GB10 timings: M=1: 26ms, M=2: 33ms, M=3: 37ms, M=4: 41ms, M=5: 44ms, M=6: 47ms, M=8: 53ms.
pub const GB10_VERIFY_FIXED_MS: f64 = 19.77;
pub const GB10_VERIFY_EXP_MS: f64 = 0.946;
/// Calibrated R15A CUDA-Graphed 5-layer `dflash2-v5-fp8` draft latency (ms).
pub const GB10_DRAFT_MS: f64 = 2.5;
/// Expected per-token continuation acceptance probability for verbatim SAM hits.
pub const SAM_CONTINUE_PROB: f64 = 0.94;

/// Allowed CUDA-Graph verify widths (sorted ascending).
const GRAPH_VERIFY_WIDTHS: [usize; 9] = [1, 2, 3, 4, 5, 6, 8, 12, 16];

/// Predicted GB10 target verify latency in milliseconds for verify width `m`.
#[inline]
pub fn gb10_verify_latency_ms(m: usize) -> f64 {
    GB10_VERIFY_FIXED_MS + GB10_VERIFY_EXP_MS * 8.0 * (m.max(1) as f64).powf(0.72)
}

/// Fast O(1) hash-indexed 12 -> 8 -> 4-gram rolling suffix matcher (SAM-16).
/// Replaces the O(N) backwards scan so speculative suffix matching is zero-latency even at 1M context.
#[derive(Debug, Default)]
pub struct RollingSuffixMatcher {
    /// Stores `(previous_end, latest_end)` exclusive indices per hash so a self-indexed tail
    /// never masks the immediately preceding verbatim match.
    gram12: HashMap<u64, (usize, usize)>,
    gram8: HashMap<u64, (usize, usize)>,
    gram4: HashMap<u64, (usize, usize)>,
    indexed_len: usize,
}

impl RollingSuffixMatcher {
    pub fn new() -> Self {
        Self::default()
    }

    /// Maximum SAM verify width currently enabled by the target runtime (`MAX_VERIFY_M`).
    /// Returns `8` in R18; set `MAX_VERIFY_M` to `16` to re-enable SAM-16.
    #[inline]
    pub const fn max_sam_verify_m() -> usize {
        MAX_VERIFY_M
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
    fn push_occ(map: &mut HashMap<u64, (usize, usize)>, h: u64, end: usize) {
        map.entry(h)
            .and_modify(|slot| {
                if slot.1 != end {
                    slot.0 = slot.1;
                    slot.1 = end;
                }
            })
            .or_insert((0, end));
    }

    /// Incrementally index newly finalized tokens in `history` up to `history.len()`.
    /// We store `(prev_end, latest_end)` exclusive indices so self-matches are strictly excluded.
    pub fn sync_history(&mut self, history: &[u32]) {
        let target = history.len();
        if target <= self.indexed_len {
            return;
        }
        // Only insert positions whose pattern ends before the very latest token we are about to query
        // (querying updates up to `target - 1`, leaving `target` itself un-overwritten until next step).
        let insert_end = target;
        while self.indexed_len < insert_end {
            let end = self.indexed_len + 1; // exclusive end
            if end >= 4 {
                let h4 = Self::hash_slice(&history[end - 4..end]);
                Self::push_occ(&mut self.gram4, h4, end);
            }
            if end >= 8 {
                let h8 = Self::hash_slice(&history[end - 8..end]);
                Self::push_occ(&mut self.gram8, h8, end);
            }
            if end >= 12 {
                let h12 = Self::hash_slice(&history[end - 12..end]);
                Self::push_occ(&mut self.gram12, h12, end);
            }
            self.indexed_len = end;
        }
    }

    /// Query 12 -> 8 -> 4-gram suffix match against `history` (excluding self at `history.len()`).
    /// Returns `(draft_buf, valid_m)` with up to `max_m.clamp(1, 16) - 1` verbatim continuation tokens
    /// (requires at least 7 continuation tokens strictly before `history.len()`).
    pub fn match_draft_16(
        &self,
        history: &[u32],
        anchor_tok: u32,
        max_m: usize,
    ) -> Option<([u32; MAX_SAM_VERIFY_M], usize)> {
        let hlen = history.len();
        let cap_m = max_m.clamp(1, MAX_SAM_VERIFY_M);
        if hlen < 11 || cap_m < 2 {
            return None;
        }
        let max_cont = cap_m - 1;
        // Search orders 12 -> 8 -> 4 (longest context match first for highest acceptance rate).
        let tables: [(usize, &HashMap<u64, (usize, usize)>); 3] = [
            (12, &self.gram12),
            (8, &self.gram8),
            (4, &self.gram4),
        ];
        for (order, map) in tables {
            if hlen < order + 7 {
                continue;
            }
            let pat = &history[hlen - order..hlen];
            let h = Self::hash_slice(pat);
            if let Some(&(prev_end, latest_end)) = map.get(&h) {
                for cand_end in [latest_end, prev_end] {
                    // Must be strictly earlier (never self-match) and have >= 7 continuation tokens.
                    if cand_end >= order
                        && cand_end < hlen
                        && cand_end + 7 <= hlen
                        && &history[cand_end - order..cand_end] == pat
                    {
                        let cont = (hlen - cand_end).min(max_cont);
                        let mut draft = [anchor_tok; MAX_SAM_VERIFY_M];
                        for k in 0..cont {
                            draft[k + 1] = history[cand_end + k];
                        }
                        return Some((draft, 1 + cont));
                    }
                }
            }
        }
        None
    }

    /// Query 12 -> 8 -> 4-gram suffix match against `history` (excluding self at `history.len()`).
    /// Returns `[anchor_tok, d1..d7]` if a collision-verified match with >= 7 continuation tokens exists.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn match_draft(&self, history: &[u32], anchor_tok: u32) -> Option<[u32; 8]> {
        let (draft16, _) = self.match_draft_16(history, anchor_tok, 8)?;
        let mut draft8 = [anchor_tok; 8];
        draft8.copy_from_slice(&draft16[..8]);
        Some(draft8)
    }

    /// Insert all tokens in `history[..history.len().saturating_sub(1)]` before querying `history` tail.
    pub fn sync_before_query(&mut self, history: &[u32]) {
        let safe_len = history.len().saturating_sub(1);
        if safe_len > self.indexed_len {
            self.sync_history(&history[..safe_len]);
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

/// SpecDec++ (`arXiv:2502.14862`) cost-calibrated adaptive verify-width controller.
///
/// Maximizes expected throughput `E[accepted(M)] / (draft_ms + v(M))` over the cached CUDA-Graph
/// width set `{1, 2, 3, 4, 5, 6, 8, 12, 16}` using the calibrated GB10 verify curve:
/// `v(M) = 19.77 + 0.946 * 8 * M^0.72` ms.
///
/// When `pos_probs` is `Some(probs)`, evaluates exact cumulative survival `prod_{i=1..k} p_i`
/// (equivalent to stopping extension once marginal verify cost exceeds marginal token gain).
/// Preserves 100% bitwise exact greedy parity.
pub fn select_adaptive_verify_width_specdec(
    accepted_ema: f64,
    used_sam: bool,
    mean_margin: f32,
    pos_probs: Option<&[f32]>,
    remaining_tokens: usize,
) -> usize {
    let cap_max = if used_sam { MAX_SAM_VERIFY_M } else { 8 };
    let cap = remaining_tokens.clamp(1, cap_max);

    if used_sam {
        // SAM lookup is O(1) (~us) so draft_ms = 0.0 and verbatim continuation rate is high.
        let mut best_m = 1usize;
        let mut best_tps = -1.0f64;
        for &m in &GRAPH_VERIFY_WIDTHS {
            if m > cap {
                break;
            }
            let tps = expected_accept_geometric(SAM_CONTINUE_PROB, m) / gb10_verify_latency_ms(m);
            if tps > best_tps {
                best_tps = tps;
                best_m = m;
            }
        }
        return best_m;
    }

    let draft_ms = GB10_DRAFT_MS;
    if let Some(probs) = pos_probs.filter(|p| !p.is_empty()) {
        // SpecDec++ exact per-position survival policy (early-stops on confidence cliffs,
        // extends on confident spans).
        let mut best_m = 1usize;
        let mut best_tps = -1.0f64;
        for &m in &GRAPH_VERIFY_WIDTHS {
            if m > cap {
                break;
            }
            let exp_acc = expected_accept_from_probs(probs, m);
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

fn load_hot_vocab_ids(hot_vocab_path: Option<&Path>, max_take: usize) -> Result<Vec<i32>> {
    let default_candidates = [
        "/home/ckorhonen/inkling-posttrain/serving/diffbot-t5a-stack/recipe/stack/cands/n419j3-2416d17a/recipe/overlay/inkling_draftbytes/hotvocab/inkling2-mini-hot-r2.json",
        "/home/ckorhonen/inkling-posttrain/serving/diffbot-t5a-stack/recipe/stack/cands/n419j3-2416d17a/recipe/serve/sl.json",
    ];
    let try_parse = |hp: &Path| -> Result<Vec<i32>> {
        let raw = std::fs::read_to_string(hp)
            .with_context(|| format!("failed reading hot-vocab JSON {}", hp.display()))?;
        let parsed: Vec<i32> = serde_json::from_str(&raw)
            .with_context(|| format!("invalid JSON array in {}", hp.display()))?;
        let mut seen = HashSet::with_capacity(max_take + 64);
        let mut hot_ids = Vec::with_capacity(max_take + 64);
        for &id in parsed.iter().take(max_take) {
            if (0..200_058).contains(&id) && seen.insert(id) {
                hot_ids.push(id);
            }
        }
        for sp in 200_000..200_058 {
            if seen.insert(sp) {
                hot_ids.push(sp);
            }
        }
        hot_ids.sort_unstable();
        Ok(hot_ids)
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
pub const PREFIX_CACHE_MAX_DELTA: usize = 1008;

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
    pub adapter_slots: BTreeMap<String, i32>,
    pub active_inplace_slot: i32,
    pub dflash_loaded: bool,
    pub drafter_kind: &'static str,
    pub ddtree: bool,
    pub prefix_cache: PrefixCacheState,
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
    pub cached_prompt_tokens: usize,
    pub hit_eos: bool,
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

        let max_pages = (budget.allocated_global_kv_pages as i32).min(8192);
        let max_loras = budget.max_resident_loras.max(2) as i32;
        let use_kv12s = budget.kv_dtype == KvDtype::Kv12S;
        let mut gpu = GpuRuntime::create_ex(max_pages, max_loras, use_pico12, use_kv12s)?;
        eprintln!(
            "[LOAD] R12 lossless modes: PICO12={} | KV12S={} ({:?})",
            use_pico12, use_kv12s, budget.kv_dtype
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
                w13_scale: st.tensor_bytes(&format!("{}.mlp.experts.w13_weight_scale", p))?.as_ptr(),
                w13_amax: if is_mxfp8 { std::ptr::null() } else { st.tensor_bytes(&format!("{}.mlp.experts.w13_weight_amax", p))?.as_ptr() },
                w13_outer_denom: if is_mxfp8 { 1.0 } else { read_f32(&format!("{}.mlp.experts.w13_weight_outer_scale_denominator", p))? },
                w2_fp4: st.tensor_bytes(&format!("{}.mlp.experts.w2_weight", p))?.as_ptr(),
                w2_scale: st.tensor_bytes(&format!("{}.mlp.experts.w2_weight_scale", p))?.as_ptr(),
                w2_amax: if is_mxfp8 { std::ptr::null() } else { st.tensor_bytes(&format!("{}.mlp.experts.w2_weight_amax", p))?.as_ptr() },
                w2_outer_denom: if is_mxfp8 { 1.0 } else { read_f32(&format!("{}.mlp.experts.w2_weight_outer_scale_denominator", p))? },
            };
            gpu.upload_layer(phys as i32, is_global, &up)?;
        }

        eprintln!(
            "[LOAD] Uploaded all 24 Inkling-2-Mini NVFP4+BF16 layers onto GB10 in {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            budget,
            gpu,
            tokenizer,
            adapter_slots: BTreeMap::new(),
            active_inplace_slot: -1,
            dflash_loaded: false,
            drafter_kind: "none",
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

    /// R11: Load the 5-layer `incoai/Inkling-2-Mini-DFlash2` drafter (`model.safetensors`, 81 tensors),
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
        let dcfg = &cfg_json["dflash_config"];
        let softcap = dcfg["final_logit_softcapping"].as_f64().unwrap_or(30.0) as f32;
        let mask_token_id = dcfg["mask_token_id"].as_i64().unwrap_or(200_056) as i32;

        let st_path = drafter_dir.join("model.safetensors");
        let st = SafeTensorsFile::open(&st_path)
            .with_context(|| format!("failed opening {}", st_path.display()))?;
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
            final_logit_softcap: softcap,
            mask_token_id,
            hot_vocab_ids: if hot_ids.is_empty() { std::ptr::null() } else { hot_ids.as_ptr() },
            hot_vocab_n: hot_ids.len() as i32,
        };

        self.gpu.upload_dflash2_v5(&up, ctx_cap)?;
        self.dflash_loaded = true;
        self.drafter_kind = "dflash2-v5-fp8";
        eprintln!(
            "[DFLASH2-V5] Loaded 5-layer FP8 DFlash2DraftModel + {}-token FP8 hot-vocab head (ctx_cap={}, mask_id={}, softcap={:.1}) in {:.2}s",
            if hot_ids.is_empty() { 200_058 } else { hot_ids.len() },
            ctx_cap,
            mask_token_id,
            softcap,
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
        eprintln!(
            "[DFLASH2] Loaded 3-layer MTP/DFlash2 drafter + {}-token FP8 hot-vocab head (ctx_cap={}) in {:.2}s",
            if hot_ids.is_empty() { 200_058 } else { hot_ids.len() },
            ctx_cap,
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Load a 264-module `.ilora` fine-tune into a resident GB10 GPU slot.
    pub fn load_ilora(&mut self, alias: &str, ilora_path: &Path) -> Result<i32> {
        let slot = self.adapter_slots.len() as i32;
        let t0 = Instant::now();
        let bundle = IloraBundle::open((slot + 1) as u32, ilora_path)?;

        let attn_suffixes = [
            "attn.wq_du.weight",
            "attn.wk_dv.weight",
            "attn.wv_dv.weight",
            "attn.gate_attn.weight",
            "attn.wo_ud.weight",
        ];
        let ctrl_suffixes = [
            "controllers.attn.down_weight",
            "controllers.attn.forget_weight",
            "controllers.attn.gain_weight",
            "controllers.k.down_weight",
            "controllers.k.forget_weight",
            "controllers.k.gain_weight",
            "controllers.v.down_weight",
            "controllers.v.forget_weight",
            "controllers.v.gain_weight",
            "controllers.mlp.down_weight",
            "controllers.mlp.forget_weight",
            "controllers.mlp.gain_weight",
        ];

        let mut uploaded = 0usize;
        for phys in 0..24 {
            for (si, suf) in attn_suffixes.iter().enumerate() {
                let key = format!("model.llm.layers.{}.{}", phys, suf);
                if let Some(m) = bundle.modules.get(&key) {
                    let a = bundle.tensor_bytes(&m.a_key)?;
                    let b = bundle.tensor_bytes(&m.b_key)?;
                    self.gpu.upload_lora_module(slot, false, phys as i32, si as i32, m.rank as i32, m.scale, a, b)?;
                    uploaded += 1;
                }
            }
            if (6..18).contains(&phys) {
                for (si, suf) in ctrl_suffixes.iter().enumerate() {
                    let key = format!("model.llm.layers.{}.{}", phys, suf);
                    if let Some(m) = bundle.modules.get(&key) {
                        let a = bundle.tensor_bytes(&m.a_key)?;
                        let b = bundle.tensor_bytes(&m.b_key)?;
                        self.gpu.upload_lora_module(slot, true, phys as i32, si as i32, m.rank as i32, m.scale, a, b)?;
                        uploaded += 1;
                    }
                }
            }
        }

        self.adapter_slots.insert(alias.to_string(), slot);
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

    pub fn resolve_slot(&self, model_name: &str) -> i32 {
        if model_name == "base" || model_name == "Inkling-2-Mini" {
            return -1;
        }
        *self.adapter_slots.get(model_name).unwrap_or(&-1)
    }

    /// Hot-swap active in-place BF16 delta adapter in ~12 ms (or -1 to restore exact Base).
    pub fn swap_inplace(&mut self, slot: i32) -> Result<f64> {
        let t0 = Instant::now();
        self.gpu.swap_inplace_adapter(slot)?;
        self.active_inplace_slot = slot;
        self.prefix_cache.invalidate_all();
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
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
            let chunk = (n - pos - 1).min(1024);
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
        anyhow::ensure!(self.dflash_loaded, "DFlash2 drafter not loaded; call load_dflash() first");
        anyhow::ensure!(!prompt_tokens.is_empty(), "prompt_tokens must be non-empty");
        self.prefix_cache.invalidate_all();
        self.gpu.reset_kv()?;

        // 1. Fast M=8 chunked prefill, injecting all prompt target features into DFlash2 KV cache!
        let t0 = Instant::now();
        let n = prompt_tokens.len();
        let mut pos = 0usize;
        while n - pos >= 64 {
            let chunk = (n - pos - 1).min(1024);
            self.gpu.prefill_chunk(&prompt_tokens[pos..pos + chunk], pos, adapter_slot, true)?;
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
                true, // inject prompt target features into 3-layer DFlash2 KV cache!
                if is_last { Some(&mut argmax[..chunk]) } else { None },
            )?;
            last_chunk_len = chunk;
            pos += chunk;
        }

        let mut anchor_tok = argmax[last_chunk_len - 1];
        let mut last_f_rnn_idx = last_chunk_len - 1;
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut history: Vec<u32> = Vec::with_capacity(n + max_new_tokens);
        history.extend_from_slice(prompt_tokens);
        history.push(anchor_tok);
        let mut sam = RollingSuffixMatcher::new();
        if enable_sam {
            sam.sync_before_query(&history);
        }

        let mut out = Vec::with_capacity(max_new_tokens);
        out.push(anchor_tok);
        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;

        let mut verify_steps = 0usize;
        let mut total_accepted = 0usize;
        let mut total_verify_m = 0usize;
        let mut sam_hits = 0usize;
        let mut total_draft_ms = 0.0f64;
        let mut total_verify_ms = 0.0f64;
        let mut accepted_ema = 5.0f64; // optimistic warm start (M=8)

        let sam_cap_m = RollingSuffixMatcher::max_sam_verify_m();
        let ddtree_active = enable_ddtree && self.drafter_kind == "dflash2-v5-fp8";
        let t_dec = Instant::now();
        while out.len() < max_new_tokens && anchor_tok != eos {
            // 2. Propose candidate tokens: O(1) hash-indexed 12->8->4-gram SAM-16 first, else DDTree/DFlash2!
            let td = Instant::now();
            let mut draft_block = [anchor_tok; MAX_SAM_VERIFY_M];
            let mut sam_len = 0usize;
            let mut used_sam = false;
            let mut mean_margin = 0.0f32;
            let mut tree_opt = None;
            if enable_sam {
                sam.sync_before_query(&history);
                if let Some((sam_draft, len)) = sam.match_draft_16(&history, anchor_tok, sam_cap_m) {
                    draft_block = sam_draft;
                    sam_len = len;
                    used_sam = true;
                    sam_hits += 1;
                }
            }
            if !used_sam {
                if ddtree_active {
                    let tree = self.gpu.dflash_draft_tree(anchor_tok, pos, MAX_VERIFY_M)?;
                    mean_margin = tree.mean_margin;
                    tree_opt = Some(tree);
                } else {
                    let (toks, margin) = self.gpu.draft_block8_conf(anchor_tok, pos, last_f_rnn_idx)?;
                    draft_block[..8].copy_from_slice(&toks);
                    mean_margin = margin;
                }
            }
            total_draft_ms += td.elapsed().as_secs_f64() * 1000.0;

            let remaining = max_new_tokens.saturating_sub(out.len()) + 1;
            let tokens_left = max_new_tokens.saturating_sub(out.len());

            // R16-B: Branching DDTree path (only when drafted tree actually branches, enough tokens remain, and tree fits KV budget!).
            if let Some(tree) = tree_opt.as_ref().filter(|t| {
                if t.is_linear() || tokens_left <= 2 {
                    return false;
                }
                let max_d = t.depth[..t.node_count].iter().copied().max().unwrap_or(0) as usize;
                let max_kv_toks = (self.budget.allocated_global_kv_pages.min(8192) as usize) * 128;
                pos + max_d + 1 <= max_kv_toks
            }) {
                let verify_m = tree.node_count;
                let tv = Instant::now();
                let mut target_preds = [0u32; MAX_SAM_VERIFY_M];
                self.gpu.forward_tree(
                    tree,
                    pos,
                    adapter_slot,
                    true,
                    Some(&mut target_preds[..verify_m]),
                )?;
                total_verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
                verify_steps += 1;
                total_verify_m += verify_m;

                let (mut win_path, bonus_tok) = walk_tree_greedy_accept(
                    &tree.parent,
                    &tree.tokens,
                    &target_preds,
                    verify_m,
                );
                if win_path.len() > tokens_left {
                    win_path.truncate(tokens_left.max(1));
                }
                let accepted = win_path.len();
                accepted_ema = 0.65 * accepted_ema + 0.35 * (accepted as f64);

                self.gpu.commit_tree_state(&win_path, pos, true)?;
                pos += accepted;
                last_f_rnn_idx = accepted - 1;
                total_accepted += accepted;

                let mut hit_eos = false;
                for &node_idx in &win_path[1..] {
                    if out.len() >= max_new_tokens { break; }
                    let tok = tree.tokens[node_idx as usize];
                    out.push(tok);
                    history.push(tok);
                    if tok == eos { hit_eos = true; break; }
                }
                if !hit_eos && out.len() < max_new_tokens {
                    out.push(bonus_tok);
                    history.push(bonus_tok);
                    if bonus_tok == eos { hit_eos = true; }
                }
                anchor_tok = bonus_tok;
                if hit_eos { break; }
                continue;
            }

            // Linear fast-path: SAM-16, linear DFlash2, OR degenerate-linear DDTree -> CUDA-graphed forward_batch!
            let verify_m = if let Some(tree) = tree_opt.as_ref() {
                let n = tree.node_count.min(MAX_SAM_VERIFY_M);
                draft_block[..n].copy_from_slice(&tree.tokens[..n]);
                let cap = remaining.min(n);
                GRAPH_VERIFY_WIDTHS
                    .iter()
                    .copied()
                    .filter(|&w| w <= cap)
                    .last()
                    .unwrap_or(1)
            } else {
                // SpecDec++ cost-calibrated adaptive verify-width M in {1,2,3,4,5,6,8,12,16}.
                let pos_probs = if !used_sam {
                    self.gpu.dflash_last_draft_confidences()
                } else {
                    None
                };
                let max_step_m = if used_sam { sam_cap_m.min(sam_len) } else { 8 };
                select_adaptive_verify_width_specdec(
                    accepted_ema,
                    used_sam,
                    mean_margin,
                    pos_probs.as_ref().map(|p| p.as_slice()),
                    remaining.min(max_step_m),
                )
            };

            // 3. Run ONE CUDA-Graph-captured M-token target verification step (with exact SConv4 history!)
            let tv = Instant::now();
            let mut target_preds = [0u32; MAX_SAM_VERIFY_M];
            self.gpu.forward_batch(
                &draft_block[..verify_m],
                pos,
                adapter_slot,
                true,
                true,  // capture exact per-step SConv4 state snapshots!
                false, // commit_spec_state injects ONLY accepted tokens!
                Some(&mut target_preds[..verify_m]),
            )?;
            total_verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
            verify_steps += 1;
            total_verify_m += verify_m;

            // 4. Find longest exact greedy match `a in [1..=verify_m]`
            let mut accepted = 1usize;
            while accepted < verify_m && target_preds[accepted - 1] == draft_block[accepted] {
                accepted += 1;
            }
            let bonus_tok = target_preds[accepted - 1];
            accepted_ema = 0.65 * accepted_ema + 0.35 * (accepted as f64);

            // 5. Exact fused 48-visit SConv4 rollback to `accepted - 1` + inject ONLY accepted features!
            self.gpu.commit_spec_state(accepted, pos)?;
            pos += accepted;
            last_f_rnn_idx = accepted - 1;
            total_accepted += accepted;

            // Append verified draft tokens draft_block[1..accepted] + bonus_tok
            let mut hit_eos = false;
            for &tok in &draft_block[1..accepted] {
                if out.len() >= max_new_tokens { break; }
                out.push(tok);
                history.push(tok);
                if tok == eos { hit_eos = true; break; }
            }
            if !hit_eos && out.len() < max_new_tokens {
                out.push(bonus_tok);
                history.push(bonus_tok);
                if bonus_tok == eos { hit_eos = true; }
            }
            anchor_tok = bonus_tok;
            if hit_eos { break; }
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
            8.0
        };

        Ok(SpecDecodeMetrics {
            generated_tokens: out,
            ttft_ms,
            decode_tps,
            mean_accept_len,
            mean_verify_m,
            verify_steps,
            sam_hits,
            mean_draft_ms: if verify_steps > 0 { total_draft_ms / verify_steps as f64 } else { 0.0 },
            mean_verify_ms: if verify_steps > 0 { total_verify_ms / verify_steps as f64 } else { 0.0 },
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
            let chunk = (end_pos - pos).min(1024);
            self.gpu.prefill_chunk(
                &prompt_tokens[pos..pos + chunk],
                pos,
                adapter_slot,
                inject_dflash_ctx,
            )?;
            pos += chunk;
        }
        while pos < end_pos {
            let chunk = (end_pos - pos).min(8);
            self.gpu.forward_batch(
                &prompt_tokens[pos..pos + chunk],
                pos,
                adapter_slot,
                false,
                false,
                inject_dflash_ctx,
                None,
            )?;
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
    ) -> Result<(u32, usize, usize)> {
        let n = prompt_tokens.len();
        let mut cached_prompt_tokens = 0usize;
        let mut pos = 0usize;

        if let Some((slot_idx, hit_len)) =
            self.prefix_cache.find_best_hit(prompt_tokens, adapter_slot, cache_salt)
        {
            self.gpu.restore_prefix_ckpt(slot_idx as i32)?;
            self.prefix_cache.on_restore(slot_idx);
            pos = hit_len;
            cached_prompt_tokens = hit_len;
        } else {
            self.gpu.reset_kv()?;
            self.prefix_cache.invalidate_all();
        }

        if n >= 256 {
            let mid = n - 128;
            if pos < mid {
                self.prefill_range(prompt_tokens, pos, mid, adapter_slot, inject_dflash_ctx)?;
                pos = mid;
                self.gpu.save_prefix_ckpt(1)?;
                self.prefix_cache.record_save(1, &prompt_tokens[..mid], adapter_slot, cache_salt);
            }
        }

        if n >= 2 && pos < n - 1 {
            self.prefill_range(prompt_tokens, pos, n - 1, adapter_slot, inject_dflash_ctx)?;
            self.gpu.save_prefix_ckpt(0)?;
            self.prefix_cache.record_save(0, &prompt_tokens[..n - 1], adapter_slot, cache_salt);
        }

        let mut argmax = [0u32; 1];
        self.gpu.forward_batch(
            &prompt_tokens[n - 1..n],
            n - 1,
            adapter_slot,
            true,
            false,
            inject_dflash_ctx,
            Some(&mut argmax),
        )?;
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
        on_tokens: &mut dyn FnMut(&[u32]),
    ) -> Result<StreamGenResult> {
        anyhow::ensure!(!prompt_tokens.is_empty(), "prompt_tokens must be non-empty");
        let t0 = Instant::now();
        let (mut cur_tok, _last_f_rnn_idx, cached_prompt_tokens) =
            self.prefill_prompt_with_prefix_cache(prompt_tokens, adapter_slot, cache_salt, false)?;
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let n = prompt_tokens.len();
        if max_new_tokens == 0 {
            self.prefix_cache.update_max_written(n);
            return Ok(StreamGenResult {
                generated_tokens: Vec::new(),
                ttft_ms,
                decode_tps: 0.0,
                mean_accept_len: None,
                cached_prompt_tokens,
                hit_eos: false,
            });
        }

        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;
        let mut out = Vec::with_capacity(max_new_tokens);
        out.push(cur_tok);
        on_tokens(&[cur_tok]);
        let mut hit_eos = !ignore_eos && cur_tok == eos;

        let t_dec = Instant::now();
        let mut pos = n;
        while out.len() < max_new_tokens && (ignore_eos || !hit_eos) {
            let tok_arr = [cur_tok];
            let mut pred = [0u32; 1];
            self.gpu.forward_batch(&tok_arr, pos, adapter_slot, true, false, false, Some(&mut pred))?;
            cur_tok = pred[0];
            out.push(cur_tok);
            on_tokens(&[cur_tok]);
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
            cached_prompt_tokens,
            hit_eos,
        })
    }

    /// True token-streaming DFlash2 + SAM-16 (+ optional DDTree) speculative decode
    /// with 0-ULP `cache_salt`-isolated prefix caching and `ignore_eos` support.
    pub fn generate_speculative_stream(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
        ignore_eos: bool,
        cache_salt: Option<&str>,
        on_tokens: &mut dyn FnMut(&[u32]),
    ) -> Result<StreamGenResult> {
        anyhow::ensure!(self.dflash_loaded, "DFlash2 drafter not loaded; call load_dflash() first");
        anyhow::ensure!(!prompt_tokens.is_empty(), "prompt_tokens must be non-empty");
        let enable_sam = true;
        let enable_ddtree = self.ddtree;

        let t0 = Instant::now();
        let (mut anchor_tok, mut last_f_rnn_idx, cached_prompt_tokens) =
            self.prefill_prompt_with_prefix_cache(prompt_tokens, adapter_slot, cache_salt, true)?;
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let n = prompt_tokens.len();
        if max_new_tokens == 0 {
            self.prefix_cache.update_max_written(n);
            return Ok(StreamGenResult {
                generated_tokens: Vec::new(),
                ttft_ms,
                decode_tps: 0.0,
                mean_accept_len: Some(1.0),
                cached_prompt_tokens,
                hit_eos: false,
            });
        }

        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;
        let mut history: Vec<u32> = Vec::with_capacity(n + max_new_tokens);
        history.extend_from_slice(prompt_tokens);
        history.push(anchor_tok);
        let mut sam = RollingSuffixMatcher::new();
        if enable_sam {
            sam.sync_before_query(&history);
        }

        let mut out = Vec::with_capacity(max_new_tokens);
        out.push(anchor_tok);
        on_tokens(&[anchor_tok]);
        let mut hit_eos = !ignore_eos && anchor_tok == eos;

        let mut pos = n;
        let mut max_written_pos = pos;
        let mut verify_steps = 0usize;
        let mut total_accepted = 0usize;
        let mut accepted_ema = 5.0f64;
        let sam_cap_m = RollingSuffixMatcher::max_sam_verify_m();
        let ddtree_active = enable_ddtree && self.drafter_kind == "dflash2-v5-fp8";

        let t_dec = Instant::now();
        while out.len() < max_new_tokens && (ignore_eos || !hit_eos) {
            let mut draft_block = [anchor_tok; MAX_SAM_VERIFY_M];
            let mut sam_len = 0usize;
            let mut used_sam = false;
            let mut mean_margin = 0.0f32;
            let mut tree_opt = None;
            if enable_sam {
                sam.sync_before_query(&history);
                if let Some((sam_draft, len)) = sam.match_draft_16(&history, anchor_tok, sam_cap_m) {
                    draft_block = sam_draft;
                    sam_len = len;
                    used_sam = true;
                }
            }
            if !used_sam {
                if ddtree_active {
                    let tree = self.gpu.dflash_draft_tree(anchor_tok, pos, MAX_VERIFY_M)?;
                    mean_margin = tree.mean_margin;
                    tree_opt = Some(tree);
                } else {
                    let (toks, margin) = self.gpu.draft_block8_conf(anchor_tok, pos, last_f_rnn_idx)?;
                    draft_block[..8].copy_from_slice(&toks);
                    mean_margin = margin;
                }
            }

            let remaining = max_new_tokens.saturating_sub(out.len()) + 1;
            let tokens_left = max_new_tokens.saturating_sub(out.len());

            if let Some(tree) = tree_opt.as_ref().filter(|t| {
                if t.is_linear() || tokens_left <= 2 {
                    return false;
                }
                let max_d = t.depth[..t.node_count].iter().copied().max().unwrap_or(0) as usize;
                let max_kv_toks = (self.budget.allocated_global_kv_pages.min(8192) as usize) * 128;
                pos + max_d + 1 <= max_kv_toks
            }) {
                let verify_m = tree.node_count;
                let max_d = tree.depth[..verify_m].iter().copied().max().unwrap_or(0) as usize;
                max_written_pos = max_written_pos.max(pos + max_d + 1);
                let mut target_preds = [0u32; MAX_SAM_VERIFY_M];
                self.gpu.forward_tree(
                    tree,
                    pos,
                    adapter_slot,
                    true,
                    Some(&mut target_preds[..verify_m]),
                )?;
                verify_steps += 1;

                let (mut win_path, bonus_tok) = walk_tree_greedy_accept(
                    &tree.parent,
                    &tree.tokens,
                    &target_preds,
                    verify_m,
                );
                if win_path.len() > tokens_left {
                    win_path.truncate(tokens_left.max(1));
                }
                let accepted = win_path.len();
                accepted_ema = 0.65 * accepted_ema + 0.35 * (accepted as f64);

                self.gpu.commit_tree_state(&win_path, pos, true)?;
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
                    on_tokens(&step_toks[..step_n]);
                }
                anchor_tok = bonus_tok;
                continue;
            }

            let verify_m = if let Some(tree) = tree_opt.as_ref() {
                let tn = tree.node_count.min(MAX_SAM_VERIFY_M);
                draft_block[..tn].copy_from_slice(&tree.tokens[..tn]);
                let cap = remaining.min(tn);
                GRAPH_VERIFY_WIDTHS
                    .iter()
                    .copied()
                    .filter(|&w| w <= cap)
                    .last()
                    .unwrap_or(1)
            } else {
                let pos_probs = if !used_sam {
                    self.gpu.dflash_last_draft_confidences()
                } else {
                    None
                };
                let max_step_m = if used_sam { sam_cap_m.min(sam_len) } else { 8 };
                select_adaptive_verify_width_specdec(
                    accepted_ema,
                    used_sam,
                    mean_margin,
                    pos_probs.as_ref().map(|p| p.as_slice()),
                    remaining.min(max_step_m),
                )
            };

            max_written_pos = max_written_pos.max(pos + verify_m);
            let mut target_preds = [0u32; MAX_SAM_VERIFY_M];
            self.gpu.forward_batch(
                &draft_block[..verify_m],
                pos,
                adapter_slot,
                true,
                true,
                false,
                Some(&mut target_preds[..verify_m]),
            )?;
            verify_steps += 1;

            let mut accepted = 1usize;
            while accepted < verify_m && target_preds[accepted - 1] == draft_block[accepted] {
                accepted += 1;
            }
            let bonus_tok = target_preds[accepted - 1];
            accepted_ema = 0.65 * accepted_ema + 0.35 * (accepted as f64);

            self.gpu.commit_spec_state(accepted, pos)?;
            pos += accepted;
            last_f_rnn_idx = accepted - 1;
            total_accepted += accepted;

            let mut step_toks = [0u32; MAX_SAM_VERIFY_M];
            let mut step_n = 0usize;
            for &tok in &draft_block[1..accepted] {
                if out.len() >= max_new_tokens { break; }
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
                on_tokens(&step_toks[..step_n]);
            }
            anchor_tok = bonus_tok;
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
        self.prefix_cache.update_max_written(max_written_pos);

        Ok(StreamGenResult {
            generated_tokens: out,
            ttft_ms,
            decode_tps,
            mean_accept_len: Some(mean_accept_len),
            cached_prompt_tokens,
            hit_eos,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        gb10_verify_latency_ms, select_adaptive_verify_width, select_adaptive_verify_width_specdec,
        walk_tree_greedy_accept, RollingSuffixMatcher, MAX_VERIFY_M,
    };

    #[test]
    fn sam_prefers_longest_12_over_8_over_4_gram() {
        let mut sam = RollingSuffixMatcher::new();
        let mut history: Vec<u32> = Vec::new();
        // Pattern A (4-gram match ending with [10,11,12,13]) followed by 900..907
        history.extend_from_slice(&[1, 2, 3, 4, 10, 11, 12, 13, 900, 901, 902, 903, 904, 905, 906]);
        // Pattern B (12-gram match ending with [20..27,10,11,12,13]) followed by 700..707
        history.extend_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27, 10, 11, 12, 13, 700, 701, 702, 703, 704, 705, 706]);
        // Repeat Pattern A's 4-gram tail later so gram4 points to 900..906, while gram12 still points to 700..706!
        history.extend_from_slice(&[99, 98, 97, 96, 10, 11, 12, 13, 800, 801, 802, 803, 804, 805, 806]);
        // Now query with the 12-gram ending in [20..27, 10..13]
        history.extend_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27, 10, 11, 12, 13]);
        sam.sync_before_query(&history);
        let d = sam.match_draft(&history, 13).expect("expected 12-gram match");
        assert_eq!(d, [13, 700, 701, 702, 703, 704, 705, 706]);
    }

    #[test]
    fn sam_handles_4gram_fallback_and_no_self_match() {
        let mut sam = RollingSuffixMatcher::new();
        let mut history = vec![50, 51, 52, 53, 60, 61, 62, 63, 64, 65, 66];
        history.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 50, 51, 52, 53]);
        sam.sync_before_query(&history);
        let d = sam.match_draft(&history, 53).expect("expected 4-gram match");
        assert_eq!(d, [53, 60, 61, 62, 63, 64, 65, 66]);
    }

    #[test]
    fn sam16_returns_up_to_15_verbatim_tokens_and_falls_back_cleanly() {
        let mut sam = RollingSuffixMatcher::new();
        // Default runtime gate is 8 until integrator flips MAX_VERIFY_M to 16.
        assert_eq!(RollingSuffixMatcher::max_sam_verify_m(), MAX_VERIFY_M);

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

        // 4. 8-gram fallback: query repeats [101..108] after 10 distinct tokens -> full 15 verbatim tokens
        //    (10 distinct tokens + first 5 tokens of the repeated phrase, strictly < hlen).
        let mut sam8 = RollingSuffixMatcher::new();
        let mut h8 = vec![101, 102, 103, 104, 105, 106, 107, 108];
        let cont10: Vec<u32> = (500..510).collect();
        h8.extend_from_slice(&cont10);
        h8.extend_from_slice(&[101, 102, 103, 104, 105, 106, 107, 108]);
        sam8.sync_before_query(&h8);
        let (d16_8, m16_8) = sam8.match_draft_16(&h8, 108, 16).expect("expected 8-gram match");
        assert_eq!(m16_8, 16);
        assert_eq!(d16_8[0], 108);
        assert_eq!(&d16_8[1..11], &cont10[..]);
        assert_eq!(&d16_8[11..16], &[101, 102, 103, 104, 105]);

        // 4b. Partial continuation (< 15 tokens strictly before hlen): returns exact available length (11).
        let mut sam_part = RollingSuffixMatcher::new();
        let mut hp = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        hp.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]); // cand_end = 8, hlen = 18 -> 10 cont tokens
        sam_part.sync_before_query(&hp);
        let (d11, m11) = sam_part.match_draft_16(&hp, 8, 16).expect("expected partial 8-gram match");
        assert_eq!(m11, 11);
        assert_eq!(d11[0], 8);
        assert_eq!(&d11[1..11], &hp[8..18]);

        // 5. 4-gram fallback with 15 continuation tokens -> returns M=16.
        let mut sam4 = RollingSuffixMatcher::new();
        let mut h4 = vec![50, 51, 52, 53];
        let cont_f: Vec<u32> = (900..915).collect();
        h4.extend_from_slice(&cont_f);
        h4.extend_from_slice(&[99, 98, 97, 96, 50, 51, 52, 53]);
        sam4.sync_before_query(&h4);
        let (df, mf) = sam4.match_draft_16(&h4, 53, 16).expect("expected 4-gram fallback match");
        assert_eq!(mf, 16);
        assert_eq!(df[0], 53);
        assert_eq!(&df[1..16], &cont_f[..]);
    }

    #[test]
    fn adaptive_verify_width_maps_to_allowed_graph_set() {
        // Verify GB10 latency curve matches R14/R15 timings within +-1.5 ms.
        for &(m, expected_ms) in &[(1, 26.0), (2, 33.0), (3, 37.0), (4, 41.0), (5, 44.0), (6, 47.0), (8, 53.0)] {
            let err = (gb10_verify_latency_ms(m) - expected_ms).abs();
            assert!(err < 1.5, "M={m}: pred={} expected={expected_ms} err={err}", gb10_verify_latency_ms(m));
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

        // High-length SAM hits -> M=8 / 12 / 16 depending on remaining continuation
        assert_eq!(select_adaptive_verify_width(1.5, true, 0.0, 8), 8);
        assert_eq!(select_adaptive_verify_width(1.5, true, 0.0, 12), 12);
        assert_eq!(select_adaptive_verify_width(1.5, true, 0.0, 16), 16);

        // Remaining-token clamping snaps to cached CUDA-Graph width set (skipping 7)
        assert_eq!(select_adaptive_verify_width(6.0, false, 0.0, 7), 6);
        assert_eq!(select_adaptive_verify_width(6.0, false, 0.0, 2), 2);
        assert_eq!(select_adaptive_verify_width(6.0, true, 0.0, 15), 12);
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

        // Generating within SWA-2048 speculative-safe margin (<= PREFIX_CACHE_MAX_DELTA = 1008 past ckpt) keeps slot 1 valid.
        pc.update_max_written(372 + PREFIX_CACHE_MAX_DELTA);
        assert_eq!(pc.find_best_hit(&prompt_b, -1, Some("run-1")), Some((1, 372)));

        // Writing 1 token past PREFIX_CACHE_MAX_DELTA invalidates slot 1.
        pc.update_max_written(372 + PREFIX_CACHE_MAX_DELTA + 1);
        assert_eq!(pc.find_best_hit(&prompt_b, -1, Some("run-1")), None);
    }
}
