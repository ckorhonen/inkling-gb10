//! Online latency EMA and uncensored draft-tail calibration (`DFlashBudget` pattern, A3).
//!
//! Zero external weights, 100% lossless (only adjusts verify-width selection & DP cost curves).
//! - Live `T_v(M)` latency tracker: EMA (`alpha=0.06`) shrunk toward prior (`w0=4.0`),
//!   clamped to `[0.5x, 2.0x]` of prior, ignoring warmup/capture steps.
//! - Retroactive uncensored tail calibration (`remember`/`emitted`): when a draft is truncated
//!   to width `m < 8`, stores the unverified tail tokens and credits/debits them against actual
//!   target tokens emitted on subsequent steps so censoring does not bias future width selection.

const EMA_ALPHA: f64 = 0.06;
const LATENCY_PRIOR_WEIGHT: f64 = 4.0;
const LATENCY_CLAMP_LO: f64 = 0.5;
const LATENCY_CLAMP_HI: f64 = 2.0;

const TAIL_PRIOR_WEIGHT: f64 = 8.0;
const TAIL_CLAMP_LO: f64 = 0.6;
const TAIL_CLAMP_HI: f64 = 1.4;
const TAIL_DECAY: f64 = 0.992;

#[derive(Debug, Clone, Copy, Default)]
struct EmaSlot {
    mean: f64,
    count: f64,
}

impl EmaSlot {
    fn observe(&mut self, value: f64, prior: f64) {
        if !value.is_finite() || value <= 0.0 || !prior.is_finite() || prior <= 0.0 {
            return;
        }
        let clamped = value.clamp(prior * LATENCY_CLAMP_LO, prior * LATENCY_CLAMP_HI);
        if self.count == 0.0 {
            self.mean = clamped;
            self.count = 1.0;
        } else {
            self.mean = (1.0 - EMA_ALPHA) * self.mean + EMA_ALPHA * clamped;
            self.count = (self.count + 1.0).min(200.0);
        }
    }

    fn estimate(&self, prior: f64) -> f64 {
        if self.count == 0.0 || !self.mean.is_finite() {
            return prior;
        }
        let est = (LATENCY_PRIOR_WEIGHT * prior + self.count * self.mean)
            / (LATENCY_PRIOR_WEIGHT + self.count);
        est.clamp(prior * LATENCY_CLAMP_LO, prior * LATENCY_CLAMP_HI)
    }
}

/// Pending truncated draft tail predictions remembered at absolute token position `start_pos`.
#[derive(Debug, Clone)]
struct PendingTail {
    start_pos: usize,
    base_slot: usize,
    tokens: [u32; 7],
    probs: [f32; 7],
    len: usize,
}

/// Online budget tracker for solo speculative verify widths and uncensored tail credit.
#[derive(Debug, Clone)]
pub struct OnlineBudget {
    /// Per-width EMA for standard `GRAPH_VERIFY_WIDTHS` (max index 256).
    solo_verify: [EmaSlot; 17],
    solo_draft: EmaSlot,
    warmup_left: usize,
    /// Pending unverified truncated tail tokens for retroactive credit.
    pending_tail: Option<PendingTail>,
    /// Weighted actual matches vs expected matches across observed tail slots (per-slot 0..7).
    tail_actual: [f64; 7],
    tail_expected: [f64; 7],
}

impl Default for OnlineBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl OnlineBudget {
    pub const WIDTHS: [usize; 17] = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256];

    pub fn new() -> Self {
        Self {
            solo_verify: [EmaSlot::default(); 17],
            solo_draft: EmaSlot::default(),
            // Skip first 2 steps to avoid CUDA graph capture / cold warmup skew.
            warmup_left: 2,
            pending_tail: None,
            tail_actual: [0.0; 7],
            tail_expected: [0.0; 7],
        }
    }

    pub fn reset_tail(&mut self) {
        self.pending_tail = None;
    }

    #[inline]
    fn width_idx(m: usize) -> Option<usize> {
        Self::WIDTHS.iter().position(|&w| w == m)
    }

    /// Observe a measured solo verify wall time (ms) for width `m` and draft time (ms).
    pub fn observe_step(&mut self, m: usize, verify_ms: f64, draft_ms: Option<f64>, prior_verify_ms: f64, prior_draft_ms: f64) {
        if self.warmup_left > 0 {
            self.warmup_left -= 1;
            return;
        }
        if let Some(idx) = Self::width_idx(m) {
            self.solo_verify[idx].observe(verify_ms, prior_verify_ms);
        }
        if let Some(dm) = draft_ms {
            self.solo_draft.observe(dm, prior_draft_ms);
        }
    }

    /// Shrunk live verify latency estimate for width `m`.
    pub fn verify_ms(&self, m: usize, prior_ms: f64) -> f64 {
        if let Some(idx) = Self::width_idx(m) {
            self.solo_verify[idx].estimate(prior_ms)
        } else {
            prior_ms
        }
    }

    /// Shrunk live draft latency estimate.
    pub fn draft_ms(&self, prior_ms: f64) -> f64 {
        self.solo_draft.estimate(prior_ms)
    }

    /// Remember truncated draft tokens `[verify_m..avail_len)` starting at `pos + verify_m`
    /// so subsequent verified steps can give retroactive uncensored credit/debit.
    pub fn remember_truncated_tail(
        &mut self,
        pos_base: usize,
        verify_m: usize,
        draft8: &[u32; 8],
        slot_probs: &[f32],
    ) {
        if verify_m >= 8 || verify_m == 0 {
            self.pending_tail = None;
            return;
        }
        let avail = 8 - verify_m;
        let mut tokens = [0u32; 7];
        let mut probs = [0.0f32; 7];
        for i in 0..avail {
            let draft_idx = verify_m + i;
            tokens[i] = draft8[draft_idx];
            probs[i] = slot_probs
                .get(draft_idx - 1)
                .copied()
                .filter(|p| p.is_finite())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
        }
        self.pending_tail = Some(PendingTail {
            start_pos: pos_base + verify_m,
            base_slot: verify_m - 1,
            tokens,
            probs,
            len: avail,
        });
    }

    /// Score any remembered truncated tail tokens against the exact emitted target token `tok`
    /// at absolute position `abs_pos`. Stops scoring the tail once a mismatch is observed (prefix semantics).
    pub fn observe_emitted(&mut self, abs_pos: usize, tok: u32) {
        let Some(mut tail) = self.pending_tail.take() else {
            return;
        };
        if abs_pos < tail.start_pos {
            self.pending_tail = Some(tail);
            return;
        }
        let offset = abs_pos - tail.start_pos;
        if offset >= tail.len {
            return;
        }
        let p = tail.probs[offset] as f64;
        let hit = if tail.tokens[offset] == tok { 1.0 } else { 0.0 };
        // Decay older observations smoothly so regime shifts (e.g. Code -> Prose) adapt quickly.
        for s in 0..7 {
            self.tail_actual[s] *= TAIL_DECAY;
            self.tail_expected[s] *= TAIL_DECAY;
        }
        let slot = (tail.base_slot + offset).min(6);
        self.tail_actual[slot] += hit;
        self.tail_expected[slot] += p;
        // Continue tracking only if this token matched (exact prefix survival).
        if hit > 0.5 && offset + 1 < tail.len {
            let adv = offset + 1;
            tail.start_pos = abs_pos + 1;
            tail.base_slot += adv;
            tail.tokens.copy_within(adv..tail.len, 0);
            tail.probs.copy_within(adv..tail.len, 0);
            tail.len -= adv;
            self.pending_tail = Some(tail);
        }
    }

    /// Calibration multiplier for slot `k` (`0..7`) shrunk toward `1.0` with strength `TAIL_PRIOR_WEIGHT`.
    #[inline]
    pub fn tail_scale(&self, slot: usize) -> f64 {
        let s = slot.min(6);
        let num = TAIL_PRIOR_WEIGHT + self.tail_actual[s];
        let den = TAIL_PRIOR_WEIGHT + self.tail_expected[s];
        (num / den).clamp(TAIL_CLAMP_LO, TAIL_CLAMP_HI)
    }
}

/// Online live `T_v(t_total, max_l_gt4)` tracker for multi-seq DP (`allocate_ms_spec_lengths`).
/// Groups `t_total` into fine buckets across `17..=32` so marginal row cost cannot collapse inside a wide bin.
#[derive(Debug, Clone)]
pub struct MultiSeqLatencyTracker {
    buckets: [[EmaSlot; 2]; 15],
    warmup_left: usize,
}

impl Default for MultiSeqLatencyTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl MultiSeqLatencyTracker {
    pub fn new() -> Self {
        Self {
            buckets: [[EmaSlot::default(); 2]; 15],
            warmup_left: 2,
        }
    }

    #[inline]
    fn bucket_idx(t_total: usize) -> usize {
        match t_total {
            0..=1 => 0,
            2..=4 => 1,
            5..=6 => 2,
            7..=8 => 3,
            9..=12 => 4,
            13..=16 => 5,
            17..=20 => 6,
            21..=22 => 7,
            23..=24 => 8,
            25..=26 => 9,
            27..=28 => 10,
            29..=30 => 11,
            31..=32 => 12,
            33..=48 => 13,
            _ => 14,
        }
    }

    pub fn observe(&mut self, t_total: usize, max_l_gt4: bool, observed_ms: f64, prior_ms: f64) {
        if self.warmup_left > 0 {
            self.warmup_left -= 1;
            return;
        }
        let b = Self::bucket_idx(t_total);
        let g = usize::from(max_l_gt4);
        self.buckets[b][g].observe(observed_ms, prior_ms);
    }

    pub fn estimate(&self, t_total: usize, max_l_gt4: bool, prior_ms: f64) -> f64 {
        let b = Self::bucket_idx(t_total);
        let g = usize::from(max_l_gt4);
        self.buckets[b][g].estimate(prior_ms)
    }
}

/// Read-once env toggle for `A3` (`INKLING_ONLINE_BUDGET=1`).
#[inline]
pub fn online_budget_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("INKLING_ONLINE_BUDGET")
            .ok()
            .as_deref()
            == Some("1")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ema_warmup_shrinkage_and_clamp() {
        let mut b = OnlineBudget::new();
        // First 2 steps ignored (warmup/capture).
        b.observe_step(4, 120.0, Some(20.0), 35.5, 2.44);
        b.observe_step(4, 120.0, Some(20.0), 35.5, 2.44);
        assert!((b.verify_ms(4, 35.5) - 35.5).abs() < 1e-9);
        assert!((b.draft_ms(2.44) - 2.44).abs() < 1e-9);

        // Outlier clamped to 2.0x prior (71.0), shrunk with w0=4.0 toward 35.5.
        b.observe_step(4, 500.0, Some(50.0), 35.5, 2.44);
        let est = b.verify_ms(4, 35.5);
        let expected = (4.0 * 35.5 + 1.0 * 71.0) / 5.0;
        assert!((est - expected).abs() < 1e-6);

        // Lower bound clamped to 0.5x prior.
        let mut b2 = OnlineBudget::new();
        b2.observe_step(4, 1.0, None, 35.5, 2.44);
        b2.observe_step(4, 1.0, None, 35.5, 2.44);
        for _ in 0..50 {
            b2.observe_step(4, 1.0, None, 35.5, 2.44);
        }
        assert!(b2.verify_ms(4, 35.5) >= 35.5 * 0.5 - 1e-6);
    }

    #[test]
    fn test_uncensored_tail_credit_exact_prefix() {
        let mut b = OnlineBudget::new();
        let draft8 = [10, 20, 30, 40, 50, 60, 70, 80];
        let probs = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3];
        // Truncated to verify_m=3 -> tail predicts slot 2 (pos 103=40, p=0.7), slot 3 (pos 104=50, p=0.6), ...
        b.remember_truncated_tail(100, 3, &draft8, &probs);
        b.observe_emitted(103, 40); // hit slot 2!
        b.observe_emitted(104, 999); // miss slot 3 -> stops tracking tail
        b.observe_emitted(105, 60); // must NOT be scored after prior miss
        assert!(b.tail_scale(2) > 1.0); // hit > 0.7
        assert!(b.tail_scale(3) < 1.0); // miss < 0.6
        assert!((b.tail_scale(4) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_multiseq_latency_tracker() {
        let mut t = MultiSeqLatencyTracker::new();
        t.observe(12, false, 99.0, 47.5);
        t.observe(12, false, 99.0, 47.5);
        assert!((t.estimate(12, false, 47.5) - 47.5).abs() < 1e-9);
        for _ in 0..10 {
            t.observe(12, false, 55.0, 47.5);
        }
        let est = t.estimate(12, false, 47.5);
        assert!(est > 47.5 && est < 55.0);
        // Distinct gt4 bucket remains untouched at prior.
        assert!((t.estimate(12, true, 49.0) - 49.0).abs() < 1e-9);
    }
}
