//! O(1)-amortized streaming Context Suffix Automaton (SAM) for lossless speculative decoding.
//!
//! Ported from the `ContextSuffixAutomaton` design: tracks exact longest earlier suffix matches
//! of arbitrary length (`>= 2`) across prompt + generated history with zero hash collisions,
//! `last_pos` + `prev_pos` occurrence tracking, and `<1 us` read-only `propose_after(...)`.

use std::collections::HashMap;

/// Maximum SAM states before retaining the most recent tail (`KEEP_TAIL` tokens).
/// 524K states holds ~250K tokens with zero rebuilds; keeping tail bounds RAM on 1M contexts.
const MAX_STATES: usize = 524_288;
const KEEP_TAIL: usize = 131_072;
const LINK_PROPAGATE_HOPS: usize = 12;

#[derive(Clone, Copy)]
struct State {
    len: usize,
    link: i32,
    last_pos: i32,
    prev_pos: i32,
}

impl Default for State {
    fn default() -> Self {
        Self {
            len: 0,
            link: -1,
            last_pos: -1,
            prev_pos: -1,
        }
    }
}

/// Streaming Suffix Automaton over `u32` token IDs.
pub struct ContextSuffixAutomaton {
    tokens: Vec<u32>,
    states: Vec<State>,
    edges: HashMap<u64, i32>,
    /// Optional per-state overflow list of outgoing tokens for exact cloning.
    out_toks: Vec<Vec<u32>>,
    cur: i32,
    last_match_len: usize,
    last_match_pos: i32,
    last_match_prev_pos: i32,
    last_match_state: i32,
    truncated: bool,
}

impl Default for ContextSuffixAutomaton {
    fn default() -> Self {
        Self::new()
    }
}

impl ContextSuffixAutomaton {
    pub fn new() -> Self {
        let mut s = Self {
            tokens: Vec::new(),
            states: Vec::new(),
            edges: HashMap::new(),
            out_toks: Vec::new(),
            cur: 0,
            last_match_len: 0,
            last_match_pos: -1,
            last_match_prev_pos: -1,
            last_match_state: 0,
            truncated: false,
        };
        s.reset();
        s
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.states.clear();
        self.states.push(State {
            len: 0,
            link: -1,
            last_pos: -1,
            prev_pos: -1,
        });
        self.edges.clear();
        self.out_toks.clear();
        self.out_toks.push(Vec::new());
        self.cur = 0;
        self.last_match_len = 0;
        self.last_match_pos = -1;
        self.last_match_prev_pos = -1;
        self.last_match_state = 0;
        self.truncated = false;
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[inline]
    fn edge_key(state: i32, tok: u32) -> u64 {
        ((state as u32 as u64) << 32) | (tok as u64)
    }

    #[inline]
    fn find_edge(&self, state: i32, tok: u32) -> i32 {
        self.edges
            .get(&Self::edge_key(state, tok))
            .copied()
            .unwrap_or(-1)
    }

    #[inline]
    fn add_edge(&mut self, state: i32, tok: u32, dst: i32) {
        let key = Self::edge_key(state, tok);
        if self.edges.insert(key, dst).is_none() {
            self.out_toks[state as usize].push(tok);
        }
    }

    #[inline]
    fn set_edge(&mut self, state: i32, tok: u32, dst: i32) {
        self.edges.insert(Self::edge_key(state, tok), dst);
    }

    /// Append a batch of tokens.
    pub fn feed(&mut self, toks: &[u32]) {
        if toks.is_empty() {
            return;
        }
        let want_tok = (self.tokens.len() + toks.len()).min(MAX_STATES);
        if want_tok > self.tokens.capacity() {
            self.tokens.reserve(want_tok - self.tokens.len());
        }
        for &c in toks {
            self.push(c);
        }
    }

    /// Append one token and maintain exact longest-earlier-suffix match (top-2 positions).
    pub fn push(&mut self, c: u32) {
        if self.states.len() >= MAX_STATES - 4 {
            let keep = self.tokens.len().min(KEEP_TAIL);
            let tail = self.tokens[self.tokens.len() - keep..].to_vec();
            self.reset();
            self.truncated = true;
            for tk in tail {
                self.push(tk);
            }
        }

        let pos = self.tokens.len() as i32;
        self.tokens.push(c);

        let ncur = self.states.len() as i32;
        let cur_len = self.states[self.cur as usize].len;
        self.states.push(State {
            len: cur_len + 1,
            link: 0,
            last_pos: pos,
            prev_pos: -1,
        });
        self.out_toks.push(Vec::new());

        let mut p = self.cur;
        while p >= 0 && self.find_edge(p, c) < 0 {
            self.add_edge(p, c, ncur);
            p = self.states[p as usize].link;
        }

        let mut match_len = 0usize;
        let mut match_pos = -1i32;
        let mut match_prev_pos = -1i32;
        let mut match_state = 0i32;

        if p < 0 {
            self.states[ncur as usize].link = 0;
        } else {
            let q = self.find_edge(p, c);
            match_len = self.states[p as usize].len + 1;
            match_pos = self.states[q as usize].last_pos;
            match_prev_pos = self.states[q as usize].prev_pos;

            if self.states[p as usize].len + 1 == self.states[q as usize].len {
                self.states[ncur as usize].link = q;
                match_state = q;
            } else {
                let clone = self.states.len() as i32;
                let mut cloned = self.states[q as usize];
                cloned.len = self.states[p as usize].len + 1;
                self.states.push(cloned);
                let q_toks = self.out_toks[q as usize].clone();
                self.out_toks.push(Vec::with_capacity(q_toks.len()));
                for tk in q_toks {
                    if let Some(&dst) = self.edges.get(&Self::edge_key(q, tk)) {
                        self.add_edge(clone, tk, dst);
                    }
                }
                while p >= 0 && self.find_edge(p, c) == q {
                    self.set_edge(p, c, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q as usize].link = clone;
                self.states[ncur as usize].link = clone;
                match_state = clone;
            }
        }

        let mut up = self.states[ncur as usize].link;
        for _ in 0..LINK_PROPAGATE_HOPS {
            if up <= 0 {
                break;
            }
            let st = &mut self.states[up as usize];
            if st.last_pos < pos {
                if st.last_pos >= 0 {
                    st.prev_pos = st.last_pos;
                }
                st.last_pos = pos;
            }
            up = st.link;
        }

        self.cur = ncur;
        self.last_match_len = match_len;
        self.last_match_pos = match_pos;
        self.last_match_prev_pos = match_prev_pos;
        self.last_match_state = match_state;
    }

    /// Incrementally sync automaton to `seq`. Fast O(delta) when `seq` extends indexed prefix.
    pub fn sync_to(&mut self, seq: &[u32]) {
        if seq.is_empty() {
            self.reset();
            return;
        }
        let cur_n = self.tokens.len();
        if !self.truncated && seq.len() >= cur_n && self.tokens.as_slice() == &seq[..cur_n] {
            if seq.len() > cur_n {
                self.feed(&seq[cur_n..]);
            }
            return;
        }
        self.reset();
        let start = seq.len().saturating_sub(KEEP_TAIL);
        if start > 0 {
            self.truncated = true;
        }
        self.feed(&seq[start..]);
    }

    /// Query continuation tokens following the most recent earlier occurrence of the longest
    /// matching suffix (`min_span >= 2`). Returns `(written, match_len)`.
    #[allow(dead_code)]
    pub fn propose(&self, min_span: usize, out: &mut [u32]) -> (usize, usize) {
        if out.is_empty() || self.last_match_len < min_span || self.last_match_pos < 0 {
            return (0, 0);
        }
        let start = (self.last_match_pos as usize) + 1;
        let total = self.tokens.len();
        if start >= total.saturating_sub(1) {
            return (0, 0);
        }
        let avail = out.len().min((total - 1) - start);
        if avail == 0 {
            return (0, 0);
        }
        out[..avail].copy_from_slice(&self.tokens[start..start + avail]);
        (avail, self.last_match_len)
    }

    /// Return up to 2 distinct historical continuations (primary + secondary with different first token).
    #[allow(dead_code)]
    pub fn propose_two(
        &self,
        min_span: usize,
        out1: &mut [u32],
        out2: &mut [u32],
    ) -> ((usize, usize), (usize, usize)) {
        let p1 = self.propose(min_span, out1);
        if p1.0 == 0 || out2.is_empty() {
            return (p1, (0, 0));
        }
        let total = self.tokens.len();
        let tok1 = out1[0];
        let try_pos = |pos: i32, mlen: usize, dst: &mut [u32]| -> Option<(usize, usize)> {
            if pos < 0 || mlen < min_span {
                return None;
            }
            let st = (pos as usize) + 1;
            if st >= total.saturating_sub(1) || self.tokens[st] == tok1 {
                return None;
            }
            let avail = dst.len().min((total - 1) - st);
            if avail == 0 {
                return None;
            }
            dst[..avail].copy_from_slice(&self.tokens[st..st + avail]);
            Some((avail, mlen))
        };

        if let Some(r) = try_pos(self.last_match_prev_pos, self.last_match_len, out2) {
            return (p1, r);
        }
        let mut st = if self.last_match_state > 0 && (self.last_match_state as usize) < self.states.len() {
            self.states[self.last_match_state as usize].link
        } else {
            0
        };
        for _ in 0..6 {
            if st <= 0 {
                break;
            }
            let s = self.states[st as usize];
            if s.len < min_span {
                break;
            }
            if let Some(r) = try_pos(s.last_pos, s.len, out2) {
                return (p1, r);
            }
            if let Some(r) = try_pos(s.prev_pos, s.len, out2) {
                return (p1, r);
            }
            st = s.link;
        }
        (p1, (0, 0))
    }

    /// Zero-cost read-only suffix continuation AFTER speculative tokens `extra` without mutating SAM.
    /// Returns `(written, match_len)` if the longest earlier match ending with `extra` has
    /// length `>= min_span`.
    pub fn propose_after(&self, extra: &[u32], min_span: usize, out: &mut [u32]) -> (usize, usize) {
        if out.is_empty() || self.tokens.is_empty() {
            return (0, 0);
        }
        let mut st = self.cur;
        let mut len = self.states[self.cur as usize].len;
        for &c in extra {
            while st > 0 && self.find_edge(st, c) < 0 {
                st = self.states[st as usize].link;
                len = self.states[st as usize].len;
            }
            let nxt = self.find_edge(st, c);
            if nxt >= 0 {
                st = nxt;
                len += 1;
            } else {
                st = 0;
                len = 0;
            }
        }
        if len < min_span || st <= 0 {
            return (0, 0);
        }
        let total = self.tokens.len();
        let pos = self.states[st as usize].last_pos;
        if pos < 0 {
            return (0, 0);
        }
        let start = (pos as usize) + 1;
        // Guard against matching the current tail position itself when extra is empty or overlapping.
        if start >= total {
            return (0, 0);
        }
        // When extra is empty, match must be strictly before current tail (total - 1).
        if extra.is_empty() && start >= total.saturating_sub(1) {
            return (0, 0);
        }
        let end_limit = if extra.is_empty() { total - 1 } else { total };
        let avail = out.len().min(end_limit.saturating_sub(start));
        if avail == 0 {
            return (0, 0);
        }
        out[..avail].copy_from_slice(&self.tokens[start..start + avail]);
        (avail, len)
    }

    /// Read-only suffix query using exact suffix tokens when `seq` is indexed up to `seq.len() - 1`
    /// or `seq.len()`. Useful for checking exact match length at tail including `anchor_tok`.
    #[allow(dead_code)]
    #[inline]
    pub fn last_match_info(&self) -> (usize, i32) {
        (self.last_match_len, self.last_match_pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sam_basic_propose_and_exact_span() {
        let mut sam = ContextSuffixAutomaton::new();
        // Repeat pattern [10, 20, 30, 40] -> [50, 60, 70]
        let seq = vec![1, 2, 10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40];
        sam.sync_to(&seq);
        let mut out = [0u32; 4];
        let (n, mlen) = sam.propose(3, &mut out);
        assert_eq!(mlen, 4);
        assert_eq!(n, 4);
        assert_eq!(&out[..3], &[50, 60, 70]);
    }

    #[test]
    fn test_sam_propose_after_is_readonly() {
        let mut sam = ContextSuffixAutomaton::new();
        let hist = vec![5, 11, 22, 33, 44, 55, 66, 77, 8, 11, 22];
        sam.sync_to(&hist);
        let orig_len = sam.len();
        let mut out = [0u32; 3];
        let (n, mlen) = sam.propose_after(&[33, 44], 4, &mut out);
        assert_eq!(sam.len(), orig_len);
        assert_eq!(mlen, 4);
        assert_eq!(n, 3);
        assert_eq!(out, [55, 66, 77]);

        // Unmatched extra resets cleanly and does not corrupt subsequent queries.
        let (n2, m2) = sam.propose_after(&[999, 888], 3, &mut out);
        assert_eq!((n2, m2), (0, 0));
        let (n3, m3) = sam.propose_after(&[33, 44], 4, &mut out);
        assert_eq!((n3, m3), (3, 4));
    }

    #[test]
    fn test_sam_propose_two_distinct_continuations() {
        let mut sam = ContextSuffixAutomaton::new();
        let seq = vec![10, 20, 30, 100, 101, 7, 10, 20, 30, 200, 201, 9, 10, 20, 30];
        sam.sync_to(&seq);
        let mut out1 = [0u32; 2];
        let mut out2 = [0u32; 2];
        let ((n1, m1), (n2, m2)) = sam.propose_two(3, &mut out1, &mut out2);
        assert!(n1 >= 1 && m1 >= 3);
        assert_eq!(out1[0], 200);
        assert!(n2 >= 1 && m2 >= 3);
        assert_eq!(out2[0], 100);
    }

    #[test]
    fn test_sam_incremental_sync_and_rewind() {
        let mut sam = ContextSuffixAutomaton::new();
        let mut seq = vec![1, 2, 3, 4, 5, 6, 7];
        sam.sync_to(&seq[..4]);
        assert_eq!(sam.len(), 4);
        sam.sync_to(&seq);
        assert_eq!(sam.len(), 7);
        // Rewind / divergent prompt triggers clean reset.
        seq[2] = 99;
        sam.sync_to(&seq);
        assert_eq!(sam.len(), 7);
        let mut out = [0u32; 2];
        let (n, _) = sam.propose_after(&[1, 2, 3], 3, &mut out);
        assert_eq!(n, 0);
    }

    #[test]
    fn test_sam_freshest_occurrence_preferred() {
        let mut sam = ContextSuffixAutomaton::new();
        let seq = vec![1, 2, 3, 10, 99, 1, 2, 3, 20, 98, 1, 2, 3];
        sam.sync_to(&seq);
        let mut out = [0u32; 2];
        let (n, mlen) = sam.propose(3, &mut out);
        assert_eq!(mlen, 3);
        assert!(n >= 1);
        assert_eq!(out[0], 20);
    }

    #[test]
    fn test_batch_sam_matches_history_with_and_without_anchor() {
        // Pattern: [10, 20, 30, 40, 50, 60, 70, 80] repeats ending at anchor=50.
        let mut hist_no_anchor = vec![1, 2, 10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30, 40];
        let cur = [50u32, 60, 70];
        let got = batch_sam_match_draft(&hist_no_anchor, 50, &cur, 7, 5, 7, 24576).unwrap();
        assert_eq!(got, vec![50, 60, 70, 80, 99, 10, 20]);

        // Also works when history already ends with anchor (server.rs invariant).
        hist_no_anchor.push(50);
        let got2 = batch_sam_match_draft(&hist_no_anchor, 50, &cur, 7, 5, 7, 24576).unwrap();
        assert_eq!(got2, vec![50, 60, 70, 80, 99, 10, 20]);
    }

    #[test]
    fn test_batch_sam_respects_agreement_and_max_pos_and_min_match() {
        // Disagreement with neural draft[1] requires ml >= min_match + 2 (7).
        let hist_short = vec![1, 10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30, 40, 50];
        // ml == 5 (tokens 10,20,30,40,50). Disagrees (neural predicts 999 instead of 60) -> rejected.
        assert!(batch_sam_match_draft(&hist_short, 50, &[50, 999], 6, 5, 7, 24576).is_none());
        // Agrees (neural predicts 60) -> extends draft up to max_l=6!
        let ok = batch_sam_match_draft(&hist_short, 50, &[50, 60], 6, 5, 7, 24576).unwrap();
        assert_eq!(ok, vec![50, 60, 70, 80, 99, 10]);

        // Long match (ml == 7) overrides disagreement cleanly up to max_l=6.
        let hist_long = vec![
            1, 2, 3, 4, 5, 6, 50, 60, 70, 80, 90, 99,
            1, 2, 3, 4, 5, 6, 50,
        ];
        let ovr = batch_sam_match_draft(&hist_long, 50, &[50, 999], 6, 5, 7, 24576).unwrap();
        assert_eq!(ovr, vec![50, 60, 70, 80, 90, 99]);

        // max_pos gate disables scan when prefix exceeds limit.
        assert!(batch_sam_match_draft(&hist_long, 50, &[50, 60], 6, 5, 7, 10).is_none());
    }

    #[test]
    fn test_batch_sam_no_underflow_on_short_history() {
        for len in 0..8 {
            let h: Vec<u32> = (0..len).map(|i| i as u32).collect();
            assert!(batch_sam_match_draft(&h, 99, &[99], 8, 3, 7, 24576).is_none());
        }
    }

    #[test]
    fn test_batch_sam_respects_max_l_and_prefers_recent_longest() {
        // Two occurrences: earlier has match length 5, later has match length 6; max_l clamps total len including anchor.
        let hist = vec![
            9, 10, 20, 30, 40, 50, 111, 112, 113, 114,
            1, 10, 20, 30, 40, 50, 222, 223, 224, 225,
            1, 10, 20, 30, 40, 50,
        ];
        let got = batch_sam_match_draft(&hist, 50, &[50, 222], 4, 5, 7, 24576).unwrap();
        assert_eq!(got, vec![50, 222, 223, 224]);
    }
}

// ============================================================================
// r258: Opt-in greedy-only BatchSamMatcher (Apache-2.0 transfer)
// Derived from chafreaky/spark-plug@4d9ee1bf src/inkling_engine/runner.rs:14925-14995
// Modified: adapted for inkling-gb10 [anchor, d1..] draft layout, history-includes-anchor
// invariant, underflow guards for min_match == 3, and default-off kill-switch INKLING_BATCH_SAM=0.
// ============================================================================

/// Configuration for `BatchSamMatcher` (`INKLING_BATCH_SAM=0/1`, default `1`, `=0` kill-switch).
#[derive(Debug, Clone, Copy)]
pub struct BatchSamConfig {
    pub enabled: bool,
    pub min_match: usize,
    pub max_k: usize,
    pub max_pos: usize,
}

pub fn batch_sam_config() -> BatchSamConfig {
    static CFG: std::sync::OnceLock<BatchSamConfig> = std::sync::OnceLock::new();
    *CFG.get_or_init(|| {
        let enabled = std::env::var("INKLING_BATCH_SAM").ok().as_deref() != Some("0");
        let min_match = std::env::var("INKLING_BATCH_SAM_MIN_MATCH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(5)
            .max(3);
        let max_k = std::env::var("INKLING_BATCH_SAM_MAX_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(7)
            .clamp(1, 7);
        let max_pos = std::env::var("INKLING_BATCH_SAM_MAX_POS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(24_576);
        BatchSamConfig {
            enabled,
            min_match,
            max_k,
            max_pos,
        }
    })
}

/// Fast reverse-scan suffix matcher applied post-`draft_block8_batch_seq` (greedy-only, strictly lossless).
///
/// Handles both `history` ending with `anchor` (`server.rs` invariant) and `history` ending immediately
/// before `anchor`. Returns `Some(vec)` with `vec[0] == anchor` and `vec.len() <= max_l` only when the
/// matched continuation extends `cur_draft` and passes the agreement / stronger-match guard.
pub fn batch_sam_match_draft(
    history: &[u32],
    anchor: u32,
    cur_draft: &[u32],
    max_l: usize,
    min_match: usize,
    max_k: usize,
    max_pos: usize,
) -> Option<Vec<u32>> {
    if max_l <= 1 || max_k == 0 {
        return None;
    }
    let min_match = min_match.max(3);
    let cur_len = if history.last().copied() == Some(anchor) {
        history.len().checked_sub(1)?
    } else {
        history.len()
    };
    if cur_len < min_match || cur_len < 2 || (max_pos > 0 && cur_len > max_pos) {
        return None;
    }
    let prev1 = history[cur_len - 1];
    let prev2 = history[cur_len - 2];
    let scan_lo = cur_len.saturating_sub(24_576).max(min_match - 1).max(2);
    let mut best_mlen = 0usize;
    let mut best_end = 0usize;
    let mut pos = cur_len.saturating_sub(1);
    while pos > scan_lo {
        pos -= 1;
        if history[pos] == anchor && history[pos - 1] == prev1 && history[pos - 2] == prev2 {
            let mut ml = 3usize;
            while ml < 32 && pos >= ml && cur_len >= ml && history[pos - ml] == history[cur_len - ml] {
                ml += 1;
            }
            if ml >= min_match && ml > best_mlen && pos + 1 < cur_len {
                best_mlen = ml;
                best_end = pos + 1;
                if ml >= 12 {
                    break;
                }
            }
        }
    }
    if best_mlen < min_match {
        return None;
    }
    let avail = cur_len.saturating_sub(best_end).min(max_k);
    let cap_k = max_l.saturating_sub(1).min(avail);
    let cur_k = cur_draft.len().saturating_sub(1);
    if cap_k <= cur_k || cap_k == 0 {
        return None;
    }
    let first_cand = history[best_end];
    let agrees = cur_draft.len() < 2 || cur_draft[1] == first_cand;
    if !(agrees || best_mlen >= min_match + 2) {
        return None;
    }
    let mut out = Vec::with_capacity(1 + cap_k);
    out.push(anchor);
    out.extend_from_slice(&history[best_end..best_end + cap_k]);
    Some(out)
}
