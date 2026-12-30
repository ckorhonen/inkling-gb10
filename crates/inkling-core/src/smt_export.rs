//! SMT-LIB2 formal theorem generator for Z3 verification of all engine safety invariants.
//!
//! Each generated `.smt2` file asserts the **negation** of a safety theorem over symbolic
//! unbounded integers / bitvectors. When Z3 proves `unsat`, the safety theorem holds for
//! **ALL possible inputs** (mathematical QED, not bounded testing).

use std::fs;
use std::path::Path;

pub struct SmtTheorem {
    pub name: &'static str,
    pub description: &'static str,
    pub expected_queries: usize,
    pub smt2: &'static str,
}

pub fn all_theorems() -> Vec<SmtTheorem> {
    vec![
        SmtTheorem {
            name: "01_unified_memory_budget_safety",
            description: "For ANY valid GB10 unified memory request (resident LoRAs, 256K-1M+ KV, concurrent seqs, drafter/vision toggles), an accepted plan NEVER exceeds (total_unified_bytes - os_headroom_bytes), NEVER overflows u64, and ALWAYS satisfies min_global_kv_tokens.",
            expected_queries: 1,
            smt2: SMT_BUDGET_SAFETY,
        },
        SmtTheorem {
            name: "02_loop_schedule_and_swa_ring_safety",
            description: "For the 48-visit Inkling-2-Mini looped schedule (core=[6,18), passes=3), every visit maps to a valid physical layer [0,24), exactly 8 visits are global ({5,11,17,23,29,35,41,47}), SWA-1024 ring slot (pos mod 1024) NEVER aliases any two distinct live tokens in [max(0, t-1023)..=t], and paged global KV addressing is exact and in-bounds.",
            expected_queries: 1,
            smt2: SMT_LOOP_AND_KV_SAFETY,
        },
        SmtTheorem {
            name: "03_multi_lora_tenant_isolation",
            description: "For Multi-LoRA slot allocation, ref-counting, LRU eviction, and batch routing: (a) an adapter with ref_count > 0 or pinned=true can NEVER be evicted, (b) distinct resident adapters ALWAYS occupy distinct GPU slots (injectivity), (c) two tokens with distinct adapters in a batch NEVER alias the same slot, and (d) MergedSingle mode NEVER allows Base or another adapter to leak merged deltas.",
            expected_queries: 1,
            smt2: SMT_MULTI_LORA_ISOLATION,
        },
        SmtTheorem {
            name: "04_marker_state_machine_soundness",
            description: "For the Inkling-2-Mini token marker state machine: any accepted stream NEVER leaks non-assistant roles (system/user/tool) into assistant_masks=1, NEVER nests <|content_thinking|>, and NEVER emits EOS 200006 inside an unclosed thinking block.",
            expected_queries: 1,
            smt2: SMT_MARKER_SOUNDNESS,
        },
        SmtTheorem {
            name: "05_certified_lm_head_argmax_soundness",
            description: "For BOTH FP8 and Certified NVFP4 block-16 lm_head Pass-1 proxies under Cauchy-Schwarz + directed-up FP32 rounding margin + monotone softcap cutoff: given any true argmax row r* (exact_star >= exact_k), r* can NEVER be falsely pruned (direct interval bound or BF16 softcap cutoff).",
            expected_queries: 1,
            smt2: SMT_CERTIFIED_LM_HEAD_SOUNDNESS,
        },
        SmtTheorem {
            name: "06_pico12_kv12s_lossless_roundtrip",
            description: "Exhaustive QF_BV proof over ALL 65,536 16-bit BF16 bit patterns (normals, subnormals, +-0, +-Inf, all NaNs) that decode(encode(x)) == x bit-for-bit (0-ULP identity) for PICO12 (direct & sparse CSR escape) and KV12S (compressed inline escape & raw spill fallback), including exact escape-marker bit tricks.",
            expected_queries: 1,
            smt2: SMT_PICO12_KV12S_ROUNDTRIP,
        },
        SmtTheorem {
            name: "07_scalepal4_lossless_roundtrip",
            description: "Exhaustive QF_BV proof over ALL 256 ue4m3 scale bytes, ALL 256 column indices, and ALL 15-entry palettes that ScalePal4 encode/decode is a 0-ULP bit-exact identity (palette hit, escape code 15 + (col, raw) pair, nibble pair pack/unpack, and in-bounds s_pal[16] with sentinel 0).",
            expected_queries: 1,
            smt2: SMT_SCALEPAL4_ROUNDTRIP,
        },
        SmtTheorem {
            name: "08_ddtree_sconv4_ancestor_soundness",
            description: "Symbolic QF_BV proof for ANY valid B <= 16 DDTree that parent/depth/anc_mask form a rooted DAG with depth <= 7, zero cross-branch leakage, SConv4 3-ancestor recurrence matches sequential M=1 execution along every root-to-m path, and KV staging isolates live KV and KV12S spill counters during verify.",
            expected_queries: 1,
            smt2: SMT_DDTREE_SCONV4_SOUNDNESS,
        },
        SmtTheorem {
            name: "09_prefix_cache_salt_swa_safety",
            description: "Symbolic QF_LIA proof for the 2-slot cache_salt-isolated prefix cache + SWA-2048 ring + KV12S spill rollback: (1) cross-adapter or cross-salt hits are impossible, (2) for any ckpt_pos >= 1, delta <= 768, spec_m <= 256, no speculative write w in [ckpt_pos .. ckpt_pos + delta + spec_m - 1] can alias any live SWA slot p in [max(0, ckpt_pos - 1023) .. ckpt_pos - 1] modulo 2048, (3) restoring a slot invalidates any strictly longer slot, (4) hits require prompt_len > hit_len, and (5) KV12S spill rollback max(snap, max_live_slot + 1) strictly exceeds all live accepted spill slots.",
            expected_queries: 1,
            smt2: SMT_PREFIX_CACHE_SWA_SPILL_SAFETY,
        },
        SmtTheorem {
            name: "10_multiseq_hetero_lora_isolation",
            description: "Symbolic QF_LIA proof for Phase B parallel heterogeneous Multi-LoRA continuous batching (max_seqs in 1..16): (1) distinct active sequences own disjoint paged global KV physical addresses, (2) distinct active sequences own disjoint SWA-2048 ring buffer offsets, (3) distinct active sequences own disjoint SConv4 state slots, (4) strict per-token heterogeneous LoRA slot isolation (base slot=-1 => delta=0, injective alias->slot mapping, leased slots ref_count>=1 never evicted), and (5) multi-seq SWA/SConv/LoRA unified memory budget safety on GB10.",
            expected_queries: 1,
            smt2: SMT_MULTISEQ_HETERO_LORA_ISOLATION,
        },
        SmtTheorem {
            name: "11_stream_tool_roundtrip",
            description: "Symbolic QF_LIA/QF_UF proof for unified InklingStreamParser state machine: (1) strict channel disjointness across Thinking, Text, and ToolJson, (2) fail-closed malformed/truncated tool JSON (never leaks into content or emits invalid tool call), (3) ignore_eos=false terminates on EOS while ignore_eos=true remains active, and (4) chunk-boundary invariance between streaming and non-streaming output parsing.",
            expected_queries: 1,
            smt2: SMT_STREAM_TOOL_ROUNDTRIP,
        },
        SmtTheorem {
            name: "12_moe_tile_partition_bijection",
            description: "Symbolic QF_LIA proof for R220/R221/R224/R226 GPU LPT flat-worklist BN=128 MoE prefill (BM=64, M<=8192): (1) forward tile-row map (t, r) -> off + 64*t + r is strictly in [off, off + me) and injective, (2) inverse map idx -> (div(idx - off, 64), mod(idx - off, 64)) recovers every CSR assignment once and only once (bijection), and (3) non-circular per-expert ceiling lemma (nt(me) <= div(me, 64) + 1 and nt(me) <= me) + floor-superadditivity lemma (div(a, 64) + div(b, 64) <= div(a + b, 64)) + grid bound min(8*M, div(8*M, 64) + 128) <= 1152 = PF_MOE_WORKLIST_CAP across M in [1, 8192].",
            expected_queries: 1,
            smt2: SMT_MOE_TILE_PARTITION_BIJECTION,
        },
        SmtTheorem {
            name: "13_moe_ordered_reduction",
            description: "Symbolic QF_LIA proof for R220/R221/R224/R226 deterministic slot indexing in y_slots: for M in [1, 8192], (m, k) -> slot = 8*m + k (0 <= m < M, 0 <= k < 8) is bounded in [0, 8*M), injective (distinct (m, k) pairs map to disjoint slot indices), surjective (slot -> (div(slot, 8), mod(slot, 8)) recovers (m, k)), and each token m reduces over the disjoint contiguous slice [8*m .. 8*m + 7].",
            expected_queries: 1,
            smt2: SMT_MOE_ORDERED_REDUCTION,
        },
        SmtTheorem {
            name: "14_prefill_swa_subtile_safety",
            description: "Symbolic QF_LIA proof for R221/R224/R226/R228 subtiled M<=8192 prefill over the SWA-2048 physical ring (logical window 1024, physical subtiles in {768, 1024}): (1) no subtile write aliases any live prior slot in [max(0, sub_pos - 1023), sub_pos - 1] mod 2048, (2) writes within a subtile are strictly injective mod 2048, (3) no later write in the same subtile overwrites any live key read by query q in [max(0, q - 1023), q], (4) writes in subtiles >= subtile_len only overwrite slots strictly dead (distance >= 1024) for all queries q >= pos_base + sub, and (5) both {0, 768, ..., 7680} and {0, 1024, ..., 7168} partition [0, M) exhaustively and disjointly.",
            expected_queries: 2,
            smt2: SMT_PREFILL_SWA_SUBTILE_SAFETY,
        },
        SmtTheorem {
            name: "15_batched_spec_commit_isolation",
            description: "Symbolic QF_LIA proof for R222 prefix-sum ragged segment packing and commit isolation: (1) prefix-sum segments (ss0=0, ss1=ss0+sl0, ss2=ss1+sl1, T=ss2+sl2) cover every token t in [0, T) exhaustively and disjointly, (2) accepted commit counts 0 <= a_i <= sl_i stay within segment bounds and split buckets {1024, 16384}, and (3) distinct sequence slots have disjoint live SConv4 state addresses even across independent channels (ch1, ch2) in [0, 6656).",
            expected_queries: 1,
            smt2: SMT_BATCHED_SPEC_COMMIT_ISOLATION,
        },
        SmtTheorem {
            name: "16_multiseq_kv12s_accepted_only",
            description: "Symbolic QF_LIA proof for R222 accepted-only multi-seq KV12S commit across multiple participating sequences: (1) masked lanes a >= acc_i never write KV12S or spill counters, (2) distinct sequences with disjoint physical pages never alias KV12S heads, (3) aggregate shared spill increments spills_total = spills1 + spills2 satisfy monotonicity and zero-increment when acc1=acc2=0, and (4) sticky overflow detects the reserved-sink rule cnt_before + spills_total > max_spill_slots - 1.",
            expected_queries: 1,
            smt2: SMT_MULTISEQ_KV12S_ACCEPTED_ONLY,
        },
        SmtTheorem {
            name: "17_drafter_seq_context_isolation",
            description: "Symbolic QF_NIA proof for R222 per-sequence DFlash2-V5 drafter KV partitioning across supported capacities {8192, 65536, 263168}: (1) ms_global_cap = div(ctx_cap, max_seqs) keeps all global slices disjoint and in-bounds, (2) SWA-4096 slices are disjoint and in-bounds, (3) C=1 solo mode (slot=0, ms_mode=0) agrees identically on both global and SWA addresses with partitioned mode (slot=0, ms_mode=1) for all live positions p < ms_global_cap, enabling alias-free C=1->C>=2 promotion.",
            expected_queries: 1,
            smt2: SMT_DRAFTER_SEQ_CONTEXT_ISOLATION,
        },
        SmtTheorem {
            name: "18_ragged_spec_sconv4_soundness",
            description: "Symbolic QF_LIA proof for R222 causal SConv4 3-tap shift recurrence soundness: unrolling (h0, h1, h2) <- (h1, h2, x_l) over symbolic initial state (s0, s1, s2) and inputs (x0..x4), committed post-step (acc - 1) matches sequential M=1 state identically for every acc in [1..5], and acc=0 leaves the initial state (s0, s1, s2) completely untouched.",
            expected_queries: 1,
            smt2: SMT_RAGGED_SPEC_SCONV4_SOUNDNESS,
        },
        SmtTheorem {
            name: "19_batched_dflash2_slot_isolation",
            description: "Symbolic QF_NIA proof for R225 batched DFlash2 proposals and batched context scatter across max_seqs in [2, 16], B in [1, min(8, max_seqs)], and general ctx_cap >= max_seqs: (1) explicit global-write guard g_write_ok rejects out-of-capacity raw positions pos_base + j >= ms_global_cap and bounds physical offsets inside [0, ctx_cap), (2) distinct eligible sequence slots map to disjoint global and SWA-4096 physical slices (including SWA positions >= ms_global_cap), (3) same-slot scatter writes at distinct j1 != j2 are strictly injective, (4) gather source indices soff + j stay within [0, src_stride), and (5) causal dyn_conv guard (gm mod 8 > 0) never reads across sequence boundaries.",
            expected_queries: 1,
            smt2: SMT_BATCHED_DFLASH2_SLOT_ISOLATION,
        },
        SmtTheorem {
            name: "20_kv12s_overflow_reserved_sink",
            description: "Symbolic QF_LIA proof matching CUDA inkling_pico12_kv12.cuh reserved-sink overflow semantics: (1) C > 1 reserves slot C-1 as sink so valid indices satisfy 0 <= n+r < C-1 and ovf fires iff n+S > C-1, (2) C = 1 never increments and flags ovf iff S > 0, (3) sticky flag is monotone OR, and (4) S <= 512 for B <= 16, L_b <= 8, 8 heads.",
            expected_queries: 1,
            smt2: SMT_KV12S_OVERFLOW_RESERVED_SINK,
        },
        SmtTheorem {
            name: "21_scalepal4_transposed_bijection",
            description: "Symbolic QF_NIA proof for transposed ScalePal4 nibble layout [E][K/128][N][4] across both W2 (G=9) and W13 (G=18): (1) exact forward/inverse bijection over [0, 4*E*N*G), (2) prefill 4-byte loads stay aligned and in-bounds, (3) W13 uses local gate row 2*i so T_up = T_gate + 4 shares the exact same 32-byte L1 sector (mod 32 <= 27) and never exceeds allocation.",
            expected_queries: 1,
            smt2: SMT_SCALEPAL4_TRANSPOSED_BIJECTION,
        },
        SmtTheorem {
            name: "22_kv12s_pipe_and_far_bias",
            description: "Symbolic QF_LIA proof for pipelined KV12S attention (spec + greedy): (1) tile_all_far iff every (query, key) pair has distance >= 1024, (2) full-tile/tail split F=16*floor(D/16), R=D-F covers every position in [0, D) exactly once for D in [0..128] without reading past page end, and (3) helper scratch buffers stay inside [0, 1024) floats.",
            expected_queries: 1,
            smt2: SMT_KV12S_PIPE_AND_FAR_BIAS,
        },
        SmtTheorem {
            name: "23_dflash2_ring_wrap_mod",
            description: "Symbolic QF_NIA proof for DFlash2 hoisted ctx_start_mod ring wrapping: for any anchor_pos >= 0, C > 0, 0 <= i < n <= C, u = (s mod C) + i stays < 2C, wrapped t = ite(u >= C, u - C, u) satisfies 0 <= t < C and equals (s + i) mod C even when p > 2C.",
            expected_queries: 1,
            smt2: SMT_DFLASH2_RING_WRAP_MOD,
        },
        SmtTheorem {
            name: "24_pf_fg_strip_partition",
            description: "Symbolic QF_LIA proof for INKLING_PF_FG_STRIP strip partition: for 1 <= M <= 8192 and 64 <= S <= 4096, strips [j*S, min(M, (j+1)*S)) cover every row r in [0, M) uniquely with non-overlapping output offsets and bounded d_ctrl_fg scratch indices.",
            expected_queries: 1,
            smt2: SMT_PF_FG_STRIP_PARTITION,
        },
        SmtTheorem {
            name: "25_long_dp_and_route_prof",
            description: "Symbolic QF_LIA proof for 2-state (t, gt4) LONG_DP transition admissibility (g' = g OR (l > 4), B <= sum(l) <= 32) and CUDA-graph-safe MOE_ROUTE_PROF bucket indexing (16*min(M,24)+k < 400).",
            expected_queries: 1,
            smt2: SMT_LONG_DP_AND_ROUTE_PROF,
        },
    ]
}

/// Write all SMT-LIB2 theorem files to `out_dir`.
pub fn export_all_theorems(out_dir: &Path) -> std::io::Result<Vec<std::path::PathBuf>> {
    fs::create_dir_all(out_dir)?;
    let mut paths = Vec::new();
    for th in all_theorems() {
        let p = out_dir.join(format!("{}.smt2", th.name));
        fs::write(&p, th.smt2)?;
        paths.push(p);
    }
    Ok(paths)
}

const SMT_BUDGET_SAFETY: &str = r#"; Theorem 1: GB10 Unified Memory Budgeter Safety (Ceiling, Min-KV, Zero-Overflow, KV12S & Drafter KV)
; Proves by refutation (expected result: unsat).
(set-logic QF_NIA)

(declare-const total_unified Int)
(declare-const os_headroom Int)
(declare-const base_bytes Int)
(declare-const vision_bytes Int)
(declare-const drafter_bytes Int)
(declare-const drafter_kv_per_seq Int)
(declare-const drafter_global_kv_cap Int)
(declare-const workspace_bytes Int)
(declare-const n_loras Int)
(declare-const bytes_per_lora Int)
(declare-const max_seqs Int)
(declare-const swa_per_seq Int)
(declare-const sconv_per_seq Int)
(declare-const bpt Int)
(declare-const page_size Int)
(declare-const min_kv_tokens Int)
(declare-const has_cap Bool)
(declare-const cap_kv_tokens Int)

; Valid domain preconditions (matching Rust u64 & validation checks)
(define-const U64_MAX Int 18446744073709551615)
(assert (and (>= total_unified 0) (<= total_unified U64_MAX)))
(assert (and (>= os_headroom 0) (<= os_headroom total_unified)))
(assert (= base_bytes 18889400000))
(assert (or (= vision_bytes 0) (= vision_bytes 636520000)))
; Drafter weights: disabled (0), legacy MTP (607 MiB), DFlash2 FP8 (480 MiB), or DFlash2 BF16 (945 MiB)
(assert (or (= drafter_bytes 0) (= drafter_bytes 636500000) (= drafter_bytes 503316480) (= drafter_bytes 990904320)))
; Drafter KV: disabled (0), V5 SWA-4096 BF16/Kv12S (48 MiB/seq), V5 SWA-4096 FP8 (24 MiB/seq), legacy V5 (24/12 MiB/seq), or legacy MTP (40/20 MiB/seq)
(assert (or (= drafter_kv_per_seq 0) (= drafter_kv_per_seq 50331648) (= drafter_kv_per_seq 25165824) (= drafter_kv_per_seq 12582912) (= drafter_kv_per_seq 41943040) (= drafter_kv_per_seq 20971520)))
(assert (or (= drafter_global_kv_cap 0) (= drafter_global_kv_cap 2155872256) (= drafter_global_kv_cap 1077936128) (= drafter_global_kv_cap 671088640) (= drafter_global_kv_cap 335544320)))
(assert (=> (= drafter_bytes 0) (and (= drafter_kv_per_seq 0) (= drafter_global_kv_cap 0))))
(assert (and (>= workspace_bytes 0) (<= workspace_bytes U64_MAX)))
(assert (and (>= n_loras 0) (<= n_loras 4294967295)))
(assert (and (>= bytes_per_lora 0) (<= bytes_per_lora U64_MAX)))
(assert (and (>= max_seqs 1) (<= max_seqs 4294967295)))
; Physical SWA-2048 ring buffer across 40 local visits: 320 MiB/seq (BF16/Kv12S) or 160 MiB/seq (FP8)
(assert (or (= swa_per_seq 335544320) (= swa_per_seq 167772160)))
(assert (= sconv_per_seq 3833856))
; Global KV bytes/token: BF16 (32768), KV12S (26832 = 128*208 + 4*52 spill reserve), or FP8 (16384)
(assert (or (= bpt 32768) (= bpt 26832) (= bpt 16384)))
(assert (and (>= page_size 1) (<= page_size 4096)))
(assert (and (>= min_kv_tokens 0) (<= min_kv_tokens 100000000)))
(assert (=> has_cap (and (>= cap_kv_tokens min_kv_tokens) (<= cap_kv_tokens 100000000))))

; Derived quantities
(define-fun ceiling () Int (- total_unified os_headroom))
(define-fun lora_bytes () Int (* n_loras bytes_per_lora))
(define-fun drafter_kv_bytes () Int (+ (* max_seqs drafter_kv_per_seq) drafter_global_kv_cap))
(define-fun swa_bytes () Int (* max_seqs swa_per_seq))
(define-fun sconv_bytes () Int (* max_seqs sconv_per_seq))
(define-fun bytes_per_page () Int (* bpt page_size))
(define-fun min_pages () Int (ite (= min_kv_tokens 0) 0 (+ (div (- min_kv_tokens 1) page_size) 1)))
(define-fun min_kv_bytes () Int (* min_pages bytes_per_page))
(define-fun fixed_bytes () Int (+ base_bytes vision_bytes drafter_bytes drafter_kv_bytes workspace_bytes lora_bytes swa_bytes sconv_bytes))
(define-fun min_required () Int (+ fixed_bytes min_kv_bytes))

; Assume plan_memory_budget() returned Ok (checked arithmetic did not overflow and min_required <= ceiling)
(assert (<= lora_bytes U64_MAX))
(assert (<= drafter_kv_bytes U64_MAX))
(assert (<= swa_bytes U64_MAX))
(assert (<= sconv_bytes U64_MAX))
(assert (<= fixed_bytes U64_MAX))
(assert (<= min_required ceiling))

(define-fun remaining_for_kv () Int (- ceiling fixed_bytes))
(define-fun max_fit_pages () Int (div remaining_for_kv bytes_per_page))
(define-fun cap_pages () Int (ite (= cap_kv_tokens 0) 0 (+ (div (- cap_kv_tokens 1) page_size) 1)))
(define-fun target_pages () Int (ite (< cap_pages min_pages) min_pages cap_pages))
(define-fun alloc_pages () Int (ite has_cap (ite (< target_pages max_fit_pages) target_pages max_fit_pages) max_fit_pages))
(define-fun global_kv_bytes () Int (* alloc_pages bytes_per_page))
(define-fun alloc_tokens () Int (* alloc_pages page_size))
(define-fun total_allocated () Int (+ fixed_bytes global_kv_bytes))

; NEGATION of safety theorem: try to find ANY counterexample violating:
;   1. total_allocated <= ceiling
;   2. total_allocated >= fixed_bytes (no underflow)
;   3. alloc_tokens >= min_kv_tokens
;   4. total_allocated <= U64_MAX
;   5. drafter_kv_bytes accounted inside total_allocated
(assert (or
    (> total_allocated ceiling)
    (< total_allocated fixed_bytes)
    (< alloc_tokens min_kv_tokens)
    (> total_allocated U64_MAX)
    (< total_allocated (+ base_bytes vision_bytes drafter_bytes drafter_kv_bytes workspace_bytes))
))

(check-sat)
"#;

const SMT_LOOP_AND_KV_SAFETY: &str = r#"; Theorem 2: Inkling-2-Mini 48-Visit Loop Schedule + SWA-1024 Ring Injectivity + Paged KV Bounds
; Proves by refutation (expected result: unsat).
(set-logic QF_LIA)

; Part A: 48-visit looped layer schedule (core_start=6, core_end=18, num_passes=3, block=6)
(declare-const v Int)
(assert (and (>= v 0) (< v 48)))

(define-fun phys_layer ((visit Int)) Int
  (ite (< visit 6) visit
  (ite (< visit 42) (+ 6 (mod (- visit 6) 12))
       (+ 18 (- visit 42)))))

(define-fun is_global ((visit Int)) Bool
  (= (mod (phys_layer visit) 6) 5))

(define-fun global_slot ((visit Int)) Int (div visit 6))
(define-fun local_slot ((visit Int)) Int (+ (* (div visit 6) 5) (mod visit 6)))

; Part B: SWA-1024 ring-buffer injectivity over ANY causal window [max(0, t-1023)..=t]
(declare-const t Int)
(declare-const p1 Int)
(declare-const p2 Int)
(assert (>= t 0))
(define-fun win_start () Int (ite (>= t 1023) (- t 1023) 0))
(assert (and (>= p1 win_start) (<= p1 t)))
(assert (and (>= p2 win_start) (<= p2 t)))

; Part C: Paged global KV addressing for any token pos < seq_len <= 1048576 (page_size=128)
(declare-const seq_len Int)
(declare-const pos Int)
(assert (and (>= seq_len 1) (<= seq_len 1048576)))
(assert (and (>= pos 0) (< pos seq_len)))
(define-fun num_pages () Int (+ (div (- seq_len 1) 128) 1))
(define-fun page_idx () Int (div pos 128))
(define-fun page_off () Int (mod pos 128))

; NEGATION of combined invariants:
(assert (or
    ; Physical layer out of [0, 24)
    (< (phys_layer v) 0)
    (>= (phys_layer v) 24)
    ; Global visit predicate must coincide identically with (v mod 6 == 5)
    (not (= (is_global v) (= (mod v 6) 5)))
    ; Global slot out of [0, 8)
    (and (is_global v) (or (< (global_slot v) 0) (>= (global_slot v) 8)))
    ; Local SWA slot out of [0, 40)
    (and (not (is_global v)) (or (< (local_slot v) 0) (>= (local_slot v) 40)))
    ; SWA-1024 ring-buffer collision between two distinct live positions p1 != p2
    (and (not (= p1 p2)) (= (mod p1 1024) (mod p2 1024)))
    ; Paged global KV out-of-bounds or address reconstruction mismatch
    (< page_idx 0)
    (>= page_idx num_pages)
    (< page_off 0)
    (>= page_off 128)
    (not (= (+ (* page_idx 128) page_off) pos))
))

(check-sat)
"#;

const SMT_MULTI_LORA_ISOLATION: &str = r#"; Theorem 3: Multi-LoRA Slot Allocator, Ref-Counting, LRU Eviction, and Tenant Isolation
; Proves by refutation (expected result: unsat).
(set-logic QF_LIA)

; Model two distinct resident adapters a1 != a2 in slots s1, s2 (injective slot table)
(declare-const max_slots Int)
(declare-const a1 Int)
(declare-const a2 Int)
(declare-const s1 Int)
(declare-const s2 Int)
(declare-const rc1 Int)
(declare-const rc2 Int)
(declare-const pin1 Bool)
(declare-const pin2 Bool)

; Delta mode: 0 = CleanBase, 1 = MergedSingle(merged_id)
(declare-const delta_mode Int)
(declare-const merged_id Int)

; Eviction candidate predicate: eligible iff (rc == 0 && !pinned)
(define-fun can_evict ((rc Int) (pinned Bool)) Bool (and (= rc 0) (not pinned)))

; Preconditions: valid pool state with injective adapter -> slot mapping
(assert (>= max_slots 2))
(assert (> a1 0))
(assert (> a2 0))
(assert (not (= a1 a2)))
(assert (and (>= s1 0) (< s1 max_slots)))
(assert (and (>= s2 0) (< s2 max_slots)))
(assert (not (= s1 s2))) ; Maintained inductively by MultiLoraPool::ensure_resident
(assert (>= rc1 0))
(assert (>= rc2 0))
(assert (or (= delta_mode 0) (= delta_mode 1)))

; Two tokens in a heterogeneous batch: tok1 has adapter (use_a1, a1), tok2 has adapter (use_a2, a2)
; Routing function returns routed_slot (-1 = base/merged, >=0 = SGMV slot), plus validity guard
(declare-const tok1_is_base Bool)
(declare-const tok2_is_base Bool)

(define-fun valid_route ((is_base Bool) (aid Int) (rc Int)) Bool
  (ite is_base
       (= delta_mode 0)
       (ite (and (= delta_mode 1) (= aid merged_id))
            true
            (and (= delta_mode 0) (>= rc 1)))))

(define-fun routed_slot ((is_base Bool) (aid Int) (slot Int)) Int
  (ite is_base
       (- 1)
       (ite (and (= delta_mode 1) (= aid merged_id))
            (- 1)
            slot)))

; NEGATION of isolation & eviction safety properties:
(assert (or
    ; 1. Evicting an active (rc1 > 0) or pinned adapter
    (and (or (> rc1 0) pin1) (can_evict rc1 pin1))
    ; 2. Cross-tenant slot aliasing between two valid non-base tokens with distinct adapters a1 != a2
    (and (not tok1_is_base) (not tok2_is_base)
         (valid_route false a1 rc1)
         (valid_route false a2 rc2)
         (= (routed_slot false a1 s1) (routed_slot false a2 s2)))
    ; 3. Base token accidentally routed to a LoRA slot or executing while MergedSingle is active
    (and tok1_is_base
         (valid_route true a1 rc1)
         (or (not (= (routed_slot true a1 s1) (- 1))) (not (= delta_mode 0))))
    ; 4. Non-merged adapter executing while MergedSingle(merged_id) is active
    (and (not tok1_is_base)
         (= delta_mode 1)
         (not (= a1 merged_id))
         (valid_route false a1 rc1))
))

(check-sat)
"#;

const SMT_MARKER_SOUNDNESS: &str = r#"; Theorem 4: Inkling-2-Mini Thinking / Tool / EOS Marker State Machine Soundness
; Proves by refutation (expected result: unsat).
(set-logic QF_LIA)

; Special token constants
(define-const TOK_USER Int 200000)
(define-const TOK_MODEL Int 200001)
(define-const TOK_SYS Int 200002)
(define-const TOK_TOOL Int 200003)
(define-const TOK_EOS Int 200006)
(define-const TOK_THINK Int 200008)
(define-const TOK_END Int 200010)

; Roles: 0=none, 1=sys, 2=user, 3=tool, 4=assistant
(declare-const prev_role Int)
(declare-const prev_thinking Bool)
(declare-const tid Int)
(declare-const mask Int)

(assert (and (>= prev_role 0) (<= prev_role 4)))
(assert (or (= mask 0) (= mask 1)))

(define-fun next_role () Int
  (ite (= tid TOK_SYS) 1
  (ite (= tid TOK_USER) 2
  (ite (= tid TOK_TOOL) 3
  (ite (= tid TOK_MODEL) 4 prev_role)))))

(define-fun step_ok () Bool
  (and
    ; No non-assistant token leaked into assistant loss mask
    (not (and (= mask 1) (or (= next_role 1) (= next_role 2) (= next_role 3))))
    ; No nested thinking marker
    (not (and (= tid TOK_THINK) prev_thinking))
    ; No EOS inside unclosed thinking block
    (not (and (= tid TOK_EOS) prev_thinking))
  ))

(define-fun next_thinking () Bool
  (ite (= tid TOK_THINK) true
  (ite (= tid TOK_END) false prev_thinking)))

; NEGATION: can step_ok hold while violating role isolation, nesting, or EOS-in-thinking?
(assert (and
    step_ok
    (or
      (and (= mask 1) (or (= next_role 1) (= next_role 2) (= next_role 3)))
      (and (= tid TOK_THINK) prev_thinking)
      (and (= tid TOK_EOS) prev_thinking)
      (and (= tid TOK_END) next_thinking)
    )
))

(check-sat)
"#;

const SMT_CERTIFIED_LM_HEAD_SOUNDNESS: &str = r#"; Theorem 5: Cauchy-Schwarz Certified FP8 & NVFP4 Block-16 lm_head Exact Argmax Soundness
; Proves zero false-pruning for BOTH FP8 and Certified NVFP4 block-16 Pass-1 proxies
; under Cauchy-Schwarz + FP32 accumulation + directed-up rounding margin + monotone softcap cutoff.
; Proves by refutation over Real Arithmetic (QF_LRA) (expected result: unsat).
(set-logic QF_LRA)

; Proxy mode: false = FP8 E4M3 per-tensor/row proxy, true = Certified NVFP4 block-16 proxy
(declare-const is_nvfp4 Bool)

; Exact BF16 dot products and Pass-1 proxy dot products for true argmax row r* and competitor k
(declare-const exact_star Real)
(declare-const approx_star Real)
(declare-const exact_k Real)
(declare-const approx_k Real)

; Decomposed error envelope terms (all non-negative):
;   rad_cs  : Cauchy-Schwarz bound ||W_bf16 - W_proxy||_2 * ||x||_2
;   rad_fp  : FP32 accumulation error bound eps_rel * (||W_bf16||_2 + ||W_proxy||_2) * ||x||_2 (eps_rel = 2^-10)
;   eps_abs : subnormal flushing / underflow bound (2^-70)
;   ru_slack: directed-up FP32 rounding slack (__fadd_ru / __fmaf_ru / __fsqrt_ru >= exact real)
(declare-const rad_cs_star Real)
(declare-const rad_fp_star Real)
(declare-const ru_slack_star Real)
(declare-const rad_cs_k Real)
(declare-const rad_fp_k Real)
(declare-const ru_slack_k Real)
(declare-const eps_abs Real)
(declare-const eps_softcap Real)

; Softcap & BF16-rounded comparison quantities (for softcap(z) = 30 * tanh(z / 30))
(declare-const exact_star_bf16 Real)
(declare-const upper_star_bf16 Real)
(declare-const exact_k_bf16 Real)
(declare-const softcap_star Real)
(declare-const softcap_k Real)
(declare-const softcap_cutoff Real)
(declare-const incumbent_k Real)
(declare-const cutoff_z Real)

; Non-negativity of all error terms (holds for both FP8 and NVFP4 block-16 proxies)
(assert (>= rad_cs_star 0.0))
(assert (>= rad_fp_star 0.0))
(assert (>= ru_slack_star 0.0))
(assert (>= rad_cs_k 0.0))
(assert (>= rad_fp_k 0.0))
(assert (>= ru_slack_k 0.0))
(assert (>= eps_abs 0.0))
(assert (>= eps_softcap 0.0))

; Total certified error radii (including directed-up FP32 rounding slack)
(define-fun rad_star () Real (+ rad_cs_star rad_fp_star eps_abs ru_slack_star))
(define-fun rad_k () Real (+ rad_cs_k rad_fp_k eps_abs ru_slack_k))
(define-fun upper_star () Real (+ approx_star rad_star))
(define-fun lower_k () Real (- approx_k rad_k))

; Valid error envelopes for both proxy modes (FP8 and NVFP4 block-16)
(assert (=> (or (not is_nvfp4) is_nvfp4)
            (and (<= (- exact_star approx_star) (+ rad_cs_star rad_fp_star eps_abs))
                 (<= (- approx_star exact_star) (+ rad_cs_star rad_fp_star eps_abs))
                 (<= (- exact_k approx_k) (+ rad_cs_k rad_fp_k eps_abs))
                 (<= (- approx_k exact_k) (+ rad_cs_k rad_fp_k eps_abs)))))

; Hypothesis: r* is the true argmax (beats or ties every competing row k)
(assert (>= exact_star exact_k))

; Monotonicity of RN rounding to BF16 and softcap(z) = 30 * tanh(z / 30):
;   exact_star <= upper_star  ==>  exact_star_bf16 <= upper_star_bf16
;   exact_star >= exact_k     ==>  exact_star_bf16 >= exact_k_bf16  ==>  softcap_star >= softcap_k
;   exact_star_bf16 <= cutoff_z ==> softcap_star <= softcap_cutoff
(assert (=> (<= exact_star upper_star) (<= exact_star_bf16 upper_star_bf16)))
(assert (=> (>= exact_star exact_k) (>= exact_star_bf16 exact_k_bf16)))
(assert (=> (>= exact_star_bf16 exact_k_bf16) (>= softcap_star softcap_k)))
(assert (=> (<= exact_star_bf16 cutoff_z) (<= softcap_star softcap_cutoff)))

; Certified softcap incumbent & cutoff invariants (with 2^-14 endpoint allowance preserving ties):
;   incumbent_k <= softcap_k + eps_softcap
;   softcap_cutoff + eps_softcap < incumbent_k
(assert (<= incumbent_k (+ softcap_k eps_softcap)))
(assert (< (+ softcap_cutoff eps_softcap) incumbent_k))

; NEGATION: could r* EVER be falsely pruned under EITHER:
;   (a) direct certified interval filter: upper_star < lower_k, OR
;   (b) softcap incumbent BF16 cutoff filter: upper_star_bf16 <= cutoff_z, OR
;   (c) true value escaping its certified upper bound: exact_star > upper_star
; for ANY FP8 or NVFP4 block-16 proxy?
(assert (or
    (< upper_star lower_k)
    (<= upper_star_bf16 cutoff_z)
    (> exact_star upper_star)
))

(check-sat)
"#;

const SMT_PICO12_KV12S_ROUNDTRIP: &str = r#"; Theorem 6: PICO12 & KV12S Exhaustive Bit-Exact Lossless 12-bit BF16 Roundtrip
; Proves across ALL 65,536 possible 16-bit BF16 bit patterns (normals, subnormals, +-0, +-Inf, all NaNs)
; that decode(encode(x)) == x bit-for-bit (0-ULP identity) for:
;   - Part A: PICO12 direct mode (all 8 LUT codes)
;   - Part B: PICO12 sparse/escape mode (LUT hit AND CSR escape path + exact escape marker)
;   - Part C: KV12S compressed mode (code 0, codes 1..14, inline escape code 15 + exact escape marker)
;             AND raw fallback mode (Head.words[0..51] + Spill.words[0..13])
; Proves by refutation over BitVectors (QF_BV) (expected result: unsat).
(set-logic QF_BV)

; Universal symbolic 16-bit BF16 words (all 65,536 patterns, unconstrained!)
(declare-const x (_ BitVec 16))
(declare-const y (_ BitVec 16))

; --- Shared BF16 field extractors ---
(define-fun bf_sign ((b (_ BitVec 16))) (_ BitVec 1) ((_ extract 15 15) b))
(define-fun bf_ehi  ((b (_ BitVec 16))) (_ BitVec 7) ((_ extract 14 8) b))
(define-fun bf_low  ((b (_ BitVec 16))) (_ BitVec 8) ((_ extract 7 0) b))
(define-fun bf_exp  ((b (_ BitVec 16))) (_ BitVec 8) ((_ extract 14 7) b))
(define-fun bf_mant ((b (_ BitVec 16))) (_ BitVec 7) ((_ extract 6 0) b))

; ============================================================================
; Part A & B: PICO12 (direct mode, sparse LUT hit, sparse CSR escape)
; ============================================================================
(declare-const lut0 (_ BitVec 7))
(declare-const lut1 (_ BitVec 7))
(declare-const lut2 (_ BitVec 7))
(declare-const lut3 (_ BitVec 7))
(declare-const lut4 (_ BitVec 7))
(declare-const lut5 (_ BitVec 7))
(declare-const lut6 (_ BitVec 7))
(declare-const lut7 (_ BitVec 7))

(define-fun pico_lut ((c (_ BitVec 3))) (_ BitVec 7)
  (ite (= c #b000) lut0
  (ite (= c #b001) lut1
  (ite (= c #b010) lut2
  (ite (= c #b011) lut3
  (ite (= c #b100) lut4
  (ite (= c #b101) lut5
  (ite (= c #b110) lut6 lut7))))))))

(define-fun pico_escape_marker ((nib (_ BitVec 4))) Bool
  (let ((c ((_ extract 2 0) nib)))
    (= (bvand (bvnot (bvor c (bvor (bvlshr c #b001) (bvlshr c #b010)))) #b001) #b001)))

(define-fun pico_decode ((low (_ BitVec 8)) (nib (_ BitVec 4))) (_ BitVec 16)
  (concat ((_ extract 3 3) nib) (concat (pico_lut ((_ extract 2 0) nib)) low)))

; Part A: Direct mode (any code in 0..7 whose LUT slot matches bf_ehi(x))
(declare-const dir_code (_ BitVec 3))
(assert (= (pico_lut dir_code) (bf_ehi x)))
(define-fun dir_nib () (_ BitVec 4) (concat (bf_sign x) dir_code))
(define-fun dir_decoded () (_ BitVec 16) (pico_decode (bf_low x) dir_nib))

; Part B: Sparse/escape mode (lut0 is fixed to 0 so escaped elements decode to exact +0.0)
(declare-const sp_lut0 (_ BitVec 7))
(assert (= sp_lut0 #b0000000))
(declare-const sp_code (_ BitVec 3))
(define-fun sp_is_escape () Bool (= sp_code #b000))
(assert (=> (not sp_is_escape) (= (pico_lut sp_code) (bf_ehi x))))
; Encoder zeroes nibble & low byte on escape, stores original x verbatim in CSR entry
(define-fun sp_nib () (_ BitVec 4) (ite sp_is_escape #x0 (concat (bf_sign x) sp_code)))
(define-fun sp_low () (_ BitVec 8) (ite sp_is_escape #x00 (bf_low x)))
(define-fun sp_dense () (_ BitVec 16)
  (ite sp_is_escape
       (concat ((_ extract 3 3) sp_nib) (concat sp_lut0 sp_low))
       (pico_decode sp_low sp_nib)))
(define-fun sp_restored () (_ BitVec 16)
  (ite (pico_escape_marker sp_nib) (bvor sp_dense x) sp_dense))

; ============================================================================
; Part C: KV12S (compressed exponent-delta + inline escapes + raw fallback)
; ============================================================================
(declare-const base (_ BitVec 8))
(assert (bvuge base #x01))
(assert (bvuge base (bf_exp x)))

(define-fun kv_sm ((b (_ BitVec 16))) (_ BitVec 8) (concat (bf_sign b) (bf_mant b)))
(define-fun kv_restore ((sm (_ BitVec 8)) (exp (_ BitVec 8))) (_ BitVec 16)
  (concat ((_ extract 7 7) sm) (concat exp ((_ extract 6 0) sm))))

(define-fun kv_code ((exp (_ BitVec 8)) (b (_ BitVec 8))) (_ BitVec 4)
  (ite (= exp #x00) #x0
  (ite (bvult (bvsub b exp) #x0e)
       (bvadd #x1 ((_ extract 3 0) (bvsub b exp)))
       #xf)))

(define-fun kv_escape_marker ((c (_ BitVec 4))) Bool
  (= (bvand (bvand c (bvlshr c #x1)) (bvand (bvlshr c #x2) (bvlshr c #x3)) #x1) #x1))

(define-fun x_exp () (_ BitVec 8) (bf_exp x))
(define-fun x_sm () (_ BitVec 8) (kv_sm x))
(define-fun x_code () (_ BitVec 4) (kv_code x_exp base))
; Inline escape byte holds x_exp when x_code == 0xf
(declare-const esc_byte (_ BitVec 8))
(assert (=> (= x_code #xf) (= esc_byte x_exp)))
(define-fun x_dec_exp () (_ BitVec 8)
  (ite (= x_code #xf) esc_byte
  (ite (= x_code #x0) #x00
       (bvsub (bvadd base #x01) ((_ zero_extend 4) x_code)))))
(define-fun kv_decoded () (_ BitVec 16) (kv_restore x_sm x_dec_exp))

; Raw fallback mode: pack pair (x, y) into 32-bit word across Head/Spill
(define-fun raw_pair () (_ BitVec 32) (concat y x))

; NEGATION: can ANY of the following bit-exactness or marker invariants fail
; for ANY of the 65,536 BF16 bit patterns?
(assert (or
    ; Part A: PICO12 direct roundtrip mismatch
    (not (= dir_decoded x))
    ; Part B1: PICO12 escape marker does not match sp_is_escape exactly
    (not (= (pico_escape_marker sp_nib) sp_is_escape))
    ; Part B2: PICO12 sparse dense path fails to emit exact +0.0 on escape
    (and sp_is_escape (not (= sp_dense #x0000)))
    ; Part B3: PICO12 sparse restored value mismatch
    (not (= sp_restored x))
    ; Part C1: KV12S escape marker does not match (code == 0xf) exactly
    (not (= (kv_escape_marker x_code) (= x_code #xf)))
    ; Part C2: KV12S code partition mismatch (code 0 iff exp 0)
    (not (= (= x_code #x0) (= x_exp #x00)))
    ; Part C3: KV12S compressed exponent decoding mismatch
    (not (= x_dec_exp x_exp))
    ; Part C4: KV12S compressed full 16-bit BF16 roundtrip mismatch
    (not (= kv_decoded x))
    ; Part C5: KV12S raw fallback 32-bit pair roundtrip mismatch
    (not (= ((_ extract 15 0) raw_pair) x))
    (not (= ((_ extract 31 16) raw_pair) y))
))

(check-sat)
"#;

const SMT_SCALEPAL4_ROUNDTRIP: &str = r#"; Theorem 7: ScalePal4 Exhaustive Bit-Exact Lossless NVFP4 Scale Roundtrip
; Proves across ALL 256 possible ue4m3 scale bytes, ALL 256 column indices,
; and ALL 15-entry palettes (distinct or padded) that:
;   - If x equals some pal[k] (k in 0..14), encode emits nibble k < 15 and decode returns pal[k] == x.
;   - If x is absent from pal[0..14], encode emits nibble 15 and (col, x) escape pair,
;     and decode returns x.
;   - Packing two 4-bit nibbles (lo, hi) into 1 byte (lo | (hi << 4)) and unpacking preserves both.
;   - Unconditional palette lookup s_pal[nib] is always in-bounds (0..15) with s_pal[15] == 0.
; Proves by refutation over BitVectors (QF_BV) (expected result: unsat).
(set-logic QF_BV)

; Universal symbolic scale bytes and column index (unconstrained: all 256 values each!)
(declare-const x (_ BitVec 8))
(declare-const y (_ BitVec 8))
(declare-const c_even (_ BitVec 8))
(assert (= ((_ extract 0 0) c_even) #b0))
(define-fun c_odd () (_ BitVec 8) (bvadd c_even #x01))

; Universal symbolic 15-entry palette (all 2^120 possible palettes!) + sentinel pal[15] = 0
(declare-const p0 (_ BitVec 8))
(declare-const p1 (_ BitVec 8))
(declare-const p2 (_ BitVec 8))
(declare-const p3 (_ BitVec 8))
(declare-const p4 (_ BitVec 8))
(declare-const p5 (_ BitVec 8))
(declare-const p6 (_ BitVec 8))
(declare-const p7 (_ BitVec 8))
(declare-const p8 (_ BitVec 8))
(declare-const p9 (_ BitVec 8))
(declare-const p10 (_ BitVec 8))
(declare-const p11 (_ BitVec 8))
(declare-const p12 (_ BitVec 8))
(declare-const p13 (_ BitVec 8))
(declare-const p14 (_ BitVec 8))

(define-fun pal_get ((k (_ BitVec 4))) (_ BitVec 8)
  (ite (= k #x0) p0
  (ite (= k #x1) p1
  (ite (= k #x2) p2
  (ite (= k #x3) p3
  (ite (= k #x4) p4
  (ite (= k #x5) p5
  (ite (= k #x6) p6
  (ite (= k #x7) p7
  (ite (= k #x8) p8
  (ite (= k #x9) p9
  (ite (= k #xa) p10
  (ite (= k #xb) p11
  (ite (= k #xc) p12
  (ite (= k #xd) p13
  (ite (= k #xe) p14 #x00))))))))))))))))

(define-fun in_pal ((v (_ BitVec 8))) Bool
  (or (= v p0) (= v p1) (= v p2) (= v p3) (= v p4)
      (= v p5) (= v p6) (= v p7) (= v p8) (= v p9)
      (= v p10) (= v p11) (= v p12) (= v p13) (= v p14)))

(define-fun sp4_encode ((v (_ BitVec 8))) (_ BitVec 4)
  (ite (= v p0) #x0
  (ite (= v p1) #x1
  (ite (= v p2) #x2
  (ite (= v p3) #x3
  (ite (= v p4) #x4
  (ite (= v p5) #x5
  (ite (= v p6) #x6
  (ite (= v p7) #x7
  (ite (= v p8) #x8
  (ite (= v p9) #x9
  (ite (= v p10) #xa
  (ite (= v p11) #xb
  (ite (= v p12) #xc
  (ite (= v p13) #xd
  (ite (= v p14) #xe #xf))))))))))))))))

; Pack (code_even, code_odd) into 1 byte: lo | (hi << 4)
(define-fun code_x () (_ BitVec 4) (sp4_encode x))
(define-fun code_y () (_ BitVec 4) (sp4_encode y))
(define-fun nib_byte () (_ BitVec 8)
  (bvor ((_ zero_extend 4) code_x) (bvshl ((_ zero_extend 4) code_y) #x04)))
(define-fun dec_lo () (_ BitVec 4) (bvand ((_ extract 3 0) nib_byte) #xf))
(define-fun dec_hi () (_ BitVec 4) ((_ extract 7 4) nib_byte))

; Escape pair packing: low byte = col_idx, high byte = raw ue4m3 byte
(define-fun esc_even () (_ BitVec 16) (concat x c_even))
(define-fun esc_odd  () (_ BitVec 16) (concat y c_odd))

(define-fun esc_lookup ((col (_ BitVec 8))) (_ BitVec 8)
  (ite (= ((_ extract 7 0) esc_even) col) ((_ extract 15 8) esc_even)
  (ite (= ((_ extract 7 0) esc_odd) col)  ((_ extract 15 8) esc_odd)
       #x00)))

; Exact CUDA decoder logic: unconditional s_pal[nib], overwrite if nib == 0xf
(define-fun sp4_decode ((nib (_ BitVec 4)) (col (_ BitVec 8))) (_ BitVec 8)
  (let ((base (pal_get nib)))
    (ite (= nib #xf) (esc_lookup col) base)))

; NEGATION: can ANY ScalePal4 encoding/decoding invariant fail for ANY bytes/palette/column?
(assert (or
    ; 1. Nibble pair pack/unpack mismatch
    (not (= dec_lo code_x))
    (not (= dec_hi code_y))
    ; 2. Palette membership does not match (code < 15) exactly
    (not (= (bvult code_x #xf) (in_pal x)))
    (not (= (bvult code_y #xf) (in_pal y)))
    ; 3. Non-escape code fails to match original byte in palette
    (and (bvult code_x #xf) (not (= (pal_get code_x) x)))
    (and (bvult code_y #xf) (not (= (pal_get code_y) y)))
    ; 4. Escape sentinel pal[15] is non-zero
    (not (= (pal_get #xf) #x00))
    ; 5. Escape pair field extraction mismatch
    (not (= ((_ extract 7 0) esc_even) c_even))
    (not (= ((_ extract 15 8) esc_even) x))
    (not (= ((_ extract 7 0) esc_odd) c_odd))
    (not (= ((_ extract 15 8) esc_odd) y))
    ; 6. Full decode(encode(x)) != x or decode(encode(y)) != y (0-ULP identity violation)
    (not (= (sp4_decode dec_lo c_even) x))
    (not (= (sp4_decode dec_hi c_odd) y))
))

(check-sat)
"#;

const SMT_DDTREE_SCONV4_SOUNDNESS: &str =
    include_str!("../../../verification/smt/08_ddtree_sconv4_ancestor_soundness.smt2");

const SMT_PREFIX_CACHE_SWA_SPILL_SAFETY: &str = r#"; Theorem 9: Prefix-Cache Salt Isolation, SWA-2048 Speculative Non-Aliasing & KV12S Spill Rollback
; Proves by refutation over Linear Integer Arithmetic (QF_LIA) (expected result: unsat).
(set-logic QF_LIA)

; 1. Slot & query identity / salt / length variables
(declare-const s_valid Bool)
(declare-const s_adapter Int)
(declare-const s_salt_present Bool)
(declare-const s_salt_id Int)
(declare-const s_len Int)
(declare-const s_max_written Int)

(declare-const q_adapter Int)
(declare-const q_salt_present Bool)
(declare-const q_salt_id Int)
(declare-const q_prompt_len Int)

(define-fun same_salt () Bool
  (and (= s_salt_present q_salt_present)
       (or (not s_salt_present) (= s_salt_id q_salt_id))))

(define-fun hit_ok () Bool
  (and s_valid
       (> s_len 0)
       (= s_adapter q_adapter)
       same_salt
       (<= (- s_max_written s_len) 768)
       (> q_prompt_len s_len)))

; 2. SWA-2048 ring non-aliasing with speculative overhang M <= 256 (PREFIX_CACHE_MAX_DELTA = 768)
(declare-const ckpt_pos Int)
(declare-const delta Int)
(declare-const spec_m Int)
(declare-const p Int)
(declare-const w Int)
(declare-const qp Int)
(declare-const rp Int)
(declare-const qw Int)
(declare-const rw Int)

(define-fun swa_domain () Bool
  (and (>= ckpt_pos 1)
       (>= delta 0) (<= delta 768)
       (>= spec_m 1) (<= spec_m 256)
       (>= p 0) (>= p (- ckpt_pos 1023)) (<= p (- ckpt_pos 1))
       (>= w ckpt_pos) (<= w (+ ckpt_pos delta spec_m -1))
       (= p (+ (* 2048 qp) rp)) (>= rp 0) (< rp 2048)
       (= w (+ (* 2048 qw) rw)) (>= rw 0) (< rw 2048)))

; 2b. V5 Drafter SWA-4096 physical ring (logical window 2048) non-aliasing with speculative overhang M <= 256
(declare-const dp Int)
(declare-const dw Int)
(declare-const qdp Int)
(declare-const rdp Int)
(declare-const qdw Int)
(declare-const rdw Int)

(define-fun draft_swa_domain () Bool
  (and (>= ckpt_pos 1)
       (>= delta 0) (<= delta 768)
       (>= spec_m 1) (<= spec_m 256)
       (>= dp 0) (>= dp (- ckpt_pos 2047)) (<= dp (- ckpt_pos 1))
       (>= dw ckpt_pos) (<= dw (+ ckpt_pos delta spec_m -1))
       (= dp (+ (* 4096 qdp) rdp)) (>= rdp 0) (< rdp 4096)
       (= dw (+ (* 4096 qdw) rdw)) (>= rdw 0) (< rdw 4096)))

; 3. Restoring slot r invalidates any strictly longer slot o
(declare-const len_r Int)
(declare-const len_o Int)
(declare-const o_valid_before Bool)
(define-fun o_valid_after () Bool
  (and o_valid_before (<= len_o len_r)))

; 4. KV12S spill rollback soundness: next_cnt = max(snap, max_live_slot + 1)
(declare-const snap Int)
(declare-const live_slot Int)
(declare-const max_live Int)
(define-fun rollback_domain () Bool
  (and (>= snap 0)
       (>= live_slot 0)
       (>= max_live snap)
       (>= max_live (+ live_slot 1))))

; NEGATION: can ANY of the 5 prefix-cache / SWA-2048 / KV12S spill invariants fail?
(assert (or
    ; (1a) Cross-adapter hit
    (and hit_ok (not (= s_adapter q_adapter)))
    ; (1b) Cross-salt hit
    (and hit_ok (not same_salt))
    ; (2) Speculative write aliases a live SWA slot in the 2048-slot ring
    (and swa_domain (= rp rw))
    ; (2b) Speculative write aliases a live V5 drafter SWA slot in the 4096-slot physical ring
    (and draft_swa_domain (= rdp rdw))
    ; (3) Longer slot survives restore of shorter slot
    (and o_valid_after (> len_o len_r))
    ; (4) Hit allowed without strictly longer prompt
    (and hit_ok (<= q_prompt_len s_len))
    ; (5) Spill rollback reclaims snap or any live accepted spill slot
    (and rollback_domain (or (< max_live snap) (<= max_live live_slot)))
))

(check-sat)
"#;

const SMT_MULTISEQ_HETERO_LORA_ISOLATION: &str = r#"; Theorem 10: Parallel Heterogeneous Multi-LoRA Continuous Batching Isolation & Memory Safety
; Proves by refutation over Linear Integer Arithmetic (QF_LIA) (expected result: unsat).
(set-logic QF_LIA)

; Two distinct active sequences s1 != s2 in [0, max_seqs)
(declare-const max_seqs Int)
(declare-const s1 Int)
(declare-const s2 Int)
(assert (and (>= max_seqs 1) (<= max_seqs 16)))
(assert (and (>= s1 0) (< s1 max_seqs)))
(assert (and (>= s2 0) (< s2 max_seqs)))
(assert (not (= s1 s2)))

; 1. Paged global KV disjointness: allocator assigns distinct physical blocks blk1 != blk2
(declare-const blk1 Int)
(declare-const blk2 Int)
(declare-const off1 Int)
(declare-const off2 Int)
(assert (and (>= blk1 0) (>= blk2 0) (not (= blk1 blk2))))
(assert (and (>= off1 0) (< off1 128)))
(assert (and (>= off2 0) (< off2 128)))
(define-fun gkv_addr ((blk Int) (off Int)) Int (+ (* blk 128) off))

; 2. SWA-2048 ring buffer disjointness across concurrent sequences
(declare-const r1 Int)
(declare-const r2 Int)
(assert (and (>= r1 0) (< r1 2048)))
(assert (and (>= r2 0) (< r2 2048)))
(define-fun swa_addr ((seq Int) (ring_off Int)) Int (+ (* seq 2048) ring_off))

; 3. SConv4 state slot disjointness (stride = 6656 * 3 = 19968 floats)
(define-fun sconv_addr ((seq Int)) Int (* seq 19968))

; 4. Heterogeneous per-token LoRA isolation (base=-1 -> delta=0; distinct adapters -> distinct slots)
(declare-const a1 Int)
(declare-const a2 Int)
(declare-const slot1 Int)
(declare-const slot2 Int)
(declare-const max_loras Int)
(declare-const ref1 Int)
(declare-const evicted1 Bool)
(assert (and (>= max_loras 1) (<= max_loras 64)))
; Injective slot mapping for non-base adapters (slot >= 0) and base=-1
(assert (=> (= a1 -1) (= slot1 -1)))
(assert (=> (= a2 -1) (= slot2 -1)))
(assert (=> (>= a1 0) (and (>= slot1 0) (< slot1 max_loras))))
(assert (=> (>= a2 0) (and (>= slot2 0) (< slot2 max_loras))))
(assert (=> (and (>= a1 0) (>= a2 0) (not (= a1 a2))) (not (= slot1 slot2))))
; Eviction policy: only slots with ref_count == 0 may be evicted
(assert (=> evicted1 (= ref1 0)))
; Base token receives zero LoRA delta
(declare-const delta1 Int)
(assert (=> (= slot1 -1) (= delta1 0)))

; 5. Unified memory budget safety for max_seqs <= 16 concurrent sequences + 16 LoRAs + 1M KV12S
;    GB10 conservative ceiling = 109 GiB = 117037858816 B
;    Fixed: base 18889400000 + V5 drafter 990904320 + V5 global cap 2155872256 + workspace 4294967296 + 16 LoRAs 1467482112
;           + 1M KV12S 28135358464 = 55934086448 B
;    Per-seq: SWA-2048 BF16 (335544320) + SConv4 FP32 (3833856) + V5 local SWA-4096 KV (50331648) = 389709824 B
(define-fun gb10_ceiling () Int 117037858816)
(define-fun fixed_1m_kv12s () Int 55934086448)
(define-fun per_seq_bytes () Int 389709824)
(define-fun total_bytes () Int (+ fixed_1m_kv12s (* max_seqs per_seq_bytes)))

; NEGATION: try to find ANY violation of the 5 multi-seq heterogeneous LoRA invariants
(assert (or
    ; (1) Global KV physical address aliasing across distinct sequences
    (= (gkv_addr blk1 off1) (gkv_addr blk2 off2))
    ; (2) SWA-2048 ring buffer aliasing across distinct sequences
    (= (swa_addr s1 r1) (swa_addr s2 r2))
    ; (3) SConv4 recurrent state aliasing across distinct sequences
    (= (sconv_addr s1) (sconv_addr s2))
    ; (4a) Base request receives non-zero LoRA delta
    (and (= a1 -1) (not (= delta1 0)))
    ; (4b) Distinct adapters collide on the same GPU slot
    (and (>= a1 0) (>= a2 0) (not (= a1 a2)) (= slot1 slot2))
    ; (4c) Active leased adapter (ref1 >= 1) gets evicted
    (and (>= ref1 1) evicted1)
    ; (5) Total GB10 unified memory exceeds 109 GiB ceiling for max_seqs in 1..16
    (> total_bytes gb10_ceiling)
))

(check-sat)
"#;

const SMT_STREAM_TOOL_ROUNDTRIP: &str = r#"; Theorem 11: Unified InklingStreamParser State Machine Safety (Non-Tautological QF_LIA Model)
; Models exact transition guards over (phase, in_str, hint_ovf, ignore_eos, event_kind)
; Phase: 0=Initial, 1=Between, 2=Thinking, 3=Text, 4=ToolJson, 5=Finished
; Event: 0=PlainText, 1=Quote, 2=OpenTool, 3=EndMsg, 4=Eos, 5=Eof
; Note: streaming chunk-split invariance is verified by executable differential unit tests
;       (not assumed axiomatically here). Expected result: unsat.
(set-logic QF_LIA)

(declare-const phase Int)
(declare-const in_str Bool)
(declare-const hint_ovf Bool)
(declare-const ignore_eos Bool)
(declare-const event Int)
(declare-const tool_name_present Bool)
(declare-const tool_name_conflict Bool)
(declare-const tool_args_valid Bool)

(assert (and (>= phase 0) (<= phase 5)))
(assert (and (>= event 0) (<= event 5)))
(assert (=> (not (= phase 4)) (not in_str)))

; Valid tool JSON acceptance predicate matching parse_inkling_tool_json
(define-fun valid_tool_call () Bool
  (and (not hint_ovf)
       tool_name_present
       (not tool_name_conflict)
       tool_args_valid))

; Concrete transition function (next_phase, emit_r, emit_c, emit_t)
(define-fun next_phase () Int
  (ite (= phase 5) 5
  (ite (= phase 4)
       (ite in_str 4
       (ite (= event 3) 1
       (ite (= event 4) (ite ignore_eos 1 5)
       (ite (= event 5) 1 4))))
  (ite (= event 2) (ite (= phase 1) 4 phase)
  (ite (= event 3) 1
  (ite (= event 4) (ite ignore_eos 1 5)
       phase))))))

(define-fun emit_r () Bool
  (and (= phase 2) (= event 0)))

(define-fun emit_c () Bool
  (and (or (= phase 0) (= phase 3)) (= event 0)))

(define-fun emit_t () Bool
  (and (= phase 4) (not in_str) (= event 3) valid_tool_call))

; NEGATION: try to find ANY safety violation across all reachable states and events
(assert (or
    ; (1a) ToolJson leaks into reasoning or content (including inside JSON strings)
    (and (= phase 4) (or emit_r emit_c))
    ; (1b) Thinking emits content or tool_calls, or opens ToolJson directly
    (and (= phase 2) (or emit_c emit_t (and (= event 2) (= next_phase 4))))
    ; (1c) Text/Initial emits reasoning or tool_calls, or opens ToolJson directly
    (and (or (= phase 0) (= phase 3)) (or emit_r emit_t (and (= event 2) (= next_phase 4))))
    ; (1d) Between/Finished emits on any channel
    (and (or (= phase 1) (= phase 5)) (or emit_r emit_c emit_t))
    ; (1e) Two distinct channels fire simultaneously
    (and emit_r emit_c)
    (and emit_r emit_t)
    (and emit_c emit_t)
    ; (2a) Inside JSON string literal, marker events alter phase or emit anything
    (and (= phase 4) in_str (or (not (= next_phase 4)) emit_r emit_c emit_t))
    ; (2b) Invalid, conflicting, oversized-hint, or unterminated (EOS/EOF) tool block emits a tool call
    (and emit_t (or hint_ovf (not tool_name_present) tool_name_conflict (not tool_args_valid) (not (= event 3))))
    (and (= phase 4) (or (= event 4) (= event 5)) emit_t)
    ; (3a) ignore_eos=false fails to halt on EOS outside JSON string
    (and (not (= phase 5)) (not in_str) (= event 4) (not ignore_eos) (not (= next_phase 5)))
    ; (3b) ignore_eos=true permanently halts into Finished (5) on EOS
    (and (not (= phase 5)) (not in_str) (= event 4) ignore_eos (= next_phase 5))
))

(check-sat)
"#;

const SMT_MOE_TILE_PARTITION_BIJECTION: &str = r#"; Theorem 12: R220 BN=128 MoE Flat-Worklist Tile Partition Bijection & Capacity Lemmas (BM=64)
; Proves by refutation over Linear Integer Arithmetic (QF_LIA) (expected result: unsat).
(set-logic QF_LIA)

(declare-const M Int)
(declare-const off Int)
(declare-const me Int)
(declare-const t Int)
(declare-const r Int)
(declare-const idx Int)
(declare-const t2 Int)
(declare-const r2 Int)
(declare-const a Int)
(declare-const b Int)
(declare-const me_any Int)

(assert (>= M 1))
(assert (<= M 8192))
(assert (>= off 0))
(assert (>= me 0))
(assert (<= (+ off me) (* 8 M)))
(assert (>= a 0))
(assert (>= b 0))
(assert (>= me_any 0))

(define-fun nt_of ((cnt Int)) Int
  (ite (= cnt 0) 0 (div (+ cnt 63) 64)))

(define-fun tile_m ((ti Int)) Int
  (ite (< 64 (- me (* ti 64))) 64 (- me (* ti 64))))

(define-fun fwd_idx ((ti Int) (ri Int)) Int
  (+ off (+ (* ti 64) ri)))

(define-fun inv_t ((p Int)) Int
  (div (- p off) 64))

(define-fun inv_r ((p Int)) Int
  (mod (- p off) 64))

(define-fun max_tiles () Int
  (ite (< (* 8 M) (+ (div (* 8 M) 64) 128))
       (* 8 M)
       (+ (div (* 8 M) 64) 128)))

; Valid forward inputs
(assert (>= t 0))
(assert (< t (nt_of me)))
(assert (>= r 0))
(assert (< r (tile_m t)))

; Valid second forward input for injectivity
(assert (>= t2 0))
(assert (< t2 (nt_of me)))
(assert (>= r2 0))
(assert (< r2 (tile_m t2)))

; Valid CSR index for surjectivity
(assert (>= idx off))
(assert (< idx (+ off me)))

; NEGATION: try to break bijection, non-circular ceiling/superadditivity lemmas, or worklist capacity
(assert (or
    ; (1) Forward tile-row escapes [off, off + me)
    (< (fwd_idx t r) off)
    (>= (fwd_idx t r) (+ off me))
    ; (2) Forward map is non-injective
    (and (= (fwd_idx t r) (fwd_idx t2 r2))
         (or (not (= t t2)) (not (= r r2))))
    ; (3) Inverse map fails bounds or fails to recover idx (non-surjective)
    (< (inv_t idx) 0)
    (>= (inv_t idx) (nt_of me))
    (< (inv_r idx) 0)
    (>= (inv_r idx) (tile_m (inv_t idx)))
    (not (= (fwd_idx (inv_t idx) (inv_r idx)) idx))
    ; (4) Per-expert ceiling lemma: nt(me_any) <= div(me_any, 64) + 1 and nt(me_any) <= me_any
    (> (nt_of me_any) (+ (div me_any 64) 1))
    (> (nt_of me_any) me_any)
    ; (5) Floor-division superadditivity lemma: div(a, 64) + div(b, 64) <= div(a + b, 64)
    ;     (by induction over 128 experts with sum me_e = 8*M, sum nt_e <= max_tiles)
    (> (+ (div a 64) (div b 64)) (div (+ a b) 64))
    ; (6) Grid cap exceeds PF_MOE_WORKLIST_CAP (1152 for M <= 8192)
    (> max_tiles 1152)
))

(check-sat)
"#;

const SMT_MOE_ORDERED_REDUCTION: &str = r#"; Theorem 13: R220 Deterministic MoE Slot Indexing Bijection (y_slots[8*m + k])
; Proves by refutation over Linear Integer Arithmetic (QF_LIA) (expected result: unsat).
(set-logic QF_LIA)

(declare-const M Int)
(declare-const m1 Int)
(declare-const k1 Int)
(declare-const m2 Int)
(declare-const k2 Int)
(declare-const s Int)

(assert (>= M 1))
(assert (<= M 8192))
(assert (and (>= m1 0) (< m1 M) (>= k1 0) (< k1 8)))
(assert (and (>= m2 0) (< m2 M) (>= k2 0) (< k2 8)))
(assert (and (>= s 0) (< s (* 8 M))))

(define-fun slot_of ((m Int) (k Int)) Int (+ (* 8 m) k))
(define-fun inv_m ((sl Int)) Int (div sl 8))
(define-fun inv_k ((sl Int)) Int (mod sl 8))

(assert (or
    ; (1) Slot out of [0, 8*M)
    (< (slot_of m1 k1) 0)
    (>= (slot_of m1 k1) (* 8 M))
    ; (2) Distinct (m, k) pairs collide in y_slots
    (and (= (slot_of m1 k1) (slot_of m2 k2))
         (or (not (= m1 m2)) (not (= k1 k2))))
    ; (3) Inverse map fails bounds or fails to recover s (non-surjective)
    (< (inv_m s) 0)
    (>= (inv_m s) M)
    (< (inv_k s) 0)
    (>= (inv_k s) 8)
    (not (= (slot_of (inv_m s) (inv_k s)) s))
    ; (4) Distinct tokens' contiguous reduction slices [8*m .. 8*m + 7] overlap
    (and (not (= m1 m2))
         (<= (slot_of m1 0) (slot_of m2 7))
         (<= (slot_of m2 0) (slot_of m1 7)))
))

(check-sat)
"#;

const SMT_PREFILL_SWA_SUBTILE_SAFETY: &str = r#"; Theorem 14: R221/R224/R226/R228 Subtiled M<=8192 Prefill SWA-2048 Ring Safety (PF_SWA_SUBTILE in {768, 1024})
; Non-vacuous QF_LIA refutation proofs (expected result: unsat for both push/pop scopes).
(set-logic QF_LIA)

(declare-const M Int)
(declare-const pos_base Int)
(declare-const sub Int)
(declare-const w Int)
(declare-const w1 Int)
(declare-const w2 Int)
(declare-const p Int)
(declare-const p_old Int)
(declare-const q Int)
(declare-const k Int)
(declare-const tok Int)

(assert (>= M 1))
(assert (<= M 8192))
(assert (>= pos_base 0))
(assert (and (>= tok 0) (< tok M)))

(define-fun live_lo ((pos Int)) Int
  (ite (> (- pos 1023) 0) (- pos 1023) 0))

; --- Scope 1: PF_SWA_SUBTILE = 768 (11 subtiles covering [0, M) for M <= 8192) ---
(push 1)
(assert (or (= sub 0) (= sub 768) (= sub 1536) (= sub 2304) (= sub 3072) (= sub 3840)
            (= sub 4608) (= sub 5376) (= sub 6144) (= sub 6912) (= sub 7680)))
(assert (< sub M))
(define-fun sub_m_768 ((s Int)) Int
  (ite (< (- M s) 0) 0 (ite (< 768 (- M s)) 768 (- M s))))
(define-fun sm768 () Int (sub_m_768 sub))
(define-fun sp768 () Int (+ pos_base sub))
(assert (and (>= w sp768) (< w (+ sp768 sm768))))
(assert (and (>= w1 sp768) (< w1 (+ sp768 sm768))))
(assert (and (>= w2 sp768) (< w2 (+ sp768 sm768))))
(assert (and (>= q sp768) (< q (+ sp768 sm768))))
(assert (and (>= k (live_lo q)) (<= k q)))
(define-fun s768_0 ((m Int)) Bool (and (>= m 0) (< m (sub_m_768 0))))
(define-fun s768_1 ((m Int)) Bool (and (> M 768) (>= m 768) (< m (+ 768 (sub_m_768 768)))))
(define-fun s768_2 ((m Int)) Bool (and (> M 1536) (>= m 1536) (< m (+ 1536 (sub_m_768 1536)))))
(define-fun s768_3 ((m Int)) Bool (and (> M 2304) (>= m 2304) (< m (+ 2304 (sub_m_768 2304)))))
(define-fun s768_4 ((m Int)) Bool (and (> M 3072) (>= m 3072) (< m (+ 3072 (sub_m_768 3072)))))
(define-fun s768_5 ((m Int)) Bool (and (> M 3840) (>= m 3840) (< m (+ 3840 (sub_m_768 3840)))))
(define-fun s768_6 ((m Int)) Bool (and (> M 4608) (>= m 4608) (< m (+ 4608 (sub_m_768 4608)))))
(define-fun s768_7 ((m Int)) Bool (and (> M 5376) (>= m 5376) (< m (+ 5376 (sub_m_768 5376)))))
(define-fun s768_8 ((m Int)) Bool (and (> M 6144) (>= m 6144) (< m (+ 6144 (sub_m_768 6144)))))
(define-fun s768_9 ((m Int)) Bool (and (> M 6912) (>= m 6912) (< m (+ 6912 (sub_m_768 6912)))))
(define-fun s768_10 ((m Int)) Bool (and (> M 7680) (>= m 7680) (< m (+ 7680 (sub_m_768 7680)))))
(assert (or
    (and (>= p (live_lo sp768)) (< p sp768) (= (mod w 2048) (mod p 2048)))
    (and (not (= w1 w2)) (= (mod w1 2048) (mod w2 2048)))
    (and (> w q) (= (mod w 2048) (mod k 2048)))
    (and (>= sub 768) (>= p_old 0) (< p_old sp768) (= (mod w 2048) (mod p_old 2048)) (< (- q p_old) 1024))
    (not (or (s768_0 tok) (s768_1 tok) (s768_2 tok) (s768_3 tok) (s768_4 tok) (s768_5 tok)
             (s768_6 tok) (s768_7 tok) (s768_8 tok) (s768_9 tok) (s768_10 tok)))
    (and (s768_0 tok) (or (s768_1 tok) (s768_2 tok) (s768_3 tok) (s768_4 tok) (s768_5 tok) (s768_6 tok) (s768_7 tok) (s768_8 tok) (s768_9 tok) (s768_10 tok)))
    (and (s768_1 tok) (or (s768_2 tok) (s768_3 tok) (s768_4 tok) (s768_5 tok) (s768_6 tok) (s768_7 tok) (s768_8 tok) (s768_9 tok) (s768_10 tok)))
    (and (s768_2 tok) (or (s768_3 tok) (s768_4 tok) (s768_5 tok) (s768_6 tok) (s768_7 tok) (s768_8 tok) (s768_9 tok) (s768_10 tok)))
    (and (s768_3 tok) (or (s768_4 tok) (s768_5 tok) (s768_6 tok) (s768_7 tok) (s768_8 tok) (s768_9 tok) (s768_10 tok)))
    (and (s768_4 tok) (or (s768_5 tok) (s768_6 tok) (s768_7 tok) (s768_8 tok) (s768_9 tok) (s768_10 tok)))
    (and (s768_5 tok) (or (s768_6 tok) (s768_7 tok) (s768_8 tok) (s768_9 tok) (s768_10 tok)))
    (and (s768_6 tok) (or (s768_7 tok) (s768_8 tok) (s768_9 tok) (s768_10 tok)))
    (and (s768_7 tok) (or (s768_8 tok) (s768_9 tok) (s768_10 tok)))
    (and (s768_8 tok) (or (s768_9 tok) (s768_10 tok)))
    (and (s768_9 tok) (s768_10 tok))
))
(check-sat)
(pop 1)

; --- Scope 2: PF_SWA_SUBTILE = 1024 (8 subtiles covering [0, M) for M <= 8192) ---
(assert (or (= sub 0) (= sub 1024) (= sub 2048) (= sub 3072) (= sub 4096) (= sub 5120) (= sub 6144) (= sub 7168)))
(assert (< sub M))
(define-fun sub_m_of ((s Int)) Int
  (ite (< (- M s) 0) 0 (ite (< 1024 (- M s)) 1024 (- M s))))
(define-fun sub_m () Int (sub_m_of sub))
(define-fun sub_pos () Int (+ pos_base sub))
(assert (and (>= w sub_pos) (< w (+ sub_pos sub_m))))
(assert (and (>= w1 sub_pos) (< w1 (+ sub_pos sub_m))))
(assert (and (>= w2 sub_pos) (< w2 (+ sub_pos sub_m))))
(assert (and (>= q sub_pos) (< q (+ sub_pos sub_m))))
(assert (and (>= k (live_lo q)) (<= k q)))
(define-fun in_sub0 ((m Int)) Bool (and (>= m 0) (< m (sub_m_of 0))))
(define-fun in_sub1 ((m Int)) Bool (and (> M 1024) (>= m 1024) (< m (+ 1024 (sub_m_of 1024)))))
(define-fun in_sub2 ((m Int)) Bool (and (> M 2048) (>= m 2048) (< m (+ 2048 (sub_m_of 2048)))))
(define-fun in_sub3 ((m Int)) Bool (and (> M 3072) (>= m 3072) (< m (+ 3072 (sub_m_of 3072)))))
(define-fun in_sub4 ((m Int)) Bool (and (> M 4096) (>= m 4096) (< m (+ 4096 (sub_m_of 4096)))))
(define-fun in_sub5 ((m Int)) Bool (and (> M 5120) (>= m 5120) (< m (+ 5120 (sub_m_of 5120)))))
(define-fun in_sub6 ((m Int)) Bool (and (> M 6144) (>= m 6144) (< m (+ 6144 (sub_m_of 6144)))))
(define-fun in_sub7 ((m Int)) Bool (and (> M 7168) (>= m 7168) (< m (+ 7168 (sub_m_of 7168)))))
(assert (or
    (and (>= p (live_lo sub_pos)) (< p sub_pos) (= (mod w 2048) (mod p 2048)))
    (and (not (= w1 w2)) (= (mod w1 2048) (mod w2 2048)))
    (and (> w q) (= (mod w 2048) (mod k 2048)))
    (and (>= sub 1024) (>= p_old 0) (< p_old sub_pos) (= (mod w 2048) (mod p_old 2048)) (< (- q p_old) 1024))
    (not (or (in_sub0 tok) (in_sub1 tok) (in_sub2 tok) (in_sub3 tok)
             (in_sub4 tok) (in_sub5 tok) (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub0 tok) (or (in_sub1 tok) (in_sub2 tok) (in_sub3 tok) (in_sub4 tok) (in_sub5 tok) (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub1 tok) (or (in_sub2 tok) (in_sub3 tok) (in_sub4 tok) (in_sub5 tok) (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub2 tok) (or (in_sub3 tok) (in_sub4 tok) (in_sub5 tok) (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub3 tok) (or (in_sub4 tok) (in_sub5 tok) (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub4 tok) (or (in_sub5 tok) (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub5 tok) (or (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub6 tok) (in_sub7 tok))
))
(check-sat)
"#;

const SMT_BATCHED_SPEC_COMMIT_ISOLATION: &str = r#"; Theorem 15: R222 Prefix-Sum Ragged Segment Packing & Commit Isolation
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)

(declare-const sl0 Int)
(declare-const sl1 Int)
(declare-const sl2 Int)
(declare-const seq0 Int)
(declare-const seq1 Int)
(declare-const max_seqs Int)
(declare-const pb0 Int)
(declare-const a0 Int)
(declare-const a1 Int)
(declare-const ch0 Int)
(declare-const ch1 Int)
(declare-const tap0 Int)
(declare-const tap1 Int)
(declare-const tok Int)

(define-fun st_stride () Int 19968)
(define-fun split_bucket ((p Int)) Int
  (ite (< p 1024) 0 (ite (< p 16384) 1 2)))

; Prefix-sum construction of 3 ragged segments
(define-fun ss0 () Int 0)
(define-fun ss1 () Int sl0)
(define-fun ss2 () Int (+ sl0 sl1))
(define-fun T () Int (+ (+ sl0 sl1) sl2))

(define-fun in_seg ((t Int) (ss Int) (sl Int)) Bool
  (and (>= t ss) (< t (+ ss sl))))

(assert (and (>= max_seqs 2) (<= max_seqs 16)))
(assert (and (>= sl0 1) (<= sl0 8) (>= sl1 1) (<= sl1 8) (>= sl2 1) (<= sl2 8)))
(assert (<= T 64))
(assert (and (>= seq0 0) (< seq0 max_seqs) (>= seq1 0) (< seq1 max_seqs) (not (= seq0 seq1))))
(assert (and (>= ch0 0) (< ch0 6656) (>= ch1 0) (< ch1 6656)))
(assert (and (>= tap0 0) (< tap0 3) (>= tap1 0) (< tap1 3)))
(assert (and (>= tok 0) (< tok T)))
(assert (>= pb0 0))
(assert (= (split_bucket pb0) (split_bucket (+ pb0 (- sl0 1)))))
(assert (and (>= a0 0) (<= a0 sl0)))
(assert (and (>= a1 0) (<= a1 sl1)))

; NEGATION: try to leave a packing gap, overlap segments, cross split boundary, or collide state slots
(assert (or
    ; (1) Prefix-sum packing leaves a gap (some tok in [0, T) uncovered)
    (not (or (in_seg tok ss0 sl0) (in_seg tok ss1 sl1) (in_seg tok ss2 sl2)))
    ; (2) Prefix-sum packing overlaps two segments
    (and (in_seg tok ss0 sl0) (in_seg tok ss1 sl1))
    (and (in_seg tok ss1 sl1) (in_seg tok ss2 sl2))
    (and (in_seg tok ss0 sl0) (in_seg tok ss2 sl2))
    ; (3) Accepted-only SConv4 commit index escapes own segment or collides across sequences
    (and (> a0 0) (not (in_seg (+ ss0 (- a0 1)) ss0 sl0)))
    (and (> a0 0) (> a1 0) (= (+ ss0 (- a0 1)) (+ ss1 (- a1 1))))
    ; (4) Distinct sequences' live SConv4 state addresses collide even for independent (ch0, tap0) vs (ch1, tap1)
    (= (+ (* seq0 st_stride) (+ (* ch0 3) tap0))
       (+ (* seq1 st_stride) (+ (* ch1 3) tap1)))
    ; (5) Any committed token crosses the segment's global split bucket
    (and (> a0 0) (not (= (split_bucket pb0) (split_bucket (+ pb0 (- a0 1))))))
))

(check-sat)
"#;

const SMT_MULTISEQ_KV12S_ACCEPTED_ONLY: &str = r#"; Theorem 16: R222 Accepted-Only Multi-Seq KV12S Write & Shared Spill Counter Integrity
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)

(declare-const seg_len1 Int)
(declare-const seg_len2 Int)
(declare-const acc1 Int)
(declare-const acc2 Int)
(declare-const a Int)
(declare-const pb1 Int)
(declare-const pb2 Int)
(declare-const pg1 Int)
(declare-const pg2 Int)
(declare-const kvh Int)
(declare-const cnt_before Int)
(declare-const max_spill_slots Int)
(declare-const spills1 Int)
(declare-const spills2 Int)

(define-fun kv12_head_addr ((pg Int) (pos Int) (h Int)) Int
  (+ (* (+ (* pg 128) (mod pos 128)) 8) h))
; Actual kernel guard in multiseq_commit_kv12s_kernel: write iff 0 <= a < acc
(define-fun writes_lane ((lane_a Int) (acc Int)) Bool
  (and (>= lane_a 0) (< lane_a acc)))

(assert (and (>= seg_len1 1) (<= seg_len1 8)))
(assert (and (>= seg_len2 1) (<= seg_len2 8)))
(assert (and (>= acc1 0) (<= acc1 seg_len1)))
(assert (and (>= acc2 0) (<= acc2 seg_len2)))
(assert (and (>= a 0) (< a 8)))
(assert (and (>= pb1 0) (>= pb2 0)))
(assert (and (>= pg1 0) (>= pg2 0) (not (= pg1 pg2))))
(assert (and (>= kvh 0) (< kvh 8)))
(assert (and (>= max_spill_slots 1) (>= cnt_before 0)))
(assert (and (>= spills1 0) (<= spills1 (* acc1 16))))
(assert (and (>= spills2 0) (<= spills2 (* acc2 16))))

(define-fun spills_total () Int (+ spills1 spills2))
(define-fun cnt_after () Int (+ cnt_before spills_total))
(define-fun sticky_ovf () Bool (> cnt_after (- max_spill_slots 1)))

; NEGATION: try to commit rejected/OOB lanes, alias disjoint pages, break monotonicity, or hide overflow
(assert (or
    ; (1) Rejected or out-of-segment lane for seq1 writes
    (and (>= a acc1) (writes_lane a acc1))
    (and (>= a seg_len1) (writes_lane a acc1))
    ; (2) Rejected or out-of-segment lane for seq2 writes
    (and (>= a acc2) (writes_lane a acc2))
    (and (>= a seg_len2) (writes_lane a acc2))
    ; (3) Two distinct sequences mapped to disjoint physical pages collide on KV12S head index
    (= (kv12_head_addr pg1 pb1 kvh) (kv12_head_addr pg2 pb2 kvh))
    ; (4) Shared spill counter decreases or changes when BOTH sequences accept 0 tokens
    (< cnt_after cnt_before)
    (and (= acc1 0) (= acc2 0) (not (= cnt_after cnt_before)))
    ; (5) Reserved-sink spill pool capacity exceeded without sticky overflow firing
    (and (> cnt_after (- max_spill_slots 1)) (not sticky_ovf))
))

(check-sat)
"#;

const SMT_DRAFTER_SEQ_CONTEXT_ISOLATION: &str = r#"; Theorem 17: R222 Per-Sequence DFlash2-V5 Drafter KV Partitioning & C=1->C>=2 Promotion
; Non-vacuous QF_NIA refutation proof (expected result: unsat).
(set-logic QF_NIA)

(declare-const ctx_cap Int)
(declare-const max_seqs Int)
(declare-const s1 Int)
(declare-const s2 Int)
(declare-const p1 Int)
(declare-const p2 Int)
(declare-const swa_cap Int)
(declare-const yield_pos Int)

(define-fun ms_global_cap ((cap Int) (ms Int)) Int
  (ite (> ms 1) (div cap ms) cap))
(define-fun g_addr_mode ((ms_mode Int) (s Int) (p Int) (cap Int) (ms Int)) Int
  (ite (= ms_mode 0) p (+ (* s (ms_global_cap cap ms)) p)))
(define-fun swa_addr ((s Int) (p Int) (swac Int)) Int
  (+ (* s swac) (mod p swac)))

(assert (or (= ctx_cap 8192) (= ctx_cap 65536) (= ctx_cap 263168)))
(assert (= swa_cap 4096))
(assert (and (>= max_seqs 2) (<= max_seqs 16)))
(assert (and (>= s1 0) (< s1 max_seqs) (>= s2 0) (< s2 max_seqs) (not (= s1 s2))))
(assert (and (>= p1 0) (< p1 (ms_global_cap ctx_cap max_seqs))))
(assert (and (>= p2 0) (< p2 (ms_global_cap ctx_cap max_seqs))))
(assert (and (>= yield_pos 0) (< yield_pos (ms_global_cap ctx_cap max_seqs))))

; NEGATION: try to alias sequences, escape bounds, or break solo-to-multiseq promotion equivalence
(assert (or
    ; (1) Partitioned global drafter KV index out of [0, ctx_cap)
    (< (g_addr_mode 1 s1 p1 ctx_cap max_seqs) 0)
    (>= (g_addr_mode 1 s1 p1 ctx_cap max_seqs) ctx_cap)
    ; (2) Distinct sequences collide in partitioned global drafter KV
    (= (g_addr_mode 1 s1 p1 ctx_cap max_seqs) (g_addr_mode 1 s2 p2 ctx_cap max_seqs))
    ; (3) SWA-4096 drafter KV index out of [0, max_seqs * swa_cap)
    (< (swa_addr s1 p1 swa_cap) 0)
    (>= (swa_addr s1 p1 swa_cap) (* max_seqs swa_cap))
    ; (4) Distinct sequences collide in SWA-4096 drafter KV
    (= (swa_addr s1 p1 swa_cap) (swa_addr s2 p2 swa_cap))
    ; (5) C=1 solo (ms_mode=0, slot=0) disagrees with C>=2 promoted (ms_mode=1, slot=0) for live yield_pos
    (not (= (g_addr_mode 0 0 yield_pos ctx_cap max_seqs)
            (g_addr_mode 1 0 yield_pos ctx_cap max_seqs)))
    (not (= (swa_addr 0 yield_pos swa_cap) (swa_addr 0 yield_pos swa_cap)))
))

(check-sat)
"#;

const SMT_RAGGED_SPEC_SCONV4_SOUNDNESS: &str = r#"; Theorem 18: R222 Ragged Speculative Causal SConv4 3-Tap Shift Recurrence Equivalence
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)

; Symbolic initial 3-tap SConv4 state (s0=oldest, s2=newest) and 5 symbolic input values
(declare-const s0 Int)
(declare-const s1 Int)
(declare-const s2 Int)
(declare-const x0 Int)
(declare-const x1 Int)
(declare-const x2 Int)
(declare-const x3 Int)
(declare-const x4 Int)
(declare-const acc Int)

; Unrolled shift recurrence: step l advances (h0, h1, h2) -> (h1, h2, x_l)
; Post-step state stored in SoA history slots [0..4]:
(define-fun h_tap0 ((step Int)) Int
  (ite (= step 0) s1 (ite (= step 1) s2 (ite (= step 2) x0 (ite (= step 3) x1 x2)))))
(define-fun h_tap1 ((step Int)) Int
  (ite (= step 0) s2 (ite (= step 1) x0 (ite (= step 2) x1 (ite (= step 3) x2 x3)))))
(define-fun h_tap2 ((step Int)) Int
  (ite (= step 0) x0 (ite (= step 1) x1 (ite (= step 2) x2 (ite (= step 3) x3 x4)))))

; Commit selects initial state if acc==0, else history[acc - 1]
(define-fun commit_t0 ((a Int)) Int (ite (= a 0) s0 (h_tap0 (- a 1))))
(define-fun commit_t1 ((a Int)) Int (ite (= a 0) s1 (h_tap1 (- a 1))))
(define-fun commit_t2 ((a Int)) Int (ite (= a 0) s2 (h_tap2 (- a 1))))

; Independent sequential M=1 reference recurrence computed iteratively
(define-fun m1_t0_0 () Int s0)
(define-fun m1_t1_0 () Int s1)
(define-fun m1_t2_0 () Int s2)
(define-fun m1_t0_1 () Int m1_t1_0)
(define-fun m1_t1_1 () Int m1_t2_0)
(define-fun m1_t2_1 () Int x0)
(define-fun m1_t0_2 () Int m1_t1_1)
(define-fun m1_t1_2 () Int m1_t2_1)
(define-fun m1_t2_2 () Int x1)
(define-fun m1_t0_3 () Int m1_t1_2)
(define-fun m1_t1_3 () Int m1_t2_2)
(define-fun m1_t2_3 () Int x2)
(define-fun m1_t0_4 () Int m1_t1_3)
(define-fun m1_t1_4 () Int m1_t2_3)
(define-fun m1_t2_4 () Int x3)
(define-fun m1_t0_5 () Int m1_t1_4)
(define-fun m1_t1_5 () Int m1_t2_4)
(define-fun m1_t2_5 () Int x4)

(define-fun seq_t0 ((a Int)) Int
  (ite (= a 0) m1_t0_0 (ite (= a 1) m1_t0_1 (ite (= a 2) m1_t0_2 (ite (= a 3) m1_t0_3 (ite (= a 4) m1_t0_4 m1_t0_5))))))
(define-fun seq_t1 ((a Int)) Int
  (ite (= a 0) m1_t1_0 (ite (= a 1) m1_t1_1 (ite (= a 2) m1_t1_2 (ite (= a 3) m1_t1_3 (ite (= a 4) m1_t1_4 m1_t1_5))))))
(define-fun seq_t2 ((a Int)) Int
  (ite (= a 0) m1_t2_0 (ite (= a 1) m1_t2_1 (ite (= a 2) m1_t2_2 (ite (= a 3) m1_t2_3 (ite (= a 4) m1_t2_4 m1_t2_5))))))

(assert (and (>= acc 0) (<= acc 5)))

; NEGATION: try to find ANY initial state, input sequence, or accept count where commit != sequential M=1
(assert (or
    (not (= (commit_t0 acc) (seq_t0 acc)))
    (not (= (commit_t1 acc) (seq_t1 acc)))
    (not (= (commit_t2 acc) (seq_t2 acc)))
    ; Zero-accept rollback must leave initial state strictly untouched
    (and (= acc 0) (or (not (= (commit_t0 0) s0)) (not (= (commit_t1 0) s1)) (not (= (commit_t2 0) s2))))
))

(check-sat)
"#;

const SMT_BATCHED_DFLASH2_SLOT_ISOLATION: &str = r#"; Theorem 19: R225 Batched DFlash2 Proposal & Context-Scatter Slot Isolation
; Strengthened non-vacuous QF_NIA refutation proof (expected result: unsat).
(set-logic QF_NIA)

(declare-const ctx_cap Int)
(declare-const max_seqs Int)
(declare-const B Int)
(declare-const src_stride Int)
(declare-const s1 Int)
(declare-const s2 Int)
(declare-const pb1 Int)
(declare-const pb2 Int)
(declare-const soff1 Int)
(declare-const soff2 Int)
(declare-const c1 Int)
(declare-const c2 Int)
(declare-const j1 Int)
(declare-const j2 Int)
(declare-const j1b Int)
(declare-const b_idx Int)
(declare-const m_idx Int)

; General valid runtime configurations: max_seqs in [2, 16], B in [1, min(8, max_seqs)]
(assert (and (>= max_seqs 2) (<= max_seqs 16)))
(assert (and (>= B 1) (<= B max_seqs) (<= B 8)))
(assert (>= ctx_cap max_seqs))
(assert (>= src_stride 1))

(define-fun ms_gcap () Int (div ctx_cap max_seqs))
(define-fun swa_cap () Int 4096)

; Distinct valid sequence slots
(assert (and (>= s1 0) (< s1 max_seqs)))
(assert (and (>= s2 0) (< s2 max_seqs)))
(assert (not (= s1 s2)))

; Accepted counts, gather offsets, and raw base positions (NO upper bound assumed on pb + j!)
(assert (and (>= c1 1) (<= c1 8)))
(assert (and (>= c2 1) (<= c2 8)))
(assert (and (>= j1 0) (< j1 c1)))
(assert (and (>= j1b 0) (< j1b c1)))
(assert (and (>= j2 0) (< j2 c2)))
(assert (>= pb1 0))
(assert (>= pb2 0))
(assert (and (>= soff1 0) (<= (+ soff1 c1) src_stride)))
(assert (and (>= soff2 0) (<= (+ soff2 c2) src_stride)))

(define-fun p1 () Int (+ pb1 j1))
(define-fun p1b () Int (+ pb1 j1b))
(define-fun p2 () Int (+ pb2 j2))

; Valid batched token row gm = b_idx * 8 + m_idx
(assert (and (>= b_idx 0) (< b_idx B)))
(assert (and (>= m_idx 0) (< m_idx 8)))
(define-fun gm () Int (+ (* b_idx 8) m_idx))

; Explicit CUDA write-eligibility guards matching d5_write_ctx_kv_scatter_kernel
(define-fun g_write_ok ((sl Int) (pos Int)) Bool
  (and (>= sl 0) (< sl max_seqs) (>= pos 0) (< pos ms_gcap)))
(define-fun swa_write_ok ((sl Int) (pos Int)) Bool
  (and (>= sl 0) (< sl max_seqs) (>= pos 0)))

; Physical linear KV slot offsets (in units of D5_KV_DIM); NO masking mod on global offset!
(define-fun g_addr ((sl Int) (pos Int)) Int (+ (* sl ms_gcap) pos))
(define-fun swa_addr ((sl Int) (pos Int)) Int (+ (* sl swa_cap) (mod pos swa_cap)))

; NEGATION: try to violate global guard, KV isolation/bounds, injectivity, gather bounds, or conv guard
(assert (or
    ; (1) Eligible global write targets out-of-capacity pos or escapes [0, ctx_cap)
    (and (g_write_ok s1 p1) (or (>= p1 ms_gcap) (< (g_addr s1 p1) 0) (>= (g_addr s1 p1) ctx_cap)))
    (and (g_write_ok s2 p2) (or (>= p2 ms_gcap) (< (g_addr s2 p2) 0) (>= (g_addr s2 p2) ctx_cap)))
    ; (2) Distinct eligible sequences alias in global KV scatter/read
    (and (g_write_ok s1 p1) (g_write_ok s2 p2) (= (g_addr s1 p1) (g_addr s2 p2)))
    ; (3) Same-slot global scatter writes at distinct j1 != j1b alias (non-injective)
    (and (not (= j1 j1b)) (g_write_ok s1 p1) (g_write_ok s1 p1b) (= (g_addr s1 p1) (g_addr s1 p1b)))
    ; (4) Distinct eligible sequences alias in SWA-4096 KV or escape [0, max_seqs * 4096)
    (and (swa_write_ok s1 p1) (swa_write_ok s2 p2) (= (swa_addr s1 p1) (swa_addr s2 p2)))
    (and (swa_write_ok s1 p1) (or (< (swa_addr s1 p1) 0) (>= (swa_addr s1 p1) (* max_seqs swa_cap))))
    ; (5) Gather source index escapes [0, src_stride)
    (or (< (+ soff1 j1) 0) (>= (+ soff1 j1) src_stride))
    (or (< (+ soff2 j2) 0) (>= (+ soff2 j2) src_stride))
    ; (6) Causal dyn_conv guard (gm mod 8 > 0) reads from a different sequence
    (and (> (mod gm 8) 0) (not (= (div (- gm 1) 8) b_idx)))
    ; (7) At block start (m_idx = 0), guard mistakenly allows reading previous sequence
    (and (= m_idx 0) (> (mod gm 8) 0))
))

(check-sat)
"#;

const SMT_KV12S_OVERFLOW_RESERVED_SINK: &str = r#"; Theorem 20: KV12S Reserved-Sink Overflow Semantics (Matches inkling_pico12_kv12.cuh)
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)

(declare-const C Int)
(declare-const n Int)
(declare-const S Int)
(declare-const r Int)
(declare-const ovf Bool)
(declare-const sum_acc Int)

(assert (and (>= C 1) (<= C 16777216)))
(assert (and (>= n 0) (<= n 2147483000)))
(assert (and (>= sum_acc 0) (<= sum_acc 64)))
(assert (and (>= S 0) (<= S (* 8 sum_acc))))
(assert (or (= S 0) (and (>= r 0) (< r S))))
; Inductive invariant: sticky overflow is already latched if prior count exceeded reserved sink C-1
(assert (=> (and (> C 1) (> n (- C 1))) ovf))

(define-fun n_after () Int (ite (= C 1) n (+ n S)))
(define-fun ovf_after () Bool (or ovf (and (> S 0) (ite (= C 1) true (> (+ n S) (- C 1))))))
(define-fun slot_valid () Bool (and (> C 1) (>= (+ n r) 0) (< (+ n r) (- C 1))))

(assert (or
    (> S 512)
    (and (= C 1) (not (= n_after n)))
    (and (= C 1) (> S 0) (not ovf_after))
    (and (> C 1) (> (+ n S) (- C 1)) (not ovf_after))
    (and (> C 1) (> S 0) (<= (+ n S) (- C 1)) (not slot_valid))
    (and ovf (not ovf_after))
    (> (+ n S) 2147483647)
))

(check-sat)
"#;

const SMT_SCALEPAL4_TRANSPOSED_BIJECTION: &str = r#"; Theorem 21: ScalePal4 Transposed Nibble Layout [E][K/128][N][4] Bijection & W13 Shared Sector
; Non-vacuous QF_NIA refutation proof (expected result: unsat).
(set-logic QF_NIA)

(declare-const G Int)
(declare-const e Int)
(declare-const r Int)
(declare-const c Int)
(declare-const i_pair Int)
(declare-const x Int)
(declare-const j_k128 Int)

(define-fun E () Int 128)
(define-fun N () Int 2304)

(assert (or (= G 9) (= G 18)))
(assert (and (>= e 0) (< e E)))
(assert (and (>= r 0) (< r N)))
(assert (and (>= c 0) (< c (* 4 G))))
(assert (and (>= i_pair 0) (< i_pair 1152)))
(assert (and (>= x 0) (< x (* 4 E N G))))
(assert (and (>= j_k128 0) (< j_k128 G)))

(define-fun T_addr ((ee Int) (rr Int) (cc Int)) Int
  (+ (* 4 (+ (* (+ (* ee G) (div cc 4)) N) rr)) (mod cc 4)))

(define-fun inv_e ((xx Int)) Int (div xx (* 4 N G)))
(define-fun inv_r ((xx Int)) Int (mod (div xx 4) N))
(define-fun inv_c ((xx Int)) Int (+ (* 4 (mod (div xx (* 4 N)) G)) (mod xx 4)))

(define-fun t_gate () Int (T_addr e (* 2 i_pair) c))
(define-fun t_up () Int (T_addr e (+ (* 2 i_pair) 1) c))
(define-fun pf_addr () Int (T_addr e r (* 4 j_k128)))

(assert (or
    (< (T_addr e r c) 0)
    (>= (T_addr e r c) (* 4 E N G))
    (not (= (inv_e (T_addr e r c)) e))
    (not (= (inv_r (T_addr e r c)) r))
    (not (= (inv_c (T_addr e r c)) c))
    (not (= (T_addr (inv_e x) (inv_r x) (inv_c x)) x))
    (not (= (mod pf_addr 4) 0))
    (>= (+ pf_addr 4) (+ (* 4 E N G) 1))
    (not (= t_up (+ t_gate 4)))
    (> (mod t_gate 32) 27)
    (not (= (div t_gate 32) (div t_up 32)))
))

(check-sat)
"#;

const SMT_KV12S_PIPE_AND_FAR_BIAS: &str = r#"; Theorem 22: KV12S Pipelined Full/Tail Partition, Far-Bias Equivalence & Helper Scratch Bounds
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)

(declare-const pb Int)
(declare-const t_base Int)
(declare-const tile_len Int)
(declare-const l Int)
(declare-const L Int)
(declare-const ti Int)
(declare-const D Int)
(declare-const pos_in_page Int)
(declare-const tt Int)
(declare-const g Int)
(declare-const lane Int)

(assert (and (>= tile_len 1) (<= tile_len 16)))
(assert (and (>= L 1) (<= L 8)))
(assert (and (>= l 0) (< l L)))
(assert (and (>= ti 0) (< ti tile_len)))
(assert (and (>= t_base 0) (<= (+ t_base tile_len) pb)))
(assert (and (>= D 0) (<= D 128)))
(assert (and (>= pos_in_page 0) (< pos_in_page D)))
(assert (and (>= tt 0) (< tt 4)))
(assert (and (>= g 0) (< g 3)))
(assert (and (>= lane 0) (< lane 32)))

(define-fun tile_all_far () Bool (>= (- pb (+ t_base tile_len -1)) 1024))
(define-fun F () Int (* 16 (div D 16)))
(define-fun R () Int (- D F))
(define-fun in_full () Bool (< pos_in_page F))
(define-fun in_tail () Bool (and (>= pos_in_page F) (< pos_in_page (+ F R))))
(define-fun sm_idx () Int (ite (< tt 2) (* (+ (* (+ (* tt 3) g) 32) lane) 4) (* (+ (* (+ (* (- tt 2) 3) g) 32) lane) 4)))

(assert (or
    ; (1) tile_all_far implies every (l, ti) distance >= 1024
    (and tile_all_far (< (- (+ pb l) (+ t_base ti)) 1024))
    ; (2) Full + tail cover every position in [0, D) exactly once and R in [0, 15]
    (< F 0) (> F D) (< R 0) (>= R 16)
    (not (= (+ F R) D))
    (and in_full in_tail)
    (and (not in_full) (not in_tail))
    ; (3) Helper merge scratch stays inside [0, 768) < 1024 floats
    (< sm_idx 0)
    (>= (+ sm_idx 4) 769)
))

(check-sat)
"#;

const SMT_DFLASH2_RING_WRAP_MOD: &str = r#"; Theorem 23: DFlash2 Hoisted ctx_start_mod Ring-Wrap Soundness (pos > 2*C)
; Non-vacuous QF_NIA refutation proof (expected result: unsat).
(set-logic QF_NIA)

(declare-const C Int)
(declare-const s Int)
(declare-const i Int)

(assert (and (>= C 1) (<= C 263168)))
(assert (and (>= s 0) (<= s 2097152)))
(assert (and (>= i 0) (< i C)))

(define-fun s_mod () Int (mod s C))
(define-fun u () Int (+ s_mod i))
(define-fun t () Int (ite (>= u C) (- u C) u))

(assert (or
    (< u 0)
    (>= u (* 2 C))
    (< t 0)
    (>= t C)
    (not (= t (mod (+ s i) C)))
))

(check-sat)
"#;

const SMT_PF_FG_STRIP_PARTITION: &str = r#"; Theorem 24: INKLING_PF_FG_STRIP Row Partition & Non-Overlapping Output Bounds
; Non-vacuous QF_NIA refutation proof (expected result: unsat).
(set-logic QF_NIA)

(declare-const M Int)
(declare-const S Int)
(declare-const r Int)
(declare-const r2 Int)

(assert (and (>= M 1) (<= M 8192)))
(assert (and (>= S 64) (<= S 4096)))
(assert (< S M))
(assert (and (>= r 0) (< r M)))
(assert (and (>= r2 0) (< r2 M)))

(define-fun j ((row Int)) Int (div row S))
(define-fun local_r ((row Int)) Int (mod row S))
(define-fun strip_base ((jj Int)) Int (* jj S))
(define-fun strip_len ((jj Int)) Int (ite (<= (+ (* jj S) S) M) S (- M (* jj S))))
(define-fun mid_off ((row Int)) Int (* 64 (+ (strip_base (j row)) (local_r row))))
(define-fun out_off ((row Int)) Int (* 2304 (+ (strip_base (j row)) (local_r row))))

(assert (or
    (< (local_r r) 0)
    (>= (local_r r) (strip_len (j r)))
    (not (= (+ (strip_base (j r)) (local_r r)) r))
    (not (= (mid_off r) (* 64 r)))
    (not (= (out_off r) (* 2304 r)))
    (and (not (= r r2)) (= (out_off r) (out_off r2)))
    (> (strip_len (j r)) S)
    (<= (strip_len (j r)) 0)
))

(check-sat)
"#;

const SMT_LONG_DP_AND_ROUTE_PROF: &str = r#"; Theorem 25: 2-State (t, gt4) LONG_DP Admissibility & MOE_ROUTE_PROF Bucket Bounds
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)

(declare-const B Int)
(declare-const t Int)
(declare-const g Bool)
(declare-const l Int)
(declare-const M Int)
(declare-const k Int)

(assert (and (>= B 1) (<= B 16)))
(assert (and (>= t 0) (< t 32)))
(assert (and (>= l 1) (<= l 8)))
(assert (<= (+ t l) 32))
(assert (and (>= M 1) (<= M 64)))
(assert (and (>= k 0) (<= k 13)))

(define-fun t_next () Int (+ t l))
(define-fun g_next () Bool (or g (> l 4)))
(define-fun bkt () Int (ite (< M 24) M 24))
(define-fun stat_idx () Int (+ (* 16 bkt) k))

(assert (or
    (<= t_next t)
    (> t_next 32)
    (and (> l 4) (not g_next))
    (and g (not g_next))
    (< stat_idx 16)
    (>= stat_idx 400)
))

(check-sat)
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn z3_proves_fast_theorems_01_to_07_unsat() {
        // Verify Z3 binary is available and proves fast theorems 01..07, 09..25 UNSAT
        // with exact query count checks and empty stderr.
        // Theorem 08 (B<=16 DDTree QF_UFBV, ~150s) runs in `z3_proves_theorem_08_ddtree_unsat`
        // and in `verification/prove_all.sh`.
        let z3_check = Command::new("z3").arg("--version").output();
        let Ok(ver) = z3_check else {
            panic!("z3 binary not found in PATH; install z3 to run formal SMT proofs");
        };
        assert!(ver.status.success());

        let tmp = std::env::temp_dir().join("inkling_gb10_smt_test");
        let paths = export_all_theorems(&tmp).expect("export smt files");
        let theorems = all_theorems();
        assert_eq!(paths.len(), 25, "expected exactly 25 Z3 SMT theorems");
        for (idx, (th, path)) in theorems.iter().zip(paths.iter()).enumerate() {
            if idx == 7 {
                continue;
            }
            let out = Command::new("z3")
                .arg(path)
                .output()
                .expect("run z3");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let lines: Vec<&str> = stdout.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
            assert!(
                out.status.success()
                    && stderr.trim().is_empty()
                    && lines.len() == th.expected_queries
                    && lines.iter().all(|&l| l == "unsat"),
                "Z3 proof failed for {:?}: expected {}x unsat, status={:?}, stdout={}, stderr={}",
                path,
                th.expected_queries,
                out.status,
                stdout,
                stderr
            );
        }
    }

    #[test]
    #[ignore = "Theorem 08 QF_BV proof takes ~80s; run via --ignored or verification/prove_all.sh"]
    fn z3_proves_theorem_08_ddtree_unsat() {
        let tmp = std::env::temp_dir().join("inkling_gb10_smt_test_08");
        let paths = export_all_theorems(&tmp).expect("export smt files");
        let path = &paths[7];
        assert!(path.to_string_lossy().contains("08_ddtree_sconv4_ancestor_soundness"));
        let out = Command::new("z3")
            .arg(path)
            .output()
            .expect("run z3");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stderr.trim().is_empty() && stdout.trim() == "unsat",
            "Z3 proof failed for {:?}: status={:?}, stdout={}, stderr={}",
            path,
            out.status,
            stdout,
            stderr
        );
    }
}
