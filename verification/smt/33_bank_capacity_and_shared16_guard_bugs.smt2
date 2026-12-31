; Theorem 33: Concrete Guard Bug Witnesses Found in Track C1 Audit
;   Scope 1 (sat): pf->d_bank is allocated with capacity 4 ([4, PF_MAX, 2304]), yet
;                  prefill_chunk_impl:5134 and pf_run_visit:4670,4984 guard with bank_n <= 8,
;                  allowing bank_n in [5, 8] to pass and read OOB.
;   Scope 2 (sat): INKLING_MS_SHARED16=1 with INKLING_MS_SPEC_ADAPTIVE=0 sets def_hi=7
;                  (server.rs:279) while bypassing allocate_ms_spec_lengths_shared16 (server.rs:2162),
;                  allowing B=8 with l=8 => T=64 > 16!
;   Scope 3 (unsat): Fixed guards (bank_n <= 4; def_hi gated on adaptive_spec) eliminate both.
(set-logic QF_NIA)

; --- Scope 1: d_bank[4] vs bank_n <= 8 OOB witness (expected: sat) ---
(push 1)
(define-const D_BANK_CAP Int 4)
(declare-const bank_n Int)
(assert (and (>= bank_n 0) (<= bank_n 8)))
(assert (> bank_n D_BANK_CAP))
(check-sat)
(pop 1)

; --- Scope 2: INKLING_MS_SHARED16=1 + adaptive_spec=false => T=64 > 16 witness (expected: sat) ---
(push 1)
(declare-const shared16 Int)
(declare-const adaptive_spec Bool)
(declare-const B Int)
(define-fun def_hi () Int (ite (> shared16 0) 7 0))
(define-fun use_shared16_alloc () Bool (and adaptive_spec (> shared16 0) (>= B 2)))
(define-fun T_total () Int (ite use_shared16_alloc 16 (* B (+ 1 def_hi))))

(assert (= shared16 1))
(assert (not adaptive_spec))
(assert (= B 8))
(assert (> T_total 16))
(check-sat)
(pop 1)

; --- Scope 3: Hardened guards eliminate both violations (expected: unsat) ---
(push 1)
(define-const D_BANK_CAP Int 4)
(declare-const bank_n Int)
(declare-const shared16 Int)
(declare-const adaptive_spec Bool)
(declare-const B Int)
(assert (and (>= bank_n 0) (<= bank_n D_BANK_CAP)))
(assert (and (>= shared16 0) (<= shared16 2)))
(assert (and (>= B 2) (<= B 8)))
(define-fun def_hi_fixed () Int (ite (and adaptive_spec (> shared16 0)) 7 0))
(define-fun use_shared16_fixed () Bool (and adaptive_spec (> shared16 0) (>= B 2)))
(define-fun T_fixed () Int (ite use_shared16_fixed 16 (* B (+ 1 def_hi_fixed))))
(assert (or
    (> bank_n D_BANK_CAP)
    (and (> shared16 0) (> T_fixed 16))
))
(check-sat)
(pop 1)

; --- Scope 4: R251 BUDGET_C68 conflict guard & B=5/6..8/9 isolation (expected: unsat) ---
(push 1)
(declare-const s16 Int)
(declare-const b68_raw Int)
(declare-const B2 Int)
(declare-const adap Bool)
(declare-const expl Bool)
(assert (and (>= s16 0) (<= s16 2)))
(assert (or (= b68_raw 0) (= b68_raw 24) (= b68_raw 28) (= b68_raw 32)))
(assert (and (>= B2 1) (<= B2 12)))
; Conflicting SHARED16 > 0 disables BUDGET_C68
(define-fun b68_eff () Int (ite (> s16 0) 0 b68_raw))
(define-fun use_b68 () Bool
  (and (> b68_eff 0) adap (not expl) (>= B2 6) (<= B2 8)))
; Per-seq cap is 4 under BUDGET_C68, and ineligible B2 in [6,8] without s16 drops to 0 (direct)
(define-fun max_l_seq () Int (ite use_b68 4 8))
(assert (or
    (and (> s16 0) (> b68_eff 0))
    (and use_b68 (or (< B2 6) (> B2 8)))
    (and use_b68 (not adap))
    (and use_b68 expl)
    (and use_b68 (> max_l_seq 4))
    (and (> b68_eff 0) (<= B2 5) use_b68)
    (and (> b68_eff 0) (>= B2 9) use_b68)
))
(check-sat)
(pop 1)
