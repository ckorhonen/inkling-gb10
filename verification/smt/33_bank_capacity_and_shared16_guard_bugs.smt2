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
