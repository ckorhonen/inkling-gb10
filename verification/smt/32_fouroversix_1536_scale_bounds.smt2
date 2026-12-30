; Theorem 32: FourOverSix 1536 = 6*256 MAE Scale Bounds (Non-Clipping Proof)
; Models pf_quant_to_nvfp4_row_kernel (kernels/sm121/inkling_prefill.cu:2454-2510).
;   Scope 1 (unsat): Under RS_DENOM = 1536 = 6*256, for ALL 0 < rm and 0 <= bmax <= rm:
;                    - 6-candidate scale = bmax / (6 * rs) = 256 * (bmax / rm) <= 256 <= 448 (UE4M3 max)
;                    - 4-candidate scale = bmax / (4 * rs) = 384 * (bmax / rm) <= 384 <= 448 (UE4M3 max)
;                    - Chosen MAE = min(mae4, mae6) <= mae6
;   Scope 2 (sat):   Legacy RS_DENOM = 2688 = 6*448 saturates/clips the 4-candidate E4M3 scale
;                    whenever bmax / rm > 2/3 (witness: bmax = rm => 672 > 448).
(set-logic QF_NRA)

; --- Scope 1: 1536 non-clipping & MAE dominance (expected: unsat) ---
(push 1)
(declare-const rm Real)
(declare-const bmax Real)
(declare-const mae4 Real)
(declare-const mae6 Real)

(assert (> rm 0.0))
(assert (and (>= bmax 0.0) (<= bmax rm)))
(assert (and (>= mae4 0.0) (>= mae6 0.0)))

(define-fun rs_1536 () Real (/ rm 1536.0))
(define-fun sc6 () Real (/ bmax (* 6.0 rs_1536)))
(define-fun sc4 () Real (/ bmax (* 4.0 rs_1536)))
(define-fun chosen_mae () Real (ite (< mae4 mae6) mae4 mae6))

(assert (or
    (< sc6 0.0) (> sc6 256.0) (> sc6 448.0)
    (< sc4 0.0) (> sc4 384.0) (> sc4 448.0)
    (> chosen_mae mae6)
    (> chosen_mae mae4)
))
(check-sat)
(pop 1)

; --- Scope 2: Legacy 2688 4-candidate E4M3 clipping witness (expected: sat) ---
(push 1)
(declare-const rm Real)
(declare-const bmax Real)
(assert (> rm 0.0))
(assert (= bmax rm))
(define-fun rs_2688 () Real (/ rm 2688.0))
(define-fun sc4_legacy () Real (/ bmax (* 4.0 rs_2688)))
(assert (> sc4_legacy 448.0))
(check-sat)
(pop 1)
