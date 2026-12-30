; Theorem 31: Softcap 30*tanh(dot/30) Tie-Collapse Witness & Argmax Tie-Break Parity
; Captures the exact divergence between:
;   - Exhaustive scalar/batched heads (inkling_runtime.cu:1066,1272; inkling_batch_verify.cu:3025,3032):
;     apply 30*tanh(dot/30) FIRST, then strict-`>` argmax (no lowest-index tie-break).
;   - Certified INT6/INT4 batched head (inkling_batch_verify.cu:3960-4050):
;     compare raw pre-softcap FP32 dot products with lowest-index tie-break.
; IEEE-754 thresholds verified via Python struct pack/unpack:
;   FP32: 30.0f * tanhf(z / 30.0f) == 30.0f for all z >= 270.327408 (int z >= 271)
;   BF16: bf16(30.0f * tanhf(z / 30.0f)) == 30.0 for all z >= 102.987957 (int z >= 103)
;   Scope 1 (sat):   Tie-collapse witness where distinct raw dots z1 < z2 collapse to the
;                    same capped FP32 value 30.0, reversing/breaking argmax vs raw dot order!
;   Scope 2 (unsat): Required parity condition: if BOTH heads apply the same monotone
;                    softcap(z) AND break ties by lowest token index, they agree on argmax
;                    for every pair (z_a, a) vs (z_b, b).
(set-logic QF_LIRA)

; --- Scope 1: Softcap tie-collapse witness (expected: sat) ---
(push 1)
(declare-const z_a Real)
(declare-const z_b Real)
(declare-const idx_a Int)
(declare-const idx_b Int)
(define-fun sc_f32_sat ((z Real)) Real (ite (>= z 271.0) 30.0 z))

; Token idx_a = 10 has smaller raw dot 271, token idx_b = 500 has larger raw dot 290
(assert (= idx_a 10))
(assert (= idx_b 500))
(assert (= z_a 271.0))
(assert (= z_b 290.0))
; Raw pre-softcap winner is idx_b (z_b > z_a), but post-softcap FP32 values TIE at 30.0,
; so lowest-index post-softcap argmax picks idx_a = 10 != 500!
(assert (> z_b z_a))
(assert (= (sc_f32_sat z_a) (sc_f32_sat z_b)))
(assert (< idx_a idx_b))
(check-sat)
(pop 1)

; --- Scope 2: Soundness requirement under identical post-softcap + lowest-id tie-break (expected: unsat) ---
(push 1)
(declare-const s_a Real)
(declare-const s_b Real)
(declare-const ia Int)
(declare-const ib Int)
(assert (not (= ia ib)))

(define-fun beats ((va Real) (a Int) (vb Real) (b Int)) Bool
  (or (> va vb) (and (= va vb) (< a b))))

; Two implementations using the same post-softcap scores (s_a, s_b) and lowest-id rule
; cannot disagree (totality + antisymmetry + strict weak order).
(assert (or
    (and (beats s_a ia s_b ib) (beats s_b ib s_a ia))
    (and (not (beats s_a ia s_b ib)) (not (beats s_b ib s_a ia)))
))
(check-sat)
(pop 1)
