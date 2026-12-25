; Theorem 5: Cauchy-Schwarz Certified FP8 lm_head Exact Argmax Soundness
; Proves by refutation over Real Arithmetic (QF_LRA) (expected result: unsat).
(set-logic QF_LRA)

(declare-const exact_star Real)
(declare-const approx_star Real)
(declare-const rad_star Real)

(declare-const exact_k Real)
(declare-const approx_k Real)
(declare-const rad_k Real)

; Non-negative Cauchy-Schwarz error radii: rad = ||W_bf16 - W_fp8||_2 * ||x||_2 >= 0
(assert (>= rad_star 0.0))
(assert (>= rad_k 0.0))

; Valid error envelopes for both the true argmax row r* and any competing row k
(assert (<= (- exact_star approx_star) rad_star))
(assert (<= (- approx_star exact_star) rad_star))
(assert (<= (- exact_k approx_k) rad_k))
(assert (<= (- approx_k exact_k) rad_k))

; r* is the true BF16 argmax (beats or ties every competing row k)
(assert (>= exact_star exact_k))

; NEGATION: could r*'s certified upper bound EVER fall strictly below k's certified lower bound
; (which is the ONLY way r* could be pruned by the certified FP8 pass-1 filter)?
(assert (< (+ approx_star rad_star) (- approx_k rad_k)))

(check-sat)
