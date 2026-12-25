; Theorem 5: Cauchy-Schwarz Certified FP8 & NVFP4 Block-16 lm_head Exact Argmax Soundness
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
