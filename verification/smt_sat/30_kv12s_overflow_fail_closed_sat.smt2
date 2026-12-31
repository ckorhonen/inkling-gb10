(set-logic QF_LIA)
; Live forward_token, valid position, one global write, initially clear.
; 112 BF16 exponents 127 and 16 exponents 113 give 16 escapes.
; INKLING_TEST_KV12S_SPILL_CAP=1. No unrelated CUDA errors.
(declare-const k Bool)
(declare-const d Bool)
(declare-const h Bool)
(declare-const cap Int)
(declare-const logits Bool)
(declare-const argmax Bool)
(declare-const hostLogits Bool)
(declare-const lastError Int)
(define-fun escapes () Int (ite (>= (- 127 113) 14) 16 0))
(define-fun f () Int (ite (and k d (> escapes 15) (<= cap 1)) 1 0))
(define-fun waits () Bool (and logits (or argmax hostLogits)))
; R:2921-23,2943-46. A stream wait alone does not inspect f.
(define-fun rc () Int (ite logits lastError 0))
(assert (and k d h (= cap 1) (= lastError 0)))
(assert (and logits argmax (not hostLogits)))
(assert (and k (distinct f 0) (= rc 0)))
(check-sat)
(get-value (k d h cap escapes f logits argmax hostLogits waits lastError rc))
(exit)
