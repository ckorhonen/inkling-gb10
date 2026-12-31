; Theorem 41: D5 zero padding and first invalid confidence stop the copy
; Non-vacuous QF_UFLIA refutation proof (expected result: unsat).
(set-logic QF_UFLIA)
(declare-const B Int) (declare-const trim Bool)
(declare-const cap Int) (declare-const j Int)
; good(k) means finite and not jointly zero before padding.
(declare-fun good (Int) Bool)
(assert (and (<= 1 B 8) (<= 1 cap 8) (<= 0 j 6)))

; trim includes the NVFP4 and MMA predicates. cap is already clamped.
(define-fun D () Int (ite (and trim (>= B 6)) 3 7))
(define-fun ok ((k Int)) Bool (and (< k D) (good k)))
(define-fun step ((v Int)) Int
  (ite (and (< v cap) (ok (- v 1))) (+ v 1) v))
(define-fun len () Int (step (step (step (step (step (step (step 1))))))))
(define-fun bad () Bool
 (or (not (<= 1 len cap)) (> len (+ D 1))
     (and (< (+ j 1) len) (not (ok j)))
     (and (< len cap) (ok (- len 1)))
     (and (= D 3) (or (> len 4) (> (* 3 B) 32)))
     (and (= D 7) (>= B 5) (<= (* 7 B) 32))
     (> (* 7 B) 56)))

(assert bad)
(check-sat)
