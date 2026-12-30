; Theorem 24: INKLING_PF_FG_STRIP Row Partition & Non-Overlapping Output Bounds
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
