; Theorem 20: KV12S Reserved-Sink Overflow Semantics (Matches inkling_pico12_kv12.cuh)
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
