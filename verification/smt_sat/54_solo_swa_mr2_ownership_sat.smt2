(set-logic QF_LIA)
(declare-const m Int)
(declare-const q Int)
(assert (and (= m 5) (= q (- m 1))))
; A floor-divided grid drops the last odd row.
(assert (>= (* 3 (div q 2)) (* 3 (div m 2))))
(check-sat)
(get-value (m q))
