(set-logic QF_LIA)
(declare-const m Int)
(declare-const r Int)
(declare-const w Int)
(assert (and (= m 6) (= r 5) (= w 11)))
; Wrong allocation of 12*m floats with a fixed row stride of eight.
(assert (>= (+ (* 8 w) r) (* 12 m)))
(check-sat)
(get-value (m r w))
