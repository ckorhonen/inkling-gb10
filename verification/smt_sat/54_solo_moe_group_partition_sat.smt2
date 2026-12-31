(set-logic QF_LIA)
(declare-const g Int)
(declare-const t Int)
(assert (and (= g 3) (= t 2) (< t g)))
; Broken split excludes size three from the large kernel.
(assert (not (or (and (<= g 2) (< t 2)) (and (> g 3) (< t 8)))))
(check-sat)
(get-value (g t))
