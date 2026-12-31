; Premise-satisfiability witness for Theorem 38 (expected: sat).
(set-logic QF_LIA)
(declare-const M Int) (declare-const off Int)
(declare-const n Int) (declare-const i Int)
(declare-const c Int) (declare-const t Int)
(declare-const chunk Bool)

; Non-chunked G4 assumes distinct top-8 experts per token.
(assert (and (<= 2 M 64) (<= 0 off) (<= (+ off n) (* 8 M))
             (or chunk (and (<= M 4) (<= n M)))
             (<= 0 i) (< i n) (<= 0 c) (< (* 4 c) n)
             (<= 0 t 3) (< (+ (* 4 c) t) n)))

(assert (and chunk (= M 64) (= off 451) (= n 61) (= i 60) (= c 15) (= t 0)))
(check-sat)
