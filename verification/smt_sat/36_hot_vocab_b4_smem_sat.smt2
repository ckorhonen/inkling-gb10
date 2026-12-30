; Premise-satisfiability witness for Theorem 36 (expected: sat).
(set-logic QF_LIA)
(declare-const i Int) (declare-const j Int)
(declare-const k Int) (declare-const u Int)
(declare-const v Int) (declare-const w Int)
(declare-const a Int) (declare-const b Int)
(declare-const x Int)

(assert (and (<= 0 i 3) (<= 0 j 6)
             (<= 0 k 255) (<= 0 u 15)
             (<= 1 w 15) (<= 0 v) (< v w)
             (<= a b)))

(assert (and (= i 3) (= j 6) (= k 224) (= w 15) (= x a)))
(check-sat)
