; Premise-satisfiability witness for Theorem 37 (expected: sat).
(set-logic QF_NIA)
(declare-const M Int) (declare-const m Int)
(declare-const K Int) (declare-const N Int)
(declare-const b Int) (declare-const r Int)

(assert (and (<= 17 M 64) (<= 0 m) (< m M)
             (<= 0 r) (< r N) (<= N 6912)
             (or (= K 2304) (= K 4096) (= K 6912))
             (<= 0 b) (< (* 16 b) K)))

(assert (and (= M 33) (= m 32) (= K 6912) (= b 431)))
(check-sat)
