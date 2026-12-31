; Premise-satisfiability witness for Theorem 41 (expected: sat).
(set-logic QF_UFLIA)
(declare-const B Int) (declare-const trim Bool)
(declare-const cap Int) (declare-const j Int)
; good(k) means finite and not jointly zero before padding.
(declare-fun good (Int) Bool)
(assert (and (<= 1 B 8) (<= 1 cap 8) (<= 0 j 6)))

(assert (and (= B 8) trim (= cap 8) (= j 3)
             (good 0) (good 1) (good 2) (good 3)))
(check-sat)
