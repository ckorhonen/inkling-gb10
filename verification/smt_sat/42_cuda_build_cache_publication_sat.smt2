; Premise-satisfiability witness for Theorem 42 (expected: sat).
(set-logic QF_LIA)
(declare-const old Int) (declare-const want Int)
(declare-const obj Int) (declare-const stale Bool)
(declare-const more Bool) (declare-const othersOK Bool)
(declare-const cc Bool) (declare-const mv Bool)
(declare-const stampOK Bool) (declare-const ar Bool)
(declare-const libmv Bool)
; One arbitrary object, a coherent old stamp (0 = absent), one writer.
(assert (and (<= 0 old) (> want 0)
             (=> (> old 0) (= obj old))
             (=> (not more) othersOK)))

(assert (and (= old 1) (= want 2) cc mv more (not othersOK)))
(check-sat)
