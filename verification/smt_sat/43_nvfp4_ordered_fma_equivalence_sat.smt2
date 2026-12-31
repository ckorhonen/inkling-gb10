; Premise-satisfiability witness for Theorem 43 (expected: sat).
(set-logic QF_UFBV)
(define-sort F () (_ BitVec 32))
(declare-fun fma (F F F) F)
(declare-fun w ((_ BitVec 5)) F)
(declare-fun x ((_ BitVec 5)) F)
(declare-const acc F) (declare-const s0 F) (declare-const s1 F)

(assert (and (= acc #x3f800000) (= s0 #x3f000000) (= s1 #x40000000)
             (distinct (w #b00000) (w #b00001))
             (distinct (x #b01111) (x #b10000))))
(check-sat)
