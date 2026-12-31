; Premise-satisfiability witness for Theorem 39 (expected: sat).
(set-logic QF_BV)
(declare-const gate (_ BitVec 128))
(declare-const up (_ BitVec 128))
(declare-const i (_ BitVec 5))

(assert (and (= i #b11111) (= ((_ extract 127 124) gate) #xa)
             (= ((_ extract 127 124) up) #x5)))
(check-sat)
