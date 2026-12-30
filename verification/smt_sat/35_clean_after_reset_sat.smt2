; Premise-satisfiability witness for Theorem 35 (expected: sat).
(set-logic QF_LIA)
(declare-const s Int) (declare-const a Int)
(declare-const e Int)
(declare-const c Bool) (declare-const z Bool)
(declare-const live Bool)

(assert (and (<= 0 s 15) (<= 0 a 15) (<= 0 e 4)
             (=> c (and z (not live)))
             (=> (= e 0) (not live))))

(define-fun hit () Bool (= s a))
(define-fun take () Bool
  (and hit (or (= e 1) (= e 3) (= e 4))))

(assert (=> take (not live)))

(define-fun skip () Bool (and hit (= e 1) c))

(assert skip)
(check-sat)
