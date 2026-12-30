; Theorem 35: clean_after_reset slot isolation across reset/admit/release/solo/fail
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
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
(define-fun C () Bool (or (= e 0) (and c (not take))))
(define-fun reset () Bool (and hit (= e 1) (not c)))
(define-fun readZero () Bool (or reset z))

(define-fun Z () Bool
  (ite (= e 0) true (ite take false z)))

(define-fun L () Bool
  (ite (= e 0) false
       (ite hit (or (= e 1) (= e 3)) live)))

(define-fun bad () Bool
 (or
  (and hit (= e 1) (not readZero))
  (and C (or L (not Z)))
  (and take C)
  (and (not hit) (> e 0)
       (or (distinct c C) (distinct z Z)
           (distinct live L)))))

(assert bad)
(check-sat)
