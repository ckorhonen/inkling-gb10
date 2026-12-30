; Theorem 36: d5_hot_vocab<4> SMEM s_min_* disjoint ownership & min-tracking
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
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

(define-fun q () Int
  (+ (* 56 i) (* 8 j) (div k 32)))
(define-fun r () Int (+ (* 16 q) u))
(define-fun mn () Int (ite (< x a) x a))
(define-fun slot () Int (ite (< x a) w v))

(define-fun bad () Bool
 (or
  (>= q 224) (>= r 3584)
  (distinct (div r 16) q)
  (distinct (mod r 16) u)
  (distinct (div q 56) i)
  (distinct (mod (div q 8) 7) j)
  (distinct (mod q 8) (div k 32))
  (>= (+ 7168 (* 2 224) q) 7840)
  (> mn b) (> mn x) (> mn a)
  (< slot 0) (> slot w)
  (distinct mn (ite (= slot w) x a))
  (and (= x a) (distinct slot v))))

(assert bad)
(check-sat)
