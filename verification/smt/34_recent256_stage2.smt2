; Theorem 34: Request-local recent-256 cold vocab & Stage-2 merge bounds
; Non-vacuous QF_UFLIA refutation proof (expected result: unsat).
(set-logic QF_UFLIA)
(declare-fun hot (Int) Bool)
(declare-const n Int) (declare-const t Int) (declare-const p Int)
(declare-const a Int) (declare-const x Int) (declare-const y Int)
(declare-const h Int) (declare-const seen Bool)

(define-fun cold ((u Int)) Bool
  (and (<= 0 u) (< u 200058) (not (hot u))))

(assert (and (<= 0 n 256) (<= 0 t 255) (<= 0 p 6)
             (<= 0 a 1535) (hot h)
             (=> (> n 0)
                 (and (cold y) (=> (= x y) seen)))))

(define-fun add () Bool
  (and (< n 256) (cold x) (not seen)))
(define-fun nn () Int (+ n (ite add 1 0)))

(declare-const won Int) (declare-const i Int)
(declare-const j Int) (declare-const r Int)
(declare-const s Int)

(assert (and (<= 0 won 200057) (<= 0 i 200057)
             (<= 0 j 200057) (distinct j won) (>= s 0)))

(define-fun left () Int (ite (= i won) (- 1) r))

(define-fun bad () Bool
 (or
  (and (= i won)
       (or (> left s) (and (= left s) (< i j))))
  (> nn 256)
  (> (+ 1536 nn) 2048)
  (> (+ 6 (ite (< t nn) 1 0)) 8)
  (>= (+ (* p 256) t) 1792)
  (>= (+ (* p 1536) a) 10752)
  (>= (div a 256) 6)
  (distinct a (+ (mod a 256) (* 256 (div a 256))))
  (and add
       (or (= x h)
           (and (> n 0) (= x y))
           (>= (+ (* x 2304) 2303)
               (* 200058 2304))))))

(assert bad)
(check-sat)
