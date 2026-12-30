; Theorem 37: d5_linear_nvfp4<32,2> dispatch tails, alignment & buffer bounds
; Non-vacuous QF_NIA refutation proof (expected result: unsat).
(set-logic QF_NIA)
(declare-const M Int) (declare-const m Int)
(declare-const K Int) (declare-const N Int)
(declare-const b Int) (declare-const r Int)

(assert (and (<= 17 M 64) (<= 0 m) (< m M)
             (<= 0 r) (< r N) (<= N 6912)
             (or (= K 2304) (= K 4096) (= K 6912))
             (<= 0 b) (< (* 16 b) K)))

(define-fun o () Int (* 32 (div m 32)))
(define-fun ch () Int
  (ite (< (- M o) 32) (- M o) 32))
(define-fun X () Int (+ (* 2 m K) (* 32 b)))
(define-fun W () Int (+ (* r (div K 2)) (* 8 b)))

(define-fun bad () Bool
 (or
  (>= (- m o) ch)
  (> ch (ite (<= ch 16) 16 32))
  (> (+ o ch) M)
  (distinct (mod X 16) 0)
  (distinct (mod W 8) 0)
  (> (+ X 32) (* 2 M K))
  (> (+ W 8) (* N (div K 2)))
  (>= (+ (* r (div K 16)) b) (* N (div K 16)))
  (>= (+ (* m N) r) (* M N))
  (> (* M 6912) 442368)))

(assert bad)
(check-sat)
