; Theorem 38: NVFP4 W13/W2 MAX_G=4 group partition and slot bounds
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)
(declare-const M Int) (declare-const off Int)
(declare-const n Int) (declare-const i Int)
(declare-const c Int) (declare-const t Int)
(declare-const chunk Bool)

; Non-chunked G4 assumes distinct top-8 experts per token.
(assert (and (<= 2 M 64) (<= 0 off) (<= (+ off n) (* 8 M))
             (or chunk (and (<= M 4) (<= n M)))
             (<= 0 i) (< i n) (<= 0 c) (< (* 4 c) n)
             (<= 0 t 3) (< (+ (* 4 c) t) n)))

(define-fun lim () Int (ite (or chunk (< n 4)) n 4))
(define-fun cnt ((q Int)) Int
  (ite (< (- lim (* 4 q)) 4) (- lim (* 4 q)) 4))
(define-fun q () Int (div i 4))
(define-fun r () Int (mod i 4))
(define-fun j () Int (+ (* 4 c) t))

(define-fun bad () Bool
 (or (distinct lim n) (not (<= 1 (cnt c) 4)) (>= t (cnt c))
     (>= q (div (+ n 3) 4)) (>= r (cnt q))
     (distinct (+ (* 4 q) r) i)
     (>= (+ off j) (* 8 M)) (>= (+ off j) 512)
     (and (= i j) (or (distinct c q) (distinct t r)))
     (distinct (< (+ (* 4 c) 4) lim) (< (+ c 1) (div (+ n 3) 4)))))

(assert bad)
(check-sat)
