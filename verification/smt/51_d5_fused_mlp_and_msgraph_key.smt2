; Theorem 51: D5 fused MMA tile partition, row isolation and MS graph key.
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)
; A scheduled output lane and an arbitrary requested element.
(declare-const B Int) (declare-const U Int)
(declare-const y Int) (declare-const m Int)
(declare-const x Int) (declare-const w Int)
(declare-const g Int) (declare-const t Int)
(declare-const h Int) (declare-const j Int)
(declare-const k Int) (declare-const a Int)
(declare-const r Int) (declare-const c Int)
(define-fun M () Int (* 8 B))
(define-fun base ((v Int)) Int
 (ite (= U 1) v (ite (= U 2) (* 2 v) (* 4 v))))
(define-fun by ((v Int)) Int
 (ite (= U 1) v (ite (= U 2) (div v 2) (div v 4))))
(assert (and (<= 2 B 8)
 (or (and (= B 2) (= U 1)) (and (> B 2) (= U 2))
     (and (> B 4) (= U 4)))
 (<= 0 y) (< (* 16 (base y)) M) (<= 0 m) (< m U)
 (<= 0 x 215) (<= 0 w 3) (<= 0 g 7) (<= 0 t 3)
 (<= 0 h 1) (<= 0 j 1) (<= 0 k 143) (<= 0 a 1)
 (<= 0 r) (< r M) (<= 0 c 6911)))

; Two valid requests in one immutable cache generation.
(declare-const T Int) (declare-const P Int) (declare-const G Int)
(declare-const S Int) (declare-const L Int) (declare-const Q Int)
(declare-const T2 Int) (declare-const P2 Int) (declare-const G2 Int)
(declare-const S2 Int) (declare-const L2 Int) (declare-const Q2 Int)
(define-fun legal ((n Int) (p Int) (f Int) (s Int) (l Int) (q Int)) Bool
 (and (<= 1 p 16) (<= p n 64) (<= n (* 8 p))
      (or (and (= f 0) (<= n (* 4 p)))
          (and (= f 1) (>= n (+ p 4))))
      (<= 0 s 2) (<= 0 l 1) (<= 0 q 1)))
(define-fun key ((n Int) (p Int) (f Int) (s Int) (l Int) (q Int)) Int
 (+ (* 384 (- n 1)) (* 24 (- p 1)) (* 12 f) (* 4 s) (* 2 l) q))
(define-fun id () Int (key T P G S L Q))
(assert (and (legal T P G S L Q) (legal T2 P2 G2 S2 L2 Q2)
             (= id (key T2 P2 G2 S2 L2 Q2))))
; Prior attempts, retained count, prior charged bytes, next charge.
(declare-const n Int) (declare-const kept Int)
(declare-const used Int) (declare-const cost Int)
(assert (and (<= 0 kept n) (< n 192)
             (<= 0 used (* 4194304 kept)) (<= 0 cost 4194304)))

(define-fun z () Int (+ (base y) m))
(define-fun row () Int (+ (* 16 z) (* 8 h) g))
(define-fun col () Int (+ (* 32 x) (* 8 w) (* 2 t) j))
(define-fun live () Bool (< row M))
(define-fun out () Int (+ (* 6912 row) col))
(define-fun wr () Int (+ (* 32 x) (* 8 w) g))
(define-fun wb () Int (+ (* 1152 wr) (* 8 k) (* 4 a) t))
(define-fun xb () Int (+ (* 4608 row) (* 32 k) (* 16 a) (* 4 t)))
(define-fun rz () Int (div r 16))
(define-fun ry () Int (by rz))
(define-fun rm () Int (- rz (base ry)))
(define-fun bad () Bool
 (or
  ; Unique inverse for every producer, including the store address.
  (distinct (by z) y) (distinct (- z (base (by z))) m)
  (distinct (div out 6912) row) (distinct (mod out 6912) col)
  (distinct (div row 16) z) (distinct (mod (div row 8) 2) h)
  (distinct (mod row 8) g) (distinct (div col 32) x)
  (distinct (mod (div col 8) 4) w) (distinct (mod (div col 2) 4) t)
  (distinct (mod col 2) j)
  ; Every requested row and column has a launched owner.
  (not (<= 0 ry)) (>= (* 16 (base ry)) M) (< rm 0) (>= rm U)
  (distinct r (+ (* 16 (+ (base ry) rm)) (* 8 (mod (div r 8) 2)) (mod r 8)))
  (not (<= 0 (div c 32) 215))
  (distinct c (+ (* 32 (div c 32)) (* 8 (mod (div c 8) 4))
                 (* 2 (mod (div c 2) 4)) (mod c 2)))
  ; Weights are read even for a padded row. X and stores are guarded.
  (not (<= 0 wb 7962623)) (not (<= 0 (+ (* 144 wr) k) 995327))
  (not (<= 0 col 6911)) (>= row 64)
  (and live (or (>= (div row 8) B) (distinct (div out 55296) (div row 8))
                (< out 0) (>= out (* M 6912)) (>= out 442368)
                (distinct (mod xb 4) 0) (< xb 0)
                (> (+ xb 4) (* 4608 (+ row 1))) (> (+ xb 4) (* M 4608))))
  (and (not live) (< (div row 8) B))
  ; Packed-key collision, overflow or warm-admission violation.
  (not (<= 0 id 24575))
  (distinct T T2) (distinct P P2) (distinct G G2)
  (distinct S S2) (distinct L L2) (distinct Q Q2)
  (> (+ n 1) 192) (> (+ kept 1) (+ n 1))
  (> (+ used cost) (* 4194304 (+ kept 1))) (> (+ used cost) 805306368)))

(assert bad)
(check-sat)
