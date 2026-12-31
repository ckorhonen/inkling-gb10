; Premise-satisfiability witness for Theorem 51 (expected: sat).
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

; B7 exercises a partially populated second MT2 tile.
; The last scheduled half-row is padded, with the last live row requested.
; Graph witness uses B8, T32 and the wider attention specialization.
; Warm witness exercises the final allowed admission.
(assert (and (= B 7) (= U 2) (= y 1) (= m 1) (= g 7) (= h 1)
             (= x 215) (= w 3) (= t 3) (= j 1) (= k 143) (= a 1)
             (= r 55) (= c 6911) (= T 32) (= P 8) (= G 1)
             (= S 1) (= L 0) (= Q 1) (= n 191) (= kept 191)
             (= used 801112064) (= cost 4194304)))
(check-sat)
