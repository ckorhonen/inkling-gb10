; Theorem 40: PF graph hit fixes controller and window bindings
; Non-vacuous QF_UFLIA refutation proof (expected result: unsat).
(set-logic QF_UFLIA)
(declare-const p Int) (declare-const i Int)
(declare-const P Int) (declare-const I Int)
(declare-const a Bool) (declare-const b Bool)
(declare-const m Int) (declare-const M Int)
(declare-const n Int) (declare-const N Int)
(declare-const k Int) (declare-const K Int)
(declare-const w Int) (declare-const W Int)
(declare-const o Int) (declare-const j Int)
; Fixed runtime and immutable per-layer bindings. a,b mean MLP.
(declare-fun ptr (Int Int) Int)
(assert (and (<= 1 p 2) (<= 1 P 2) (<= 0 i 11) (<= 0 I 11)
             (<= 1 m 8192) (<= 0 n 8) (<= 0 k 4)
             (<= 1 w 8192) (<= 0 o) (< o m) (<= 0 j (ite a 0 2))
             (= (+ 6 (* 12 p) i) (+ 6 (* 12 P) I))
             (= a b) (= m M) (= n N) (= k K) (= w W)))

; o is any corresponding loop offset, including a short last window.
(define-fun rows ((x Int) (y Int)) Int (ite (<= (+ o y) x) y (- x o)))
(define-fun ci ((mlp Bool)) Int (ite mlp 3 (mod (+ j 1) 3)))
(define-fun slot ((mlp Bool)) Int (ite mlp 0 (ci mlp)))
(define-fun bad () Bool
 (or (distinct p P) (distinct i I)
     (distinct (ptr (+ 6 i) (ci a)) (ptr (+ 6 I) (ci b)))
     (distinct (rows m w) (rows M W))
     (not (<= 1 (rows M W) W)) (> (+ o (rows M W)) M)
     (distinct (slot a) (slot b))
     (not (<= 0 (slot b) 2))
     (and b (or (distinct (ci b) 3) (distinct (slot b) 0)))
     (and (not b) (>= (ci b) 3))
     (> K 4) (> N 8)))

(assert bad)
(check-sat)
