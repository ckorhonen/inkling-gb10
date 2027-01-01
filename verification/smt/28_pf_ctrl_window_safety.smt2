; Theorem 28. Enabled window path, no LoRA, one ordered stream.
; inkling_runtime.cu:5141-5167,5468-5508,5881-5908.
(set-logic QF_NIA)
(define-const P Int 8192)
(define-const H Int 2304)
(declare-const M Int)
(declare-const w Int)
(declare-const o Int)
(declare-const phys Int)
(declare-const b Int)
(declare-const a Int)
(declare-const p Int)
(declare-const n Int)
(declare-const fused Bool)
; Post-parser values. Disabled attention is outside the window path.
(assert (and (<= 1 M P) (<= 32 w P) (or (= o (- 1)) (= o 0) (<= 32 o P))))
(assert (and (<= 6 phys 17) (<= 0 b 7)))
(define-fun v () Int (ite (= o 0) M (ite (> o 0) o (ite (> (* 2 w) P) P (* 2 w)))))
(define-fun bp () Int (+ b (ite (= (mod phys 6) 0) 1 0)))
; n = number of attention iterations. a,p are arbitrary live iterations.
(assert (and (> n 0) (< (* (- n 1) w) M) (<= M (* n w))))
(define-fun x () Int (* a w))
(define-fun y () Int (* p v))
(assert (and (>= a 0) (>= p 0) (< x M) (< y M)))
(define-fun rows ((s Int) (d Int)) Int (ite (<= (+ s d) M) d (- M s)))
(define-fun A () Int (rows x w))
(define-fun D () Int (rows y v))
(define-fun slice ((s Int) (d Int) (r Int)) Bool
  (and (> r 0) (<= r d) (<= (+ s r) M) (<= (+ s r) (+ s d))
       (=> (< (+ s d) M) (= (+ s r) (+ s d)))
       (=> (>= (+ s d) M) (= (+ s r) M))))
; Separate allocations. Counts in elements for msgs, mixed, in, fg and mid.
(define-fun fits ((r Int) (msg Int) (mix Int) (cin Int)) Bool
  (and (<= (* msg r H) (* 4 P H)) (<= (* mix r H) (* 3 P H))
       (<= (* cin r 2 H) (* P 2 H)) (<= (* r 2 H) (* P 2 H))
       (<= (* r 64) (* P 64))))
; Logical stream order: attention iterations, intervening work, MLP iterations.
; Each iteration has a generate slot followed by a consume slot, end exclusive.
(define-fun aend () Int (* 2 (+ a 1)))
(define-fun regen3 () Int (+ (* 2 n) 1 (* 2 p)))
(define-fun use3 () Int (+ regen3 1))
(define-fun mend () Int (+ regen3 2))
; Only the default unfused five-buffer footprint at w in {192, 256}. No cache residency claim.
(define-fun ws ((r Int) (planes Int)) Int
  (+ (* r H (+ (* planes 4) 8)) (* r 64 2)))
; REFUTE
(assert (or (not (<= 1 v P))
            (and (= o 0) (or (distinct p 0) (distinct D M)))
            (not (<= 0 bp 8)) (not (slice x w A)) (not (slice y v D))
            (not (fits A 3 (ite (= (mod phys 6) 5) 3 1)
                           (ite (and fused (<= b 4) (<= (* 3 w) P)) 3 1)))
            (not (fits D 1 1 1))
            (> aend regen3) (>= regen3 use3) (>= use3 mend)
            (and (or (= w 192) (= w 256)) (or (= o (- 1)) (= o 256)) (not fused)
                 (or (> (ws A 6) 25165824) (> (ws D 2) 25165824)))))
(check-sat)
