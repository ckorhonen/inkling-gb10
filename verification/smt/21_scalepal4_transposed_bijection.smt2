; Theorem 21: ScalePal4 Transposed Nibble Layout [E][K/128][N][4] Bijection & W13 Shared Sector
; Non-vacuous QF_NIA refutation proof (expected result: unsat).
(set-logic QF_NIA)

(declare-const G Int)
(declare-const e Int)
(declare-const r Int)
(declare-const c Int)
(declare-const i_pair Int)
(declare-const x Int)
(declare-const j_k128 Int)

(define-fun E () Int 128)
(define-fun N () Int 2304)

(assert (or (= G 9) (= G 18)))
(assert (and (>= e 0) (< e E)))
(assert (and (>= r 0) (< r N)))
(assert (and (>= c 0) (< c (* 4 G))))
(assert (and (>= i_pair 0) (< i_pair 1152)))
(assert (and (>= x 0) (< x (* 4 E N G))))
(assert (and (>= j_k128 0) (< j_k128 G)))

(define-fun T_addr ((ee Int) (rr Int) (cc Int)) Int
  (+ (* 4 (+ (* (+ (* ee G) (div cc 4)) N) rr)) (mod cc 4)))

(define-fun inv_e ((xx Int)) Int (div xx (* 4 N G)))
(define-fun inv_r ((xx Int)) Int (mod (div xx 4) N))
(define-fun inv_c ((xx Int)) Int (+ (* 4 (mod (div xx (* 4 N)) G)) (mod xx 4)))

(define-fun t_gate () Int (T_addr e (* 2 i_pair) c))
(define-fun t_up () Int (T_addr e (+ (* 2 i_pair) 1) c))
(define-fun pf_addr () Int (T_addr e r (* 4 j_k128)))

(assert (or
    (< (T_addr e r c) 0)
    (>= (T_addr e r c) (* 4 E N G))
    (not (= (inv_e (T_addr e r c)) e))
    (not (= (inv_r (T_addr e r c)) r))
    (not (= (inv_c (T_addr e r c)) c))
    (not (= (T_addr (inv_e x) (inv_r x) (inv_c x)) x))
    (not (= (mod pf_addr 4) 0))
    (>= (+ pf_addr 4) (+ (* 4 E N G) 1))
    (not (= t_up (+ t_gate 4)))
    (> (mod t_gate 32) 27)
    (not (= (div t_gate 32) (div t_up 32)))
))

(check-sat)
