; Theorem 27 Premise Satisfiability Check (expected result: sat)
(set-logic QF_NIA)

(define-const MAX_T Int 16)
(define-fun clamp18 ((m Int)) Int (ite (< m 1) 1 (ite (> m 8) 8 m)))
(define-fun floor_of ((B Int)) Int (ite (<= B 4) 2 1))

(declare-const B Int)
(declare-const raw0 Int)
(declare-const used_before Int)
(declare-const l0 Int)
(declare-const rem_min Int)
(declare-const t_cur Int)
(declare-const l_pick Int)

(assert (and (>= B 2) (<= B 16)))
(define-fun f () Int (floor_of B))
(define-fun c0 () Int (clamp18 raw0))
(define-fun m0 () Int (ite (< c0 f) c0 f))
(define-fun max_min_sum () Int (* B f))

(assert (and (>= used_before max_min_sum) (<= used_before MAX_T)))
(assert (and (>= l0 m0) (<= l0 c0)))
(assert (and (>= rem_min 0) (<= rem_min (- MAX_T m0))))
(assert (and (>= t_cur 0) (<= t_cur (- MAX_T rem_min))))
(define-fun hi_dp () Int
  (ite (< c0 (- (- MAX_T rem_min) t_cur)) c0 (- (- MAX_T rem_min) t_cur)))
(assert (and (>= l_pick m0) (<= l_pick hi_dp)))
(check-sat)
