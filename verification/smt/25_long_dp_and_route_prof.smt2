; Theorem 25: 2-State (t, gt4) LONG_DP Admissibility & MOE_ROUTE_PROF Bucket Bounds
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)

(declare-const B Int)
(declare-const t Int)
(declare-const g Bool)
(declare-const l Int)
(declare-const M Int)
(declare-const k Int)

(assert (and (>= B 1) (<= B 16)))
(assert (and (>= t 0) (< t 32)))
(assert (and (>= l 1) (<= l 8)))
(assert (<= (+ t l) 32))
(assert (and (>= M 1) (<= M 64)))
(assert (and (>= k 0) (<= k 12)))

(define-fun t_next () Int (+ t l))
(define-fun g_next () Bool (or g (> l 4)))
(define-fun bkt () Int (ite (< M 24) M 24))
(define-fun stat_idx () Int (+ (* 16 bkt) k))

(assert (or
    (<= t_next t)
    (> t_next 32)
    (and (> l 4) (not g_next))
    (and g (not g_next))
    (< stat_idx 16)
    (>= stat_idx 400)
))

(check-sat)
