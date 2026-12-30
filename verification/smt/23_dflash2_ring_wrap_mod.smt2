; Theorem 23: DFlash2 Hoisted ctx_start_mod Ring-Wrap Soundness (pos > 2*C)
; Non-vacuous QF_NIA refutation proof (expected result: unsat).
(set-logic QF_NIA)

(declare-const C Int)
(declare-const s Int)
(declare-const i Int)

(assert (and (>= C 1) (<= C 263168)))
(assert (and (>= s 0) (<= s 2097152)))
(assert (and (>= i 0) (< i C)))

(define-fun s_mod () Int (mod s C))
(define-fun u () Int (+ s_mod i))
(define-fun t () Int (ite (>= u C) (- u C) u))

(assert (or
    (< u 0)
    (>= u (* 2 C))
    (< t 0)
    (>= t C)
    (not (= t (mod (+ s i) C)))
))

(check-sat)
