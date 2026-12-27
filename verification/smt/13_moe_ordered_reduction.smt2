; Theorem 13: R220 Deterministic MoE Slot Indexing Bijection (y_slots[8*m + k])
; Proves by refutation over Linear Integer Arithmetic (QF_LIA) (expected result: unsat).
(set-logic QF_LIA)

(declare-const M Int)
(declare-const m1 Int)
(declare-const k1 Int)
(declare-const m2 Int)
(declare-const k2 Int)
(declare-const s Int)

(assert (>= M 1))
(assert (<= M 1024))
(assert (and (>= m1 0) (< m1 M) (>= k1 0) (< k1 8)))
(assert (and (>= m2 0) (< m2 M) (>= k2 0) (< k2 8)))
(assert (and (>= s 0) (< s (* 8 M))))

(define-fun slot_of ((m Int) (k Int)) Int (+ (* 8 m) k))
(define-fun inv_m ((sl Int)) Int (div sl 8))
(define-fun inv_k ((sl Int)) Int (mod sl 8))

(assert (or
    ; (1) Slot out of [0, 8*M)
    (< (slot_of m1 k1) 0)
    (>= (slot_of m1 k1) (* 8 M))
    ; (2) Distinct (m, k) pairs collide in y_slots
    (and (= (slot_of m1 k1) (slot_of m2 k2))
         (or (not (= m1 m2)) (not (= k1 k2))))
    ; (3) Inverse map fails bounds or fails to recover s (non-surjective)
    (< (inv_m s) 0)
    (>= (inv_m s) M)
    (< (inv_k s) 0)
    (>= (inv_k s) 8)
    (not (= (slot_of (inv_m s) (inv_k s)) s))
    ; (4) Distinct tokens' contiguous reduction slices [8*m .. 8*m + 7] overlap
    (and (not (= m1 m2))
         (<= (slot_of m1 0) (slot_of m2 7))
         (<= (slot_of m2 0) (slot_of m1 7)))
))

(check-sat)
