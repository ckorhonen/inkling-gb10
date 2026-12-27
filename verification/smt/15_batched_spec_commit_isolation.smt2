; Theorem 15: R222 Prefix-Sum Ragged Segment Packing & Commit Isolation
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)

(declare-const sl0 Int)
(declare-const sl1 Int)
(declare-const sl2 Int)
(declare-const seq0 Int)
(declare-const seq1 Int)
(declare-const max_seqs Int)
(declare-const pb0 Int)
(declare-const a0 Int)
(declare-const a1 Int)
(declare-const ch0 Int)
(declare-const ch1 Int)
(declare-const tap0 Int)
(declare-const tap1 Int)
(declare-const tok Int)

(define-fun st_stride () Int 19968)
(define-fun split_bucket ((p Int)) Int
  (ite (< p 1024) 0 (ite (< p 16384) 1 2)))

; Prefix-sum construction of 3 ragged segments
(define-fun ss0 () Int 0)
(define-fun ss1 () Int sl0)
(define-fun ss2 () Int (+ sl0 sl1))
(define-fun T () Int (+ (+ sl0 sl1) sl2))

(define-fun in_seg ((t Int) (ss Int) (sl Int)) Bool
  (and (>= t ss) (< t (+ ss sl))))

(assert (and (>= max_seqs 2) (<= max_seqs 16)))
(assert (and (>= sl0 1) (<= sl0 8) (>= sl1 1) (<= sl1 8) (>= sl2 1) (<= sl2 8)))
(assert (<= T 64))
(assert (and (>= seq0 0) (< seq0 max_seqs) (>= seq1 0) (< seq1 max_seqs) (not (= seq0 seq1))))
(assert (and (>= ch0 0) (< ch0 6656) (>= ch1 0) (< ch1 6656)))
(assert (and (>= tap0 0) (< tap0 3) (>= tap1 0) (< tap1 3)))
(assert (and (>= tok 0) (< tok T)))
(assert (>= pb0 0))
(assert (= (split_bucket pb0) (split_bucket (+ pb0 (- sl0 1)))))
(assert (and (>= a0 0) (<= a0 sl0)))
(assert (and (>= a1 0) (<= a1 sl1)))

; NEGATION: try to leave a packing gap, overlap segments, cross split boundary, or collide state slots
(assert (or
    ; (1) Prefix-sum packing leaves a gap (some tok in [0, T) uncovered)
    (not (or (in_seg tok ss0 sl0) (in_seg tok ss1 sl1) (in_seg tok ss2 sl2)))
    ; (2) Prefix-sum packing overlaps two segments
    (and (in_seg tok ss0 sl0) (in_seg tok ss1 sl1))
    (and (in_seg tok ss1 sl1) (in_seg tok ss2 sl2))
    (and (in_seg tok ss0 sl0) (in_seg tok ss2 sl2))
    ; (3) Accepted-only SConv4 commit index escapes own segment or collides across sequences
    (and (> a0 0) (not (in_seg (+ ss0 (- a0 1)) ss0 sl0)))
    (and (> a0 0) (> a1 0) (= (+ ss0 (- a0 1)) (+ ss1 (- a1 1))))
    ; (4) Distinct sequences' live SConv4 state addresses collide even for independent (ch0, tap0) vs (ch1, tap1)
    (= (+ (* seq0 st_stride) (+ (* ch0 3) tap0))
       (+ (* seq1 st_stride) (+ (* ch1 3) tap1)))
    ; (5) Any committed token crosses the segment's global split bucket
    (and (> a0 0) (not (= (split_bucket pb0) (split_bucket (+ pb0 (- a0 1))))))
))

(check-sat)
