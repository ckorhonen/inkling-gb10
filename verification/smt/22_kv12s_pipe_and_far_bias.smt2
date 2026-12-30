; Theorem 22: KV12S Pipelined Full/Tail Partition, Far-Bias Equivalence & Helper Scratch Bounds
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)

(declare-const pb Int)
(declare-const t_base Int)
(declare-const tile_len Int)
(declare-const l Int)
(declare-const L Int)
(declare-const ti Int)
(declare-const D Int)
(declare-const pos_in_page Int)
(declare-const tt Int)
(declare-const g Int)
(declare-const lane Int)

(assert (and (>= tile_len 1) (<= tile_len 16)))
(assert (and (>= L 1) (<= L 8)))
(assert (and (>= l 0) (< l L)))
(assert (and (>= ti 0) (< ti tile_len)))
(assert (and (>= t_base 0) (<= (+ t_base tile_len) pb)))
(assert (and (>= D 0) (<= D 128)))
(assert (and (>= pos_in_page 0) (< pos_in_page D)))
(assert (and (>= tt 0) (< tt 4)))
(assert (and (>= g 0) (< g 3)))
(assert (and (>= lane 0) (< lane 32)))

(define-fun tile_all_far () Bool (>= (- pb (+ t_base tile_len -1)) 1024))
(define-fun F () Int (* 16 (div D 16)))
(define-fun R () Int (- D F))
(define-fun in_full () Bool (< pos_in_page F))
(define-fun in_tail () Bool (and (>= pos_in_page F) (< pos_in_page (+ F R))))
(define-fun sm_idx () Int (ite (< tt 2) (* (+ (* (+ (* tt 3) g) 32) lane) 4) (* (+ (* (+ (* (- tt 2) 3) g) 32) lane) 4)))

(assert (or
    ; (1) tile_all_far implies every (l, ti) distance >= 1024
    (and tile_all_far (< (- (+ pb l) (+ t_base ti)) 1024))
    ; (2) Full + tail cover every position in [0, D) exactly once and R in [0, 15]
    (< F 0) (> F D) (< R 0) (>= R 16)
    (not (= (+ F R) D))
    (and in_full in_tail)
    (and (not in_full) (not in_tail))
    ; (3) Helper merge scratch stays inside [0, 768) < 1024 floats
    (< sm_idx 0)
    (>= (+ sm_idx 4) 769)
))

(check-sat)
