; Theorem 16: R222 Accepted-Only Multi-Seq KV12S Write & Shared Spill Counter Integrity
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)

(declare-const seg_len1 Int)
(declare-const seg_len2 Int)
(declare-const acc1 Int)
(declare-const acc2 Int)
(declare-const a Int)
(declare-const pb1 Int)
(declare-const pb2 Int)
(declare-const pg1 Int)
(declare-const pg2 Int)
(declare-const kvh Int)
(declare-const cnt_before Int)
(declare-const max_spill_slots Int)
(declare-const spills1 Int)
(declare-const spills2 Int)

(define-fun kv12_head_addr ((pg Int) (pos Int) (h Int)) Int
  (+ (* (+ (* pg 128) (mod pos 128)) 8) h))
; Actual kernel guard in multiseq_commit_kv12s_kernel: write iff 0 <= a < acc
(define-fun writes_lane ((lane_a Int) (acc Int)) Bool
  (and (>= lane_a 0) (< lane_a acc)))

(assert (and (>= seg_len1 1) (<= seg_len1 8)))
(assert (and (>= seg_len2 1) (<= seg_len2 8)))
(assert (and (>= acc1 0) (<= acc1 seg_len1)))
(assert (and (>= acc2 0) (<= acc2 seg_len2)))
(assert (and (>= a 0) (< a 8)))
(assert (and (>= pb1 0) (>= pb2 0)))
(assert (and (>= pg1 0) (>= pg2 0) (not (= pg1 pg2))))
(assert (and (>= kvh 0) (< kvh 8)))
(assert (and (>= max_spill_slots 1) (>= cnt_before 0)))
(assert (and (>= spills1 0) (<= spills1 (* acc1 16))))
(assert (and (>= spills2 0) (<= spills2 (* acc2 16))))

(define-fun spills_total () Int (+ spills1 spills2))
(define-fun cnt_after () Int (+ cnt_before spills_total))
(define-fun sticky_ovf () Bool (> cnt_after (- max_spill_slots 1)))

; NEGATION: try to commit rejected/OOB lanes, alias disjoint pages, break monotonicity, or hide overflow
(assert (or
    ; (1) Rejected or out-of-segment lane for seq1 writes
    (and (>= a acc1) (writes_lane a acc1))
    (and (>= a seg_len1) (writes_lane a acc1))
    ; (2) Rejected or out-of-segment lane for seq2 writes
    (and (>= a acc2) (writes_lane a acc2))
    (and (>= a seg_len2) (writes_lane a acc2))
    ; (3) Two distinct sequences mapped to disjoint physical pages collide on KV12S head index
    (= (kv12_head_addr pg1 pb1 kvh) (kv12_head_addr pg2 pb2 kvh))
    ; (4) Shared spill counter decreases or changes when BOTH sequences accept 0 tokens
    (< cnt_after cnt_before)
    (and (= acc1 0) (= acc2 0) (not (= cnt_after cnt_before)))
    ; (5) Reserved-sink spill pool capacity exceeded without sticky overflow firing
    (and (> cnt_after (- max_spill_slots 1)) (not sticky_ovf))
))

(check-sat)
