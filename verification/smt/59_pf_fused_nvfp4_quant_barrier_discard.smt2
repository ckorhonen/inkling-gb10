; Theorem 59. Explicit 18-step serialized atomic counter transition for last-CTA
; election and self-reset, 128B discard.global.L2 alignment/disjointness, and
; 8-warp shared-memory staging capacity.
; Hardware memory-model assumption (outside QF_NIA): CUDA atom.acq_rel.gpu
; publishes prior sibling CTA writes to tail_bf16/inter_sorted before the
; winning CTA issues __ldcg and discard.global.L2.
; inkling_pf_fused_nvfp4_quant.cuh:80-145, pf_wgemm_w13.cuh:164-165.
(set-logic QF_NIA)
(define-const N_TILES_N Int 18)
(define-const K_DIM Int 1152)
(define-const ELEM_BYTES Int 2)
(define-const ROW_BYTES Int (* K_DIM ELEM_BYTES))
(define-const LINE_BYTES Int 128)
(define-const L2_LINES Int 18)
(define-const WARPS Int 8)
(define-const NUM_VEC Int 144)
(define-const VEC_BYTES Int 16)
(define-const SMEM_CAP Int 49152)

; Part 1: Explicit 18-step serialized atomic arrival transition starting at c0 = 0.
(define-fun step_next ((c Int)) Int (ite (= (+ c 1) N_TILES_N) 0 (+ c 1)))
(define-fun step_win  ((c Int)) Bool (= (+ c 1) N_TILES_N))
(declare-const c0  Int)
(assert (= c0 0))
(define-fun c1  () Int (step_next c0))
(define-fun c2  () Int (step_next c1))
(define-fun c3  () Int (step_next c2))
(define-fun c4  () Int (step_next c3))
(define-fun c5  () Int (step_next c4))
(define-fun c6  () Int (step_next c5))
(define-fun c7  () Int (step_next c6))
(define-fun c8  () Int (step_next c7))
(define-fun c9  () Int (step_next c8))
(define-fun c10 () Int (step_next c9))
(define-fun c11 () Int (step_next c10))
(define-fun c12 () Int (step_next c11))
(define-fun c13 () Int (step_next c12))
(define-fun c14 () Int (step_next c13))
(define-fun c15 () Int (step_next c14))
(define-fun c16 () Int (step_next c15))
(define-fun c17 () Int (step_next c16))
(define-fun c18 () Int (step_next c17))

; Part 2: 128B-aligned discard.global.L2 intervals across two disjoint tiles
(declare-const base Int)
(declare-const pb1 Int)
(declare-const nr1 Int)
(declare-const pb2 Int)
(declare-const nr2 Int)
(declare-const row1 Int)
(declare-const lane1 Int)
(assert (and (>= base 0) (= (mod base LINE_BYTES) 0)))
(assert (and (>= pb1 0) (<= 1 nr1) (<= nr1 128)))
(assert (and (>= pb2 0) (<= 1 nr2) (<= nr2 128)))
(assert (or (<= (+ pb1 nr1) pb2) (<= (+ pb2 nr2) pb1)))
(assert (and (<= 0 row1) (< row1 nr1) (<= 0 lane1) (< lane1 L2_LINES)))

(define-fun d_start () Int (+ base (* (+ pb1 row1) ROW_BYTES) (* lane1 LINE_BYTES)))
(define-fun d_end () Int (+ d_start LINE_BYTES))
(define-fun t1_start () Int (+ base (* pb1 ROW_BYTES)))
(define-fun t1_end () Int (+ base (* (+ pb1 nr1) ROW_BYTES)))
(define-fun t2_start () Int (+ base (* pb2 ROW_BYTES)))
(define-fun t2_end () Int (+ base (* (+ pb2 nr2) ROW_BYTES)))

; Part 3: 8-warp shared-memory staging footprint
(define-fun stage_bytes () Int (* WARPS NUM_VEC VEC_BYTES))

; REFUTE any safety violation
(assert (or
  ; Any early arrival (0..16) wins
  (step_win c0)  (step_win c1)  (step_win c2)  (step_win c3)
  (step_win c4)  (step_win c5)  (step_win c6)  (step_win c7)
  (step_win c8)  (step_win c9)  (step_win c10) (step_win c11)
  (step_win c12) (step_win c13) (step_win c14) (step_win c15)
  (step_win c16)
  ; Final (18th) arrival fails to win
  (not (step_win c17))
  ; Counter is not cleanly reset to 0 for the next launch
  (distinct c18 0)
  ; Row/discard geometry, alignment, containment, or disjoint-tile overlap
  (distinct ROW_BYTES (* L2_LINES LINE_BYTES))
  (distinct (mod d_start LINE_BYTES) 0)
  (< d_start t1_start)
  (> d_end t1_end)
  (and (< d_start t2_end) (< t2_start d_end))
  ; SMEM staging exceeds 18432 B minimum or 49152 B kernel dynamic SMEM
  (distinct stage_bytes 18432)
  (> stage_bytes SMEM_CAP)))
(check-sat)
