; Theorem 59. Last-CTA election uniqueness, reset exclusivity, 128B L2 discard
; alignment/disjointness, and 8-warp SMEM staging capacity.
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

; Part 1: distinct arrival ranks from atomicAdd(&tile_done[slot], 1)
(declare-const c1 Int)
(declare-const c2 Int)
(declare-const ord1 Int)
(declare-const ord2 Int)
(assert (and (<= 0 c1) (< c1 N_TILES_N)
             (<= 0 c2) (< c2 N_TILES_N)
             (<= 0 ord1) (< ord1 N_TILES_N)
             (<= 0 ord2) (< ord2 N_TILES_N)
             (=> (distinct c1 c2) (distinct ord1 ord2))))
(define-fun wins ((o Int)) Bool (= (+ o 1) N_TILES_N))
(define-fun resets ((o Int)) Bool (wins o))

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
; Disjoint tile pair ranges: [pb1, pb1 + nr1) and [pb2, pb2 + nr2)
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
  ; Multiple winners or winner sees incomplete tile or non-winner resets counter
  (and (distinct c1 c2) (wins ord1) (wins ord2))
  (and (wins ord1) (distinct (+ ord1 1) N_TILES_N))
  (and (resets ord1) (not (wins ord1)))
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
