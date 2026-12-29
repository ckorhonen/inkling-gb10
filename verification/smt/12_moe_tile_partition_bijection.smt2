; Theorem 12: R220 BN=128 MoE Flat-Worklist Tile Partition Bijection & Capacity Lemmas (BM=64)
; Proves by refutation over Linear Integer Arithmetic (QF_LIA) (expected result: unsat).
(set-logic QF_LIA)

(declare-const M Int)
(declare-const off Int)
(declare-const me Int)
(declare-const t Int)
(declare-const r Int)
(declare-const idx Int)
(declare-const t2 Int)
(declare-const r2 Int)
(declare-const a Int)
(declare-const b Int)
(declare-const me_any Int)

(assert (>= M 1))
(assert (<= M 8192))
(assert (>= off 0))
(assert (>= me 0))
(assert (<= (+ off me) (* 8 M)))
(assert (>= a 0))
(assert (>= b 0))
(assert (>= me_any 0))

(define-fun nt_of ((cnt Int)) Int
  (ite (= cnt 0) 0 (div (+ cnt 63) 64)))

(define-fun tile_m ((ti Int)) Int
  (ite (< 64 (- me (* ti 64))) 64 (- me (* ti 64))))

(define-fun fwd_idx ((ti Int) (ri Int)) Int
  (+ off (+ (* ti 64) ri)))

(define-fun inv_t ((p Int)) Int
  (div (- p off) 64))

(define-fun inv_r ((p Int)) Int
  (mod (- p off) 64))

(define-fun max_tiles () Int
  (ite (< (* 8 M) (+ (div (* 8 M) 64) 128))
       (* 8 M)
       (+ (div (* 8 M) 64) 128)))

; Valid forward inputs
(assert (>= t 0))
(assert (< t (nt_of me)))
(assert (>= r 0))
(assert (< r (tile_m t)))

; Valid second forward input for injectivity
(assert (>= t2 0))
(assert (< t2 (nt_of me)))
(assert (>= r2 0))
(assert (< r2 (tile_m t2)))

; Valid CSR index for surjectivity
(assert (>= idx off))
(assert (< idx (+ off me)))

; NEGATION: try to break bijection, non-circular ceiling/superadditivity lemmas, or worklist capacity
(assert (or
    ; (1) Forward tile-row escapes [off, off + me)
    (< (fwd_idx t r) off)
    (>= (fwd_idx t r) (+ off me))
    ; (2) Forward map is non-injective
    (and (= (fwd_idx t r) (fwd_idx t2 r2))
         (or (not (= t t2)) (not (= r r2))))
    ; (3) Inverse map fails bounds or fails to recover idx (non-surjective)
    (< (inv_t idx) 0)
    (>= (inv_t idx) (nt_of me))
    (< (inv_r idx) 0)
    (>= (inv_r idx) (tile_m (inv_t idx)))
    (not (= (fwd_idx (inv_t idx) (inv_r idx)) idx))
    ; (4) Per-expert ceiling lemma: nt(me_any) <= div(me_any, 64) + 1 and nt(me_any) <= me_any
    (> (nt_of me_any) (+ (div me_any 64) 1))
    (> (nt_of me_any) me_any)
    ; (5) Floor-division superadditivity lemma: div(a, 64) + div(b, 64) <= div(a + b, 64)
    ;     (by induction over 128 experts with sum me_e = 8*M, sum nt_e <= max_tiles)
    (> (+ (div a 64) (div b 64)) (div (+ a b) 64))
    ; (6) Grid cap exceeds PF_MOE_WORKLIST_CAP (1152 for M <= 8192)
    (> max_tiles 1152)
))

(check-sat)
