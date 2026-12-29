; Theorem 7: ScalePal4 Exhaustive Bit-Exact Lossless NVFP4 Scale Roundtrip
; Proves across ALL 256 possible ue4m3 scale bytes, ALL 256 column indices,
; and ALL 15-entry palettes (distinct or padded) that:
;   - If x equals some pal[k] (k in 0..14), encode emits nibble k < 15 and decode returns pal[k] == x.
;   - If x is absent from pal[0..14], encode emits nibble 15 and (col, x) escape pair,
;     and decode returns x.
;   - Packing two 4-bit nibbles (lo, hi) into 1 byte (lo | (hi << 4)) and unpacking preserves both.
;   - Unconditional palette lookup s_pal[nib] is always in-bounds (0..15) with s_pal[15] == 0.
; Proves by refutation over BitVectors (QF_BV) (expected result: unsat).
(set-logic QF_BV)

; Universal symbolic scale bytes and column index (unconstrained: all 256 values each!)
(declare-const x (_ BitVec 8))
(declare-const y (_ BitVec 8))
(declare-const c_even (_ BitVec 8))
(assert (= ((_ extract 0 0) c_even) #b0))
(define-fun c_odd () (_ BitVec 8) (bvadd c_even #x01))

; Universal symbolic 15-entry palette (all 2^120 possible palettes!) + sentinel pal[15] = 0
(declare-const p0 (_ BitVec 8))
(declare-const p1 (_ BitVec 8))
(declare-const p2 (_ BitVec 8))
(declare-const p3 (_ BitVec 8))
(declare-const p4 (_ BitVec 8))
(declare-const p5 (_ BitVec 8))
(declare-const p6 (_ BitVec 8))
(declare-const p7 (_ BitVec 8))
(declare-const p8 (_ BitVec 8))
(declare-const p9 (_ BitVec 8))
(declare-const p10 (_ BitVec 8))
(declare-const p11 (_ BitVec 8))
(declare-const p12 (_ BitVec 8))
(declare-const p13 (_ BitVec 8))
(declare-const p14 (_ BitVec 8))

(define-fun pal_get ((k (_ BitVec 4))) (_ BitVec 8)
  (ite (= k #x0) p0
  (ite (= k #x1) p1
  (ite (= k #x2) p2
  (ite (= k #x3) p3
  (ite (= k #x4) p4
  (ite (= k #x5) p5
  (ite (= k #x6) p6
  (ite (= k #x7) p7
  (ite (= k #x8) p8
  (ite (= k #x9) p9
  (ite (= k #xa) p10
  (ite (= k #xb) p11
  (ite (= k #xc) p12
  (ite (= k #xd) p13
  (ite (= k #xe) p14 #x00))))))))))))))))

(define-fun in_pal ((v (_ BitVec 8))) Bool
  (or (= v p0) (= v p1) (= v p2) (= v p3) (= v p4)
      (= v p5) (= v p6) (= v p7) (= v p8) (= v p9)
      (= v p10) (= v p11) (= v p12) (= v p13) (= v p14)))

(define-fun sp4_encode ((v (_ BitVec 8))) (_ BitVec 4)
  (ite (= v p0) #x0
  (ite (= v p1) #x1
  (ite (= v p2) #x2
  (ite (= v p3) #x3
  (ite (= v p4) #x4
  (ite (= v p5) #x5
  (ite (= v p6) #x6
  (ite (= v p7) #x7
  (ite (= v p8) #x8
  (ite (= v p9) #x9
  (ite (= v p10) #xa
  (ite (= v p11) #xb
  (ite (= v p12) #xc
  (ite (= v p13) #xd
  (ite (= v p14) #xe #xf))))))))))))))))

; Pack (code_even, code_odd) into 1 byte: lo | (hi << 4)
(define-fun code_x () (_ BitVec 4) (sp4_encode x))
(define-fun code_y () (_ BitVec 4) (sp4_encode y))
(define-fun nib_byte () (_ BitVec 8)
  (bvor ((_ zero_extend 4) code_x) (bvshl ((_ zero_extend 4) code_y) #x04)))
(define-fun dec_lo () (_ BitVec 4) (bvand ((_ extract 3 0) nib_byte) #xf))
(define-fun dec_hi () (_ BitVec 4) ((_ extract 7 4) nib_byte))

; Escape pair packing: low byte = col_idx, high byte = raw ue4m3 byte
(define-fun esc_even () (_ BitVec 16) (concat x c_even))
(define-fun esc_odd  () (_ BitVec 16) (concat y c_odd))

(define-fun esc_lookup ((col (_ BitVec 8))) (_ BitVec 8)
  (ite (= ((_ extract 7 0) esc_even) col) ((_ extract 15 8) esc_even)
  (ite (= ((_ extract 7 0) esc_odd) col)  ((_ extract 15 8) esc_odd)
       #x00)))

; Exact CUDA decoder logic: unconditional s_pal[nib], overwrite if nib == 0xf
(define-fun sp4_decode ((nib (_ BitVec 4)) (col (_ BitVec 8))) (_ BitVec 8)
  (let ((base (pal_get nib)))
    (ite (= nib #xf) (esc_lookup col) base)))

; NEGATION: can ANY ScalePal4 encoding/decoding invariant fail for ANY bytes/palette/column?
(assert (or
    ; 1. Nibble pair pack/unpack mismatch
    (not (= dec_lo code_x))
    (not (= dec_hi code_y))
    ; 2. Palette membership does not match (code < 15) exactly
    (not (= (bvult code_x #xf) (in_pal x)))
    (not (= (bvult code_y #xf) (in_pal y)))
    ; 3. Non-escape code fails to match original byte in palette
    (and (bvult code_x #xf) (not (= (pal_get code_x) x)))
    (and (bvult code_y #xf) (not (= (pal_get code_y) y)))
    ; 4. Escape sentinel pal[15] is non-zero
    (not (= (pal_get #xf) #x00))
    ; 5. Escape pair field extraction mismatch
    (not (= ((_ extract 7 0) esc_even) c_even))
    (not (= ((_ extract 15 8) esc_even) x))
    (not (= ((_ extract 7 0) esc_odd) c_odd))
    (not (= ((_ extract 15 8) esc_odd) y))
    ; 6. Full decode(encode(x)) != x or decode(encode(y)) != y (0-ULP identity violation)
    (not (= (sp4_decode dec_lo c_even) x))
    (not (= (sp4_decode dec_hi c_odd) y))
))

(check-sat)
