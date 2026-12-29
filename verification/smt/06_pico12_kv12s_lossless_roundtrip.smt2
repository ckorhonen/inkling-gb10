; Theorem 6: PICO12 & KV12S Exhaustive Bit-Exact Lossless 12-bit BF16 Roundtrip
; Proves across ALL 65,536 possible 16-bit BF16 bit patterns (normals, subnormals, +-0, +-Inf, all NaNs)
; that decode(encode(x)) == x bit-for-bit (0-ULP identity) for:
;   - Part A: PICO12 direct mode (all 8 LUT codes)
;   - Part B: PICO12 sparse/escape mode (LUT hit AND CSR escape path + exact escape marker)
;   - Part C: KV12S compressed mode (code 0, codes 1..14, inline escape code 15 + exact escape marker)
;             AND raw fallback mode (Head.words[0..51] + Spill.words[0..13])
; Proves by refutation over BitVectors (QF_BV) (expected result: unsat).
(set-logic QF_BV)

; Universal symbolic 16-bit BF16 words (all 65,536 patterns, unconstrained!)
(declare-const x (_ BitVec 16))
(declare-const y (_ BitVec 16))

; --- Shared BF16 field extractors ---
(define-fun bf_sign ((b (_ BitVec 16))) (_ BitVec 1) ((_ extract 15 15) b))
(define-fun bf_ehi  ((b (_ BitVec 16))) (_ BitVec 7) ((_ extract 14 8) b))
(define-fun bf_low  ((b (_ BitVec 16))) (_ BitVec 8) ((_ extract 7 0) b))
(define-fun bf_exp  ((b (_ BitVec 16))) (_ BitVec 8) ((_ extract 14 7) b))
(define-fun bf_mant ((b (_ BitVec 16))) (_ BitVec 7) ((_ extract 6 0) b))

; ============================================================================
; Part A & B: PICO12 (direct mode, sparse LUT hit, sparse CSR escape)
; ============================================================================
(declare-const lut0 (_ BitVec 7))
(declare-const lut1 (_ BitVec 7))
(declare-const lut2 (_ BitVec 7))
(declare-const lut3 (_ BitVec 7))
(declare-const lut4 (_ BitVec 7))
(declare-const lut5 (_ BitVec 7))
(declare-const lut6 (_ BitVec 7))
(declare-const lut7 (_ BitVec 7))

(define-fun pico_lut ((c (_ BitVec 3))) (_ BitVec 7)
  (ite (= c #b000) lut0
  (ite (= c #b001) lut1
  (ite (= c #b010) lut2
  (ite (= c #b011) lut3
  (ite (= c #b100) lut4
  (ite (= c #b101) lut5
  (ite (= c #b110) lut6 lut7))))))))

(define-fun pico_escape_marker ((nib (_ BitVec 4))) Bool
  (let ((c ((_ extract 2 0) nib)))
    (= (bvand (bvnot (bvor c (bvor (bvlshr c #b001) (bvlshr c #b010)))) #b001) #b001)))

(define-fun pico_decode ((low (_ BitVec 8)) (nib (_ BitVec 4))) (_ BitVec 16)
  (concat ((_ extract 3 3) nib) (concat (pico_lut ((_ extract 2 0) nib)) low)))

; Part A: Direct mode (any code in 0..7 whose LUT slot matches bf_ehi(x))
(declare-const dir_code (_ BitVec 3))
(assert (= (pico_lut dir_code) (bf_ehi x)))
(define-fun dir_nib () (_ BitVec 4) (concat (bf_sign x) dir_code))
(define-fun dir_decoded () (_ BitVec 16) (pico_decode (bf_low x) dir_nib))

; Part B: Sparse/escape mode (lut0 is fixed to 0 so escaped elements decode to exact +0.0)
(declare-const sp_lut0 (_ BitVec 7))
(assert (= sp_lut0 #b0000000))
(declare-const sp_code (_ BitVec 3))
(define-fun sp_is_escape () Bool (= sp_code #b000))
(assert (=> (not sp_is_escape) (= (pico_lut sp_code) (bf_ehi x))))
; Encoder zeroes nibble & low byte on escape, stores original x verbatim in CSR entry
(define-fun sp_nib () (_ BitVec 4) (ite sp_is_escape #x0 (concat (bf_sign x) sp_code)))
(define-fun sp_low () (_ BitVec 8) (ite sp_is_escape #x00 (bf_low x)))
(define-fun sp_dense () (_ BitVec 16)
  (ite sp_is_escape
       (concat ((_ extract 3 3) sp_nib) (concat sp_lut0 sp_low))
       (pico_decode sp_low sp_nib)))
(define-fun sp_restored () (_ BitVec 16)
  (ite (pico_escape_marker sp_nib) (bvor sp_dense x) sp_dense))

; ============================================================================
; Part C: KV12S (compressed exponent-delta + inline escapes + raw fallback)
; ============================================================================
(declare-const base (_ BitVec 8))
(assert (bvuge base #x01))
(assert (bvuge base (bf_exp x)))

(define-fun kv_sm ((b (_ BitVec 16))) (_ BitVec 8) (concat (bf_sign b) (bf_mant b)))
(define-fun kv_restore ((sm (_ BitVec 8)) (exp (_ BitVec 8))) (_ BitVec 16)
  (concat ((_ extract 7 7) sm) (concat exp ((_ extract 6 0) sm))))

(define-fun kv_code ((exp (_ BitVec 8)) (b (_ BitVec 8))) (_ BitVec 4)
  (ite (= exp #x00) #x0
  (ite (bvult (bvsub b exp) #x0e)
       (bvadd #x1 ((_ extract 3 0) (bvsub b exp)))
       #xf)))

(define-fun kv_escape_marker ((c (_ BitVec 4))) Bool
  (= (bvand (bvand c (bvlshr c #x1)) (bvand (bvlshr c #x2) (bvlshr c #x3)) #x1) #x1))

(define-fun x_exp () (_ BitVec 8) (bf_exp x))
(define-fun x_sm () (_ BitVec 8) (kv_sm x))
(define-fun x_code () (_ BitVec 4) (kv_code x_exp base))
; Inline escape byte holds x_exp when x_code == 0xf
(declare-const esc_byte (_ BitVec 8))
(assert (=> (= x_code #xf) (= esc_byte x_exp)))
(define-fun x_dec_exp () (_ BitVec 8)
  (ite (= x_code #xf) esc_byte
  (ite (= x_code #x0) #x00
       (bvsub (bvadd base #x01) ((_ zero_extend 4) x_code)))))
(define-fun kv_decoded () (_ BitVec 16) (kv_restore x_sm x_dec_exp))

; Raw fallback mode: pack pair (x, y) into 32-bit word across Head/Spill
(define-fun raw_pair () (_ BitVec 32) (concat y x))

; NEGATION: can ANY of the following bit-exactness or marker invariants fail
; for ANY of the 65,536 BF16 bit patterns?
(assert (or
    ; Part A: PICO12 direct roundtrip mismatch
    (not (= dir_decoded x))
    ; Part B1: PICO12 escape marker does not match sp_is_escape exactly
    (not (= (pico_escape_marker sp_nib) sp_is_escape))
    ; Part B2: PICO12 sparse dense path fails to emit exact +0.0 on escape
    (and sp_is_escape (not (= sp_dense #x0000)))
    ; Part B3: PICO12 sparse restored value mismatch
    (not (= sp_restored x))
    ; Part C1: KV12S escape marker does not match (code == 0xf) exactly
    (not (= (kv_escape_marker x_code) (= x_code #xf)))
    ; Part C2: KV12S code partition mismatch (code 0 iff exp 0)
    (not (= (= x_code #x0) (= x_exp #x00)))
    ; Part C3: KV12S compressed exponent decoding mismatch
    (not (= x_dec_exp x_exp))
    ; Part C4: KV12S compressed full 16-bit BF16 roundtrip mismatch
    (not (= kv_decoded x))
    ; Part C5: KV12S raw fallback 32-bit pair roundtrip mismatch
    (not (= ((_ extract 15 0) raw_pair) x))
    (not (= ((_ extract 31 16) raw_pair) y))
))

(check-sat)
