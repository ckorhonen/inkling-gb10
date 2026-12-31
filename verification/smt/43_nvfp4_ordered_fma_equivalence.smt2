; Theorem 43: NVFP4 generic vs G4 ordered two-block FMA trace
; Non-vacuous QF_UFBV refutation proof (expected result: unsat).
(set-logic QF_UFBV)
(define-sort F () (_ BitVec 32))
(declare-fun fma (F F F) F)
(declare-fun w ((_ BitVec 5)) F)
(declare-fun x ((_ BitVec 5)) F)
(declare-const acc F) (declare-const s0 F) (declare-const s1 F)

; Any deterministic FMA on bit patterns. Each dot starts at positive zero.
(define-fun mac ((i (_ BitVec 5)) (a F)) F (fma (w i) (x i) a))
; Generic dw[0..7] in block h, high half before low half.
(define-fun pair ((h (_ BitVec 1)) (j (_ BitVec 3)) (a F)) F
  (mac (concat h j #b0) (mac (concat h j #b1) a)))
(define-fun dot ((h (_ BitVec 1))) F
  (let ((a (pair h #b001 (pair h #b000 #x00000000))))
  (let ((b (pair h #b011 (pair h #b010 a))))
  (let ((c (pair h #b101 (pair h #b100 b))))
    (pair h #b111 (pair h #b110 c))))))
; G4 uses two 32-bit weight words per dot, four bytes per word.
(define-fun word ((u (_ BitVec 2)) (a F)) F
  (let ((b (mac (concat u #b000) (mac (concat u #b001) a))))
  (let ((c (mac (concat u #b010) (mac (concat u #b011) b))))
  (let ((d (mac (concat u #b100) (mac (concat u #b101) c))))
    (mac (concat u #b110) (mac (concat u #b111) d))))))
(define-fun lo () F (word #b01 (word #b00 #x00000000)))
(define-fun hi () F (word #b11 (word #b10 #x00000000)))
(define-fun ref () F (fma (dot #b1) s1 (fma (dot #b0) s0 acc)))
(define-fun fast () F (fma hi s1 (fma lo s0 acc)))
(define-fun bad () Bool
  (or (distinct (dot #b0) lo) (distinct (dot #b1) hi) (distinct ref fast)))

(assert bad)
(check-sat)
