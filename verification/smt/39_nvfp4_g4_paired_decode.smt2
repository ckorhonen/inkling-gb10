; Theorem 39: G4 gate/up word, byte and E2M1 nibble selection
; Non-vacuous QF_BV refutation proof (expected result: unsat).
(set-logic QF_BV)
(declare-const gate (_ BitVec 128))
(declare-const up (_ BitVec 128))
(declare-const i (_ BitVec 5))

; i is any element of the 32-value uint4 shared across the four tokens.
(define-fun paired ((w (_ BitVec 128))) (_ BitVec 4)
 (let ((p (ite (= ((_ extract 4 4) i) #b0)
               ((_ extract 63 0) w) ((_ extract 127 64) w))))
 (let ((u (ite (= ((_ extract 3 3) i) #b0)
               ((_ extract 31 0) p) ((_ extract 63 32) p))))
 (let ((b (bvlshr u ((_ zero_extend 27) (concat ((_ extract 2 1) i) #b000)))))
   (ite (= ((_ extract 0 0) i) #b0)
        ((_ extract 3 0) b) ((_ extract 7 4) b))))))
(define-fun ref ((w (_ BitVec 128))) (_ BitVec 4)
  ((_ extract 3 0) (bvlshr w ((_ zero_extend 121) (concat i #b00)))))

(define-fun bad () Bool
  (or (distinct (paired gate) (ref gate))
      (distinct (paired up) (ref up))))

(assert bad)
(check-sat)
