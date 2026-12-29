; Theorem 18: R222 Ragged Speculative Causal SConv4 3-Tap Shift Recurrence Equivalence
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)

; Symbolic initial 3-tap SConv4 state (s0=oldest, s2=newest) and 5 symbolic input values
(declare-const s0 Int)
(declare-const s1 Int)
(declare-const s2 Int)
(declare-const x0 Int)
(declare-const x1 Int)
(declare-const x2 Int)
(declare-const x3 Int)
(declare-const x4 Int)
(declare-const acc Int)

; Unrolled shift recurrence: step l advances (h0, h1, h2) -> (h1, h2, x_l)
; Post-step state stored in SoA history slots [0..4]:
(define-fun h_tap0 ((step Int)) Int
  (ite (= step 0) s1 (ite (= step 1) s2 (ite (= step 2) x0 (ite (= step 3) x1 x2)))))
(define-fun h_tap1 ((step Int)) Int
  (ite (= step 0) s2 (ite (= step 1) x0 (ite (= step 2) x1 (ite (= step 3) x2 x3)))))
(define-fun h_tap2 ((step Int)) Int
  (ite (= step 0) x0 (ite (= step 1) x1 (ite (= step 2) x2 (ite (= step 3) x3 x4)))))

; Commit selects initial state if acc==0, else history[acc - 1]
(define-fun commit_t0 ((a Int)) Int (ite (= a 0) s0 (h_tap0 (- a 1))))
(define-fun commit_t1 ((a Int)) Int (ite (= a 0) s1 (h_tap1 (- a 1))))
(define-fun commit_t2 ((a Int)) Int (ite (= a 0) s2 (h_tap2 (- a 1))))

; Independent sequential M=1 reference recurrence computed iteratively
(define-fun m1_t0_0 () Int s0)
(define-fun m1_t1_0 () Int s1)
(define-fun m1_t2_0 () Int s2)
(define-fun m1_t0_1 () Int m1_t1_0)
(define-fun m1_t1_1 () Int m1_t2_0)
(define-fun m1_t2_1 () Int x0)
(define-fun m1_t0_2 () Int m1_t1_1)
(define-fun m1_t1_2 () Int m1_t2_1)
(define-fun m1_t2_2 () Int x1)
(define-fun m1_t0_3 () Int m1_t1_2)
(define-fun m1_t1_3 () Int m1_t2_2)
(define-fun m1_t2_3 () Int x2)
(define-fun m1_t0_4 () Int m1_t1_3)
(define-fun m1_t1_4 () Int m1_t2_3)
(define-fun m1_t2_4 () Int x3)
(define-fun m1_t0_5 () Int m1_t1_4)
(define-fun m1_t1_5 () Int m1_t2_4)
(define-fun m1_t2_5 () Int x4)

(define-fun seq_t0 ((a Int)) Int
  (ite (= a 0) m1_t0_0 (ite (= a 1) m1_t0_1 (ite (= a 2) m1_t0_2 (ite (= a 3) m1_t0_3 (ite (= a 4) m1_t0_4 m1_t0_5))))))
(define-fun seq_t1 ((a Int)) Int
  (ite (= a 0) m1_t1_0 (ite (= a 1) m1_t1_1 (ite (= a 2) m1_t1_2 (ite (= a 3) m1_t1_3 (ite (= a 4) m1_t1_4 m1_t1_5))))))
(define-fun seq_t2 ((a Int)) Int
  (ite (= a 0) m1_t2_0 (ite (= a 1) m1_t2_1 (ite (= a 2) m1_t2_2 (ite (= a 3) m1_t2_3 (ite (= a 4) m1_t2_4 m1_t2_5))))))

(assert (and (>= acc 0) (<= acc 5)))

; NEGATION: try to find ANY initial state, input sequence, or accept count where commit != sequential M=1
(assert (or
    (not (= (commit_t0 acc) (seq_t0 acc)))
    (not (= (commit_t1 acc) (seq_t1 acc)))
    (not (= (commit_t2 acc) (seq_t2 acc)))
    ; Zero-accept rollback must leave initial state strictly untouched
    (and (= acc 0) (or (not (= (commit_t0 0) s0)) (not (= (commit_t1 0) s1)) (not (= (commit_t2 0) s2))))
))

(check-sat)
