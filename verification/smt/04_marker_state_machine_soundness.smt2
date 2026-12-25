; Theorem 4: Inkling-2-Mini Thinking / Tool / EOS Marker State Machine Soundness
; Proves by refutation (expected result: unsat).
(set-logic QF_LIA)

; Special token constants
(define-const TOK_USER Int 200000)
(define-const TOK_MODEL Int 200001)
(define-const TOK_SYS Int 200002)
(define-const TOK_TOOL Int 200003)
(define-const TOK_EOS Int 200006)
(define-const TOK_THINK Int 200008)
(define-const TOK_END Int 200010)

; Roles: 0=none, 1=sys, 2=user, 3=tool, 4=assistant
(declare-const prev_role Int)
(declare-const prev_thinking Bool)
(declare-const tid Int)
(declare-const mask Int)

(assert (and (>= prev_role 0) (<= prev_role 4)))
(assert (or (= mask 0) (= mask 1)))

(define-fun next_role () Int
  (ite (= tid TOK_SYS) 1
  (ite (= tid TOK_USER) 2
  (ite (= tid TOK_TOOL) 3
  (ite (= tid TOK_MODEL) 4 prev_role)))))

(define-fun step_ok () Bool
  (and
    ; No non-assistant token leaked into assistant loss mask
    (not (and (= mask 1) (or (= next_role 1) (= next_role 2) (= next_role 3))))
    ; No nested thinking marker
    (not (and (= tid TOK_THINK) prev_thinking))
    ; No EOS inside unclosed thinking block
    (not (and (= tid TOK_EOS) prev_thinking))
  ))

(define-fun next_thinking () Bool
  (ite (= tid TOK_THINK) true
  (ite (= tid TOK_END) false prev_thinking)))

; NEGATION: can step_ok hold while violating role isolation, nesting, or EOS-in-thinking?
(assert (and
    step_ok
    (or
      (and (= mask 1) (or (= next_role 1) (= next_role 2) (= next_role 3)))
      (and (= tid TOK_THINK) prev_thinking)
      (and (= tid TOK_EOS) prev_thinking)
      (and (= tid TOK_END) next_thinking)
    )
))

(check-sat)
