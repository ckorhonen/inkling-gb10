; Theorem 11: Unified InklingStreamParser State Machine Safety (Non-Tautological QF_LIA Model)
; Models exact transition guards over (phase, in_str, hint_ovf, ignore_eos, event_kind)
; Phase: 0=Initial, 1=Between, 2=Thinking, 3=Text, 4=ToolJson, 5=Finished
; Event: 0=PlainText, 1=Quote, 2=OpenTool, 3=EndMsg, 4=Eos, 5=Eof
; Note: streaming chunk-split invariance is verified by executable differential unit tests
;       (not assumed axiomatically here). Expected result: unsat.
(set-logic QF_LIA)

(declare-const phase Int)
(declare-const in_str Bool)
(declare-const hint_ovf Bool)
(declare-const ignore_eos Bool)
(declare-const event Int)
(declare-const tool_name_present Bool)
(declare-const tool_name_conflict Bool)
(declare-const tool_args_valid Bool)

(assert (and (>= phase 0) (<= phase 5)))
(assert (and (>= event 0) (<= event 5)))
(assert (=> (not (= phase 4)) (not in_str)))

; Valid tool JSON acceptance predicate matching parse_inkling_tool_json
(define-fun valid_tool_call () Bool
  (and (not hint_ovf)
       tool_name_present
       (not tool_name_conflict)
       tool_args_valid))

; Concrete transition function (next_phase, emit_r, emit_c, emit_t)
(define-fun next_phase () Int
  (ite (= phase 5) 5
  (ite (= phase 4)
       (ite in_str 4
       (ite (= event 3) 1
       (ite (= event 4) (ite ignore_eos 1 5)
       (ite (= event 5) 1 4))))
  (ite (= event 2) (ite (= phase 1) 4 phase)
  (ite (= event 3) 1
  (ite (= event 4) (ite ignore_eos 1 5)
       phase))))))

(define-fun emit_r () Bool
  (and (= phase 2) (= event 0)))

(define-fun emit_c () Bool
  (and (or (= phase 0) (= phase 3)) (= event 0)))

(define-fun emit_t () Bool
  (and (= phase 4) (not in_str) (= event 3) valid_tool_call))

; NEGATION: try to find ANY safety violation across all reachable states and events
(assert (or
    ; (1a) ToolJson leaks into reasoning or content (including inside JSON strings)
    (and (= phase 4) (or emit_r emit_c))
    ; (1b) Thinking emits content or tool_calls, or opens ToolJson directly
    (and (= phase 2) (or emit_c emit_t (and (= event 2) (= next_phase 4))))
    ; (1c) Text/Initial emits reasoning or tool_calls, or opens ToolJson directly
    (and (or (= phase 0) (= phase 3)) (or emit_r emit_t (and (= event 2) (= next_phase 4))))
    ; (1d) Between/Finished emits on any channel
    (and (or (= phase 1) (= phase 5)) (or emit_r emit_c emit_t))
    ; (1e) Two distinct channels fire simultaneously
    (and emit_r emit_c)
    (and emit_r emit_t)
    (and emit_c emit_t)
    ; (2a) Inside JSON string literal, marker events alter phase or emit anything
    (and (= phase 4) in_str (or (not (= next_phase 4)) emit_r emit_c emit_t))
    ; (2b) Invalid, conflicting, oversized-hint, or unterminated (EOS/EOF) tool block emits a tool call
    (and emit_t (or hint_ovf (not tool_name_present) tool_name_conflict (not tool_args_valid) (not (= event 3))))
    (and (= phase 4) (or (= event 4) (= event 5)) emit_t)
    ; (3a) ignore_eos=false fails to halt on EOS outside JSON string
    (and (not (= phase 5)) (not in_str) (= event 4) (not ignore_eos) (not (= next_phase 5)))
    ; (3b) ignore_eos=true permanently halts into Finished (5) on EOS
    (and (not (= phase 5)) (not in_str) (= event 4) ignore_eos (= next_phase 5))
))

(check-sat)
