; Theorem 30 Premise Satisfiability Check (expected result: sat)
(set-logic QF_LIA)

(declare-const use_kv12s Bool)
(declare-const d_ovf_ok Bool)
(declare-const h_ovf_ok Bool)
(declare-const ovf_flag Int)

(assert use_kv12s)
(assert (or (not d_ovf_ok) (not h_ovf_ok) (not (= ovf_flag 0))))
(check-sat)
