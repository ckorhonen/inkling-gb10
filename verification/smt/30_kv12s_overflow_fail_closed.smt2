; Theorem 30: KV12S Overflow Fail-Closed Host Propagation
; Models both the hardened target contract and the current entrypoint guards
; (inkling_runtime.cu:3645, 4210, 5225, 5620, 6179, 6814, 6962).
;   Scope 1 (unsat): Under the hardened fail-closed contract, ANY use_kv12s=true call
;                    with (!ptrs_ok || ovf_flag != 0) MUST return -20 (never silent success).
;   Scope 2 (sat):   Concrete counterexample witnesses in current code:
;                    (a) prefill_chunk_impl:5225 skips check when !out_logprobs && !use_seq_bt
;                        OR when !ptrs_ok;
;                    (b) forward_batch:3642 / forward_tree:4207 / forward_multi_seq:6176
;                        skip check when !(compute_logits && out_argmax).
(set-logic QF_LIA)

; --- Scope 1: Hardened fail-closed contract (expected: unsat) ---
(push 1)
(declare-const use_kv12s Bool)
(declare-const d_ovf_ok Bool)
(declare-const h_ovf_ok Bool)
(declare-const ovf_flag Int)
(declare-const compute_logits Bool)
(declare-const out_logprobs Bool)
(declare-const use_seq_bt Bool)

(define-fun ptrs_ok () Bool (and d_ovf_ok h_ovf_ok))
; Hardened contract: always check unconditionally whenever use_kv12s is true
(define-fun hardened_rc () Int
  (ite (not use_kv12s) 0
  (ite (not ptrs_ok) (- 20)
  (ite (not (= ovf_flag 0)) (- 20) 0))))

(assert (or
    (and use_kv12s (not ptrs_ok) (not (= hardened_rc (- 20))))
    (and use_kv12s ptrs_ok (not (= ovf_flag 0)) (not (= hardened_rc (- 20))))
    (and (not use_kv12s) (not (= hardened_rc 0)))
    (and use_kv12s ptrs_ok (= ovf_flag 0) (not (= hardened_rc 0)))
))
(check-sat)
(pop 1)

; --- Scope 2: Current prefill_chunk_impl:5225 silent-skip witness (expected: sat) ---
(push 1)
(declare-const use_kv12s Bool)
(declare-const d_ovf_ok Bool)
(declare-const h_ovf_ok Bool)
(declare-const ovf_flag Int)
(declare-const out_logprobs Bool)
(declare-const use_seq_bt Bool)

(define-fun prefill_rc () Int
  (ite (and use_kv12s d_ovf_ok h_ovf_ok (or out_logprobs use_seq_bt) (not (= ovf_flag 0)))
       (- 20) 0))

; Overflow happens (use_kv12s && ovf_flag != 0) yet prefill_chunk_impl returns 0!
(assert use_kv12s)
(assert (not (= ovf_flag 0)))
(assert (= prefill_rc 0))
(check-sat)
(pop 1)
