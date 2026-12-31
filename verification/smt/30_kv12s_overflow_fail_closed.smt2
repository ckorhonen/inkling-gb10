(set-logic QF_LIA)
; Valid calls reaching the suffix. Output copies and final launch status succeed.
(declare-const k Bool)
(declare-const d Bool)
(declare-const h Bool)
(declare-const f Int)
(declare-const stale Int)
(declare-const logits Bool)
(declare-const argmax Bool)
(declare-const hostLogits Bool)
(declare-const positive Bool)
(declare-const copyRC Int)
(declare-const syncRC Int)
(assert (and (>= copyRC 0) (>= syncRC 0)))
(define-fun out () Bool (and logits argmax))
(define-fun tokOut () Bool (and logits (or argmax hostLogits)))
(define-fun guard ((ptr Bool) (copy Bool) (sync Bool) (test Bool)) Int
  (ite (and ptr (not (and d h))) (- 20)
  (ite (and copy (distinct copyRC 0)) copyRC
  (ite (and sync (distinct syncRC 0)) syncRC
  (ite (and test (distinct (ite (and copy sync) f stale) 0)) (- 20) 0)))))
(define-fun expected ((waitOut Bool)) Int
  (ite (not k) (ite waitOut syncRC 0)
  (ite (not (and d h)) (- 20)
  (ite (> copyRC 0) copyRC
  (ite (> syncRC 0) syncRC (ite (= f 0) 0 (- 20)))))))
(define-fun breach ((rc Int) (waitOut Bool)) Bool
  (distinct rc (expected waitOut)))
(define-fun token () Int
  (ite (and (not k) (not logits)) 0
       (guard k k (or k tokOut) k)))
(assert (or
  (breach (guard k k k k) false)                  ; check_kv12s_overflow
  (breach token tokOut)                           ; forward_token
  (breach (guard k k (or k out) k) out)           ; forward_batch
  (breach (guard k k (or k out) k) out)           ; forward_tree
  (breach (guard k k k k) false)                  ; commit_tree_state
  (breach (guard k k k k) false)                  ; prefill_chunk_impl
  (breach (guard k k k k) false)                  ; prefill_short_batch
  (breach (guard k k (or k out) k) out)           ; forward_multi_seq
  (breach (guard k k true k) true)                ; forward_multi_seq_spec
  (breach (guard k k (or k positive) k) positive))) ; commit_multi_seq_spec
(check-sat)
(exit)
