; Theorem 3: Multi-LoRA Slot Allocator, Ref-Counting, LRU Eviction, and Tenant Isolation
; Proves by refutation (expected result: unsat).
(set-logic QF_LIA)

; Model two distinct resident adapters a1 != a2 in slots s1, s2 (injective slot table)
(declare-const max_slots Int)
(declare-const a1 Int)
(declare-const a2 Int)
(declare-const s1 Int)
(declare-const s2 Int)
(declare-const rc1 Int)
(declare-const rc2 Int)
(declare-const pin1 Bool)
(declare-const pin2 Bool)

; Delta mode: 0 = CleanBase, 1 = MergedSingle(merged_id)
(declare-const delta_mode Int)
(declare-const merged_id Int)

; Eviction candidate predicate: eligible iff (rc == 0 && !pinned)
(define-fun can_evict ((rc Int) (pinned Bool)) Bool (and (= rc 0) (not pinned)))

; Preconditions: valid pool state with injective adapter -> slot mapping
(assert (>= max_slots 2))
(assert (> a1 0))
(assert (> a2 0))
(assert (not (= a1 a2)))
(assert (and (>= s1 0) (< s1 max_slots)))
(assert (and (>= s2 0) (< s2 max_slots)))
(assert (not (= s1 s2))) ; Maintained inductively by MultiLoraPool::ensure_resident
(assert (>= rc1 0))
(assert (>= rc2 0))
(assert (or (= delta_mode 0) (= delta_mode 1)))

; Two tokens in a heterogeneous batch: tok1 has adapter (use_a1, a1), tok2 has adapter (use_a2, a2)
; Routing function returns routed_slot (-1 = base/merged, >=0 = SGMV slot), plus validity guard
(declare-const tok1_is_base Bool)
(declare-const tok2_is_base Bool)

(define-fun valid_route ((is_base Bool) (aid Int) (rc Int)) Bool
  (ite is_base
       (= delta_mode 0)
       (ite (and (= delta_mode 1) (= aid merged_id))
            true
            (and (= delta_mode 0) (>= rc 1)))))

(define-fun routed_slot ((is_base Bool) (aid Int) (slot Int)) Int
  (ite is_base
       (- 1)
       (ite (and (= delta_mode 1) (= aid merged_id))
            (- 1)
            slot)))

; NEGATION of isolation & eviction safety properties:
(assert (or
    ; 1. Evicting an active (rc1 > 0) or pinned adapter
    (and (or (> rc1 0) pin1) (can_evict rc1 pin1))
    ; 2. Cross-tenant slot aliasing between two valid non-base tokens with distinct adapters a1 != a2
    (and (not tok1_is_base) (not tok2_is_base)
         (valid_route false a1 rc1)
         (valid_route false a2 rc2)
         (= (routed_slot false a1 s1) (routed_slot false a2 s2)))
    ; 3. Base token accidentally routed to a LoRA slot or executing while MergedSingle is active
    (and tok1_is_base
         (valid_route true a1 rc1)
         (or (not (= (routed_slot true a1 s1) (- 1))) (not (= delta_mode 0))))
    ; 4. Non-merged adapter executing while MergedSingle(merged_id) is active
    (and (not tok1_is_base)
         (= delta_mode 1)
         (not (= a1 merged_id))
         (valid_route false a1 rc1))
))

(check-sat)
