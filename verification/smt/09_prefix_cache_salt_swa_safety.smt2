; Theorem 9: Prefix-Cache Salt Isolation, SWA-2048 Speculative Non-Aliasing & KV12S Spill Rollback
; Proves by refutation over Linear Integer Arithmetic (QF_LIA) (expected result: unsat).
(set-logic QF_LIA)

; 1. Slot & query identity / salt / length variables
(declare-const s_valid Bool)
(declare-const s_adapter Int)
(declare-const s_salt_present Bool)
(declare-const s_salt_id Int)
(declare-const s_len Int)
(declare-const s_max_written Int)

(declare-const q_adapter Int)
(declare-const q_salt_present Bool)
(declare-const q_salt_id Int)
(declare-const q_prompt_len Int)

(define-fun same_salt () Bool
  (and (= s_salt_present q_salt_present)
       (or (not s_salt_present) (= s_salt_id q_salt_id))))

(define-fun hit_ok () Bool
  (and s_valid
       (> s_len 0)
       (= s_adapter q_adapter)
       same_salt
       (<= (- s_max_written s_len) 768)
       (> q_prompt_len s_len)))

; 2. SWA-2048 ring non-aliasing with speculative overhang M <= 256 (PREFIX_CACHE_MAX_DELTA = 768)
(declare-const ckpt_pos Int)
(declare-const delta Int)
(declare-const spec_m Int)
(declare-const p Int)
(declare-const w Int)
(declare-const qp Int)
(declare-const rp Int)
(declare-const qw Int)
(declare-const rw Int)

(define-fun swa_domain () Bool
  (and (>= ckpt_pos 1)
       (>= delta 0) (<= delta 768)
       (>= spec_m 1) (<= spec_m 256)
       (>= p 0) (>= p (- ckpt_pos 1023)) (<= p (- ckpt_pos 1))
       (>= w ckpt_pos) (<= w (+ ckpt_pos delta spec_m -1))
       (= p (+ (* 2048 qp) rp)) (>= rp 0) (< rp 2048)
       (= w (+ (* 2048 qw) rw)) (>= rw 0) (< rw 2048)))

; 2b. V5 Drafter SWA-4096 physical ring (logical window 2048) non-aliasing with speculative overhang M <= 256
(declare-const dp Int)
(declare-const dw Int)
(declare-const qdp Int)
(declare-const rdp Int)
(declare-const qdw Int)
(declare-const rdw Int)

(define-fun draft_swa_domain () Bool
  (and (>= ckpt_pos 1)
       (>= delta 0) (<= delta 768)
       (>= spec_m 1) (<= spec_m 256)
       (>= dp 0) (>= dp (- ckpt_pos 2047)) (<= dp (- ckpt_pos 1))
       (>= dw ckpt_pos) (<= dw (+ ckpt_pos delta spec_m -1))
       (= dp (+ (* 4096 qdp) rdp)) (>= rdp 0) (< rdp 4096)
       (= dw (+ (* 4096 qdw) rdw)) (>= rdw 0) (< rdw 4096)))

; 3. Restoring slot r invalidates any strictly longer slot o
(declare-const len_r Int)
(declare-const len_o Int)
(declare-const o_valid_before Bool)
(define-fun o_valid_after () Bool
  (and o_valid_before (<= len_o len_r)))

; 4. KV12S spill rollback soundness: next_cnt = max(snap, max_live_slot + 1)
(declare-const snap Int)
(declare-const live_slot Int)
(declare-const max_live Int)
(define-fun rollback_domain () Bool
  (and (>= snap 0)
       (>= live_slot 0)
       (>= max_live snap)
       (>= max_live (+ live_slot 1))))

; NEGATION: can ANY of the 5 prefix-cache / SWA-2048 / KV12S spill invariants fail?
(assert (or
    ; (1a) Cross-adapter hit
    (and hit_ok (not (= s_adapter q_adapter)))
    ; (1b) Cross-salt hit
    (and hit_ok (not same_salt))
    ; (2) Speculative write aliases a live SWA slot in the 2048-slot ring
    (and swa_domain (= rp rw))
    ; (2b) Speculative write aliases a live V5 drafter SWA slot in the 4096-slot physical ring
    (and draft_swa_domain (= rdp rdw))
    ; (3) Longer slot survives restore of shorter slot
    (and o_valid_after (> len_o len_r))
    ; (4) Hit allowed without strictly longer prompt
    (and hit_ok (<= q_prompt_len s_len))
    ; (5) Spill rollback reclaims snap or any live accepted spill slot
    (and rollback_domain (or (< max_live snap) (<= max_live live_slot)))
))

(check-sat)
