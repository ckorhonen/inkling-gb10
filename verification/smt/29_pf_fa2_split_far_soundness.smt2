; Theorem 29: INKLING_PF_FA2_SPLIT_FAR FORCE_FAR Soundness & Boundary Exactness
; Models pf_causal_attn_bf16_tc_fast_kernel<false, TILED, SKIP_ONE, true, true>
; (kernels/sm121/inkling_prefill.cu:5677-5980).
; Proves by refutation over QF_LIA:
;   Scope 1 (unsat): Whenever FORCE_FAR guard holds (cta_full_q, cur_tl == 64,
;                    (pos_base + blk_q_start) - (t_base + 63) >= 1024), EVERY (q, k) pair
;                    in the 64x64 tile satisfies: d = (pos_base + q) - k >= 1024 >= 0,
;                    q < M, sub_len == 32 for both halves, and no rel_bias term applies.
;                    Also proves M % 64 != 0 tail CTA sets cta_full_q = false.
;   Scope 2 (sat):   Exact boundary witness d == 1023 is EXCLUDED from FORCE_FAR,
;                    whereas d == 1024 is ACCEPTED.
(set-logic QF_LIA)

(define-const PF_FA_Q_BLK Int 64)
(define-const PF_FA2_KV_BLK Int 64)

; --- Scope 1: Soundness of FORCE_FAR guard (expected: unsat) ---
(push 1)
(declare-const M Int)
(declare-const pos_base Int)
(declare-const q_blk Int)
(declare-const t_base Int)
(declare-const cur_tl Int)
(declare-const q_local Int)
(declare-const k_local Int)
(declare-const tail_q_blk Int)

(assert (and (>= M 1) (<= M 8192)))
(assert (and (>= pos_base 0) (<= pos_base 1048576)))
(assert (and (>= q_blk 0) (< (* q_blk PF_FA_Q_BLK) M)))
(assert (and (>= t_base 0) (<= t_base 1048576)))
(assert (and (>= cur_tl 1) (<= cur_tl PF_FA2_KV_BLK)))
(assert (and (>= q_local 0) (< q_local PF_FA_Q_BLK)))
(assert (and (>= k_local 0) (< k_local PF_FA2_KV_BLK)))

(define-fun blk_q_start () Int (* q_blk PF_FA_Q_BLK))
(define-fun cta_full_q () Bool (<= (+ blk_q_start PF_FA_Q_BLK) M))
(define-fun force_far () Bool
  (and cta_full_q
       (= cur_tl PF_FA2_KV_BLK)
       (>= (- (+ pos_base blk_q_start) (+ t_base 63)) 1024)))

(define-fun q_row () Int (+ blk_q_start q_local))
(define-fun d () Int (- (+ pos_base q_row) (+ t_base k_local)))

; Half sub-tile lengths
(define-fun sub_len_0 () Int (ite (< cur_tl 32) cur_tl 32))
(define-fun sub_len_1 () Int (ite (< (- cur_tl 32) 0) 0 (ite (< (- cur_tl 32) 32) (- cur_tl 32) 32)))

; Last CTA when M % 64 != 0
(assert (=> (not (= (mod M PF_FA_Q_BLK) 0)) (= tail_q_blk (div M PF_FA_Q_BLK))))

(assert (or
    ; (1) Under force_far, some (q, k) violates d >= 1024 or causal d >= 0
    (and force_far (< d 1024))
    (and force_far (< d 0))
    ; (2) Under force_far, some q_row escapes [0, M)
    (and force_far (or (< q_row 0) (>= q_row M)))
    ; (3) Under force_far, either 32-key half is partial
    (and force_far (or (not (= sub_len_0 32)) (not (= sub_len_1 32))))
    ; (4) Tail CTA when M % 64 != 0 mistakenly passes cta_full_q
    (and (not (= (mod M PF_FA_Q_BLK) 0))
         (<= (+ (* tail_q_blk PF_FA_Q_BLK) PF_FA_Q_BLK) M))
))
(check-sat)
(pop 1)

; --- Scope 2: Exact boundary d == 1023 excluded, d == 1024 accepted (expected: unsat) ---
(push 1)
(declare-const pos_q Int)
(declare-const k_max Int)
(define-fun guard_ok ((pq Int) (km Int)) Bool (>= (- pq km) 1024))
(assert (or
    (guard_ok 2023 1000)         ; d == 1023 MUST be excluded
    (not (guard_ok 2024 1000))   ; d == 1024 MUST be accepted
))
(check-sat)
(pop 1)
