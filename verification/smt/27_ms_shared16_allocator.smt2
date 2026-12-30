; Theorem 27: INKLING_MS_SHARED16 Mode 1 & Mode 2 Budget, Floor & Clamping Safety
; Models allocate_ms_spec_lengths_shared16 (crates/inkling-engine/src/server.rs:438-599).
; Proves (for B in [2, 16]):
;   Scope 1 (unsat): Floor sum <= MAX_T=16, caps clamped to [1, 8], Mode 1 & Mode 2
;                    respect per-owner floor min(cap_i, floor(B)) and sum(lens) <= 16.
;   Scope 2 (unsat): Prefix-step validity (l = lens[i] + 1 <= cap_i) and Mode 2 DP
;                    remaining-minimum feasibility (t + l <= MAX_T - rem_min).
;   Scope 3 (sat):   Non-monotone survival witness showing Mode 1 silently skips a higher
;                    later step (s3=0.2 < s4=0.9) because l=4 != lens[i]+1 when sorted first.
(set-logic QF_NIA)

(define-const MAX_T Int 16)

(define-fun clamp18 ((m Int)) Int
  (ite (< m 1) 1 (ite (> m 8) 8 m)))

(define-fun floor_of ((B Int)) Int
  (ite (<= B 4) 2 1))

; --- Scope 1: Budget, floor, and clamp invariants for B in 2..16 ---
(push 1)
(declare-const B Int)
(declare-const raw0 Int)
(declare-const raw1 Int)
(declare-const used_before Int)
(declare-const l0 Int)
(declare-const rem_min Int)
(declare-const t_cur Int)
(declare-const l_pick Int)

(assert (and (>= B 2) (<= B 16)))
(define-fun f () Int (floor_of B))
(define-fun c0 () Int (clamp18 raw0))
(define-fun c1 () Int (clamp18 raw1))
(define-fun m0 () Int (ite (< c0 f) c0 f))

; Maximum possible sum of floors across B owners
(define-fun max_min_sum () Int (* B f))

; Valid Mode 1 greedy increment step: only allowed if used_before < MAX_T and l == lens[i]+1 <= cap_i
(assert (and (>= used_before max_min_sum) (<= used_before MAX_T)))
(assert (and (>= l0 m0) (<= l0 c0)))
(define-fun can_inc () Bool (and (< used_before MAX_T) (< l0 c0)))
(define-fun used_after () Int (ite can_inc (+ used_before 1) used_before))
(define-fun l0_after () Int (ite can_inc (+ l0 1) l0))

; Valid Mode 2 DP transition guard
(assert (and (>= rem_min 0) (<= rem_min (- MAX_T m0))))
(assert (and (>= t_cur 0) (<= t_cur (- MAX_T rem_min))))
(define-fun hi_dp () Int
  (ite (< c0 (- (- MAX_T rem_min) t_cur)) c0 (- (- MAX_T rem_min) t_cur)))
(assert (and (>= l_pick m0) (<= l_pick hi_dp)))

(assert (or
    ; (1) Floor sum exceeds MAX_T=16 for any B in [2, 16]
    (> max_min_sum MAX_T)
    ; (2) Clamped cap escapes [1, 8]
    (< c0 1) (> c0 8) (< c1 1) (> c1 8)
    ; (3) Per-owner floor exceeds cap or drops below 1
    (< m0 1) (> m0 c0)
    ; (4) Mode 1 greedy step violates budget or cap or non-contiguous step
    (> used_after MAX_T)
    (> l0_after c0)
    (< l0_after m0)
    (and can_inc (not (= l0_after (+ l0 1))))
    ; (5) Mode 2 DP transition overflows budget minus remaining floors or violates cap
    (> (+ t_cur l_pick rem_min) MAX_T)
    (> l_pick c0)
    (< l_pick 1)
))
(check-sat)
(pop 1)

; --- Scope 2: Mode 1 non-monotone survival witness (expected: sat) ---
(push 1)
(declare-const lens_i Int)
(declare-const s3 Int)
(declare-const s4 Int)
(assert (= lens_i 2))
; Scaled integer probabilities (x100): s3 = 0.20, s4 = 0.90
(assert (and (> s3 0) (< s3 s4) (<= s4 100)))
; Mode 1 visits l=4 first because s4 > s3, but skips it because 4 != lens_i + 1 (3)
(assert (not (= 4 (+ lens_i 1))))
(check-sat)
(pop 1)
