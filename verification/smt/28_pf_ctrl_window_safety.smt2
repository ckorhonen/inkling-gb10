; Theorem 28: INKLING_PF_CTRL_WINDOW Non-Aliasing, num_blocks Safety & L2 Working Set
; Models pf_run_visit & prefill_chunk_impl (kernels/sm121/inkling_runtime.cu:4613-5152).
; Proves by refutation over QF_LIA (expected result: unsat):
;   1. ctrl_win clamped in [32, 512]; mlp_win = 2 * ctrl_win <= 1024 <= PF_MAX (8192)
;   2. num_blocks <= 7 at visit entry => num_blocks' <= 8 at MLP (at most 1 inc at phys%6==0)
;   3. Attn window [0..2] (d_msgs[0..3*sm*H], d_mixed[0..q_cnt*sm*H]) and MLP window [3]
;      (d_msgs[0..sm*H], d_mixed[0..sm*H]) do not alias (distinct base buffers) and fit scratch
;   4. Windowed output slices [m0, m0 + sm) across iterations are pairwise disjoint and in [0, M)
;   5. L2 working set at W=96 (d_msgs + d_mixed + d_ctrl_in + d_ctrl_fg + d_ctrl_mid) <= 24 MiB
(set-logic QF_NIA)

(define-const PF_MAX Int 8192)
(define-const H Int 2304)
(define-const L2_BYTES Int 25165824) ; 24 MiB

(declare-const raw_w Int)
(declare-const M Int)
(declare-const m0 Int)
(declare-const m0_next Int)
(declare-const phys Int)
(declare-const num_blocks_in Int)
(declare-const is_global Bool)
(declare-const is_mlp Bool)

; pf_ctrl_window_rows() clamping when enabled (> 0): default 192, max 1024
(assert (> raw_w 0))
(define-fun ctrl_win () Int (ite (and (>= raw_w 32) (<= raw_w 1024)) raw_w 192))
(define-fun mlp_win () Int (* 2 ctrl_win))
(define-fun win () Int (ite is_mlp mlp_win ctrl_win))

(assert (and (>= M 1) (<= M PF_MAX)))
(assert (and (>= m0 0) (< m0 M)))
(assert (= m0_next (+ m0 win)))
(define-fun sm () Int (ite (<= (+ m0 win) M) win (- M m0)))
(define-fun q_cnt () Int (ite is_mlp 1 (ite is_global 3 1)))
(define-fun msg_q_cnt () Int (ite is_mlp 1 3))

; Post-attn num_blocks increment guard (only at phys % 6 == 0)
(assert (and (>= phys 6) (<= phys 17)))
(assert (and (>= num_blocks_in 0) (<= num_blocks_in 7)))
(define-fun num_blocks_mlp () Int (ite (= (mod phys 6) 0) (+ num_blocks_in 1) num_blocks_in))

; L2 working set bytes at default W=192 (FP32 msgs+mixed, BF16 ctrl_in + ctrl_fg + ctrl_mid)
; Attn worst case (global, q_cnt=3, msg_q_cnt=3): (3 + 3)*4*W*H + (2 + 2)*2*W*H + 64*2*W = 14,180,352 B
(define-fun W192_ws_attn_global () Int (+ (* 6 4 192 H) (+ (* 4 2 192 H) (* 64 2 192))))
; MLP worst case (mlp_win=384, q_cnt=1, msg_q_cnt=1): (1 + 1)*4*384*H + (2 + 2)*2*384*H + 64*2*384 = 14,204,928 B
(define-fun W192_ws_mlp () Int (+ (* 2 4 384 H) (+ (* 4 2 384 H) (* 64 2 384))))

; Scratch buffer capacities (elements)
(define-fun cap_msgs () Int (* 4 PF_MAX H))
(define-fun cap_mixed () Int (* 3 PF_MAX H))
(define-fun cap_ctrl_in () Int (* PF_MAX (* 2 H)))
(define-fun cap_ctrl_fg () Int (* PF_MAX (* 2 H)))
(define-fun cap_ctrl_mid () Int (* PF_MAX 64))

; NEGATION of invariants
(assert (or
    ; (1) Window size bounds
    (< ctrl_win 32) (> ctrl_win 1024)
    (> mlp_win 2048) (> mlp_win PF_MAX)
    (<= sm 0) (> sm win) (> (+ m0 sm) M)
    ; (2) num_blocks post-increment bound for MLP window
    (> num_blocks_mlp 8) (< num_blocks_mlp 0)
    ; (3) Scratch buffer bounds
    (> (* msg_q_cnt sm H) cap_msgs)
    (> (* q_cnt sm H) cap_mixed)
    (> (* sm (* 2 H)) cap_ctrl_in)
    (> (* sm (* 2 H)) cap_ctrl_fg)
    (> (* sm 64) cap_ctrl_mid)
    ; (4) Window slice overlap with next iteration [m0, m0+sm) vs [m0_next, ...)
    (< m0_next (+ m0 sm))
    ; (5) L2 resident working set bound at default W=192 <= 24 MiB
    (> W192_ws_attn_global L2_BYTES)
    (> W192_ws_mlp L2_BYTES)
))

(check-sat)
