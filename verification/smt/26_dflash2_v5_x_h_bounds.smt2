; Theorem 26: DFlash2-V5 v5_x_h Chunk-Row Conversion Bounds (dflash2_drafter.cu:3192-3228)
; Proves by refutation over Linear Integer Arithmetic (QF_LIA) that whenever the NVFP4
; small-chunk conversion path executes (ch_eff <= D_BLOCK=8):
;   1. 1 <= ch_eff <= D_BLOCK (8)
;   2. 0 < n_e = ch_eff * D5_HIDDEN <= D_BLOCK * D5_INTER (no v5_x_h heap overrun)
;   3. local_start >= 0 and local_start + ch_eff <= ch (no pf_norm source overrun)
;   4. Global path satisfies 0 <= pb_eff and pb_eff + ch_eff <= eff_cap
;   5. SWA path keeps rows within the trailing eff_cap window when count > eff_cap
; Expected result: unsat.
(set-logic QF_LIA)

(define-const D_BLOCK Int 8)
(define-const D5_HIDDEN Int 2304)
(define-const D5_INTER Int 6912)

(declare-const is_global Bool)
(declare-const count Int)
(declare-const eff_cap Int)
(declare-const off Int)
(declare-const ch Int)
(declare-const pb Int)

; Valid prefill loop domain
(assert (>= count 1))
(assert (>= eff_cap 1))
(assert (and (>= off 0) (< off count)))
(assert (and (>= ch 1) (<= ch (- count off))))
(assert (>= pb 0))

; Global guard: if (pb >= eff_cap) continue; ch_eff = min(ch, eff_cap - pb)
(define-fun g_active () Bool (< pb eff_cap))
(define-fun g_ch_eff () Int (ite (> (+ pb ch) eff_cap) (- eff_cap pb) ch))

; SWA guard: swa_keep_start = max(0, count - eff_cap); if (off + ch <= swa_keep_start) continue
(define-fun swa_keep_start () Int (ite (> count eff_cap) (- count eff_cap) 0))
(define-fun s_active () Bool (> (+ off ch) swa_keep_start))
(define-fun s_local_start () Int (ite (< off swa_keep_start) (- swa_keep_start off) 0))
(define-fun s_ch_eff () Int (- ch s_local_start))

(define-fun active () Bool (ite is_global g_active s_active))
(define-fun local_start () Int (ite is_global 0 s_local_start))
(define-fun ch_eff () Int (ite is_global g_ch_eff s_ch_eff))
(define-fun pb_eff () Int (+ pb local_start))
(define-fun n_e () Int (* ch_eff D5_HIDDEN))
(define-fun v5_x_h_cap () Int (* D_BLOCK D5_INTER))

; Path condition for v5_x_h conversion branch (ch_eff <= D_BLOCK)
(assert active)
(assert (<= ch_eff D_BLOCK))

; NEGATION of memory & bound safety invariants
(assert (or
    (< ch_eff 1)
    (> ch_eff D_BLOCK)
    (<= n_e 0)
    (> n_e v5_x_h_cap)
    (< local_start 0)
    (> (+ local_start ch_eff) ch)
    (< pb_eff 0)
    (and is_global (> (+ pb_eff ch_eff) eff_cap))
    (and (not is_global) (< (+ off local_start) swa_keep_start))
))

(check-sat)
