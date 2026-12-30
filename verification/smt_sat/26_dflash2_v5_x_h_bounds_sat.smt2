; Theorem 26 Premise Satisfiability Check (expected result: sat)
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

(assert (>= count 1))
(assert (>= eff_cap 1))
(assert (and (>= off 0) (< off count)))
(assert (and (>= ch 1) (<= ch (- count off))))
(assert (>= pb 0))

(define-fun g_active () Bool (< pb eff_cap))
(define-fun g_ch_eff () Int (ite (> (+ pb ch) eff_cap) (- eff_cap pb) ch))
(define-fun swa_keep_start () Int (ite (> count eff_cap) (- count eff_cap) 0))
(define-fun s_active () Bool (> (+ off ch) swa_keep_start))
(define-fun s_local_start () Int (ite (< off swa_keep_start) (- swa_keep_start off) 0))
(define-fun s_ch_eff () Int (- ch s_local_start))

(define-fun active () Bool (ite is_global g_active s_active))
(define-fun ch_eff () Int (ite is_global g_ch_eff s_ch_eff))

(assert active)
(assert (<= ch_eff D_BLOCK))
(check-sat)
