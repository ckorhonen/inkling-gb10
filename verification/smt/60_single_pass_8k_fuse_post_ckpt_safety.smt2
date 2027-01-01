; Theorem 60. SINGLE_PASS_8K fuse_post vs inline prefix checkpoint safety (P1-01 fix),
; extended to cover short checkpoints ckpt_m in {1, 2} as well as [3, M].
; inkling_runtime.cu:5973-6012, inkling_prefill.cu:1481-1483, 8045-8055, 8154-8179.
(set-logic QF_LIA)
(declare-const M Int)
(declare-const ckpt_st_visit Bool)
(declare-const ckpt_m Int)
(declare-const fuse_post Bool)
(declare-const req_row Int)

; Valid prefill range with optional inline checkpoint at ckpt_m in [1, M].
(assert (and (<= 1 M) (<= M 8192)))
(assert (and (<= 1 ckpt_m) (<= ckpt_m M)))
; Guard in r259.1+: fuse_post is disabled whenever ckpt_st_visit && ckpt_m < M.
(assert (=> (and ckpt_st_visit (< ckpt_m M)) (not fuse_post)))
; Non-negative rows read from tail_bf16 / d_moe_out by the checkpoint kernel
; (rows < 0 for ckpt_m in {1, 2} are read from the prior SConv4 state buffer).
(assert (and ckpt_st_visit (<= 0 req_row) (<= (- ckpt_m 3) req_row) (< req_row ckpt_m)))

; Written rows:
;   - fuse_post == true  -> writes only [max(0, M - 3), M - 1]
;   - fuse_post == false -> full reduction writes [0, M - 1]
(define-fun write_lo () Int (ite fuse_post (ite (>= M 3) (- M 3) 0) 0))
(define-fun row_written ((r Int)) Bool (and (<= write_lo r) (< r M)))

; REFUTE: checkpoint reads an unwritten non-negative row.
(assert (not (row_written req_row)))
(check-sat)
