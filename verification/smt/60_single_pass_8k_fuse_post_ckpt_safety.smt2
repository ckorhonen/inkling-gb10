; Theorem 60. SINGLE_PASS_8K fuse_post vs inline prefix checkpoint safety (P1-01 fix).
; inkling_runtime.cu:5973-6012, inkling_prefill.cu:1481-1483, 8049-8052.
(set-logic QF_LIA)
(declare-const M Int)
(declare-const ckpt_st_visit Bool)
(declare-const ckpt_m Int)
(declare-const fuse_post Bool)
(declare-const req_row Int)

; Valid prefill range with optional inline checkpoint at ckpt_m in [3, M].
(assert (and (<= 3 M) (<= M 8192)))
(assert (and (<= 3 ckpt_m) (<= ckpt_m M)))
; Guard added in r259.1: fuse_post is disabled whenever ckpt_st_visit && ckpt_m < M.
(assert (=> (and ckpt_st_visit (< ckpt_m M)) (not fuse_post)))
; Checkpoint reads rows [ckpt_m - 3, ckpt_m - 1] from tail_bf16 / d_moe_out.
(assert (and ckpt_st_visit (<= (- ckpt_m 3) req_row) (< req_row ckpt_m)))

; Written rows:
;   - fuse_post == true  -> writes only [M - 3, M - 1]
;   - fuse_post == false -> full reduction writes [0, M - 1]
(define-fun row_written ((r Int)) Bool
  (ite fuse_post
       (and (<= (- M 3) r) (< r M))
       (and (<= 0 r) (< r M))))

; REFUTE: checkpoint reads an unwritten (stale/uninitialized) row.
(assert (not (row_written req_row)))
(check-sat)
