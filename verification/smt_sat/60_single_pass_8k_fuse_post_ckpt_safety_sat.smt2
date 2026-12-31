; Theorem 60 counterexample witness: WITHOUT the r259.1 guard, M=8191 and
; ckpt_m=8064 with fuse_post=true read unwritten row 8061 (only 8188..8190 written).
(set-logic QF_LIA)
(declare-const M Int)
(declare-const ckpt_m Int)
(declare-const req_row Int)
(declare-const fuse_post Bool)
(assert (and (= M 8191) (= ckpt_m 8064) (= fuse_post true)
             (<= (- ckpt_m 3) req_row) (< req_row ckpt_m)
             (not (and (<= (- M 3) req_row) (< req_row M)))))
(check-sat)
